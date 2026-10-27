#!/usr/bin/env python
"""Screen DiT clip rules by action error, without building a pack.

120 calibration samples are split into a fit set and a held-out eval set.
Each rule is scored twice against the unclipped full-precision actions:

* clip only
* clip, then NVFP4 on that linear's input (weights stay full precision)

Rules:

* ``quant_only`` — no clip, NVFP4 only
* ``pool_k3`` — all-channel mean+3·std, one threshold per denoise step
* ``psm_sched`` — per-sample-max of mean+k·std, k from 3 to 3.25
* ``selective_mean_std`` — mean+3·std only on mean+3·std outlier channels
* ``block_adarms`` — inside each 16-wide block, pull a lone spike down to
  the second-largest value. ``qkv_proj`` and ``gate_up_proj`` compare spikes
  after removing that step's AdaRMS ``(1+scale, shift)``, then put it back.

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_clip_quant_action_error.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --num-samples 120 --fit-count 80 \\
      --output-dir tools/img/dit_clip_quant_action_screen
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_pool_psm_clip_action_rmse as screen  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.adapters.pi05.step_hook import find_expert_runner  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import select_outlier_channels  # noqa: E402
from qvla.core.quantize import nvfp4_quantize_activation  # noqa: E402

_LAYER_IDX_RE = re.compile(r"layers\.(\d+)\.")
METHODS = (
    "quant_only",
    "pool_k3",
    "psm_sched",
    "selective_mean_std",
    "block_adarms",
)
BLOCK = 16
SPIKE_RATIO = 4.0


@dataclass
class ChannelTables:
    pool: dict[str, torch.Tensor]
    psm: dict[str, torch.Tensor]
    selective: dict[str, torch.Tensor]


def _scheduled_k(step: int, num_steps: int, *, base: float, up: float) -> float:
    if num_steps < 2:
        return float(base)
    return float(base) + float(up) * (float(step) / float(num_steps - 1))


def _all_channel_threshold(abs_tokens: torch.Tensor, std_k: float) -> torch.Tensor:
    """``min(amax, mean+k·std)`` over tokens. ``abs_tokens`` is ``(T, C)``."""
    if int(abs_tokens.shape[0]) < 2:
        raise ValueError(f"need >= 2 tokens, got {int(abs_tokens.shape[0])}.")
    mu = abs_tokens.mean(dim=0)
    std = abs_tokens.std(dim=0, unbiased=False)
    return torch.minimum(abs_tokens.amax(dim=0), mu + float(std_k) * std)


def _selective_threshold(stats: clipfit._GpuWelford, std_k: float) -> torch.Tensor:
    if stats.n < 2 or stats.mean is None or stats.m2 is None or stats.amax is None:
        raise RuntimeError(f"selective clip needs >= 2 tokens, got T={stats.n}.")
    std = (stats.m2 / stats.n).clamp_min(0.0).sqrt()
    clipped = torch.minimum(stats.amax, stats.mean + float(std_k) * std)
    selected, _, _, _ = select_outlier_channels(stats.amax, "mean_std")
    return torch.where(selected, clipped, stats.amax)


def block_spike_clip(values: torch.Tensor, *, ratio: float, block: int = BLOCK) -> torch.Tensor:
    """Pull a lone block-maximum down to the second-largest magnitude.

    ``values`` is float ``(..., C)``. Only the entries that tie the block max
    are changed, and only when that max exceeds ``ratio`` times the second max.
    """
    if float(ratio) <= 1.0:
        raise ValueError(f"spike ratio must be > 1, got {ratio}.")
    channels = int(values.shape[-1])
    if channels % int(block) != 0:
        raise ValueError(f"C={channels} is not divisible by block={block}.")
    orig = values.shape
    blocks = values.reshape(*orig[:-1], channels // int(block), int(block))
    magnitude = blocks.abs()
    top2 = magnitude.topk(k=2, dim=-1).values
    largest = top2[..., 0]
    second = top2[..., 1]
    spike = largest > float(ratio) * second.clamp_min(1e-12)
    is_largest = magnitude == largest.unsqueeze(-1)
    capped = torch.where(
        spike.unsqueeze(-1) & is_largest,
        second.unsqueeze(-1),
        magnitude,
    )
    return (blocks.sign() * capped).reshape(orig)


def _adarms_kind(name: str) -> str | None:
    if name.endswith("qkv_proj"):
        return "input"
    if name.endswith("mlp.gate_up_proj"):
        return "post"
    return None


def _layer_index(name: str) -> int:
    match = _LAYER_IDX_RE.search(name)
    if match is None:
        raise RuntimeError(f"Cannot parse layer index from {name!r}.")
    return int(match.group(1))


def _modulation_affine(
    runner, name: str, step: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    kind = _adarms_kind(name)
    if kind is None:
        return None
    tables = runner._mod_tables
    if tables is None:
        raise RuntimeError("Expert runner has no AdaRMS modulation tables.")
    layer = tables.layers[_layer_index(name)]
    row = layer[0 if kind == "input" else 1][int(step)]
    scale, shift, _gate = row.float().chunk(3, dim=-1)
    return scale, shift


def _apply_block_adarms(
    values: torch.Tensor,
    *,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    ratio: float,
) -> torch.Tensor:
    """``values`` is ``(B, T, C)`` float."""
    if scale is None or shift is None:
        return block_spike_clip(values, ratio=ratio)
    if int(scale.numel()) != int(values.shape[-1]):
        return block_spike_clip(values, ratio=ratio)
    gain = (1.0 + scale.view(1, 1, -1)).clamp_min(1e-6)
    offset = shift.view(1, 1, -1)
    normalized = (values - offset) / gain
    clipped = block_spike_clip(normalized, ratio=ratio)
    return clipped * gain + offset


def _clamp_to_threshold(values: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    cap = threshold.detach().to(device=values.device, dtype=torch.float32).view(1, 1, -1)
    magnitude = values.abs()
    return values.sign() * torch.minimum(magnitude, cap.expand_as(magnitude))


def _quantize_btc(values: torch.Tensor) -> torch.Tensor:
    """NVFP4 over ``(B, T, C)``. One global scale per batch row."""
    return nvfp4_quantize_activation(
        values, group_size=BLOCK, num_samples=int(values.shape[0])
    ).to(dtype=values.dtype)


def _live_btc(x: torch.Tensor, *, batch_size: int, n_tokens: int, width: int) -> tuple[torch.Tensor, int]:
    flat = x.reshape(-1, int(width))
    rows = int(flat.shape[0])
    if rows % int(n_tokens) != 0:
        raise RuntimeError(
            f"rows={rows} not divisible by n_tokens={n_tokens}, shape={tuple(x.shape)}."
        )
    engine_b = rows // int(n_tokens)
    return flat.reshape(engine_b, int(n_tokens), int(width)), engine_b


def _write_live(
    x: torch.Tensor, live: torch.Tensor, *, batch_size: int, n_tokens: int
) -> torch.Tensor:
    out = x.clone()
    view = out.reshape(-1, int(x.shape[-1])).reshape(-1, int(n_tokens), int(x.shape[-1]))
    view[: int(batch_size)].copy_(live[: int(batch_size)].to(dtype=out.dtype))
    return out


def _fit_tables(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    sample_indices: list[int],
    *,
    num_steps: int,
    n_tokens: int,
    microbatch_size: int,
) -> ChannelTables:
    widths = clipfit._widths(targets)
    welford: dict[tuple[str, int], clipfit._GpuWelford] = {}
    psm: dict[tuple[str, int], torch.Tensor] = {}
    step_box: list[int | None] = [None]
    batch_box: list[int] = [1]
    pairs = list(zip(sample_indices, batches, strict=True))

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            step = step_box[0]
            if step is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            abs_btc = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=batch_box[0],
                n_tokens=n_tokens,
                width=width,
            ).abs()
            key = (name, step)
            tip = abs_btc.reshape(-1, width)
            if key not in welford:
                welford[key] = clipfit._GpuWelford()
            welford[key].update(tip)
            k = _scheduled_k(step, num_steps, base=3.0, up=0.25)
            for sample in range(int(abs_btc.shape[0])):
                one = _all_channel_threshold(abs_btc[sample], k)
                if key in psm:
                    torch.maximum(psm[key], one, out=psm[key])
                else:
                    psm[key] = one
            return None

        return hook

    def step_setter(step):
        step_box[0] = None if step is None else int(step)

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets]
    try:
        for chunk in screen._chunks(pairs, microbatch_size):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            batch_box[0] = len(chunk_obs)
            print(
                f"[fit] samples {chunk_idx[0]}..{chunk_idx[-1]}",
                flush=True,
            )
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            step_box[0] = None
            _ = screen._run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()

    pool: dict[str, torch.Tensor] = {}
    psm_tables: dict[str, torch.Tensor] = {}
    selective: dict[str, torch.Tensor] = {}
    for name, _module in targets:
        pool_rows = []
        psm_rows = []
        sel_rows = []
        for step in range(num_steps):
            key = (name, step)
            if key not in welford or key not in psm:
                raise RuntimeError(f"{name} step {step} collected no activations.")
            pool_rows.append(_all_channel_threshold_from_welford(welford[key], 3.0))
            psm_rows.append(psm[key])
            sel_rows.append(_selective_threshold(welford[key], 3.0))
        pool[name] = torch.stack(pool_rows, dim=0)
        psm_tables[name] = torch.stack(psm_rows, dim=0)
        selective[name] = torch.stack(sel_rows, dim=0)
    return ChannelTables(pool=pool, psm=psm_tables, selective=selective)


def _all_channel_threshold_from_welford(
    stats: clipfit._GpuWelford, std_k: float
) -> torch.Tensor:
    if stats.n < 2 or stats.mean is None or stats.m2 is None or stats.amax is None:
        raise RuntimeError(f"pool clip needs >= 2 tokens, got T={stats.n}.")
    std = (stats.m2 / stats.n).clamp_min(0.0).sqrt()
    return torch.minimum(stats.amax, stats.mean + float(std_k) * std)


def _transform_live(
    name: str,
    live: torch.Tensor,
    *,
    method: str,
    quantize: bool,
    step: int,
    tables: ChannelTables,
    runner,
    ratio: float,
) -> torch.Tensor:
    values = live.float()
    if method == "quant_only":
        clipped = values
    elif method == "pool_k3":
        clipped = _clamp_to_threshold(values, tables.pool[name][step])
    elif method == "psm_sched":
        clipped = _clamp_to_threshold(values, tables.psm[name][step])
    elif method == "selective_mean_std":
        clipped = _clamp_to_threshold(values, tables.selective[name][step])
    elif method == "block_adarms":
        affine = _modulation_affine(runner, name, step)
        if affine is None:
            clipped = _apply_block_adarms(values, scale=None, shift=None, ratio=ratio)
        else:
            clipped = _apply_block_adarms(
                values, scale=affine[0], shift=affine[1], ratio=ratio
            )
    else:
        raise ValueError(f"unknown method {method!r}.")
    if quantize:
        clipped = _quantize_btc(clipped)
    return clipped


def _eval(
    adapter,
    runner,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    sample_indices: list[int],
    tables: ChannelTables,
    *,
    n_tokens: int,
    microbatch_size: int,
    runtime: matched.ClipRuntime,
    ratio: float,
) -> dict[str, dict[str, float]]:
    widths = clipfit._widths(targets)
    step_box: list[int | None] = [None]
    batch_box: list[int] = [1]
    method_box: list[str] = ["quant_only"]
    quant_box: list[bool] = [False]
    checked_identity = False
    sums = {
        method: {"clip": 0.0, "quant": 0.0, "n_clip": 0, "n_quant": 0}
        for method in METHODS
    }
    pairs = list(zip(sample_indices, batches, strict=True))

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if not quant_box[0] and method_box[0] == "quant_only":
                return None
            step = step_box[0]
            if step is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            btc, _engine_b = _live_btc(
                inputs[0],
                batch_size=batch_box[0],
                n_tokens=n_tokens,
                width=width,
            )
            live = _transform_live(
                name,
                btc[: batch_box[0]],
                method=method_box[0],
                quantize=quant_box[0],
                step=step,
                tables=tables,
                runner=runner,
                ratio=ratio,
            )
            replaced = _write_live(
                inputs[0], live, batch_size=batch_box[0], n_tokens=n_tokens
            )
            return (replaced,) + tuple(inputs[1:])

        return hook

    def step_setter(step):
        step_box[0] = None if step is None else int(step)

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets]
    try:
        for chunk in screen._chunks(pairs, microbatch_size):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            batch_box[0] = len(chunk_obs)
            print(f"[eval fp] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            method_box[0] = "quant_only"
            quant_box[0] = False
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            step_box[0] = None
            reference = screen._slice_actions(
                screen._run_engine(adapter, request, step_setter),
                batch_size=len(chunk_obs),
                horizon=runtime.action_horizon,
                action_dim=runtime.action_dim,
                device=runtime.device,
            )
            if not checked_identity:
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                step_box[0] = None
                again = screen._slice_actions(
                    screen._run_engine(adapter, request, step_setter),
                    batch_size=len(chunk_obs),
                    horizon=runtime.action_horizon,
                    action_dim=runtime.action_dim,
                    device=runtime.device,
                )
                identity = screen._action_parts(again, reference)[0].mean()
                print(f"[identity] repeat fp action RMSE={float(identity):.6g}", flush=True)
                if float(identity) > 1e-3:
                    raise RuntimeError(
                        "Repeat full-precision forward is not stable "
                        f"(action RMSE={float(identity):.6g}). Hooks or noise are not fixed."
                    )
                checked_identity = True
            for method in METHODS:
                for quantize, key in ((False, "clip"), (True, "quant")):
                    if method == "quant_only" and not quantize:
                        continue
                    print(
                        f"[eval {method} {key}] samples {chunk_idx[0]}..{chunk_idx[-1]}",
                        flush=True,
                    )
                    method_box[0] = method
                    quant_box[0] = quantize
                    request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                    step_box[0] = None
                    pred = screen._slice_actions(
                        screen._run_engine(adapter, request, step_setter),
                        batch_size=len(chunk_obs),
                        horizon=runtime.action_horizon,
                        action_dim=runtime.action_dim,
                        device=runtime.device,
                    )
                    total, _endpoint, _local, _gripper = screen._action_parts(pred, reference)
                    sums[method][key] += float(total.sum().item())
                    sums[method]["n_" + key] += int(total.numel())
    finally:
        for handle in handles:
            handle.remove()

    out: dict[str, dict[str, float]] = {}
    for method, row in sums.items():
        clip_n = max(int(row["n_clip"]), 1)
        quant_n = max(int(row["n_quant"]), 1)
        clip_rmse = 0.0 if method == "quant_only" else row["clip"] / clip_n
        quant_rmse = row["quant"] / quant_n
        out[method] = {"clip_action_rmse": clip_rmse, "quant_action_rmse": quant_rmse}
    return out


def _plot(rows: dict[str, dict[str, float]], path: Path) -> None:
    import matplotlib.pyplot as plt

    names = list(METHODS)
    x = range(len(names))
    clip = [rows[name]["clip_action_rmse"] for name in names]
    quant = [rows[name]["quant_action_rmse"] for name in names]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    width = 0.36
    ax.bar([i - width / 2 for i in x], clip, width=width, label="clip only", color="#4C78A8")
    ax.bar([i + width / 2 for i in x], quant, width=width, label="clip + NVFP4 act", color="#E45756")
    ax.set_xticks(list(x), names, rotation=15, ha="right")
    ax.set_ylabel("action RMSE vs full precision")
    ax.set_title("DiT clip screen (fit 80 / eval 40, weights fp)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05",), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--fit-count", type=int, default=80)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--spike-ratio", type=float, default=SPIKE_RATIO)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embodiment-tag", default=None)
    parser.add_argument("--processor-model-name-or-path", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    fit_count = clipfit._resolve_fit_count(args.num_samples, args.fit_count)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    microbatch = min(int(args.microbatch_size), fit_count, args.num_samples - fit_count)
    adapter = clipfit._adapter_from_args(args, max_batch_size=microbatch)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    runner = find_expert_runner(adapter.engine)
    targets = matched._dit_layers(model, None, config=config)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"Calibration produced {len(batches)} samples, expected {args.num_samples}."
        )
    install_per_sample_calibration_noise(
        adapter,
        build_seed=args.build_seed,
        noise_ensemble_k=1,
    )
    fit_indices = list(range(fit_count))
    test_indices = list(range(fit_count, args.num_samples))
    print(
        f"layers={len(targets)} steps={runtime.num_steps} tokens={runtime.n_tokens} "
        f"fit={fit_count} eval={len(test_indices)} microbatch={microbatch}",
        flush=True,
    )
    tables = _fit_tables(
        adapter,
        targets,
        [batches[i] for i in fit_indices],
        fit_indices,
        num_steps=runtime.num_steps,
        n_tokens=runtime.n_tokens,
        microbatch_size=microbatch,
    )
    rows = _eval(
        adapter,
        runner,
        targets,
        [batches[i] for i in test_indices],
        test_indices,
        tables,
        n_tokens=runtime.n_tokens,
        microbatch_size=microbatch,
        runtime=runtime,
        ratio=float(args.spike_ratio),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "action_rmse.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("method", "clip_action_rmse", "quant_action_rmse")
        )
        writer.writeheader()
        for method in METHODS:
            writer.writerow({"method": method, **rows[method]})
            print(
                f"{method}: clip={rows[method]['clip_action_rmse']:.6g} "
                f"quant={rows[method]['quant_action_rmse']:.6g}",
                flush=True,
            )
    _plot(rows, args.output_dir / "action_rmse.png")
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
