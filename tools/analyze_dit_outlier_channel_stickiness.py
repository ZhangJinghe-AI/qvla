#!/usr/bin/env python
"""Are DiT activation outliers stuck on the same channels?

For each DiT linear and denoise step, every calibration forward MAD-selects
outlier channels the same way pack clip does (cross-channel
``median + 3×1.4826×MAD`` on per-channel amax). A second view marks a
channel if any token has ``|x| > μ+3σ``.

Three numbers, per (layer, step):

    n        = mean number of selected channels in one forward
    N        = number of distinct channels that were ever selected
    persist  = P(still selected on a different sample | selected now)

``N ≈ n`` and persist high means the set barely moves. Collection stays on
GPU (bool masks, no token buffers). One host transfer writes files.

Example::

    CUDA_VISIBLE_DEVICES=6 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_outlier_channel_stickiness.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_object_120_7_demo.npz \
      --num-samples 40 --noise-ensemble-k 4 --microbatch-size 8 \
      --output-dir tools/img/dit_outlier_channel_stickiness_pi05_s40n4
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_pool_psm_clip_action_rmse as rmse_tool  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import MAD_NORMAL_SCALE, SELECTIVE_CHANNEL_MAD_K  # noqa: E402

VIEWS = ("mad", "spike")
VIEW_LABELS = {
    "mad": "MAD-selected (pack selector)",
    "spike": "any token |x|>μ+3σ",
    "topk": "largest-amax top-k",
}
VIEW_COLORS = {
    "mad": "#4C78A8",
    "spike": "#E45756",
    "topk": "#54A24B",
}
FREQ_GRID = 101
PERSIST_FIXED = 0.7
UNION_MULT = 2.0


def _mad_select_batch(channel_amax: torch.Tensor) -> torch.Tensor:
    """Per-row MAD channel select. ``channel_amax`` is ``(B, C)``."""
    if (
        channel_amax.ndim != 2
        or int(channel_amax.shape[0]) < 1
        or int(channel_amax.shape[1]) < 2
    ):
        raise ValueError(
            "channel_amax must be (B, C) with B>=1 and C>=2, "
            f"got {tuple(channel_amax.shape)}."
        )
    values = channel_amax.detach().to(dtype=torch.float32)
    center = torch.quantile(values, 0.5, dim=1, keepdim=True)
    mad = torch.quantile((values - center).abs(), 0.5, dim=1, keepdim=True)
    threshold = center + SELECTIVE_CHANNEL_MAD_K * MAD_NORMAL_SCALE * mad
    return (mad > 0) & (values > threshold)


def _topk_select(channel_amax: torch.Tensor, k: int) -> torch.Tensor:
    """Mark the ``k`` channels with largest amax. ``channel_amax`` is ``(C,)``."""
    if channel_amax.ndim != 1 or int(channel_amax.numel()) < 1:
        raise ValueError(
            f"channel_amax must be a non-empty 1D tensor, got {tuple(channel_amax.shape)}."
        )
    if int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    values = channel_amax.detach().to(dtype=torch.float32)
    take = min(int(k), int(values.numel()))
    mask = torch.zeros_like(values, dtype=torch.bool)
    _, idx = torch.topk(values, take, largest=True, sorted=False)
    mask[idx] = True
    return mask


def _spike_mask(abs_btc: torch.Tensor, *, skip_first_token: bool, std_k: float) -> torch.Tensor:
    """Channel has any tip token above ``μ+kσ``. ``abs_btc`` is ``(B, T, C)``."""
    if abs_btc.ndim != 3:
        raise ValueError(f"abs_btc must be (B, T, C), got {tuple(abs_btc.shape)}.")
    if float(std_k) <= 0.0:
        raise ValueError(f"std_k must be > 0, got {std_k}.")
    values = abs_btc.detach().to(dtype=torch.float32)
    if skip_first_token:
        if int(values.shape[1]) < 2:
            raise ValueError("skip_first_token needs at least two token rows.")
        tip = values[:, 1:]
    else:
        tip = values
    if int(tip.shape[1]) < 2:
        raise ValueError(f"spike mask needs >= 2 tip tokens, got T={int(tip.shape[1])}.")
    mu = tip.mean(dim=1)
    std = tip.std(dim=1, unbiased=False)
    return (tip > (mu.unsqueeze(1) + float(std_k) * std.unsqueeze(1))).any(dim=1)


def _channel_masks(
    abs_btc: torch.Tensor,
    *,
    skip_first_token: bool,
    std_k: float,
) -> dict[str, torch.Tensor]:
    if skip_first_token:
        if int(abs_btc.shape[1]) < 2:
            raise ValueError("skip_first_token needs at least two token rows.")
        tip = abs_btc[:, 1:]
    else:
        tip = abs_btc
    amax = tip.amax(dim=1)
    return {
        "mad": _mad_select_batch(amax),
        "spike": _spike_mask(
            abs_btc, skip_first_token=skip_first_token, std_k=std_k
        ),
    }


def _pair_mask(sample_ids: torch.Tensor, *, scope: str) -> torch.Tensor:
    """Boolean ``(N, N)`` of pairs used for persist."""
    if scope not in ("sample", "noise", "sample_fixed_noise"):
        raise ValueError(
            f"scope must be 'sample', 'noise', or 'sample_fixed_noise', got {scope!r}."
        )
    n = int(sample_ids.shape[0])
    sid = sample_ids.to(dtype=torch.int64).view(-1, 1)
    same = sid == sid.transpose(0, 1)
    eye = torch.eye(n, dtype=torch.bool, device=sample_ids.device)
    if scope == "sample":
        return ~same
    if scope == "noise":
        return same & ~eye
    return ~same


def _mean_persist(
    masks: torch.Tensor,
    sample_ids: torch.Tensor,
    *,
    scope: str = "sample",
) -> torch.Tensor:
    """Mean ``|Si∩Sj|/|Si|`` over the pairs allowed by ``scope``. Stays on device."""
    if masks.ndim != 2:
        raise ValueError(f"masks must be (N, C), got {tuple(masks.shape)}.")
    if sample_ids.ndim != 1 or int(sample_ids.shape[0]) != int(masks.shape[0]):
        raise ValueError(
            "sample_ids must be (N,) matching masks, "
            f"got {tuple(sample_ids.shape)} vs N={int(masks.shape[0])}."
        )
    m = masks.to(dtype=torch.float32)
    overlap = m @ m.transpose(0, 1)
    size = m.sum(dim=1).clamp_min(1.0)
    persist = overlap / size.unsqueeze(1)
    diff = _pair_mask(sample_ids.to(device=masks.device), scope=scope)
    picked = persist.to(dtype=torch.float64)[diff]
    if int(picked.numel()) == 0:
        return persist.new_tensor(float("nan"), dtype=torch.float64)
    return picked.mean()


def _site_stats(
    masks: torch.Tensor,
    sample_ids: torch.Tensor,
    *,
    scope: str = "sample",
) -> dict[str, torch.Tensor]:
    if masks.ndim != 2:
        raise ValueError(f"masks must be (N, C), got {tuple(masks.shape)}.")
    n_fwd = masks.new_tensor(float(masks.shape[0]), dtype=torch.float64)
    per = masks.sum(dim=1).to(dtype=torch.float64)
    freq = masks.to(dtype=torch.float64).sum(dim=0)
    return {
        "n": per.mean(),
        "union": masks.any(dim=0).to(dtype=torch.float64).sum(),
        "persist": _mean_persist(masks, sample_ids, scope=scope),
        "n_fwd": n_fwd,
        "n_channels": masks.new_tensor(float(masks.shape[1]), dtype=torch.float64),
        "freq": freq,
    }


def _freq_curve(freq: torch.Tensor, n_fwd: torch.Tensor, *, n_grid: int = FREQ_GRID) -> torch.Tensor:
    """Sorted appearance rate resampled onto ``[0, 1]`` channel-rank fraction."""
    if freq.ndim != 1 or int(freq.numel()) < 1:
        raise ValueError(f"freq must be a non-empty 1D tensor, got {tuple(freq.shape)}.")
    rate = freq.to(dtype=torch.float64) / n_fwd.to(dtype=torch.float64).clamp_min(1.0)
    sorted_rate = rate.sort(descending=True).values
    width = int(sorted_rate.numel())
    grid = torch.linspace(0, 1, int(n_grid), device=freq.device, dtype=torch.float64)
    src = torch.linspace(0, 1, width, device=freq.device, dtype=torch.float64)
    idx = torch.searchsorted(src, grid).clamp(max=width - 1)
    return sorted_rate[idx]


def _verdict(mean_n: float, mean_union: float, persist: float) -> str:
    if not math.isfinite(mean_n) or mean_n <= 0.0:
        return "no_outliers"
    if not math.isfinite(persist):
        return "undefined"
    if mean_union <= UNION_MULT * mean_n and persist >= PERSIST_FIXED:
        return "basically_fixed"
    return "not_fixed"


def _collect_masks(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    num_steps: int,
    expected_tokens: int,
    skip_first_token: bool,
    std_k: float,
    microbatch_size: int,
) -> tuple[dict[str, dict[str, torch.Tensor]], torch.Tensor]:
    num_samples = len(batches)
    n_fwd = num_samples * int(noise_ensemble_k)
    device = next(adapter.engine.entry.model.parameters()).device
    widths = clipfit._widths(targets)
    buffers = {
        view: {
            name: torch.zeros(
                n_fwd, num_steps, int(widths[name]), dtype=torch.bool, device=device
            )
            for name, _ in targets
        }
        for view in VIEWS
    }
    sample_ids = torch.arange(num_samples, device=device, dtype=torch.int64).repeat_interleave(
        int(noise_ensemble_k)
    )
    current_step: list[int | None] = [None]
    live_batch_size: list[int] = [1]
    live_rows: list[torch.Tensor | None] = [None]
    pairs = list(enumerate(batches))

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            if live_rows[0] is None:
                raise RuntimeError("live row indices were not set.")
            abs_btc = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=live_batch_size[0],
                n_tokens=expected_tokens,
                width=width,
            ).abs()
            masks = _channel_masks(
                abs_btc, skip_first_token=skip_first_token, std_k=std_k
            )
            step = current_step[0]
            rows = live_rows[0]
            for view in VIEWS:
                buffers[view][name][rows, step] = masks[view]
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    try:
        for chunk in rmse_tool._chunks(pairs, microbatch_size):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            live_batch_size[0] = len(chunk_obs)
            for noise_index in range(int(noise_ensemble_k)):
                rows = [
                    int(sample) * int(noise_ensemble_k) + int(noise_index)
                    for sample in chunk_idx
                ]
                live_rows[0] = torch.tensor(rows, device=device, dtype=torch.int64)
                print(
                    f"[collect {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples={chunk_idx[0]}..{chunk_idx[-1]}",
                    flush=True,
                )
                request = rmse_tool._make_request(
                    adapter, chunk_obs, chunk_idx, noise_index
                )
                current_step[0] = None
                _ = rmse_tool._run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()
    return buffers, sample_ids


def _score_all(
    buffers: dict[str, dict[str, torch.Tensor]],
    sample_ids: torch.Tensor,
    targets: list[tuple[str, torch.nn.Module]],
    num_steps: int,
    *,
    persist_scope: str,
    noise_ensemble_k: int,
) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {view: [] for view in VIEWS}
    for view in VIEWS:
        for name, _module in targets:
            kind = matched._layer_kind(name)
            layer_idx = matched._layer_idx(name)
            buf = buffers[view][name]
            for step in range(num_steps):
                stats = _site_stats_for_scope(
                    buf[:, step],
                    sample_ids,
                    scope=persist_scope,
                    noise_ensemble_k=noise_ensemble_k,
                )
                rows[view].append(
                    {
                        "layer": name,
                        "layer_idx": layer_idx,
                        "kind": kind,
                        "step": step,
                        "n": stats["n"],
                        "union": stats["union"],
                        "persist": stats["persist"],
                        "n_channels": stats["n_channels"],
                        "curve": stats["curve"],
                    }
                )
    return rows


def _mean_stat_dict(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not parts:
        raise ValueError("Need at least one sample slice to average.")
    out = {
        key: torch.stack([part[key] for part in parts]).mean()
        for key in ("n", "union", "persist", "n_fwd", "n_channels")
    }
    curves = torch.stack(
        [_freq_curve(part["freq"], part["n_fwd"]) for part in parts]
    )
    out["curve"] = curves.mean(dim=0)
    return out


def _site_stats_for_scope(
    masks: torch.Tensor,
    sample_ids: torch.Tensor,
    *,
    scope: str,
    noise_ensemble_k: int,
) -> dict[str, torch.Tensor]:
    if scope == "sample":
        stats = _site_stats(masks, sample_ids, scope="sample")
        stats["curve"] = _freq_curve(stats["freq"], stats["n_fwd"])
        return stats
    k = int(noise_ensemble_k)
    n_fwd = int(masks.shape[0])
    if n_fwd % k != 0:
        raise RuntimeError(
            f"forward count {n_fwd} is not divisible by noise-ensemble-k={k}."
        )
    n_samples = n_fwd // k
    if scope == "noise":
        if k < 2:
            raise ValueError("noise persist needs noise-ensemble-k >= 2.")
        parts = []
        for sample in range(n_samples):
            sl = slice(sample * k, (sample + 1) * k)
            parts.append(_site_stats(masks[sl], sample_ids[sl], scope="noise"))
        return _mean_stat_dict(parts)
    if scope != "sample_fixed_noise":
        raise ValueError(f"unknown persist scope {scope!r}.")
    if n_samples < 2:
        raise ValueError("sample_fixed_noise persist needs at least 2 samples.")
    parts = []
    for noise_index in range(k):
        sl = slice(noise_index, n_fwd, k)
        parts.append(_site_stats(masks[sl], sample_ids[sl], scope="sample"))
    return _mean_stat_dict(parts)


def _to_cpu_rows(gpu_rows: list[dict]) -> list[dict]:
    keys = ("n", "union", "persist", "n_channels")
    stacked = {
        key: torch.stack([row[key] for row in gpu_rows]).detach().to(device="cpu")
        for key in keys
    }
    curves = torch.stack([row["curve"] for row in gpu_rows]).detach().to(device="cpu")
    out = []
    for i, row in enumerate(gpu_rows):
        item = {
            "layer": row["layer"],
            "layer_idx": int(row["layer_idx"]),
            "kind": row["kind"],
            "step": int(row["step"]),
            "n": float(stacked["n"][i].item()),
            "union": float(stacked["union"][i].item()),
            "persist": float(stacked["persist"][i].item()),
            "n_channels": float(stacked["n_channels"][i].item()),
            "curve": curves[i].numpy(),
        }
        item["union_over_n"] = (
            item["union"] / item["n"] if item["n"] > 0.0 else float("nan")
        )
        item["never_selected_pct"] = _never_selected_pct(
            item["union"], item["n_channels"]
        )
        out.append(item)
    return out


def _never_selected_pct(union: float, n_channels: float) -> float:
    """Percent of channels never selected on this (linear, step) site."""
    width = float(n_channels)
    if width <= 0.0:
        return float("nan")
    return 100.0 * (width - float(union)) / width


def _never_selected_summary(rows: list[dict]) -> dict[str, float]:
    """Mean / min / max of per-site never-selected percentages."""
    if not rows:
        nan = float("nan")
        return {"mean": nan, "min": nan, "max": nan, "n_sites": 0.0}
    pcts = np.array([row["never_selected_pct"] for row in rows], dtype=np.float64)
    return {
        "mean": float(pcts.mean()),
        "min": float(pcts.min()),
        "max": float(pcts.max()),
        "n_sites": float(len(rows)),
    }


def _mean_fields(rows: list[dict]) -> dict[str, float]:
    if not rows:
        nan = float("nan")
        return {
            "n": nan,
            "union": nan,
            "persist": nan,
            "union_over_n": nan,
            "n_sites": 0.0,
        }
    n = float(np.mean([row["n"] for row in rows]))
    union = float(np.mean([row["union"] for row in rows]))
    persist = float(np.mean([row["persist"] for row in rows]))
    return {
        "n": n,
        "union": union,
        "persist": persist,
        "union_over_n": union / n if n > 0.0 else float("nan"),
        "n_sites": float(len(rows)),
    }


def _write_site_csv(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "layer",
        "layer_idx",
        "kind",
        "step",
        "n",
        "union",
        "union_over_n",
        "persist",
        "n_channels",
        "never_selected_pct",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _write_summary(
    path: Path,
    *,
    model: str,
    num_samples: int,
    noise_ensemble_k: int,
    layers: int,
    skip_first_token: bool,
    persist_scope: str,
    by_view: dict[str, list[dict]],
) -> None:
    persist_line = {
        "sample": "persist = P(still selected on a different sample | selected now)",
        "noise": "persist = P(still selected on a different noise, same sample | selected now)",
        "sample_fixed_noise": "persist = P(still selected on a different sample, same noise | selected now)",
    }[persist_scope]
    union_line = {
        "sample": "N = union of selected channels across samples",
        "noise": "N = union of selected channels across noises of one sample (then mean over samples)",
        "sample_fixed_noise": "N = union of selected channels across samples of one noise (then mean over noises)",
    }[persist_scope]
    lines = [
        f"model={model}",
        f"samples={num_samples} noises={noise_ensemble_k} layers={layers} "
        f"skip_first_token={skip_first_token} persist_scope={persist_scope}",
        "n = mean selected channels per forward",
        union_line,
        persist_line,
        f"basically_fixed if N<= {UNION_MULT:g} n and persist>= {PERSIST_FIXED:g}",
        "never% = channels never selected on that linear x denoise step / C",
        "",
    ]
    for view, rows in by_view.items():
        overall = _mean_fields(rows)
        never = _never_selected_summary(rows)
        label = VIEW_LABELS.get(view, view)
        lines.append(label + ":")
        lines.append(
            f"  overall  n={overall['n']:.2f}  N={overall['union']:.2f}  "
            f"N/n={overall['union_over_n']:.2f}  persist={overall['persist']:.3f}  "
            f"verdict={_verdict(overall['n'], overall['union'], overall['persist'])}"
        )
        lines.append(
            f"  never-selected %  mean={never['mean']:.2f}  "
            f"min={never['min']:.2f}  max={never['max']:.2f}  "
            f"sites={never['n_sites']:.0f}"
        )
        kinds = sorted({row["kind"] for row in rows}, key=matched.KIND_ORDER.index)
        for kind in kinds:
            part = _mean_fields([row for row in rows if row["kind"] == kind])
            kind_never = _never_selected_summary(
                [row for row in rows if row["kind"] == kind]
            )
            lines.append(
                f"  {kind:14s} n={part['n']:.2f}  N={part['union']:.2f}  "
                f"N/n={part['union_over_n']:.2f}  persist={part['persist']:.3f}  "
                f"{_verdict(part['n'], part['union'], part['persist'])}"
            )
            lines.append(
                f"  {kind:14s} never% mean={kind_never['mean']:.2f}  "
                f"min={kind_never['min']:.2f}  max={kind_never['max']:.2f}"
            )
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _plot_freq(by_view: dict[str, list[dict]], path: Path, *, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.linspace(0.0, 1.0, FREQ_GRID)
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    for view, rows in by_view.items():
        if not rows:
            continue
        mean_curve = np.mean(np.stack([row["curve"] for row in rows], axis=0), axis=0)
        ax.plot(
            grid,
            mean_curve,
            color=VIEW_COLORS.get(view, "#4C78A8"),
            linewidth=2.0,
            label=VIEW_LABELS.get(view, view),
        )
    ax.set_xlabel("channels sorted by how often they appear (rank fraction)")
    ax.set_ylabel("appearance rate")
    ax.set_ylim(0.0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--noise-ensemble-k", type=int, default=4)
    parser.add_argument(
        "--persist-scope",
        choices=("sample", "noise", "sample_fixed_noise"),
        default="sample",
        help=(
            "sample: different observations (any noise). "
            "noise: same observation, different diffusion noise. "
            "sample_fixed_noise: different observations, same diffusion noise."
        ),
    )
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--embodiment-tag", default=None)
    parser.add_argument("--processor-model-name-or-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.num_samples < 1:
        raise ValueError("num-samples must be >= 1.")
    if args.persist_scope in ("sample", "sample_fixed_noise") and args.num_samples < 2:
        raise ValueError("Need at least 2 samples to compare across samples.")
    if args.noise_ensemble_k < 1:
        raise ValueError("noise-ensemble-k must be >= 1.")
    if args.persist_scope == "noise" and args.noise_ensemble_k < 2:
        raise ValueError("Need at least 2 noises to compare across noises.")
    if args.microbatch_size < 1:
        raise ValueError("microbatch-size must be >= 1.")
    if float(args.outlier_std_k) <= 0.0:
        raise ValueError("outlier-std-k must be > 0.")
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    microbatch = min(int(args.microbatch_size), int(args.num_samples))
    adapter = clipfit._adapter_from_args(args, max_batch_size=microbatch)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, args.layer_regex, config=config)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"Calibration produced {len(batches)} samples, expected {args.num_samples}."
        )
    install_per_sample_calibration_noise(
        adapter,
        build_seed=args.build_seed,
        noise_ensemble_k=args.noise_ensemble_k,
    )
    skip_first_token = args.model == "groot_n17"
    print(
        f"model={args.model} layers={len(targets)} steps={runtime.num_steps} "
        f"tokens={runtime.n_tokens} skip_first={skip_first_token} "
        f"samples=0..{args.num_samples - 1} noises={args.noise_ensemble_k} "
        f"persist_scope={args.persist_scope} microbatch={microbatch}",
        flush=True,
    )
    buffers, sample_ids = _collect_masks(
        adapter,
        targets,
        batches,
        noise_ensemble_k=args.noise_ensemble_k,
        num_steps=runtime.num_steps,
        expected_tokens=runtime.n_tokens,
        skip_first_token=skip_first_token,
        std_k=args.outlier_std_k,
        microbatch_size=microbatch,
    )
    gpu_rows = _score_all(
        buffers,
        sample_ids,
        targets,
        runtime.num_steps,
        persist_scope=args.persist_scope,
        noise_ensemble_k=args.noise_ensemble_k,
    )
    by_view = {view: _to_cpu_rows(gpu_rows[view]) for view in VIEWS}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        _write_site_csv(by_view[view], args.output_dir / f"by_site_{view}.csv")
    _write_summary(
        args.output_dir / "summary.txt",
        model=args.model,
        num_samples=args.num_samples,
        noise_ensemble_k=args.noise_ensemble_k,
        layers=len(targets),
        skip_first_token=skip_first_token,
        persist_scope=args.persist_scope,
        by_view=by_view,
    )
    _plot_freq(
        by_view,
        args.output_dir / "appearance_rate.png",
        title=(
            f"{args.model} outlier-channel appearance  "
            f"n={args.num_samples} k={args.noise_ensemble_k} "
            f"scope={args.persist_scope}"
        ),
    )
    mad = _mean_fields(by_view["mad"])
    spike = _mean_fields(by_view["spike"])
    mad_never = _never_selected_summary(by_view["mad"])
    spike_never = _never_selected_summary(by_view["spike"])
    print(
        f"MAD n={mad['n']:.2f} N={mad['union']:.2f} N/n={mad['union_over_n']:.2f} "
        f"persist={mad['persist']:.3f} {_verdict(mad['n'], mad['union'], mad['persist'])}",
        flush=True,
    )
    print(
        f"MAD never-selected %  mean={mad_never['mean']:.2f}  "
        f"min={mad_never['min']:.2f}  max={mad_never['max']:.2f}",
        flush=True,
    )
    print(
        f"spike n={spike['n']:.2f} N={spike['union']:.2f} N/n={spike['union_over_n']:.2f} "
        f"persist={spike['persist']:.3f} {_verdict(spike['n'], spike['union'], spike['persist'])}",
        flush=True,
    )
    print(
        f"spike never-selected %  mean={spike_never['mean']:.2f}  "
        f"min={spike_never['min']:.2f}  max={spike_never['max']:.2f}",
        flush=True,
    )
    print(f"wrote {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
