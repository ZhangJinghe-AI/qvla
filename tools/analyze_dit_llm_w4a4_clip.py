#!/usr/bin/env python
"""W4A4 LLM+DiT screen: clip only, no rotation and no SmoothQuant.

Every LLM and DiT expert linear weight is int4. Every activation into those
linears is int4, on every token and every denoise step. The only difference
between methods is the clip that sets the shared scale:

* per token, or per 16 channels, the unclipped scale is the group max
* the clip searches thresholds and keeps one only when it strictly lowers the
  squared error of that quantizer, weighted by how much each input channel
  moves the linear output (weight-column energy, or activation energy for a
  weight clip)

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_llm_w4a4_clip.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/dit_llm_w4a4_clip_v1
"""

from __future__ import annotations

import argparse
import csv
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
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.quantize import (  # noqa: E402
    _int_fp_dequantize,
    rtn_quantize,
    symmetric_quant_range,
)
from qvla.runtime.wrap import list_target_modules  # noqa: E402

QMIN, QMAX = symmetric_quant_range(4)
WEIGHT_GROUP = 128
ACT_BLOCK = 16
IO_SUFFIXES = (
    "action_in_proj",
    "action_out_proj",
    "time_mlp_in",
    "time_mlp_out",
)


@dataclass(frozen=True)
class Method:
    name: str
    weight: str
    activation: str  # token | block | channel
    act_clip: bool
    scopes: tuple[str, ...]


METHODS: tuple[Method, ...] = (
    Method("both_blk", "rtn", "block", False, ("llm", "dit", "dit_io")),
    Method("dit_blk", "rtn", "block", False, ("dit", "dit_io")),
    Method("llm_blk", "rtn", "block", False, ("llm",)),
    Method("both_blk_actclip", "rtn", "block", True, ("llm", "dit", "dit_io")),
    Method("both_ch", "rtn", "channel", False, ("llm", "dit", "dit_io")),
)


def _int_cost(values: torch.Tensor, threshold: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """Squared quant error of clipping ``values`` to ``threshold``, weighted by ``energy``."""
    scale = (threshold / float(QMAX)).clamp_min(1e-12)
    clipped = values.clamp(-threshold, threshold)
    recon = torch.round(clipped / scale).clamp(QMIN, QMAX) * scale
    return ((recon - values).square() * energy).sum(dim=-1)


def _improve(cost: torch.Tensor, best: torch.Tensor) -> torch.Tensor:
    return cost < best - 1e-5 * best.clamp_min(1e-8)


def _token_candidates(mag: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    """Geometric thresholds from the median up to the max, plus the second max."""
    second = mag.topk(k=2, dim=-1).values[..., 1:2].clamp_min(1e-12)
    lo = mag.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
    hi = amax.clamp_min(1e-12)
    frac = torch.tensor([0.05, 0.1, 0.2, 0.4, 0.7, 1.0], device=mag.device, dtype=mag.dtype)
    grid = lo * (hi / lo).clamp_min(1.0).pow(frac.view(*([1] * (mag.ndim - 1)), -1))
    return torch.cat([grid, second, hi], dim=-1)


def _search_threshold(values: torch.Tensor, energy: torch.Tensor, *, clip: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(threshold, group_max)``. Threshold equals the max when ``clip`` is off."""
    mag = values.abs()
    amax = mag.amax(dim=-1, keepdim=True).clamp_min(1e-12)
    if not clip:
        return amax, amax
    best_t = amax
    best_cost = _int_cost(values, amax, energy)
    width = int(values.shape[-1])
    if width > WEIGHT_GROUP:
        candidate_values = _token_candidates(mag, amax)
        thresholds = [candidate_values[..., index : index + 1] for index in range(int(candidate_values.shape[-1]))]
    else:
        thresholds = [mag[..., index : index + 1].clamp_min(1e-12) for index in range(width)]
    for threshold in thresholds:
        cost = _int_cost(values, threshold, energy)
        better = _improve(cost, best_cost)
        best_cost = torch.where(better, cost, best_cost)
        best_t = torch.where(better.unsqueeze(-1), threshold, best_t)
    return best_t, amax


def _apply_threshold(values: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    scale = (threshold / float(QMAX)).clamp_min(1e-12)
    clipped = values.clamp(-threshold, threshold)
    return torch.round(clipped / scale).clamp(QMIN, QMAX) * scale


def _rank_sum(mag: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """Sum, over groups, of the energy-rank of the max-magnitude element."""
    index = mag.argmax(dim=-1, keepdim=True)
    expanded = energy.expand(*mag.shape)
    chosen = expanded.gather(dim=-1, index=index)
    rank = (expanded <= chosen).to(dtype=torch.float32).mean(dim=-1)
    return rank.sum()


def quantize_per_channel(values: torch.Tensor) -> torch.Tensor:
    """Int4 with one scale per input channel, shared by every token in this call."""
    flat = values.reshape(-1, int(values.shape[-1])).float()
    scale = flat.abs().amax(dim=0, keepdim=True).clamp_min(1e-12) / float(QMAX)
    recon = torch.round(flat / scale).clamp(QMIN, QMAX) * scale
    return recon.reshape(values.shape).to(dtype=values.dtype)


def quantize_shared_int4(
    values: torch.Tensor,
    energy: torch.Tensor,
    *,
    block: int | None,
    clip: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Int4 with one scale per token, or per block. Optional output-weighted clip.

    ``values`` is ``(..., C)`` and ``energy`` is ``(C,)``. Returns the
    dequantized tensor plus fire count, group count, energy-rank sum, and
    scale-ratio sum. A group fires when the chosen threshold is below its max.
    """
    if values.shape[-1] != energy.shape[0] or energy.ndim != 1:
        raise ValueError(
            f"energy must be ({values.shape[-1]},), got {tuple(energy.shape)} "
            f"for values {tuple(values.shape)}."
        )
    flat = values.reshape(-1, int(values.shape[-1])).float()
    importance = energy.to(device=flat.device, dtype=torch.float32)
    if block is None:
        grouped = flat.unsqueeze(1)
        grouped_energy = importance.view(1, 1, -1)
    else:
        if int(flat.shape[-1]) % int(block) != 0:
            raise ValueError(
                f"C={int(flat.shape[-1])} is not divisible by block={block}."
            )
        if int(block) < 2:
            raise ValueError(f"block must be >= 2, got {block}.")
        groups = int(flat.shape[-1]) // int(block)
        grouped = flat.reshape(int(flat.shape[0]), groups, int(block))
        grouped_energy = importance.reshape(1, groups, int(block))
    threshold, group_max = _search_threshold(grouped, grouped_energy, clip=clip)
    recon = _apply_threshold(grouped, threshold)
    fired = (threshold < group_max * (1.0 - 1e-3)).to(dtype=torch.float32).sum()
    groups = torch.tensor(float(threshold.numel()), device=flat.device, dtype=torch.float32)
    rank_sum = _rank_sum(grouped.abs(), grouped_energy)
    scale_sum = (threshold / group_max).sum()
    restored = recon.reshape(flat.shape).reshape(values.shape).to(dtype=values.dtype)
    return restored, fired, groups, rank_sum, scale_sum


def clip_weight_groups(weight: torch.Tensor, channel_energy: torch.Tensor, group: int = WEIGHT_GROUP) -> torch.Tensor:
    """Clip each int4 weight group to the threshold that lowers weighted quant error.

    ``channel_energy`` is ``(K,)`` and should be the activation second moment.
    Columns that barely move the output can be pulled down so they stop setting
    the group scale. The returned tensor still has ``weight.dtype``.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be (N, K), got {tuple(weight.shape)}.")
    if channel_energy.shape != (weight.shape[1],):
        raise ValueError(
            f"channel energy must be ({weight.shape[1]},), got {tuple(channel_energy.shape)}."
        )
    if group < 2:
        raise ValueError(f"group must be >= 2, got {group}.")
    out, inn = weight.shape
    if inn % group != 0:
        raise ValueError(f"K={inn} is not divisible by group={group}.")
    values = weight.detach().float().reshape(out, inn // group, group)
    energy = channel_energy.detach().float().reshape(1, inn // group, group)
    threshold, _group_max = _search_threshold(values, energy, clip=True)
    clipped = values.clamp(-threshold, threshold)
    return clipped.reshape(out, inn).to(dtype=weight.dtype)


def weight_group_for(in_features: int) -> int:
    """Largest power-of-two group at most 128 that divides ``in_features``."""
    if in_features < 1:
        raise ValueError(f"in_features must be >= 1, got {in_features}.")
    group = WEIGHT_GROUP
    while group > 1 and in_features % group != 0:
        group //= 2
    if in_features % group != 0:
        return in_features
    return group


def dequantize_int4(weight: torch.Tensor) -> torch.Tensor:
    """RTN int4, group 128 when it divides K, otherwise the largest divisor."""
    group = weight_group_for(int(weight.shape[1]))
    packed = rtn_quantize(
        weight.detach(),
        group_size=group,
        weight_bits=4,
        weight_format="int",
    )
    values = _int_fp_dequantize(
        packed.qweight,
        packed.weight_scale,
        packed.group_size,
        weight_format="int",
    )
    return values.to(dtype=weight.dtype)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05",), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--fit-samples", type=int, default=4)
    parser.add_argument("--fit-pool", type=int, default=80)
    parser.add_argument("--eval-start", type=int, default=80)
    parser.add_argument("--eval-count", type=int, default=16)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _install_weights(targets, table: dict[str, torch.Tensor]) -> None:
    for name, module in targets:
        module.weight.data.copy_(table[name])


def _refresh_time_schedule(adapter) -> None:
    """Rebuild the baked time-MLP table and AdaRMS modulations in place.

    ``embed_time`` runs once at setup. The expert CUDA graph reads the
    modulation tables, so a later 4-bit time MLP only takes effect if those
    tables are copied back into the captured storage.
    """
    scheduler = adapter.engine.entry.scheduler
    table = scheduler.time_emb_table
    if table is None:
        raise RuntimeError("time embedding table is not built.")
    steps = int(table.shape[0])
    timesteps = 1.0 + torch.arange(steps, device=table.device, dtype=torch.float32) * (-1.0 / steps)
    fresh = scheduler.model.heads.embed_time(timesteps)
    if fresh.shape != table.shape:
        raise RuntimeError(
            f"time embedding shape {tuple(fresh.shape)} != table {tuple(table.shape)}."
        )
    table.copy_(fresh.to(dtype=table.dtype))
    scheduler.expert_runner._build_modulation_tables()


def _extra_linears(model: torch.nn.Module, seen: set[str]) -> list[tuple[str, str, torch.nn.Module]]:
    found = []
    for name, module in model.named_modules():
        if name in seen or not name.endswith(IO_SUFFIXES):
            continue
        weight = getattr(module, "weight", None)
        if not torch.is_tensor(weight) or weight.ndim != 2:
            continue
        found.append((name, "dit_io", module))
    return found


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    from analyze_dit_budget_clip import select_fit_indices

    fit_index = select_fit_indices(int(args.fit_samples), int(args.fit_pool))
    eval_indices = list(range(int(args.eval_start), int(args.eval_start) + int(args.eval_count)))
    if set(fit_index) & set(eval_indices):
        raise ValueError("fit and eval samples overlap.")
    microbatch = min(int(args.microbatch_size), len(eval_indices))
    n_load = max(eval_indices[-1], fit_index[-1]) + 1
    adapter = clipfit._adapter_from_args(args, max_batch_size=microbatch)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    listed = list_target_modules(model, config)
    listed.extend(_extra_linears(model, {name for name, _scope, _module in listed}))
    targets = [(name, module) for name, _scope, module in listed]
    scopes = {name: scope for name, scope, module in listed}
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)
    fp_weights = {name: module.weight.detach().clone() for name, module in targets}
    widths = {name: int(weight.shape[1]) for name, weight in fp_weights.items()}
    print(
        "layers "
        + " ".join(
            f"{scope}={sum(1 for item in scopes.values() if item == scope)}"
            for scope in ("llm", "dit", "dit_io")
        )
        + f" fit={fit_index} eval={eval_indices[0]}..{eval_indices[-1]}",
        flush=True,
    )

    device = fp_weights[targets[0][0]].device
    second = {name: torch.zeros(width, dtype=torch.float32, device=device) for name, width in widths.items()}
    rows = {name: 0 for name in widths}
    collect = [True]

    def make_collect_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if not collect[0] or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = inputs[0]
            if int(live.shape[-1]) != width:
                raise RuntimeError(
                    f"{name} activation last dim {int(live.shape[-1])} != {width}."
                )
            flat = live.detach().float().reshape(-1, width)
            second[name] += flat.square().sum(dim=0)
            rows[name] += int(flat.shape[0])
            return None

        return hook

    def step_setter(step):
        del step

    handles = [module.register_forward_pre_hook(make_collect_hook(name)) for name, module in targets]
    try:
        fit_pairs = [(index, batches[index]) for index in fit_index]
        for chunk in screen._chunks(fit_pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            print(f"[energy] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            screen._run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()
    missing = [name for name, count in rows.items() if count < 1 and "time_mlp" not in name]
    if missing:
        raise RuntimeError(f"no activations collected for {missing[:5]}")
    act_energy = {
        name: second[name] / float(rows[name]) if rows[name] else torch.ones_like(second[name])
        for name in second
    }

    prepared = {"rtn": {name: dequantize_int4(weight) for name, weight in fp_weights.items()}}
    column_energy = {
        name: prepared["rtn"][name].detach().float().square().sum(dim=0) for name in prepared["rtn"]
    }
    del act_energy

    mode: list[Method | None] = [None]
    sums = {method.name: 0.0 for method in METHODS}
    counts = {method.name: 0 for method in METHODS}
    scope_names = ("llm", "dit", "dit_io")
    stat_fire = {
        (method.name, scope): torch.zeros((), device=device)
        for method in METHODS
        for scope in scope_names
    }
    stat_groups = {
        (method.name, scope): torch.zeros((), device=device)
        for method in METHODS
        for scope in scope_names
    }
    stat_rank = {
        (method.name, scope): torch.zeros((), device=device)
        for method in METHODS
        for scope in scope_names
    }
    stat_scale = {
        (method.name, scope): torch.zeros((), device=device)
        for method in METHODS
        for scope in scope_names
    }
    pairs = [(index, batches[index]) for index in eval_indices]
    collect[0] = False

    def make_eval_hook(name: str):
        width = widths[name]
        scope = scopes[name]

        def hook(_module, inputs):
            method = mode[0]
            if method is None or scope not in method.scopes or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = inputs[0]
            if int(live.shape[-1]) != width:
                raise RuntimeError(
                    f"{name} activation last dim {int(live.shape[-1])} != {width}."
                )
            if method.activation == "channel":
                return (quantize_per_channel(live),) + tuple(inputs[1:])
            block = None if method.activation == "token" else ACT_BLOCK
            edited, fired, groups, rank_sum, scale_sum = quantize_shared_int4(
                live,
                column_energy[name],
                block=block,
                clip=method.act_clip,
            )
            key = (method.name, scope)
            stat_fire[key] += fired
            stat_groups[key] += groups
            stat_rank[key] += rank_sum
            stat_scale[key] += scale_sum
            return (edited,) + tuple(inputs[1:])

        return hook

    handles = [module.register_forward_pre_hook(make_eval_hook(name)) for name, module in targets]
    checked = False
    try:
        for chunk in screen._chunks(pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            _install_weights(targets, fp_weights)
            mode[0] = None
            _refresh_time_schedule(adapter)
            print(f"[eval fp] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            reference = screen._slice_actions(
                screen._run_engine(adapter, request, step_setter),
                batch_size=len(chunk_obs),
                horizon=runtime.action_horizon,
                action_dim=runtime.action_dim,
                device=runtime.device,
            )
            if not checked:
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                again = screen._slice_actions(
                    screen._run_engine(adapter, request, step_setter),
                    batch_size=len(chunk_obs),
                    horizon=runtime.action_horizon,
                    action_dim=runtime.action_dim,
                    device=runtime.device,
                )
                identity = float(screen._action_parts(again, reference)[0].mean().item())
                print(f"[identity] repeat fp action RMSE={identity:.6g}", flush=True)
                if identity > 1e-3:
                    raise RuntimeError(
                        f"Repeat full-precision forward is not stable (RMSE={identity:.6g})."
                    )
                checked = True
            for method in METHODS:
                print(f"[eval {method.name}] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
                _install_weights(targets, fp_weights)
                _install_weights(
                    [(name, module) for name, module in targets if scopes[name] in method.scopes],
                    prepared["rtn"],
                )
                mode[0] = method
                _refresh_time_schedule(adapter)
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                pred = screen._slice_actions(
                    screen._run_engine(adapter, request, step_setter),
                    batch_size=len(chunk_obs),
                    horizon=runtime.action_horizon,
                    action_dim=runtime.action_dim,
                    device=runtime.device,
                )
                score = screen._action_parts(pred, reference)[0]
                sums[method.name] += float(score.sum().item())
                counts[method.name] += int(score.numel())
    finally:
        _install_weights(targets, fp_weights)
        for handle in handles:
            handle.remove()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "action_rmse.csv"
    fields = ("method", "action_rmse", "act_fire", "scale_ratio", "argmax_energy_rank")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            fire = sum(float(stat_fire[(method.name, scope)].item()) for scope in scope_names)
            groups = sum(float(stat_groups[(method.name, scope)].item()) for scope in scope_names)
            rank = sum(float(stat_rank[(method.name, scope)].item()) for scope in scope_names)
            scale = sum(float(stat_scale[(method.name, scope)].item()) for scope in scope_names)
            rmse = sums[method.name] / max(counts[method.name], 1)
            row = {
                "method": method.name,
                "action_rmse": rmse,
                "act_fire": fire / max(groups, 1.0),
                "scale_ratio": scale / max(groups, 1.0),
                "argmax_energy_rank": rank / max(groups, 1.0),
            }
            writer.writerow(row)
            print(
                f"{method.name}: action_rmse={rmse:.6g} fire={row['act_fire']:.4f} "
                f"scale_ratio={row['scale_ratio']:.4f} rank={row['argmax_energy_rank']:.4f}",
                flush=True,
            )
            for scope in scope_names:
                scope_groups = float(stat_groups[(method.name, scope)].item())
                if scope_groups <= 0:
                    continue
                print(
                    f"  {scope}: fire={float(stat_fire[(method.name, scope)].item()) / scope_groups:.4f} "
                    f"scale_ratio={float(stat_scale[(method.name, scope)].item()) / scope_groups:.4f} "
                    f"rank={float(stat_rank[(method.name, scope)].item()) / scope_groups:.4f}",
                    flush=True,
                )
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
