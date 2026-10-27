#!/usr/bin/env python
"""Sensitivity-budgeted DiT clip: shrink NVFP block scales without moving actions.

NVFP4's per-token scale is the max absolute value inside each 16-wide block.
A static per-channel mask, fit from the action Jacobian, marks low-sensitivity
channels. At runtime only those channels are capped, and only down to the
largest protected (high-sensitivity) value in the same block. High-sensitivity
coordinates are never modified, so the quantizer scale falls only when a
low-sensitivity spike was setting it.

The Jacobian is a Hutchinson estimate of ``||d action / d activation||`` on a
few calibration samples. Held-out samples then score each rule twice against
full-precision actions: clip alone, and clip followed by NVFP4 on that linear's
input (weights stay full precision).

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_budget_clip.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/dit_budget_clip_v1
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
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
from qvla.build.fisher import resolve_fisher_action_dim  # noqa: E402
from qvla.build.fisher.common import select_fisher_actions  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.quantize import nvfp4_quantize_activation  # noqa: E402

BLOCK = 16


@dataclass(frozen=True)
class Rule:
    """How to choose clippable channels and when a block is allowed to move."""

    name: str
    kind: str  # layer | within_block | all | oracle
    fraction: float
    ratio: float
    evaluate: bool


RULES: tuple[Rule, ...] = (
    Rule("all_r1", "all", 1.0, 1.0, False),
    Rule("layer25_r1", "layer", 0.25, 1.0, True),
    Rule("layer25_r2", "layer", 0.25, 2.0, True),
    Rule("layer10_r1", "layer", 0.10, 1.0, True),
    Rule("wb25_r2", "within_block", 0.25, 2.0, True),
    Rule("wb50_r4", "within_block", 0.50, 4.0, False),
    Rule("oracle25_r1", "oracle", 0.25, 1.0, False),
    Rule("oracle50_r1", "oracle", 0.50, 1.0, False),
)


@dataclass
class ClipStats:
    n_blocks: int = 0
    n_changed: int = 0
    n_cheap_argmax: int = 0
    sum_impact: float = 0.0
    sum_scale_before: float = 0.0
    sum_scale_after: float = 0.0
    sum_amax_cheap: float = 0.0

    def add(self, other: "ClipStats") -> None:
        self.n_blocks += other.n_blocks
        self.n_changed += other.n_changed
        self.n_cheap_argmax += other.n_cheap_argmax
        self.sum_impact += other.sum_impact
        self.sum_scale_before += other.sum_scale_before
        self.sum_scale_after += other.sum_scale_after
        self.sum_amax_cheap += other.sum_amax_cheap

    def row(self) -> dict[str, float]:
        before = self.sum_scale_before
        scale_ratio = self.sum_scale_after / before if before > 0.0 else float("nan")
        cheap_mass = self.sum_amax_cheap / before if before > 0.0 else float("nan")
        changed = self.n_changed / self.n_blocks if self.n_blocks else float("nan")
        return {
            "n_blocks": float(self.n_blocks),
            "n_changed": float(self.n_changed),
            "frac_changed": changed,
            "frac_amax_on_cheap_argmax": cheap_mass,
            "sum_impact": self.sum_impact,
            "scale_ratio": scale_ratio,
        }


def select_fit_indices(n_fit: int, pool: int) -> list[int]:
    """Evenly spaced indices in ``[0, pool)``."""
    if n_fit < 1 or pool < 1:
        raise ValueError(f"n_fit and pool must be >= 1, got {n_fit}, {pool}.")
    if n_fit > pool:
        raise ValueError(f"n_fit={n_fit} exceeds pool={pool}.")
    if n_fit == 1:
        return [0]
    indices = [int(round(i * (pool - 1) / (n_fit - 1))) for i in range(n_fit)]
    if len(set(indices)) != n_fit:
        raise RuntimeError(f"fit indices collided: {indices}.")
    if indices[0] != 0 or indices[-1] != pool - 1:
        raise RuntimeError(f"fit indices must span the pool, got {indices}.")
    return indices


def _low_count(n: int, fraction: float) -> int:
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}.")
    if n < 2:
        raise ValueError(f"need at least 2 channels, got {n}.")
    k = int(round(float(fraction) * n))
    if k < 1 or k >= n:
        raise ValueError(
            f"fraction={fraction} on n={n} selects k={k}; need 1 <= k < n."
        )
    return k


def layer_low_g_mask(mean_g: torch.Tensor, fraction: float) -> torch.Tensor:
    """True on the ``fraction`` lowest-sensitivity channels. ``mean_g`` is ``(C,)``."""
    if mean_g.ndim != 1:
        raise ValueError(f"mean_g must be (C,), got {tuple(mean_g.shape)}.")
    k = _low_count(int(mean_g.numel()), fraction)
    index = torch.topk(mean_g, k=k, largest=False).indices
    mask = torch.zeros(int(mean_g.numel()), dtype=torch.bool, device=mean_g.device)
    mask[index] = True
    return mask


def within_block_low_g_mask(
    mean_g: torch.Tensor, fraction: float, *, block: int = BLOCK
) -> torch.Tensor:
    """Lowest-sensitivity channels inside each ``block``-wide group."""
    if mean_g.ndim != 1:
        raise ValueError(f"mean_g must be (C,), got {tuple(mean_g.shape)}.")
    channels = int(mean_g.numel())
    if int(block) < 2 or channels % int(block) != 0:
        raise ValueError(f"C={channels} is not divisible by block={block} >= 2.")
    grouped = mean_g.reshape(-1, int(block))
    k = _low_count(int(block), fraction)
    index = torch.topk(grouped, k=k, dim=-1, largest=False).indices
    mask = torch.zeros_like(grouped, dtype=torch.bool)
    mask.scatter_(-1, index, True)
    return mask.reshape(-1)


def oracle_low_g_mask(
    sensitivity: torch.Tensor, fraction: float, *, block: int = BLOCK
) -> torch.Tensor:
    """Per-token within-block mask. ``sensitivity`` is ``(N, C)``."""
    if sensitivity.ndim != 2:
        raise ValueError(
            f"sensitivity must be (N, C), got {tuple(sensitivity.shape)}."
        )
    _n, channels = sensitivity.shape
    if int(block) < 2 or int(channels) % int(block) != 0:
        raise ValueError(f"C={channels} is not divisible by block={block} >= 2.")
    grouped = sensitivity.reshape(_n, -1, int(block))
    k = _low_count(int(block), fraction)
    index = torch.topk(grouped, k=k, dim=-1, largest=False).indices
    mask = torch.zeros_like(grouped, dtype=torch.bool)
    mask.scatter_(-1, index, True)
    return mask.reshape(_n, channels)


def _as_block_mask(
    clippable: torch.Tensor, n: int, n_blocks: int, block: int
) -> torch.Tensor:
    """Broadcast a ``(C,)`` or ``(N, C)`` mask to ``(N, n_blocks, block)``."""
    channels = n_blocks * block
    if clippable.shape == (channels,):
        return clippable.view(1, n_blocks, block).expand(n, n_blocks, block)
    if clippable.shape == (n, channels):
        return clippable.view(n, n_blocks, block)
    raise ValueError(
        f"clippable shape {tuple(clippable.shape)} does not match "
        f"(C,) or (N, C) with N={n}, C={channels}."
    )


def _capped_blocks(
    magnitude: torch.Tensor,
    clippable: torch.Tensor,
    *,
    ratio: float,
    block: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(new_magnitude, trigger, cheap_argmax)`` for ``(N, C)`` magnitudes.

    ``trigger`` and ``cheap_argmax`` are ``(N, n_blocks)`` bool tensors.
    A block moves only when its max exceeds ``ratio`` times the cap.
    The cap is the max protected magnitude, or the second max when every
    channel in the block is clippable.
    """
    if float(ratio) < 1.0:
        raise ValueError(f"ratio must be >= 1, got {ratio}.")
    if magnitude.ndim != 2:
        raise ValueError(f"magnitude must be (N, C), got {tuple(magnitude.shape)}.")
    n, channels = magnitude.shape
    if int(block) < 2 or int(channels) % int(block) != 0:
        raise ValueError(f"C={channels} is not divisible by block={block} >= 2.")
    if not bool(torch.isfinite(magnitude).all().item()):
        raise RuntimeError("clip magnitude has non-finite values.")
    n_blocks = int(channels) // int(block)
    blocks = magnitude.reshape(n, n_blocks, int(block))
    mask = _as_block_mask(clippable, n, n_blocks, int(block))
    protected = ~mask
    zeros = torch.zeros((), dtype=blocks.dtype, device=blocks.device)
    protected_max = torch.where(protected, blocks, zeros).amax(dim=-1)
    has_protected = protected.any(dim=-1)
    second = blocks.topk(k=2, dim=-1).values[..., 1]
    cap = torch.where(has_protected, protected_max, second)
    amax = blocks.amax(dim=-1)
    trigger = amax > float(ratio) * cap.clamp_min(1e-12)
    capped = torch.minimum(blocks, cap.unsqueeze(-1))
    updated = torch.where(mask, capped, blocks)
    new_blocks = torch.where(trigger.unsqueeze(-1), updated, blocks)
    local = blocks.argmax(dim=-1)
    cheap_argmax = torch.gather(mask, -1, local.unsqueeze(-1)).squeeze(-1)
    return new_blocks.reshape(n, channels), trigger, cheap_argmax


def clip_low_g_blocks(
    values: torch.Tensor,
    clippable: torch.Tensor,
    *,
    ratio: float,
    block: int = BLOCK,
) -> torch.Tensor:
    """Cap low-sensitivity entries. ``values`` is ``(..., C)`` and may be signed."""
    if values.ndim < 1:
        raise ValueError(f"values must have a channel dim, got {tuple(values.shape)}.")
    orig = values.shape
    flat = values.reshape(-1, int(orig[-1])).float()
    new_mag, _trigger, _cheap = _capped_blocks(
        flat.abs(), clippable.to(device=flat.device), ratio=ratio, block=block
    )
    out = flat.sign() * new_mag
    return out.reshape(orig).to(dtype=values.dtype)


def clip_block_stats(
    magnitude: torch.Tensor,
    sensitivity: torch.Tensor,
    clippable: torch.Tensor,
    *,
    ratio: float,
    block: int = BLOCK,
) -> ClipStats:
    """First-order action impact and NVFP scale change of one clip rule."""
    if magnitude.shape != sensitivity.shape or magnitude.ndim != 2:
        raise ValueError(
            "magnitude and sensitivity must be matching (N, C), got "
            f"{tuple(magnitude.shape)} vs {tuple(sensitivity.shape)}."
        )
    mag = magnitude.detach().float().abs()
    sens = sensitivity.detach().float().abs()
    if not bool(torch.isfinite(sens).all().item()):
        raise RuntimeError("sensitivity has non-finite values.")
    new_mag, trigger, cheap_argmax = _capped_blocks(
        mag, clippable.to(device=mag.device), ratio=ratio, block=block
    )
    n, channels = mag.shape
    n_blocks = channels // int(block)
    before = mag.reshape(n, n_blocks, int(block)).amax(dim=-1)
    after = new_mag.reshape(n, n_blocks, int(block)).amax(dim=-1)
    delta = mag - new_mag
    return ClipStats(
        n_blocks=int(before.numel()),
        n_changed=int(trigger.sum().item()),
        n_cheap_argmax=int(cheap_argmax.sum().item()),
        sum_impact=float((sens * delta).sum().item()),
        sum_scale_before=float(before.sum().item()),
        sum_scale_after=float(after.sum().item()),
        sum_amax_cheap=float((before * cheap_argmax).sum().item()),
    )


def mask_for_rule(
    rule: Rule,
    mean_g: torch.Tensor,
    sensitivity: torch.Tensor | None = None,
    *,
    block: int = BLOCK,
) -> torch.Tensor:
    """Boolean clippable mask. Oracle masks are ``(N, C)``; the rest are ``(C,)``."""
    if rule.kind == "all":
        return torch.ones(int(mean_g.numel()), dtype=torch.bool, device=mean_g.device)
    if rule.kind == "layer":
        return layer_low_g_mask(mean_g, rule.fraction)
    if rule.kind == "within_block":
        return within_block_low_g_mask(mean_g, rule.fraction, block=block)
    if rule.kind == "oracle":
        if sensitivity is None:
            raise ValueError("oracle masks need the per-token sensitivity.")
        return oracle_low_g_mask(sensitivity, rule.fraction, block=block)
    raise ValueError(f"unknown rule kind {rule.kind!r}.")


def _freeze_parameters(model: torch.nn.Module) -> list[bool]:
    flags = [bool(param.requires_grad) for param in model.parameters()]
    for param in model.parameters():
        param.requires_grad_(False)
    return flags


def _restore_parameters(model: torch.nn.Module, flags: list[bool]) -> None:
    params = list(model.parameters())
    if len(params) != len(flags):
        raise RuntimeError("parameter count changed while restoring requires_grad.")
    for param, flag in zip(params, flags, strict=True):
        param.requires_grad_(flag)


def _quantize_btc(values: torch.Tensor) -> torch.Tensor:
    return nvfp4_quantize_activation(
        values, group_size=BLOCK, num_samples=int(values.shape[0])
    ).to(dtype=values.dtype)


def _collect_sample(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batch: dict,
    sample_index: int,
    step_box: list[int | None],
    *,
    probes: int,
    n_tokens: int,
    action_dim: int,
) -> dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]:
    """One differentiable forward. Returns CPU ``(abs activation, sensitivity)``."""
    if probes < 1:
        raise ValueError(f"probes must be >= 1, got {probes}.")
    widths = clipfit._widths(targets)
    captures: dict[str, list[tuple[int, torch.Tensor]]] = {name: [] for name, _ in targets}

    def make_hook(name: str):
        def hook(_module, inputs):
            step = step_box[0]
            if step is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            activation = inputs[0]
            if not (activation.requires_grad or activation.grad_fn is not None):
                raise RuntimeError(f"{name} input is not on the autograd graph.")
            activation.retain_grad()
            captures[name].append((int(step), activation))
            return None

        return hook

    handles = [
        module.register_forward_pre_hook(make_hook(name)) for name, module in targets
    ]
    try:
        for values in captures.values():
            values.clear()
        step_box[0] = None
        actions = adapter.forward_differentiable(
            [batch], sample_indices=[sample_index], noise_index=0
        )
        missing = [name for name, _module in targets if not captures[name]]
        if missing:
            raise RuntimeError(f"No activations captured for: {missing[:5]}")
        selected = select_fisher_actions(actions, timestep="all", action_dim=action_dim)
        flat_actions = selected.reshape(int(selected.shape[0]), -1)
        n_action = int(flat_actions.shape[1])
        jac_sq: dict[tuple[str, int], torch.Tensor] = {}
        acts: dict[tuple[str, int], torch.Tensor] = {}
        for name, _module in targets:
            width = widths[name]
            seen: set[int] = set()
            for step, activation in captures[name]:
                if step in seen:
                    raise RuntimeError(f"{name} captured denoise step {step} twice.")
                seen.add(step)
                live = clipfit._as_btc(
                    activation.detach(),
                    batch_size=1,
                    n_tokens=n_tokens,
                    width=width,
                )
                if int(live.shape[-1]) % BLOCK != 0:
                    raise RuntimeError(
                        f"{name} width {int(live.shape[-1])} is not divisible by {BLOCK}."
                    )
                key = (name, int(step))
                acts[key] = live[0].abs().float()
                jac_sq[key] = torch.zeros_like(acts[key])
        for probe in range(probes):
            for layer_captures in captures.values():
                for _step, activation in layer_captures:
                    if activation.grad is not None:
                        activation.grad.zero_()
            signs = torch.randint(
                0,
                2,
                (int(flat_actions.shape[0]), n_action),
                device=flat_actions.device,
            )
            signs = signs.to(flat_actions.dtype).mul_(2).sub_(1)
            flat_actions.backward(signs, retain_graph=probe < probes - 1)
            scale = 1.0 / float(probes)
            for name, _module in targets:
                width = widths[name]
                for step, activation in captures[name]:
                    if activation.grad is None:
                        raise RuntimeError(f"No action gradient for {name} step {step}.")
                    grad = clipfit._as_btc(
                        activation.grad.detach().float(),
                        batch_size=1,
                        n_tokens=n_tokens,
                        width=width,
                    )
                    jac_sq[(name, step)].add_(grad[0].square(), alpha=scale)
            print(f"    probe {probe + 1}/{probes}", flush=True)
        packed: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        total_g = 0.0
        for key, magnitude in acts.items():
            sensitivity = jac_sq[key].clamp_min(0).sqrt()
            total_g += float(sensitivity.sum().item())
            packed[key] = (magnitude.cpu(), sensitivity.cpu())
        if total_g <= 0.0:
            raise RuntimeError(
                f"sample {sample_index} produced a zero action Jacobian at every DiT input."
            )
        del acts, jac_sq, actions, flat_actions
        return packed
    finally:
        for handle in handles:
            handle.remove()
        for values in captures.values():
            values.clear()


def _mean_sensitivity(
    saved: list[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]],
    names: list[str],
    num_steps: int,
) -> dict[str, torch.Tensor]:
    mean: dict[str, torch.Tensor] = {}
    for name in names:
        rows: list[torch.Tensor] = []
        for step in range(num_steps):
            total = None
            count = 0
            for sample in saved:
                key = (name, step)
                if key not in sample:
                    raise RuntimeError(f"{name} step {step} missing from a fit sample.")
                _mag, sens = sample[key]
                total = sens.sum(dim=0) if total is None else total + sens.sum(dim=0)
                count += int(sens.shape[0])
            if total is None or count < 1:
                raise RuntimeError(f"{name} step {step} has no sensitivity samples.")
            rows.append(total / float(count))
        mean[name] = torch.stack(rows, dim=0)
    return mean


def _replay(
    saved: list[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]],
    mean_g: dict[str, torch.Tensor],
    rules: tuple[Rule, ...],
    *,
    device: torch.device,
) -> tuple[dict[str, ClipStats], dict[tuple[str, int], ClipStats]]:
    overall = {rule.name: ClipStats() for rule in rules}
    by_step = {(rule.name, step): ClipStats() for rule in rules for step in range(mean_g[next(iter(mean_g))].shape[0])}
    for sample in saved:
        for (name, step), (magnitude, sensitivity) in sample.items():
            mag = magnitude.to(device=device, dtype=torch.float32)
            sens = sensitivity.to(device=device, dtype=torch.float32)
            row = mean_g[name][step].to(device=device)
            for rule in rules:
                mask = mask_for_rule(rule, row, sens if rule.kind == "oracle" else None)
                stats = clip_block_stats(mag, sens, mask, ratio=rule.ratio, block=BLOCK)
                overall[rule.name].add(stats)
                by_step[(rule.name, step)].add(stats)
            del mag, sens
    return overall, by_step


def _write_feasibility(
    path: Path,
    overall: dict[str, ClipStats],
    by_step: dict[tuple[str, int], ClipStats],
    rules: tuple[Rule, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rule",
        "kind",
        "fraction",
        "ratio",
        "step",
        "n_blocks",
        "n_changed",
        "frac_changed",
        "frac_amax_on_cheap_argmax",
        "sum_impact",
        "scale_ratio",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rule in rules:
            for step_name, stats in (("all", overall[rule.name]),):
                writer.writerow(
                    {
                        "rule": rule.name,
                        "kind": rule.kind,
                        "fraction": rule.fraction,
                        "ratio": rule.ratio,
                        "step": step_name,
                        **stats.row(),
                    }
                )
            steps = sorted({step for name, step in by_step if name == rule.name})
            for step in steps:
                writer.writerow(
                    {
                        "rule": rule.name,
                        "kind": rule.kind,
                        "fraction": rule.fraction,
                        "ratio": rule.ratio,
                        "step": step,
                        **by_step[(rule.name, step)].row(),
                    }
                )


def _eval_actions(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    sample_indices: list[int],
    masks: dict[str, dict[str, torch.Tensor]],
    rules: tuple[Rule, ...],
    *,
    n_tokens: int,
    runtime: matched.ClipRuntime,
) -> dict[str, dict[str, float]]:
    widths = clipfit._widths(targets)
    step_box: list[int | None] = [None]
    rule_box: list[Rule | None] = [None]
    quant_box: list[bool] = [False]
    eval_rules = tuple(rule for rule in rules if rule.evaluate)
    names = ("quant_only",) + tuple(rule.name for rule in eval_rules)
    sums = {name: {"clip": 0.0, "quant": 0.0, "n_clip": 0, "n_quant": 0} for name in names}

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            rule = rule_box[0]
            quantize = quant_box[0]
            if rule is None and not quantize:
                return None
            step = step_box[0]
            if step is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live, _engine_b = screen_live(inputs[0], n_tokens=n_tokens, width=width)
            values = live.float()
            if rule is not None:
                mask = masks[rule.name][name][step]
                values = clip_low_g_blocks(
                    values, mask.to(device=values.device), ratio=rule.ratio, block=BLOCK
                )
            if quantize:
                values = _quantize_btc(values)
            replaced = write_live(inputs[0], values, n_tokens=n_tokens)
            return (replaced,) + tuple(inputs[1:])

        return hook

    def step_setter(step):
        step_box[0] = None if step is None else int(step)

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets]
    checked = False
    try:
        for index, batch in zip(sample_indices, batches, strict=True):
            print(f"[eval fp] sample {index}", flush=True)
            rule_box[0] = None
            quant_box[0] = False
            request = screen._make_request(adapter, [batch], [index], 0)
            step_box[0] = None
            reference = screen._slice_actions(
                screen._run_engine(adapter, request, step_setter),
                batch_size=1,
                horizon=runtime.action_horizon,
                action_dim=runtime.action_dim,
                device=runtime.device,
            )
            if not checked:
                request = screen._make_request(adapter, [batch], [index], 0)
                step_box[0] = None
                again = screen._slice_actions(
                    screen._run_engine(adapter, request, step_setter),
                    batch_size=1,
                    horizon=runtime.action_horizon,
                    action_dim=runtime.action_dim,
                    device=runtime.device,
                )
                identity = float(screen._action_parts(again, reference)[0].item())
                print(f"[identity] repeat fp action RMSE={identity:.6g}", flush=True)
                if identity > 1e-3:
                    raise RuntimeError(
                        f"Repeat full-precision forward is not stable (RMSE={identity:.6g})."
                    )
                checked = True
            jobs: list[tuple[str, Rule | None, bool, str]] = [
                ("quant_only", None, True, "quant")
            ]
            for rule in eval_rules:
                jobs.append((rule.name, rule, False, "clip"))
                jobs.append((rule.name, rule, True, "quant"))
            for method, rule, quantize, key in jobs:
                print(f"[eval {method} {key}] sample {index}", flush=True)
                rule_box[0] = rule
                quant_box[0] = quantize
                request = screen._make_request(adapter, [batch], [index], 0)
                step_box[0] = None
                pred = screen._slice_actions(
                    screen._run_engine(adapter, request, step_setter),
                    batch_size=1,
                    horizon=runtime.action_horizon,
                    action_dim=runtime.action_dim,
                    device=runtime.device,
                )
                score = float(screen._action_parts(pred, reference)[0].item())
                sums[method][key] += score
                sums[method]["n_" + key] += 1
    finally:
        for handle in handles:
            handle.remove()

    out: dict[str, dict[str, float]] = {}
    for method, row in sums.items():
        clip_n = max(int(row["n_clip"]), 1)
        quant_n = max(int(row["n_quant"]), 1)
        clip_rmse = 0.0 if method == "quant_only" else row["clip"] / clip_n
        out[method] = {
            "clip_action_rmse": clip_rmse,
            "quant_action_rmse": row["quant"] / quant_n,
        }
    return out


def screen_live(activation: torch.Tensor, *, n_tokens: int, width: int) -> tuple[torch.Tensor, int]:
    flat = activation.reshape(-1, int(width))
    rows = int(flat.shape[0])
    if rows % int(n_tokens) != 0:
        raise RuntimeError(
            f"rows={rows} not divisible by n_tokens={n_tokens}, shape={tuple(activation.shape)}."
        )
    engine_b = rows // int(n_tokens)
    return flat.reshape(engine_b, int(n_tokens), int(width))[:1], engine_b


def write_live(activation: torch.Tensor, live: torch.Tensor, *, n_tokens: int) -> torch.Tensor:
    out = activation.clone()
    view = out.reshape(-1, int(activation.shape[-1])).reshape(
        -1, int(n_tokens), int(activation.shape[-1])
    )
    view[0].copy_(live[0].to(dtype=out.dtype))
    return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05",), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--fit-samples", type=int, default=4)
    parser.add_argument("--fit-pool", type=int, default=80)
    parser.add_argument("--eval-start", type=int, default=80)
    parser.add_argument("--eval-count", type=int, default=16)
    parser.add_argument("--probes", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--masks", type=Path, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    return parser


def _build_masks(
    mean_g: dict[str, torch.Tensor], rules: tuple[Rule, ...]
) -> dict[str, dict[str, torch.Tensor]]:
    masks: dict[str, dict[str, torch.Tensor]] = {}
    for rule in rules:
        if not rule.evaluate:
            continue
        masks[rule.name] = {}
        for name, rows in mean_g.items():
            steps = [
                mask_for_rule(rule, rows[step]).cpu() for step in range(int(rows.shape[0]))
            ]
            masks[rule.name][name] = torch.stack(steps, dim=0)
    return masks


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    eval_end = int(args.eval_start) + int(args.eval_count)
    fit_index = select_fit_indices(int(args.fit_samples), int(args.fit_pool))
    overlap = sorted(set(fit_index) & set(range(int(args.eval_start), eval_end)))
    if overlap:
        raise ValueError(f"fit and eval samples overlap: {overlap[:8]}")
    n_load = max(eval_end, max(fit_index) + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adapter = clipfit._adapter_from_args(args, max_batch_size=1)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, None, config=config)
    names = [name for name, _module in targets]
    bad_widths = [
        f"{name}:{int(module.weight.shape[1])}"
        for name, module in targets
        if int(module.weight.shape[1]) % BLOCK != 0
    ]
    if bad_widths:
        raise RuntimeError(
            f"NVFP block {BLOCK} does not divide every DiT input width: {bad_widths[:8]}"
        )
    batches = list(adapter.iter_calibration_batches(n_load))
    if len(batches) != n_load:
        raise RuntimeError(f"Calibration produced {len(batches)} samples, expected {n_load}.")
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1
    )
    print(
        f"layers={len(targets)} steps={runtime.num_steps} tokens={runtime.n_tokens} "
        f"fit={fit_index} eval={args.eval_start}..{eval_end - 1}",
        flush=True,
    )
    mask_path = args.masks or (args.output_dir / "sensitivity_masks.pt")
    rules = RULES
    if args.eval_only:
        payload = torch.load(mask_path, map_location="cpu", weights_only=False)
        mean_g = payload["mean_g"]
        masks = _build_masks(mean_g, rules)
    else:
        saved: list[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]] = []
        action_dim = resolve_fisher_action_dim(adapter)
        step_box: list[int | None] = [None]
        flags = _freeze_parameters(model)
        started = time.perf_counter()
        try:
            with torch.enable_grad(), adapter.fisher_forward_context(
                lambda step: step_box.__setitem__(0, int(step))
            ):
                for ordinal, sample_index in enumerate(fit_index, start=1):
                    print(
                        f"[jacobian {ordinal}/{len(fit_index)}] sample {sample_index}",
                        flush=True,
                    )
                    sample_started = time.perf_counter()
                    saved.append(
                        _collect_sample(
                            adapter,
                            targets,
                            batches[sample_index],
                            sample_index,
                            step_box,
                            probes=int(args.probes),
                            n_tokens=runtime.n_tokens,
                            action_dim=action_dim,
                        )
                    )
                    torch.cuda.empty_cache()
                    print(
                        f"  sample {sample_index} done in "
                        f"{time.perf_counter() - sample_started:.1f}s",
                        flush=True,
                    )
        finally:
            _restore_parameters(model, flags)
        print(
            f"jacobian finished in {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        mean_g = _mean_sensitivity(saved, names, runtime.num_steps)
        overall, by_step = _replay(saved, mean_g, rules, device=runtime.device)
        feasibility_path = args.output_dir / "feasibility.csv"
        _write_feasibility(feasibility_path, overall, by_step, rules)
        for rule in rules:
            stats = overall[rule.name].row()
            print(
                f"[feasibility] {rule.name}: "
                f"scale_ratio={stats['scale_ratio']:.4f} "
                f"impact={stats['sum_impact']:.6g} "
                f"cheap_amax={stats['frac_amax_on_cheap_argmax']:.4f} "
                f"changed={stats['frac_changed']:.4f}",
                flush=True,
            )
        del saved
        gc.collect()
        torch.cuda.empty_cache()
        masks = _build_masks(mean_g, rules)
        torch.save({"mean_g": mean_g, "masks": masks}, mask_path)
        print(f"wrote {feasibility_path}", flush=True)
        print(f"wrote {mask_path}", flush=True)
    if args.skip_eval:
        return 0
    rows = _eval_actions(
        adapter,
        targets,
        [batches[index] for index in range(int(args.eval_start), eval_end)],
        list(range(int(args.eval_start), eval_end)),
        masks,
        rules,
        n_tokens=runtime.n_tokens,
        runtime=runtime,
    )
    csv_path = args.output_dir / "action_rmse.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("method", "clip_action_rmse", "quant_action_rmse"),
        )
        writer.writeheader()
        order = ["quant_only"] + [rule.name for rule in rules if rule.evaluate]
        for method in order:
            writer.writerow({"method": method, **rows[method]})
            print(
                f"{method}: clip={rows[method]['clip_action_rmse']:.6g} "
                f"quant={rows[method]['quant_action_rmse']:.6g}",
                flush=True,
            )
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
