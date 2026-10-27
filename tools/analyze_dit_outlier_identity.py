#!/usr/bin/env python
"""Test whether DiT massive outliers carry sample-specific action identity.

Observational (no extra forwards): on each directed pair (A, B), how much of
||A−B|| lives on massive coordinates, and how similar are those values across
samples? Stereotyped massive spikes cannot encode which action to take.

Causal: run A again with the same noise. At every DiT linear, every denoise
step, classify massive/shoulder on the **live** input (same rule as clip), then
write B's captured value at those coordinates onto the live tensor. Later
layers see the natural consequence, then apply the same operator to whatever
arrived. This is not an additive (B−A) patch computed on the first capture.

Arms:

* massive — live MAD-selected |x|>μ+3σ coordinates
* shoulder_k — the same number of leftover selected-channel coordinates,
  the largest |live| ones (count-matched, not energy-matched)
* shoulder — every leftover selected-channel coordinate in the MAD-floor
  to μ+3σ band (positive control)

B is not patched, so its captured activation at the same layer×step is its
contemporaneous value. GR00T leaves the first DiT state token unchanged.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402
import analyze_dit_outlier_action_detail_all as all_exp  # noqa: E402
import analyze_dit_outlier_transplant as transplant  # noqa: E402
import analyze_dit_outlier_types as outlier_types  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402


ARMS = ("massive", "shoulder_k", "shoulder")
KNOWN_ARMS = (*ARMS, "all", "normal")
ARM_COLORS = {
    "massive": "#C44E52",
    "shoulder_k": "#DD8452",
    "shoulder": "#55A868",
    "all": "#4C72B0",
    "normal": "#8172B3",
}
TINY = torch.finfo(torch.float32).tiny


@dataclass(frozen=True)
class LiveOverwrite:
    changed: torch.Tensor
    mask: torch.Tensor
    n_coords: int
    exchanged_l1: float
    source_l1: float
    donor_l1: float


@dataclass(frozen=True)
class OverwriteStats:
    n_sites: int
    skipped_sites: int
    n_coords: int
    exchanged_l1: float
    source_l1: float
    donor_l1: float


@dataclass(frozen=True)
class EnergyRow:
    model: str
    noise: int
    source: int
    donor: int
    cosine_massive: float
    cosine_shoulder: float
    cosine_all: float
    l1_share_massive: float
    l1_share_shoulder: float
    rel_diff_massive: float
    rel_diff_shoulder: float
    rel_diff_all: float
    jaccard_massive_channels: float
    n_massive: int
    n_shoulder: int
    n_shoulder_k: int
    l1_diff_massive: float
    l1_diff_shoulder: float
    l1_diff_all: float


@dataclass(frozen=True)
class OverwriteRow:
    model: str
    noise: int
    source: int
    donor: int
    arm: str
    n_sites: int
    skipped_sites: int
    n_coords: int
    exchanged_l1: float
    source_l1: float
    donor_l1: float
    source_donor_rmse: float
    source_rmse: float
    donor_rmse: float
    relative_shift: float
    donor_projection: float
    donor_cosine: float
    arm_endpoint_rmse: float
    arm_mean_shift_rmse: float
    arm_local_rmse: float
    gripper_rmse: float
    gripper_switch_shift: float


def _site_masks(
    activation: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _values, _selected, massive, shoulder, _state = outlier_types._outlier_masks(
        activation,
        std_k,
        skip_first_token=skip_first_token,
    )
    return activation.to(torch.float32), massive, shoulder


def _topk_among(
    scores: torch.Tensor,
    candidate: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """True on the ``k`` highest ``scores`` among ``candidate`` coordinates."""
    if k <= 0:
        return torch.zeros_like(candidate)
    flat_scores = scores.reshape(-1)
    flat_cand = candidate.reshape(-1)
    n_avail = int(flat_cand.sum().item())
    take = min(int(k), n_avail)
    if take <= 0:
        return torch.zeros_like(candidate)
    keys = torch.where(
        flat_cand,
        flat_scores,
        torch.tensor(float("-inf"), device=scores.device, dtype=scores.dtype),
    )
    _values, index = torch.topk(keys, take, largest=True, sorted=False)
    chosen = torch.zeros_like(flat_cand)
    chosen[index] = True
    return chosen.view_as(candidate)


def _masked_cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    denom = left.norm() * right.norm()
    return (left * right).sum() / denom.clamp_min(TINY)


class _RegionAcc:
    def __init__(self, device: torch.device) -> None:
        z = torch.zeros((), device=device, dtype=torch.float64)
        self.dot = z.clone()
        self.norm_a = z.clone()
        self.norm_b = z.clone()
        self.l1_diff = z.clone()
        self.abs_a = z.clone()
        self.abs_b = z.clone()
        self.n = torch.zeros((), device=device, dtype=torch.int64)

    def add(self, a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> None:
        if not bool(mask.any().item()):
            return
        va = a[mask].to(torch.float64)
        vb = b[mask].to(torch.float64)
        self.dot += (va * vb).sum()
        self.norm_a += va.square().sum()
        self.norm_b += vb.square().sum()
        self.l1_diff += (va - vb).abs().sum()
        self.abs_a += va.abs().sum()
        self.abs_b += vb.abs().sum()
        self.n += int(mask.sum().item())

    def cosine(self) -> float:
        denom = (self.norm_a.sqrt() * self.norm_b.sqrt()).clamp_min(float(TINY))
        if int(self.n.item()) == 0:
            return float("nan")
        return float((self.dot / denom).item())

    def rel_diff(self) -> float:
        scale = (self.abs_a + self.abs_b).clamp_min(float(TINY))
        if int(self.n.item()) == 0:
            return float("nan")
        return float((self.l1_diff / scale).item())


def _energy_from_pair(
    source: dict[str, torch.Tensor],
    donor: dict[str, torch.Tensor],
    *,
    std_k: float,
    skip_first_token: bool,
) -> dict[str, float]:
    if source.keys() != donor.keys():
        raise RuntimeError("Source and donor activation layer sets differ.")
    device = next(iter(source.values())).device
    regions = {
        name: _RegionAcc(device) for name in ("massive", "shoulder", "all")
    }
    inter = torch.zeros((), device=device, dtype=torch.int64)
    union = torch.zeros((), device=device, dtype=torch.int64)
    n_shoulder_k = 0
    for name in source:
        source_steps = source[name]
        donor_steps = donor[name]
        if source_steps.shape != donor_steps.shape or source_steps.ndim != 3:
            raise RuntimeError(
                f"{name}: source/donor shape mismatch "
                f"{tuple(source_steps.shape)} vs {tuple(donor_steps.shape)}."
            )
        for step in range(int(source_steps.shape[0])):
            a, massive, shoulder = _site_masks(
                source_steps[step],
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            b, massive_b, _shoulder_b = _site_masks(
                donor_steps[step],
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            eligible = torch.ones_like(massive)
            if skip_first_token:
                eligible[0] = False
            k = int(massive.sum().item())
            n_shoulder_k += int(_topk_among(a.abs(), shoulder, k).sum().item())
            regions["massive"].add(a, b, massive)
            regions["shoulder"].add(a, b, shoulder)
            regions["all"].add(a, b, eligible)
            ch_a = massive.any(dim=0)
            ch_b = massive_b.any(dim=0)
            inter += (ch_a & ch_b).sum()
            union += (ch_a | ch_b).sum()
    l1_all = float(regions["all"].l1_diff.item())
    l1_m = float(regions["massive"].l1_diff.item())
    l1_s = float(regions["shoulder"].l1_diff.item())
    jaccard = (
        float("nan")
        if int(union.item()) == 0
        else float((inter.to(torch.float64) / union.to(torch.float64)).item())
    )
    return {
        "cosine_massive": regions["massive"].cosine(),
        "cosine_shoulder": regions["shoulder"].cosine(),
        "cosine_all": regions["all"].cosine(),
        "l1_share_massive": l1_m / max(l1_all, 1e-12),
        "l1_share_shoulder": l1_s / max(l1_all, 1e-12),
        "rel_diff_massive": regions["massive"].rel_diff(),
        "rel_diff_shoulder": regions["shoulder"].rel_diff(),
        "rel_diff_all": regions["all"].rel_diff(),
        "jaccard_massive_channels": jaccard,
        "n_massive": int(regions["massive"].n.item()),
        "n_shoulder": int(regions["shoulder"].n.item()),
        "n_shoulder_k": n_shoulder_k,
        "l1_diff_massive": l1_m,
        "l1_diff_shoulder": l1_s,
        "l1_diff_all": l1_all,
    }


def _eligible_mask(live: torch.Tensor, *, skip_first_token: bool) -> torch.Tensor:
    mask = torch.ones(live.shape, dtype=torch.bool, device=live.device)
    if skip_first_token:
        mask[0] = False
    return mask


def _arm_mask(
    live: torch.Tensor,
    massive: torch.Tensor,
    shoulder: torch.Tensor,
    arm: str,
) -> torch.Tensor:
    if arm == "all":
        return _eligible_mask(live, skip_first_token=False)
    if arm == "massive":
        return massive
    if arm == "shoulder":
        return shoulder
    if arm == "shoulder_k":
        return _topk_among(live.abs(), shoulder, int(massive.sum().item()))
    if arm == "normal":
        raise RuntimeError("normal masks are built in _apply_live_overwrite.")
    raise ValueError(f"Unknown overwrite arm {arm!r}.")


def _apply_live_overwrite(
    live: torch.Tensor,
    donor: torch.Tensor,
    *,
    arm: str,
    std_k: float,
    skip_first_token: bool,
) -> LiveOverwrite:
    """Write donor values onto live coordinates circled on the live tensor."""
    live_f = live.to(torch.float32)
    donor_f = donor.to(device=live_f.device, dtype=torch.float32)
    if donor_f.shape != live_f.shape:
        raise RuntimeError(
            f"Live/donor shape mismatch {tuple(live_f.shape)} vs {tuple(donor_f.shape)}."
        )
    if arm == "all":
        mask = _eligible_mask(live_f, skip_first_token=skip_first_token)
    else:
        live_f, massive, shoulder = _site_masks(
            live_f,
            std_k=std_k,
            skip_first_token=skip_first_token,
        )
        if arm == "normal":
            mask = (
                _eligible_mask(live_f, skip_first_token=skip_first_token)
                & ~massive
                & ~shoulder
            )
        else:
            mask = _arm_mask(live_f, massive, shoulder, arm)
    changed = torch.where(mask, donor_f, live_f)
    if skip_first_token and not torch.equal(changed[0], live_f[0]):
        raise RuntimeError("Live overwrite changed GR00T state token.")
    n_coords = int(mask.sum().item())
    return LiveOverwrite(
        changed=changed,
        mask=mask,
        n_coords=n_coords,
        exchanged_l1=float((changed - live_f).abs().sum().item()),
        source_l1=float(live_f[mask].abs().sum().item()) if n_coords else 0.0,
        donor_l1=float(donor_f[mask].abs().sum().item()) if n_coords else 0.0,
    )


def _run_live_overwrite(
    adapter,
    request,
    layers: list[tuple[str, torch.nn.Module]],
    donor_activations: dict[str, torch.Tensor],
    *,
    arm: str,
    num_steps: int,
    n_tokens: int,
    std_k: float,
    skip_first_token: bool,
) -> tuple[torch.Tensor, OverwriteStats]:
    widths = {name: int(layer.weight.shape[1]) for name, layer in layers}
    current_step: list[int | None] = [None]
    seen: dict[str, set[int]] = {name: set() for name, _ in layers}
    n_sites = 0
    skipped_sites = 0
    n_coords = 0
    exchanged_l1 = 0.0
    source_l1 = 0.0
    donor_l1 = 0.0

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            nonlocal n_sites, skipped_sites, n_coords, exchanged_l1, source_l1, donor_l1
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"{name} ran outside denoise loop.")
            if step in seen[name]:
                raise RuntimeError(f"{name} ran more than once at step {step}.")
            seen[name].add(step)
            x = inputs[0]
            flat = x.reshape(-1, width)
            if tuple(flat.shape) != (n_tokens, width):
                raise RuntimeError(
                    f"{name}: expected {(n_tokens, width)}, got {tuple(flat.shape)}."
                )
            result = _apply_live_overwrite(
                detail._exact_fp32(flat),
                donor_activations[name][step],
                arm=arm,
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            if result.n_coords == 0:
                skipped_sites += 1
            else:
                n_sites += 1
            n_coords += result.n_coords
            exchanged_l1 += result.exchanged_l1
            source_l1 += result.source_l1
            donor_l1 += result.donor_l1
            return (result.changed.to(dtype=x.dtype).reshape_as(x),)

        return hook

    def step_callback(step: int | None) -> None:
        current_step[0] = None if step is None else int(step)

    handles = [
        layer.register_forward_pre_hook(make_hook(name)) for name, layer in layers
    ]
    try:
        with matched._with_denoise_callback(adapter, step_callback):
            step_callback(None)
            with torch.inference_mode():
                actions = adapter.engine.step(request)
    finally:
        for handle in handles:
            handle.remove()
    expected = set(range(num_steps))
    for name, _layer in layers:
        if seen[name] != expected:
            raise RuntimeError(
                f"{name} saw steps {sorted(seen[name])}, expected {sorted(expected)}."
            )
    stats = OverwriteStats(
        n_sites=n_sites,
        skipped_sites=skipped_sites,
        n_coords=n_coords,
        exchanged_l1=exchanged_l1,
        source_l1=source_l1,
        donor_l1=donor_l1,
    )
    return actions.detach().float().cpu(), stats


def _score_or_nan(
    changed: torch.Tensor,
    source: torch.Tensor,
    donor: torch.Tensor,
    *,
    exchanged_l1: float,
) -> dict[str, float]:
    score = transplant._score(changed, source, donor)
    if exchanged_l1 <= 0.0 or score["source_rmse"] <= 0.0:
        score["donor_projection"] = float("nan")
        score["donor_cosine"] = float("nan")
    return score


def _median(rows: list, field: str, *, arm: str | None = None) -> float:
    values = [
        getattr(row, field)
        for row in rows
        if (arm is None or row.arm == arm)
        and not (isinstance(getattr(row, field), float) and math.isnan(getattr(row, field)))
    ]
    if not values:
        return float("nan")
    return float(np.median(values))


def _paired_pvalue(energy_or_rows, field: str, left: str, right: str) -> float:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return float("nan")
    keys = []
    by_key: dict[tuple[int, int, int], dict[str, float]] = {}
    for row in energy_or_rows:
        key = (row.noise, row.source, row.donor)
        keys.append(key)
        by_key.setdefault(key, {})[row.arm] = float(getattr(row, field))
    left_v = []
    right_v = []
    for key in dict.fromkeys(keys):
        pair = by_key.get(key, {})
        if left not in pair or right not in pair:
            continue
        if math.isnan(pair[left]) or math.isnan(pair[right]):
            continue
        left_v.append(pair[left])
        right_v.append(pair[right])
    if len(left_v) < 8:
        return float("nan")
    try:
        result = wilcoxon(left_v, right_v, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        return float("nan")
    return float(result.pvalue)


def _write_csv(rows: list, path: Path) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV {path}.")
    fields = list(type(rows[0]).__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def _energy_summary(rows: list[EnergyRow]) -> str:
    lines = [
        "Observational identity energy on source massive vs leftover shoulder.",
        "High massive cosine / low massive L1 share => stereotyped spikes, not sample codes.",
        "",
        f"n={len(rows)}",
        f"  median cosine massive={_median(rows, 'cosine_massive'):.4f} "
        f"shoulder={_median(rows, 'cosine_shoulder'):.4f} "
        f"all={_median(rows, 'cosine_all'):.4f}",
        f"  median L1-share massive={_median(rows, 'l1_share_massive'):.4f} "
        f"shoulder={_median(rows, 'l1_share_shoulder'):.4f}",
        f"  median rel-diff massive={_median(rows, 'rel_diff_massive'):.4f} "
        f"shoulder={_median(rows, 'rel_diff_shoulder'):.4f} "
        f"all={_median(rows, 'rel_diff_all'):.4f}",
        f"  median massive-channel Jaccard={_median(rows, 'jaccard_massive_channels'):.4f}",
        f"  median n_massive={_median(rows, 'n_massive'):.1f} "
        f"n_shoulder={_median(rows, 'n_shoulder'):.1f} "
        f"n_shoulder_k={_median(rows, 'n_shoulder_k'):.1f}",
    ]
    return "\n".join(lines)


def _row_arms(rows: list[OverwriteRow]) -> tuple[str, ...]:
    seen: list[str] = []
    for row in rows:
        if row.arm not in seen:
            seen.append(row.arm)
    return tuple(seen)


def _overwrite_summary(rows: list[OverwriteRow]) -> str:
    arms = _row_arms(rows)
    if arms == ("all",):
        lines = [
            "Plumbing check: overwrite every eligible activation with B.",
            "If the hook is correct, the action should move from A to B.",
            "",
        ]
    elif arms == ("normal",):
        lines = [
            "Normal-only overwrite: write B on live coordinates that are neither",
            "massive nor shoulder. Asks whether ordinary activations carry A→B identity.",
            "",
        ]
    else:
        lines = [
            "Causal live-mask overwrite: each linear classifies the live input,",
            "then writes B's value at those coordinates. shoulder is the positive control.",
            "",
        ]
    for arm in arms:
        arm_rows = [row for row in rows if row.arm == arm]
        closer = [
            row.donor_rmse < row.source_rmse
            for row in arm_rows
            if row.exchanged_l1 > 0.0
        ]
        lines.extend(
            [
                f"{arm}: n={len(arm_rows)}",
                f"  median n_coords={_median(rows, 'n_coords', arm=arm):.1f}",
                f"  median exchanged_l1={_median(rows, 'exchanged_l1', arm=arm):.4e}",
                f"  median relative_shift={_median(rows, 'relative_shift', arm=arm):.4f}",
                f"  median donor_projection={_median(rows, 'donor_projection', arm=arm):.4f}",
                f"  median donor_cosine={_median(rows, 'donor_cosine', arm=arm):.4f}",
                f"  donor closer fraction="
                f"{(sum(closer) / len(closer)) if closer else float('nan'):.3f}",
            ]
        )
    if "massive" in arms and "shoulder" in arms:
        lines.extend(
            [
                "",
                "paired Wilcoxon massive vs shoulder donor_cosine p="
                f"{_paired_pvalue(rows, 'donor_cosine', 'massive', 'shoulder'):.3g}",
                "paired Wilcoxon massive vs shoulder_k donor_cosine p="
                f"{_paired_pvalue(rows, 'donor_cosine', 'massive', 'shoulder_k'):.3g}",
            ]
        )
    return "\n".join(lines)


def _become_b_verdict(overwrite: list[OverwriteRow], arm: str) -> str:
    closer_rows = [row for row in overwrite if row.arm == arm and row.exchanged_l1 > 0]
    closer = (
        float(np.mean([row.donor_rmse < row.source_rmse for row in closer_rows]))
        if closer_rows
        else float("nan")
    )
    cosine = _median(overwrite, "donor_cosine", arm=arm)
    shift = _median(overwrite, "relative_shift", arm=arm)
    projection = _median(overwrite, "donor_projection", arm=arm)
    if closer >= 0.8 and cosine >= 0.7:
        label = "REACHES_B"
        reason = (
            f"{arm} overwrite moves A to B, so this support can carry action identity."
        )
    elif cosine >= 0.25 or closer >= 0.15:
        label = "MOVES_TOWARD_B"
        reason = (
            f"{arm} overwrite points toward B but does not take over the action."
        )
    else:
        label = "STAYS_AT_A"
        reason = (
            f"{arm} overwrite leaves the action near A; this support does not "
            "transfer donor identity by itself."
        )
    return (
        f"verdict={label}\n"
        f"  {arm} closer={closer:.3f} cosine={cosine:.3f} "
        f"projection={projection:.3f} relative_shift={shift:.3f}\n"
        f"  {reason}"
    )


def _plumbing_verdict(overwrite: list[OverwriteRow]) -> str:
    text = _become_b_verdict(overwrite, "all")
    rest = text.split("\n", 1)[1]
    if text.startswith("verdict=REACHES_B"):
        return "verdict=PLUMBING_OK\n" + rest
    return "verdict=PLUMBING_FAIL\n" + rest


def _verdict(energy: list[EnergyRow], overwrite: list[OverwriteRow]) -> str:
    arms = _row_arms(overwrite)
    if arms == ("all",):
        return _plumbing_verdict(overwrite)
    if arms == ("normal",):
        return _become_b_verdict(overwrite, "normal")
    if not energy:
        raise RuntimeError("Identity verdict needs observational energy rows.")
    cos_m = _median(energy, "cosine_massive")
    cos_s = _median(energy, "cosine_shoulder")
    share_m = _median(energy, "l1_share_massive")
    rel_m = _median(energy, "rel_diff_massive")
    rel_s = _median(energy, "rel_diff_shoulder")
    ow_cos = {arm: _median(overwrite, "donor_cosine", arm=arm) for arm in ARMS}
    closer = {}
    for arm in ARMS:
        arm_rows = [row for row in overwrite if row.arm == arm and row.exchanged_l1 > 0]
        closer[arm] = (
            float(np.mean([row.donor_rmse < row.source_rmse for row in arm_rows]))
            if arm_rows
            else float("nan")
        )
    shoulder_fired = (ow_cos["shoulder"] > 0.25 and closer["shoulder"] > 0.15) or (
        ow_cos["shoulder_k"] > 0.25 and closer["shoulder_k"] > 0.15
    )
    massive_quiet = ow_cos["massive"] < 0.15 and closer["massive"] < 0.05
    stereotyped = (cos_m > 0.85 and cos_m > cos_s + 0.05) or (
        share_m < 0.05 and rel_m + 0.05 < rel_s
    )
    if shoulder_fired and massive_quiet:
        label = "HOLDS"
        reason = (
            "Shoulder overwrite moves A toward B; massive overwrite does not. "
            "Massive coordinates do not carry action identity."
        )
    elif stereotyped and massive_quiet:
        label = "HOLDS_WEAK"
        reason = (
            "Massive values are stereotyped across samples and overwriting them "
            "does not transfer donor action identity. Shoulder positive control "
            f"is weak (cos={ow_cos['shoulder']:.3f}, closer={closer['shoulder']:.3f})."
        )
    elif not shoulder_fired and massive_quiet:
        label = "INCONCLUSIVE"
        reason = (
            "Neither massive nor shoulder overwrite transfers donor identity. "
            "The intervention still does not isolate action-specific content."
        )
    else:
        label = "FAILS"
        reason = (
            "Massive overwrite transfers donor action identity at a comparable "
            "rate to shoulder, so the unused-identity claim does not hold."
        )
    return (
        f"verdict={label}\n"
        f"  observational: cosine M/S={cos_m:.3f}/{cos_s:.3f} "
        f"L1-share M={share_m:.3f} rel-diff M/S={rel_m:.3f}/{rel_s:.3f}\n"
        f"  overwrite cosine M/k/S="
        f"{ow_cos['massive']:.3f}/{ow_cos['shoulder_k']:.3f}/{ow_cos['shoulder']:.3f}\n"
        f"  donor-closer M/k/S="
        f"{closer['massive']:.3f}/{closer['shoulder_k']:.3f}/{closer['shoulder']:.3f}\n"
        f"  {reason}"
    )


def _finite_values(values: np.ndarray) -> np.ndarray:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise RuntimeError("A plot panel has no finite values.")
    return finite


def _boxplot(axis, data: list[np.ndarray], labels: list[str], colors: list[str]) -> None:
    clean = [_finite_values(values) for values in data]
    box = axis.boxplot(
        clean,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
        widths=0.55,
    )
    rng = np.random.default_rng(0)
    for patch, color, values, index in zip(
        box["boxes"], colors, clean, range(1, len(clean) + 1), strict=True
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
        finite = values[np.isfinite(values)]
        jitter = rng.normal(0, 0.045, size=len(finite))
        axis.scatter(
            index + jitter,
            finite,
            s=13,
            alpha=0.45,
            color=color,
            edgecolors="none",
        )
    axis.grid(axis="y", alpha=0.25)


def _plot_energy(rows: list[EnergyRow], path: Path, *, model: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    panels = (
        (
            ("cosine_massive", "cosine_shoulder", "cosine_all"),
            ("massive", "shoulder", "all"),
            ("#C44E52", "#55A868", "#4C72B0"),
            "cross-sample cosine of values",
            True,
        ),
        (
            ("l1_share_massive", "l1_share_shoulder"),
            ("massive", "shoulder"),
            ("#C44E52", "#55A868"),
            "share of ||A−B||₁",
            False,
        ),
        (
            ("rel_diff_massive", "rel_diff_shoulder", "rel_diff_all"),
            ("massive", "shoulder", "all"),
            ("#C44E52", "#55A868", "#4C72B0"),
            "||A−B||₁ / (|A|+|B|)",
            False,
        ),
    )
    for axis, (fields, labels, colors, title, mark_one) in zip(axes, panels, strict=True):
        data = [
            np.asarray([getattr(row, field) for row in rows], dtype=np.float64)
            for field in fields
        ]
        _boxplot(axis, data, labels, list(colors))
        if mark_one:
            axis.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9)
        axis.set_title(title)
    fig.suptitle(
        f"{model}: is massive stereotyped, or sample-specific?",
        fontsize=11,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_overwrite(rows: list[OverwriteRow], path: Path, *, model: str) -> None:
    import matplotlib.pyplot as plt

    arms = _row_arms(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    fields = (
        ("relative_shift", "||swap−A|| / ||B−A||"),
        ("donor_projection", "projection toward donor B"),
        ("donor_cosine", "cos(swap−A, B−A)"),
    )
    for axis, (field, title) in zip(axes, fields, strict=True):
        data = [
            np.asarray(
                [getattr(row, field) for row in rows if row.arm == arm],
                dtype=np.float64,
            )
            for arm in arms
        ]
        _boxplot(
            axis,
            data,
            list(arms),
            [ARM_COLORS.get(arm, "#4C72B0") for arm in arms],
        )
        if field != "relative_shift":
            axis.axhline(0.0, color="0.35", linestyle="--", linewidth=0.9)
        if field == "relative_shift":
            axis.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9)
        axis.set_title(title)
    title = (
        f"{model}: full activation overwrite plumbing check"
        if arms == ("all",)
        else (
            f"{model}: live overwrite of ordinary (non-massive, non-shoulder) activations"
            if arms == ("normal",)
            else f"{model}: live-mask overwrite of massive vs shoulder (write B, not add B−A)"
        )
    )
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--samples", default="0,1,2,3")
    parser.add_argument("--noise-seeds", default="0,1,2,3")
    parser.add_argument(
        "--pairing",
        choices=("all", "derangement"),
        default="derangement",
    )
    parser.add_argument("--pairing-seed", type=int, default=0)
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--embodiment-tag", default=None)
    parser.add_argument("--processor-model-name-or-path", default=None)
    parser.add_argument("--action-dim", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--arms",
        default="massive,shoulder_k,shoulder",
        help="Comma-separated overwrite arms. Use 'all' to write every eligible activation.",
    )
    parser.add_argument(
        "--skip-overwrite",
        action="store_true",
        help="Only compute observational identity energy from captured activations.",
    )
    parser.add_argument(
        "--skip-energy",
        action="store_true",
        help="Skip observational energy (plumbing checks only need overwrite).",
    )
    return parser


def _parse_arms(text: str) -> tuple[str, ...]:
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if not parts:
        raise ValueError("--arms must list at least one arm.")
    unknown = [part for part in parts if part not in KNOWN_ARMS]
    if unknown:
        raise ValueError(f"Unknown overwrite arms {unknown}; expected {KNOWN_ARMS}.")
    seen: list[str] = []
    for part in parts:
        if part not in seen:
            seen.append(part)
    return tuple(seen)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    sample_ids = detail._parse_nonneg_ints(args.samples, name="--samples")
    noise_ids = detail._parse_nonneg_ints(args.noise_seeds, name="--noise-seeds")
    selected_arms = _parse_arms(args.arms)
    if len(sample_ids) < 2:
        raise ValueError("Identity analysis requires at least two samples.")
    adapter = matched.adapter_from_args(args)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    layers = matched._dit_layers(model, args.layer_regex, config=config)
    runtime = matched.clip_runtime(adapter, config)
    skip_first_token = args.model == "groot_n17"
    need = max(sample_ids) + 1
    batches = list(adapter.iter_calibration_batches(need))
    if len(batches) != need:
        raise RuntimeError(f"Calibration produced {len(batches)} samples, need {need}.")

    energy_rows: list[EnergyRow] = []
    overwrite_rows: list[OverwriteRow] = []
    print(
        f"model={args.model} samples={sample_ids} noises={noise_ids} "
        f"layers={len(layers)} steps={runtime.num_steps} "
        f"pairing={args.pairing} arms={list(selected_arms)} "
        f"skip_overwrite={args.skip_overwrite} skip_energy={args.skip_energy}",
        flush=True,
    )
    for noise in noise_ids:
        baselines: dict[int, torch.Tensor] = {}
        activations: dict[int, dict[str, torch.Tensor]] = {}
        requests = {}
        keeps = {}
        for sample in sample_ids:
            request = matched._fixed_noise_request(
                adapter,
                batches[sample],
                runtime,
                noise_seed=noise,
            )
            actions, captured, _stats = all_exp._run_all(
                adapter,
                request,
                layers,
                num_steps=runtime.num_steps,
                n_tokens=runtime.n_tokens,
                std_k=args.outlier_std_k,
                skip_first_token=skip_first_token,
            )
            assert captured is not None
            full = actions[0, :, : runtime.action_dim]
            keep = (
                all_exp._valid_action_horizon(full)
                if skip_first_token
                else runtime.action_horizon
            )
            requests[sample] = request
            baselines[sample] = full[:keep]
            activations[sample] = captured
            keeps[sample] = keep
            print(
                f"  captured noise={noise} sample={sample} keep={keep}",
                flush=True,
            )

        pairs = transplant._sample_pairs(
            sample_ids,
            noise=noise,
            pairing=args.pairing,
            pairing_seed=args.pairing_seed,
        )
        print(
            f"  noise={noise}: {len(pairs)} directed pairs "
            f"(pairing={args.pairing})",
            flush=True,
        )
        for source, donor in pairs:
            if not args.skip_energy:
                energy = _energy_from_pair(
                    activations[source],
                    activations[donor],
                    std_k=args.outlier_std_k,
                    skip_first_token=skip_first_token,
                )
                energy_rows.append(
                    EnergyRow(
                        model=args.model,
                        noise=noise,
                        source=source,
                        donor=donor,
                        **energy,
                    )
                )
                print(
                    f"  n={noise} {source}->{donor} energy: "
                    f"cosM={energy['cosine_massive']:.3f} "
                    f"cosS={energy['cosine_shoulder']:.3f} "
                    f"shareM={energy['l1_share_massive']:.3f} "
                    f"relM={energy['rel_diff_massive']:.3f}",
                    flush=True,
                )
            if args.skip_overwrite:
                continue
            keep = min(keeps[source], keeps[donor])
            source_action = baselines[source][:keep]
            donor_action = baselines[donor][:keep]
            for arm in selected_arms:
                changed_full, stats = _run_live_overwrite(
                    adapter,
                    requests[source],
                    layers,
                    activations[donor],
                    arm=arm,
                    num_steps=runtime.num_steps,
                    n_tokens=runtime.n_tokens,
                    std_k=args.outlier_std_k,
                    skip_first_token=skip_first_token,
                )
                changed = changed_full[0, :keep, : runtime.action_dim]
                score = _score_or_nan(
                    changed,
                    source_action,
                    donor_action,
                    exchanged_l1=stats.exchanged_l1,
                )
                metrics = detail._action_metrics(changed, source_action)
                row = OverwriteRow(
                    model=args.model,
                    noise=noise,
                    source=source,
                    donor=donor,
                    arm=arm,
                    n_sites=stats.n_sites,
                    skipped_sites=stats.skipped_sites,
                    n_coords=stats.n_coords,
                    exchanged_l1=stats.exchanged_l1,
                    source_l1=stats.source_l1,
                    donor_l1=stats.donor_l1,
                    source_donor_rmse=score["source_donor_rmse"],
                    source_rmse=score["source_rmse"],
                    donor_rmse=score["donor_rmse"],
                    relative_shift=score["relative_shift"],
                    donor_projection=score["donor_projection"],
                    donor_cosine=score["donor_cosine"],
                    arm_endpoint_rmse=metrics.arm_endpoint_rmse,
                    arm_mean_shift_rmse=metrics.arm_mean_shift_rmse,
                    arm_local_rmse=metrics.arm_local_rmse,
                    gripper_rmse=metrics.gripper_rmse,
                    gripper_switch_shift=metrics.gripper_switch_shift,
                )
                overwrite_rows.append(row)
                print(
                    f"  n={noise} {source}->{donor} {arm}: "
                    f"coords={row.n_coords} "
                    f"rel={row.relative_shift:.3f} "
                    f"proj={row.donor_projection:+.3f} "
                    f"cos={row.donor_cosine:+.3f}",
                    flush=True,
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.txt"
    written: list[Path] = [summary_path]
    energy_text = ""
    if energy_rows:
        energy_csv = args.output_dir / "identity_energy.csv"
        energy_txt = args.output_dir / "identity_energy.txt"
        energy_png = args.output_dir / "identity_energy.png"
        _write_csv(energy_rows, energy_csv)
        energy_text = _energy_summary(energy_rows)
        energy_txt.write_text(energy_text + "\n", encoding="utf-8")
        _plot_energy(energy_rows, energy_png, model=args.model)
        written.extend([energy_csv, energy_txt, energy_png])
        print("\n" + energy_text, flush=True)

    if overwrite_rows:
        overwrite_csv = args.output_dir / "identity_overwrite.csv"
        overwrite_txt = args.output_dir / "identity_overwrite.txt"
        overwrite_png = args.output_dir / "identity_overwrite.png"
        _write_csv(overwrite_rows, overwrite_csv)
        overwrite_text = _overwrite_summary(overwrite_rows)
        overwrite_txt.write_text(overwrite_text + "\n", encoding="utf-8")
        _plot_overwrite(overwrite_rows, overwrite_png, model=args.model)
        verdict = _verdict(energy_rows, overwrite_rows)
        parts = [part for part in (energy_text, overwrite_text, verdict) if part]
        summary_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        written.extend([overwrite_csv, overwrite_txt, overwrite_png])
        print("\n" + overwrite_text, flush=True)
        print("\n" + verdict, flush=True)
    else:
        summary_path.write_text((energy_text + "\n") if energy_text else "", encoding="utf-8")

    for path in written:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}.")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
