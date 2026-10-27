#!/usr/bin/env python
"""Compare action-Jacobian sensitivity **inside** each MAD-selected channel.

Unlike ``analyze_dit_activation_jacobian_ranges.py``, this script does not
dump every element into one massive/shoulder/normal pool. Each sample × noise
× DiT linear × denoise step is classified on its own ``(token, channel)``
map. Only MAD-selected channels enter the comparison. On a selected column:

    massive   = |x| > μ+3σ
    shoulder  = MAD floor < |x| ≤ μ+3σ
    ordinary  = |x| ≤ MAD floor

Unselected channels are ignored. GR00T never uses the leading state token.
Sensitivity is Hutchinson ``sqrt(sum_j (d action_j / d x)^2)``; it is **not**
divided by |x|.

The comparison unit is one selected column on one forward. The headline
metric uses class **means** of |g|: a column scores 1 if
mean(|g|_shoulder) > mean(|g|_massive), else 0 (ties count as 0). The
reported probability is the mean of those bits over columns that have
both classes. Median ratios and ranks are kept as secondary summaries.

Example::

    CUDA_VISIBLE_DEVICES=5 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_activation_jacobian_within_channel.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \
      --num-samples 4 --noise-ensemble-k 4 --hutchinson-probes 8 \
      --output-dir tools/img/dit_activation_jacobian_within_channel_mean_win_pi05_s4n4
"""

from __future__ import annotations

import argparse
import csv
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
from qvla.adapters import get_adapter  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.build.fisher import resolve_fisher_action_dim  # noqa: E402
from qvla.build.fisher.common import select_fisher_actions  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402


CLASS_NAMES = ("massive", "shoulder", "ordinary")
CLASS_COLORS = {
    "massive": "#C44E52",
    "shoulder": "#DD8452",
    "ordinary": "#4C72B0",
}
RATIO_PAIRS = (
    ("massive", "shoulder"),
    ("massive", "ordinary"),
    ("shoulder", "ordinary"),
)


@dataclass(frozen=True)
class ColumnMasks:
    selected: torch.Tensor
    massive: torch.Tensor
    shoulder: torch.Tensor
    ordinary: torch.Tensor


@dataclass(frozen=True)
class SiteColumns:
    n_selected: int
    n_massive: np.ndarray
    n_shoulder: np.ndarray
    n_ordinary: np.ndarray
    mean_massive: np.ndarray
    mean_shoulder: np.ndarray
    mean_ordinary: np.ndarray
    med_massive: np.ndarray
    med_shoulder: np.ndarray
    med_ordinary: np.ndarray
    rank_massive: np.ndarray
    rank_shoulder: np.ndarray
    rank_ordinary: np.ndarray


@dataclass
class ColumnTable:
    layer: np.ndarray
    step: np.ndarray
    sample: np.ndarray
    noise: np.ndarray
    n_massive: np.ndarray
    n_shoulder: np.ndarray
    n_ordinary: np.ndarray
    mean_massive: np.ndarray
    mean_shoulder: np.ndarray
    mean_ordinary: np.ndarray
    med_massive: np.ndarray
    med_shoulder: np.ndarray
    med_ordinary: np.ndarray
    rank_massive: np.ndarray
    rank_shoulder: np.ndarray
    rank_ordinary: np.ndarray

    @property
    def n_columns(self) -> int:
        return int(self.step.shape[0])

    def ratio(self, numerator: str, denominator: str, *, stat: str = "median") -> np.ndarray:
        prefix = {"median": "med", "mean": "mean"}[stat]
        num = getattr(self, f"{prefix}_{numerator}")
        den = getattr(self, f"{prefix}_{denominator}")
        n_num = getattr(self, f"n_{numerator}")
        n_den = getattr(self, f"n_{denominator}")
        out = np.full(self.n_columns, np.nan, dtype=np.float64)
        ok = (
            (n_num > 0)
            & (n_den > 0)
            & np.isfinite(num)
            & np.isfinite(den)
            & (den > 0.0)
        )
        out[ok] = num[ok] / den[ok]
        return out

    def mean_win(self, left: str, right: str) -> WinSummary:
        return _win_summary(
            getattr(self, f"mean_{left}"),
            getattr(self, f"mean_{right}"),
            getattr(self, f"n_{left}"),
            getattr(self, f"n_{right}"),
        )


@dataclass(frozen=True)
class RatioSummary:
    n: int
    p25: float
    p50: float
    p75: float
    mean: float


@dataclass(frozen=True)
class WinSummary:
    n: int
    n_greater: int
    n_less: int
    n_tie: int
    p_greater: float
    p_less: float
    p_tie: float


def _adapter_from_args(args: argparse.Namespace):
    kwargs: dict = {
        "checkpoint_path": args.checkpoint,
        "calibration_source": "file",
        "calibration_data_path": args.calibration_data,
        "device": args.device,
        "params_dtype": args.params_dtype,
        "max_batch_size": args.num_samples,
    }
    if args.model == "groot_n17":
        from qvla.adapters.groot.config import DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH

        kwargs["embodiment_tag"] = args.embodiment_tag or "LIBERO_PANDA"
        kwargs["processor_model_name_or_path"] = (
            args.processor_model_name_or_path
            or DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH
        )
        kwargs["action_dim"] = args.action_dim
    return get_adapter(args.model, **kwargs)


def _column_class_masks(
    activation: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> ColumnMasks:
    """Partition one ``(tokens, channels)`` map with the channel-MAD rule."""
    if activation.ndim != 2:
        raise ValueError(
            f"activation must be (tokens, channels), got {tuple(activation.shape)}."
        )
    split = detail._normal_outlier_split(
        activation,
        std_k=std_k,
        skip_first_token=skip_first_token,
        ref_mode="channel_mad",
    )
    _values, selected, _bounds, _over = detail._outlier_over_and_bounds(
        activation,
        std_k,
        skip_first_token=skip_first_token,
    )
    if bool((split.massive & split.normal).any().item()):
        raise RuntimeError("Massive and shoulder masks overlap.")
    if bool((split.massive & split.selected_bulk).any().item()):
        raise RuntimeError("Massive and ordinary masks overlap.")
    if bool((split.normal & split.selected_bulk).any().item()):
        raise RuntimeError("Shoulder and ordinary masks overlap.")
    return ColumnMasks(
        selected=selected,
        massive=split.massive,
        shoulder=split.normal,
        ordinary=split.selected_bulk,
    )


def _masked_median(
    values: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n = mask.sum(dim=0)
    ok = n >= 1
    nan = values.new_tensor(float("nan"))
    filled = torch.where(mask, values, nan)
    filled = torch.where(ok.view(1, -1), filled, torch.zeros_like(filled))
    med = torch.nanmedian(filled, dim=0).values
    return n, torch.where(ok, med, nan.expand_as(med))


def _masked_mean(
    values: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n = mask.sum(dim=0)
    ok = n >= 1
    nan = values.new_tensor(float("nan"))
    total = (values * mask.to(values.dtype)).sum(dim=0)
    mean = total / n.to(values.dtype).clamp(min=1)
    return n, torch.where(ok, mean, nan.expand_as(mean))


def _win_summary(
    left: np.ndarray,
    right: np.ndarray,
    n_left: np.ndarray,
    n_right: np.ndarray,
) -> WinSummary:
    """P(left > right) on columns where both classes are nonempty. Ties are not wins."""
    ok = (
        (np.asarray(n_left) > 0)
        & (np.asarray(n_right) > 0)
        & np.isfinite(left)
        & np.isfinite(right)
    )
    left_ok = np.asarray(left, dtype=np.float64)[ok]
    right_ok = np.asarray(right, dtype=np.float64)[ok]
    n = int(left_ok.size)
    if n == 0:
        nan = float("nan")
        return WinSummary(n=0, n_greater=0, n_less=0, n_tie=0, p_greater=nan, p_less=nan, p_tie=nan)
    n_greater = int(np.sum(left_ok > right_ok))
    n_less = int(np.sum(left_ok < right_ok))
    n_tie = int(np.sum(left_ok == right_ok))
    return WinSummary(
        n=n,
        n_greater=n_greater,
        n_less=n_less,
        n_tie=n_tie,
        p_greater=n_greater / n,
        p_less=n_less / n,
        p_tie=n_tie / n,
    )


def _empty_site_columns() -> SiteColumns:
    empty = np.zeros(0, dtype=np.float64)
    return SiteColumns(
        n_selected=0,
        n_massive=empty.copy(),
        n_shoulder=empty.copy(),
        n_ordinary=empty.copy(),
        mean_massive=empty.copy(),
        mean_shoulder=empty.copy(),
        mean_ordinary=empty.copy(),
        med_massive=empty.copy(),
        med_shoulder=empty.copy(),
        med_ordinary=empty.copy(),
        rank_massive=empty.copy(),
        rank_shoulder=empty.copy(),
        rank_ordinary=empty.copy(),
    )


def _site_to_table(
    site: SiteColumns,
    *,
    layer: str,
    step: int,
    sample: int,
    noise: int,
) -> ColumnTable:
    n = site.n_selected
    return ColumnTable(
        layer=np.full(n, layer),
        step=np.full(n, step, dtype=np.int64),
        sample=np.full(n, sample, dtype=np.int64),
        noise=np.full(n, noise, dtype=np.int64),
        n_massive=site.n_massive,
        n_shoulder=site.n_shoulder,
        n_ordinary=site.n_ordinary,
        mean_massive=site.mean_massive,
        mean_shoulder=site.mean_shoulder,
        mean_ordinary=site.mean_ordinary,
        med_massive=site.med_massive,
        med_shoulder=site.med_shoulder,
        med_ordinary=site.med_ordinary,
        rank_massive=site.rank_massive,
        rank_shoulder=site.rank_shoulder,
        rank_ordinary=site.rank_ordinary,
    )


def _mean_column_rank(
    values: torch.Tensor,
    class_mask: torch.Tensor,
    eligible: torch.Tensor,
) -> torch.Tensor:
    """Mean midrank of ``class_mask`` tokens among eligible tokens in the column."""
    n_class = class_mask.sum(dim=0)
    n_elig = eligible.sum(dim=0).clamp(min=1)
    left = values.unsqueeze(1)
    right = values.unsqueeze(0)
    elig = eligible.unsqueeze(0)
    less = elig & (right < left)
    equal = elig & (right == left)
    rank = (less.sum(dim=1).to(values.dtype) + 0.5 * equal.sum(dim=1).to(values.dtype))
    rank = rank / n_elig.to(values.dtype)
    total = (rank * class_mask.to(values.dtype)).sum(dim=0)
    mean = total / n_class.to(values.dtype).clamp(min=1)
    nan = values.new_tensor(float("nan"))
    return torch.where(n_class > 0, mean, nan.expand_as(mean))


def _site_column_stats(
    activation: torch.Tensor,
    sensitivity: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> SiteColumns:
    """Per-selected-channel |g| means, medians, and ranks for one activation map."""
    if activation.shape != sensitivity.shape:
        raise ValueError(
            "activation/sensitivity shape mismatch: "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    masks = _column_class_masks(
        activation,
        std_k=std_k,
        skip_first_token=skip_first_token,
    )
    selected_idx = masks.selected.nonzero(as_tuple=False).view(-1)
    n_selected = int(selected_idx.numel())
    if n_selected == 0:
        return _empty_site_columns()
    valid = torch.ones(
        activation.shape[0],
        dtype=torch.bool,
        device=activation.device,
    )
    if skip_first_token:
        valid[0] = False
    eligible = valid.unsqueeze(1) & masks.selected.unsqueeze(0)
    n_m, mean_m = _masked_mean(sensitivity, masks.massive)
    n_s, mean_s = _masked_mean(sensitivity, masks.shoulder)
    n_o, mean_o = _masked_mean(sensitivity, masks.ordinary)
    _n_med_m, med_m = _masked_median(sensitivity, masks.massive)
    _n_med_s, med_s = _masked_median(sensitivity, masks.shoulder)
    _n_med_o, med_o = _masked_median(sensitivity, masks.ordinary)
    del _n_med_m, _n_med_s, _n_med_o
    rank_m = _mean_column_rank(sensitivity, masks.massive, eligible)
    rank_s = _mean_column_rank(sensitivity, masks.shoulder, eligible)
    rank_o = _mean_column_rank(sensitivity, masks.ordinary, eligible)

    def _take(tensor: torch.Tensor, dtype=np.float64) -> np.ndarray:
        return tensor.index_select(0, selected_idx).detach().cpu().numpy().astype(dtype)

    return SiteColumns(
        n_selected=n_selected,
        n_massive=_take(n_m),
        n_shoulder=_take(n_s),
        n_ordinary=_take(n_o),
        mean_massive=_take(mean_m),
        mean_shoulder=_take(mean_s),
        mean_ordinary=_take(mean_o),
        med_massive=_take(med_m),
        med_shoulder=_take(med_s),
        med_ordinary=_take(med_o),
        rank_massive=_take(rank_m),
        rank_shoulder=_take(rank_s),
        rank_ordinary=_take(rank_o),
    )


def _concat_tables(parts: list[ColumnTable]) -> ColumnTable:
    if not parts:
        raise RuntimeError("No selected-channel Jacobian columns were recorded.")
    return ColumnTable(
        **{
            field: np.concatenate([getattr(part, field) for part in parts], axis=0)
            for field in ColumnTable.__dataclass_fields__
        }
    )


def _summarize_finite(values: np.ndarray) -> RatioSummary:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        nan = float("nan")
        return RatioSummary(n=0, p25=nan, p50=nan, p75=nan, mean=nan)
    return RatioSummary(
        n=int(finite.size),
        p25=float(np.quantile(finite, 0.25)),
        p50=float(np.quantile(finite, 0.50)),
        p75=float(np.quantile(finite, 0.75)),
        mean=float(finite.mean()),
    )


def _group_indices(values: np.ndarray) -> dict[object, np.ndarray]:
    grouped: dict[object, list[int]] = {}
    for index, value in enumerate(values.tolist()):
        grouped.setdefault(value, []).append(index)
    return {key: np.asarray(idx, dtype=np.int64) for key, idx in grouped.items()}


def _collect(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    hutchinson_probes: int,
    action_timestep: str,
    expected_tokens: int,
    std_k: float,
    skip_first_token: bool,
) -> ColumnTable:
    engine = adapter.engine
    if engine is None:
        raise RuntimeError("Adapter has no engine.")
    model = engine.entry.model
    widths = {name: int(module.weight.shape[1]) for name, module in targets}
    current_step: list[int | None] = [None]
    captures: dict[str, list[tuple[int, torch.Tensor]]] = {
        name: [] for name, _ in targets
    }

    def make_hook(name: str):
        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            x = inputs[0]
            if not (x.requires_grad or x.grad_fn is not None):
                raise RuntimeError(f"{name} input is not on the autograd graph.")
            x.retain_grad()
            captures[name].append((int(current_step[0]), x))

        return hook

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    parts: list[ColumnTable] = []
    total_runs = len(batches) * noise_ensemble_k
    try:
        with adapter.fisher_forward_context(
            lambda step: current_step.__setitem__(0, int(step))
        ):
            for noise_index in range(noise_ensemble_k):
                print(
                    f"[forward {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples=0..{len(batches) - 1} "
                    f"conditions_done={(noise_index + 1) * len(batches)}/{total_runs}",
                    flush=True,
                )
                for values in captures.values():
                    values.clear()
                model.zero_grad(set_to_none=True)
                current_step[0] = None
                actions = adapter.forward_differentiable(
                    batches,
                    sample_indices=list(range(len(batches))),
                    noise_index=noise_index,
                )
                missing = [name for name, _ in targets if not captures[name]]
                if missing:
                    raise RuntimeError(f"No activations captured for: {missing[:5]}")

                batch_size = int(actions.shape[0])
                jac_sq: dict[tuple[str, int], torch.Tensor] = {}
                acts: dict[tuple[str, int], torch.Tensor] = {}
                for name, _module in targets:
                    width = widths[name]
                    for step, x in captures[name]:
                        key = (name, step)
                        flat = x.detach().float().reshape(
                            batch_size, expected_tokens, width
                        )
                        acts[key] = flat
                        jac_sq[key] = torch.zeros(
                            (batch_size, expected_tokens, width),
                            dtype=torch.float32,
                            device=x.device,
                        )

                selected_actions = select_fisher_actions(
                    actions,
                    timestep=action_timestep,
                    action_dim=resolve_fisher_action_dim(adapter),
                )
                actions_flat = selected_actions.reshape(batch_size, -1)
                n_action_dims = int(actions_flat.shape[1])
                for probe in range(hutchinson_probes):
                    for layer_captures in captures.values():
                        for _step, x in layer_captures:
                            if x.grad is not None:
                                x.grad.zero_()
                    model.zero_grad(set_to_none=True)
                    signs = torch.randint(
                        0,
                        2,
                        (batch_size, n_action_dims),
                        device=actions.device,
                        dtype=torch.int64,
                    ).to(actions.dtype)
                    signs.mul_(2).sub_(1)
                    actions_flat.backward(
                        signs,
                        retain_graph=(probe < hutchinson_probes - 1),
                    )
                    scale = 1.0 / float(hutchinson_probes)
                    for name, _module in targets:
                        width = widths[name]
                        for step, x in captures[name]:
                            if x.grad is None:
                                raise RuntimeError(
                                    f"No action gradient for {name} at step {step}."
                                )
                            grad = x.grad.detach().float().reshape(
                                batch_size, expected_tokens, width
                            )
                            jac_sq[(name, step)].add_(grad.square(), alpha=scale)
                    print(
                        f"  probe {probe + 1}/{hutchinson_probes}",
                        flush=True,
                    )

                for (name, step), act in acts.items():
                    sens = jac_sq[(name, step)].clamp_min(0).sqrt()
                    for sample in range(batch_size):
                        site = _site_column_stats(
                            act[sample],
                            sens[sample],
                            std_k=std_k,
                            skip_first_token=skip_first_token,
                        )
                        if site.n_selected == 0:
                            continue
                        parts.append(
                            _site_to_table(
                                site,
                                layer=name,
                                step=step,
                                sample=sample,
                                noise=noise_index,
                            )
                        )
                del jac_sq, acts
    finally:
        for handle in handles:
            handle.remove()
    return _concat_tables(parts)


def _write_summary(
    table: ColumnTable,
    path: Path,
    *,
    metadata: list[str],
) -> None:
    win = table.mean_win("shoulder", "massive")
    lines = [
        *metadata,
        "",
        "P(mean |g|_shoulder > mean |g|_massive) per selected column:",
        f"  comparable={win.n}/{table.n_columns}",
        f"  P(shoulder > massive)={win.p_greater:.4f}  n={win.n_greater}",
        f"  P(massive > shoulder)={win.p_less:.4f}  n={win.n_less}",
        f"  P(tie)={win.p_tie:.4f}  n={win.n_tie}",
        "",
        "Within-channel mean |g| ratios (median of per-column mean ratios):",
    ]
    for left, right in RATIO_PAIRS:
        summary = _summarize_finite(table.ratio(left, right, stat="mean"))
        lines.append(
            f"  {left}/{right}: n={summary.n}/{table.n_columns} "
            f"p25={summary.p25:.4f} p50={summary.p50:.4f} "
            f"p75={summary.p75:.4f} mean={summary.mean:.4f}"
        )
    lines.append("")
    lines.append("Per-denoise-step P(shoulder mean |g| > massive mean |g|):")
    by_step = _group_indices(table.step)
    for step in sorted(by_step):
        sub = _index_table(table, by_step[step])
        step_win = sub.mean_win("shoulder", "massive")
        ratio = _summarize_finite(sub.ratio("shoulder", "massive", stat="mean"))
        lines.append(
            f"  step={int(step):02d} n={step_win.n}/{sub.n_columns} "
            f"P(S>M)={step_win.p_greater:.4f} P(M>S)={step_win.p_less:.4f} "
            f"P(tie)={step_win.p_tie:.4f} mean_S/M_p50={ratio.p50:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _index_table(table: ColumnTable, idx: np.ndarray) -> ColumnTable:
    return ColumnTable(
        **{field: getattr(table, field)[idx] for field in ColumnTable.__dataclass_fields__}
    )


def _write_group_csv(
    table: ColumnTable,
    path: Path,
    *,
    group: str,
) -> None:
    values = getattr(table, group)
    grouped = _group_indices(values)
    fieldnames = [
        group,
        "n_columns",
        "n_comparable_sm",
        "p_shoulder_gt_massive",
        "p_massive_gt_shoulder",
        "p_tie",
        "n_ms",
        "n_mo",
        "n_so",
        "mean_sm_p50",
        "mean_ms_p50",
        "mean_mo_p50",
        "mean_so_p50",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(grouped, key=lambda item: (str(type(item)), str(item))):
            sub = _index_table(table, grouped[key])
            win = sub.mean_win("shoulder", "massive")
            sm = _summarize_finite(sub.ratio("shoulder", "massive", stat="mean"))
            ms = _summarize_finite(sub.ratio("massive", "shoulder", stat="mean"))
            mo = _summarize_finite(sub.ratio("massive", "ordinary", stat="mean"))
            so = _summarize_finite(sub.ratio("shoulder", "ordinary", stat="mean"))
            writer.writerow(
                {
                    group: key,
                    "n_columns": sub.n_columns,
                    "n_comparable_sm": win.n,
                    "p_shoulder_gt_massive": win.p_greater,
                    "p_massive_gt_shoulder": win.p_less,
                    "p_tie": win.p_tie,
                    "n_ms": ms.n,
                    "n_mo": mo.n,
                    "n_so": so.n,
                    "mean_sm_p50": sm.p50,
                    "mean_ms_p50": ms.p50,
                    "mean_mo_p50": mo.p50,
                    "mean_so_p50": so.p50,
                }
            )


def _plot_ratio_hist(table: ColumnTable, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
    colors = {
        ("massive", "shoulder"): CLASS_COLORS["massive"],
        ("massive", "ordinary"): "#8172B3",
        ("shoulder", "ordinary"): CLASS_COLORS["shoulder"],
    }
    for pair in RATIO_PAIRS:
        values = table.ratio(*pair, stat="mean")
        finite = values[np.isfinite(values) & (values > 0)]
        if finite.size == 0:
            continue
        log_v = np.log10(finite)
        summary = _summarize_finite(finite)
        ax.hist(
            log_v,
            bins=48,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=colors[pair],
            label=(
                f"{pair[0]}/{pair[1]} n={summary.n} "
                f"p50={summary.p50:.2f}"
            ),
        )
        ax.axvline(
            np.log10(summary.p50),
            color=colors[pair],
            linestyle="--",
            linewidth=1.0,
        )
    ax.axvline(0.0, color="0.4", linewidth=1.0)
    ax.set_xlabel("log10 within-column mean |g| ratio")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_by_step(table: ColumnTable, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    by_step = _group_indices(table.step)
    steps = np.asarray(sorted(by_step), dtype=np.int64)
    p_s, p_m, p_tie = [], [], []
    for step in steps:
        win = _index_table(table, by_step[int(step)]).mean_win("shoulder", "massive")
        p_s.append(win.p_greater)
        p_m.append(win.p_less)
        p_tie.append(win.p_tie)
    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)
    ax.plot(
        steps,
        p_s,
        color=CLASS_COLORS["shoulder"],
        linewidth=1.8,
        label="P(shoulder > massive)",
    )
    ax.plot(
        steps,
        p_m,
        color=CLASS_COLORS["massive"],
        linewidth=1.8,
        label="P(massive > shoulder)",
    )
    ax.plot(
        steps,
        p_tie,
        color="0.45",
        linewidth=1.4,
        linestyle="--",
        label="P(tie)",
    )
    ax.axhline(0.5, color="0.4", linewidth=1.0)
    ax.set_xlabel("denoise step")
    ax.set_ylabel("fraction of comparable columns")
    ax.set_ylim(0.0, 1.0)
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
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--noise-ensemble-k", type=int, default=4)
    parser.add_argument("--hutchinson-probes", type=int, default=8)
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument(
        "--action-timestep",
        default="all",
        help="Executed action indices used by the Jacobian: 'all' or e.g. '0,1,2'.",
    )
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
    if args.num_samples < 1 or args.noise_ensemble_k < 1:
        raise ValueError("num-samples and noise-ensemble-k must be positive.")
    if args.hutchinson_probes < 1:
        raise ValueError("hutchinson-probes must be positive.")
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    adapter = _adapter_from_args(args)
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
        f"tokens={runtime.n_tokens} skip_first={skip_first_token} conditions="
        f"{args.num_samples}x{args.noise_ensemble_k} probes={args.hutchinson_probes}",
        flush=True,
    )
    table = _collect(
        adapter,
        targets,
        batches,
        noise_ensemble_k=args.noise_ensemble_k,
        hutchinson_probes=args.hutchinson_probes,
        action_timestep=args.action_timestep,
        expected_tokens=runtime.n_tokens,
        std_k=args.outlier_std_k,
        skip_first_token=skip_first_token,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "within_channel_columns.npz",
        layer=table.layer,
        step=table.step,
        sample=table.sample,
        noise=table.noise,
        n_massive=table.n_massive,
        n_shoulder=table.n_shoulder,
        n_ordinary=table.n_ordinary,
        mean_massive=table.mean_massive,
        mean_shoulder=table.mean_shoulder,
        mean_ordinary=table.mean_ordinary,
        med_massive=table.med_massive,
        med_shoulder=table.med_shoulder,
        med_ordinary=table.med_ordinary,
        rank_massive=table.rank_massive,
        rank_shoulder=table.rank_shoulder,
        rank_ordinary=table.rank_ordinary,
        ratio_ms=table.ratio("massive", "shoulder", stat="mean"),
        ratio_mo=table.ratio("massive", "ordinary", stat="mean"),
        ratio_so=table.ratio("shoulder", "ordinary", stat="mean"),
    )
    summary_path = args.output_dir / "summary.txt"
    step_csv = args.output_dir / "within_channel_by_step.csv"
    layer_csv = args.output_dir / "within_channel_by_layer.csv"
    hist_path = args.output_dir / "within_channel_mean_ratio_hist.png"
    step_path = args.output_dir / "within_channel_mean_win_by_step.png"
    metadata = [
        f"model={args.model}",
        f"conditions={args.num_samples} samples x {args.noise_ensemble_k} noises "
        f"= {args.num_samples * args.noise_ensemble_k}",
        f"hutchinson_probes={args.hutchinson_probes}",
        f"layers={len(targets)} selected_columns={table.n_columns}",
        "gradient=sqrt(sum_action_dims (d action / d activation)^2)",
        "classification=per forward, MAD channels, channel_mad band",
        "comparison=within selected channel mean |g|; unselected ignored",
        "score=1 if mean_shoulder > mean_massive else 0; report P(score=1)",
    ]
    _write_summary(table, summary_path, metadata=metadata)
    _write_group_csv(table, step_csv, group="step")
    _write_group_csv(table, layer_csv, group="layer")
    _plot_ratio_hist(
        table,
        hist_path,
        title=f"{args.model}: within-channel mean |g| ratios",
    )
    _plot_by_step(
        table,
        step_path,
        title=f"{args.model}: P(mean |g|_shoulder > mean |g|_massive) by denoise step",
    )
    print(summary_path.read_text(encoding="utf-8"), flush=True)
    for path in (summary_path, step_csv, layer_csv, hist_path, step_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}.")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
