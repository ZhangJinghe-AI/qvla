#!/usr/bin/env python
"""Rank DiT channels by total action-Jacobian vs MAD selective.

Each sample × noise × DiT linear × denoise step is one table ``(T, C)``.
On that table only:

* MAD-select channels from per-channel amax (same rule as clip)
* ``g_{t,j} = sqrt(sum_m (d action_m / d x_{t,j})^2)`` via Hutchinson
* channel score ``S_j = sum_t g_{t,j}`` (GR00T drops the leading state token)
* rank channels by ``S``; ``rank=1`` is the largest score
* ``P@k = |Sel ∩ Top-k(S)| / k`` against random baseline ``k/C``
* percentile ``p_j = (rank_j - 1) / (C - 1)`` with 0 = most important

Tables with ``k=0`` are skipped. Layers are never concatenated into one ranking.

Example::

    CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 uv run python \
      tools/analyze_dit_channel_grad_rank.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \
      --num-samples 4 --noise-ensemble-k 4 --hutchinson-probes 8 \
      --output-dir tools/img/dit_channel_grad_rank_pi05_s4n4
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, fields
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
from qvla.build.fisher.collectors import OutputHessianFisherCollector  # noqa: E402
from qvla.build.fisher.common import select_fisher_actions  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402

PERCENTILE_BINS = 200
SELECTED_COLOR = "#C44E52"
UNSELECTED_COLOR = "#4C72B0"
SCORE_INPUT_GRAD = "input_grad"
SCORE_OUTPUT_HESSIAN = "output_hessian"
SCORE_KINDS = (SCORE_INPUT_GRAD, SCORE_OUTPUT_HESSIAN)
SCORE_YLABEL = {
    SCORE_INPUT_GRAD: "S_j = sum_t g_{t,j}",
    SCORE_OUTPUT_HESSIAN: "F_c = sum_t s_t x_{t,c}^2",
}


@dataclass(frozen=True)
class SiteRank:
    selected: torch.Tensor
    scores: torch.Tensor
    ranks: torch.Tensor
    percentiles: torch.Tensor
    order: torch.Tensor
    k: int
    n_channels: int
    n_hit: int
    p_at_k: float
    baseline: float
    enrichment: float
    median_p_selected: float
    median_p_unselected: float


@dataclass(frozen=True)
class TableRow:
    layer: str
    step: int
    sample: int
    noise: int
    n_channels: int
    k: int
    n_hit: int
    p_at_k: float
    baseline: float
    enrichment: float
    median_p_selected: float
    median_p_unselected: float


@dataclass
class ExampleSite:
    layer: str
    step: int
    sample: int
    noise: int
    scores: np.ndarray
    selected: np.ndarray
    k: int
    p_at_k: float


@dataclass
class RankBundle:
    rows: list[TableRow]
    n_empty: int
    selected_percentiles: np.ndarray
    selected_hist: np.ndarray
    unselected_hist: np.ndarray
    example: ExampleSite | None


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


def _mad_selected_channels(
    activation: torch.Tensor,
    *,
    skip_first_token: bool,
) -> torch.Tensor:
    """Cross-channel MAD mask on per-column amax, matching clip."""
    if activation.ndim != 2:
        raise ValueError(
            f"activation must be (tokens, channels), got {tuple(activation.shape)}."
        )
    values = activation.abs().to(torch.float32)
    stat = values[1:] if skip_first_token else values
    return detail._select_channels_device(stat.amax(dim=0))


def _channel_total_sensitivity(
    sensitivity: torch.Tensor,
    *,
    skip_first_token: bool,
) -> torch.Tensor:
    """``S_j = sum_t g_{t,j}``. GR00T drops the leading state token."""
    if sensitivity.ndim != 2:
        raise ValueError(
            "sensitivity must be (tokens, channels), got "
            f"{tuple(sensitivity.shape)}."
        )
    if skip_first_token:
        if int(sensitivity.shape[0]) < 2:
            raise ValueError("skip_first_token needs at least two token rows.")
        return sensitivity[1:].to(torch.float32).sum(dim=0)
    return sensitivity.to(torch.float32).sum(dim=0)


def _output_hessian_scores(
    activation: torch.Tensor,
    token_s: torch.Tensor,
    *,
    skip_first_token: bool,
) -> torch.Tensor:
    """``F_c = sum_t s_t x_{t,c}^2``. ``token_s`` is per-token ``||d a / d y_t||^2``."""
    if activation.ndim != 2:
        raise ValueError(
            f"activation must be (tokens, channels), got {tuple(activation.shape)}."
        )
    if token_s.shape != activation.shape[:1]:
        raise ValueError(
            "token_s must be (tokens,), got "
            f"{tuple(token_s.shape)} vs tokens={activation.shape[0]}."
        )
    x = activation.to(torch.float32)
    s_t = token_s.to(torch.float32)
    if skip_first_token:
        if int(x.shape[0]) < 2:
            raise ValueError("skip_first_token needs at least two token rows.")
        x = x[1:]
        s_t = s_t[1:]
    return (s_t.unsqueeze(1) * x.square()).sum(dim=0)


def _competition_ranks(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``rank_j = 1 + |{k: S_k > S_j}|``. Ties share the min rank.

    ``order`` is argsort descending (stable); first ``k`` entries are Top-k.
    """
    if scores.ndim != 1 or int(scores.numel()) < 2:
        raise ValueError(
            f"scores must be a 1D tensor with >=2 channels, got {tuple(scores.shape)}."
        )
    n_channels = int(scores.numel())
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_scores = scores.index_select(0, order)
    is_new = torch.ones(n_channels, dtype=torch.bool, device=scores.device)
    is_new[1:] = sorted_scores[1:] != sorted_scores[:-1]
    positions = torch.arange(n_channels, device=scores.device, dtype=torch.int64)
    marks = torch.where(is_new, positions + 1, torch.zeros_like(positions))
    ranked_sorted = marks.cummax(dim=0).values
    ranks = torch.empty(n_channels, dtype=torch.int64, device=scores.device)
    ranks[order] = ranked_sorted
    return ranks, order


def _percentiles(ranks: torch.Tensor, n_channels: int) -> torch.Tensor:
    if n_channels < 2:
        raise ValueError(f"Need at least two channels to form a percentile, got {n_channels}.")
    return (ranks.to(torch.float64) - 1.0) / float(n_channels - 1)


def _hist_add(counts: np.ndarray, values: np.ndarray) -> None:
    if values.size == 0:
        return
    clipped = np.clip(values.astype(np.float64), 0.0, 1.0)
    n_bins = int(counts.shape[0])
    indices = np.minimum((clipped * n_bins).astype(np.int64), n_bins - 1)
    counts += np.bincount(indices, minlength=n_bins).astype(np.float64)


def _site_rank_from_scores(
    activation: torch.Tensor,
    scores: torch.Tensor,
    *,
    skip_first_token: bool,
) -> SiteRank | None:
    """Rank one table by ``scores``. ``None`` when MAD selects no channels."""
    if scores.ndim != 1 or int(scores.numel()) != int(activation.shape[1]):
        raise ValueError(
            "scores must be (channels,) matching activation, got "
            f"{tuple(scores.shape)} vs {tuple(activation.shape)}."
        )
    selected = _mad_selected_channels(
        activation, skip_first_token=skip_first_token
    )
    k = int(selected.sum().item())
    n_channels = int(activation.shape[1])
    if k < 1 or n_channels < 2:
        return None
    ranks, order = _competition_ranks(scores)
    topk = torch.zeros(n_channels, dtype=torch.bool, device=activation.device)
    topk[order[:k]] = True
    n_hit = int((selected & topk).sum().item())
    p_at_k = n_hit / float(k)
    baseline = k / float(n_channels)
    enrichment = p_at_k / baseline
    percentiles = _percentiles(ranks, n_channels)
    p_selected = percentiles[selected]
    p_unselected = percentiles[~selected]
    return SiteRank(
        selected=selected,
        scores=scores,
        ranks=ranks,
        percentiles=percentiles,
        order=order,
        k=k,
        n_channels=n_channels,
        n_hit=n_hit,
        p_at_k=p_at_k,
        baseline=baseline,
        enrichment=enrichment,
        median_p_selected=float(p_selected.median().item()),
        median_p_unselected=(
            float(p_unselected.median().item()) if p_unselected.numel() else float("nan")
        ),
    )


def _site_rank(
    activation: torch.Tensor,
    sensitivity: torch.Tensor,
    *,
    skip_first_token: bool,
) -> SiteRank | None:
    """Rank one table by input-grad ``S_j = sum_t g_{t,j}``."""
    if activation.shape != sensitivity.shape:
        raise ValueError(
            "activation/sensitivity shape mismatch: "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    scores = _channel_total_sensitivity(
        sensitivity, skip_first_token=skip_first_token
    )
    return _site_rank_from_scores(
        activation, scores, skip_first_token=skip_first_token
    )


def _row_from_site(
    site: SiteRank,
    *,
    layer: str,
    step: int,
    sample: int,
    noise: int,
) -> TableRow:
    return TableRow(
        layer=layer,
        step=step,
        sample=sample,
        noise=noise,
        n_channels=site.n_channels,
        k=site.k,
        n_hit=site.n_hit,
        p_at_k=site.p_at_k,
        baseline=site.baseline,
        enrichment=site.enrichment,
        median_p_selected=site.median_p_selected,
        median_p_unselected=site.median_p_unselected,
    )


def _example_from_site(
    site: SiteRank,
    *,
    layer: str,
    step: int,
    sample: int,
    noise: int,
) -> ExampleSite:
    return ExampleSite(
        layer=layer,
        step=step,
        sample=sample,
        noise=noise,
        scores=site.scores.detach().cpu().numpy(),
        selected=site.selected.detach().cpu().numpy().astype(bool),
        k=site.k,
        p_at_k=site.p_at_k,
    )


def _summarize_finite(values: np.ndarray) -> tuple[int, float, float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0, float("nan"), float("nan"), float("nan")
    return (
        int(finite.size),
        float(np.quantile(finite, 0.25)),
        float(np.quantile(finite, 0.50)),
        float(np.mean(finite)),
    )


def _record_ranked_site(
    site: SiteRank,
    *,
    layer: str,
    step: int,
    sample: int,
    noise: int,
    example_step: int,
    rows: list[TableRow],
    selected_parts: list[np.ndarray],
    selected_hist: np.ndarray,
    unselected_hist: np.ndarray,
    example: ExampleSite | None,
) -> ExampleSite | None:
    rows.append(
        _row_from_site(
            site,
            layer=layer,
            step=step,
            sample=sample,
            noise=noise,
        )
    )
    p_sel = site.percentiles[site.selected].detach().cpu().numpy()
    p_uns = site.percentiles[~site.selected].detach().cpu().numpy()
    selected_parts.append(np.asarray(p_sel, dtype=np.float64))
    _hist_add(selected_hist, p_sel)
    _hist_add(unselected_hist, p_uns)
    snapshot = _example_from_site(
        site,
        layer=layer,
        step=step,
        sample=sample,
        noise=noise,
    )
    if example is None:
        return snapshot
    if sample == 0 and step == example_step and example.step != example_step:
        return snapshot
    return example


def _collect(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    hutchinson_probes: int,
    action_timestep: str,
    expected_tokens: int,
    skip_first_token: bool,
    example_step: int,
    score: str = SCORE_INPUT_GRAD,
) -> RankBundle:
    if score not in SCORE_KINDS:
        raise ValueError(f"Unknown score {score!r}; expected one of {SCORE_KINDS}.")
    engine = adapter.engine
    if engine is None:
        raise RuntimeError("Adapter has no engine.")
    model = engine.entry.model
    widths = {name: int(module.weight.shape[1]) for name, module in targets}
    current_step: list[int | None] = [None]
    input_captures: dict[str, list[tuple[int, torch.Tensor]]] = {
        name: [] for name, _ in targets
    }
    output_captures: dict[str, list[tuple[int, torch.Tensor, torch.Tensor]]] = {
        name: [] for name, _ in targets
    }

    def make_input_hook(name: str):
        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            x = inputs[0]
            if not (x.requires_grad or x.grad_fn is not None):
                raise RuntimeError(f"{name} input is not on the autograd graph.")
            x.retain_grad()
            input_captures[name].append((int(current_step[0]), x))

        return hook

    def make_output_hook(name: str):
        def hook(_module, inputs, output):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            x = inputs[0]
            y = OutputHessianFisherCollector._unwrap_linear_output(name, output)
            if not (y.requires_grad or y.grad_fn is not None):
                raise RuntimeError(f"{name} output is not on the autograd graph.")
            y.retain_grad()
            output_captures[name].append((int(current_step[0]), x, y))

        return hook

    if score == SCORE_OUTPUT_HESSIAN:
        handles = [
            module.register_forward_hook(make_output_hook(name))
            for name, module in targets
        ]
    else:
        handles = [
            module.register_forward_pre_hook(make_input_hook(name))
            for name, module in targets
        ]
    rows: list[TableRow] = []
    selected_parts: list[np.ndarray] = []
    selected_hist = np.zeros(PERCENTILE_BINS, dtype=np.float64)
    unselected_hist = np.zeros(PERCENTILE_BINS, dtype=np.float64)
    n_empty = 0
    example: ExampleSite | None = None
    total_runs = len(batches) * noise_ensemble_k
    try:
        with adapter.fisher_forward_context(
            lambda step: current_step.__setitem__(0, int(step))
        ):
            for noise_index in range(noise_ensemble_k):
                print(
                    f"[forward {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples=0..{len(batches) - 1} "
                    f"conditions_done={(noise_index + 1) * len(batches)}/{total_runs} "
                    f"score={score}",
                    flush=True,
                )
                for values in input_captures.values():
                    values.clear()
                for values in output_captures.values():
                    values.clear()
                model.zero_grad(set_to_none=True)
                current_step[0] = None
                actions = adapter.forward_differentiable(
                    batches,
                    sample_indices=list(range(len(batches))),
                    noise_index=noise_index,
                )
                if score == SCORE_OUTPUT_HESSIAN:
                    missing = [name for name, _ in targets if not output_captures[name]]
                else:
                    missing = [name for name, _ in targets if not input_captures[name]]
                if missing:
                    raise RuntimeError(f"No activations captured for: {missing[:5]}")

                batch_size = int(actions.shape[0])
                selected_actions = select_fisher_actions(
                    actions,
                    timestep=action_timestep,
                    action_dim=resolve_fisher_action_dim(adapter),
                )
                actions_flat = selected_actions.reshape(batch_size, -1)
                n_action_dims = int(actions_flat.shape[1])

                if score == SCORE_OUTPUT_HESSIAN:
                    acts: dict[tuple[str, int], torch.Tensor] = {}
                    token_s: dict[tuple[str, int], torch.Tensor] = {}
                    for name, _module in targets:
                        width = widths[name]
                        for step, x, y in output_captures[name]:
                            key = (name, step)
                            acts[key] = x.detach().float().reshape(
                                batch_size, expected_tokens, width
                            )
                            token_s[key] = torch.zeros(
                                (batch_size, expected_tokens),
                                dtype=torch.float32,
                                device=y.device,
                            )
                    for probe in range(hutchinson_probes):
                        for layer_captures in output_captures.values():
                            for _step, _x, y in layer_captures:
                                if y.grad is not None:
                                    y.grad.zero_()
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
                            for step, _x, y in output_captures[name]:
                                if y.grad is None:
                                    raise RuntimeError(
                                        f"No action gradient for {name} output at step {step}."
                                    )
                                grad = y.grad.detach().float().reshape(
                                    batch_size, expected_tokens, -1
                                )
                                token_s[(name, step)].add_(
                                    grad.square().sum(dim=-1),
                                    alpha=scale,
                                )
                        print(
                            f"  probe {probe + 1}/{hutchinson_probes}",
                            flush=True,
                        )
                    for (name, step), act in acts.items():
                        s_map = token_s[(name, step)]
                        for sample in range(batch_size):
                            scores = _output_hessian_scores(
                                act[sample],
                                s_map[sample],
                                skip_first_token=skip_first_token,
                            )
                            site = _site_rank_from_scores(
                                act[sample],
                                scores,
                                skip_first_token=skip_first_token,
                            )
                            if site is None:
                                n_empty += 1
                                continue
                            example = _record_ranked_site(
                                site,
                                layer=name,
                                step=step,
                                sample=sample,
                                noise=noise_index,
                                example_step=example_step,
                                rows=rows,
                                selected_parts=selected_parts,
                                selected_hist=selected_hist,
                                unselected_hist=unselected_hist,
                                example=example,
                            )
                    del acts, token_s
                else:
                    jac_sq: dict[tuple[str, int], torch.Tensor] = {}
                    acts = {}
                    for name, _module in targets:
                        width = widths[name]
                        for step, x in input_captures[name]:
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
                    for probe in range(hutchinson_probes):
                        for layer_captures in input_captures.values():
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
                            for step, x in input_captures[name]:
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
                            site = _site_rank(
                                act[sample],
                                sens[sample],
                                skip_first_token=skip_first_token,
                            )
                            if site is None:
                                n_empty += 1
                                continue
                            example = _record_ranked_site(
                                site,
                                layer=name,
                                step=step,
                                sample=sample,
                                noise=noise_index,
                                example_step=example_step,
                                rows=rows,
                                selected_parts=selected_parts,
                                selected_hist=selected_hist,
                                unselected_hist=unselected_hist,
                                example=example,
                            )
                    del jac_sq, acts
    finally:
        for handle in handles:
            handle.remove()
    selected_percentiles = (
        np.concatenate(selected_parts, axis=0)
        if selected_parts
        else np.zeros(0, dtype=np.float64)
    )
    return RankBundle(
        rows=rows,
        n_empty=n_empty,
        selected_percentiles=selected_percentiles,
        selected_hist=selected_hist,
        unselected_hist=unselected_hist,
        example=example,
    )


def _cdf_from_hist(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, int(counts.shape[0]) + 1)
    total = float(counts.sum())
    if total <= 0.0:
        return edges, np.zeros_like(edges)
    cdf = np.concatenate([[0.0], np.cumsum(counts) / total])
    return edges, cdf


def _write_summary(bundle: RankBundle, path: Path, *, metadata: list[str]) -> None:
    if not bundle.rows:
        path.write_text("\n".join([*metadata, "", "No MAD-selected tables."]) + "\n")
        return
    p_at_k = np.asarray([row.p_at_k for row in bundle.rows], dtype=np.float64)
    enrichment = np.asarray([row.enrichment for row in bundle.rows], dtype=np.float64)
    baseline = np.asarray([row.baseline for row in bundle.rows], dtype=np.float64)
    n_p, p25_p, p50_p, mean_p = _summarize_finite(bundle.selected_percentiles)
    _n_e, e25, e50, mean_e = _summarize_finite(enrichment)
    lines = [
        *metadata,
        "",
        f"tables={len(bundle.rows)} empty_k0={bundle.n_empty}",
        f"mean_k={np.mean([row.k for row in bundle.rows]):.2f} "
        f"mean_C={np.mean([row.n_channels for row in bundle.rows]):.2f}",
        f"mean_P@k={float(p_at_k.mean()):.4f}  mean_k/C={float(baseline.mean()):.4f}",
        f"enrichment P@k/(k/C): mean={mean_e:.4f}  median={e50:.4f}  p25={e25:.4f}",
        f"selected percentile (0=top): n={n_p}  median={p50_p:.4f}  p25={p25_p:.4f}  "
        f"mean={mean_p:.4f}",
        "",
        "Per-denoise-step means:",
    ]
    by_step: dict[int, list[TableRow]] = {}
    for row in bundle.rows:
        by_step.setdefault(row.step, []).append(row)
    for step in sorted(by_step):
        group = by_step[step]
        step_p = float(np.mean([row.p_at_k for row in group]))
        step_b = float(np.mean([row.baseline for row in group]))
        step_e = float(np.mean([row.enrichment for row in group]))
        lines.append(
            f"  step={step:02d} n={len(group)}  mean_P@k={step_p:.4f}  "
            f"mean_k/C={step_b:.4f}  mean_enrich={step_e:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tables_csv(rows: list[TableRow], path: Path) -> None:
    fieldnames = [field.name for field in fields(TableRow)]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def _plot_percentile_cdf(
    bundle: RankBundle,
    path: Path,
    *,
    title: str,
    xlabel: str = "importance-rank percentile (0 = most important)",
) -> None:
    import matplotlib.pyplot as plt

    sel_x, sel_y = _cdf_from_hist(bundle.selected_hist)
    uns_x, uns_y = _cdf_from_hist(bundle.unselected_hist)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.plot([0.0, 1.0], [0.0, 1.0], color="0.65", linewidth=1.0, linestyle="--", label="random")
    ax.plot(
        uns_x,
        uns_y,
        color=UNSELECTED_COLOR,
        linewidth=1.8,
        drawstyle="steps-post",
        label="unselected",
    )
    ax.plot(
        sel_x,
        sel_y,
        color=SELECTED_COLOR,
        linewidth=2.0,
        drawstyle="steps-post",
        label="MAD selected",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CDF")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_enrichment(bundle: RankBundle, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    if not bundle.rows:
        return
    enrichment = np.asarray([row.enrichment for row in bundle.rows], dtype=np.float64)
    by_step: dict[int, list[float]] = {}
    for row in bundle.rows:
        by_step.setdefault(row.step, []).append(row.enrichment)
    steps = np.asarray(sorted(by_step), dtype=np.int64)
    step_mean = np.asarray([float(np.mean(by_step[int(step)])) for step in steps])
    fig, (ax_box, ax_step) = plt.subplots(
        1, 2, figsize=(10.4, 4.4), constrained_layout=True
    )
    ax_box.boxplot(
        enrichment,
        widths=0.45,
        showfliers=False,
        medianprops={"color": SELECTED_COLOR, "linewidth": 1.8},
        boxprops={"color": "#1f4e79"},
        whiskerprops={"color": "#1f4e79"},
        capprops={"color": "#1f4e79"},
    )
    ax_box.axhline(1.0, color="0.45", linewidth=1.0, linestyle="--", label="random = 1")
    ax_box.set_xticks([1])
    ax_box.set_xticklabels([f"n={len(bundle.rows)} tables"])
    ax_box.set_ylabel("P@k / (k/C)")
    ax_box.set_title("all tables")
    ax_box.grid(axis="y", alpha=0.25)
    ax_box.legend(fontsize=8)
    ax_step.plot(
        steps,
        step_mean,
        color="#1f4e79",
        marker="o",
        linewidth=1.8,
        label="mean enrichment",
    )
    ax_step.axhline(1.0, color="0.45", linewidth=1.0, linestyle="--")
    ax_step.set_xlabel("denoise step")
    ax_step.set_ylabel("P@k / (k/C)")
    ax_step.set_title("by denoise step")
    ax_step.grid(alpha=0.25)
    fig.suptitle(title)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_example_table(
    example: ExampleSite | None,
    path: Path,
    *,
    title: str,
    ylabel: str = SCORE_YLABEL[SCORE_INPUT_GRAD],
    xlabel: str = "channels sorted by importance (left = largest)",
) -> None:
    import matplotlib.pyplot as plt

    if example is None or example.scores.size == 0:
        return
    order = np.argsort(-example.scores, kind="stable")
    scores = example.scores[order]
    selected = example.selected[order]
    xs = np.arange(scores.shape[0])
    fig, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    ax.bar(
        xs[~selected],
        scores[~selected],
        color=UNSELECTED_COLOR,
        width=1.0,
        linewidth=0,
        label="unselected",
    )
    ax.bar(
        xs[selected],
        scores[selected],
        color=SELECTED_COLOR,
        width=1.0,
        linewidth=0,
        label="MAD selected",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{title}\n{example.layer}  step={example.step}  "
        f"sample={example.sample} noise={example.noise}  "
        f"k={example.k}  P@k={example.p_at_k:.3f}"
    )
    ax.grid(axis="y", alpha=0.25)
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
    parser.add_argument(
        "--score",
        choices=SCORE_KINDS,
        default=SCORE_INPUT_GRAD,
        help="Channel importance: input Jacobian sum, or output-hessian F_c=sum s_t x^2.",
    )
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
    example_step = int(runtime.num_steps) // 2
    print(
        f"model={args.model} layers={len(targets)} steps={runtime.num_steps} "
        f"tokens={runtime.n_tokens} skip_first={skip_first_token} conditions="
        f"{args.num_samples}x{args.noise_ensemble_k} probes={args.hutchinson_probes} "
        f"score={args.score}",
        flush=True,
    )
    bundle = _collect(
        adapter,
        targets,
        batches,
        noise_ensemble_k=args.noise_ensemble_k,
        hutchinson_probes=args.hutchinson_probes,
        action_timestep=args.action_timestep,
        expected_tokens=runtime.n_tokens,
        skip_first_token=skip_first_token,
        example_step=example_step,
        score=args.score,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.score == SCORE_OUTPUT_HESSIAN:
        score_lines = [
            "score=output_hessian",
            "s_t=sum_output ((d action / d y_t)^2) via Hutchinson",
            "F_c=sum_tokens s_t x_{t,c}^2 (GR00T skips token 0)",
        ]
        rank_label = "output-hessian F_c"
    else:
        score_lines = [
            "score=input_grad",
            "gradient=sqrt(sum_action_dims (d action / d activation)^2)",
            "S_j=sum_tokens g_{t,j} (GR00T skips token 0)",
        ]
        rank_label = "gradient"
    metadata = [
        f"model={args.model}",
        f"conditions={args.num_samples} samples x {args.noise_ensemble_k} noises "
        f"= {args.num_samples * args.noise_ensemble_k}",
        f"hutchinson_probes={args.hutchinson_probes}",
        f"layers={len(targets)}",
        *score_lines,
        "rank within each linear x denoise step; no cross-layer pooling",
        "Sel=MAD amax channels; P@k=|Sel ∩ Top-k(S)|/k; baseline=k/C",
        "percentile p_j=(rank_j-1)/(C-1); 0=most important; skip k=0",
    ]
    _write_summary(bundle, args.output_dir / "summary.txt", metadata=metadata)
    _write_tables_csv(bundle.rows, args.output_dir / "tables.csv")
    np.savez_compressed(
        args.output_dir / "channel_grad_rank.npz",
        selected_percentiles=bundle.selected_percentiles,
        selected_hist=bundle.selected_hist,
        unselected_hist=bundle.unselected_hist,
        n_empty=np.asarray(bundle.n_empty),
    )
    _plot_percentile_cdf(
        bundle,
        args.output_dir / "selected_vs_unselected_percentile_cdf.png",
        title=f"{args.model}: MAD selected vs unselected {rank_label} percentile",
    )
    _plot_enrichment(
        bundle,
        args.output_dir / "p_at_k_enrichment.png",
        title=f"{args.model}: P@k relative to random k/C",
    )
    _plot_example_table(
        bundle.example,
        args.output_dir / "example_table_sorted_scores.png",
        title=f"{args.model}: one table, channels sorted by {rank_label}",
        ylabel=SCORE_YLABEL[args.score],
    )
    print(f"Wrote {args.output_dir / 'summary.txt'}", flush=True)
    print(f"Wrote {args.output_dir / 'selected_vs_unselected_percentile_cdf.png'}", flush=True)
    print(f"Wrote {args.output_dir / 'p_at_k_enrichment.png'}", flush=True)
    if bundle.example is not None and bundle.example.scores.size:
        print(f"Wrote {args.output_dir / 'example_table_sorted_scores.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
