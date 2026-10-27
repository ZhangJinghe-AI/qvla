#!/usr/bin/env python
"""Rank massive / normal-outlier / ordinary by mean input-grad inside a channel.

This is the within-channel counterpart of ``analyze_dit_channel_grad_rank.py``.
That script sums ``g`` over tokens and ranks **channels**. Here each
sample × noise × DiT linear × denoise step is still one ``(T, C)`` table,
gradients are still Hutchinson ``g = sqrt(sum_m (d action_m / d x)^2)``,
but the comparison is **inside** a MAD-selected channel:

* massive-outlier = ``|x| > μ+3σ``
* normal-outlier  = MAD floor ``< |x| ≤ μ+3σ``  (``channel_mad`` leftover)
* ordinary        = ``|x| ≤`` MAD floor

On a column that has all three classes, take the class-mean ``g``, then
competition-rank those three scalars (``1`` = largest mean). Average the
ranks over every complete column across denoise steps, linears, samples,
and noises. Chance is ``2.0``. Columns missing a class are skipped; they
cannot host a 1/2/3 ranking. Unselected channels are ignored.

Example::

    CUDA_VISIBLE_DEVICES=4 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_class_mean_grad_rank.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \
      --num-samples 4 --noise-ensemble-k 4 --hutchinson-probes 8 \
      --output-dir tools/img/dit_class_mean_grad_rank_pi05_s4n4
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

import analyze_dit_activation_jacobian_within_channel as within  # noqa: E402
import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.build.fisher import resolve_fisher_action_dim  # noqa: E402
from qvla.build.fisher.common import select_fisher_actions  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402

CLASS_NAMES = ("massive", "normal_outlier", "ordinary")
CLASS_LABELS = {
    "massive": "massive-outlier",
    "normal_outlier": "normal-outlier",
    "ordinary": "ordinary",
}
CLASS_COLORS = {
    "massive": "#C44E52",
    "normal_outlier": "#DD8452",
    "ordinary": "#4C72B0",
}
MEAN_FIELDS = {
    "massive": "mean_massive",
    "normal_outlier": "mean_shoulder",
    "ordinary": "mean_ordinary",
}
CHANCE_RANK = 2.0


@dataclass(frozen=True)
class RankedColumns:
    layer: np.ndarray
    step: np.ndarray
    sample: np.ndarray
    noise: np.ndarray
    n_massive: np.ndarray
    n_normal_outlier: np.ndarray
    n_ordinary: np.ndarray
    mean_massive: np.ndarray
    mean_normal_outlier: np.ndarray
    mean_ordinary: np.ndarray
    rank_massive: np.ndarray
    rank_normal_outlier: np.ndarray
    rank_ordinary: np.ndarray
    n_selected: int

    @property
    def n_complete(self) -> int:
        return int(self.step.shape[0])

    def ranks(self, name: str) -> np.ndarray:
        return getattr(self, f"rank_{name}")

    def means(self, name: str) -> np.ndarray:
        return getattr(self, f"mean_{name}")


@dataclass(frozen=True)
class RankSummary:
    n: int
    mean: float
    p25: float
    p50: float
    p75: float
    p_rank1: float
    p_rank2: float
    p_rank3: float


@dataclass
class ClassMeanTable:
    """Per selected-channel class counts and mean |g|. No token-level ranks."""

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

    @property
    def n_columns(self) -> int:
        return int(self.step.shape[0])


@dataclass(frozen=True)
class SiteMeans:
    n_selected: int
    n_massive: np.ndarray
    n_shoulder: np.ndarray
    n_ordinary: np.ndarray
    mean_massive: np.ndarray
    mean_shoulder: np.ndarray
    mean_ordinary: np.ndarray


def _empty_site_means() -> SiteMeans:
    empty = np.zeros(0, dtype=np.float64)
    return SiteMeans(
        n_selected=0,
        n_massive=empty.copy(),
        n_shoulder=empty.copy(),
        n_ordinary=empty.copy(),
        mean_massive=empty.copy(),
        mean_shoulder=empty.copy(),
        mean_ordinary=empty.copy(),
    )


def _site_class_means(
    activation: torch.Tensor,
    sensitivity: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> SiteMeans:
    """Per-selected-channel class-mean |g|. Skips medians and token midranks."""
    if activation.shape != sensitivity.shape:
        raise ValueError(
            "activation/sensitivity shape mismatch: "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    masks = within._column_class_masks(
        activation,
        std_k=std_k,
        skip_first_token=skip_first_token,
    )
    selected_idx = masks.selected.nonzero(as_tuple=False).view(-1)
    n_selected = int(selected_idx.numel())
    if n_selected == 0:
        return _empty_site_means()
    n_m, mean_m = within._masked_mean(sensitivity, masks.massive)
    n_s, mean_s = within._masked_mean(sensitivity, masks.shoulder)
    n_o, mean_o = within._masked_mean(sensitivity, masks.ordinary)

    def _take(tensor: torch.Tensor) -> np.ndarray:
        return tensor.index_select(0, selected_idx).detach().cpu().numpy().astype(
            np.float64
        )

    return SiteMeans(
        n_selected=n_selected,
        n_massive=_take(n_m),
        n_shoulder=_take(n_s),
        n_ordinary=_take(n_o),
        mean_massive=_take(mean_m),
        mean_shoulder=_take(mean_s),
        mean_ordinary=_take(mean_o),
    )


def _site_to_table(
    site: SiteMeans,
    *,
    layer: str,
    step: int,
    sample: int,
    noise: int,
) -> ClassMeanTable:
    n = site.n_selected
    return ClassMeanTable(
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
    )


def _concat_tables(parts: list[ClassMeanTable]) -> ClassMeanTable:
    if not parts:
        raise RuntimeError("No selected-channel Jacobian columns were recorded.")
    return ClassMeanTable(
        **{
            field: np.concatenate([getattr(part, field) for part in parts], axis=0)
            for field in ClassMeanTable.__dataclass_fields__
        }
    )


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
) -> ClassMeanTable:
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
    parts: list[ClassMeanTable] = []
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

                n_sites = 0
                for (name, step), act in acts.items():
                    sens = jac_sq[(name, step)].clamp_min(0).sqrt()
                    for sample in range(batch_size):
                        site = _site_class_means(
                            act[sample],
                            sens[sample],
                            std_k=std_k,
                            skip_first_token=skip_first_token,
                        )
                        if site.n_selected == 0:
                            continue
                        n_sites += site.n_selected
                        parts.append(
                            _site_to_table(
                                site,
                                layer=name,
                                step=step,
                                sample=sample,
                                noise=noise_index,
                            )
                        )
                print(
                    f"  recorded {n_sites} selected-channel columns "
                    f"(tables={len(parts)})",
                    flush=True,
                )
                del jac_sq, acts
    finally:
        for handle in handles:
            handle.remove()
    return _concat_tables(parts)


def _complete_mask(table) -> np.ndarray:
    """Columns that have a finite mean |g| for every class."""
    return (
        (table.n_massive > 0)
        & (table.n_shoulder > 0)
        & (table.n_ordinary > 0)
        & np.isfinite(table.mean_massive)
        & np.isfinite(table.mean_shoulder)
        & np.isfinite(table.mean_ordinary)
    )


def _competition_ranks(means: np.ndarray) -> np.ndarray:
    """``rank = 1 + |{k: score_k > score}|``. Ties share the min rank.

    ``means`` is ``(n, 3)`` with columns in ``CLASS_NAMES`` order.
    Rank ``1`` is the largest class-mean |g|.
    """
    scores = np.asarray(means, dtype=np.float64)
    if scores.ndim != 2 or int(scores.shape[1]) != 3:
        raise ValueError(f"means must be (n, 3), got {tuple(scores.shape)}.")
    greater = scores[:, None, :] > scores[:, :, None]
    return 1 + greater.sum(axis=2).astype(np.int64)


def _rank_complete_columns(table) -> RankedColumns:
    """Keep MAD-selected columns that have all three classes, then rank means."""
    ok = _complete_mask(table)
    n_selected = int(table.n_columns)
    means = np.stack(
        [getattr(table, MEAN_FIELDS[name])[ok] for name in CLASS_NAMES],
        axis=1,
    )
    ranks = (
        _competition_ranks(means)
        if int(ok.sum())
        else np.zeros((0, 3), dtype=np.int64)
    )
    return RankedColumns(
        layer=np.asarray(table.layer[ok]),
        step=np.asarray(table.step[ok], dtype=np.int64),
        sample=np.asarray(table.sample[ok], dtype=np.int64),
        noise=np.asarray(table.noise[ok], dtype=np.int64),
        n_massive=np.asarray(table.n_massive[ok], dtype=np.float64),
        n_normal_outlier=np.asarray(table.n_shoulder[ok], dtype=np.float64),
        n_ordinary=np.asarray(table.n_ordinary[ok], dtype=np.float64),
        mean_massive=np.asarray(table.mean_massive[ok], dtype=np.float64),
        mean_normal_outlier=np.asarray(table.mean_shoulder[ok], dtype=np.float64),
        mean_ordinary=np.asarray(table.mean_ordinary[ok], dtype=np.float64),
        rank_massive=ranks[:, 0],
        rank_normal_outlier=ranks[:, 1],
        rank_ordinary=ranks[:, 2],
        n_selected=n_selected,
    )


def _summarize_ranks(ranks: np.ndarray) -> RankSummary:
    values = np.asarray(ranks, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        nan = float("nan")
        return RankSummary(
            n=0,
            mean=nan,
            p25=nan,
            p50=nan,
            p75=nan,
            p_rank1=nan,
            p_rank2=nan,
            p_rank3=nan,
        )
    return RankSummary(
        n=n,
        mean=float(values.mean()),
        p25=float(np.quantile(values, 0.25)),
        p50=float(np.quantile(values, 0.50)),
        p75=float(np.quantile(values, 0.75)),
        p_rank1=float(np.mean(values == 1.0)),
        p_rank2=float(np.mean(values == 2.0)),
        p_rank3=float(np.mean(values == 3.0)),
    )


def _index_ranked(ranked: RankedColumns, idx: np.ndarray) -> RankedColumns:
    return RankedColumns(
        layer=ranked.layer[idx],
        step=ranked.step[idx],
        sample=ranked.sample[idx],
        noise=ranked.noise[idx],
        n_massive=ranked.n_massive[idx],
        n_normal_outlier=ranked.n_normal_outlier[idx],
        n_ordinary=ranked.n_ordinary[idx],
        mean_massive=ranked.mean_massive[idx],
        mean_normal_outlier=ranked.mean_normal_outlier[idx],
        mean_ordinary=ranked.mean_ordinary[idx],
        rank_massive=ranked.rank_massive[idx],
        rank_normal_outlier=ranked.rank_normal_outlier[idx],
        rank_ordinary=ranked.rank_ordinary[idx],
        n_selected=int(idx.shape[0]),
    )


def _write_summary(
    ranked: RankedColumns,
    path: Path,
    *,
    metadata: list[str],
) -> None:
    summaries = {name: _summarize_ranks(ranked.ranks(name)) for name in CLASS_NAMES}
    lines = [
        *metadata,
        "",
        "Average competition ranks of within-channel mean |g| "
        "(1=largest, chance=2.0):",
        f"  complete_columns={ranked.n_complete}/{ranked.n_selected} "
        "selected columns",
    ]
    for name in CLASS_NAMES:
        row = summaries[name]
        lines.append(
            f"  {CLASS_LABELS[name]:<16} mean_rank={row.mean:.4f}  "
            f"p25={row.p25:.3f} p50={row.p50:.3f} p75={row.p75:.3f}  "
            f"P(1)={row.p_rank1:.4f} P(2)={row.p_rank2:.4f} P(3)={row.p_rank3:.4f}"
        )
    lines.append("")
    lines.append("Per-denoise-step mean ranks:")
    by_step = within._group_indices(ranked.step)
    for step in sorted(by_step):
        sub = _index_ranked(ranked, by_step[step])
        parts = [
            f"{CLASS_LABELS[name]}={_summarize_ranks(sub.ranks(name)).mean:.4f}"
            for name in CLASS_NAMES
        ]
        lines.append(f"  step={int(step):02d} n={sub.n_complete}  " + "  ".join(parts))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_group_csv(
    ranked: RankedColumns,
    path: Path,
    *,
    group: str,
) -> None:
    values = getattr(ranked, group)
    grouped = within._group_indices(values)
    fieldnames = [
        group,
        "n_complete",
        *[f"mean_rank_{name}" for name in CLASS_NAMES],
        *[f"p_rank1_{name}" for name in CLASS_NAMES],
        *[f"p_rank2_{name}" for name in CLASS_NAMES],
        *[f"p_rank3_{name}" for name in CLASS_NAMES],
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(grouped, key=lambda item: (str(type(item)), str(item))):
            sub = _index_ranked(ranked, grouped[key])
            row = {group: key, "n_complete": sub.n_complete}
            for name in CLASS_NAMES:
                summary = _summarize_ranks(sub.ranks(name))
                row[f"mean_rank_{name}"] = summary.mean
                row[f"p_rank1_{name}"] = summary.p_rank1
                row[f"p_rank2_{name}"] = summary.p_rank2
                row[f"p_rank3_{name}"] = summary.p_rank3
            writer.writerow(row)


def _plot_mean_ranks(ranked: RankedColumns, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    means = [_summarize_ranks(ranked.ranks(name)).mean for name in CLASS_NAMES]
    colors = [CLASS_COLORS[name] for name in CLASS_NAMES]
    labels = [CLASS_LABELS[name] for name in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    xs = np.arange(len(CLASS_NAMES))
    ax.bar(xs, means, color=colors, width=0.62)
    ax.axhline(CHANCE_RANK, color="0.4", linewidth=1.0, linestyle="--", label="chance = 2")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean rank (1 = largest mean |g|)")
    ax.set_ylim(1.0, 3.0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_rank_shares(ranked: RankedColumns, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    xs = np.arange(len(CLASS_NAMES))
    bottoms = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    share_colors = {1: "#2A9D8F", 2: "#E9C46A", 3: "#E76F51"}
    for rank in (1, 2, 3):
        heights = [
            float(np.mean(ranked.ranks(name) == rank)) if ranked.n_complete else 0.0
            for name in CLASS_NAMES
        ]
        ax.bar(
            xs,
            heights,
            bottom=bottoms,
            color=share_colors[rank],
            width=0.62,
            label=f"rank {rank}",
        )
        bottoms = bottoms + np.asarray(heights, dtype=np.float64)
    ax.set_xticks(xs)
    ax.set_xticklabels([CLASS_LABELS[name] for name in CLASS_NAMES])
    ax.set_ylabel("share of complete columns")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_rank_by_step(ranked: RankedColumns, path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    by_step = within._group_indices(ranked.step)
    steps = np.asarray(sorted(by_step), dtype=np.int64)
    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)
    for name in CLASS_NAMES:
        ys = [
            _summarize_ranks(_index_ranked(ranked, by_step[int(step)]).ranks(name)).mean
            for step in steps
        ]
        ax.plot(
            steps,
            ys,
            color=CLASS_COLORS[name],
            linewidth=1.8,
            marker="o",
            label=CLASS_LABELS[name],
        )
    ax.axhline(CHANCE_RANK, color="0.4", linewidth=1.0, linestyle="--")
    ax.set_xlabel("denoise step")
    ax.set_ylabel("mean rank (1 = largest mean |g|)")
    ax.set_ylim(1.0, 3.0)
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
    adapter = within._adapter_from_args(args)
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
    ranked = _rank_complete_columns(table)
    if ranked.n_complete == 0:
        raise RuntimeError(
            "No MAD-selected channel had massive, normal-outlier, and ordinary "
            "tokens together, so 1/2/3 ranking is empty."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "class_mean_grad_ranks.npz",
        layer=ranked.layer,
        step=ranked.step,
        sample=ranked.sample,
        noise=ranked.noise,
        n_massive=ranked.n_massive,
        n_normal_outlier=ranked.n_normal_outlier,
        n_ordinary=ranked.n_ordinary,
        mean_massive=ranked.mean_massive,
        mean_normal_outlier=ranked.mean_normal_outlier,
        mean_ordinary=ranked.mean_ordinary,
        rank_massive=ranked.rank_massive,
        rank_normal_outlier=ranked.rank_normal_outlier,
        rank_ordinary=ranked.rank_ordinary,
        n_selected=np.asarray(ranked.n_selected),
    )
    summary_path = args.output_dir / "summary.txt"
    step_csv = args.output_dir / "class_mean_rank_by_step.csv"
    layer_csv = args.output_dir / "class_mean_rank_by_layer.csv"
    bar_path = args.output_dir / "class_mean_rank_bars.png"
    share_path = args.output_dir / "class_mean_rank_shares.png"
    step_path = args.output_dir / "class_mean_rank_by_step.png"
    metadata = [
        f"model={args.model}",
        f"conditions={args.num_samples} samples x {args.noise_ensemble_k} noises "
        f"= {args.num_samples * args.noise_ensemble_k}",
        f"hutchinson_probes={args.hutchinson_probes}",
        f"layers={len(targets)} selected_columns={ranked.n_selected} "
        f"complete_columns={ranked.n_complete}",
        "gradient=sqrt(sum_action_dims (d action / d activation)^2)",
        "classification=per forward, MAD channels, channel_mad band",
        "score=class-mean |g| inside a selected channel; unselected ignored",
        "rank=competition rank of the three class means; 1=largest; skip incomplete",
        "headline=mean rank over all denoise steps × linears × complete channels",
    ]
    _write_summary(ranked, summary_path, metadata=metadata)
    _write_group_csv(ranked, step_csv, group="step")
    _write_group_csv(ranked, layer_csv, group="layer")
    _plot_mean_ranks(
        ranked,
        bar_path,
        title=f"{args.model}: mean within-channel class ranks",
    )
    _plot_rank_shares(
        ranked,
        share_path,
        title=f"{args.model}: share of ranks 1 / 2 / 3",
    )
    _plot_rank_by_step(
        ranked,
        step_path,
        title=f"{args.model}: mean class rank by denoise step",
    )
    print(summary_path.read_text(encoding="utf-8"), flush=True)
    for path in (summary_path, step_csv, layer_csv, bar_path, share_path, step_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}.")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
