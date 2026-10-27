#!/usr/bin/env python
"""Compare per-activation action-Jacobian sensitivity across outlier classes.

For every input element of every per-step DiT linear, estimate

    sqrt(sum_j (d action_j / d activation)^2)

with GPU-side Hutchinson probes. Activations and squared gradients are averaged
coordinate-wise over ``num_samples * noise_ensemble_k`` conditions before the
mean activation is classified as massive, shoulder, or normal.

Only compact GPU histograms and scalar summaries are copied to CPU.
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
import analyze_dit_outlier_types as outlier_types  # noqa: E402
from qvla.adapters import get_adapter  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.build.fisher import resolve_fisher_action_dim  # noqa: E402
from qvla.build.fisher.common import select_fisher_actions  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402


CLASS_NAMES = ("massive", "shoulder", "normal")
CLASS_COLORS = {
    "massive": "#C44E52",
    "shoulder": "#DD8452",
    "normal": "#4C72B0",
}


@dataclass
class SiteAccum:
    activation_abs_sum: torch.Tensor
    jacobian_sq_sum: torch.Tensor


@dataclass(frozen=True)
class ClassSummary:
    name: str
    count: int
    zero_count: int
    minimum: float
    p01: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    p99: float
    maximum: float
    mean: float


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


def _class_masks(
    mean_abs: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> dict[str, torch.Tensor]:
    """Classify a ``(tokens, channels)`` coordinate map entirely on-device."""
    _values, _selected, massive, shoulder, _state_would = (
        outlier_types._outlier_masks(
            mean_abs,
            std_k,
            skip_first_token=skip_first_token,
        )
    )
    eligible = torch.ones_like(massive)
    if skip_first_token:
        eligible[0] = False
    normal = eligible & ~massive & ~shoulder
    if bool((massive & shoulder).any().item()):
        raise RuntimeError("Massive and shoulder masks overlap.")
    if not bool((massive | shoulder | normal).eq(eligible).all().item()):
        raise RuntimeError("Outlier classes do not partition eligible activations.")
    return {"massive": massive, "shoulder": shoulder, "normal": normal}


def _quantile_from_hist(
    counts: torch.Tensor,
    edges: torch.Tensor,
    q: float,
) -> float:
    """Approximate a quantile by linear interpolation within a log-space bin."""
    total = int(counts.sum().item())
    if total <= 0:
        return float("nan")
    target = q * max(total - 1, 0)
    cdf = counts.cumsum(0)
    index = int(torch.searchsorted(cdf, torch.tensor(target + 1, device=cdf.device)).item())
    index = min(max(index, 0), int(counts.numel()) - 1)
    before = 0 if index == 0 else int(cdf[index - 1].item())
    in_bin = max(int(counts[index].item()), 1)
    frac = min(max((target - before) / in_bin, 0.0), 1.0)
    lo = float(edges[index].item())
    hi = float(edges[index + 1].item())
    return 10.0 ** (lo + frac * (hi - lo))


def _summaries_from_hist(
    histograms: dict[str, torch.Tensor],
    edges: torch.Tensor,
    *,
    counts: dict[str, int],
    zero_counts: dict[str, int],
    minima: dict[str, float],
    maxima: dict[str, float],
    sums: dict[str, float],
) -> list[ClassSummary]:
    rows = []
    for name in CLASS_NAMES:
        n = counts[name]
        hist = histograms[name]
        rows.append(
            ClassSummary(
                name=name,
                count=n,
                zero_count=zero_counts[name],
                minimum=minima[name] if n else float("nan"),
                p01=_quantile_from_hist(hist, edges, 0.01),
                p10=_quantile_from_hist(hist, edges, 0.10),
                p25=_quantile_from_hist(hist, edges, 0.25),
                p50=_quantile_from_hist(hist, edges, 0.50),
                p75=_quantile_from_hist(hist, edges, 0.75),
                p90=_quantile_from_hist(hist, edges, 0.90),
                p99=_quantile_from_hist(hist, edges, 0.99),
                maximum=maxima[name] if n else float("nan"),
                mean=sums[name] / n if n else float("nan"),
            )
        )
    return rows


def _histogram_summaries(
    accum: dict[tuple[str, int], SiteAccum],
    *,
    n_conditions: int,
    std_k: float,
    skip_first_token: bool,
    log_min: float,
    log_max: float,
    bins: int,
) -> tuple[list[ClassSummary], np.ndarray, dict[str, np.ndarray]]:
    """Reduce all sites into compact log-Jacobian histograms on the GPU."""
    if not accum:
        raise RuntimeError("No activation/Jacobian accumulators were produced.")
    device = next(iter(accum.values())).activation_abs_sum.device
    edges = torch.linspace(
        log_min,
        log_max,
        bins + 1,
        device=device,
        dtype=torch.float32,
    )
    histograms = {
        name: torch.zeros(bins, dtype=torch.int64, device=device)
        for name in CLASS_NAMES
    }
    counts = {name: 0 for name in CLASS_NAMES}
    zero_counts = {name: 0 for name in CLASS_NAMES}
    minima = {name: float("inf") for name in CLASS_NAMES}
    maxima = {name: float("-inf") for name in CLASS_NAMES}
    sums = {name: 0.0 for name in CLASS_NAMES}

    for site in accum.values():
        mean_abs = site.activation_abs_sum / float(n_conditions)
        sensitivity = (site.jacobian_sq_sum / float(n_conditions)).clamp_min(0).sqrt()
        masks = _class_masks(
            mean_abs,
            std_k=std_k,
            skip_first_token=skip_first_token,
        )
        for name, mask in masks.items():
            values = sensitivity[mask]
            n = int(values.numel())
            if n == 0:
                continue
            counts[name] += n
            zero_counts[name] += int((values == 0).sum().item())
            minima[name] = min(minima[name], float(values.min().item()))
            maxima[name] = max(maxima[name], float(values.max().item()))
            sums[name] += float(values.double().sum().item())
            log_values = values.clamp_min(10.0**log_min).log10()
            indices = torch.bucketize(log_values, edges) - 1
            indices.clamp_(0, bins - 1)
            histograms[name].add_(torch.bincount(indices, minlength=bins))

    summaries = _summaries_from_hist(
        histograms,
        edges,
        counts=counts,
        zero_counts=zero_counts,
        minima=minima,
        maxima=maxima,
        sums=sums,
    )
    edge_np = edges.cpu().numpy()
    hist_np = {name: histograms[name].cpu().numpy() for name in CLASS_NAMES}
    return summaries, edge_np, hist_np


def _collect(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    hutchinson_probes: int,
    action_timestep: str,
    expected_tokens: int,
) -> dict[tuple[str, int], SiteAccum]:
    engine = adapter.engine
    if engine is None:
        raise RuntimeError("Adapter has no engine.")
    model = engine.entry.model
    scopes = {name: "dit" for name, _ in targets}
    del scopes
    widths = {name: int(module.weight.shape[1]) for name, module in targets}
    current_step: list[int | None] = [None]
    captures: dict[str, list[tuple[int, torch.Tensor]]] = {
        name: [] for name, _ in targets
    }
    accum: dict[tuple[str, int], SiteAccum] = {}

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
    total_runs = len(batches) * noise_ensemble_k
    run_index = 0
    try:
        with adapter.fisher_forward_context(
            lambda step: current_step.__setitem__(0, int(step))
        ):
            for noise_index in range(noise_ensemble_k):
                run_index += len(batches)
                print(
                    f"[forward {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples=0..{len(batches) - 1} "
                    f"conditions_done={run_index}/{total_runs}",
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
                for name, _module in targets:
                    width = widths[name]
                    for step, x in captures[name]:
                        flat = x.detach().float().reshape(
                            batch_size, expected_tokens, width
                        )
                        key = (name, step)
                        if key not in accum:
                            shape = (expected_tokens, width)
                            accum[key] = SiteAccum(
                                activation_abs_sum=torch.zeros(
                                    shape, dtype=torch.float32, device=x.device
                                ),
                                jacobian_sq_sum=torch.zeros(
                                    shape, dtype=torch.float32, device=x.device
                                ),
                            )
                        accum[key].activation_abs_sum.add_(flat.abs().sum(dim=0))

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
                            accum[(name, step)].jacobian_sq_sum.add_(
                                grad.square().sum(dim=0),
                                alpha=scale,
                            )
                    print(
                        f"  probe {probe + 1}/{hutchinson_probes}",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()
    return accum


def _write_summary(rows: list[ClassSummary], path: Path, *, metadata: list[str]) -> None:
    lines = [*metadata, "", "Per-element action-Jacobian norm by activation class:"]
    for row in rows:
        lines.append(
            f"  {row.name:8s} n={row.count} zero={row.zero_count} "
            f"min={row.minimum:.4e} p10={row.p10:.4e} "
            f"p50={row.p50:.4e} p90={row.p90:.4e} max={row.maximum:.4e} "
            f"mean={row.mean:.4e}"
        )
    by_name = {row.name: row for row in rows}
    shoulder = by_name["shoulder"].p50
    normal = by_name["normal"].p50
    massive = by_name["massive"].p50
    lines.extend(
        [
            "",
            f"median massive / shoulder = {massive / shoulder:.4f}",
            f"median massive / normal   = {massive / normal:.4f}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(rows: list[ClassSummary], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ClassSummary.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def _write_step_csv(
    rows_by_step: dict[int, list[ClassSummary]],
    path: Path,
) -> None:
    fieldnames = ["step", *ClassSummary.__dataclass_fields__]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for step, rows in sorted(rows_by_step.items()):
            for row in rows:
                writer.writerow({"step": step, **row.__dict__})


def _max_density(histograms: dict[str, np.ndarray]) -> float:
    maxima = []
    for histogram in histograms.values():
        values = histogram.astype(np.float64)
        maxima.append(float((values / max(values.sum(), 1.0)).max()))
    return max(maxima, default=0.0)


def _plot(
    rows: list[ClassSummary],
    edges: np.ndarray,
    histograms: dict[str, np.ndarray],
    path: Path,
    *,
    title: str,
    density_ymax: float | None = None,
) -> None:
    import matplotlib.pyplot as plt

    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, (ax_dist, ax_range) = plt.subplots(
        2,
        1,
        figsize=(10.2, 7.2),
        gridspec_kw={"height_ratios": [2.1, 1.0]},
        constrained_layout=True,
    )
    by_name = {row.name: row for row in rows}
    for name in CLASS_NAMES:
        hist = histograms[name].astype(np.float64)
        density = hist / max(hist.sum(), 1.0)
        row = by_name[name]
        ax_dist.plot(
            centers,
            density,
            color=CLASS_COLORS[name],
            linewidth=1.8,
            label=f"{name} (n={row.count:,})",
        )
        ax_dist.axvspan(
            np.log10(max(row.p10, 10.0 ** edges[0])),
            np.log10(max(row.p90, 10.0 ** edges[0])),
            color=CLASS_COLORS[name],
            alpha=0.10,
        )
        ax_dist.axvline(
            np.log10(max(row.p50, 10.0 ** edges[0])),
            color=CLASS_COLORS[name],
            linestyle="--",
            linewidth=1.0,
        )
    ax_dist.set_xlabel("log10 per-activation action-Jacobian norm")
    ax_dist.set_ylabel("fraction of class")
    ax_dist.set_title(title + "\nshading=p10–p90, dashed=median")
    if density_ymax is not None:
        ax_dist.set_ylim(0.0, density_ymax)
    ax_dist.grid(alpha=0.25)
    ax_dist.legend(fontsize=9)

    ys = np.arange(len(CLASS_NAMES))
    for y, name in zip(ys, CLASS_NAMES, strict=True):
        row = by_name[name]
        floor = 10.0 ** edges[0]
        p10 = np.log10(max(row.p10, floor))
        p50 = np.log10(max(row.p50, floor))
        p90 = np.log10(max(row.p90, floor))
        p01 = np.log10(max(row.p01, floor))
        p99 = np.log10(max(row.p99, floor))
        ax_range.plot([p01, p99], [y, y], color=CLASS_COLORS[name], linewidth=2)
        ax_range.plot([p10, p90], [y, y], color=CLASS_COLORS[name], linewidth=9)
        ax_range.scatter([p50], [y], color="white", edgecolor=CLASS_COLORS[name], zorder=3)
        ax_range.text(
            p99 + 0.05,
            y,
            f"p50={row.p50:.2e}",
            va="center",
            fontsize=9,
        )
    ax_range.set_yticks(ys)
    ax_range.set_yticklabels(CLASS_NAMES)
    ax_range.invert_yaxis()
    ax_range.set_xlabel("log10 Jacobian norm (thin=p01–p99, thick=p10–p90)")
    ax_range.grid(axis="x", alpha=0.25)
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
    parser.add_argument("--hist-log-min", type=float, default=-12.0)
    parser.add_argument("--hist-log-max", type=float, default=2.0)
    parser.add_argument("--hist-bins", type=int, default=280)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.num_samples < 1 or args.noise_ensemble_k < 1:
        raise ValueError("num-samples and noise-ensemble-k must be positive.")
    if args.hutchinson_probes < 1:
        raise ValueError("hutchinson-probes must be positive.")
    if args.hist_bins < 10 or args.hist_log_max <= args.hist_log_min:
        raise ValueError("Invalid histogram range/bins.")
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
    print(
        f"model={args.model} layers={len(targets)} steps={runtime.num_steps} "
        f"tokens={runtime.n_tokens} conditions="
        f"{args.num_samples}x{args.noise_ensemble_k} probes={args.hutchinson_probes}",
        flush=True,
    )
    accum = _collect(
        adapter,
        targets,
        batches,
        noise_ensemble_k=args.noise_ensemble_k,
        hutchinson_probes=args.hutchinson_probes,
        action_timestep=args.action_timestep,
        expected_tokens=runtime.n_tokens,
    )
    n_conditions = args.num_samples * args.noise_ensemble_k
    rows, edges, histograms = _histogram_summaries(
        accum,
        n_conditions=n_conditions,
        std_k=args.outlier_std_k,
        skip_first_token=args.model == "groot_n17",
        log_min=args.hist_log_min,
        log_max=args.hist_log_max,
        bins=args.hist_bins,
    )
    rows_by_step: dict[int, list[ClassSummary]] = {}
    histograms_by_step: dict[int, dict[str, np.ndarray]] = {}
    for step in range(runtime.num_steps):
        step_accum = {
            key: value for key, value in accum.items() if key[1] == step
        }
        step_rows, step_edges, step_histograms = _histogram_summaries(
            step_accum,
            n_conditions=n_conditions,
            std_k=args.outlier_std_k,
            skip_first_token=args.model == "groot_n17",
            log_min=args.hist_log_min,
            log_max=args.hist_log_max,
            bins=args.hist_bins,
        )
        if not np.array_equal(step_edges, edges):
            raise RuntimeError(f"Histogram edges differ at denoise step {step}.")
        rows_by_step[step] = step_rows
        histograms_by_step[step] = step_histograms
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "jacobian_ranges.csv"
    step_csv_path = args.output_dir / "jacobian_ranges_by_step.csv"
    summary_path = args.output_dir / "summary.txt"
    plot_path = args.output_dir / "jacobian_ranges.png"
    metadata = [
        f"model={args.model}",
        f"conditions={args.num_samples} samples x {args.noise_ensemble_k} noises "
        f"= {n_conditions}",
        f"hutchinson_probes={args.hutchinson_probes}",
        f"layers={len(targets)} sites={len(accum)}",
        "gradient=sqrt(sum_action_dims (d action / d activation)^2)",
        "classification is applied to coordinate-wise mean |activation|.",
    ]
    _write_csv(rows, csv_path)
    _write_step_csv(rows_by_step, step_csv_path)
    _write_summary(rows, summary_path, metadata=metadata)
    with summary_path.open("a", encoding="utf-8") as file:
        file.write("\nPer-denoise-step medians:\n")
        for step, step_rows in sorted(rows_by_step.items()):
            by_name = {row.name: row for row in step_rows}
            massive = by_name["massive"].p50
            shoulder = by_name["shoulder"].p50
            normal = by_name["normal"].p50
            file.write(
                f"  step={step:02d} massive={massive:.4e} "
                f"shoulder={shoulder:.4e} normal={normal:.4e} "
                f"M/S={massive / shoulder:.3f} M/N={massive / normal:.3f}\n"
            )
    density_ymax = 1.05 * max(
        [_max_density(histograms)]
        + [_max_density(item) for item in histograms_by_step.values()]
    )
    _plot(
        rows,
        edges,
        histograms,
        plot_path,
        title=f"{args.model}: action sensitivity of every DiT linear input",
        density_ymax=density_ymax,
    )
    step_plot_paths = []
    for step, step_rows in sorted(rows_by_step.items()):
        step_path = args.output_dir / f"jacobian_ranges_step_{step:02d}.png"
        _plot(
            step_rows,
            edges,
            histograms_by_step[step],
            step_path,
            title=(
                f"{args.model}: DiT denoise step {step} "
                "action-Jacobian sensitivity"
            ),
            density_ymax=density_ymax,
        )
        step_plot_paths.append(step_path)
    print(summary_path.read_text(encoding="utf-8"), flush=True)
    for path in (
        csv_path,
        step_csv_path,
        summary_path,
        plot_path,
        *step_plot_paths,
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}.")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
