#!/usr/bin/env python
"""Compare DiT activation magnitude between LIBERO object and goal.

Same checkpoint, same sample index, same diffusion noise. The only change
is the calibration observation. Per channel we keep the hard amax of |x|
pooled over samples, noise draws, and tokens at that denoise step.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


def _kind(name: str) -> str:
    for kind in KINDS:
        if name.endswith(kind):
            return kind
    raise ValueError(f"Unrecognized DiT linear name: {name}")


def _collect_amax(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    num_steps: int,
    expected_tokens: int,
    microbatch_size: int,
    label: str,
) -> dict[str, dict[int, torch.Tensor]]:
    widths: dict[str, int] = {}
    amax: dict[str, dict[int, torch.Tensor | None]] = {}
    for layer_name, module in targets:
        weight = getattr(module, "weight", None)
        if not torch.is_tensor(weight) or weight.ndim != 2:
            raise RuntimeError(f"{layer_name} must have a 2-D weight.")
        widths[layer_name] = int(weight.shape[1])
        amax[layer_name] = {step: None for step in range(num_steps)}
    current_step: list[int | None] = [None]
    live_batch_size: list[int] = [1]
    pairs = list(enumerate(batches))

    def _make_hook(layer_name: str):
        width = widths[layer_name]

        def hook(_module, inputs):
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"{layer_name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{layer_name} did not receive a tensor input.")
            abs_btc = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=live_batch_size[0],
                n_tokens=expected_tokens,
                width=width,
            ).abs()
            tip, rest = clipfit._split_tip_rest_batch(abs_btc, skip_first_token=False)
            if rest is not None:
                raise RuntimeError("pi0.5 fit-tokens all should not produce a rest floor.")
            step_i = int(step)
            batch_amax = tip.amax(dim=0)
            held = amax[layer_name][step_i]
            if held is None:
                amax[layer_name][step_i] = batch_amax
            else:
                torch.maximum(held, batch_amax, out=held)
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [
        module.register_forward_pre_hook(_make_hook(layer_name))
        for layer_name, module in targets
    ]
    try:
        for noise_index in range(int(noise_ensemble_k)):
            for chunk in rmse_tool._chunks(pairs, microbatch_size):
                chunk_idx = [item[0] for item in chunk]
                chunk_obs = [item[1] for item in chunk]
                live_batch_size[0] = len(chunk_obs)
                print(
                    f"[{label} {noise_index + 1}/{noise_ensemble_k}] "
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

    fitted: dict[str, dict[int, torch.Tensor]] = {}
    for layer_name, _module in targets:
        layer: dict[int, torch.Tensor] = {}
        for step, value in amax[layer_name].items():
            if value is None or not bool(torch.isfinite(value).all().item()):
                raise RuntimeError(f"{label} {layer_name} step {step} amax is missing or non-finite.")
            layer[step] = value
        fitted[layer_name] = layer
    return fitted


def _spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    left_rank = torch.argsort(torch.argsort(left)).to(torch.float64)
    right_rank = torch.argsort(torch.argsort(right)).to(torch.float64)
    left_rank = left_rank - left_rank.mean()
    right_rank = right_rank - right_rank.mean()
    denom = torch.linalg.vector_norm(left_rank) * torch.linalg.vector_norm(right_rank)
    if float(denom) == 0.0:
        raise RuntimeError("Spearman is undefined for a constant vector.")
    return float(torch.dot(left_rank, right_rank).item() / float(denom))


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    return float(torch.dot(left, right).item() / float(denom))


def _rows(
    object_amax: dict[str, dict[int, torch.Tensor]],
    goal_amax: dict[str, dict[int, torch.Tensor]],
    layers: list[str],
    steps: list[int],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for layer in layers:
        for step in steps:
            obj = object_amax[layer][step].detach().to(device="cpu", dtype=torch.float64)
            goal = goal_amax[layer][step].detach().to(device="cpu", dtype=torch.float64)
            if tuple(obj.shape) != tuple(goal.shape):
                raise RuntimeError(
                    f"{layer} step {step}: object {tuple(obj.shape)} != goal {tuple(goal.shape)}."
                )
            valid = (obj > 0) & (goal > 0)
            if int(valid.sum().item()) < 2:
                raise RuntimeError(f"{layer} step {step} has fewer than 2 positive channels.")
            ratio = goal[valid] / obj[valid]
            rows.append(
                {
                    "layer": layer,
                    "kind": _kind(layer),
                    "step": step,
                    "C": int(obj.numel()),
                    "n_positive": int(valid.sum().item()),
                    "median_object": float(obj[valid].median().item()),
                    "median_goal": float(goal[valid].median().item()),
                    "median_ratio": float(ratio.median().item()),
                    "p10_ratio": float(torch.quantile(ratio, 0.1).item()),
                    "p90_ratio": float(torch.quantile(ratio, 0.9).item()),
                    "frac_goal_gt_object": float((goal[valid] > obj[valid]).double().mean().item()),
                    "cosine": _cosine(obj[valid], goal[valid]),
                    "spearman": _spearman(obj[valid], goal[valid]),
                    "max_object": float(obj.max().item()),
                    "max_goal": float(goal.max().item()),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    steps = sorted({int(row["step"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for kind in KINDS:
        med = []
        spear = []
        for step in steps:
            group = [row for row in rows if row["kind"] == kind and int(row["step"]) == step]
            med.append(sum(float(row["median_ratio"]) for row in group) / len(group))
            spear.append(sum(float(row["spearman"]) for row in group) / len(group))
        axes[0].plot(steps, med, marker="o", label=kind)
        axes[1].plot(steps, spear, marker="o", label=kind)
    axes[0].axhline(1.0, color="#888888", lw=0.8)
    axes[0].set_title("median channel amax, goal / object")
    axes[0].set_xlabel("denoise step")
    axes[0].set_ylabel("goal / object")
    axes[1].set_title("channel-amax rank agreement")
    axes[1].set_xlabel("denoise step")
    axes[1].set_ylabel("Spearman")
    axes[1].set_ylim(0.0, 1.05)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _summarize(rows: list[dict[str, float | int | str]]) -> None:
    def med(values: list[float]) -> float:
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    print(
        f"layers={len({row['layer'] for row in rows})} "
        f"rows={len(rows)} "
        f"median_ratio={med([float(row['median_ratio']) for row in rows]):.4f} "
        f"median_spearman={med([float(row['spearman']) for row in rows]):.4f} "
        f"median_cosine={med([float(row['cosine']) for row in rows]):.4f}",
        flush=True,
    )
    for kind in KINDS:
        group = [row for row in rows if row["kind"] == kind]
        print(
            f"{kind:14} median_ratio={med([float(row['median_ratio']) for row in group]):.4f} "
            f"p10={med([float(row['p10_ratio']) for row in group]):.4f} "
            f"p90={med([float(row['p90_ratio']) for row in group]):.4f} "
            f"frac_goal_gt={med([float(row['frac_goal_gt_object']) for row in group]):.3f} "
            f"spearman={med([float(row['spearman']) for row in group]):.4f} "
            f"obj={med([float(row['median_object']) for row in group]):.4g} "
            f"goal={med([float(row['median_goal']) for row in group]):.4g}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--object-data", type=Path, required=True)
    parser.add_argument("--goal-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--noise-ensemble-k", type=int, default=4)
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.num_samples < 1 or args.noise_ensemble_k < 1 or args.microbatch_size < 1:
        raise ValueError("num-samples, noise-ensemble-k, and microbatch-size must be >= 1.")

    microbatch = min(int(args.microbatch_size), int(args.num_samples))
    args.calibration_data = args.object_data
    adapter = clipfit._adapter_from_args(args, max_batch_size=microbatch)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, None, config=config)
    install_per_sample_calibration_noise(
        adapter,
        build_seed=args.build_seed,
        noise_ensemble_k=args.noise_ensemble_k,
    )

    collected: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    for label, path in (("object", args.object_data), ("goal", args.goal_data)):
        saved = adapter.cfg.calibration_data_path
        adapter.cfg.calibration_data_path = path
        try:
            batches = list(adapter.iter_calibration_batches(args.num_samples))
        finally:
            adapter.cfg.calibration_data_path = saved
        if len(batches) != args.num_samples:
            raise RuntimeError(f"{label} produced {len(batches)} samples, expected {args.num_samples}.")
        print(
            f"suite={label} layers={len(targets)} steps={runtime.num_steps} "
            f"samples={args.num_samples} noises={args.noise_ensemble_k}",
            flush=True,
        )
        collected[label] = _collect_amax(
            adapter,
            targets,
            batches,
            noise_ensemble_k=args.noise_ensemble_k,
            num_steps=runtime.num_steps,
            expected_tokens=runtime.n_tokens,
            microbatch_size=microbatch,
            label=label,
        )

    layers = [name for name, _module in targets]
    rows = _rows(collected["object"], collected["goal"], layers, list(range(runtime.num_steps)))
    csv_path = args.output_dir / "object_vs_goal_channel_amax.csv"
    fig_path = args.output_dir / "object_vs_goal_ratio.png"
    _write_csv(csv_path, rows)
    _plot(fig_path, rows)
    _summarize(rows)
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {fig_path}", flush=True)


if __name__ == "__main__":
    main()
