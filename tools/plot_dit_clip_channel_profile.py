#!/usr/bin/env python
"""Plot DiT per-channel amax before and after selective clip.

Channels are sorted by the unclipped hard amax, largest on the left.
The overlay is the clip threshold actually stored for that channel:
mean+k·std on outlier channels, hard amax on the rest. k follows the pack
schedule from std_k-down at step 0 to std_k+up at the last step.

One figure per (linear, denoise step). Panels are 2x2: MAD, mean+3std,
every channel clipped from the pooled tokens, and every channel clipped by
per-sample max (fit each sample, then max across samples). No selective
mask on the last two.
"""

from __future__ import annotations

import argparse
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
from qvla.core.clip import (  # noqa: E402
    scheduled_outlier_std_k,
    select_outlier_channels,
    std_k_schedule_bounds,
)

METHODS = ("mad", "mean_std", "all", "psm")
METHOD_TITLES = {
    "mad": "MAD outlier channels",
    "mean_std": "mean+3std outlier channels",
    "all": "all channels, pooled",
    "psm": "per-sample max, no selection",
}


def _clip_from_welford(stream: clipfit._GpuWelford, std_k: float, method: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if stream.n < 2 or stream.mean is None or stream.m2 is None or stream.amax is None:
        raise RuntimeError(f"Need >= 2 tokens to fit clip, got T={stream.n}.")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    amax = stream.amax
    std = (stream.m2 / stream.n).clamp_min(0.0).sqrt()
    clipped = torch.minimum(amax, stream.mean + float(std_k) * std)
    if method == "all":
        selected = torch.ones_like(amax, dtype=torch.bool)
        after = clipped
    else:
        selected, _, _, _ = select_outlier_channels(amax, method)
        after = torch.where(selected, clipped, amax)
    if not bool(torch.isfinite(after).all().item()):
        raise RuntimeError(f"{method} clip produced a non-finite threshold.")
    return amax, after, selected


def _per_sample_clip(abs_btc: torch.Tensor, std_k: float) -> torch.Tensor:
    """``min(amax, mean+k·std)`` on each sample, then max over the batch.

    One sample is one calibration forward at this denoise step. No channel
    is left at its hard amax by a selective mask.
    """
    if abs_btc.ndim != 3:
        raise ValueError(f"abs_btc must be (B, T, C), got {tuple(abs_btc.shape)}.")
    if int(abs_btc.shape[1]) < 2:
        raise RuntimeError(
            f"per-sample clip needs >= 2 tokens, got T={int(abs_btc.shape[1])}."
        )
    values = abs_btc.detach().to(dtype=torch.float32)
    mean = values.mean(dim=1)
    std = values.std(dim=1, unbiased=False)
    amax = values.amax(dim=1)
    clipped = torch.minimum(amax, mean + float(std_k) * std)
    return clipped.amax(dim=0)


def _collect_all(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    num_steps: int,
    expected_tokens: int,
    microbatch_size: int,
    std_k_by_step: dict[int, float],
) -> dict[str, tuple[dict[int, clipfit._GpuWelford], dict[int, torch.Tensor]]]:
    if not targets:
        raise ValueError("targets must contain at least one DiT linear.")
    streams: dict[str, dict[int, clipfit._GpuWelford]] = {}
    per_sample_max: dict[str, dict[int, torch.Tensor | None]] = {}
    widths: dict[str, int] = {}
    for layer_name, module in targets:
        weight = getattr(module, "weight", None)
        if not torch.is_tensor(weight) or weight.ndim != 2:
            raise RuntimeError(f"{layer_name} must have a 2-D weight.")
        widths[layer_name] = int(weight.shape[1])
        streams[layer_name] = {step: clipfit._GpuWelford() for step in range(num_steps)}
        per_sample_max[layer_name] = {step: None for step in range(num_steps)}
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
                raise RuntimeError(
                    "pi0.5 fit-tokens all should not produce a rest floor."
                )
            step_i = int(step)
            streams[layer_name][step_i].update(tip)
            clip = _per_sample_clip(abs_btc, std_k_by_step[step_i])
            held = per_sample_max[layer_name][step_i]
            if held is None:
                per_sample_max[layer_name][step_i] = clip
            else:
                torch.maximum(held, clip, out=held)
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
    fitted: dict[str, tuple[dict[int, clipfit._GpuWelford], dict[int, torch.Tensor]]] = {}
    for layer_name, _module in targets:
        layer_streams = streams[layer_name]
        layer_psm: dict[int, torch.Tensor] = {}
        for step, stream in layer_streams.items():
            if stream.n < 2 or stream.amax is None:
                raise RuntimeError(
                    f"{layer_name} step {step} collected no activations."
                )
            clip = per_sample_max[layer_name][step]
            if clip is None or not bool(torch.isfinite(clip).all().item()):
                raise RuntimeError(
                    f"{layer_name} step {step} per-sample clip is missing or non-finite."
                )
            layer_psm[step] = clip
        fitted[layer_name] = (layer_streams, layer_psm)
    return fitted


def _relative_similarity(before: torch.Tensor, after: torch.Tensor) -> float:
    """Cosine similarity of the two curves.

    A global scale leaves this at 1. It drops only when channel-to-channel
    proportions change. 1 means the relative magnitudes match.
    """
    blue = before.detach().to(torch.float64).reshape(-1)
    red = after.detach().to(torch.float64).reshape(-1)
    blue_norm = torch.linalg.vector_norm(blue)
    red_norm = torch.linalg.vector_norm(red)
    if float(blue_norm) <= 0.0 or float(red_norm) <= 0.0:
        raise RuntimeError("cosine similarity needs both curves to be nonzero.")
    score = torch.dot(red, blue) / (red_norm * blue_norm)
    if not bool(torch.isfinite(score).item()):
        raise RuntimeError("cosine similarity is non-finite.")
    return float(score.item())


def _clip_ratio_stats(before: torch.Tensor, after: torch.Tensor) -> dict[str, float]:
    """How far the red line sits below the blue line.

    ``ratio = after / amax``. A channel counts as clipped only when this
    drops below the given cutoff, so a float-level tie is not a clip.
    """
    blue = before.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    red = after.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    valid = blue > 0
    if int(valid.sum().item()) < 1:
        raise RuntimeError("clip ratio stats need a positive amax.")
    ratio = red[valid] / blue[valid]
    kept = red[valid].sum() / blue[valid].sum()
    if not bool(torch.isfinite(ratio).all().item()) or not bool(torch.isfinite(kept).item()):
        raise RuntimeError("clip ratio stats are non-finite.")
    clipped = ratio < 0.99
    before_c = blue[valid][clipped]
    after_c = red[valid][clipped]

    def _pair_at(fraction: float) -> tuple[float, float]:
        if int(before_c.numel()) < 1:
            return float("nan"), float("nan")
        order = torch.argsort(before_c)
        index = min(int(order.numel()) - 1, max(0, int(round(fraction * (int(order.numel()) - 1)))))
        chosen = int(order[index].item())
        return float(before_c[chosen].item()), float(after_c[chosen].item())

    p25_before, p25_after = _pair_at(0.25)
    med_before, med_after = _pair_at(0.50)
    p75_before, p75_after = _pair_at(0.75)
    severe, _, _, _ = select_outlier_channels(blue.to(torch.float32), "mean_std")
    severe = severe.to(dtype=torch.bool)
    top_k = max(1, int(round(0.01 * int(blue.numel()))))
    top_idx = torch.topk(blue, top_k).indices
    top = torch.zeros_like(blue, dtype=torch.bool)
    top[top_idx] = True

    def _group(mask: torch.Tensor) -> tuple[float, float, float, float]:
        group_before = blue[mask]
        group_after = red[mask]
        if int(group_before.numel()) < 1:
            return float("nan"), float("nan"), float("nan"), 0.0
        order = torch.argsort(group_before)
        index = int(order.numel()) // 2
        chosen = int(order[index].item())
        start = float(group_before[chosen].item())
        end = float(group_after[chosen].item())
        group_ratio = group_after / group_before.clamp_min(1e-12)
        return start, end, float(group_ratio.median().item()), float(group_before.numel())

    severe_before, severe_after, severe_ratio, severe_n = _group(severe)
    top_before, top_after, top_ratio, top_n = _group(top)
    return {
        "frac_lt_0999": float((ratio < 0.999).double().mean().item()),
        "frac_lt_099": float((ratio < 0.99).double().mean().item()),
        "frac_lt_095": float((ratio < 0.95).double().mean().item()),
        "frac_lt_090": float((ratio < 0.90).double().mean().item()),
        "median_ratio": float(ratio.median().item()),
        "p10_ratio": float(torch.quantile(ratio, 0.1).item()),
        "min_ratio": float(ratio.min().item()),
        "l1": float(kept.item()),
        "clip_p25_before": p25_before,
        "clip_p25_after": p25_after,
        "clip_med_before": med_before,
        "clip_med_after": med_after,
        "clip_p75_before": p75_before,
        "clip_p75_after": p75_after,
        "severe_n": severe_n,
        "severe_med_before": severe_before,
        "severe_med_after": severe_after,
        "severe_med_ratio": severe_ratio,
        "top1_med_before": top_before,
        "top1_med_after": top_after,
        "top1_med_ratio": top_ratio,
        "top1_n": top_n,
    }


def _plot_one(
    amax: torch.Tensor,
    panels: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    layer_name: str,
    step: int,
    num_steps: int,
    std_k: float,
    path: Path,
) -> None:
    order = torch.argsort(amax, descending=True)
    x = torch.arange(int(amax.numel()))
    before = amax[order].detach().cpu()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), sharex=True, sharey=True)
    for ax, method in zip(axes.ravel(), METHODS, strict=True):
        after, selected = panels[method]
        after_sorted = after[order].detach().cpu()
        n_sel = int(selected.sum().item())
        cosine = _relative_similarity(before, after_sorted)
        ax.plot(x, before, color="#4C78A8", lw=1.3, label="before clip (amax)")
        ax.plot(x, after_sorted, color="#E45756", lw=1.3, label="after clip")
        ax.set_title(
            f"{METHOD_TITLES[method]}\n"
            f"selected {n_sel}/{int(amax.numel())}    k={std_k:.3f}    "
            f"cosine {cosine:.3f}"
        )
        ax.legend(frameon=False, loc="upper right")
    for ax in axes[1, :]:
        ax.set_xlabel("channel (sorted by unclipped amax, descending)")
    for ax in axes[:, 0]:
        ax.set_ylabel("activation magnitude")
    fig.suptitle(
        f"{layer_name}    denoise step {step}/{num_steps - 1}",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--noise-ensemble-k", type=int, default=4)
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--std-k", type=float, default=3.0)
    parser.add_argument("--std-k-down", type=float, default=0.0)
    parser.add_argument("--std-k-up", type=float, default=0.25)
    parser.add_argument(
        "--layer",
        default=None,
        help="Exact DiT linear name. Omit to plot every DiT linear.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Denoise step. Omit to plot every step.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="PNG path for one figure, or a directory when plotting many.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip figures and write per-layer clip-ratio stats to --output.",
    )
    args = parser.parse_args()
    if args.num_samples < 1 or args.noise_ensemble_k < 1 or args.microbatch_size < 1:
        raise ValueError("num-samples, noise-ensemble-k, and microbatch-size must be >= 1.")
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
    targets = matched._dit_layers(model, None, config=config)
    if args.layer is None:
        chosen = targets
    else:
        chosen = [(name, module) for name, module in targets if name == args.layer]
        if len(chosen) != 1:
            names = "\n".join(name for name, _ in targets)
            raise ValueError(f"Layer {args.layer!r} not found. DiT linears:\n{names}")
    if args.step is None:
        steps = list(range(runtime.num_steps))
    elif 0 <= int(args.step) < runtime.num_steps:
        steps = [int(args.step)]
    else:
        raise ValueError(
            f"--step must be in [0, {runtime.num_steps}), got {args.step}."
        )
    many = len(chosen) > 1 or len(steps) > 1
    if many and args.output.suffix and not args.stats_only:
        raise ValueError(
            "--output must be a directory when plotting more than one figure, "
            f"got {args.output}."
        )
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
        f"layers={len(chosen)} steps={steps[0]}..{steps[-1]} "
        f"samples={args.num_samples} noises={args.noise_ensemble_k} "
        f"tokens={runtime.n_tokens}",
        flush=True,
    )
    k_start, k_end = std_k_schedule_bounds(args.std_k, args.std_k_down, args.std_k_up)
    std_k_by_step = {
        step: scheduled_outlier_std_k(
            k_start, k_end, step=step, num_steps=runtime.num_steps
        )
        for step in range(runtime.num_steps)
    }
    collected = _collect_all(
        adapter,
        chosen,
        batches,
        noise_ensemble_k=args.noise_ensemble_k,
        num_steps=runtime.num_steps,
        expected_tokens=runtime.n_tokens,
        microbatch_size=microbatch,
        std_k_by_step=std_k_by_step,
    )
    total = len(chosen) * len(steps)
    done = 0
    stat_rows: list[str] = []
    if args.stats_only:
        stat_rows.append(
            "layer,step,k,C,method,frac_lt_0.999,frac_lt_0.99,frac_lt_0.95,"
            "frac_lt_0.90,median_ratio,p10_ratio,min_ratio,l1,"
            "clip_p25_before,clip_p25_after,clip_med_before,clip_med_after,"
            "clip_p75_before,clip_p75_after,severe_n,severe_med_before,"
            "severe_med_after,severe_med_ratio,top1_n,top1_med_before,"
            "top1_med_after,top1_med_ratio"
        )
    for layer_name, _module in chosen:
        streams, per_sample_max = collected[layer_name]
        for step in steps:
            std_k = std_k_by_step[step]
            stream = streams[step]
            amax, after_mad, sel_mad = _clip_from_welford(stream, std_k, "mad")
            _, after_mean, sel_mean = _clip_from_welford(stream, std_k, "mean_std")
            _, after_all, sel_all = _clip_from_welford(stream, std_k, "all")
            after_psm = per_sample_max[step]
            if tuple(after_psm.shape) != tuple(amax.shape):
                raise RuntimeError(
                    f"{layer_name} step {step}: per-sample clip shape "
                    f"{tuple(after_psm.shape)} != amax {tuple(amax.shape)}."
                )
            if bool(torch.any(after_psm > amax + 1e-4).item()):
                raise RuntimeError(
                    f"{layer_name} step {step}: per-sample max clip exceeds the pooled hard amax."
                )
            sel_psm = torch.ones_like(amax, dtype=torch.bool)
            panels = {
                "mad": (after_mad, sel_mad),
                "mean_std": (after_mean, sel_mean),
                "all": (after_all, sel_all),
                "psm": (after_psm, sel_psm),
            }
            if args.stats_only:
                for method, (after, _selected) in panels.items():
                    stats = _clip_ratio_stats(amax, after)
                    stat_rows.append(
                        f"{layer_name},{step},{std_k:.4f},{int(amax.numel())},{method},"
                        f"{stats['frac_lt_0999']:.6f},{stats['frac_lt_099']:.6f},"
                        f"{stats['frac_lt_095']:.6f},{stats['frac_lt_090']:.6f},"
                        f"{stats['median_ratio']:.6f},{stats['p10_ratio']:.6f},"
                        f"{stats['min_ratio']:.6f},{stats['l1']:.6f},"
                        f"{stats['clip_p25_before']:.6g},{stats['clip_p25_after']:.6g},"
                        f"{stats['clip_med_before']:.6g},{stats['clip_med_after']:.6g},"
                        f"{stats['clip_p75_before']:.6g},{stats['clip_p75_after']:.6g},"
                        f"{stats['severe_n']:.0f},{stats['severe_med_before']:.6g},"
                        f"{stats['severe_med_after']:.6g},{stats['severe_med_ratio']:.6f},"
                        f"{stats['top1_n']:.0f},{stats['top1_med_before']:.6g},"
                        f"{stats['top1_med_after']:.6g},{stats['top1_med_ratio']:.6f}"
                    )
                done += 1
                if done == 1 or done % 72 == 0 or done == total:
                    psm_stats = _clip_ratio_stats(amax, after_psm)
                    print(
                        f"[{done}/{total}] {layer_name} step={step} "
                        f"psm frac<0.99={psm_stats['frac_lt_099']:.3f} "
                        f"frac<0.90={psm_stats['frac_lt_090']:.3f} "
                        f"median={psm_stats['median_ratio']:.4f} "
                        f"l1={psm_stats['l1']:.4f} "
                        f"clipped_half {psm_stats['clip_med_before']:.4g}"
                        f"->{psm_stats['clip_med_after']:.4g}",
                        flush=True,
                    )
                continue
            if many:
                path = args.output / layer_name / f"step{step:02d}.png"
            else:
                path = args.output
            _plot_one(
                amax,
                {
                    "mad": (after_mad, sel_mad),
                    "mean_std": (after_mean, sel_mean),
                    "all": (after_all, sel_all),
                    "psm": (after_psm, sel_psm),
                },
                layer_name=layer_name,
                step=step,
                num_steps=runtime.num_steps,
                std_k=std_k,
                path=path,
            )
            order = torch.argsort(amax, descending=True)
            before = amax[order]
            cosines = {
                "mad": _relative_similarity(before, after_mad[order]),
                "mean_std": _relative_similarity(before, after_mean[order]),
                "all": _relative_similarity(before, after_all[order]),
                "psm": _relative_similarity(before, after_psm[order]),
            }
            done += 1
            print(
                f"[{done}/{total}] {path}  "
                f"C={int(amax.numel())} tokens={stream.n} k={std_k:.4f}  "
                f"mad={int(sel_mad.sum().item())} mean_std={int(sel_mean.sum().item())} "
                f"cosine mad={cosines['mad']:.4f} "
                f"mean_std={cosines['mean_std']:.4f} "
                f"all={cosines['all']:.4f} psm={cosines['psm']:.4f}",
                flush=True,
            )
    if args.stats_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(stat_rows) + "\n")
        print(f"wrote {args.output}  rows={len(stat_rows) - 1}", flush=True)
    print(f"done {done} figures in {args.output}", flush=True)


if __name__ == "__main__":
    main()
