#!/usr/bin/env python
"""Does DiT activation range grow, shrink, or stay flat across denoise steps?

For every DiT linear × Euler step, stream on GPU:

    mean |x|          over all tokens / samples
    channel-amax      max_|tokens,samples| |x_c|
    global amax       max over channels of channel-amax

No token buffers. One host transfer writes CSV / summary.

Example::

    CUDA_VISIBLE_DEVICES=6 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_step_act_range.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_object_120_7_demo.npz \
      --num-samples 40 --noise-ensemble-k 1 --microbatch-size 8 \
      --output-dir tools/img/dit_step_act_range_pi05_s40n1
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

GROW_THRESH = 0.05


class _GpuRangeAcc:
    """Streaming |x| mean + per-channel amax. Stays on the activation device."""

    __slots__ = ("n", "sum_abs", "ch_amax")

    def __init__(self, width: int, *, device: torch.device) -> None:
        self.n = torch.zeros((), device=device, dtype=torch.float64)
        self.sum_abs = torch.zeros((), device=device, dtype=torch.float64)
        self.ch_amax = torch.zeros(int(width), device=device, dtype=torch.float32)

    def update(self, abs_btc: torch.Tensor) -> None:
        if abs_btc.ndim != 3:
            raise ValueError(f"abs_btc must be (B, T, C), got {tuple(abs_btc.shape)}.")
        width = int(self.ch_amax.shape[0])
        if int(abs_btc.shape[2]) != width:
            raise ValueError(
                f"channel width {int(abs_btc.shape[2])} != {width}."
            )
        values = abs_btc.detach().to(dtype=torch.float32)
        self.n += float(values.numel())
        self.sum_abs += values.to(dtype=torch.float64).sum()
        torch.maximum(self.ch_amax, values.amax(dim=(0, 1)), out=self.ch_amax)


def _site_scalars(acc: _GpuRangeAcc) -> dict[str, torch.Tensor]:
    mean_abs = acc.sum_abs / acc.n.clamp_min(1.0)
    ch = acc.ch_amax.to(dtype=torch.float64)
    return {
        "mean_abs": mean_abs,
        "mean_ch_amax": ch.mean(),
        "p99_ch_amax": torch.quantile(ch, 0.99),
        "global_amax": ch.max(),
        "n_channels": ch.new_tensor(float(ch.numel())),
        "n": acc.n,
    }


def _trend(ratio: float) -> str:
    if not math.isfinite(ratio):
        return "undefined"
    if ratio > 1.0 + GROW_THRESH:
        return "larger"
    if ratio < 1.0 - GROW_THRESH:
        return "smaller"
    return "flat"


def _collect(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    noise_ensemble_k: int,
    num_steps: int,
    expected_tokens: int,
    microbatch_size: int,
) -> dict[str, list[_GpuRangeAcc]]:
    device = next(adapter.engine.entry.model.parameters()).device
    widths = clipfit._widths(targets)
    store: dict[str, list[_GpuRangeAcc]] = {
        name: [_GpuRangeAcc(widths[name], device=device) for _ in range(num_steps)]
        for name, _ in targets
    }
    current_step: list[int | None] = [None]
    live_batch_size: list[int] = [1]
    pairs = list(enumerate(batches))

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            abs_btc = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=live_batch_size[0],
                n_tokens=expected_tokens,
                width=width,
            ).abs()
            store[name][current_step[0]].update(abs_btc)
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
    return store


def _score_all(
    store: dict[str, list[_GpuRangeAcc]],
    targets: list[tuple[str, torch.nn.Module]],
    num_steps: int,
) -> list[dict]:
    rows: list[dict] = []
    for name, _module in targets:
        kind = matched._layer_kind(name)
        layer_idx = matched._layer_idx(name)
        for step, acc in enumerate(store[name]):
            stats = _site_scalars(acc)
            rows.append(
                {
                    "layer": name,
                    "layer_idx": layer_idx,
                    "kind": kind,
                    "step": step,
                    **stats,
                }
            )
        del store[name]
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1.")
    return rows


def _to_cpu_rows(gpu_rows: list[dict]) -> list[dict]:
    keys = ("mean_abs", "mean_ch_amax", "p99_ch_amax", "global_amax", "n_channels", "n")
    stacked = {
        key: torch.stack([row[key] for row in gpu_rows]).detach().to(device="cpu")
        for key in keys
    }
    out = []
    for i, row in enumerate(gpu_rows):
        out.append(
            {
                "layer": row["layer"],
                "layer_idx": int(row["layer_idx"]),
                "kind": row["kind"],
                "step": int(row["step"]),
                **{key: float(stacked[key][i].item()) for key in keys},
            }
        )
    return out


def _mean_by_step(rows: list[dict], key: str) -> dict[int, float]:
    buckets: dict[int, list[float]] = {}
    for row in rows:
        buckets.setdefault(int(row["step"]), []).append(float(row[key]))
    return {step: float(np.mean(vals)) for step, vals in sorted(buckets.items())}


def _ratio(later: float, early: float) -> float:
    if early == 0.0:
        return float("nan")
    return float(later) / float(early)


def _write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "layer",
        "layer_idx",
        "kind",
        "step",
        "mean_abs",
        "mean_ch_amax",
        "p99_ch_amax",
        "global_amax",
        "n_channels",
        "n",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _format_curve(by_step: dict[int, float]) -> str:
    return "  ".join(f"s{step}={value:.4g}" for step, value in sorted(by_step.items()))


def _write_summary(
    path: Path,
    *,
    model: str,
    num_samples: int,
    noise_ensemble_k: int,
    layers: int,
    num_steps: int,
    rows: list[dict],
) -> None:
    last = num_steps - 1
    lines = [
        f"model={model}",
        f"samples={num_samples} noises={noise_ensemble_k} layers={layers} "
        f"steps={num_steps}",
        "mean_abs = mean |x| over tokens",
        "mean_ch_amax = mean over channels of max_|tokens| |x_c|",
        "p99_ch_amax = 99th percentile of channel amax",
        "global_amax = max |x| on that linear x step",
        "ratio = step_last / step_0; larger if >1.05, smaller if <0.95, else flat",
        "",
    ]
    keys = ("mean_abs", "mean_ch_amax", "p99_ch_amax", "global_amax")
    groups: list[tuple[str, list[dict]]] = [("overall", rows)]
    kinds = sorted({row["kind"] for row in rows}, key=matched.KIND_ORDER.index)
    for kind in kinds:
        groups.append((kind, [row for row in rows if row["kind"] == kind]))
    for label, part in groups:
        lines.append(f"{label}:")
        for key in keys:
            curve = _mean_by_step(part, key)
            ratio = _ratio(curve[last], curve[0])
            lines.append(
                f"  {key:13s}  {_format_curve(curve)}  "
                f"s{last}/s0={ratio:.3f}  {_trend(ratio)}"
            )
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--noise-ensemble-k", type=int, default=1)
    parser.add_argument("--microbatch-size", type=int, default=8)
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
    if args.noise_ensemble_k < 1:
        raise ValueError("noise-ensemble-k must be >= 1.")
    if args.microbatch_size < 1:
        raise ValueError("microbatch-size must be >= 1.")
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
    print(
        f"model={args.model} layers={len(targets)} steps={runtime.num_steps} "
        f"tokens={runtime.n_tokens} samples=0..{args.num_samples - 1} "
        f"noises={args.noise_ensemble_k} microbatch={microbatch}",
        flush=True,
    )
    store = _collect(
        adapter,
        targets,
        batches,
        noise_ensemble_k=args.noise_ensemble_k,
        num_steps=runtime.num_steps,
        expected_tokens=runtime.n_tokens,
        microbatch_size=microbatch,
    )
    gpu_rows = _score_all(store, targets, runtime.num_steps)
    rows = _to_cpu_rows(gpu_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, args.output_dir / "by_site.csv")
    _write_summary(
        args.output_dir / "summary.txt",
        model=args.model,
        num_samples=args.num_samples,
        noise_ensemble_k=args.noise_ensemble_k,
        layers=len(targets),
        num_steps=runtime.num_steps,
        rows=rows,
    )
    last = runtime.num_steps - 1
    overall_mean = _mean_by_step(rows, "mean_abs")
    overall_amax = _mean_by_step(rows, "global_amax")
    print(
        f"mean |x|  s0={overall_mean[0]:.4g}  s{last}={overall_mean[last]:.4g}  "
        f"s{last}/s0={_ratio(overall_mean[last], overall_mean[0]):.3f}  "
        f"{_trend(_ratio(overall_mean[last], overall_mean[0]))}",
        flush=True,
    )
    print(
        f"global amax  s0={overall_amax[0]:.4g}  s{last}={overall_amax[last]:.4g}  "
        f"s{last}/s0={_ratio(overall_amax[last], overall_amax[0]):.3f}  "
        f"{_trend(_ratio(overall_amax[last], overall_amax[0]))}",
        flush=True,
    )
    print(f"wrote {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
