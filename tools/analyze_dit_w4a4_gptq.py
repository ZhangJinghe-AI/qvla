#!/usr/bin/env python
"""W4A4 DiT screen: GPTQ weights, with and without SmoothQuant migration.

Every candidate keeps the 72 expert linears at int4 weights and 4-bit
activations. SmoothQuant scales are absorbed into the weight before GPTQ,
and the Hessian is the Gram matrix of the scaled activations, so the
compensation matches the migrated input. ``diag_gptq_act_fp`` leaves
activations in bf16 and is only a split of the error, not a candidate.

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_w4a4_gptq.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/dit_w4a4_gptq_v1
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
import analyze_dit_w4a4_granularity as granular  # noqa: E402
import analyze_dit_w4a4_migrate as migrate  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.quantize import _int_fp_dequantize, gptq_quantize  # noqa: E402

GROUP = 128


@dataclass(frozen=True)
class Method:
    name: str
    weight: str
    activation: str
    smooth_alpha: float | None = None


METHODS: tuple[Method, ...] = (
    Method("rtn_int_ch", "rtn", "int_channel"),
    Method("gptq_int_ch", "gptq", "int_channel"),
    Method("gptq_int_g10", "gptq", "int_channel_g10"),
    Method("gptq_int_g5", "gptq", "int_channel_g5"),
    Method("smooth25_gptq_int_ch", "smooth25", "int_channel", smooth_alpha=0.25),
    Method("smooth25_gptq_int_g10", "smooth25", "int_channel_g10", smooth_alpha=0.25),
    Method("smooth25_gptq_int_g5", "smooth25", "int_channel_g5", smooth_alpha=0.25),
    Method("diag_gptq_act_fp", "gptq", "none"),
)


def step_xtx_weight(step: int, kind: str) -> float:
    """Weight of one denoise step inside the GPTQ Hessian."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}.")
    if kind == "uniform":
        return 1.0
    if kind == "weighted":
        return float(step + 1)
    raise ValueError(f"unknown hessian kind {kind!r}.")


def smoothed_hessian(hessian: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Gram matrix of ``X / scale`` given the Gram matrix of ``X``.

    ``scale`` is ``(K,)``. Rows of ``X`` are divided channel-wise.
    """
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError(f"hessian must be square, got {tuple(hessian.shape)}.")
    if scale.shape != (hessian.shape[0],):
        raise ValueError(
            f"scale must be ({hessian.shape[0]},), got {tuple(scale.shape)}."
        )
    inv = scale.float().clamp_min(1e-8).reciprocal()
    return hessian * (inv[:, None] * inv[None, :])


def dequantize_gptq(weight: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
    """GPTQ int4 group 128, returned in ``weight.dtype``."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be (N, K), got {tuple(weight.shape)}.")
    if int(weight.shape[1]) % GROUP != 0:
        raise ValueError(
            f"in_features={int(weight.shape[1])} is not divisible by {GROUP}."
        )
    packed = gptq_quantize(
        weight.detach(),
        hessian,
        group_size=GROUP,
        block_size=GROUP,
        damp_percent=0.01,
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
    parser.add_argument("--fit-samples", type=int, default=16)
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


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    from analyze_dit_budget_clip import select_fit_indices

    fit_index = select_fit_indices(int(args.fit_samples), int(args.fit_pool))
    eval_indices = list(
        range(int(args.eval_start), int(args.eval_start) + int(args.eval_count))
    )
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
    targets = matched._dit_layers(model, None, config=config)
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1
    )
    widths = clipfit._widths(targets)
    fp_weights = {name: module.weight.detach().clone() for name, module in targets}
    print(
        f"layers={len(targets)} steps={runtime.num_steps} tokens={runtime.n_tokens} "
        f"fit={fit_index} eval={eval_indices[0]}..{eval_indices[-1]}",
        flush=True,
    )

    device = fp_weights[targets[0][0]].device
    hess_u = {
        name: torch.zeros(width, width, dtype=torch.float32, device=device)
        for name, width in widths.items()
    }
    act_amax = {
        name: torch.zeros(width, dtype=torch.float32, device=device) for name, width in widths.items()
    }
    ratio_sum = {name: torch.zeros((), dtype=torch.float32, device=device) for name in widths}
    ratio_count = {name: 0 for name in widths}
    step_box: list[int | None] = [None]
    batch_box: list[int] = [1]
    collect_box: list[bool] = [True]

    def make_collect_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if not collect_box[0] or step_box[0] is None:
                return None
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = clipfit._as_btc(
                inputs[0],
                batch_size=batch_box[0],
                n_tokens=runtime.n_tokens,
                width=width,
            ).float()
            flat = live.reshape(-1, width)
            hess_u[name].add_(flat.T @ flat)
            torch.maximum(act_amax[name], flat.abs().amax(dim=0), out=act_amax[name])
            channel_max = live.abs().amax(dim=1)
            channel_med = live.abs().median(dim=1).values.clamp_min(1e-8)
            ratio_sum[name] += (channel_max / channel_med).median()
            ratio_count[name] += 1
            return None

        return hook

    def step_setter(step):
        step_box[0] = None if step is None else int(step)

    collect_handles = [
        module.register_forward_pre_hook(make_collect_hook(name)) for name, module in targets
    ]
    try:
        fit_pairs = [(index, batches[index]) for index in fit_index]
        for chunk in screen._chunks(fit_pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            batch_box[0] = len(chunk_obs)
            print(f"[hessian] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            step_box[0] = None
            screen._run_engine(adapter, request, step_setter)
    finally:
        for handle in collect_handles:
            handle.remove()

    empty = [name for name, gram in hess_u.items() if not bool(gram.diag().sum().isfinite())]
    if empty:
        raise RuntimeError(f"non-finite Hessian for {empty[:5]}")
    dead = [name for name, gram in hess_u.items() if float(gram.diag().sum().item()) == 0.0]
    if dead:
        raise RuntimeError(f"Hessian was not collected for {dead[:5]}")
    ratios = torch.stack(
        [ratio_sum[name] / float(ratio_count[name]) for name, _module in targets]
    )
    print(
        f"[channel amax/median] median={float(ratios.median().item()):.3g} "
        f"mean={float(ratios.mean().item()):.3g}",
        flush=True,
    )

    smooth_keys = {method.weight: method.smooth_alpha for method in METHODS if method.smooth_alpha is not None}
    prepared: dict[str, dict[str, torch.Tensor]] = {
        "rtn": {},
        "gptq": {},
        **{key: {} for key in smooth_keys},
    }
    smooth_scale: dict[str, dict[str, torch.Tensor]] = {key: {} for key in smooth_keys}
    weight_sse = {kind: torch.zeros((), dtype=torch.float64, device=device) for kind in prepared}
    for name, _module in targets:
        fp = fp_weights[name]
        print(f"[weights] {name}", flush=True)
        prepared["rtn"][name] = granular.dequantize_weight(fp, "int128")
        prepared["gptq"][name] = dequantize_gptq(fp, hess_u[name])
        column = fp.detach().abs().amax(dim=0)
        fp32 = fp.detach().float()
        weight_sse["rtn"] += (prepared["rtn"][name].float() - fp32).square().sum()
        weight_sse["gptq"] += (prepared["gptq"][name].float() - fp32).square().sum()
        for key, alpha in smooth_keys.items():
            scale = migrate.smooth_scales(act_amax[name], column, float(alpha))
            smooth_scale[key][name] = scale
            migrated = fp32 * scale.view(1, -1)
            prepared[key][name] = dequantize_gptq(migrated, smoothed_hessian(hess_u[name], scale))
            weight_sse[key] += (prepared[key][name].float() - migrated).square().sum()
    hess_u.clear()
    for kind, sse in weight_sse.items():
        print(f"[weight sse] {kind}={float(sse.item()):.6g}", flush=True)

    mode_box: list[Method | None] = [None]
    sums = {method.name: 0.0 for method in METHODS}
    counts = {method.name: 0 for method in METHODS}
    pairs = [(index, batches[index]) for index in eval_indices]
    collect_box[0] = False

    def make_eval_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            method = mode_box[0]
            if method is None or step_box[0] is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = clipfit._as_btc(
                inputs[0],
                batch_size=batch_box[0],
                n_tokens=runtime.n_tokens,
                width=width,
            )
            if method.smooth_alpha is not None:
                scale = smooth_scale[method.weight][name]
                live = live / scale.to(dtype=live.dtype).view(1, 1, -1)
            edited = granular.quantize_activation(live, method.activation)
            out = inputs[0].clone()
            view = out.reshape(-1, width).reshape(-1, runtime.n_tokens, width)
            view[: batch_box[0]].copy_(edited.to(dtype=out.dtype))
            return (out,) + tuple(inputs[1:])

        return hook

    handles = [module.register_forward_pre_hook(make_eval_hook(name)) for name, module in targets]
    checked = False
    try:
        for chunk in screen._chunks(pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            batch_box[0] = len(chunk_obs)
            _install_weights(targets, fp_weights)
            mode_box[0] = None
            print(f"[eval fp] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            step_box[0] = None
            reference = screen._slice_actions(
                screen._run_engine(adapter, request, step_setter),
                batch_size=len(chunk_obs),
                horizon=runtime.action_horizon,
                action_dim=runtime.action_dim,
                device=runtime.device,
            )
            if not checked:
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                step_box[0] = None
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
                _install_weights(targets, prepared[method.weight])
                mode_box[0] = method
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                step_box[0] = None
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
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "action_rmse"))
        writer.writeheader()
        for method in METHODS:
            rmse = sums[method.name] / max(counts[method.name], 1)
            writer.writerow({"method": method.name, "action_rmse": rmse})
            print(f"{method.name}: action_rmse={rmse:.6g}", flush=True)
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
