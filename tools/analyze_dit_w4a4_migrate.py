#!/usr/bin/env python
"""W4A4 DiT: migrate channel range into the weight, or rotate, instead of clipping.

Per-channel int4 is the best uniform 4-bit activation grid measured so far.
Saturating the per-channel tail makes the action worse, so the large channels
are kept and their range is moved:

* SmoothQuant ``s_j = max(|x_j|)^α / max(|W_j|)^{1-α}`` divides the activation
  and multiplies the weight column. The product is unchanged before rounding.
* A block-16 Hadamard is applied to the activation and absorbed into the
  weight, then both are quantized.

A token-ratio cap (max pulled down to 8× the second token max, per channel)
is included as the clip control.

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_w4a4_migrate.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/dit_w4a4_migrate_v1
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

import analyze_dit_clip_pareto as pareto  # noqa: E402
import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_pool_psm_clip_action_rmse as screen  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
import analyze_dit_w4a4_granularity as granular  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.rotation import hadamard_matrix  # noqa: E402

BLOCK = 16


@dataclass(frozen=True)
class Method:
    name: str
    weight: str
    activation: str
    smooth_alpha: float | None = None
    hadamard: bool = False
    token_cap: float | None = None


METHODS: tuple[Method, ...] = (
    Method("int_ch", "int128", "int_channel"),
    Method("int_ch_cap8", "int128", "int_channel", token_cap=8.0),
    Method("smooth50_nvfp", "int128", "nvfp", smooth_alpha=0.5),
    Method("smooth50_int_ch", "int128", "int_channel", smooth_alpha=0.5),
    Method("smooth75_nvfp", "int128", "nvfp", smooth_alpha=0.75),
    Method("hadamard_w", "int128", "none", hadamard=True),
    Method("hadamard_int_ch", "int128", "int_channel", hadamard=True),
    Method("hadamard_nvfp", "int128", "nvfp", hadamard=True),
)


def smooth_scales(
    activation_amax: torch.Tensor,
    weight_column_amax: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """SmoothQuant per-channel scale. Both inputs are ``(C,)`` and positive."""
    if activation_amax.shape != weight_column_amax.shape or activation_amax.ndim != 1:
        raise ValueError(
            "activation and weight amax must be matching (C,), got "
            f"{tuple(activation_amax.shape)} vs {tuple(weight_column_amax.shape)}."
        )
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    act = activation_amax.float().clamp_min(1e-8)
    weight = weight_column_amax.float().clamp_min(1e-8)
    return act.pow(float(alpha)) / weight.pow(1.0 - float(alpha))


def cap_token_second(values: torch.Tensor, factor: float) -> torch.Tensor:
    """Per channel, lower the token max to ``factor`` times the second max.

    ``values`` is ``(B, T, C)`` with ``T >= 2``.
    """
    if values.ndim != 3 or int(values.shape[1]) < 2:
        raise ValueError(f"expected (B, T, C) with T>=2, got {tuple(values.shape)}.")
    if float(factor) < 1.0:
        raise ValueError(f"factor must be >= 1, got {factor}.")
    mag = values.abs()
    second = mag.topk(k=2, dim=1).values[:, 1, :]
    cap = float(factor) * second.unsqueeze(1)
    return values.sign() * torch.minimum(mag, cap)


def mix_weight(weight: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply ``matrix`` inside each input-channel block of ``(out, in)``."""
    out, inn = weight.shape
    block = int(matrix.shape[0])
    if inn % block != 0:
        raise ValueError(f"in_features={inn} is not divisible by {block}.")
    grouped = weight.float().reshape(out, inn // block, block)
    mixed = torch.matmul(grouped, matrix.to(device=grouped.device, dtype=grouped.dtype))
    return mixed.reshape(out, inn).to(dtype=weight.dtype)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05",), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--fit-samples", type=int, default=4)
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


def _prepare_weight(
    fp: torch.Tensor,
    method: Method,
    *,
    scale: torch.Tensor | None,
    matrix: torch.Tensor,
) -> torch.Tensor:
    weight = fp.detach()
    if method.smooth_alpha is not None:
        if scale is None:
            raise RuntimeError("smooth method is missing a per-channel scale.")
        weight = weight * scale.to(device=weight.device, dtype=weight.dtype).view(1, -1)
    if method.hadamard:
        weight = mix_weight(weight, matrix)
    return granular.dequantize_weight(weight, method.weight)


def _prepare_activation(
    values: torch.Tensor,
    method: Method,
    *,
    scale: torch.Tensor | None,
    matrix: torch.Tensor,
) -> torch.Tensor:
    edited = values
    if method.smooth_alpha is not None:
        if scale is None:
            raise RuntimeError("smooth method is missing a per-channel scale.")
        edited = edited / scale.to(device=edited.device, dtype=edited.dtype).view(1, 1, -1)
    if method.hadamard:
        edited = pareto.mix_blocks(edited, matrix)
    if method.token_cap is not None:
        edited = cap_token_second(edited, method.token_cap)
    if method.activation != "none":
        edited = granular.quantize_activation(edited, method.activation)
    return edited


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
    matrix = hadamard_matrix(BLOCK, dtype=torch.float32, device=runtime.device)
    fp_weights = {name: module.weight.detach().clone() for name, module in targets}
    print(
        f"layers={len(targets)} steps={runtime.num_steps} tokens={runtime.n_tokens} "
        f"fit={fit_index} eval={eval_indices[0]}..{eval_indices[-1]}",
        flush=True,
    )

    act_amax: dict[str, torch.Tensor] = {}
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
            ).abs()
            peak = live.amax(dim=(0, 1)).detach()
            if name in act_amax:
                torch.maximum(act_amax[name], peak, out=act_amax[name])
            else:
                act_amax[name] = peak
            return None

        return hook

    def step_setter(step):
        step_box[0] = None if step is None else int(step)

    collect_handles = [
        module.register_forward_pre_hook(make_collect_hook(name)) for name, module in targets
    ]
    try:
        for index in fit_index:
            print(f"[amax] sample {index}", flush=True)
            batch_box[0] = 1
            request = screen._make_request(adapter, [batches[index]], [index], 0)
            step_box[0] = None
            screen._run_engine(adapter, request, step_setter)
    finally:
        for handle in collect_handles:
            handle.remove()
    missing = [name for name, _module in targets if name not in act_amax]
    if missing:
        raise RuntimeError(f"no activation amax for {missing[:5]}")

    smooth_cache: dict[tuple[str, float], dict[str, torch.Tensor]] = {}
    for method in METHODS:
        if method.smooth_alpha is None:
            continue
        key = (method.weight, float(method.smooth_alpha))
        if key in smooth_cache:
            continue
        scales = {}
        for name, _module in targets:
            column = fp_weights[name].abs().amax(dim=0)
            scales[name] = smooth_scales(act_amax[name], column, method.smooth_alpha)
        smooth_cache[key] = scales

    prepared: dict[str, dict[str, torch.Tensor]] = {}
    for method in METHODS:
        print(f"[weights] {method.name}", flush=True)
        scales = None
        if method.smooth_alpha is not None:
            scales = smooth_cache[(method.weight, float(method.smooth_alpha))]
        prepared[method.name] = {
            name: _prepare_weight(
                fp_weights[name],
                method,
                scale=None if scales is None else scales[name],
                matrix=matrix,
            )
            for name, _module in targets
        }

    method_box: list[Method | None] = [None]
    sums = {method.name: 0.0 for method in METHODS}
    counts = {method.name: 0 for method in METHODS}
    pairs = [(index, batches[index]) for index in eval_indices]
    collect_box[0] = False

    def make_eval_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            method = method_box[0]
            if method is None or step_box[0] is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = clipfit._as_btc(
                inputs[0],
                batch_size=batch_box[0],
                n_tokens=runtime.n_tokens,
                width=width,
            )
            scale = None
            if method.smooth_alpha is not None:
                scale = smooth_cache[(method.weight, float(method.smooth_alpha))][name]
            edited = _prepare_activation(live, method, scale=scale, matrix=matrix)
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
            method_box[0] = None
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
                _install_weights(targets, prepared[method.name])
                method_box[0] = method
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
