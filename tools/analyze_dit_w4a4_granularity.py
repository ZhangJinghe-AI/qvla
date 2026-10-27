#!/usr/bin/env python
"""W4A4 DiT screen: weight grouping and activation scale granularity.

Every compared method quantizes the DiT expert linears only. Nothing is left
at 16-bit inside those tensors. Weights are round-to-nearest; activations are
quantized on the live input of each linear.

Activation modes:

* ``nvfp`` — official NVFP4, one FP8 scale per 16 channels
* ``fp_block`` — E2M1 with a plain per-16 scale, no FP8 hierarchy
* ``int_token`` — int4, one scale per token across all channels
* ``fp_channel`` / ``int_channel`` — one scale per channel, the max over tokens
* ``fp_channel_p95`` — per-channel E2M1 whose scale is the 95th percentile of
  ``|x|`` over tokens, so a lone spike saturates instead of widening the grid

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_w4a4_granularity.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/dit_w4a4_granularity_v1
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
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.quantize import (  # noqa: E402
    FP4_E2M1_MAX,
    _fp4_e2m1_quantize,
    nvfp4_dequantize,
    nvfp4_quantize,
    nvfp4_quantize_activation,
    rtn_quantize,
    symmetric_quant_range,
)

BLOCK = 16
INT4_QMIN, INT4_QMAX = symmetric_quant_range(4)


@dataclass(frozen=True)
class Method:
    name: str
    weight: str  # fp | int128 | nvfp
    activation: str  # none | nvfp | fp_block | int_token | fp_channel | int_channel | fp_channel_p95


METHODS: tuple[Method, ...] = (
    Method("w16_a_nvfp", "fp", "nvfp"),
    Method("w_int128_a16", "int128", "none"),
    Method("w_nvfp_a16", "nvfp", "none"),
    Method("w_int128_a_nvfp", "int128", "nvfp"),
    Method("w_nvfp_a_nvfp", "nvfp", "nvfp"),
    Method("w_int128_a_fp_ch", "int128", "fp_channel"),
    Method("w_int128_a_int_ch", "int128", "int_channel"),
    Method("w_int128_a_int_tok", "int128", "int_token"),
    Method("w_int128_a_fp_blk", "int128", "fp_block"),
    Method("w_int128_a_fp_ch_p95", "int128", "fp_channel_p95"),
)


def quantize_int4(scaled: torch.Tensor) -> torch.Tensor:
    """Round onto the signed symmetric int4 grid ``[-8, 7]``."""
    return torch.round(scaled).clamp(INT4_QMIN, INT4_QMAX)


def quantize_activation(values: torch.Tensor, mode: str) -> torch.Tensor:
    """Fake-quantize ``(..., C)`` activations. ``values`` may be ``(B, T, C)``."""
    if values.ndim < 2:
        raise ValueError(f"expected (..., C), got {tuple(values.shape)}.")
    if mode == "none":
        return values
    x = values.float()
    channels = int(x.shape[-1])
    if mode == "nvfp":
        flat_batch = int(x.shape[0])
        return nvfp4_quantize_activation(
            x, group_size=BLOCK, num_samples=flat_batch
        ).to(dtype=values.dtype)
    if mode == "int_token":
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / float(INT4_QMAX)
        return (quantize_int4(x / scale) * scale).to(dtype=values.dtype)
    if mode in ("fp_channel", "int_channel", "fp_channel_p95") or mode.startswith(
        "int_channel_g"
    ):
        if mode.startswith("int_channel_g"):
            if x.ndim != 3:
                raise ValueError(f"{mode} expects (B, T, C), got {tuple(x.shape)}.")
            group = int(mode.removeprefix("int_channel_g"))
            if group < 2:
                raise ValueError(f"token group must be >= 2, got {group}.")
            tokens = int(x.shape[1])
            if tokens % group != 0:
                raise ValueError(f"T={tokens} is not divisible by {group}.")
            grouped = x.reshape(int(x.shape[0]), tokens // group, group, channels)
            level = grouped.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
            scale = level / float(INT4_QMAX)
            q = quantize_int4(grouped / scale) * scale
            return q.reshape(x.shape).to(dtype=values.dtype)
        token_axis = x.ndim - 2
        mag = x.abs()
        if mode == "fp_channel_p95":
            level = torch.quantile(mag, 0.95, dim=token_axis, keepdim=True)
        else:
            level = mag.amax(dim=token_axis, keepdim=True)
        level = level.clamp_min(1e-12)
        if mode == "int_channel":
            scale = level / float(INT4_QMAX)
            q = quantize_int4(x / scale) * scale
        else:
            scale = level / FP4_E2M1_MAX
            _codes, q_vals = _fp4_e2m1_quantize(x / scale)
            q = q_vals * scale
        return q.to(dtype=values.dtype)
    if mode == "fp_block":
        if channels % BLOCK != 0:
            raise ValueError(f"C={channels} is not divisible by {BLOCK}.")
        lead = x.shape[:-1]
        blocks = x.reshape(*lead, channels // BLOCK, BLOCK)
        scale = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / FP4_E2M1_MAX
        _codes, q_vals = _fp4_e2m1_quantize(blocks / scale)
        return (q_vals * scale).reshape(x.shape).to(dtype=values.dtype)
    raise ValueError(f"unknown activation mode {mode!r}.")


def dequantize_weight(weight: torch.Tensor, kind: str) -> torch.Tensor:
    """RTN fake-quant of a ``(out, in)`` weight, returned in ``weight.dtype``."""
    if kind == "fp":
        return weight.detach()
    if kind == "nvfp":
        packed = nvfp4_quantize(weight.detach(), group_size=BLOCK)
        values = nvfp4_dequantize(
            packed.qweight,
            packed.weight_scale,
            packed.weight_scale_2,
            group_size=BLOCK,
        )
        return values.to(dtype=weight.dtype)
    if kind == "int128":
        in_features = int(weight.shape[1])
        if in_features % 128 != 0:
            raise ValueError(
                f"int4 group 128 requires in_features divisible by 128, got {in_features}."
            )
        packed = rtn_quantize(
            weight.detach(), group_size=128, weight_bits=4, weight_format="int"
        )
        scale = packed.weight_scale
        codes = packed.qweight.to(torch.float32)
        out, inn = codes.shape
        grouped = codes.reshape(out, inn // 128, 128) * scale.unsqueeze(-1)
        return grouped.reshape(out, inn).to(dtype=weight.dtype)
    raise ValueError(f"unknown weight kind {kind!r}.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05",), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--eval-start", type=int, default=80)
    parser.add_argument("--eval-count", type=int, default=16)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _install_weights(
    targets: list[tuple[str, torch.nn.Module]],
    table: dict[str, torch.Tensor],
) -> None:
    for name, module in targets:
        module.weight.data.copy_(table[name])


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    eval_indices = list(
        range(int(args.eval_start), int(args.eval_start) + int(args.eval_count))
    )
    microbatch = min(int(args.microbatch_size), len(eval_indices))
    adapter = clipfit._adapter_from_args(args, max_batch_size=microbatch)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, None, config=config)
    batches = list(adapter.iter_calibration_batches(eval_indices[-1] + 1))
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1
    )
    widths = clipfit._widths(targets)
    print(
        f"layers={len(targets)} steps={runtime.num_steps} tokens={runtime.n_tokens} "
        f"eval={eval_indices[0]}..{eval_indices[-1]} microbatch={microbatch}",
        flush=True,
    )
    fp_weights = {name: module.weight.detach().clone() for name, module in targets}
    quantized: dict[str, dict[str, torch.Tensor]] = {"fp": fp_weights}
    for kind in ("int128", "nvfp"):
        print(f"[weights] quantizing {kind}", flush=True)
        quantized[kind] = {
            name: dequantize_weight(weight, kind) for name, weight in fp_weights.items()
        }

    step_box: list[int | None] = [None]
    mode_box: list[str] = ["none"]
    batch_box: list[int] = [1]
    sums = {method.name: 0.0 for method in METHODS}
    counts = {method.name: 0 for method in METHODS}
    pairs = [(index, batches[index]) for index in eval_indices]

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            mode = mode_box[0]
            step = step_box[0]
            if mode == "none" or step is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = clipfit._as_btc(
                inputs[0],
                batch_size=batch_box[0],
                n_tokens=runtime.n_tokens,
                width=width,
            )
            edited = quantize_activation(live, mode)
            out = inputs[0].clone()
            view = out.reshape(-1, width).reshape(-1, runtime.n_tokens, width)
            view[: batch_box[0]].copy_(edited.to(dtype=out.dtype))
            return (out,) + tuple(inputs[1:])

        return hook

    def step_setter(step):
        step_box[0] = None if step is None else int(step)

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets]
    checked = False
    try:
        for chunk in screen._chunks(pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            batch_box[0] = len(chunk_obs)
            _install_weights(targets, quantized["fp"])
            mode_box[0] = "none"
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
                _install_weights(targets, quantized[method.weight])
                mode_box[0] = method.activation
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
        writer = csv.DictWriter(
            handle, fieldnames=("method", "weight", "activation", "action_rmse")
        )
        writer.writeheader()
        for method in METHODS:
            rmse = sums[method.name] / max(counts[method.name], 1)
            writer.writerow(
                {
                    "method": method.name,
                    "weight": method.weight,
                    "activation": method.activation,
                    "action_rmse": rmse,
                }
            )
            print(f"{method.name}: action_rmse={rmse:.6g}", flush=True)
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
