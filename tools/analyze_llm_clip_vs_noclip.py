#!/usr/bin/env python
"""Does the LLM image-mask clip reduce action error under activation-only NVFP?

Clip: image tokens, MAD channel selection, per-channel mean + 3·std, floored
by the real language-token max. Quantization: LLM activations only, official
NVFP4, dynamic, block size 16. LLM weights and the whole DiT stay bf16.
Error is after the eval unnormalizer: arm RMSE on the first 6 dims, and how
often the gripper sign flips.

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_llm_clip_vs_noclip.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/llm_act_nvfp_clip_v1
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
from qvla.core.clip import select_channels_by_robust_amax  # noqa: E402
from qvla.core.quantize import (  # noqa: E402
    nvfp4_dequantize,
    nvfp4_quantize,
    nvfp4_quantize_activation,
    warmup_fp4_cuda_tensors,
)
from qvla.runtime.wrap import list_target_modules  # noqa: E402

STD_K = 3.0


@dataclass(frozen=True)
class Method:
    name: str
    quant: bool
    clip: bool
    nvfp_weight: bool = False


METHODS: tuple[Method, ...] = (
    Method("clip_fp", False, True),
    Method("act", True, False),
    Method("act_clip", True, True),
)


def table_methods() -> tuple[Method, ...]:
    """LLM W4A4 NVFP weights and activations, with and without the table clip."""
    return (
        Method("clip_fp", False, True, False),
        Method("w4a4", True, False, True),
        Method("w4a4_clip", True, True, True),
    )


def dequantize_nvfp_weight(weight: torch.Tensor) -> torch.Tensor:
    """RTN NVFP4 weight, group 16, returned in the original dtype."""
    if int(weight.shape[1]) % 16 != 0:
        raise ValueError(
            f"NVFP4 weight group 16 does not divide in_features {int(weight.shape[1])}."
        )
    quantized = nvfp4_quantize(weight, group_size=16)
    restored = nvfp4_dequantize(
        quantized.qweight,
        quantized.weight_scale,
        quantized.weight_scale_2,
        group_size=16,
    )
    return restored.to(dtype=weight.dtype)


def quantize_nvfp_activation(values: torch.Tensor, num_samples: int) -> torch.Tensor:
    """Official NVFP4 activation quant: one global scale per sample, blocks of 16."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")
    if int(values.shape[-1]) % 16 != 0:
        raise ValueError(
            f"NVFP4 block size 16 does not divide channels {int(values.shape[-1])}."
        )
    rows = int(values.reshape(-1, values.shape[-1]).shape[0])
    if rows % num_samples != 0:
        raise ValueError(
            f"activation rows {rows} are not divisible by num_samples={num_samples}."
        )
    quantized = nvfp4_quantize_activation(values, group_size=16, num_samples=num_samples)
    return quantized.to(dtype=values.dtype)


class _ChannelWelford:
    def __init__(self) -> None:
        self.n = 0
        self.mean: torch.Tensor | None = None
        self.m2: torch.Tensor | None = None
        self.amax: torch.Tensor | None = None

    def update(self, values: torch.Tensor) -> None:
        if values.ndim != 2 or int(values.shape[0]) < 1:
            raise ValueError(f"expected (T, C) with T>=1, got {tuple(values.shape)}.")
        chunk = values.detach().float()
        count = int(chunk.shape[0])
        mean = chunk.mean(dim=0)
        m2 = (chunk - mean).square().sum(dim=0)
        amax = chunk.amax(dim=0)
        if self.n == 0:
            self.n = count
            self.mean = mean
            self.m2 = m2
            self.amax = amax
            return
        assert self.mean is not None and self.m2 is not None and self.amax is not None
        delta = mean - self.mean
        new_n = self.n + count
        self.mean = self.mean + delta * (count / new_n)
        self.m2 = self.m2 + m2 + delta.square() * (self.n * count / new_n)
        torch.maximum(self.amax, amax, out=self.amax)
        self.n = new_n


def mean_std_threshold(
    tip_mean: torch.Tensor,
    tip_m2: torch.Tensor,
    tip_count: int,
    tip_amax: torch.Tensor,
    rest_amax: torch.Tensor | None,
    *,
    std_k: float = STD_K,
) -> torch.Tensor:
    """Per-channel mean+k·std on the fit tokens, floored by the other tokens' max."""
    if tip_count < 2:
        raise ValueError(f"need at least 2 fit tokens, got {tip_count}.")
    std = (tip_m2 / float(tip_count)).clamp_min(0.0).sqrt()
    threshold = torch.minimum(tip_amax, tip_mean + float(std_k) * std)
    if rest_amax is not None:
        threshold = torch.maximum(
            threshold, rest_amax.to(device=threshold.device, dtype=torch.float32)
        )
    return threshold


def image_selective_threshold(
    tip_mean: torch.Tensor,
    tip_m2: torch.Tensor,
    tip_count: int,
    tip_amax: torch.Tensor,
    rest_amax: torch.Tensor | None,
    *,
    std_k: float = STD_K,
) -> torch.Tensor:
    """Image-token MAD + mean+k·std clip, floored by the language-token max."""
    if tip_count < 2:
        raise ValueError(f"need at least 2 image tokens, got {tip_count}.")
    std = (tip_m2 / float(tip_count)).clamp_min(0.0).sqrt()
    clipped = torch.minimum(tip_amax, tip_mean + float(std_k) * std)
    selected, _, _, _ = select_channels_by_robust_amax(tip_amax)
    threshold = torch.where(selected, clipped, tip_amax)
    if rest_amax is not None:
        rest = rest_amax.to(device=threshold.device, dtype=torch.float32)
        threshold = torch.where(
            selected,
            torch.maximum(threshold, rest),
            torch.maximum(tip_amax, rest),
        )
    return threshold


def executed_action_error(
    pred: torch.Tensor, ref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Arm RMSE and gripper sign-mismatch on unnormalized actions.

    ``pred`` and ``ref`` are ``(B, T, 7)`` after the eval postprocessor.
    The arm is the first 6 dims. The gripper matches the env rule: negative
    becomes -1, otherwise +1, so only a sign change counts.
    """
    if pred.shape != ref.shape or pred.ndim != 3 or int(pred.shape[-1]) != 7:
        raise ValueError(
            f"unnormalized actions must be matching (B, T, 7), got {tuple(pred.shape)} "
            f"vs {tuple(ref.shape)}."
        )
    arm = (pred[..., :6] - ref[..., :6]).to(dtype=torch.float64)
    arm_rmse = arm.square().mean(dim=(1, 2)).sqrt()
    flip = ((pred[..., -1] < 0) != (ref[..., -1] < 0)).to(dtype=torch.float64)
    return arm_rmse.to(dtype=torch.float32), flip.mean(dim=1).to(dtype=torch.float32)


def unnormalize_actions(processor, actions: torch.Tensor) -> torch.Tensor:
    """Slice and unnormalize one engine chunk the same way eval does."""
    if actions.ndim != 3:
        raise ValueError(f"engine actions must be (B, T, D), got {tuple(actions.shape)}.")
    out = processor.postprocess(actions.detach().to(dtype=torch.float32))
    if not torch.is_tensor(out):
        raise RuntimeError(f"postprocess returned {type(out)}, expected a tensor.")
    return out.to(dtype=torch.float32)


def apply_channel_clip(values: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Clamp every token of ``values`` to ``±threshold`` per channel."""
    if int(values.shape[-1]) != int(threshold.shape[0]):
        raise ValueError(
            f"threshold length {int(threshold.shape[0])} != channels {int(values.shape[-1])}."
        )
    bound = threshold.to(device=values.device, dtype=torch.float32).view(
        *([1] * (values.ndim - 1)), -1
    )
    clipped = values.float().clamp(-bound, bound)
    return clipped.to(dtype=values.dtype)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05",), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--fit-samples", type=int, default=32)
    parser.add_argument("--fit-pool", type=int, default=80)
    parser.add_argument("--eval-start", type=int, default=80)
    parser.add_argument("--eval-count", type=int, default=16)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--fit-tokens", choices=("image", "image_lang_pad"), default="image")
    parser.add_argument("--selective-mad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nvfp-weights", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _install(targets, table: dict[str, torch.Tensor]) -> None:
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
    eval_indices = list(range(int(args.eval_start), int(args.eval_start) + int(args.eval_count)))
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
    listed = [(name, module) for name, scope, module in list_target_modules(model, config) if scope == "llm"]
    if not listed:
        raise RuntimeError("no LLM linears matched.")
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)
    methods = table_methods() if args.nvfp_weights else METHODS
    fp_weights = {name: module.weight.detach().clone() for name, module in listed}
    widths = {name: int(weight.shape[1]) for name, weight in fp_weights.items()}
    print(
        f"llm_layers={len(listed)} fit={fit_index} eval={eval_indices[0]}..{eval_indices[-1]}",
        flush=True,
    )

    tip_stats = {name: _ChannelWelford() for name, _module in listed}
    rest_amax: dict[str, torch.Tensor | None] = {name: None for name, _module in listed}
    mask_box: list[tuple[torch.Tensor, torch.Tensor] | None] = [None]
    fitting = [True]

    def make_fit_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if not fitting[0] or mask_box[0] is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            tip_mask, rest_mask = mask_box[0]
            flat = inputs[0].detach().float().reshape(-1, width)
            n_ps = int(tip_mask.numel())
            if int(flat.shape[0]) % n_ps != 0:
                raise RuntimeError(
                    f"{name} rows={int(flat.shape[0])} not divisible by prefix length {n_ps}."
                )
            sample = flat[:n_ps]
            tip = sample[tip_mask.to(device=sample.device)].abs()
            rest = sample[rest_mask.to(device=sample.device)].abs()
            if int(tip.shape[0]) < 1:
                raise RuntimeError(f"{name} image-token mask selected nothing.")
            tip_stats[name].update(tip)
            if int(rest.shape[0]) > 0:
                peak = rest.amax(dim=0)
                current = rest_amax[name]
                rest_amax[name] = peak if current is None else torch.maximum(current, peak)
            return None

        return hook

    def step_setter(step):
        del step

    handles = [module.register_forward_pre_hook(make_fit_hook(name)) for name, module in listed]
    try:
        for index in fit_index:
            masks = adapter.calibration_outlier_token_keep_mask(
                batches[index], token_scope=args.fit_tokens
            )
            if not isinstance(masks, tuple):
                masks = (masks, ~masks)
            mask_box[0] = masks
            print(f"[fit] sample {index}", flush=True)
            request = screen._make_request(adapter, [batches[index]], [index], 0)
            screen._run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()
    fitting[0] = False
    mask_box[0] = None

    thresholds: dict[str, torch.Tensor] = {}
    selected_frac = []
    shrink = []
    for name, _module in listed:
        stats = tip_stats[name]
        if stats.mean is None or stats.m2 is None or stats.amax is None:
            raise RuntimeError(f"no image-token stats for {name}.")
        fit = image_selective_threshold if args.selective_mad else mean_std_threshold
        thresholds[name] = fit(
            stats.mean, stats.m2, stats.n, stats.amax, rest_amax[name]
        )
        if args.selective_mad:
            chosen, _, _, _ = select_channels_by_robust_amax(stats.amax)
            selected_frac.append(float(chosen.float().mean().item()))
        else:
            selected_frac.append(1.0)
        ratio = stats.amax / thresholds[name].clamp_min(1e-8)
        shrink.append(float(ratio.median().item()))
    print(
        f"[clip] selected_channel_frac={sum(selected_frac) / len(selected_frac):.4f} "
        f"median_amax/threshold={sum(shrink) / len(shrink):.4f}",
        flush=True,
    )

    warmup_fp4_cuda_tensors(runtime.device)
    nvfp_weights = (
        {name: dequantize_nvfp_weight(weight) for name, weight in fp_weights.items()}
        if args.nvfp_weights
        else {}
    )
    num_samples = int(adapter.cfg.max_batch_size)
    mode: list[Method | None] = [None]
    arm_sums = {method.name: 0.0 for method in methods}
    flip_sums = {method.name: 0.0 for method in methods}
    counts = {method.name: 0 for method in methods}
    pairs = [(index, batches[index]) for index in eval_indices]

    def make_eval_hook(name: str):
        width = widths[name]
        threshold = thresholds[name]

        def hook(_module, inputs):
            method = mode[0]
            if method is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = inputs[0]
            if int(live.shape[-1]) != width:
                raise RuntimeError(f"{name} last dim {int(live.shape[-1])} != {width}.")
            edited = apply_channel_clip(live, threshold) if method.clip else live
            if not method.quant:
                return (edited,) + tuple(inputs[1:])
            quantized = quantize_nvfp_activation(edited, num_samples)
            return (quantized,) + tuple(inputs[1:])

        return hook

    handles = [module.register_forward_pre_hook(make_eval_hook(name)) for name, module in listed]
    checked = False
    try:
        for chunk in screen._chunks(pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            _install(listed, fp_weights)
            mode[0] = None
            print(f"[eval fp] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            reference = unnormalize_actions(
                adapter._processor, screen._run_engine(adapter, request, step_setter)
            )
            if int(reference.shape[0]) != len(chunk_obs) or int(reference.shape[-1]) != 7:
                raise RuntimeError(
                    f"unnormalized actions have shape {tuple(reference.shape)}, "
                    f"expected ({len(chunk_obs)}, T, 7)."
                )
            if not checked:
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                again = unnormalize_actions(
                    adapter._processor, screen._run_engine(adapter, request, step_setter)
                )
                identity, identity_flip = executed_action_error(again, reference)
                identity_rmse = float(identity.mean().item())
                print(
                    f"[identity] repeat unnormalized arm RMSE={identity_rmse:.6g} "
                    f"gripper_flip={float(identity_flip.mean().item()):.6g}",
                    flush=True,
                )
                if identity_rmse > 1e-3:
                    raise RuntimeError(
                        f"Repeat full-precision forward is not stable (arm RMSE={identity_rmse:.6g})."
                    )
                checked = True
            for method in methods:
                print(f"[eval {method.name}] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
                _install(listed, nvfp_weights if method.nvfp_weight else fp_weights)
                mode[0] = method
                request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
                pred = unnormalize_actions(
                    adapter._processor, screen._run_engine(adapter, request, step_setter)
                )
                arm_rmse, flip = executed_action_error(pred, reference)
                arm_sums[method.name] += float(arm_rmse.sum().item())
                flip_sums[method.name] += float(flip.sum().item())
                counts[method.name] += int(arm_rmse.numel())
    finally:
        _install(listed, fp_weights)
        for handle in handles:
            handle.remove()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "action_rmse.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("method", "arm_rmse", "gripper_sign_mismatch")
        )
        writer.writeheader()
        for method in methods:
            n = max(counts[method.name], 1)
            arm_rmse = arm_sums[method.name] / n
            flip = flip_sums[method.name] / n
            writer.writerow(
                {
                    "method": method.name,
                    "arm_rmse": arm_rmse,
                    "gripper_sign_mismatch": flip,
                }
            )
            print(
                f"{method.name}: arm_rmse={arm_rmse:.6g} gripper_sign_mismatch={flip:.6g}",
                flush=True,
            )
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
