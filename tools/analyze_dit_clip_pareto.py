#!/usr/bin/env python
"""Pareto screen: which DiT input edits shrink NVFP error without moving actions.

Sensitivity capping (see ``analyze_dit_budget_clip.py``) barely moves block
scales, because the coordinate that sets each NVFP scale is usually
action-sensitive. This screen compares three edits on the same held-out
samples, weights left in full precision:

* ``cap{K}`` — if a block max exceeds ``K`` times the second max, lower only
  that max to ``K`` times the second max. The spike is kept, the tail above
  ``K`` is removed.
* ``hadamard`` — rotate each 16-wide block by an orthonormal Hadamard, quantize,
  rotate back. Full precision is unchanged; the spike no longer sets the scale.
* ``skip_last{N}`` — NVFP on every denoise step except the last ``N``, which
  stay full precision. Late steps carry most of the action Jacobian.

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_dit_clip_pareto.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir tools/img/dit_clip_pareto_v1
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
from qvla.core.quantize import nvfp4_quantize_activation  # noqa: E402
from qvla.core.rotation import hadamard_matrix  # noqa: E402

BLOCK = 16


@dataclass(frozen=True)
class Edit:
    name: str
    kind: str  # quant | cap | hadamard | skip_last
    factor: float = 0.0
    skip_last: int = 0
    quantize: bool = True


EDITS: tuple[Edit, ...] = (
    Edit("quant_only", "quant"),
    Edit("cap4", "cap", factor=4.0, quantize=False),
    Edit("cap4_quant", "cap", factor=4.0, quantize=True),
    Edit("cap8", "cap", factor=8.0, quantize=False),
    Edit("cap8_quant", "cap", factor=8.0, quantize=True),
    Edit("cap16", "cap", factor=16.0, quantize=False),
    Edit("cap16_quant", "cap", factor=16.0, quantize=True),
    Edit("hadamard_fp", "hadamard", quantize=False),
    Edit("hadamard_quant", "hadamard", quantize=True),
    Edit("skip_last1", "skip_last", skip_last=1),
    Edit("skip_last3", "skip_last", skip_last=3),
)


def cap_block_spike(values: torch.Tensor, factor: float, *, block: int = BLOCK) -> torch.Tensor:
    """Lower a block max to ``factor`` times the second max, and only then.

    ``values`` is ``(..., C)``. Entries that are not the block maximum are
    unchanged. ``factor`` must be ``>= 1``.
    """
    if float(factor) < 1.0:
        raise ValueError(f"factor must be >= 1, got {factor}.")
    if values.ndim < 1:
        raise ValueError(f"values need a channel dim, got {tuple(values.shape)}.")
    channels = int(values.shape[-1])
    if int(block) < 2 or channels % int(block) != 0:
        raise ValueError(f"C={channels} is not divisible by block={block} >= 2.")
    orig = values.shape
    flat = values.reshape(-1, channels).float()
    blocks = flat.abs().reshape(-1, channels // int(block), int(block))
    second = blocks.topk(k=2, dim=-1).values[..., 1]
    cap = float(factor) * second.unsqueeze(-1)
    capped = torch.minimum(blocks, cap).reshape(-1, channels)
    out = flat.sign() * capped
    return out.reshape(orig).to(dtype=values.dtype)


def mix_blocks(values: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply one orthonormal ``(block, block)`` matrix inside every block."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"matrix must be square, got {tuple(matrix.shape)}.")
    block = int(matrix.shape[0])
    channels = int(values.shape[-1])
    if channels % block != 0:
        raise ValueError(f"C={channels} is not divisible by block={block}.")
    orig = values.shape
    flat = values.reshape(-1, channels).float()
    grouped = flat.reshape(-1, channels // block, block)
    mixed = torch.matmul(grouped, matrix.to(device=grouped.device, dtype=grouped.dtype))
    return mixed.reshape(orig).to(dtype=values.dtype)


def rotate_quantize(values: torch.Tensor, matrix: torch.Tensor, *, quantize: bool) -> torch.Tensor:
    """Hadamard-mix, optionally NVFP4, then invert the mix."""
    mixed = mix_blocks(values, matrix)
    if quantize:
        mixed = nvfp4_quantize_activation(
            mixed, group_size=int(matrix.shape[0]), num_samples=int(values.shape[0])
        )
    return mix_blocks(mixed, matrix.transpose(0, 1))


def _quantize(values: torch.Tensor) -> torch.Tensor:
    return nvfp4_quantize_activation(
        values, group_size=BLOCK, num_samples=int(values.shape[0])
    ).to(dtype=values.dtype)


def _apply(edit: Edit, values: torch.Tensor, *, step: int, num_steps: int, matrix: torch.Tensor) -> torch.Tensor:
    if edit.kind == "quant":
        return _quantize(values)
    if edit.kind == "cap":
        capped = cap_block_spike(values, edit.factor, block=BLOCK)
        return _quantize(capped) if edit.quantize else capped
    if edit.kind == "hadamard":
        return rotate_quantize(values, matrix, quantize=edit.quantize)
    if edit.kind == "skip_last":
        if int(step) >= int(num_steps) - int(edit.skip_last):
            return values
        return _quantize(values)
    raise ValueError(f"unknown edit kind {edit.kind!r}.")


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


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    eval_indices = list(range(int(args.eval_start), int(args.eval_start) + int(args.eval_count)))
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
    matrix = hadamard_matrix(BLOCK, dtype=torch.float32, device=runtime.device)
    print(
        f"layers={len(targets)} steps={runtime.num_steps} tokens={runtime.n_tokens} "
        f"eval={eval_indices[0]}..{eval_indices[-1]} microbatch={microbatch}",
        flush=True,
    )

    step_box: list[int | None] = [None]
    edit_box: list[Edit | None] = [None]
    batch_box: list[int] = [1]
    sums = {edit.name: 0.0 for edit in EDITS}
    counts = {edit.name: 0 for edit in EDITS}
    pairs = [(index, batches[index]) for index in eval_indices]

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            edit = edit_box[0]
            step = step_box[0]
            if edit is None or step is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = clipfit._as_btc(
                inputs[0],
                batch_size=batch_box[0],
                n_tokens=runtime.n_tokens,
                width=width,
            )
            edited = _apply(
                edit,
                live,
                step=step,
                num_steps=runtime.num_steps,
                matrix=matrix,
            )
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
            print(f"[eval fp] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
            edit_box[0] = None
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
            for edit in EDITS:
                print(f"[eval {edit.name}] samples {chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
                edit_box[0] = edit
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
                sums[edit.name] += float(score.sum().item())
                counts[edit.name] += int(score.numel())
    finally:
        for handle in handles:
            handle.remove()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "action_rmse.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "action_rmse"))
        writer.writeheader()
        for edit in EDITS:
            rmse = sums[edit.name] / max(counts[edit.name], 1)
            writer.writerow({"method": edit.name, "action_rmse": rmse})
            print(f"{edit.name}: action_rmse={rmse:.6g}", flush=True)
    print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
