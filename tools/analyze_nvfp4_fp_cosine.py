#!/usr/bin/env python
"""Cosine similarity of pure NVFP4×NVFP4 vs FP reference (FlashRT-style).

Reports two metrics on the same calibration noise:
  * action cos — flattened action chunk vs FP
  * encoder FFN cos — mean over ``paligemma_lm.layers.*.mlp.down_proj``
    outputs vs FP (the FlashRT headline number that collapses without AWQ)

Example::

    CUDA_VISIBLE_DEVICES=1 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/analyze_nvfp4_fp_cosine.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/pi05_libero_rollout_ns120_s7_c50_j2_e10_v2.npz \\
      --pack /data/share/qvla-packs-v1/pi05_libero-chunksize50-seed0-reproducible_noise-W4A4_llm_dit_nvfpxnvfp-cal_rollout_v2-ns120-k1-llm_pipeline_none-dit_pipeline_none-test1.pt \\
      --num-samples 16
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_pool_psm_clip_action_rmse as screen  # noqa: E402
from qvla.adapters import get_adapter  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.pack import Pack  # noqa: E402
from qvla.core.quantize import (  # noqa: E402
    nvfp4_dequantize,
    nvfp4_quantize,
    nvfp4_quantize_activation,
    warmup_fp4_cuda_tensors,
)
from qvla.runtime import enable_quantization, list_target_modules  # noqa: E402
from qvla.runtime.step_context import reset_step_counters  # noqa: E402

_LLM_FFN_RE = re.compile(r"paligemma_lm\.layers\.(\d+)\.mlp\.down_proj$")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().reshape(1, -1)
    y = b.detach().float().reshape(1, -1)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    return float(F.cosine_similarity(x, y).item())


def _list_llm_ffn(model: torch.nn.Module) -> list[tuple[int, str, torch.nn.Module]]:
    found: list[tuple[int, str, torch.nn.Module]] = []
    for name, module in model.named_modules():
        match = _LLM_FFN_RE.search(name)
        if match is None:
            continue
        found.append((int(match.group(1)), name, module))
    found.sort(key=lambda item: item[0])
    if not found:
        raise RuntimeError("no paligemma_lm.*.mlp.down_proj modules found.")
    return found


def _capture_pass(
    adapter,
    batches: list[dict],
    indices: list[int],
    ffn_modules: list[tuple[int, str, torch.nn.Module]],
    *,
    microbatch: int,
) -> tuple[dict[int, torch.Tensor], dict[str, dict[int, torch.Tensor]]]:
    """Return actions[sample] and ffn[name][sample] on CPU float32."""
    actions: dict[int, torch.Tensor] = {}
    ffn: dict[str, dict[int, torch.Tensor]] = {name: {} for _, name, _ in ffn_modules}
    live_indices: list[int] = []
    buffers: dict[str, list[torch.Tensor]] = {name: [] for _, name, _ in ffn_modules}

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            if not live_indices:
                return None
            # PhyAI DenseLinear returns ``(tensor, ...)``.
            tensor = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(tensor):
                raise RuntimeError(f"{name} output is {type(output)}, expected tensor.")
            # One flattened (T*C,) vector per sample (no token mean — FlashRT-style).
            flat = tensor.detach()
            if flat.ndim < 2:
                raise RuntimeError(f"{name} expected >=2D, got {tuple(flat.shape)}.")
            b = len(live_indices)
            if flat.ndim == 2:
                rows = int(flat.shape[0])
                if rows % b != 0:
                    raise RuntimeError(
                        f"{name} rows={rows} not divisible by batch={b}."
                    )
                t = rows // b
                vec = flat.reshape(b, t * int(flat.shape[-1])).float()
            else:
                # (B, ..., C) → (B, -1)
                vec = flat.reshape(b, -1).float()
            buffers[name].append(vec)
            return None

        return hook

    handles = [
        module.register_forward_hook(make_hook(name))
        for _, name, module in ffn_modules
    ]
    try:
        pairs = list(zip(indices, [batches[i] for i in indices]))
        for chunk in screen._chunks(pairs, microbatch):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            live_indices[:] = chunk_idx
            for name in buffers:
                buffers[name].clear()
            request = screen._make_request(adapter, chunk_obs, chunk_idx, 0)
            reset_step_counters(adapter.engine.entry.model)
            with torch.inference_mode():
                raw = adapter.engine.step(request)
            if not torch.is_tensor(raw):
                raise RuntimeError(f"engine returned {type(raw)}")
            for local, sample_index in enumerate(chunk_idx):
                actions[sample_index] = raw[local].detach().float().cpu()
            for name, parts in buffers.items():
                if len(parts) != 1:
                    # LLM FFN runs once per step (prefix); DiT may fire many times —
                    # we only hook LLM down_proj, so expect a single fire.
                    raise RuntimeError(
                        f"{name} fired {len(parts)} times in one forward; expected 1."
                    )
                stacked = parts[0]
                if int(stacked.shape[0]) != len(chunk_idx):
                    raise RuntimeError(
                        f"{name} batch {int(stacked.shape[0])} != {len(chunk_idx)}."
                    )
                for local, sample_index in enumerate(chunk_idx):
                    ffn[name][sample_index] = stacked[local].detach().cpu()
            print(f"[capture] samples={chunk_idx[0]}..{chunk_idx[-1]}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return actions, ffn


def _mean(xs: list[float]) -> float:
    if not xs:
        raise ValueError("empty mean")
    return sum(xs) / len(xs)


def _rtn_nvfp4_weight(weight: torch.Tensor, *, group_size: int = 16) -> torch.Tensor:
    if int(weight.shape[1]) % group_size != 0:
        raise ValueError(
            f"NVFP4 group {group_size} does not divide in_features={int(weight.shape[1])}."
        )
    q = nvfp4_quantize(weight, group_size=group_size)
    restored = nvfp4_dequantize(
        q.qweight, q.weight_scale, q.weight_scale_2, group_size=group_size
    )
    return restored.to(dtype=weight.dtype)


def _apply_online_rtn_nvfp4(
    model: torch.nn.Module,
    *,
    scope: str,
    num_samples: int,
    group_size: int = 16,
) -> tuple[list[str], list]:
    """RTN-quantize weights in-place + dynamic NVFP4 act hooks. Returns (names, handles)."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    cfg = QVLAConfig.pi05_default()
    targets = [
        (name, module)
        for name, sc, module in list_target_modules(model, cfg)
        if sc == scope or scope == "all"
    ]
    if not targets:
        raise RuntimeError(f"no target modules for scope={scope!r}.")
    for name, module in targets:
        if not hasattr(module, "weight"):
            raise RuntimeError(f"{name} has no .weight")
        with torch.no_grad():
            module.weight.copy_(_rtn_nvfp4_weight(module.weight, group_size=group_size))

    def make_hook(name: str, width: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            x = inputs[0]
            if int(x.shape[-1]) != width:
                raise RuntimeError(
                    f"{name} last dim {int(x.shape[-1])} != in_features={width}."
                )
            q = nvfp4_quantize_activation(
                x, group_size=group_size, num_samples=num_samples
            )
            return (q.to(dtype=x.dtype),) + tuple(inputs[1:])

        return hook

    handles = []
    for name, module in targets:
        width = int(module.weight.shape[1])
        handles.append(module.register_forward_pre_hook(make_hook(name, width)))
    return [name for name, _ in targets], handles


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=("pack", "rtn"),
        default="pack",
        help="pack=load GPTQ/etc pack; rtn=online RTN NVFP4 W4A4 (no GPTQ).",
    )
    p.add_argument(
        "--pack",
        type=Path,
        default=None,
        help="Required for --mode pack.",
    )
    p.add_argument(
        "--rtn-scope",
        choices=("llm", "dit", "all"),
        default="llm",
        help="Which linears to RTN under --mode rtn (FlashRT encoder ≈ llm).",
    )
    p.add_argument("--num-samples", type=int, default=16)
    p.add_argument("--sample-start", type=int, default=0)
    p.add_argument(
        "--microbatch-size",
        type=int,
        default=1,
        help="Must equal NVFP4 num_samples (engine live batch). Default 1.",
    )
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_TOOLS / "img" / "nvfp4_fp_cosine",
    )
    args = p.parse_args(argv)
    if args.num_samples < 1:
        p.error("--num-samples must be >= 1")
    if args.mode == "pack" and args.pack is None:
        p.error("--pack is required when --mode pack")

    adapter = get_adapter(
        "pi05",
        checkpoint_path=args.checkpoint,
        calibration_source="file",
        calibration_data_path=args.calibration_data,
    )
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1, mode="reproducible"
    )

    end = args.sample_start + args.num_samples
    batches = list(adapter.iter_calibration_batches(end))
    if end > len(batches):
        p.error(f"need samples [{args.sample_start}, {end}), have {len(batches)}")
    indices = list(range(args.sample_start, end))

    ffn_fp = _list_llm_ffn(model)
    print(
        f"checkpoint={args.checkpoint}\nmode={args.mode} pack={args.pack}\n"
        f"samples={indices[0]}..{indices[-1]} llm_ffn_layers={len(ffn_fp)}",
        flush=True,
    )

    print("[fp] capturing …", flush=True)
    act_fp, ffn_out_fp = _capture_pass(
        adapter, batches, indices, ffn_fp, microbatch=args.microbatch_size
    )

    # Identity: second FP pass on first microbatch to confirm stability.
    id_n = min(len(indices), args.microbatch_size)
    act_id, ffn_id = _capture_pass(
        adapter, batches, indices[:id_n], ffn_fp, microbatch=args.microbatch_size
    )
    id_action = _mean([_cosine(act_fp[i], act_id[i]) for i in indices[:id_n]])
    id_ffn = _mean(
        [
            _cosine(ffn_out_fp[name][i], ffn_id[name][i])
            for _, name, _ in ffn_fp
            for i in indices[:id_n]
        ]
    )
    print(f"[identity] action_cos={id_action:.6f} ffn_cos={id_ffn:.6f}", flush=True)
    if id_action < 0.999 or id_ffn < 0.999:
        print("WARNING: FP repeat is unstable; cos numbers may be noisy.", flush=True)

    device = next(model.parameters()).device
    warmup_fp4_cuda_tensors(device)
    act_handles: list = []
    if args.mode == "pack":
        pack = Pack.load(args.pack, map_location="cpu")
        replaced = enable_quantization(
            model,
            pack,
            nvfp_activation_num_samples=int(adapter.cfg.max_batch_size),
        )
        print(f"[quant] pack replaced {len(replaced)} layers", flush=True)
    else:
        replaced, act_handles = _apply_online_rtn_nvfp4(
            model,
            scope=args.rtn_scope,
            num_samples=int(args.microbatch_size),
        )
        print(
            f"[quant] online RTN NVFP4 scope={args.rtn_scope} "
            f"layers={len(replaced)}",
            flush=True,
        )

    ffn_q = _list_llm_ffn(model)
    print("[quant] capturing …", flush=True)
    try:
        act_q, ffn_out_q = _capture_pass(
            adapter, batches, indices, ffn_q, microbatch=args.microbatch_size
        )
    finally:
        for handle in act_handles:
            handle.remove()

    action_cos = [_cosine(act_fp[i], act_q[i]) for i in indices]
    per_layer: list[tuple[str, float]] = []
    layer_rows: list[dict] = []
    for layer_idx, name, _ in ffn_fp:
        vals = [_cosine(ffn_out_fp[name][i], ffn_out_q[name][i]) for i in indices]
        mean_v = _mean(vals)
        per_layer.append((name, mean_v))
        for sample_index, v in zip(indices, vals):
            layer_rows.append(
                {
                    "sample": sample_index,
                    "layer": layer_idx,
                    "name": name,
                    "ffn_cos": v,
                }
            )

    ffn_mean = _mean([v for _, v in per_layer])
    ffn_min_name, ffn_min = min(per_layer, key=lambda x: x[1])
    ffn_max_name, ffn_max = max(per_layer, key=lambda x: x[1])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "metric",
                "mean",
                "min",
                "max",
                "identity_mean",
                "num_samples",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "metric": "action_cos",
                "mean": _mean(action_cos),
                "min": min(action_cos),
                "max": max(action_cos),
                "identity_mean": id_action,
                "num_samples": len(indices),
            }
        )
        writer.writerow(
            {
                "metric": "encoder_ffn_cos",
                "mean": ffn_mean,
                "min": ffn_min,
                "max": ffn_max,
                "identity_mean": id_ffn,
                "num_samples": len(indices),
            }
        )
    layers_path = args.output_dir / "ffn_per_layer.csv"
    with layers_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("layer", "name", "mean_cos"))
        writer.writeheader()
        for (layer_idx, name, _), (_, mean_v) in zip(ffn_fp, per_layer):
            writer.writerow({"layer": layer_idx, "name": name, "mean_cos": mean_v})
    samples_path = args.output_dir / "ffn_per_sample_layer.csv"
    with samples_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("sample", "layer", "name", "ffn_cos")
        )
        writer.writeheader()
        writer.writerows(layer_rows)

    print(f"\n=== NVFP4×NVFP4 ({args.mode}) vs FP ===")
    print(f"action_cos          mean={_mean(action_cos):.4f}  "
          f"min={min(action_cos):.4f}  max={max(action_cos):.4f}")
    print(f"encoder_ffn_cos     mean={ffn_mean:.4f}  "
          f"min={ffn_min:.4f} ({ffn_min_name})  max={ffn_max:.4f} ({ffn_max_name})")
    print(f"wrote {summary_path}")
    print(f"wrote {layers_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
