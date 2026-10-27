#!/usr/bin/env python
"""Count LLM image channels with median(|x|)/amax(|x|) < 0.05."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_pool_psm_clip_action_rmse as rmse_tool  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.core.clip import lower_median_is_below  # noqa: E402

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
RATIO = 0.05


def _linears(model):
    found = []
    for index, layer in enumerate(model.paligemma_lm.layers):
        modules = {
            "qkv_proj": layer.qkv_proj,
            "o_proj": layer.o_proj,
            "gate_up_proj": layer.mlp.gate_up_proj,
            "down_proj": layer.mlp.down_proj,
        }
        for kind, module in modules.items():
            found.append((index, kind, module))
    return found


def _run(adapter, batches, linears, n_img, sched, on_act, label: str) -> None:
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]
    widths = {
        (index, kind): int(module.weight.shape[1]) for index, kind, module in linears
    }

    def make_hook(index: int, kind: str):
        width = widths[(index, kind)]

        def hook(_module, inputs):
            lang_lens = live_lang[0]
            n_ps = live_n_ps[0]
            actual_b = len(lang_lens)
            act = inputs[0].detach()
            rows = int(act.numel() // width)
            if rows % n_ps != 0:
                raise RuntimeError(f"L{index} {kind} rows={rows} n_ps={n_ps}.")
            batch = act.reshape(rows // n_ps, n_ps, width)[:actual_b].abs().float()
            for sample, lang_len in enumerate(lang_lens):
                if lang_len < 1 or n_img + lang_len > n_ps:
                    raise RuntimeError(
                        f"lang_len={lang_len} incompatible with n_img={n_img}."
                    )
                on_act(index, kind, batch[sample, :n_img])
            return None

        return hook

    handles = [
        module.register_forward_pre_hook(make_hook(index, kind))
        for index, kind, module in linears
    ]
    try:
        for chunk in rmse_tool._chunks(list(enumerate(batches)), 4):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            print(f"[{label}] samples={indices[0]}..{indices[-1]}", flush=True)
            request = rmse_tool._make_request(adapter, observations, indices, 0)
            lang_lens = [int(v) for v in request.lang_lens.tolist()]
            live_lang[0] = lang_lens
            live_n_ps[0] = int(sched._bucket_n_per_sample(max(lang_lens)))
            _ = rmse_tool._run_engine(adapter, request, lambda _step: None)
    finally:
        for handle in handles:
            handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--microbatch-size", type=int, default=4)
    args = parser.parse_args()

    adapter = clipfit._adapter_from_args(args, max_batch_size=4)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    sched = adapter.engine.entry.scheduler
    n_img = int(sched.image_token_count)
    linears = _linears(model)
    amax = {
        (index, kind): torch.zeros(int(module.weight.shape[1]))
        for index, kind, module in linears
    }
    counts = {key: 0 for key in amax}

    def on_amax(index, kind, image):
        key = (index, kind)
        torch.maximum(amax[key], image.amax(dim=0).cpu(), out=amax[key])
        counts[key] += int(image.shape[0])

    install_per_sample_calibration_noise(adapter, build_seed=0, noise_ensemble_k=1)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    print(f"pass 1 amax samples={len(batches)} n_img={n_img}", flush=True)
    _run(adapter, batches, linears, n_img, sched, on_amax, "amax")

    below = {key: torch.zeros_like(value, dtype=torch.int64) for key, value in amax.items()}

    def on_count(index, kind, image):
        key = (index, kind)
        thr = (RATIO * amax[key]).to(device=image.device)
        below[key] += (image < thr).sum(dim=0).to(dtype=torch.int64).cpu()

    print("pass 2 median count", flush=True)
    _run(adapter, batches, linears, n_img, sched, on_count, "median")

    total_selected = 0
    total_channels = 0
    by_kind = {kind: [0, 0] for kind in KINDS}
    print("layer kind selected/channels", flush=True)
    for index in range(18):
        for kind in KINDS:
            key = (index, kind)
            n = counts[key]
            if n < 2:
                raise RuntimeError(f"L{index} {kind} has n={n}.")
            selected = lower_median_is_below(below[key], n)
            n_sel = int(selected.sum().item())
            n_ch = int(selected.numel())
            total_selected += n_sel
            total_channels += n_ch
            by_kind[kind][0] += n_sel
            by_kind[kind][1] += n_ch
            print(f"L{index:02d} {kind:12} {n_sel}/{n_ch}", flush=True)
    print(f"TOTAL {total_selected}/{total_channels}", flush=True)
    for kind, (n_sel, n_ch) in by_kind.items():
        print(f"{kind} {n_sel}/{n_ch} ({n_sel / n_ch:.4f})", flush=True)


if __name__ == "__main__":
    main()
