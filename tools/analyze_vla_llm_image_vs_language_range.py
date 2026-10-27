#!/usr/bin/env python
"""Compare image vs language activation ranges in the pi0.5 LLM.

Pad is excluded. Language is the real text, including the first token.
A second language range drops that first token. Range is the max of |x|.
"""

from __future__ import annotations

import argparse
import csv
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

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    args = parser.parse_args()

    adapter = clipfit._adapter_from_args(args, max_batch_size=args.microbatch_size)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    sched = adapter.engine.entry.scheduler
    n_img = int(sched.image_token_count)
    linears = _linears(model)
    amax = {}
    for index, kind, module in linears:
        width = int(module.weight.shape[1])
        amax[(index, kind)] = {
            "image": torch.zeros(width),
            "language": torch.zeros(width),
            "language_after_first": torch.zeros(width),
        }
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]

    def make_hook(index: int, kind: str, width: int):
        def hook(_module, inputs):
            lang_lens = live_lang[0]
            n_ps = live_n_ps[0]
            actual_b = len(lang_lens)
            act = inputs[0].detach()
            rows = int(act.numel() // width)
            if rows % n_ps != 0:
                raise RuntimeError(f"L{index} {kind} rows={rows} n_ps={n_ps}.")
            batch = act.reshape(rows // n_ps, n_ps, width)[:actual_b].abs().float()
            slot = amax[(index, kind)]
            for sample, lang_len in enumerate(lang_lens):
                if lang_len < 2 or n_img + lang_len > n_ps:
                    raise RuntimeError(
                        f"lang_len={lang_len} incompatible with n_img={n_img}, n_ps={n_ps}."
                    )
                image = batch[sample, :n_img].amax(dim=0).cpu()
                language = batch[sample, n_img : n_img + lang_len].amax(dim=0).cpu()
                rest = batch[sample, n_img + 1 : n_img + lang_len].amax(dim=0).cpu()
                torch.maximum(slot["image"], image, out=slot["image"])
                torch.maximum(slot["language"], language, out=slot["language"])
                torch.maximum(slot["language_after_first"], rest, out=slot["language_after_first"])
            return None

        return hook

    handles = []
    for index, kind, module in linears:
        width = int(module.weight.shape[1])
        handles.append(module.register_forward_pre_hook(make_hook(index, kind, width)))
    install_per_sample_calibration_noise(adapter, build_seed=0, noise_ensemble_k=1)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    print(f"samples={len(batches)} n_img={n_img}", flush=True)
    try:
        for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            print(f"[range] samples={indices[0]}..{indices[-1]}", flush=True)
            request = rmse_tool._make_request(adapter, observations, indices, 0)
            lang_lens = [int(v) for v in request.lang_lens.tolist()]
            live_lang[0] = lang_lens
            live_n_ps[0] = int(sched._bucket_n_per_sample(max(lang_lens)))
            _ = rmse_tool._run_engine(adapter, request, lambda _step: None)
    finally:
        for handle in handles:
            handle.remove()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "range_by_layer.csv"
    fields = [
        "layer",
        "kind",
        "image_max",
        "language_max",
        "language_after_first_max",
        "image_over_language",
        "channels_image_larger",
        "channels",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index in range(18):
            for kind in KINDS:
                slot = amax[(index, kind)]
                image = slot["image"]
                language = slot["language"]
                rest = slot["language_after_first"]
                image_max = float(image.max())
                language_max = float(language.max())
                writer.writerow(
                    {
                        "layer": index,
                        "kind": kind,
                        "image_max": image_max,
                        "language_max": language_max,
                        "language_after_first_max": float(rest.max()),
                        "image_over_language": image_max / max(language_max, 1e-12),
                        "channels_image_larger": int((image > language).sum()),
                        "channels": int(image.numel()),
                    }
                )
                print(
                    f"L{index:02d} {kind:12} image={image_max:.4g} "
                    f"lang={language_max:.4g} lang_rest={float(rest.max()):.4g} "
                    f"ch {int((image > language).sum())}/{int(image.numel())}",
                    flush=True,
                )
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
