#!/usr/bin/env python
"""Count paper massive outliers in the pi0.5 LLM hidden states.

A value is massive when ``|x| > 100`` and ``|x| >= 1000 * median(|region|)``.
Image uses only image-token magnitudes. Language uses only real-language
tokens, including ``<bos>``. Pad is excluded from both. Language token 0 is
the first language token, so positions line up across samples.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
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

ABS_MIN = 100.0
MEDIAN_RATIO = 1000.0


class RegionCount:
    def __init__(self) -> None:
        self.values = 0
        self.tokens = 0
        self.samples = 0
        self.max_abs = 0.0
        self.max_ratio = 0.0
        self.median_min = float("inf")
        self.median_max = 0.0
        self.channel_samples: Counter[int] = Counter()
        self.token_samples: Counter[int] = Counter()
        self.pair_samples: Counter[tuple[int, int]] = Counter()

    def add(self, block: torch.Tensor) -> None:
        mag = block.abs()
        median = float(mag.median().item())
        if median <= 0.0:
            raise RuntimeError(f"region median is {median}.")
        self.median_min = min(self.median_min, median)
        self.median_max = max(self.median_max, median)
        sample_max = float(mag.amax().item())
        self.max_abs = max(self.max_abs, sample_max)
        self.max_ratio = max(self.max_ratio, sample_max / median)
        massive = (mag > ABS_MIN) & (mag >= MEDIAN_RATIO * median)
        n_values = int(massive.sum().item())
        self.values += n_values
        if n_values == 0:
            return
        token_idx, channel_idx = massive.nonzero(as_tuple=True)
        tokens = token_idx.unique()
        channels = channel_idx.unique()
        pairs = torch.stack((token_idx, channel_idx), dim=1).unique(dim=0)
        self.tokens += int(tokens.numel())
        self.samples += 1
        for token in tokens.tolist():
            self.token_samples[int(token)] += 1
        for channel in channels.tolist():
            self.channel_samples[int(channel)] += 1
        for token, channel in pairs.tolist():
            self.pair_samples[(int(token), int(channel))] += 1


def _mode(counter: Counter) -> tuple[object, int]:
    if not counter:
        return "", 0
    key, count = counter.most_common(1)[0]
    return key, int(count)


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
    layers = list(model.paligemma_lm.layers)
    if not layers:
        raise RuntimeError("paligemma_lm.layers is empty.")
    hidden = int(layers[0].mlp.down_proj.weight.shape[0])
    image_counts = [RegionCount() for _ in layers]
    lang_counts = [RegionCount() for _ in layers]
    seen = [0 for _ in layers]
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]

    def make_hook(index: int):
        def hook(_module, _inputs, output):
            if not torch.is_tensor(output):
                raise RuntimeError(f"layer {index} output is not a tensor.")
            lang_lens = live_lang[0]
            n_ps = live_n_ps[0]
            actual_b = len(lang_lens)
            if actual_b < 1 or n_ps < n_img:
                raise RuntimeError(
                    f"layer {index} ran without a token layout."
                )
            hidden_states = output.detach().to(dtype=torch.float32)
            if hidden_states.shape[-1] != hidden:
                raise RuntimeError(
                    f"layer {index} hidden {hidden_states.shape[-1]} != {hidden}."
                )
            rows = int(hidden_states.numel() // hidden)
            if rows % n_ps != 0:
                raise RuntimeError(
                    f"layer {index} rows={rows} not divisible by n_ps={n_ps}."
                )
            batch = hidden_states.reshape(rows // n_ps, n_ps, hidden)
            if int(batch.shape[0]) < actual_b:
                raise RuntimeError(
                    f"layer {index} batch {int(batch.shape[0])} < {actual_b}."
                )
            batch = batch[:actual_b]
            for sample, lang_len in enumerate(lang_lens):
                if lang_len < 1 or n_img + lang_len > n_ps:
                    raise RuntimeError(
                        f"lang_len={lang_len} incompatible with "
                        f"n_img={n_img}, n_ps={n_ps}."
                    )
                image_counts[index].add(batch[sample, :n_img])
                lang_counts[index].add(batch[sample, n_img : n_img + lang_len])
            seen[index] += actual_b
            return None

        return hook

    handles = [
        layer.register_forward_hook(make_hook(index))
        for index, layer in enumerate(layers)
    ]
    install_per_sample_calibration_noise(
        adapter, build_seed=0, noise_ensemble_k=1
    )
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"expected {args.num_samples} batches, got {len(batches)}."
        )
    print(
        f"layers={len(layers)} hidden={hidden} samples={len(batches)} n_img={n_img}",
        flush=True,
    )
    try:
        for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            print(
                f"[hidden] samples={indices[0]}..{indices[-1]}",
                flush=True,
            )
            request = rmse_tool._make_request(
                adapter, observations, indices, noise_index=0
            )
            lang_lens = [int(v) for v in request.lang_lens.tolist()]
            live_lang[0] = lang_lens
            live_n_ps[0] = int(sched._bucket_n_per_sample(max(lang_lens)))
            _ = rmse_tool._run_engine(adapter, request, lambda _step: None)
    finally:
        for handle in handles:
            handle.remove()

    if any(n != args.num_samples for n in seen):
        raise RuntimeError(
            "each LLM layer must run once per sample, got " + str(seen)
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "massive_outlier_by_layer.csv"
    fields = [
        "layer",
        "region",
        "values",
        "tokens",
        "samples",
        "channels",
        "max_abs",
        "max_over_median",
        "median_min",
        "median_max",
        "modal_channel",
        "modal_channel_samples",
        "modal_token",
        "modal_token_samples",
        "modal_pair_token",
        "modal_pair_channel",
        "modal_pair_samples",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, (image, language) in enumerate(zip(image_counts, lang_counts)):
            for region, acc in (("image", image), ("language", language)):
                channel, channel_n = _mode(acc.channel_samples)
                token, token_n = _mode(acc.token_samples)
                pair, pair_n = _mode(acc.pair_samples)
                if pair == "":
                    pair_token, pair_channel = "", ""
                else:
                    pair_token, pair_channel = pair
                writer.writerow(
                    {
                        "layer": index,
                        "region": region,
                        "values": acc.values,
                        "tokens": acc.tokens,
                        "samples": acc.samples,
                        "channels": len(acc.channel_samples),
                        "max_abs": acc.max_abs,
                        "max_over_median": acc.max_ratio,
                        "median_min": acc.median_min,
                        "median_max": acc.median_max,
                        "modal_channel": channel,
                        "modal_channel_samples": channel_n,
                        "modal_token": token,
                        "modal_token_samples": token_n,
                        "modal_pair_token": pair_token,
                        "modal_pair_channel": pair_channel,
                        "modal_pair_samples": pair_n,
                    }
                )
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
