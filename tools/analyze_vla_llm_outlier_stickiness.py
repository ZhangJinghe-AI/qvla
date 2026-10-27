#!/usr/bin/env python
"""Verify massive-outlier stickiness on pi0.5 LLM (vs Llama/paper claims).

Checks two claims on calibration samples:

1. Attn / MLP residual-stream sites (RMSNorm before & after) have large
   outliers whose *token* and *channel* are sticky across samples & layers.
2. ``o_proj`` / ``down_proj`` inputs do *not* have sticky channels.

Sites hooked per layer::

  attn_pre   input to input RMSNorm          (residual coords)
  attn_post  input to qkv_proj               (same coords, post-norm)
  mlp_pre    input to post-attn / pre-ff RMSNorm
  mlp_post   input to gate_up_proj
  o          input to o_proj                 (attn-out space)
  down       input to down_proj              (MLP intermediate)

Language tokens only (pad dropped). Token index 0 = first language token.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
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
SITES = ("attn_pre", "attn_post", "mlp_pre", "mlp_post", "o", "down")


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _topk_ids(vec: np.ndarray, k: int) -> list[int]:
    k = min(k, int(vec.size))
    return [int(i) for i in np.argsort(-np.abs(vec))[:k]]


def _resolve_norms(layer):
    """Return (attn_norm, mlp_norm) modules with HF or phyai names."""
    attn = getattr(layer, "input_layernorm", None) or getattr(layer, "input_norm", None)
    mlp = (
        getattr(layer, "post_attention_layernorm", None)
        or getattr(layer, "pre_ff_norm", None)
    )
    if attn is None or mlp is None:
        raise RuntimeError(
            "layer missing attn/mlp RMSNorm "
            f"(attrs={ [n for n in dir(layer) if 'norm' in n.lower()] })"
        )
    return attn, mlp


def _site_modules(layer):
    attn_norm, mlp_norm = _resolve_norms(layer)
    return {
        "attn_pre": attn_norm,
        "attn_post": layer.qkv_proj,
        "mlp_pre": mlp_norm,
        "mlp_post": layer.mlp.gate_up_proj,
        "o": layer.o_proj,
        "down": layer.mlp.down_proj,
    }


def _mean_pairs(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=8)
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
    n_layers = len(layers)
    if n_layers < 1:
        raise RuntimeError("paligemma_lm.layers is empty.")

    # Probe widths once. Linear: weight [out, in]; RMSNorm: weight [hidden].
    hidden = int(layers[0].mlp.down_proj.weight.shape[0])
    widths = {}
    for site, module in _site_modules(layers[0]).items():
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            widths[site] = hidden
        else:
            widths[site] = int(weight.shape[1])
    print(f"n_layers={n_layers} hidden={hidden} n_img={n_img} widths={widths}", flush=True)

    # store[site][layer][sample] = (token0_vec, massive_pairs, max_abs, median)
    store: dict[str, list[list[dict]]] = {
        site: [[] for _ in range(n_layers)] for site in SITES
    }
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]
    seen = [0 for _ in range(n_layers)]

    def make_hook(site: str, layer_idx: int, width: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"L{layer_idx} {site}: missing activation.")
            lang_lens = live_lang[0]
            n_ps = live_n_ps[0]
            actual_b = len(lang_lens)
            act = inputs[0].detach().to(dtype=torch.float32)
            if int(act.shape[-1]) != width:
                raise RuntimeError(
                    f"L{layer_idx} {site}: width {int(act.shape[-1])} != {width}."
                )
            rows = int(act.numel() // width)
            if n_ps < 1 or rows % n_ps != 0:
                raise RuntimeError(
                    f"L{layer_idx} {site}: rows={rows} n_ps={n_ps}."
                )
            batch = act.reshape(rows // n_ps, n_ps, width)[:actual_b]
            for sample, lang_len in enumerate(lang_lens):
                if lang_len < 1 or n_img + lang_len > n_ps:
                    raise RuntimeError(
                        f"lang_len={lang_len} vs n_img={n_img} n_ps={n_ps}."
                    )
                block = batch[sample, n_img : n_img + lang_len]  # [T_lang, C]
                mag = block.abs()
                median = float(mag.median().item())
                max_abs = float(mag.amax().item())
                massive = (mag > ABS_MIN) & (mag >= MEDIAN_RATIO * median)
                pairs = [
                    (int(t), int(c))
                    for t, c in massive.nonzero(as_tuple=False).tolist()
                ]
                token0 = block[0].cpu().numpy()
                store[site][layer_idx].append(
                    {
                        "token0": token0,
                        "pairs": pairs,
                        "max_abs": max_abs,
                        "median": median,
                        "n_massive": len(pairs),
                        "lang_len": int(lang_len),
                    }
                )
            if site == "attn_post":
                seen[layer_idx] += actual_b
            return None

        return hook

    handles = []
    for layer_idx, layer in enumerate(layers):
        for site, module in _site_modules(layer).items():
            handles.append(
                module.register_forward_pre_hook(
                    make_hook(site, layer_idx, widths[site])
                )
            )

    install_per_sample_calibration_noise(adapter, build_seed=0, noise_ensemble_k=1)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"expected {args.num_samples} batches, got {len(batches)}."
        )
    print(f"samples={len(batches)} top_k={args.top_k}", flush=True)
    try:
        for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            print(f"samples={indices[0]}..{indices[-1]}", flush=True)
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
        raise RuntimeError("attn_post hook count mismatch: " + str(seen))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    top_k = int(args.top_k)
    n_samples = args.num_samples

    # ---- per-layer summary CSV ----
    rows_out = []
    summary = {}
    for site in SITES:
        site_sum = {
            "across_sample_jaccard_mean": [],
            "across_layer_adj_jaccard_mean": [],
            "token0_shared_top1_frac": [],
            "massive_samples_frac": [],
            "modal_pair_frac": [],
        }
        for layer_idx in range(n_layers):
            entries = store[site][layer_idx]
            if len(entries) != n_samples:
                raise RuntimeError(
                    f"{site} L{layer_idx}: {len(entries)} != {n_samples}."
                )
            top_sets = [set(_topk_ids(e["token0"], top_k)) for e in entries]
            top1 = [_topk_ids(e["token0"], 1)[0] for e in entries]
            # across-sample Jaccard on token0 top-k
            sample_jac = [
                _jaccard(top_sets[i], top_sets[j])
                for i in range(n_samples)
                for j in range(i + 1, n_samples)
            ]
            # shared top1 channel fraction
            top1_mode, top1_n = Counter(top1).most_common(1)[0]
            # massive stickiness
            massive_n = sum(1 for e in entries if e["n_massive"] > 0)
            pair_counter: Counter[tuple[int, int]] = Counter()
            tok_counter: Counter[int] = Counter()
            ch_counter: Counter[int] = Counter()
            for e in entries:
                seen_pairs = set(e["pairs"])
                for t, c in seen_pairs:
                    pair_counter[(t, c)] += 1
                    tok_counter[t] += 1
                    ch_counter[c] += 1
            if pair_counter:
                (mt, mc), pair_n = pair_counter.most_common(1)[0]
            else:
                mt, mc, pair_n = "", "", 0
            modal_tok, modal_tok_n = (
                tok_counter.most_common(1)[0] if tok_counter else ("", 0)
            )
            modal_ch, modal_ch_n = (
                ch_counter.most_common(1)[0] if ch_counter else ("", 0)
            )
            max_abs_mean = float(np.mean([e["max_abs"] for e in entries]))
            med_mean = float(np.mean([e["median"] for e in entries]))
            row = {
                "site": site,
                "layer": layer_idx,
                "max_abs_mean": max_abs_mean,
                "median_mean": med_mean,
                "max_over_median_mean": max_abs_mean / med_mean if med_mean else 0.0,
                "across_sample_jaccard": _mean_pairs(sample_jac),
                "token0_top1_mode": top1_mode,
                "token0_top1_frac": top1_n / n_samples,
                "massive_samples": massive_n,
                "massive_samples_frac": massive_n / n_samples,
                "modal_token": modal_tok,
                "modal_token_frac": (modal_tok_n / n_samples) if modal_tok_n else 0.0,
                "modal_channel": modal_ch,
                "modal_channel_frac": (modal_ch_n / n_samples) if modal_ch_n else 0.0,
                "modal_pair_token": mt,
                "modal_pair_channel": mc,
                "modal_pair_frac": pair_n / n_samples,
                "token0_top8_union": len(set().union(*top_sets)) if top_sets else 0,
            }
            rows_out.append(row)
            site_sum["across_sample_jaccard_mean"].append(row["across_sample_jaccard"])
            site_sum["token0_shared_top1_frac"].append(row["token0_top1_frac"])
            site_sum["massive_samples_frac"].append(row["massive_samples_frac"])
            site_sum["modal_pair_frac"].append(row["modal_pair_frac"])

        # across-layer adjacent Jaccard (mean over samples)
        adj = []
        for sample_i in range(n_samples):
            sets = [
                set(_topk_ids(store[site][L][sample_i]["token0"], top_k))
                for L in range(n_layers)
            ]
            adj.extend(_jaccard(sets[L], sets[L + 1]) for L in range(n_layers - 1))
        site_sum["across_layer_adj_jaccard_mean"] = [_mean_pairs(adj)]
        summary[site] = {
            "across_sample_jaccard_mean": float(
                np.mean(site_sum["across_sample_jaccard_mean"])
            ),
            "across_layer_adj_jaccard_mean": float(
                np.mean(site_sum["across_layer_adj_jaccard_mean"])
            ),
            "token0_shared_top1_frac_mean": float(
                np.mean(site_sum["token0_shared_top1_frac"])
            ),
            "massive_samples_frac_mean": float(
                np.mean(site_sum["massive_samples_frac"])
            ),
            "modal_pair_frac_mean": float(np.mean(site_sum["modal_pair_frac"])),
            "width": widths[site],
        }

    csv_path = out / "stickiness_by_layer.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {csv_path}", flush=True)

    summary_path = out / "stickiness_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)

    # Human-readable verdict table
    print("\n===== SITE STICKINESS SUMMARY (language tokens) =====", flush=True)
    print(
        f"{'site':10s} {'width':>6s} {'sampJac':>8s} {'layAdjJac':>9s} "
        f"{'top1frac':>8s} {'massFrac':>8s} {'pairFrac':>8s}",
        flush=True,
    )
    for site in SITES:
        s = summary[site]
        print(
            f"{site:10s} {s['width']:6d} "
            f"{s['across_sample_jaccard_mean']:8.3f} "
            f"{s['across_layer_adj_jaccard_mean']:9.3f} "
            f"{s['token0_shared_top1_frac_mean']:8.3f} "
            f"{s['massive_samples_frac_mean']:8.3f} "
            f"{s['modal_pair_frac_mean']:8.3f}",
            flush=True,
        )
    print(
        "\nClaim check:\n"
        "  residual-stream (attn_*/mlp_*): high sampJac / layAdjJac / top1frac\n"
        "  o / down: low sampJac / layAdjJac / top1frac (not sticky)\n",
        flush=True,
    )

    # Dump a few layer examples for residual vs o/down
    example_path = out / "token0_topk_examples.txt"
    with example_path.open("w", encoding="utf-8") as handle:
        for site in SITES:
            handle.write(f"\n===== {site} =====\n")
            for layer_idx in (0, 2, 7, 11, 17):
                if layer_idx >= n_layers:
                    continue
                handle.write(f"L{layer_idx:02d}\n")
                for sample_i in range(min(4, n_samples)):
                    vec = store[site][layer_idx][sample_i]["token0"]
                    tops = _topk_ids(vec, min(4, top_k))
                    shown = " ".join(f"{c}:{vec[c]:+.4g}" for c in tops)
                    handle.write(f"  s{sample_i} {shown}\n")
    print(f"wrote {example_path}", flush=True)


if __name__ == "__main__":
    main()
