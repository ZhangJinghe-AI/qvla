#!/usr/bin/env python
"""Diagnose why down_proj clip hurts PPL when BOS is supposedly protected.

Key isolation modes (after median/amax select + mean+k·std calib):

  orig              — no clip
  clip_all_tokens   — clamp every token on selected channels
  clip_non_bos      — clamp tokens 1..T-1 only; token 0 never touched
  clip_bos_only     — clamp token 0 only
  clip_non_bos_allch— like clip_non_bos but on ALL channels (no ratio select)

Also logs how much mass is actually changed (BOS vs non-BOS) on one eval window.

Examples::

  CUDA_VISIBLE_DEVICES=1 uv run python tools/eval_llama_down_clip_diagnose_ppl.py \\
    --text /tmp/wikitext-2-test.txt --calib-tokens 4096 --max-tokens 8192 \\
    --output-dir /tmp/down_clip_diagnose
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_llama_down_bos_clip_ppl import (
    ChannelWelford,
    lower_median_is_below,
)
from eval_llama_outlier_ppl import (
    DEFAULT_MODEL,
    DEFAULT_TEXT,
    build_testenc,
    evaluate_ppl,
    load_wikitext_rows,
)

MODES = (
    "orig",
    "clip_all_tokens",
    "clip_non_bos",
    "clip_bos_only",
    "clip_non_bos_allch",
)


def apply_clip_(
    hidden: torch.Tensor,
    thr: torch.Tensor,
    *,
    scope: str,
) -> None:
    """Clamp selected positions. scope in {all, non_bos, bos}."""
    t = thr.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1)
    if scope == "all":
        hidden.clamp_(-t, t)
        return
    # clone slice to avoid in-place issues on views
    if scope == "non_bos":
        if hidden.shape[1] < 2:
            return
        piece = hidden[:, 1:, :].clone()
        piece.clamp_(-t, t)
        hidden[:, 1:, :] = piece
        return
    if scope == "bos":
        piece = hidden[:, :1, :].clone()
        piece.clamp_(-t, t)
        hidden[:, :1, :] = piece
        return
    raise ValueError(scope)


@torch.no_grad()
def calibrate(model, input_ids, *, device, std_k, median_amax_ratio):
    n_layers = len(model.model.layers)
    stats = [ChannelWelford() for _ in range(n_layers)]
    act: dict[int, torch.Tensor] = {}

    def make_pre(i):
        def pre(_m, inputs):
            act[i] = inputs[0].detach()

        return pre

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(make_pre(i))
        for i, layer in enumerate(model.model.layers)
    ]
    n_win = int(input_ids.shape[0])
    for w in range(n_win):
        act.clear()
        print(f"[calib1] {w}/{n_win}", flush=True)
        model(input_ids=input_ids[w : w + 1].to(device), use_cache=False)
        for L in range(n_layers):
            h = act[L][0].float().cpu()
            stats[L].update(h, bos_row=h[0])

    ratio = float(median_amax_ratio)
    below = [torch.zeros_like(stats[L].amax, dtype=torch.int64) for L in range(n_layers)]
    for w in range(n_win):
        act.clear()
        print(f"[calib2] {w}/{n_win}", flush=True)
        model(input_ids=input_ids[w : w + 1].to(device), use_cache=False)
        for L in range(n_layers):
            h = act[L][0].float().cpu().abs()
            below[L] += (h < (ratio * stats[L].amax)[None, :]).sum(0).to(torch.int64)

    for h in handles:
        h.remove()

    layers = []
    for L in range(n_layers):
        base = stats[L].mean_std_thr(std_k)
        selected = lower_median_is_below(below[L], stats[L].n)
        inf = torch.full_like(base, float("inf"))
        thr_sel = torch.where(selected, base, inf)
        thr_all = base
        layers.append(
            {
                "base": base,
                "selected": selected,
                "thr_selected": thr_sel,
                "thr_allch": thr_all,
                "n_selected": int(selected.sum().item()),
                "bos_amax": stats[L].bos_amax,
            }
        )
        print(
            f"[calib] L{L:02d} n_selected={layers[-1]['n_selected']} "
            f"base_med={float(base.median()):.4g} bos_max={float(stats[L].bos_amax.max()):.4g}",
            flush=True,
        )
    return layers


@torch.no_grad()
def measure_clip_stats(model, input_ids, thr_by_layer, scope, device):
    """One window: how much |Δ| on BOS vs non-BOS under this clip."""
    n_layers = len(model.model.layers)
    before: dict[int, torch.Tensor] = {}
    after: dict[int, torch.Tensor] = {}

    def make_pre(i):
        def pre(_m, inputs):
            x = inputs[0]
            before[i] = x.detach().float().cpu().clone()
            apply_clip_(x, thr_by_layer[i], scope=scope)
            after[i] = x.detach().float().cpu().clone()

        return pre

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(make_pre(i))
        for i, layer in enumerate(model.model.layers)
    ]
    model(input_ids=input_ids[:1].to(device), use_cache=False)
    for h in handles:
        h.remove()

    bos_l1 = 0.0
    non_l1 = 0.0
    bos_n = 0
    non_n = 0
    bos_changed = 0
    non_changed = 0
    for L in range(n_layers):
        b, a = before[L][0], after[L][0]  # (T,C)
        d = (a - b).abs()
        bos_l1 += float(d[0].sum())
        bos_n += int(d[0].numel())
        bos_changed += int((d[0] > 0).sum())
        if d.shape[0] > 1:
            non_l1 += float(d[1:].sum())
            non_n += int(d[1:].numel())
            non_changed += int((d[1:] > 0).sum())
    return {
        "bos_l1": bos_l1,
        "non_bos_l1": non_l1,
        "bos_frac_changed": bos_changed / max(bos_n, 1),
        "non_bos_frac_changed": non_changed / max(non_n, 1),
        "bos_mean_abs_delta": bos_l1 / max(bos_n, 1),
        "non_bos_mean_abs_delta": non_l1 / max(non_n, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--text", type=Path, default=None)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--calib-tokens", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--std-k", type=float, default=3.0)
    p.add_argument("--median-amax-ratio", type=float, default=0.05)
    p.add_argument(
        "--modes",
        default="orig,clip_all_tokens,clip_non_bos,clip_bos_only,clip_non_bos_allch",
    )
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/down_clip_diagnose"))
    args = p.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"bad mode {m}; choose {MODES}")

    text_path = args.text if args.text is not None else (
        DEFAULT_TEXT if DEFAULT_TEXT.exists() else None
    )
    rows = load_wikitext_rows(text_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        model_max_length=args.seq_len,
        padding_side="right",
        add_eos_token=False,
        add_bos_token=False,
        use_fast=False,
    )
    eval_ids = build_testenc(tokenizer, rows, args.seq_len, args.max_tokens)
    calib_ids = build_testenc(
        tokenizer, rows, args.seq_len, args.calib_tokens if args.calib_tokens > 0 else args.max_tokens
    )
    print(
        f"calib_windows={calib_ids.shape[0]} eval_windows={eval_ids.shape[0]} "
        f"ratio={args.median_amax_ratio} modes={modes}",
        flush=True,
    )

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False

    layers = calibrate(
        model,
        calib_ids,
        device=device,
        std_k=args.std_k,
        median_amax_ratio=args.median_amax_ratio,
    )
    n_layers = len(layers)

    # hook state
    state = {"enable": False, "scope": "all"}
    thr_holder: list[torch.Tensor] = [layers[i]["thr_selected"] for i in range(n_layers)]

    def make_pre(i):
        def pre(_m, inputs):
            if not state["enable"]:
                return
            apply_clip_(inputs[0], thr_holder[i], scope=state["scope"])

        return pre

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(make_pre(i))
        for i, layer in enumerate(model.model.layers)
    ]

    mode_cfg = {
        "orig": (False, "all", "thr_selected"),
        "clip_all_tokens": (True, "all", "thr_selected"),
        "clip_non_bos": (True, "non_bos", "thr_selected"),
        "clip_bos_only": (True, "bos", "thr_selected"),
        "clip_non_bos_allch": (True, "non_bos", "thr_allch"),
    }

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    print(f"\n{'mode':22s} {'tokens':>8s} {'ppl':>10s}", flush=True)
    for mode in modes:
        enable, scope, thr_key = mode_cfg[mode]
        print(f"\n== {mode} ==", flush=True)
        state["enable"] = enable
        state["scope"] = scope
        for i in range(n_layers):
            thr_holder[i] = layers[i][thr_key]

        stats = None
        if enable:
            stats = measure_clip_stats(
                model, eval_ids, thr_holder, scope, device
            )
            print(
                f"  clip_stats bos_frac={stats['bos_frac_changed']:.4g} "
                f"non_bos_frac={stats['non_bos_frac_changed']:.4g} "
                f"bos_mean|Δ|={stats['bos_mean_abs_delta']:.4g} "
                f"non_bos_mean|Δ|={stats['non_bos_mean_abs_delta']:.4g}",
                flush=True,
            )

        ppl, tokens = evaluate_ppl(
            model, eval_ids, batch_size=args.batch_size, device=device
        )
        results[mode] = {"ppl": ppl, "tokens": tokens, "clip_stats": stats}
        print(f"{mode:22s} {tokens:8d} {ppl:10.4f}", flush=True)

    for h in handles:
        h.remove()

    summary = {
        "median_amax_ratio": args.median_amax_ratio,
        "std_k": args.std_k,
        "n_calib": int(calib_ids.shape[0]),
        "n_eval": int(eval_ids.shape[0]),
        "n_selected_by_layer": [L["n_selected"] for L in layers],
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}", flush=True)

    # quick verdict
    if "orig" in results and "clip_non_bos" in results and "clip_bos_only" in results:
        o = results["orig"]["ppl"]
        nb = results["clip_non_bos"]["ppl"]
        b = results["clip_bos_only"]["ppl"]
        print("\n=== verdict ===", flush=True)
        print(f"orig={o:.4f}  clip_non_bos={nb:.4f} (Δ={nb-o:+.4f})", flush=True)
        print(f"             clip_bos_only={b:.4f} (Δ={b-o:+.4f})", flush=True)
        if (nb - o) > 2 * max(b - o, 0.01):
            print(
                "→ PPL damage is dominated by clipping NON-BOS language tokens, "
                "not by touching BOS.",
                flush=True,
            )
        elif (b - o) > 2 * max(nb - o, 0.01):
            print("→ PPL damage is dominated by clipping BOS.", flush=True)
        else:
            print("→ Both BOS and non-BOS clips contribute.", flush=True)


if __name__ == "__main__":
    main()
