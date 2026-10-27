#!/usr/bin/env python
"""Clip down_proj inputs with median/amax channel select + optional BOS floor.

Pipeline (matches qvla ``act_outlier_median_amax_ratio`` spirit)
----------------------------------------------------------------
1. Calibrate on WikiText windows for each layer's ``down_proj`` input:
   per-channel ``mean``, ``std`` (on |x|), ``amax``, ``bos_amax``.
2. Select channels that look sparse-tailed (qvla rule)::

     select if lower_median(|x|) < ratio * amax(|x|)
     (default ratio=0.05  ⇔  median/amax < 0.05)

3. Candidate tip clip: ``base = mean + k·std`` (default k=3).
4. Modes:

   * ``orig``                 — no clip
   * ``clip_all``             — every channel uses ``base`` (harsh baseline)
   * ``clip_all_bos_floor``   — every channel ``max(base, bos_amax)``
   * ``clip_ratio``           — selected → ``base``; unselected → no clip
   * ``clip_ratio_bos_floor`` — selected → ``max(base, bos_amax)``; else no clip
   * ``method``               — selected → ``base``, but writeback-protected
                                channels use ``max(base, bos_amax)``;
                                unselected → no clip

5. Eval: ``x = clamp(x, -thr, thr)`` on ``down_proj`` input (``thr=inf`` = no-op).

Examples (from ``qvla/``)::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/eval_llama_down_bos_clip_ppl.py \\
    --text /tmp/wikitext-2-test.txt \\
    --calib-tokens 4096 --max-tokens 8192 \\
    --median-amax-ratio 0.05 \\
    --modes orig,clip_all,clip_ratio,clip_ratio_bos_floor,method \\
    --output-dir /tmp/down_bos_clip_ppl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_llama_outlier_ppl import (
    DEFAULT_MODEL,
    DEFAULT_TEXT,
    build_testenc,
    evaluate_ppl,
    load_wikitext_rows,
)

ABS_MIN = 100.0
MEDIAN_RATIO = 1000.0
MODES = (
    "orig",
    "clip_all",
    "clip_all_bos_floor",
    "clip_ratio",
    "clip_ratio_bos_floor",
    "method",
)


def lower_median_is_below(below_count: torch.Tensor, n: int) -> torch.Tensor:
    """Match torch.median's lower median being strictly below a threshold."""
    count = int(n)
    return below_count >= (count + 1) // 2


class ChannelWelford:
    """Online mean / M2 / amax / bos_amax over |x| chunks."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: torch.Tensor | None = None
        self.m2: torch.Tensor | None = None
        self.amax: torch.Tensor | None = None
        self.bos_amax: torch.Tensor | None = None

    def update(self, values: torch.Tensor, *, bos_row: torch.Tensor) -> None:
        chunk = values.detach().float().abs()
        bos = bos_row.detach().float().abs()
        if chunk.ndim != 2 or bos.ndim != 1 or int(bos.shape[0]) != int(chunk.shape[1]):
            raise ValueError(
                f"bad shapes values={tuple(chunk.shape)} bos={tuple(bos.shape)}"
            )
        count = int(chunk.shape[0])
        mean = chunk.mean(dim=0)
        m2 = (chunk - mean).square().sum(dim=0)
        amax = chunk.amax(dim=0)
        if self.n == 0:
            self.n = count
            self.mean = mean
            self.m2 = m2
            self.amax = amax
            self.bos_amax = bos.clone()
            return
        assert self.mean is not None and self.m2 is not None
        assert self.amax is not None and self.bos_amax is not None
        delta = mean - self.mean
        new_n = self.n + count
        self.mean = self.mean + delta * (count / new_n)
        self.m2 = self.m2 + m2 + delta.square() * (self.n * count / new_n)
        torch.maximum(self.amax, amax, out=self.amax)
        torch.maximum(self.bos_amax, bos, out=self.bos_amax)
        self.n = new_n

    def mean_std_thr(self, std_k: float) -> torch.Tensor:
        if self.mean is None or self.m2 is None or self.n < 2:
            raise RuntimeError(f"need >=2 tokens for mean+std, got n={self.n}")
        std = (self.m2 / float(self.n)).clamp_min(0.0).sqrt()
        return self.mean + float(std_k) * std


def apply_channel_clip_(hidden: torch.Tensor, thr: torch.Tensor) -> None:
    """In-place clamp every token to ±thr[c]. ``inf`` thr → no-op for finite x."""
    t = thr.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1)
    hidden.clamp_(-t, t)


@torch.no_grad()
def calibrate_down(
    model,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
    sticky: list[int],
    std_k: float,
    median_amax_ratio: float,
    protect_rule: str,
    protect_topk: int,
    protect_quantile: float,
) -> dict:
    """Return per-layer thresholds / masks for all modes."""
    n_layers = len(model.model.layers)
    stats = [ChannelWelford() for _ in range(n_layers)]
    last_bos: dict[int, torch.Tensor] = {}
    bos_sum: list[torch.Tensor | None] = [None] * n_layers
    bos_count = 0
    act_cache: dict[int, torch.Tensor] = {}

    def make_pre(idx: int):
        def pre(_m, inputs):
            act_cache[idx] = inputs[0].detach()

        return pre

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(make_pre(i))
        for i, layer in enumerate(model.model.layers)
    ]

    n_win = int(input_ids.shape[0])
    # Pass 1: mean / std / amax / bos_amax
    for w in range(n_win):
        act_cache.clear()
        ids = input_ids[w : w + 1].to(device)
        print(f"[calib pass1] window {w}/{n_win}", flush=True)
        model(input_ids=ids, use_cache=False)
        bos_count += 1
        for L in range(n_layers):
            h = act_cache[L][0].float().cpu()
            stats[L].update(h, bos_row=h[0])
            last_bos[L] = h[0].abs()
            if bos_sum[L] is None:
                bos_sum[L] = h[0].abs().clone()
            else:
                bos_sum[L] = bos_sum[L] + h[0].abs()

    # Pass 2: count |x| < ratio * amax  → lower-median select (qvla)
    ratio = float(median_amax_ratio)
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"median_amax_ratio must be in (0,1), got {median_amax_ratio}")
    below = []
    thr_med = []
    for L in range(n_layers):
        assert stats[L].amax is not None
        t = ratio * stats[L].amax
        thr_med.append(t)
        below.append(torch.zeros_like(t, dtype=torch.int64))
    seen = 0
    for w in range(n_win):
        act_cache.clear()
        ids = input_ids[w : w + 1].to(device)
        print(f"[calib pass2 median/amax] window {w}/{n_win}", flush=True)
        model(input_ids=ids, use_cache=False)
        for L in range(n_layers):
            h = act_cache[L][0].float().cpu().abs()
            below[L] += (h < thr_med[L][None, :]).sum(dim=0).to(torch.int64)
            if L == 0:
                seen += int(h.shape[0])

    for h in handles:
        h.remove()

    W_sticky: list[torch.Tensor] = []
    for layer in model.model.layers:
        W = layer.mlp.down_proj.weight.detach().float().cpu()
        W_sticky.append(torch.stack([W[c].abs() for c in sticky], dim=0))

    out_layers = []
    for L in range(n_layers):
        st = stats[L]
        assert st.mean is not None and st.amax is not None
        assert st.bos_amax is not None and bos_sum[L] is not None
        if seen != st.n:
            raise RuntimeError(f"L{L}: median pass saw {seen} tokens, stats n={st.n}")

        base = st.mean_std_thr(std_k)
        bos_amax = st.bos_amax
        amax = st.amax
        bos_mean = bos_sum[L] / float(bos_count)

        selected = lower_median_is_below(below[L], st.n)  # median < ratio*amax
        score = (W_sticky[L] * bos_mean[None, :]).mean(dim=0)

        if protect_rule == "writeback":
            if protect_topk > 0:
                k = min(protect_topk, int(score.numel()))
                idx = torch.topk(score, k=k).indices
                protect = torch.zeros_like(score, dtype=torch.bool)
                protect[idx] = True
            else:
                thr_s = torch.quantile(score, float(protect_quantile))
                protect = score >= thr_s
        elif protect_rule == "massive":
            med = float(last_bos[L].median().item()) + 1e-12
            protect = (bos_amax > ABS_MIN) & (bos_amax >= MEDIAN_RATIO * med)
        elif protect_rule == "topk_bos":
            k = min(max(protect_topk, 1), int(bos_mean.numel()))
            idx = torch.topk(bos_mean, k=k).indices
            protect = torch.zeros_like(bos_mean, dtype=torch.bool)
            protect[idx] = True
        else:
            raise ValueError(f"unknown protect_rule={protect_rule!r}")

        inf = torch.full_like(base, float("inf"))

        thr_clip_all = base
        thr_clip_all_bos = torch.maximum(base, bos_amax)

        # ratio-selected only; unselected → inf (no clip)
        thr_clip_ratio = torch.where(selected, base, inf)
        thr_clip_ratio_bos = torch.where(
            selected, torch.maximum(base, bos_amax), inf
        )

        # method: selected get base; protected∩selected get BOS floor; else inf
        thr_method = inf.clone()
        thr_method[selected] = base[selected]
        both = selected & protect
        thr_method[both] = torch.maximum(base[both], bos_amax[both])

        out_layers.append(
            {
                "base_mean_std": base,
                "amax": amax,
                "bos_amax": bos_amax,
                "selected": selected,
                "protect": protect,
                "writeback_score": score,
                "thr_clip_all": thr_clip_all,
                "thr_clip_all_bos_floor": thr_clip_all_bos,
                "thr_clip_ratio": thr_clip_ratio,
                "thr_clip_ratio_bos_floor": thr_clip_ratio_bos,
                "thr_method": thr_method,
                "n_selected": int(selected.sum().item()),
                "n_protect": int(protect.sum().item()),
                "n_protect_and_selected": int(both.sum().item()),
                "protect_channels": protect.nonzero(as_tuple=False).view(-1).tolist(),
                "selected_channels_head": selected.nonzero(as_tuple=False)
                .view(-1)[:32]
                .tolist(),
            }
        )
        print(
            f"[calib] L{L:02d} n_selected={out_layers[-1]['n_selected']} "
            f"n_protect={out_layers[-1]['n_protect']} "
            f"protect∩selected={out_layers[-1]['n_protect_and_selected']} "
            f"base_med={float(base.median()):.4g} "
            f"bos_amax_max={float(bos_amax.max()):.4g}",
            flush=True,
        )

    return {
        "sticky": sticky,
        "std_k": std_k,
        "median_amax_ratio": ratio,
        "protect_rule": protect_rule,
        "protect_topk": protect_topk,
        "protect_quantile": protect_quantile,
        "n_calib_windows": n_win,
        "layers": out_layers,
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
    p.add_argument(
        "--median-amax-ratio",
        type=float,
        default=0.05,
        help="Select channel if lower_median(|x|) < ratio * amax(|x|).",
    )
    p.add_argument("--sticky-channels", default="588,1016,1731,3046")
    p.add_argument(
        "--protect-rule",
        choices=("writeback", "massive", "topk_bos"),
        default="writeback",
    )
    p.add_argument("--protect-topk", type=int, default=8)
    p.add_argument("--protect-quantile", type=float, default=0.999)
    p.add_argument(
        "--modes",
        default="orig,clip_all,clip_ratio,clip_ratio_bos_floor,method",
        help="Comma-separated subset of: " + ",".join(MODES),
    )
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/down_bos_clip_ppl"))
    args = p.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"unknown mode {m!r}; choose from {MODES}")

    sticky = [int(x) for x in args.sticky_channels.split(",") if x.strip()]
    text_path = args.text if args.text is not None else (
        DEFAULT_TEXT if DEFAULT_TEXT.exists() else None
    )
    rows = load_wikitext_rows(text_path)
    print(
        f"rows={len(rows)} model={args.model} std_k={args.std_k} "
        f"median_amax_ratio={args.median_amax_ratio} "
        f"protect={args.protect_rule} topk={args.protect_topk} modes={modes}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        model_max_length=args.seq_len,
        padding_side="right",
        add_eos_token=False,
        add_bos_token=False,
        use_fast=False,
    )
    eval_ids = build_testenc(tokenizer, rows, args.seq_len, args.max_tokens)
    calib_budget = args.calib_tokens if args.calib_tokens > 0 else args.max_tokens
    calib_ids = build_testenc(tokenizer, rows, args.seq_len, calib_budget)
    # Calib may use more windows than eval; do not cap by eval length.
    n_calib = int(calib_ids.shape[0])
    print(f"calib_windows={n_calib} eval_windows={int(eval_ids.shape[0])}", flush=True)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False

    calib = calibrate_down(
        model,
        calib_ids,
        device=device,
        sticky=sticky,
        std_k=args.std_k,
        median_amax_ratio=args.median_amax_ratio,
        protect_rule=args.protect_rule,
        protect_topk=args.protect_topk,
        protect_quantile=args.protect_quantile,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    save = {
        "sticky": sticky,
        "std_k": args.std_k,
        "median_amax_ratio": args.median_amax_ratio,
        "protect_rule": args.protect_rule,
        "protect_topk": args.protect_topk,
        "protect_quantile": args.protect_quantile,
        "n_calib_windows": n_calib,
        "n_eval_windows": int(eval_ids.shape[0]),
        "layers": [
            {
                "layer": L,
                "n_selected": row["n_selected"],
                "n_protect": row["n_protect"],
                "n_protect_and_selected": row["n_protect_and_selected"],
                "protect_channels": row["protect_channels"],
            }
            for L, row in enumerate(calib["layers"])
        ],
    }
    thr_keys = (
        "base_mean_std",
        "amax",
        "bos_amax",
        "selected",
        "protect",
        "writeback_score",
        "thr_clip_all",
        "thr_clip_all_bos_floor",
        "thr_clip_ratio",
        "thr_clip_ratio_bos_floor",
        "thr_method",
    )
    np.savez(
        out / "thresholds.npz",
        sticky=np.asarray(sticky),
        **{
            f"L{L:02d}_{key}": row[key].numpy()
            for L, row in enumerate(calib["layers"])
            for key in thr_keys
        },
    )

    mode_to_key = {
        "clip_all": "thr_clip_all",
        "clip_all_bos_floor": "thr_clip_all_bos_floor",
        "clip_ratio": "thr_clip_ratio",
        "clip_ratio_bos_floor": "thr_clip_ratio_bos_floor",
        "method": "thr_method",
    }

    results = {}
    state = {"enable": False}
    n_layers = len(model.model.layers)
    thr_holder: list[torch.Tensor | None] = [None] * n_layers
    handles = []

    def make_pre(layer_idx: int):
        def pre(_m, inputs):
            if not state["enable"]:
                return
            t = thr_holder[layer_idx]
            if t is None:
                return
            apply_channel_clip_(inputs[0], t)

        return pre

    for i, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_pre(i)))

    print(f"\n{'mode':22s} {'tokens':>8s} {'ppl':>10s}", flush=True)
    for mode in modes:
        print(f"\n== {mode} ==", flush=True)
        if mode == "orig":
            state["enable"] = False
            for i in range(n_layers):
                thr_holder[i] = None
        else:
            key = mode_to_key[mode]
            state["enable"] = True
            for i in range(n_layers):
                thr_holder[i] = calib["layers"][i][key]
        ppl, tokens = evaluate_ppl(
            model, eval_ids, batch_size=args.batch_size, device=device
        )
        results[mode] = {"ppl": ppl, "tokens": tokens}
        print(f"{mode:22s} {tokens:8d} {ppl:10.4f}", flush=True)

    for h in handles:
        h.remove()

    save["results"] = results
    (out / "summary.json").write_text(json.dumps(save, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'summary.json'}", flush=True)
    print(f"wrote {out / 'thresholds.npz'}", flush=True)


if __name__ == "__main__":
    main()
