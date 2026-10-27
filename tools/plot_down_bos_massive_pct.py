#!/usr/bin/env python
"""Signed BOS down_proj writeback as % of post-residual massive activation.

For sticky residual channel c at layer L (BOS token):

  term_i      = W_down[c, i] * x_BOS[i]
  numer_S     = sum_{i in S} term_i          # S = all dims, or |x|-top-k
  denom       = h_out[c]                     # layer output residual (post attn+mlp
                                             # add), BOS, pre next-layer RMSNorm
  pct_S(c,L)  = 100 * numer_S / denom

Signs kept. Blue line is full down writeback / residual massive — not identically 100%.
Per-channel figures + one combined (mean over c).

Examples::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/plot_down_bos_massive_pct.py \\
    --text /tmp/wikitext-2-test.txt --max-windows 3 \\
    --output-dir /tmp/down_bos_massive_pct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = Path("/data/share/Llama-3.2-3B")
DEFAULT_TEXT = Path("/tmp/wikitext-2-test.txt")
TOPK_LINES = (1, 2, 3, 4, 5)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--max-windows", type=int, default=3)
    p.add_argument("--sticky-channels", default="588,1016,1731,3046")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/down_bos_massive_pct"))
    p.add_argument("--eps", type=float, default=1e-12)
    args = p.parse_args()

    sticky = [int(x) for x in args.sticky_channels.split(",") if x.strip()]
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, add_bos_token=False, add_eos_token=False, use_fast=False
    )
    rows = args.text.read_text(encoding="utf-8").splitlines()
    text = "\n\n".join(rows)
    ids_all = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids
    n_win = min(args.max_windows, int(ids_all.numel() // args.seq_len))
    windows = ids_all[:, : n_win * args.seq_len].view(n_win, args.seq_len)
    print(
        f"windows={n_win} sticky={sticky} topk={list(TOPK_LINES)} device={device}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False
    n_layers = len(model.model.layers)
    n_c = len(sticky)

    # W rows for massive channels: [n_c, in_features], signed
    W_rows: list[np.ndarray] = []
    for layer in model.model.layers:
        Wd = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
        W_rows.append(np.stack([Wd[c] for c in sticky], axis=0))

    act_cache: dict[int, torch.Tensor] = {}
    # layer output residual at BOS (post residual-add, pre next RMSNorm)
    h_out_cache: dict[int, torch.Tensor] = {}

    def make_act(idx: int):
        def pre(_m, inputs):
            act_cache[idx] = inputs[0][0, 0].detach().float().cpu()

        return pre

    def make_hout(idx: int):
        def post(_m, _inputs, output):
            # DecoderLayer returns hidden_states tensor
            h = output[0] if isinstance(output, tuple) else output
            h_out_cache[idx] = h[0, 0].detach().float().cpu()

        return post

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_act(i)))
        handles.append(layer.register_forward_hook(make_hout(i)))

    # keys: "all", "topk1", ..., "topk5"  -> [n_win, n_layers, n_c]
    keys = ["all"] + [f"topk{k}" for k in TOPK_LINES]
    pct = {k: np.full((n_win, n_layers, n_c), np.nan, dtype=np.float64) for k in keys}
    numer_abs = np.zeros((n_win, n_layers, n_c), dtype=np.float64)
    denom_abs = np.zeros((n_win, n_layers, n_c), dtype=np.float64)

    for w in range(n_win):
        act_cache.clear()
        h_out_cache.clear()
        ids = windows[w : w + 1].to(device)
        print(f"window {w}/{n_win}", flush=True)
        model(input_ids=ids, use_cache=False)
        for L in range(n_layers):
            x = act_cache[L].numpy()  # [in]
            h = h_out_cache[L].numpy()  # [hidden]
            order = np.argsort(-np.abs(x))
            W = W_rows[L]  # [n_c, in]
            term = W * x[None, :]  # [n_c, in]
            numer_all = term.sum(axis=1)  # [n_c] full down writeback
            denom = np.asarray([h[c] for c in sticky], dtype=np.float64)
            numer_abs[w, L] = np.abs(numer_all)
            denom_abs[w, L] = np.abs(denom)
            valid = np.abs(denom) > args.eps
            if not valid.any():
                continue
            pct["all"][w, L, valid] = 100.0 * numer_all[valid] / denom[valid]
            for k in TOPK_LINES:
                idx = order[:k]
                contrib = term[:, idx].sum(axis=1)
                pct[f"topk{k}"][w, L, valid] = 100.0 * contrib[valid] / denom[valid]

    for h in handles:
        h.remove()

    mean_pct = {k: np.nanmean(v, axis=0) for k, v in pct.items()}  # [n_layers, n_c]
    mean_combined = {k: np.nanmean(v, axis=1) for k, v in mean_pct.items()}  # [n_layers]

    np.savez(
        out / "pct.npz",
        sticky=np.asarray(sticky),
        numer_abs=numer_abs,
        denom_abs=denom_abs,
        **{f"pct_{k}": v for k, v in pct.items()},
        **{f"mean_pct_{k}": v for k, v in mean_pct.items()},
        **{f"mean_combined_{k}": v for k, v in mean_combined.items()},
    )

    xs = np.arange(n_layers)
    line_specs = [
        ("all", "C0", "-", "all BOS"),
        ("topk1", "C1", "-", "topk1"),
        ("topk2", "C2", "-", "topk2"),
        ("topk3", "C3", "-", "topk3"),
        ("topk4", "C4", "-", "topk4"),
        ("topk5", "C5", "-", "topk5"),
    ]

    def draw(ax, series: dict[str, np.ndarray], title: str) -> None:
        for key, color, ls, label in line_specs:
            ax.plot(xs, series[key], ls, color=color, marker="o", markersize=3, label=label)
        ax.axhline(100.0, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
        ax.set_xlabel("layer id")
        ax.set_ylabel(r"signed % of post-residual $h_{\mathrm{out}}[c]$ (pre-RMSNorm)")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

    for ci, c in enumerate(sticky):
        fig, ax = plt.subplots(figsize=(11, 5))
        series = {k: mean_pct[k][:, ci] for k in keys}
        draw(
            ax,
            series,
            f"down_proj BOS writeback / residual massive ch={c} "
            f"(avg {n_win} windows, signed)",
        )
        path = out / f"down_bos_pct_ch{c}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"wrote {path}", flush=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    draw(
        ax,
        mean_combined,
        f"down_proj BOS writeback / residual massive {sticky} "
        f"(mean over channels, avg {n_win} windows, signed)",
    )
    path = out / "down_bos_pct_combined.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"wrote {path}", flush=True)

    summary = {
        "sticky": sticky,
        "n_windows": n_win,
        "n_layers": n_layers,
        "formula": (
            "pct = 100 * sum_{i in S} W_down[c,i] x[i] / h_out[c], "
            "h_out = layer output residual (post add, pre next RMSNorm), BOS"
        ),
        "S_lines": {"all": "all dims", **{f"topk{k}": f"|x|-top-{k}" for k in TOPK_LINES}},
        "combined_all_by_layer": mean_combined["all"].tolist(),
        "combined_topk1_by_layer": mean_combined["topk1"].tolist(),
        "combined_topk5_by_layer": mean_combined["topk5"].tolist(),
    }
    t_all = mean_combined["all"]
    order = np.argsort(-np.abs(t_all))
    summary["top_layers_by_abs_all_combined"] = [
        {
            "layer": int(L),
            "all_pct": float(t_all[L]),
            "topk1_pct": float(mean_combined["topk1"][L]),
            "topk5_pct": float(mean_combined["topk5"][L]),
        }
        for L in order[:10]
    ]
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}", flush=True)
    print("\n=== combined |all BOS| top layers ===", flush=True)
    for row in summary["top_layers_by_abs_all_combined"]:
        print(
            f"  L{row['layer']:02d}  all={row['all_pct']:+7.2f}%  "
            f"topk1={row['topk1_pct']:+7.2f}%  topk5={row['topk5_pct']:+7.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
