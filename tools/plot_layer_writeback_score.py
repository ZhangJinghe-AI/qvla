#!/usr/bin/env python
"""Per-layer writeback score of BOS o/down outliers onto residual massive channels.

For each layer L and site in {o, down}:
  s_i = mean_{c in C} |W[c,i] * x_BOS[i]|
  S_L^{sum-topk} = sum of s_i over |x|-top-k channels
  S_L^{max}      = max_i s_i
  S_L^{sum-all}  = sum_i s_i   (optional reference)

C = sticky/massive residual channels (default 588,1016,1731,3046).

Examples::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/plot_layer_writeback_score.py \\
    --text ../../tmp/wikitext-2-test.txt --max-windows 3 \\
    --output-dir /tmp/layer_writeback_score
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


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--max-windows", type=int, default=3)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--sticky-channels", default="588,1016,1731,3046")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/layer_writeback_score"))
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
    print(f"windows={n_win} sticky={sticky} top_k={args.top_k} device={device}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False
    n_layers = len(model.model.layers)
    ch_idx = torch.tensor(sticky, dtype=torch.long)

    # W abs rows for massive channels: [n_mass, in_features]
    W_rows: dict[tuple[str, int], torch.Tensor] = {}
    for L, layer in enumerate(model.model.layers):
        Wo = layer.self_attn.o_proj.weight.detach().float().cpu()
        Wd = layer.mlp.down_proj.weight.detach().float().cpu()
        W_rows[("o", L)] = Wo.index_select(0, ch_idx).abs()
        W_rows[("down", L)] = Wd.index_select(0, ch_idx).abs()

    act_cache: dict[tuple[str, int], torch.Tensor] = {}

    def make_act(site: str, idx: int):
        def pre(_m, inputs):
            act_cache[(site, idx)] = inputs[0][0, 0].detach().float().cpu()  # BOS

        return pre

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_act("o", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_act("down", i)))

    # accumulators [n_layers]
    metrics = {
        site: {
            "sum_topk": np.zeros(n_layers, dtype=np.float64),
            "max": np.zeros(n_layers, dtype=np.float64),
            "sum_all": np.zeros(n_layers, dtype=np.float64),
            "sum_topk_norm": np.zeros(n_layers, dtype=np.float64),  # mean|W| over topk
        }
        for site in ("o", "down")
    }

    for w in range(n_win):
        act_cache.clear()
        ids = windows[w : w + 1].to(device)
        print(f"window {w}/{n_win}", flush=True)
        model(input_ids=ids, use_cache=False)
        for site in ("o", "down"):
            for L in range(n_layers):
                x = act_cache[(site, L)]  # [C]
                Wabs = W_rows[(site, L)]  # [n_mass, C]
                # s_i = mean_c |W[c,i]| * |x[i]|
                s = (Wabs.mean(dim=0) * x.abs()).numpy()  # [C]
                top = np.argsort(-s)[: args.top_k]  # top by contribution score
                # also report top-k by |x| for comparison with impact plots
                top_x = np.argsort(-x.abs().numpy())[: args.top_k]
                metrics[site]["sum_topk"][L] += float(s[top_x].sum())
                metrics[site]["max"][L] += float(s.max())
                metrics[site]["sum_all"][L] += float(s.sum())
                # normalized: mean|W| of |x|-topk channels
                metrics[site]["sum_topk_norm"][L] += float(
                    Wabs.mean(dim=0).numpy()[top_x].mean()
                )

    for h in handles:
        h.remove()

    for site in ("o", "down"):
        for k in metrics[site]:
            metrics[site][k] /= n_win

    # save
    np.savez(out / "scores.npz", sticky=np.asarray(sticky), **{
        f"{site}_{name}": arr for site, d in metrics.items() for name, arr in d.items()
    })
    summary = {
        "sticky": sticky,
        "top_k": args.top_k,
        "n_windows": n_win,
        "per_site": {},
    }
    xs = np.arange(n_layers)

    for site in ("o", "down"):
        sum_topk = metrics[site]["sum_topk"]
        mx = metrics[site]["max"]
        # rank layers by sum_topk
        order = np.argsort(-sum_topk)
        top_layers = [
            {"layer": int(L), "sum_topk": float(sum_topk[L]), "max": float(mx[L])}
            for L in order[:10]
        ]
        summary["per_site"][site] = {
            "top_layers_by_sum_topk": top_layers,
            "sum_topk": sum_topk.tolist(),
            "max": mx.tolist(),
        }
        print(f"\n=== {site} top layers by sum_|x|-topk writeback ===", flush=True)
        for row in top_layers:
            print(
                f"  L{row['layer']:02d}  sum_topk={row['sum_topk']:.4g}  max={row['max']:.4g}",
                flush=True,
            )

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(xs, sum_topk, "o-", color="C0", label=r"$\sum_{i\in topk_{|x|}} s_i$")
        axes[0].plot(xs, mx, "s--", color="C1", label=r"$\max_i s_i$")
        axes[0].set_ylabel(r"$s_i=\mathrm{mean}_c |W[c,i]\,x_i|$")
        axes[0].set_title(
            f"{site}_proj BOS writeback onto massive {sticky} "
            f"(avg over {n_win} windows, top_k={args.top_k})"
        )
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        # mark top-4 layers
        for L in order[:4]:
            axes[0].axvline(L, color="red", alpha=0.25, linewidth=1)

        axes[1].plot(
            xs,
            metrics[site]["sum_topk_norm"],
            "o-",
            color="C2",
            label=r"mean$_{i\in topk_{|x|}}$ mean_c $|W[c,i]|$",
        )
        axes[1].set_xlabel("layer id")
        axes[1].set_ylabel("normalized (no $|x|$)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()
        path = out / f"{site}_layer_writeback_score.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"wrote {path}", flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
