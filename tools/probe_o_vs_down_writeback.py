#!/usr/bin/env python
"""Strong test: does |activation| ranking equal write-back importance onto massive channels?

For a residual massive channel c* on BOS, the layer update through a linear
``W`` with input ``x`` contributes:

    Δh[c*] = sum_i  W[c*, i] * x[i]

so the *causal* importance of coordinate i is the product term
``W[c*, i] * x[i]``, not ``|x[i]|`` alone.

``|x|`` ranking is a valid proxy for importance only if it correlates with
``|W[c*] * x|`` ranking. This script measures that for ``o_proj`` vs
``down_proj`` on BOS, and checks residual sticky collapse under the same
ablations used for PPL.

Examples::

  CUDA_VISIBLE_DEVICES=1 uv run python tools/probe_o_vs_down_writeback.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import eval_llama_outlier_ppl as ppl  # noqa: E402

DEFAULT_MODEL = Path("/data/share/Llama-3.2-3B")
PROMPTS = [
    "The capital of France is Paris.",
    "Hello world",
    "1 + 1 = 2. Please solve this.",
    "A quick brown fox jumps over the lazy dog. Then it sleeps.",
]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(-np.abs(a))).astype(np.float64)
    rb = np.argsort(np.argsort(-np.abs(b))).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    if denom == 0.0:
        return 1.0
    return float(np.dot(ra, rb) / denom)


def topk_ids(vec: np.ndarray, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-np.abs(vec))[:k]]


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@torch.no_grad()
def analyze_writeback(model, input_ids: torch.Tensor, sticky: list[int]) -> dict:
    """Per layer: |x| vs contribution-to-c* ranking for o and down on BOS."""
    n_layers = len(model.model.layers)
    captured_o: dict[int, torch.Tensor] = {}
    captured_down: dict[int, torch.Tensor] = {}
    residual_t0: dict[int, torch.Tensor] = {}

    def make_lin(store: dict, idx: int):
        def pre(_m, inputs):
            store[idx] = inputs[0][0, 0].detach().float().cpu()

        return pre

    def make_res(idx: int):
        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            residual_t0[idx] = h[0, 0].detach().float().cpu()

        return pre

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_pre_hook(make_res(i), with_kwargs=True))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_lin(captured_o, i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_lin(captured_down, i)))
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    rows = []
    for i, layer in enumerate(model.model.layers):
        # HF Linear: weight shape [out, in]; Δh = x @ W.T, so contrib_i to out_c is W[c,i]*x[i]
        Wo = layer.self_attn.o_proj.weight.detach().float().cpu()
        Wd = layer.mlp.down_proj.weight.detach().float().cpu()
        xo = captured_o[i].numpy()
        xd = captured_down[i].numpy()
        layer_row = {"layer": i, "o": {}, "down": {}}
        for name, W, x in (("o", Wo.numpy(), xo), ("down", Wd.numpy(), xd)):
            # aggregate absolute contribution onto all sticky channels
            # contrib[i] = sum_{c in sticky} W[c,i] * x[i]
            contrib = np.zeros_like(x)
            for c in sticky:
                contrib = contrib + W[c] * x
            # fraction of |writeback| mass in |x|-top2 vs contrib-top2
            abs_x = np.abs(x)
            abs_c = np.abs(contrib)
            total = float(abs_c.sum()) + 1e-12
            top2_x = topk_ids(x, 2)
            top2_c = topk_ids(contrib, 2)
            r3_8 = topk_ids(x, 8)[2:8]
            frac_top2_by_abs = float(abs_c[top2_x].sum() / total)
            frac_r38_by_abs = float(abs_c[r3_8].sum() / total)
            frac_top2_by_contrib = float(abs_c[top2_c].sum() / total)
            layer_row[name] = {
                "spearman_abs_vs_contrib": spearman(x, contrib),
                "jaccard_top2_abs_vs_contrib": jaccard(set(top2_x), set(top2_c)),
                "writeback_frac_in_abs_top2": frac_top2_by_abs,
                "writeback_frac_in_abs_r3_8": frac_r38_by_abs,
                "writeback_frac_in_contrib_top2": frac_top2_by_contrib,
                "abs_top2": top2_x,
                "contrib_top2": top2_c,
                "abs_top2_vals": [float(x[j]) for j in top2_x],
                "contrib_top2_vals": [float(contrib[j]) for j in top2_c],
            }
        # residual sticky magnitude at this layer input
        vec = residual_t0[i]
        layer_row["residual_abs_sticky_mean"] = float(
            np.mean([abs(float(vec[c].item())) for c in sticky])
        )
        rows.append(layer_row)
    return {"sticky": sticky, "layers": rows}


@torch.no_grad()
def residual_after_ablation(
    model,
    input_ids: torch.Tensor,
    state: dict,
    sticky: list[int],
    *,
    which: set[str],
    rank_start: int,
    rank_end: int,
    token_scope: str,
) -> float:
    ppl.ABLATION["rank_start"] = rank_start
    ppl.ABLATION["rank_end"] = rank_end
    ppl.ABLATION["token_scope"] = token_scope
    state["which"] = which
    captured: dict[int, torch.Tensor] = {}

    def make_res(idx: int):
        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            captured[idx] = h[0, 0].detach().float().cpu()

        return pre

    handles = [
        layer.register_forward_pre_hook(make_res(i), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    mags = []
    for i in range(len(model.model.layers)):
        vec = captured[i]
        mags.append(float(np.mean([abs(float(vec[c].item())) for c in sticky])))
    return float(np.mean(mags))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--sticky-channels", default="588,1016")
    parser.add_argument("--output", type=Path, default=Path("/tmp/o_vs_down_writeback.json"))
    args = parser.parse_args()

    sticky = [int(x) for x in args.sticky_channels.split(",") if x.strip()]
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CUDA unavailable", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, add_bos_token=False, add_eos_token=False, use_fast=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False

    state = {"which": set()}
    ppl.install_ablation_hooks(model, state)

    report = {"sticky": sticky, "prompts": {}}
    print(
        f"{'prompt':28s} {'site':5s} {'ρ(|x|,contrib)':>14s} "
        f"{'jacTop2':>7s} {'frac|x|top2':>11s} {'frac|x|3-8':>11s}",
        flush=True,
    )

    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)[
            "input_ids"
        ].to(device)
        # clean writeback analysis
        state["which"] = set()
        wb = analyze_writeback(model, ids, sticky)

        # aggregate over layers
        agg = {}
        for site in ("o", "down"):
            rho = [L[site]["spearman_abs_vs_contrib"] for L in wb["layers"]]
            jac = [L[site]["jaccard_top2_abs_vs_contrib"] for L in wb["layers"]]
            f2 = [L[site]["writeback_frac_in_abs_top2"] for L in wb["layers"]]
            f38 = [L[site]["writeback_frac_in_abs_r3_8"] for L in wb["layers"]]
            agg[site] = {
                "spearman_mean": float(np.mean(rho)),
                "jaccard_top2_mean": float(np.mean(jac)),
                "writeback_frac_abs_top2_mean": float(np.mean(f2)),
                "writeback_frac_abs_r3_8_mean": float(np.mean(f38)),
            }
            print(
                f"{prompt[:28]:28s} {site:5s} "
                f"{agg[site]['spearman_mean']:14.3f} "
                f"{agg[site]['jaccard_top2_mean']:7.3f} "
                f"{agg[site]['writeback_frac_abs_top2_mean']:11.3f} "
                f"{agg[site]['writeback_frac_abs_r3_8_mean']:11.3f}",
                flush=True,
            )

        # causal residual sticky under ablations
        causal = {}
        for name, cfg in (
            ("base", {"which": set(), "rs": 1, "re": 2, "scope": "bos"}),
            ("o_top2", {"which": {"o"}, "rs": 1, "re": 2, "scope": "bos"}),
            ("o_r3_8", {"which": {"o"}, "rs": 3, "re": 8, "scope": "bos"}),
            ("down_top2", {"which": {"down"}, "rs": 1, "re": 2, "scope": "bos"}),
            ("down_r3_8", {"which": {"down"}, "rs": 3, "re": 8, "scope": "bos"}),
        ):
            causal[name] = residual_after_ablation(
                model,
                ids,
                state,
                sticky,
                which=set(cfg["which"]),
                rank_start=cfg["rs"],
                rank_end=cfg["re"],
                token_scope=cfg["scope"],
            )
        print(
            f"  residual|sticky| base={causal['base']:.1f} "
            f"o_top2={causal['o_top2']:.1f} o_r3_8={causal['o_r3_8']:.1f} "
            f"down_top2={causal['down_top2']:.1f} down_r3_8={causal['down_r3_8']:.1f}",
            flush=True,
        )
        report["prompts"][prompt] = {"writeback": agg, "causal_sticky": causal, "per_layer": wb}

    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.output}", flush=True)
    print(
        "\nStrong criterion:\n"
        "  If |x|-top2 carries most writeback mass onto sticky channels, deleting it must hurt.\n"
        "  down: expect high frac in |x|-top2 + residual collapse under down_top2.\n"
        "  o:    expect low frac in |x|-top2 (mass in 3-8 or elsewhere) + little residual collapse.\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
