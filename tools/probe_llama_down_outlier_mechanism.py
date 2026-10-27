#!/usr/bin/env python
"""Probe *why* BOS top-2 down outliers matter for PPL, but others don't.

Hypothesis (Massive Activations / attention-sink style):
  BOS down top-1/2 write a sticky residual "bias register". Later tokens
  attend to it. BOS ranks 3–8 and non-BOS global top-8 are large locally
  but do not maintain that register.

Three checks under the same down ablations used for PPL:

  A) Residual sticky channels on token 0 (Llama: often 588 / 1016)
  B) Mean attention mass onto token 0 from tokens 1..T-1
  C) Whether BOS top-2 down channels also appear in the non-BOS top-8 pool

Conditions:
  base | bos_top2 (ranks 1-2) | bos_r3_8 (ranks 3-8) | nonbos_top8

Examples (from ``qvla/``)::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/probe_llama_down_outlier_mechanism.py
  CUDA_VISIBLE_DEVICES=0 uv run python tools/probe_llama_down_outlier_mechanism.py \\
    --text ../../tmp/wikitext-2-test.txt --seq-len 512 --max-windows 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def _set_ablation(rank_start: int, rank_end: int, token_scope: str) -> None:
    ppl.ABLATION["rank_start"] = rank_start
    ppl.ABLATION["rank_end"] = rank_end
    ppl.ABLATION["token_scope"] = token_scope


@torch.no_grad()
def run_one(
    model,
    input_ids: torch.Tensor,
    *,
    which: set[str],
    state: dict,
    sticky_guess: list[int] | None,
) -> dict:
    """Forward once; return residual / attn / down diagnostics on token0."""
    state["which"] = which
    residual_t0: dict[int, torch.Tensor] = {}
    attn_to_bos: dict[int, float] = {}
    down_t0_top: dict[int, list[tuple[int, float]]] = {}
    down_nonbos_top: dict[int, list[tuple[int, int, float]]] = {}
    # channel overlap: bos top2 vs nonbos top8 channel sets
    overlap: dict[int, dict] = {}

    def make_res_hook(layer_idx: int):
        def pre(_module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            residual_t0[layer_idx] = hidden[0, 0].detach().float().cpu()

        return pre

    def make_attn_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            # HF Llama: output is (attn_out, attn_weights, ...) when output_attentions
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                return
            weights = output[1][0].detach().float().cpu()  # [heads, T, T]
            # mean over heads, queries 1..T-1, key=0
            if weights.shape[-1] < 2:
                attn_to_bos[layer_idx] = float("nan")
                return
            attn_to_bos[layer_idx] = float(weights[:, 1:, 0].mean().item())

        return hook

    def make_down_hook(layer_idx: int):
        def pre(_module, inputs):
            # Capture *before* ablation? Hooks registered after ablation hooks
            # run in reverse registration order for pre-hooks... register this
            # first so ablation (registered later) runs first? In PyTorch,
            # pre-hooks run in registration order. So register capture AFTER
            # ablation to see post-ablation, or BEFORE to see pre.
            # We want both pre-edit stats for overlap: capture on a clean
            # forward when which is empty; when ablating, capture residual/attn.
            act = inputs[0][0].detach().float().cpu()  # [T, C]
            t0 = act[0]
            top2 = torch.topk(t0.abs(), k=min(2, t0.numel()))
            down_t0_top[layer_idx] = [
                (int(i), float(t0[int(i)].item()))
                for i in top2.indices.tolist()
            ]
            if act.shape[0] >= 2:
                pool = act[1:]
                flat = pool.reshape(-1)
                k = min(8, int(flat.numel()))
                idx = torch.topk(flat.abs(), k=k).indices.tolist()
                width = int(act.shape[1])
                sites = []
                for flat_i in idx:
                    tok = 1 + int(flat_i) // width
                    ch = int(flat_i) % width
                    sites.append((tok, ch, float(act[tok, ch].item())))
                down_nonbos_top[layer_idx] = sites
                bos_chs = {ch for ch, _ in down_t0_top[layer_idx]}
                non_chs = {ch for _t, ch, _v in sites}
                overlap[layer_idx] = {
                    "bos_top2": sorted(bos_chs),
                    "nonbos_top8_channels": sorted(non_chs),
                    "intersection": sorted(bos_chs & non_chs),
                }

        return pre

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_pre_hook(make_res_hook(i), with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(make_attn_hook(i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_down_hook(i)))

    try:
        out = model(
            input_ids=input_ids,
            use_cache=False,
            output_attentions=True,
        )
        logits = out.logits[0, -1].float().cpu()
    finally:
        for h in handles:
            h.remove()

    n_layers = len(model.model.layers)
    # sticky channels: use provided guess, else top2 of mid-layer residual
    mid = n_layers // 2
    if sticky_guess:
        sticky = list(sticky_guess)
    else:
        sticky = [
            int(i)
            for i in torch.topk(residual_t0[mid].abs(), k=2).indices.tolist()
        ]

    residual_profile = []
    for i in range(n_layers):
        vec = residual_t0[i]
        residual_profile.append(
            {
                "layer": i,
                "sticky": {str(ch): float(vec[ch].item()) for ch in sticky},
                "top2": [
                    {
                        "ch": int(j),
                        "val": float(vec[int(j)].item()),
                    }
                    for j in torch.topk(vec.abs(), k=2).indices.tolist()
                ],
                "attn_to_bos": attn_to_bos.get(i),
            }
        )

    return {
        "sticky_channels": sticky,
        "residual_profile": residual_profile,
        "down_t0_top2": {str(k): v for k, v in down_t0_top.items()},
        "down_nonbos_top8": {str(k): v for k, v in down_nonbos_top.items()},
        "bos_vs_nonbos_channel_overlap": {str(k): v for k, v in overlap.items()},
        "logit_entropy": float(
            (-(logits.softmax(0) * logits.log_softmax(0)).sum()).item()
        ),
        "max_logit": float(logits.max().item()),
    }


def summarize_condition(result: dict) -> dict:
    sticky = result["sticky_channels"]
    mags = []
    attns = []
    for row in result["residual_profile"]:
        mags.append(sum(abs(row["sticky"][str(ch)]) for ch in sticky) / len(sticky))
        if row["attn_to_bos"] is not None:
            attns.append(row["attn_to_bos"])
    # overlap: how often bos top2 channels appear in nonbos top8
    inter = 0
    layers = 0
    for info in result["bos_vs_nonbos_channel_overlap"].values():
        layers += 1
        if info["intersection"]:
            inter += 1
    return {
        "sticky_channels": sticky,
        "mean_abs_sticky_residual": float(sum(mags) / len(mags)) if mags else 0.0,
        "mean_attn_to_bos": float(sum(attns) / len(attns)) if attns else float("nan"),
        "layers_bos_top2_in_nonbos_top8": inter,
        "n_layers": layers,
        "logit_entropy": result["logit_entropy"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--text", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-windows", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/llama_down_outlier_mechanism.json"),
    )
    parser.add_argument(
        "--sticky-channels",
        type=str,
        default="588,1016",
        help="Comma-separated residual channels to track; empty = auto mid-layer top2.",
    )
    args = parser.parse_args()

    sticky_guess = None
    if args.sticky_channels.strip():
        sticky_guess = [int(x) for x in args.sticky_channels.split(",") if x.strip()]

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CUDA unavailable, running on CPU.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        model_max_length=args.seq_len,
        padding_side="right",
        add_eos_token=False,
        add_bos_token=False,
        use_fast=False,
    )
    # eager attn so output_attentions returns weights (SDPA/Flash often don't).
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    model.config.use_cache = False

    # Install ablation hooks once; conditions toggle state["which"] + ABLATION.
    state = {"which": set()}
    ppl.install_ablation_hooks(model, state)

    # Build a few sequences: short prompts + optional wikitext window.
    sequences: list[tuple[str, torch.Tensor]] = []
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
        sequences.append((f"prompt:{prompt[:32]}", ids.to(device)))
    if args.text is not None and args.text.exists():
        rows = ppl.load_wikitext_rows(args.text)
        enc = ppl.build_testenc(tokenizer, rows, args.seq_len, args.seq_len * args.max_windows)
        for i in range(min(args.max_windows, enc.shape[0])):
            sequences.append((f"wikitext_w{i}", enc[i : i + 1].to(device)))

    conditions = {
        "base": {"which": set(), "rank_start": 1, "rank_end": 2, "token_scope": "bos"},
        "bos_top2": {"which": {"down"}, "rank_start": 1, "rank_end": 2, "token_scope": "bos"},
        "bos_r3_8": {"which": {"down"}, "rank_start": 3, "rank_end": 8, "token_scope": "bos"},
        "nonbos_top8": {
            "which": {"down"},
            "rank_start": 1,
            "rank_end": 8,
            "token_scope": "non_bos",
        },
    }

    report: dict = {"device": str(device), "sequences": {}}
    print(
        f"{'seq':28s} {'cond':12s} {'|sticky|':>10s} {'attn->0':>8s} "
        f"{'overlapL':>8s} {'H(logits)':>10s}",
        flush=True,
    )
    for name, ids in sequences:
        report["sequences"][name] = {}
        # Discover sticky on base first if needed
        local_sticky = sticky_guess
        for cond_name, cfg in conditions.items():
            _set_ablation(cfg["rank_start"], cfg["rank_end"], cfg["token_scope"])
            result = run_one(
                model,
                ids,
                which=set(cfg["which"]),
                state=state,
                sticky_guess=local_sticky,
            )
            if cond_name == "base" and sticky_guess is None:
                local_sticky = result["sticky_channels"]
            summ = summarize_condition(result)
            report["sequences"][name][cond_name] = {"summary": summ, "detail": result}
            print(
                f"{name[:28]:28s} {cond_name:12s} "
                f"{summ['mean_abs_sticky_residual']:10.2f} "
                f"{summ['mean_attn_to_bos']:8.4f} "
                f"{summ['layers_bos_top2_in_nonbos_top8']:8d} "
                f"{summ['logit_entropy']:10.3f}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.output}", flush=True)
    print(
        "\nHow to read:\n"
        "  |sticky|  mean |residual[ch]| on tracked BOS channels — should crash only under bos_top2\n"
        "  attn->0   mean attention to token 0 — should drop mainly under bos_top2\n"
        "  overlapL  #layers where BOS down top2 channels appear in non-BOS top8 — expect ~0\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
