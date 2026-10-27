#!/usr/bin/env python
"""Per-layer residual massive-outlier ablation PPL on Llama-3.2-3B.

RotLLM WikiText-2 protocol (join with ``\\n\\n``, seq_len windows, mean NLL).

For each condition, on token 0 of each window only, set the top-|activation|
channels of the *layer residual input* (before RMSNorm) to the median of the
other tokens:

  - base: no edit
  - all: edit every layer
  - Lxx: edit only that one layer
  - random-Lxx (optional): same-sized edit on random channels at that layer

Examples (from ``qvla/``)::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/eval_llama_per_layer_residual_ppl.py \\
    --text ../../tmp/wikitext-2-test.txt --max-tokens 8192 --top-k 2
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from eval_llama_outlier_ppl import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_TEXT,
    build_testenc,
    evaluate_ppl,
    load_wikitext_rows,
)

ABLATION = {
    "top_k": 2,
    "active_layers": set(),  # empty = none; "all" handled separately
    "mode": "treat",  # treat | random
    "rng": None,
}


def edit_residual_token0(hidden: torch.Tensor) -> None:
    """Edit token-0 channels on residual ``hidden`` of shape [B, T, C]."""
    if hidden.ndim != 3 or hidden.shape[1] < 2:
        return
    top_k = int(ABLATION["top_k"])
    mode = ABLATION["mode"]
    rng: torch.Generator | None = ABLATION["rng"]
    for batch in range(hidden.shape[0]):
        first = hidden[batch, 0]
        others = hidden[batch, 1:]
        k = min(top_k, int(first.numel()))
        chosen = torch.topk(first.abs(), k=k).indices.tolist()
        deltas = [others[:, channel].median() - first[channel] for channel in chosen]
        if mode == "treat":
            for channel, delta in zip(chosen, deltas):
                first[channel] = first[channel] + delta
            continue
        # random control: apply the same deltas to other channels
        banned = set(chosen)
        pool = [i for i in range(int(first.numel())) if i not in banned]
        perm = torch.randperm(len(pool), generator=rng, device=first.device)
        rand = [pool[int(i)] for i in perm[:k].tolist()]
        for channel, delta in zip(rand, deltas):
            first[channel] = first[channel] + delta


def install_layer_hooks(model, n_layers: int) -> None:
    def make_hook(layer_idx: int):
        def pre(_module, args, kwargs):
            active = ABLATION["active_layers"]
            if "all" in active or layer_idx in active:
                # HF LlamaDecoderLayer: first positional arg is hidden_states
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None:
                    raise RuntimeError(f"L{layer_idx} missing hidden_states")
                edit_residual_token0(hidden)

        return pre

    for index, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(make_hook(index), with_kwargs=True)
        if index + 1 >= n_layers:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--text", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--top-k", type=int, default=2, help="Largest |channels| on token 0 to edit.")
    parser.add_argument(
        "--with-random",
        action="store_true",
        help="Also run random-channel controls for each layer.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("/tmp/llama_per_layer_residual_ppl.csv"),
    )
    args = parser.parse_args()
    ABLATION["top_k"] = args.top_k
    ABLATION["rng"] = torch.Generator(device="cpu").manual_seed(0)

    text_path = args.text
    if text_path is None and DEFAULT_TEXT.exists():
        text_path = DEFAULT_TEXT
    rows = load_wikitext_rows(text_path)
    print(f"rows={len(rows)} model={args.model} top_k={args.top_k}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        model_max_length=args.seq_len,
        padding_side="right",
        add_eos_token=False,
        add_bos_token=False,
        use_fast=False,
    )
    input_ids = build_testenc(tokenizer, rows, args.seq_len, args.max_tokens)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False
    n_layers = len(model.model.layers)
    install_layer_hooks(model, n_layers)
    print(f"n_layers={n_layers} device={device}", flush=True)

    jobs: list[tuple[str, set, str]] = [("base", set(), "treat")]
    jobs.append(("all", {"all"}, "treat"))
    for layer in range(n_layers):
        jobs.append((f"L{layer:02d}", {layer}, "treat"))
    if args.with_random:
        for layer in range(n_layers):
            jobs.append((f"R{layer:02d}", {layer}, "random"))

    rows_out = []
    base_ppl = None
    print(f"{'condition':10s} {'tokens':>8s} {'ppl':>10s} {'delta':>10s}", flush=True)
    for name, active, mode in jobs:
        ABLATION["active_layers"] = active
        ABLATION["mode"] = mode
        print(f"\n== {name} ({mode}) ==", flush=True)
        ppl, tokens = evaluate_ppl(
            model,
            input_ids,
            batch_size=args.batch_size,
            device=device,
        )
        if name == "base":
            base_ppl = ppl
        delta = ppl - base_ppl if base_ppl is not None else 0.0
        print(f"{name:10s} {tokens:8d} {ppl:10.4f} {delta:+10.4f}", flush=True)
        rows_out.append(
            {
                "condition": name,
                "mode": mode,
                "tokens": tokens,
                "ppl": ppl,
                "delta_vs_base": delta,
            }
        )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["condition", "mode", "tokens", "ppl", "delta_vs_base"],
        )
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"\nwrote {args.csv}", flush=True)

    # Brief ranking of single-layer treat deltas
    singles = [r for r in rows_out if r["condition"].startswith("L") and r["mode"] == "treat"]
    singles.sort(key=lambda r: -abs(r["delta_vs_base"]))
    print("\n===== largest |ΔPPL| layers =====", flush=True)
    for row in singles[:10]:
        print(
            f"{row['condition']} ppl={row['ppl']:.4f} delta={row['delta_vs_base']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
