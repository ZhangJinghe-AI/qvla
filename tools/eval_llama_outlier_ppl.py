#!/usr/bin/env python
"""WikiText-2 PPL for Llama, matching RotLLM's evaluator.

Data protocol follows RotLLM ``utils/data_utils.get_wikitext2(eval_mode=True)``
and ``evaluator/utils/evaluator.py``:

  1. Join WikiText-2 test rows with ``\"\\n\\n\"``.
  2. Tokenize once with ``add_bos_token=False``, ``add_eos_token=False``.
  3. Split into non-overlapping ``seq_len`` windows; drop the remainder.
  4. Average token NLL over all windows, then ``exp``.

Ablation (same spirit as experiment 2): set selected large activations of
``o_proj`` / ``down_proj`` inputs to the median of the *other* tokens in that
window. Use ``--rank-start`` / ``--rank-end`` for 1-based |value| ranks, and
``--token-scope``:

  bos      top-k by |act| on token 0 only (default; previous behavior)
  non_bos  pool all positions on tokens 1..T-1, take global top-k |act|
           (at most ``rank_end`` token×channel sites total, not per token)

Examples (from ``qvla/``)::

  uv run python tools/eval_llama_outlier_ppl.py --max-tokens 8192
  uv run python tools/eval_llama_outlier_ppl.py --max-tokens 8192 --rank-start 3 --rank-end 8
  uv run python tools/eval_llama_outlier_ppl.py --max-tokens 8192 --token-scope non_bos
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = Path("/data/share/Llama-3.2-3B")
DEFAULT_TEXT = Path("/tmp/wikitext-2-test.txt")
WIKITEXT_ARROW = Path(
    "/data/share/datasets/wikitext/wikitext-2-raw-v1/0.0.0/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-test.arrow"
)

# Filled from CLI in main(); ranks are 1-based inclusive.
ABLATION = {
    "rank_start": 1,
    "rank_end": 8,
    "token_scope": "bos",
    "replace_with": "median",  # median | zero
    "skip_layers": set(),  # layer indices that are never edited
}


def load_wikitext_rows(path: Path | None) -> list[str]:
    """Return WikiText-2 test rows, including empty strings when possible."""
    if path is not None and path.suffix != ".arrow":
        # Keep empty lines: RotLLM joins every HF row, including blanks.
        return path.read_text(encoding="utf-8").splitlines()

    arrow = path if path is not None and path.suffix == ".arrow" else WIKITEXT_ARROW
    try:
        import pyarrow.ipc as ipc
    except ImportError:
        if path is None:
            raise SystemExit(
                f"Need a text file or pyarrow to read {arrow}. "
                f"Pass --text {DEFAULT_TEXT}"
            )
        return path.read_text(encoding="utf-8").splitlines()
    with arrow.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    column = "text" if "text" in table.column_names else table.column_names[0]
    return [row if row is not None else "" for row in table.column(column).to_pylist()]


def build_testenc(tokenizer, rows: list[str], seq_len: int, max_tokens: int) -> torch.Tensor:
    """Return ``input_ids`` of shape ``[nsamples, seq_len]``."""
    text = "\n\n".join(rows)
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded.input_ids  # [1, text_len]
    print(f"tokenized_len={input_ids.shape[1]}", flush=True)
    if max_tokens > 0:
        # Keep whole windows only, but stop once we have enough predicted tokens.
        # Each window contributes (seq_len - 1) predicted tokens.
        needed = ((max_tokens + seq_len - 2) // (seq_len - 1)) * seq_len
        input_ids = input_ids[:, :needed]
    nsamples = int(input_ids.numel() // seq_len)
    if nsamples < 1:
        raise SystemExit(f"Need at least {seq_len} tokens after tokenization.")
    input_ids = input_ids[:, : nsamples * seq_len].view(nsamples, seq_len)
    print(f"windows={nsamples} seq_len={seq_len} predicted_tokens={nsamples * (seq_len - 1)}", flush=True)
    return input_ids


def _replacement_value(seq: torch.Tensor, token: int, channel: int) -> torch.Tensor | float:
    """Value written over the outlier: median of other tokens, or 0."""
    if ABLATION["replace_with"] == "zero":
        return 0.0
    others = torch.cat([seq[:token], seq[token + 1 :]], dim=0)
    return others[:, channel].median()


def edit_activations(hidden: torch.Tensor) -> None:
    """In-place ablation on bos top-k channels or global non-bos top-k sites."""
    if hidden.ndim != 3 or hidden.shape[1] < 2:
        return
    rank_start = int(ABLATION["rank_start"])
    rank_end = int(ABLATION["rank_end"])
    scope = str(ABLATION["token_scope"])
    if rank_start < 1 or rank_end < rank_start:
        raise RuntimeError(f"bad ranks: start={rank_start} end={rank_end}")
    for batch in range(hidden.shape[0]):
        seq = hidden[batch]  # [T, C]
        if scope == "bos":
            target = seq[0]
            k = min(rank_end, int(target.numel()))
            if k < rank_start:
                continue
            chosen = torch.topk(target.abs(), k=k).indices[rank_start - 1 : rank_end]
            for channel in chosen.tolist():
                target[channel] = _replacement_value(seq, 0, channel)
            continue
        if scope == "non_bos":
            # Pool tokens 1..T-1 × all channels; edit global top-|act| sites.
            pool = seq[1:]  # [T-1, C]
            flat = pool.reshape(-1)
            k = min(rank_end, int(flat.numel()))
            if k < rank_start:
                continue
            flat_idx = torch.topk(flat.abs(), k=k).indices[rank_start - 1 : rank_end]
            width = int(seq.shape[1])
            for idx in flat_idx.tolist():
                token = 1 + int(idx) // width
                channel = int(idx) % width
                seq[token, channel] = _replacement_value(seq, token, channel)
            continue
        raise RuntimeError(f"unknown token_scope={scope!r}")


def install_ablation_hooks(model, state: dict) -> None:
    skip = ABLATION["skip_layers"]

    def make_hook(kind: str, layer_idx: int):
        def pre(_module, inputs):
            if layer_idx in skip:
                return
            if kind in state["which"]:
                edit_activations(inputs[0])

        return pre

    for layer_idx, layer in enumerate(model.model.layers):
        layer.self_attn.o_proj.register_forward_pre_hook(make_hook("o", layer_idx))
        layer.mlp.down_proj.register_forward_pre_hook(make_hook("down", layer_idx))


@torch.no_grad()
def evaluate_ppl(
    model,
    input_ids: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, int]:
    """RotLLM-style windowed PPL. ``input_ids`` is ``[nsamples, seq_len]``."""
    model.eval()
    nsamples, seq_len = input_ids.shape
    nlls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    for start in range(0, nsamples, batch_size):
        batch = input_ids[start : start + batch_size].to(device)
        outputs = model(input_ids=batch, use_cache=False)
        logits = outputs.logits
        shift_logits = logits[:, :-1, :].float().cpu()
        shift_labels = batch[:, 1:].cpu()
        loss = loss_fct(shift_logits.permute(0, 2, 1), shift_labels)
        nlls.append(loss.float().mean(dim=1))
        done = min(start + batch_size, nsamples)
        if done == batch_size or done % max(batch_size * 4, 1) == 0 or done == nsamples:
            running = torch.exp(torch.cat(nlls).mean()).item()
            print(
                f"  windows={done}/{nsamples} "
                f"tokens={done * (seq_len - 1)} ppl={running:.4f}",
                flush=True,
            )
    nlls_tensor = torch.cat(nlls)
    ppl = float(torch.exp(nlls_tensor.mean()).item())
    tokens = int(nsamples * (seq_len - 1))
    return ppl, tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--text",
        type=Path,
        default=None,
        help="WikiText-2 test rows (one HF row per line). Default: local arrow or /tmp/wikitext-2-test.txt",
    )
    parser.add_argument("--seq-len", type=int, default=2048, help="RotLLM default is 2048.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Approx. predicted tokens to score. 0 = full WikiText-2 test.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=("float16", "bfloat16", "float32"),
    )
    parser.add_argument(
        "--rank-start",
        type=int,
        default=1,
        help="1-based inclusive start rank by |activation| on the edited token (1=largest).",
    )
    parser.add_argument(
        "--rank-end",
        type=int,
        default=8,
        help="1-based inclusive end rank by |activation| on the edited token.",
    )
    parser.add_argument(
        "--token-scope",
        choices=("bos", "non_bos"),
        default="bos",
        help="bos=top-k on token 0; non_bos=global top-k |act| among tokens 1..T-1.",
    )
    parser.add_argument(
        "--replace-with",
        choices=("median", "zero"),
        default="median",
        help="What to write over ablated outliers (default median; use zero to hard-zero).",
    )
    parser.add_argument(
        "--skip-layers",
        type=str,
        default="",
        help="Comma-separated layer indices that are never ablated, e.g. 0,1,6,7.",
    )
    args = parser.parse_args()
    if args.rank_start < 1 or args.rank_end < args.rank_start:
        raise SystemExit(f"bad ranks: --rank-start {args.rank_start} --rank-end {args.rank_end}")
    skip_layers: set[int] = set()
    if args.skip_layers.strip():
        skip_layers = {int(x.strip()) for x in args.skip_layers.split(",") if x.strip()}
    ABLATION["rank_start"] = args.rank_start
    ABLATION["rank_end"] = args.rank_end
    ABLATION["token_scope"] = args.token_scope
    ABLATION["replace_with"] = args.replace_with
    ABLATION["skip_layers"] = skip_layers

    text_path = args.text
    if text_path is None and DEFAULT_TEXT.exists():
        text_path = DEFAULT_TEXT
    rows = load_wikitext_rows(text_path)
    print(
        f"rows={len(rows)} model={args.model} "
        f"ablate_ranks={args.rank_start}..{args.rank_end} "
        f"token_scope={args.token_scope} replace_with={args.replace_with} "
        f"skip_layers={sorted(skip_layers) if skip_layers else 'none'}",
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
    input_ids = build_testenc(tokenizer, rows, args.seq_len, args.max_tokens)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CUDA unavailable, running on CPU.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False

    state = {"which": set()}
    install_ablation_hooks(model, state)

    conditions = {
        "base": set(),
        "o": {"o"},
        "down": {"down"},
        "both": {"o", "down"},
    }
    print(f"{'condition':8s} {'tokens':>8s} {'ppl':>10s}", flush=True)
    for name, which in conditions.items():
        print(f"\n== {name} ==", flush=True)
        state["which"] = which
        ppl, tokens = evaluate_ppl(
            model,
            input_ids,
            batch_size=args.batch_size,
            device=device,
        )
        print(f"{name:8s} {tokens:8d} {ppl:10.4f}", flush=True)


if __name__ == "__main__":
    main()
