#!/usr/bin/env python
"""Perplexity of PaliGemma's Gemma LM, with o/down BOS-input ablation.

Each sequence starts with <bos>. The ablation matches experiment 2: on that
token only, the top-k channels of an o_proj or down_proj input are set to the
median of the other tokens. The residual is not edited directly.

Examples:
  python tools/eval_paligemma_outlier_ppl.py --text /path/to/wikitext-test.txt --max-tokens 4096
  python tools/eval_paligemma_outlier_ppl.py --text /path/to/wikitext-test.txt --max-tokens 0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, GemmaConfig, GemmaModel

TOP_K = 8
CONDITIONS = ("base", "o", "down", "both")


def load_gemma(weights: Path) -> GemmaModel:
    index = json.loads((weights / "model.safetensors.index.json").read_text())
    wanted = {
        key: shard
        for key, shard in index["weight_map"].items()
        if key.startswith("language_model.model.")
    }
    state = {}
    for shard in sorted(set(wanted.values())):
        with safe_open(weights / shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in wanted:
                    state[key.removeprefix("language_model.model.")] = handle.get_tensor(key)
    config = GemmaConfig(
        vocab_size=257216,
        hidden_size=2048,
        intermediate_size=16384,
        num_hidden_layers=18,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        hidden_act="gelu_pytorch_tanh",
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        tie_word_embeddings=True,
    )
    model = GemmaModel(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"missing={missing[:8]} unexpected={unexpected[:8]}")
    model.eval()
    return model


def read_documents(path: Path) -> list[str]:
    if path.suffix == ".arrow":
        try:
            import pyarrow.ipc as ipc
        except ImportError as exc:
            raise SystemExit("Reading .arrow needs pyarrow. Pass a plain .txt file instead.") from exc
        with path.open("rb") as handle:
            table = ipc.open_stream(handle).read_all()
        column = "text" if "text" in table.column_names else table.column_names[0]
        rows = table.column(column).to_pylist()
    else:
        rows = path.read_text(encoding="utf-8").splitlines()
    docs = []
    for row in rows:
        text = (row or "").strip()
        if text:
            docs.append(text)
    if not docs:
        raise SystemExit(f"No documents in {path}.")
    return docs


def make_sequences(tokenizer, docs: list[str], seq_len: int, max_tokens: int) -> list[list[int]]:
    bos = int(tokenizer.bos_token_id)
    window = seq_len - 1
    sequences = []
    target_count = 0
    for doc in docs:
        ids = tokenizer(doc, add_special_tokens=True)["input_ids"]
        content = ids[1:] if ids and ids[0] == bos else ids
        if not content:
            continue
        for start in range(0, len(content), window):
            piece = content[start : start + window]
            if not piece:
                continue
            sequences.append([bos, *piece])
            target_count += len(piece)
            if max_tokens > 0 and target_count >= max_tokens:
                return sequences
    return sequences


def edit_bos(hidden: torch.Tensor) -> None:
    bos = hidden[0, 0]
    others = hidden[0, 1:]
    if others.shape[0] == 0:
        return
    for channel in torch.topk(bos.abs(), k=min(TOP_K, bos.numel())).indices.tolist():
        bos[channel] = others[:, channel].median()


def sequence_nll(model: GemmaModel, token_ids: list[int]) -> tuple[float, int]:
    ids = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        hidden = model(input_ids=ids, use_cache=False).last_hidden_state
        logits = F.linear(hidden[0, :-1].float(), model.embed_tokens.weight.float())
        nll = F.cross_entropy(logits, ids[0, 1:], reduction="sum")
    return float(nll.item()), int(ids.shape[1] - 1)


def perplexity(model: GemmaModel, sequences: list[list[int]]) -> tuple[float, int]:
    total_nll = 0.0
    total_tokens = 0
    for index, token_ids in enumerate(sequences, start=1):
        nll, count = sequence_nll(model, token_ids)
        total_nll += nll
        total_tokens += count
        if index == 1 or index % 5 == 0 or index == len(sequences):
            running = math.exp(total_nll / total_tokens)
            print(f"  {index}/{len(sequences)} tokens={total_tokens} ppl={running:.4f}", flush=True)
    return math.exp(total_nll / total_tokens), total_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("/tmp/pali-weights"))
    parser.add_argument("--tokenizer", type=Path, default=Path("/data/share/paligemma-3b-pt-224"))
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 text, one document per line, or a .arrow file.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=4096, help="Predicted tokens to score. 0 means the whole file.")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    docs = read_documents(args.text)
    sequences = make_sequences(tokenizer, docs, args.seq_len, args.max_tokens)
    if not sequences:
        raise SystemExit("No sequences of length >= 2.")
    predicted = sum(len(item) - 1 for item in sequences)
    print(f"documents={len(docs)} sequences={len(sequences)} predicted_tokens={predicted}", flush=True)

    model = load_gemma(args.weights)
    state = {"which": set()}

    def hook(kind):
        def pre(_module, inputs):
            if kind in state["which"]:
                edit_bos(inputs[0])

        return pre

    for layer in model.layers:
        layer.self_attn.o_proj.register_forward_pre_hook(hook("o"))
        layer.mlp.down_proj.register_forward_pre_hook(hook("down"))

    conditions = {
        "base": set(),
        "o": {"o"},
        "down": {"down"},
        "both": {"o", "down"},
    }
    print(f"{'condition':8s} {'tokens':>8s} {'ppl':>10s}")
    for name, which in conditions.items():
        print(f"\n== {name} ==", flush=True)
        state["which"] = which
        ppl, tokens = perplexity(model, sequences)
        print(f"{name:8s} {tokens:8d} {ppl:10.4f}", flush=True)


if __name__ == "__main__":
    main()
