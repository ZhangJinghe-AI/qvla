#!/usr/bin/env python
"""Which language tokens are clipped by the channel-level rule.

Rule, per LLM linear and channel, on real language tokens after the first
one (pad and token 0 excluded):

    select if median(|x|) / amax(|x|) < 0.05
    tau = mean(|x|) + 3 * std(|x|)
    a value is clipped when the channel is selected and |x| > tau
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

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

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
RATIO = 0.05
STD_K = 3.0


def _linears(model):
    found = []
    for index, layer in enumerate(model.paligemma_lm.layers):
        modules = {
            "qkv_proj": layer.qkv_proj,
            "o_proj": layer.o_proj,
            "gate_up_proj": layer.mlp.gate_up_proj,
            "down_proj": layer.mlp.down_proj,
        }
        for kind, module in modules.items():
            found.append((index, kind, module))
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    args = parser.parse_args()

    adapter = clipfit._adapter_from_args(args, max_batch_size=args.microbatch_size)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    adapter._ensure_processor()
    tokenizer = adapter._processor.tokenizer
    sched = adapter.engine.entry.scheduler
    n_img = int(sched.image_token_count)
    linears = _linears(model)
    pieces: dict[tuple[int, str], list[torch.Tensor]] = {
        (index, kind): [] for index, kind, _module in linears
    }
    token_ids: list[list[int]] = []
    prompts: list[str] = []
    live_ids: list[list[list[int]]] = [[]]
    live_n_ps = [0]

    def make_hook(index: int, kind: str, width: int):
        def hook(_module, inputs):
            ids = live_ids[0]
            n_ps = live_n_ps[0]
            actual_b = len(ids)
            act = inputs[0].detach()
            rows = int(act.numel() // width)
            if rows % n_ps != 0:
                raise RuntimeError(f"L{index} {kind} rows={rows} n_ps={n_ps}.")
            batch = act.reshape(rows // n_ps, n_ps, width)[:actual_b].abs().float()
            for sample, id_row in enumerate(ids):
                if len(id_row) < 1:
                    continue
                pieces[(index, kind)].append(batch[sample, n_img + 1 : n_img + len(id_row)].cpu())
            return None

        return hook

    handles = []
    for index, kind, module in linears:
        width = int(module.weight.shape[1])
        handles.append(module.register_forward_pre_hook(make_hook(index, kind, width)))

    install_per_sample_calibration_noise(adapter, build_seed=0, noise_ensemble_k=1)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    try:
        for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            print(f"[lang-clip] samples={indices[0]}..{indices[-1]}", flush=True)
            request = rmse_tool._make_request(adapter, observations, indices, 0)
            lang_lens = [int(v) for v in request.lang_lens.tolist()]
            ids = []
            for row, lang_len in enumerate(lang_lens):
                if lang_len < 2:
                    raise RuntimeError(f"lang_len={lang_len} has no token after the first.")
                id_row = [int(v) for v in request.input_ids[row, :lang_len].tolist()]
                ids.append(id_row)
                token_ids.append(id_row[1:])
                prompts.append(tokenizer.decode(id_row, skip_special_tokens=False))
            live_ids[0] = ids
            live_n_ps[0] = int(sched._bucket_n_per_sample(max(lang_lens)))
            before = len(pieces[(0, "qkv_proj")])
            _ = rmse_tool._run_engine(adapter, request, lambda _step: None)
            if len(pieces[(0, "qkv_proj")]) - before != len(ids):
                raise RuntimeError("qkv hook did not run once per sample.")
    finally:
        for handle in handles:
            handle.remove()

    flat_ids = [token for row in token_ids for token in row]
    token_text = {
        token: tokenizer.convert_ids_to_tokens(token) for token in set(flat_ids)
    }
    labels = [token_text[token] for token in flat_ids]
    if any(len(pieces[(0, kind)]) != len(token_ids) for kind in KINDS):
        raise RuntimeError("not every linear collected every sample.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.txt").write_text("\n".join(prompts) + "\n", encoding="utf-8")

    element_counts: Counter[str] = Counter()
    position_counts: Counter[str] = Counter()
    kind_counts: dict[str, Counter[str]] = {kind: Counter() for kind in KINDS}
    summary_rows = []
    for index in range(18):
        for kind in KINDS:
            values = torch.cat(pieces[(index, kind)], dim=0)
            if values.shape[0] != len(labels):
                raise RuntimeError(
                    f"L{index} {kind} tokens {values.shape[0]} != {len(labels)}."
                )
            median = values.median(dim=0).values
            amax = values.amax(dim=0)
            selected = (amax > 0) & (median / amax < RATIO)
            std = values.std(dim=0, unbiased=False)
            tau = values.mean(dim=0) + STD_K * std
            clipped = selected.unsqueeze(0) & (values > tau)
            n_clip = int(clipped.sum().item())
            summary_rows.append(
                {
                    "layer": index,
                    "kind": kind,
                    "channels": int(values.shape[1]),
                    "selected_channels": int(selected.sum().item()),
                    "clipped_elements": n_clip,
                    "clipped_positions": int(clipped.any(dim=1).sum().item()),
                }
            )
            if n_clip == 0:
                continue
            positions = clipped.any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
            for pos in positions:
                position_counts[labels[pos]] += 1
            rows, cols = clipped.nonzero(as_tuple=True)
            for row in rows.tolist():
                element_counts[labels[row]] += 1
                kind_counts[kind][labels[row]] += 1

    with (out / "by_layer.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (out / "tokens.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["token", "clipped_elements", "clipped_positions"])
        for token, count in element_counts.most_common():
            writer.writerow([token, count, position_counts[token]])
    print(f"samples={len(prompts)} language_tokens_after_first={len(labels)}", flush=True)
    print("top tokens by clipped elements:", flush=True)
    for token, count in element_counts.most_common(20):
        print(f"  {count:8d}  positions={position_counts[token]:4d}  {token}", flush=True)
    for kind in KINDS:
        top = kind_counts[kind].most_common(5)
        print(f"{kind}: " + ", ".join(f"{name}={n}" for name, n in top), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
