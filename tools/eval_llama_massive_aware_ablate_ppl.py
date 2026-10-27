#!/usr/bin/env python
"""Massive-aware o/down outlier ablation → WikiText PPL.

Pipeline
--------
1. **Discover** massive (token, channel) on residual *before* RMSNorm
   (paper rule: ``|x|>100`` and ``|x| >= 1000 * median(|seq|)``), using a
   calibration subset of WikiText windows.  The discovered token/channel
   ids are treated as special on *every* layer.

2. **Probe** which o/down outliers on those special tokens affect residual
   massive.  For each (site, layer, special-token, |act|-rank k) on calib
   windows: zero that one activation, measure

       impact = mean_c |h_after[c] - h_base[c]|
                (c over discovered massive channels, on special tokens,
                 residual entering layer L+1 / final hidden)

       score  = impact / |outlier|     # subplot-2 style normalization

   Average ``score`` over calib windows.  If ``score < --norm-threshold``,
   mark that (site, layer, rank) as **safe to cut**; otherwise **keep**.

3. **PPL**: on eval windows, at every layer's o/down, on each special token,
   zero the current |act| rank-k channels whose (site, layer, rank) was
   marked safe.  Report base vs ablated PPL.

Examples (from ``qvla/``)::

  # Fast (recommended): writeback probe ≈ 1 forward
  CUDA_VISIBLE_DEVICES=0 uv run python tools/eval_llama_massive_aware_ablate_ppl.py \\
    --text ../../tmp/wikitext-2-test.txt \\
    --calib-tokens 4096 --max-tokens 8192 \\
    --top-k 8 --probe-mode writeback --ablate-below-quantile 0.8 \\
    --output-dir /tmp/massive_aware_ablate

  # Slow exact zero-and-remeasure probe
  CUDA_VISIBLE_DEVICES=0 uv run python tools/eval_llama_massive_aware_ablate_ppl.py \\
    --text ../../tmp/wikitext-2-test.txt \\
    --probe-mode forward --probe-windows 1 --norm-threshold 0.05 \\
    --output-dir /tmp/massive_aware_ablate_fwd
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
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

ABS_MIN = 100.0
MEDIAN_RATIO = 1000.0


def discover_massive_positions(
    model,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
    min_pair_frac: float,
) -> tuple[list[int], list[int], dict]:
    """Return (special_tokens, massive_channels, debug_info).

    Scans residual inputs (pre layer RMSNorm) over all layers × calib windows.
    """
    n_layers = len(model.model.layers)
    pair_counts: Counter[tuple[int, int]] = Counter()
    token_counts: Counter[int] = Counter()
    channel_counts: Counter[int] = Counter()
    n_obs = 0  # layer × window

    residual: dict[int, torch.Tensor] = {}

    def make_res(idx: int):
        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            residual[idx] = h.detach()

        return pre

    handles = [
        layer.register_forward_pre_hook(make_res(i), with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
    ]
    try:
        for w in range(input_ids.shape[0]):
            ids = input_ids[w : w + 1].to(device)
            residual.clear()
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)
            for L in range(n_layers):
                # [T, C] float
                act = residual[L][0].float()
                mag = act.abs()
                med = float(mag.median().item())
                if med <= 0:
                    continue
                massive = (mag > ABS_MIN) & (mag >= MEDIAN_RATIO * med)
                n_obs += 1
                if not bool(massive.any()):
                    continue
                tok_idx, ch_idx = massive.nonzero(as_tuple=True)
                # unique pairs in this layer
                pairs = torch.stack((tok_idx, ch_idx), dim=1).unique(dim=0)
                seen_tok = set()
                seen_ch = set()
                for t, c in pairs.tolist():
                    pair_counts[(int(t), int(c))] += 1
                    seen_tok.add(int(t))
                    seen_ch.add(int(c))
                for t in seen_tok:
                    token_counts[t] += 1
                for c in seen_ch:
                    channel_counts[c] += 1
    finally:
        for h in handles:
            h.remove()

    if n_obs < 1 or not pair_counts:
        raise RuntimeError(
            "No paper-massive (token, channel) found on residual inputs. "
            "Try more calib windows or check the model."
        )

    thr = max(1, int(np.ceil(min_pair_frac * n_obs)))
    kept_pairs = [(t, c) for (t, c), n in pair_counts.items() if n >= thr]
    if not kept_pairs:
        # fallback: most common pairs
        kept_pairs = [p for p, _ in pair_counts.most_common(8)]

    special_tokens = sorted({t for t, _ in kept_pairs})
    massive_channels = sorted({c for _, c in kept_pairs})
    info = {
        "n_obs_layer_window": n_obs,
        "pair_count_threshold": thr,
        "min_pair_frac": min_pair_frac,
        "kept_pairs": [{"token": t, "channel": c, "count": pair_counts[(t, c)]} for t, c in kept_pairs],
        "top_tokens": token_counts.most_common(10),
        "top_channels": channel_counts.most_common(10),
    }
    return special_tokens, massive_channels, info


def _build_policy_from_scores(
    score_sum: dict[tuple[str, int, int], float],
    score_n: dict[tuple[str, int, int], int],
    *,
    n_layers: int,
    top_k: int,
    sites: tuple[str, ...],
    norm_threshold: float | None,
    ablate_below_quantile: float | None,
    special_tokens: list[int],
    massive_channels: list[int],
    probe_mode: str,
) -> tuple[dict, dict]:
    ranks = list(range(1, top_k + 1))
    table = []
    scores_all = []
    for site in sites:
        for L in range(n_layers):
            for rank in ranks:
                key = (site, L, rank)
                n = max(score_n.get(key, 0), 1)
                mean_score = score_sum.get(key, 0.0) / n
                scores_all.append(mean_score)
                table.append(
                    {
                        "site": site,
                        "layer": L,
                        "rank": rank,
                        "mean_norm_impact": mean_score,
                        "n": score_n.get(key, 0),
                    }
                )

    if ablate_below_quantile is not None:
        cut = float(np.quantile(scores_all, ablate_below_quantile)) if scores_all else 0.0
        rule = f"ablate if score <= quantile({ablate_below_quantile})={cut:.6g}"
        for row in table:
            row["ablate"] = bool(row["mean_norm_impact"] <= cut)
    else:
        thr = 0.05 if norm_threshold is None else float(norm_threshold)
        cut = thr
        rule = f"ablate if score < {thr}"
        for row in table:
            row["ablate"] = bool(row["mean_norm_impact"] < thr)

    policy: dict[str, dict[str, list[bool]]] = {
        site: {str(L): [False] * top_k for L in range(n_layers)} for site in sites
    }
    for row in table:
        policy[row["site"]][str(row["layer"])][row["rank"] - 1] = row["ablate"]

    meta = {
        "probe_mode": probe_mode,
        "decision_rule": rule,
        "score_cut": cut,
        "norm_threshold": norm_threshold,
        "ablate_below_quantile": ablate_below_quantile,
        "top_k": top_k,
        "special_tokens": special_tokens,
        "massive_channels": massive_channels,
        "score_min": float(min(scores_all)) if scores_all else 0.0,
        "score_median": float(np.median(scores_all)) if scores_all else 0.0,
        "score_max": float(max(scores_all)) if scores_all else 0.0,
        "n_ablate": sum(1 for r in table if r["ablate"]),
        "n_keep": sum(1 for r in table if not r["ablate"]),
        "table": table,
    }
    return policy, meta


@torch.no_grad()
def probe_norm_impact_policy_writeback(
    model,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
    special_tokens: list[int],
    massive_channels: list[int],
    top_k: int,
    norm_threshold: float | None,
    ablate_below_quantile: float | None,
) -> tuple[dict, dict]:
    """Fast probe: one forward / window, score = mean_c |W[c, ch]| (= impact/|x| to 1st order).

    Zeroing input channel ``ch`` changes residual channel ``c`` by ``-W[c,ch]*x[ch]``,
    so ``|Δh[c]|/|x[ch]| = |W[c,ch]|``. Averaging over massive ``c`` gives the
    subplot-2 style normalized impact under a linear write-back model.
    """
    n_layers = len(model.model.layers)
    ranks = list(range(1, top_k + 1))
    sites = ("o", "down")
    ch_idx = torch.tensor(massive_channels, dtype=torch.long)

    # Pre-slice weight rows for massive channels: [n_mass, in]
    W_rows: dict[tuple[str, int], torch.Tensor] = {}
    for L, layer in enumerate(model.model.layers):
        Wo = layer.self_attn.o_proj.weight.detach().float().cpu()
        Wd = layer.mlp.down_proj.weight.detach().float().cpu()
        W_rows[("o", L)] = Wo.index_select(0, ch_idx).abs()  # [n_mass, C]
        W_rows[("down", L)] = Wd.index_select(0, ch_idx).abs()

    act_cache: dict[tuple[str, int], torch.Tensor] = {}

    def make_act(site: str, idx: int):
        def pre(_m, inputs):
            act_cache[(site, idx)] = inputs[0][0].detach().float().cpu()

        return pre

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_act("o", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_act("down", i)))

    score_sum: dict[tuple[str, int, int], float] = {
        (site, L, rank): 0.0 for site in sites for L in range(n_layers) for rank in ranks
    }
    score_n: dict[tuple[str, int, int], int] = {
        (site, L, rank): 0 for site in sites for L in range(n_layers) for rank in ranks
    }

    n_win = input_ids.shape[0]
    for w in range(n_win):
        ids = input_ids[w : w + 1].to(device)
        act_cache.clear()
        print(f"[probe:writeback] window {w}/{n_win}", flush=True)
        model(input_ids=ids, use_cache=False)
        for site in sites:
            for L in range(n_layers):
                act = act_cache[(site, L)]
                Wabs = W_rows[(site, L)]  # [n_mass, C]
                for t in special_tokens:
                    if t >= act.shape[0]:
                        continue
                    vec = act[t]
                    k = min(top_k, int(vec.numel()))
                    top = torch.topk(vec.abs(), k=k)
                    for rank in ranks:
                        if rank > k:
                            continue
                        ch = int(top.indices[rank - 1].item())
                        # score = mean_c |W[c,ch]|  (== |Δh|/|x| under linear writeback)
                        score = float(Wabs[:, ch].mean().item())
                        key = (site, L, rank)
                        score_sum[key] += score
                        score_n[key] += 1
        print(f"  window {w} scored", flush=True)

    for h in handles:
        h.remove()

    return _build_policy_from_scores(
        score_sum,
        score_n,
        n_layers=n_layers,
        top_k=top_k,
        sites=sites,
        norm_threshold=norm_threshold,
        ablate_below_quantile=ablate_below_quantile,
        special_tokens=special_tokens,
        massive_channels=massive_channels,
        probe_mode="writeback",
    )


@torch.no_grad()
def probe_norm_impact_policy_forward(
    model,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
    special_tokens: list[int],
    massive_channels: list[int],
    top_k: int,
    norm_threshold: float | None,
    ablate_below_quantile: float | None,
) -> tuple[dict, dict]:
    """Slow exact probe: full forward per (site, layer, token, rank) zeroing."""
    n_layers = len(model.model.layers)
    ranks = list(range(1, top_k + 1))
    sites = ("o", "down")

    abl: dict = {"spec": None}
    residual_t0: dict[int, torch.Tensor] = {}
    final_hidden: list[torch.Tensor | None] = [None]
    act_cache: dict[tuple[str, int], torch.Tensor] = {}

    def make_res(idx: int):
        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            residual_t0[idx] = h[0].detach().float().cpu()

        return pre

    def make_act(site: str, idx: int):
        def pre(_m, inputs):
            act_cache[(site, idx)] = inputs[0][0].detach().float().cpu()

        return pre

    def make_abl(site: str, idx: int):
        def pre(_m, inputs):
            spec = abl["spec"]
            if spec is None:
                return
            if spec["site"] != site or spec["layer"] != idx:
                return
            inputs[0][:, spec["token"], spec["channel"]] = 0

        return pre

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_pre_hook(make_res(i), with_kwargs=True))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_act("o", i)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_abl("o", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_act("down", i)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_abl("down", i)))

    def sticky_after(layer_L: int) -> torch.Tensor:
        if layer_L >= n_layers - 1:
            h = final_hidden[0]
        else:
            h = residual_t0[layer_L + 1]
        assert h is not None
        rows = [h[t, massive_channels] for t in special_tokens if t < h.shape[0]]
        if not rows:
            return torch.zeros(len(massive_channels))
        return torch.stack(rows, dim=0)

    def forward(ids: torch.Tensor) -> None:
        residual_t0.clear()
        act_cache.clear()
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        final_hidden[0] = out.hidden_states[-1][0].detach().float().cpu()

    score_sum: dict[tuple[str, int, int], float] = {
        (site, L, rank): 0.0 for site in sites for L in range(n_layers) for rank in ranks
    }
    score_n: dict[tuple[str, int, int], int] = {
        (site, L, rank): 0 for site in sites for L in range(n_layers) for rank in ranks
    }

    n_win = input_ids.shape[0]
    for w in range(n_win):
        ids = input_ids[w : w + 1].to(device)
        print(f"[probe:forward] window {w}/{n_win}", flush=True)
        abl["spec"] = None
        forward(ids)
        base = {L: sticky_after(L).clone() for L in range(n_layers)}
        # freeze rank channels from baseline acts
        baseline_acts = {k: v.clone() for k, v in act_cache.items()}

        for site in sites:
            for L in range(n_layers):
                act = baseline_acts[(site, L)]
                for t in special_tokens:
                    if t >= act.shape[0]:
                        continue
                    vec = act[t]
                    k = min(top_k, int(vec.numel()))
                    top = torch.topk(vec.abs(), k=k)
                    for rank in ranks:
                        if rank > k:
                            continue
                        ch = int(top.indices[rank - 1].item())
                        ov = float(vec[ch].item())
                        abl["spec"] = {
                            "site": site,
                            "layer": L,
                            "token": t,
                            "channel": ch,
                        }
                        forward(ids)
                        cur = sticky_after(L)
                        impact = float((cur - base[L]).abs().mean().item())
                        score = impact / max(abs(ov), 1e-12)
                        key = (site, L, rank)
                        score_sum[key] += score
                        score_n[key] += 1
                print(f"  {site} L{L:02d} done", flush=True)

    for h in handles:
        h.remove()

    return _build_policy_from_scores(
        score_sum,
        score_n,
        n_layers=n_layers,
        top_k=top_k,
        sites=sites,
        norm_threshold=norm_threshold,
        ablate_below_quantile=ablate_below_quantile,
        special_tokens=special_tokens,
        massive_channels=massive_channels,
        probe_mode="forward",
    )


def install_policy_hooks(model, state: dict) -> None:
    """state: enabled, policy, special_tokens, top_k."""

    def make_hook(site: str, layer_idx: int):
        def pre(_m, inputs):
            if not state.get("enabled"):
                return
            policy = state["policy"][site][str(layer_idx)]  # list[bool] len top_k
            tokens = state["special_tokens"]
            top_k = state["top_k"]
            hidden = inputs[0]  # [B,T,C]
            for b in range(hidden.shape[0]):
                for t in tokens:
                    if t >= hidden.shape[1]:
                        continue
                    vec = hidden[b, t]
                    k = min(top_k, int(vec.numel()))
                    idxs = torch.topk(vec.abs(), k=k).indices
                    for rank in range(1, k + 1):
                        if policy[rank - 1]:
                            hidden[b, t, int(idxs[rank - 1])] = 0

        return pre

    for i, layer in enumerate(model.model.layers):
        layer.self_attn.o_proj.register_forward_pre_hook(make_hook("o", i))
        layer.mlp.down_proj.register_forward_pre_hook(make_hook("down", i))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--text", type=Path, default=None)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--calib-tokens",
        type=int,
        default=4096,
        help="Approx. predicted tokens for discovery+probe (fewer = faster probe).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Approx. predicted tokens for final PPL (0 = full test).",
    )
    p.add_argument("--top-k", type=int, default=8, help="|act| ranks on special tokens.")
    p.add_argument(
        "--probe-mode",
        choices=("writeback", "forward"),
        default="writeback",
        help="writeback: fast 1st-order |W[c,ch]| score (default). "
        "forward: slow exact zero-and-remeasure (old behavior).",
    )
    p.add_argument(
        "--norm-threshold",
        type=float,
        default=None,
        help="Ablate if mean score < this. For writeback, prefer --ablate-below-quantile.",
    )
    p.add_argument(
        "--ablate-below-quantile",
        type=float,
        default=0.8,
        help="Ablate if score <= this quantile of all (site,layer,rank) scores "
        "(default 0.8 ⇒ keep top 20%%). Ignored if --norm-threshold is set.",
    )
    p.add_argument(
        "--probe-windows",
        type=int,
        default=1,
        help="Only use the first N calib windows for probing (default 1).",
    )
    p.add_argument(
        "--min-pair-frac",
        type=float,
        default=0.05,
        help="Keep (token,channel) if it is massive in >= this fraction of layer×window obs.",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/massive_aware_ablate"))
    p.add_argument(
        "--skip-probe",
        action="store_true",
        help="Load policy.json from output-dir and only run PPL.",
    )
    args = p.parse_args()
    if args.norm_threshold is not None:
        args.ablate_below_quantile = None
    elif args.probe_mode == "forward" and args.ablate_below_quantile == 0.8:
        # keep old-style absolute threshold default for exact forward probe
        args.norm_threshold = 0.05
        args.ablate_below_quantile = None

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    text_path = args.text
    if text_path is None and DEFAULT_TEXT.exists():
        text_path = DEFAULT_TEXT
    rows = load_wikitext_rows(text_path)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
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
    calib_ids = build_testenc(tokenizer, rows, args.seq_len, args.calib_tokens)
    eval_ids = build_testenc(tokenizer, rows, args.seq_len, args.max_tokens)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False

    policy_path = out / "policy.json"
    discover_path = out / "discover.json"

    if args.skip_probe and policy_path.exists():
        blob = json.loads(policy_path.read_text(encoding="utf-8"))
        policy = blob["policy"]
        special_tokens = blob["special_tokens"]
        massive_channels = blob["massive_channels"]
        print(f"loaded policy from {policy_path}", flush=True)
    else:
        print("===== 1) discover massive (token, channel) =====", flush=True)
        special_tokens, massive_channels, info = discover_massive_positions(
            model,
            calib_ids,
            device=device,
            min_pair_frac=args.min_pair_frac,
        )
        discover_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(
            f"special_tokens={special_tokens} massive_channels={massive_channels}",
            flush=True,
        )
        print(f"wrote {discover_path}", flush=True)

        print("===== 2) probe norm-impact policy =====", flush=True)
        probe_ids = calib_ids[: max(1, min(args.probe_windows, calib_ids.shape[0]))]
        if args.probe_mode == "writeback":
            print(
                f"probe_mode=writeback windows={probe_ids.shape[0]} "
                f"(1 forward/window; score=mean|W[massive,ch]|)",
                flush=True,
            )
            policy, meta = probe_norm_impact_policy_writeback(
                model,
                probe_ids,
                device=device,
                special_tokens=special_tokens,
                massive_channels=massive_channels,
                top_k=args.top_k,
                norm_threshold=args.norm_threshold,
                ablate_below_quantile=args.ablate_below_quantile,
            )
        else:
            print(
                f"probe_mode=forward windows={probe_ids.shape[0]} "
                f"(SLOW: ~{probe_ids.shape[0]*28*2*args.top_k*max(len(special_tokens),1)} full forwards)",
                flush=True,
            )
            policy, meta = probe_norm_impact_policy_forward(
                model,
                probe_ids,
                device=device,
                special_tokens=special_tokens,
                massive_channels=massive_channels,
                top_k=args.top_k,
                norm_threshold=args.norm_threshold,
                ablate_below_quantile=args.ablate_below_quantile,
            )
        print(
            f"scores: min={meta['score_min']:.6g} med={meta['score_median']:.6g} "
            f"max={meta['score_max']:.6g} | rule: {meta['decision_rule']}",
            flush=True,
        )
        blob = {
            "policy": policy,
            "special_tokens": special_tokens,
            "massive_channels": massive_channels,
            "meta": meta,
        }
        policy_path.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        print(
            f"ablate={meta['n_ablate']} keep={meta['n_keep']} "
            f"threshold={args.norm_threshold}",
            flush=True,
        )
        print(f"wrote {policy_path}", flush=True)

    print("===== 3) PPL base vs massive-aware ablate =====", flush=True)
    state = {
        "enabled": False,
        "policy": policy,
        "special_tokens": special_tokens,
        "top_k": args.top_k,
    }
    install_policy_hooks(model, state)

    results = {}
    for name, enabled in (("base", False), ("ablate", True)):
        print(f"\n== {name} ==", flush=True)
        state["enabled"] = enabled
        ppl, tokens = evaluate_ppl(
            model, eval_ids, batch_size=args.batch_size, device=device
        )
        results[name] = {"ppl": ppl, "tokens": tokens}
        print(f"{name:8s} {tokens:8d} {ppl:10.4f}", flush=True)

    results_path = out / "ppl.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {results_path}", flush=True)
    if "base" in results and "ablate" in results:
        print(
            f"delta_ppl={results['ablate']['ppl'] - results['base']['ppl']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
