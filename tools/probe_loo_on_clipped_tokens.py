#!/usr/bin/env python
"""Leave-one-out Value gap, but only on tokens that *your clip recipe* would hit.

Selection (per layer, on that layer's ``qkv_proj`` input):
  excess_t = sum_c ReLU(|x_{t,c}| - a_c)
  image set  = image tokens with excess_t > 0  (if many, keep top-K by excess)
  language set = language tokens with excess_t > 0 (top-K by excess)

Then, using *pre-clip* attention/values (same leave-one-out formulas as before):
  cos(v_t, v̄_{\\t}), and for image: neighbor mass fraction of α^{(-t)}.

Clip recipe (matches build_tmp.sh LLM clip):
  fit on image tokens; select channels with
    lower_median(|x|) < ratio * amax(|x|)  (default ratio=0.05);
  those channels use mean+3·std, else hard amax;
  then floor by language rest amax.

Example::

    CUDA_VISIBLE_DEVICES=5 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \\
      uv run python tools/probe_loo_on_clipped_tokens.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --tokenizer /data/share/paligemma-3b-pt-224 \\
      --median-amax-ratio 0.05 \\
      --output-dir /tmp/pi05_loo_clipped_tokens
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_pool_psm_clip_action_rmse as screen  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
import analyze_llm_clip_vs_noclip as clipcmp  # noqa: E402
import probe_attn_redistrib_value_sim as s2  # noqa: E402
from analyze_dit_budget_clip import select_fit_indices  # noqa: E402
from qvla.adapters.pi05 import attention_grad as ag  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import lower_median_is_below  # noqa: E402
from qvla.runtime.wrap import list_target_modules  # noqa: E402


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _select_queries(attn_hss: torch.Tensor, *, n_img: int) -> torch.Tensor:
    hmean = attn_hss.mean(dim=0)
    s_kv = int(hmean.shape[1])
    q_end = min(int(hmean.shape[0]), s_kv)
    q_start = n_img if q_end > n_img else 0
    q = hmean[q_start:q_end]
    if q.numel() == 0:
        q = hmean[:q_end]
    row = q.sum(dim=-1)
    keep = row > (row.max() * 0.05)
    if bool(keep.any()):
        q = q[keep]
    return q


def _qkv_name(layer_id: int) -> str:
    return f"paligemma_lm.layers.{layer_id}.qkv_proj"


def _fit_thresholds_median_ratio(
    adapter,
    model,
    batches,
    fit_index: list[int],
    *,
    fit_tokens: str,
    std_k: float,
    median_amax_ratio: float,
) -> tuple[list[tuple[str, torch.nn.Module]], dict[str, torch.Tensor]]:
    """Two-pass image tip fit with median/amax channel select + language floor."""
    ratio = float(median_amax_ratio)
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"median_amax_ratio must be in (0,1), got {median_amax_ratio}")
    config = QVLAConfig.for_model_kind("pi05")
    listed = [
        (name, module)
        for name, scope, module in list_target_modules(model, config)
        if scope == "llm"
    ]
    if not listed:
        raise RuntimeError("no LLM linears matched")
    widths = {name: int(module.weight.shape[1]) for name, module in listed}
    tip_stats = {name: clipcmp._ChannelWelford() for name, _ in listed}
    rest_amax: dict[str, torch.Tensor | None] = {name: None for name, _ in listed}
    mask_box: list = [None]

    def make_fit_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if mask_box[0] is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            tip_mask, rest_mask = mask_box[0]
            flat = inputs[0].detach().float().reshape(-1, width)
            n_ps = int(tip_mask.numel())
            if int(flat.shape[0]) % n_ps != 0:
                return None
            sample = flat[:n_ps]
            tip = sample[tip_mask.to(device=sample.device)].abs()
            rest = sample[rest_mask.to(device=sample.device)].abs()
            if tip.shape[0] < 1:
                return None
            tip_stats[name].update(tip)
            if rest.shape[0] > 0:
                peak = rest.amax(dim=0)
                cur = rest_amax[name]
                rest_amax[name] = peak if cur is None else torch.maximum(cur, peak)
            return None

        return hook

    # Pass 1: mean / m2 / tip amax / rest amax
    handles = [m.register_forward_pre_hook(make_fit_hook(n)) for n, m in listed]
    try:
        for index in fit_index:
            masks = adapter.calibration_outlier_token_keep_mask(
                batches[index], token_scope=fit_tokens
            )
            if not isinstance(masks, tuple):
                masks = (masks, ~masks)
            mask_box[0] = masks
            print(f"[fit pass1] sample {index}", flush=True)
            req = screen._make_request(adapter, [batches[index]], [index], 0)
            screen._run_engine(adapter, req, lambda _s: None)
    finally:
        for h in handles:
            h.remove()

    thr_ratio = {
        name: float(ratio) * tip_stats[name].amax
        for name, _ in listed
        if tip_stats[name].amax is not None
    }
    below = {
        name: torch.zeros_like(thr_ratio[name], dtype=torch.int64) for name in thr_ratio
    }
    tip_count = {name: 0 for name in thr_ratio}
    mask_box[0] = None

    def make_below_hook(name: str):
        width = widths[name]
        t = thr_ratio[name]

        def hook(_module, inputs):
            if mask_box[0] is None or not inputs or not torch.is_tensor(inputs[0]):
                return None
            tip_mask, _rest = mask_box[0]
            flat = inputs[0].detach().float().reshape(-1, width)
            n_ps = int(tip_mask.numel())
            if int(flat.shape[0]) % n_ps != 0:
                return None
            tip = flat[:n_ps][tip_mask.to(device=flat.device)].abs()
            hit = (tip < t.to(device=tip.device)).sum(dim=0).to(
                device=below[name].device, dtype=below[name].dtype
            )
            below[name] += hit
            tip_count[name] += int(tip.shape[0])
            return None

        return hook

    # Pass 2: count |x| < ratio * tip_amax on image tips → lower median select
    handles = [m.register_forward_pre_hook(make_below_hook(n)) for n, m in listed]
    try:
        for index in fit_index:
            masks = adapter.calibration_outlier_token_keep_mask(
                batches[index], token_scope=fit_tokens
            )
            if not isinstance(masks, tuple):
                masks = (masks, ~masks)
            mask_box[0] = masks
            print(f"[fit pass2 median/amax] sample {index}", flush=True)
            req = screen._make_request(adapter, [batches[index]], [index], 0)
            screen._run_engine(adapter, req, lambda _s: None)
    finally:
        for h in handles:
            h.remove()

    thresholds: dict[str, torch.Tensor] = {}
    for name, _ in listed:
        st = tip_stats[name]
        if st.mean is None or st.m2 is None or st.amax is None:
            raise RuntimeError(f"no tip stats for {name}")
        n = int(tip_count[name])
        if n < 2:
            raise RuntimeError(f"{name}: need >=2 tip tokens for median/amax, got {n}")
        selected = lower_median_is_below(below[name], n)
        std = (st.m2 / float(st.n)).clamp_min(0.0).sqrt()
        cand = torch.minimum(st.amax, st.mean + float(std_k) * std)
        # selected → mean+kstd; else hard tip amax; then language floor
        thr = torch.where(selected, cand, st.amax)
        if rest_amax[name] is not None:
            rest = rest_amax[name]
            thr = torch.where(
                selected,
                torch.maximum(thr, rest),
                torch.maximum(st.amax, rest),
            )
        thresholds[name] = thr
        print(
            f"[clip] {name}: selected_frac={float(selected.float().mean()):.4f} "
            f"tip_n={n}",
            flush=True,
        )
    return listed, thresholds


def _capture_with_qkv_excess(
    adapter,
    listed,
    thresholds: dict[str, torch.Tensor],
    batch,
    sample_index: int,
    *,
    n_img: int,
    layer_ids: list[int],
):
    """One no-clip forward: attn, values, and per-layer qkv excess per token."""
    attn_store: dict[int, list[torch.Tensor]] = {}
    value_store: dict[int, list[torch.Tensor]] = {}
    excess_store: dict[int, torch.Tensor] = {}
    enabled = [True]
    original = s2._install_attn_value_capture(
        attn_store, value_store, enabled=enabled, n_img=n_img
    )
    patched = ag.patch_attention_for_inference(
        adapter.engine.entry.scheduler, llm=True, expert=False, batched=True
    )

    name_to_module = {n: m for n, m in listed}
    handles = []

    def make_excess_hook(layer_id: int):
        name = _qkv_name(layer_id)
        thr = thresholds[name]
        width = int(thr.numel())

        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            live = inputs[0]
            if int(live.shape[-1]) != width:
                return None
            # (..., T, C) → first sample prefix rows
            flat = live.detach().float().reshape(-1, width)
            # take first sequence block matching prefix length estimate
            x = flat
            # excess per row
            bound = thr.to(device=x.device, dtype=torch.float32)
            exc = torch.relu(x.abs() - bound).sum(dim=-1)  # (rows,)
            # keep first n_ps rows if batched; here B=1
            excess_store[layer_id] = exc.detach().cpu()
            return None

        return hook

    for lid in layer_ids:
        name = _qkv_name(lid)
        if name not in name_to_module:
            raise RuntimeError(f"missing module {name}")
        handles.append(
            name_to_module[name].register_forward_pre_hook(make_excess_hook(lid))
        )

    try:
        req = screen._make_request(adapter, [batch], [sample_index], 0)
        screen._run_engine(adapter, req, lambda _s: None)
    finally:
        for h in handles:
            h.remove()
        ag.restore_attention_for_inference(patched)
        ag._padded_batched_attn = original  # type: ignore[assignment]
        enabled[0] = False

    return attn_store, value_store, excess_store


def _image_attn_rank_stats(
    a: torch.Tensor,
    clipped: torch.Tensor,
    *,
    n_img: int,
) -> dict[str, float]:
    """Rank clipped image tokens by mean attention among all image keys.

    ``a`` is (Q, S) language-query attention. Rank 1 = highest mass.
    Percentile 100 = most attended; 0 = least.
    """
    if clipped.numel() == 0 or n_img < 1:
        return {
            "n_img_keys": float(n_img),
            "image_attn_rank_mean": float("nan"),
            "image_attn_rank_median": float("nan"),
            "image_attn_percentile_mean": float("nan"),
            "image_attn_percentile_median": float("nan"),
            "image_attn_mass_mean": float("nan"),
            "image_attn_mass_over_mean": float("nan"),
            "frac_clipped_in_attn_top10pct": float("nan"),
            "frac_clipped_in_attn_top50pct": float("nan"),
        }
    mass = a.mean(dim=0)[:n_img]  # (n_img,)
    # argsort descending → rank position
    order = torch.argsort(mass, descending=True)
    rank_of = torch.empty(n_img, dtype=torch.int64)
    rank_of[order] = torch.arange(1, n_img + 1)  # 1 = top
    clipped = clipped[clipped < n_img]
    if clipped.numel() == 0:
        return {
            "n_img_keys": float(n_img),
            "image_attn_rank_mean": float("nan"),
            "image_attn_rank_median": float("nan"),
            "image_attn_percentile_mean": float("nan"),
            "image_attn_percentile_median": float("nan"),
            "image_attn_mass_mean": float("nan"),
            "image_attn_mass_over_mean": float("nan"),
            "frac_clipped_in_attn_top10pct": float("nan"),
            "frac_clipped_in_attn_top50pct": float("nan"),
        }
    ranks = rank_of[clipped].float()
    # percentile: higher = more attended. rank 1 → ~100%
    pct = 100.0 * (1.0 - (ranks - 1.0) / float(n_img))
    masses = mass[clipped]
    mean_all = float(mass.mean().item()) + 1e-12
    top10 = max(1, n_img // 10)
    top50 = max(1, n_img // 2)
    return {
        "n_img_keys": float(n_img),
        "image_attn_rank_mean": float(ranks.mean().item()),
        "image_attn_rank_median": float(ranks.median().item()),
        "image_attn_percentile_mean": float(pct.mean().item()),
        "image_attn_percentile_median": float(pct.median().item()),
        "image_attn_mass_mean": float(masses.mean().item()),
        "image_attn_mass_over_mean": float(masses.mean().item() / mean_all),
        "frac_clipped_in_attn_top10pct": float((ranks <= top10).float().mean().item()),
        "frac_clipped_in_attn_top50pct": float((ranks <= top50).float().mean().item()),
    }


def _topk_positive(excess: torch.Tensor, index: torch.Tensor, k: int) -> torch.Tensor:
    """Among ``index``, keep positions with excess>0; if more than k, top-k by excess."""
    if index.numel() == 0:
        return index
    exc = excess[index]
    pos = index[exc > 0]
    if pos.numel() == 0:
        return pos
    if pos.numel() <= k:
        return pos
    top = torch.topk(excess[pos], k=k).indices
    return pos[top]


def _metrics_for_tokens(
    a: torch.Tensor,
    v: torch.Tensor,
    tokens: torch.Tensor,
    *,
    neighbor_mask: torch.Tensor | None,
    s: int,
    tag: str,
) -> dict[str, float]:
    if tokens.numel() == 0:
        return {
            f"{tag}_n": 0.0,
            f"{tag}_cos_loo": float("nan"),
            f"{tag}_gap_l2": float("nan"),
            f"{tag}_alpha_t": float("nan"),
            f"{tag}_nbr_mass_frac": float("nan"),
            f"{tag}_nbr_chance": float("nan"),
        }
    v = _l2_normalize(v)
    cos_list, gap_list, alpha_list, nbr_list = [], [], [], []
    for t in tokens.tolist():
        if t >= s:
            continue
        at = a[:, t]
        a_wo = a.clone()
        a_wo[:, t] = 0.0
        a_wo = a_wo / a_wo.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        vbar = a_wo @ v
        vbar_u = _l2_normalize(vbar)
        vt = v[t].unsqueeze(0).expand_as(vbar_u)
        cos_list.append(float((vbar_u * vt).sum(dim=-1).mean().item()))
        gap_list.append(float((vbar - v[t]).norm(dim=-1).mean().item()))
        alpha_list.append(float(at.mean().item()))
        if tag == "image" and neighbor_mask is not None:
            nbr_full = torch.zeros(s, dtype=torch.float32)
            n_i = int(neighbor_mask.shape[0])
            if t < n_i:
                nbr_full[:n_i] = neighbor_mask[t, :n_i].float()
            nbr_list.append(float((a_wo * nbr_full.unsqueeze(0)).sum(dim=-1).mean().item()))
    out = {
        f"{tag}_n": float(len(cos_list)),
        f"{tag}_cos_loo": float(np.mean(cos_list)) if cos_list else float("nan"),
        f"{tag}_gap_l2": float(np.mean(gap_list)) if gap_list else float("nan"),
        f"{tag}_alpha_t": float(np.mean(alpha_list)) if alpha_list else float("nan"),
    }
    if tag == "image":
        out[f"{tag}_nbr_mass_frac"] = (
            float(np.mean(nbr_list)) if nbr_list else float("nan")
        )
        out[f"{tag}_nbr_chance"] = float(8.0 / max(s - 1, 1))
    else:
        out[f"{tag}_nbr_mass_frac"] = float("nan")
        out[f"{tag}_nbr_chance"] = float("nan")
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="pi05", choices=("pi05",))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--params-dtype", default="bfloat16")
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument("--tokenizer", type=Path, default=Path("/data/share/paligemma-3b-pt-224"))
    p.add_argument("--fit-samples", type=int, default=8)
    p.add_argument("--fit-pool", type=int, default=32)
    p.add_argument("--fit-tokens", default="image", choices=("image", "image_lang_pad"))
    p.add_argument("--std-k", type=float, default=3.0)
    p.add_argument(
        "--median-amax-ratio",
        type=float,
        default=0.05,
        help="select channels if lower_median(|x|) < ratio * tip_amax",
    )
    p.add_argument("--sample-index", default="0,8,16,24,40,56")
    p.add_argument("--layers", default="0,4,9,14,17")
    p.add_argument("--top-k", type=int, default=16, help="max clipped tokens kept per region")
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layer_ids = _parse_ints(args.layers)
    sample_indices = _parse_ints(args.sample_index)
    n_load = max(max(sample_indices), max(select_fit_indices(args.fit_samples, args.fit_pool))) + 1

    adapter = clipfit._adapter_from_args(args, max_batch_size=1)
    adapter.cfg.tokenizer_name = str(args.tokenizer)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)

    n_img = int(adapter.engine.entry.scheduler.image_token_count)
    neighbor_mask = s2._spatial_neighbor_mask(n_img, 16)
    print(f"n_img={n_img} layers={layer_ids} samples={sample_indices}", flush=True)

    fit_index = select_fit_indices(args.fit_samples, args.fit_pool)
    print(
        f"[fit] median_amax_ratio={args.median_amax_ratio} std_k={args.std_k} "
        f"fit_tokens={args.fit_tokens}",
        flush=True,
    )
    listed, thresholds = _fit_thresholds_median_ratio(
        adapter,
        model,
        batches,
        fit_index,
        fit_tokens=args.fit_tokens,
        std_k=float(args.std_k),
        median_amax_ratio=float(args.median_amax_ratio),
    )
    for lid in layer_ids:
        name = _qkv_name(lid)
        if name not in thresholds:
            raise RuntimeError(f"no threshold for {name}")

    rows: list[dict] = []
    for sample_index in sample_indices:
        batch = batches[sample_index]
        masks = adapter.calibration_outlier_token_keep_mask(batch, token_scope="image")
        tip, rest = masks if isinstance(masks, tuple) else (masks, ~masks)
        n_lang = int(rest.sum().item())
        n_ps = int(tip.numel())
        print(f"[capture] sample={sample_index} n_lang={n_lang} n_ps={n_ps}", flush=True)

        attn, val, excess = _capture_with_qkv_excess(
            adapter,
            listed,
            thresholds,
            batch,
            sample_index,
            n_img=n_img,
            layer_ids=layer_ids,
        )

        img_idx = torch.arange(n_img)
        lang_idx = torch.arange(n_img, n_img + n_lang)

        for lid in layer_ids:
            if lid not in attn or lid not in val or lid not in excess:
                print(f"  skip L{lid}", flush=True)
                continue
            exc = excess[lid]
            # align length to prefix
            if exc.numel() < n_ps:
                print(f"  skip L{lid}: excess len {exc.numel()} < n_ps {n_ps}", flush=True)
                continue
            exc = exc[:n_ps]

            img_hit = _topk_positive(exc, img_idx, args.top_k)
            lang_hit = _topk_positive(exc, lang_idx, args.top_k)

            a = _select_queries(attn[lid][0], n_img=n_img)
            s = min(int(a.shape[1]), int(val[lid][0].shape[0]))
            a = a[:, :s]
            v = val[lid][0][:s].float()

            img_m = _metrics_for_tokens(
                a, v, img_hit, neighbor_mask=neighbor_mask, s=s, tag="image"
            )
            lang_m = _metrics_for_tokens(
                a, v, lang_hit, neighbor_mask=None, s=s, tag="language"
            )

            # Attention rank among ALL image keys for every clip-hit image token
            # (not only the top-K kept for LOO metrics).
            all_img_hit = img_idx[exc[img_idx] > 0]
            rank_stats = _image_attn_rank_stats(
                a, all_img_hit, n_img=min(n_img, s)
            )

            row = {
                "sample": sample_index,
                "layer": lid,
                "n_img_clipped_all": float((exc[img_idx] > 0).sum().item()),
                "n_lang_clipped_all": float((exc[lang_idx] > 0).sum().item()),
                "mean_img_excess": float(exc[img_idx].mean().item()),
                "mean_lang_excess": float(exc[lang_idx].mean().item()),
                **img_m,
                **lang_m,
                **rank_stats,
            }
            rows.append(row)
            print(
                f"  L{lid}: img_hit={int(img_m['image_n'])}/{int(row['n_img_clipped_all'])} "
                f"lang_hit={int(lang_m['language_n'])}/{int(row['n_lang_clipped_all'])} "
                f"img_cos={img_m['image_cos_loo']:.3f} lang_cos={lang_m['language_cos_loo']:.3f} "
                f"nbr={img_m['image_nbr_mass_frac']:.3f} "
                f"attn_rank_med={rank_stats['image_attn_rank_median']:.0f}/"
                f"{rank_stats['n_img_keys']:.0f} "
                f"(pctl={rank_stats['image_attn_percentile_median']:.1f}%) "
                f"mass_vs_mean={rank_stats['image_attn_mass_over_mean']:.2f}x",
                flush=True,
            )

    csv_path = args.output_dir / "loo_clipped_tokens.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary: dict[str, float] = {}
    for key in fields:
        if key in ("sample", "layer"):
            continue
        vals = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        if vals:
            summary[f"mean_{key}"] = float(np.mean(vals))
            summary[f"std_{key}"] = float(np.std(vals))
    comparable = [
        r
        for r in rows
        if r["image_n"] > 0
        and r["language_n"] > 0
        and np.isfinite(float(r["image_cos_loo"]))
        and np.isfinite(float(r["language_cos_loo"]))
    ]
    if comparable:
        wins = sum(
            1
            for r in comparable
            if float(r["image_cos_loo"]) > float(r["language_cos_loo"])
        )
        summary["frac_img_cos_gt_lang_when_both"] = float(wins / len(comparable))
        summary["n_comparable"] = float(len(comparable))
    summary["n_rows"] = float(len(rows))
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
