#!/usr/bin/env python
"""Test the softmax leave-one-out story for R_α ~ δ (v̄_{\\t} - v_t).

Without clip: for each layer / sample / language query,
  * take top-K image keys and top-K language keys by α
  * compute cos(v_t, v̄_{\\t}) where v̄_{\\t} is attention-weighted mean
    of Values over keys ≠ t (renormalized)
  * for image keys only: fraction of the leave-one-out α mass that lands
    on spatial 8-neighbors of t

Hypothesis: image cos ≫ language cos; image neighbor mass fraction ≫ chance.

Example::

    CUDA_VISIBLE_DEVICES=5 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \\
      uv run python tools/probe_leave_one_out_value_gap.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --tokenizer /data/share/paligemma-3b-pt-224 \\
      --output-dir /tmp/pi05_leave_one_out_vgap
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

import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
import probe_attn_redistrib_value_sim as s2  # noqa: E402
from analyze_dit_budget_clip import select_fit_indices  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _select_queries(attn_hss: torch.Tensor, *, n_img: int) -> torch.Tensor:
    hmean = attn_hss.mean(dim=0)  # (S_q, S_kv)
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
    return q  # (Q, S_kv)


def _analyze(
    attn_hss: torch.Tensor,
    values: torch.Tensor,
    *,
    n_img: int,
    n_lang: int,
    neighbor_mask: torch.Tensor,
    top_k: int,
) -> dict[str, float]:
    a = _select_queries(attn_hss, n_img=n_img)  # (Q, S)
    s = min(int(a.shape[1]), int(values.shape[0]))
    a = a[:, :s]
    v = _l2_normalize(values[:s].float())
    n_lang_keys = max(0, min(n_lang, s - n_img))

    # Mean over queries → one mass vector for ranking keys (still use per-query α for v̄).
    mass = a.mean(dim=0)  # (S,)

    def region_metrics(index: torch.Tensor, tag: str) -> dict[str, float]:
        if index.numel() == 0:
            return {
                f"{tag}_cos_loo": float("nan"),
                f"{tag}_gap_l2": float("nan"),
                f"{tag}_alpha_t": float("nan"),
                f"{tag}_nbr_mass_frac": float("nan"),
                f"{tag}_n_keys_used": 0.0,
            }
        # Top-K by mean attention inside region
        local_mass = mass[index]
        k = min(int(top_k), int(index.numel()))
        top_local = torch.topk(local_mass, k=k).indices
        chosen = index[top_local]

        cos_list = []
        gap_list = []
        alpha_list = []
        nbr_list = []
        for t in chosen.tolist():
            # Per-query leave-one-out, then average over queries
            at = a[:, t]  # (Q,)
            # others: renormalize α without t
            a_wo = a.clone()
            a_wo[:, t] = 0.0
            denom = a_wo.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            a_wo = a_wo / denom
            # v̄_{\\t}: (Q, D)
            vbar = a_wo @ v  # (Q, D)
            vt = v[t].unsqueeze(0).expand_as(vbar)
            cos = (vbar * vt).sum(dim=-1)  # already L2-normalized v; vbar not unit
            # normalize vbar for cosine
            vbar_u = _l2_normalize(vbar)
            cos = (vbar_u * vt).sum(dim=-1)
            gap = (vbar - vt).norm(dim=-1)
            cos_list.append(float(cos.mean().item()))
            gap_list.append(float(gap.mean().item()))
            alpha_list.append(float(at.mean().item()))

            if tag == "image":
                # Fraction of leave-one-out α mass on spatial neighbors (mean over Q).
                # neighbor_mask is (n_img, n_img); pad non-image keys with False.
                nbr_full = torch.zeros(s, dtype=torch.float32)
                n_i = int(neighbor_mask.shape[0])
                if t < n_i:
                    nbr_full[:n_i] = neighbor_mask[t, :n_i].float()
                frac = (a_wo * nbr_full.unsqueeze(0)).sum(dim=-1)  # (Q,)
                nbr_list.append(float(frac.mean().item()))

        out = {
            f"{tag}_cos_loo": float(np.mean(cos_list)),
            f"{tag}_gap_l2": float(np.mean(gap_list)),
            f"{tag}_alpha_t": float(np.mean(alpha_list)),
            f"{tag}_n_keys_used": float(k),
        }
        if tag == "image":
            out[f"{tag}_nbr_mass_frac"] = float(np.mean(nbr_list))
            # chance: 8 / (S-1) roughly, but report absolute
            out[f"{tag}_nbr_chance"] = float(8.0 / max(s - 1, 1))
        else:
            out[f"{tag}_nbr_mass_frac"] = float("nan")
            out[f"{tag}_nbr_chance"] = float("nan")
        return out

    img_idx = torch.arange(min(n_img, s))
    lang_idx = torch.arange(n_img, n_img + n_lang_keys)
    out = {}
    out.update(region_metrics(img_idx, "image"))
    out.update(region_metrics(lang_idx, "language"))
    # Also: all-image / all-language mean cos without top-k (broader)
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="pi05", choices=("pi05",))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--params-dtype", default="bfloat16")
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/data/share/paligemma-3b-pt-224"),
    )
    p.add_argument("--sample-index", default="0,8,16,24,40,56")
    p.add_argument("--layers", default="0,4,9,14,17")
    p.add_argument("--top-k", type=int, default=8, help="top keys per region by α")
    p.add_argument("--fit-pool", type=int, default=32, help="only for n_load sizing")
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in str(text).split(",") if x.strip() != ""]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layer_ids = _parse_int_list(args.layers)
    sample_indices = _parse_int_list(args.sample_index)
    n_load = max(max(sample_indices), args.fit_pool) + 1

    adapter = clipfit._adapter_from_args(args, max_batch_size=1)
    adapter.cfg.tokenizer_name = str(args.tokenizer)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)

    n_img = int(adapter.engine.entry.scheduler.image_token_count)
    grid = 16
    neighbor_mask = s2._spatial_neighbor_mask(n_img, grid)
    print(
        f"n_img={n_img} top_k={args.top_k} samples={sample_indices} layers={layer_ids}",
        flush=True,
    )

    # Empty thresholds / listed: no clip path
    listed: list = []
    thresholds: dict = {}

    rows: list[dict] = []
    for sample_index in sample_indices:
        batch = batches[sample_index]
        masks = adapter.calibration_outlier_token_keep_mask(batch, token_scope="image")
        if isinstance(masks, tuple):
            _tip, rest = masks
        else:
            rest = ~masks
        n_lang = int(rest.sum().item())
        print(f"[capture] sample={sample_index} n_lang={n_lang}", flush=True)
        attn, val = s2._run_capture(
            adapter,
            listed,
            thresholds,
            batch,
            sample_index,
            use_clip=False,
            n_img=n_img,
        )
        for lid in layer_ids:
            if lid not in attn or lid not in val:
                print(f"  skip L{lid}", flush=True)
                continue
            stats = _analyze(
                attn[lid][0],
                val[lid][0],
                n_img=n_img,
                n_lang=n_lang,
                neighbor_mask=neighbor_mask,
                top_k=int(args.top_k),
            )
            row = {"sample": sample_index, "layer": lid, **stats}
            rows.append(row)
            print(
                f"  L{lid}: img_cos={stats['image_cos_loo']:.3f} "
                f"lang_cos={stats['language_cos_loo']:.3f} "
                f"img_nbr_frac={stats['image_nbr_mass_frac']:.3f} "
                f"(chance≈{stats['image_nbr_chance']:.4f}) "
                f"img_α={stats['image_alpha_t']:.3f} lang_α={stats['language_alpha_t']:.3f}",
                flush=True,
            )

    csv_path = args.output_dir / "leave_one_out_vgap.csv"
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
    # win rate
    wins = sum(
        1
        for r in rows
        if np.isfinite(float(r["image_cos_loo"]))
        and np.isfinite(float(r["language_cos_loo"]))
        and float(r["image_cos_loo"]) > float(r["language_cos_loo"])
    )
    n_cmp = sum(
        1
        for r in rows
        if np.isfinite(float(r["image_cos_loo"])) and np.isfinite(float(r["language_cos_loo"]))
    )
    summary["frac_image_cos_gt_language"] = float(wins / max(n_cmp, 1))
    summary["n_rows"] = float(len(rows))

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {summary_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
