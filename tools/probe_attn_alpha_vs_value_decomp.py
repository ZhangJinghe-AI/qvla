#!/usr/bin/env python
"""Scheme 3: decompose attention-output change under image tip-clip into
α-only vs V-only vs full.

For each layer / sample, with language(+content) queries and all keys::

  o      = Σ_t α_{q←t}  V_t
  õ      = Σ_t α̃_{q←t} Ṽ_t
  ΔV     = Σ_t α_{q←t}  (Ṽ_t - V_t)     # freeze α
  Δα     = Σ_t (α̃_{q←t}-α_{q←t}) V_t   # freeze V
  Δfull  = õ - o

Report mean over queries of ||·||_2, plus ratios ||Δα||/||Δfull|| and
||ΔV||/||Δfull||. Clip recipe matches viz / analyze_llm_clip_vs_noclip.

Example::

    CUDA_VISIBLE_DEVICES=5 HF_ENDPOINT=https://hf-mirror.com \\
      TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 uv run python \\
      tools/probe_attn_alpha_vs_value_decomp.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --tokenizer /data/share/paligemma-3b-pt-224 \\
      --output-dir /tmp/pi05_attn_alpha_v_decomp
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
import viz_pi05_llm_attn_clip as viz  # noqa: E402
from analyze_dit_budget_clip import select_fit_indices  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402


def _select_queries(attn_hss: torch.Tensor, *, n_img: int) -> torch.Tensor:
    """Return (Q_keep, S_kv) attention averaged over heads, real query rows."""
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


def _decompose(
    attn_base: torch.Tensor,
    attn_clip: torch.Tensor,
    value_base: torch.Tensor,
    value_clip: torch.Tensor,
    *,
    n_img: int,
) -> dict[str, float]:
    a0 = _select_queries(attn_base, n_img=n_img)  # (Q, S)
    a1 = _select_queries(attn_clip, n_img=n_img)
    # Align query count if clip changes which rows pass the mass filter.
    q = min(int(a0.shape[0]), int(a1.shape[0]))
    a0 = a0[:q]
    a1 = a1[:q]
    s = min(int(a0.shape[1]), int(value_base.shape[0]), int(value_clip.shape[0]))
    a0 = a0[:, :s]
    a1 = a1[:, :s]
    v0 = value_base[:s].float()  # (S, D)
    v1 = value_clip[:s].float()

    # o: (Q, D)
    o0 = a0 @ v0
    o1 = a1 @ v1
    d_v = a0 @ (v1 - v0)  # freeze α
    d_a = (a1 - a0) @ v0  # freeze V
    d_full = o1 - o0
    # Cross term identity: d_full = d_v + d_a + (a1-a0)@(v1-v0)
    d_cross = (a1 - a0) @ (v1 - v0)

    def mean_l2(x: torch.Tensor) -> float:
        return float(x.norm(dim=-1).mean().item())

    n_full = o0.norm(dim=-1).clamp_min(1e-12)
    return {
        "n_queries": float(q),
        "n_keys": float(s),
        "mean_||o||": mean_l2(o0),
        "mean_||Δfull||": mean_l2(d_full),
        "mean_||ΔV||": mean_l2(d_v),
        "mean_||Δα||": mean_l2(d_a),
        "mean_||Δcross||": mean_l2(d_cross),
        "mean_||Δfull||/||o||": float((d_full.norm(dim=-1) / n_full).mean().item()),
        "mean_||ΔV||/||Δfull||": float(
            (d_v.norm(dim=-1) / d_full.norm(dim=-1).clamp_min(1e-12)).mean().item()
        ),
        "mean_||Δα||/||Δfull||": float(
            (d_a.norm(dim=-1) / d_full.norm(dim=-1).clamp_min(1e-12)).mean().item()
        ),
        "mean_||Δα||/||ΔV||": float(
            (d_a.norm(dim=-1) / d_v.norm(dim=-1).clamp_min(1e-12)).mean().item()
        ),
        "frac_queries_alpha_dominates": float(
            (d_a.norm(dim=-1) > d_v.norm(dim=-1)).float().mean().item()
        ),
        # Also restrict keys to image vs language for ΔV/Δα via masked α.
        **_region_decomp(a0, a1, v0, v1, n_img=n_img),
    }


def _region_decomp(
    a0: torch.Tensor,
    a1: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    *,
    n_img: int,
) -> dict[str, float]:
    """Same decomposition but α mass only on image keys vs only on language keys."""
    s = int(a0.shape[1])
    out: dict[str, float] = {}
    for tag, sl in (
        ("image", slice(0, min(n_img, s))),
        ("language", slice(min(n_img, s), s)),
    ):
        if sl.start >= sl.stop:
            out[f"{tag}_mean_||ΔV||"] = float("nan")
            out[f"{tag}_mean_||Δα||"] = float("nan")
            out[f"{tag}_mean_||Δfull||"] = float("nan")
            out[f"{tag}_mean_||Δα||/||ΔV||"] = float("nan")
            continue
        a0r = a0[:, sl]
        a1r = a1[:, sl]
        # Renormalize optional? Keep raw mass on that region (softmax over all keys).
        v0r = v0[sl]
        v1r = v1[sl]
        d_v = a0r @ (v1r - v0r)
        d_a = (a1r - a0r) @ v0r
        d_full = a1r @ v1r - a0r @ v0r

        def mean_l2(x: torch.Tensor) -> float:
            return float(x.norm(dim=-1).mean().item())

        out[f"{tag}_mean_||ΔV||"] = mean_l2(d_v)
        out[f"{tag}_mean_||Δα||"] = mean_l2(d_a)
        out[f"{tag}_mean_||Δfull||"] = mean_l2(d_full)
        out[f"{tag}_mean_||Δα||/||ΔV||"] = float(
            (d_a.norm(dim=-1) / d_v.norm(dim=-1).clamp_min(1e-12)).mean().item()
        )
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="pi05", choices=("pi05",))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--params-dtype", default="bfloat16")
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument("--fit-samples", type=int, default=8)
    p.add_argument("--fit-pool", type=int, default=32)
    p.add_argument("--fit-tokens", default="image", choices=("image", "image_lang_pad"))
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/data/share/paligemma-3b-pt-224"),
    )
    p.add_argument("--sample-index", default="0,8,16,24,40,56")
    p.add_argument("--layers", default="0,4,9,14,17")
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in str(text).split(",") if x.strip() != ""]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layer_ids = _parse_int_list(args.layers)
    sample_indices = _parse_int_list(args.sample_index)
    n_load = max(max(sample_indices), max(select_fit_indices(args.fit_samples, args.fit_pool))) + 1

    adapter = clipfit._adapter_from_args(args, max_batch_size=1)
    adapter.cfg.tokenizer_name = str(args.tokenizer)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)

    n_img = int(adapter.engine.entry.scheduler.image_token_count)
    print(f"n_img={n_img} samples={sample_indices} layers={layer_ids}", flush=True)

    fit_index = select_fit_indices(args.fit_samples, args.fit_pool)
    listed, thresholds = viz._fit_thresholds(
        adapter, model, batches, fit_index, fit_tokens=args.fit_tokens
    )

    rows: list[dict] = []
    for sample_index in sample_indices:
        batch = batches[sample_index]
        print(f"[capture] sample={sample_index}", flush=True)
        attn0, val0 = s2._run_capture(
            adapter, listed, thresholds, batch, sample_index, use_clip=False, n_img=n_img
        )
        attn1, val1 = s2._run_capture(
            adapter, listed, thresholds, batch, sample_index, use_clip=True, n_img=n_img
        )
        for lid in layer_ids:
            if lid not in attn0 or lid not in attn1 or lid not in val0 or lid not in val1:
                print(f"  skip layer {lid}", flush=True)
                continue
            stats = _decompose(
                attn0[lid][0],
                attn1[lid][0],
                val0[lid][0],
                val1[lid][0],
                n_img=n_img,
            )
            row = {"sample": sample_index, "layer": lid, **stats}
            rows.append(row)
            print(
                f"  L{lid}: ||Δfull||={stats['mean_||Δfull||']:.4g} "
                f"||ΔV||={stats['mean_||ΔV||']:.4g} "
                f"||Δα||={stats['mean_||Δα||']:.4g} "
                f"α/V={stats['mean_||Δα||/||ΔV||']:.3f} "
                f"α_dom_frac={stats['frac_queries_alpha_dominates']:.3f} "
                f"rel_full={stats['mean_||Δfull||/||o||']:.4g}",
                flush=True,
            )

    csv_path = args.output_dir / "alpha_vs_value_decomp.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    summary: dict[str, float] = {}
    for key in fieldnames:
        if key in ("sample", "layer"):
            continue
        vals = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        if vals:
            summary[f"mean_{key}"] = float(np.mean(vals))
            summary[f"std_{key}"] = float(np.std(vals))
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {summary_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
