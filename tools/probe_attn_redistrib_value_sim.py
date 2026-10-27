#!/usr/bin/env python
"""Scheme 2: after image tip-clip, where does attention mass move, and do
receivers carry Value similar to donors?

Pipeline matches ``viz_pi05_llm_attn_clip`` / ``analyze_llm_clip_vs_noclip``:
image-mask MAD + mean+3std, floored by language amax. Capture LLM-prefix
attention (and Values) with vs without clip.

For each layer / sample:
  * key-mass m_t = mean_{heads, queries} α_{q←t}
  * δ_t = m_t^{clip} - m_t^{base}
  * donors (δ<0) / receivers (δ>0)
  * redistrib Value cosine under product coupling of |δ| masses
  * fraction of receiver mass that lands on spatial 8-neighbors of donors
  * baselines: random image-pair cos, mean neighbor cos (static)

Example::

    CUDA_VISIBLE_DEVICES=5 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/probe_attn_redistrib_value_sim.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir /tmp/pi05_attn_redistrib_vsim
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
import viz_pi05_llm_attn_clip as viz  # noqa: E402
from analyze_dit_budget_clip import select_fit_indices  # noqa: E402
from qvla.adapters.pi05 import attention_grad as ag  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402


def _install_attn_value_capture(
    attn_store: dict[int, list[torch.Tensor]],
    value_store: dict[int, list[torch.Tensor]],
    *,
    enabled: list[bool],
    n_img: int,
):
    """Capture LLM-prefix softmax maps and Values (first call per layer)."""
    original = ag._padded_batched_attn

    def wrapped(layer, q, k_pad, v_pad, key_valid, *, B, S_q, S_kv):
        qi = q.view(B, S_q, q.shape[1], q.shape[2]).transpose(1, 2)
        ki = ag.repeat_kv(k_pad.transpose(1, 2), layer.num_heads, layer.num_kv_heads)
        vi = ag.repeat_kv(v_pad.transpose(1, 2), layer.num_heads, layer.num_kv_heads)

        attn = torch.matmul(qi, ki.transpose(-2, -1)) * layer.scale
        soft_cap = getattr(layer, "logits_soft_cap", None)
        if soft_cap is not None:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        if layer.causal:
            i = torch.arange(S_q, device=q.device).unsqueeze(1)
            j = torch.arange(S_kv, device=q.device).unsqueeze(0)
            causal_ok = (i + (S_kv - S_q)) >= j
            attn = attn.masked_fill(~causal_ok.view(1, 1, S_q, S_kv), float("-inf"))
        attn = attn.masked_fill(~key_valid[:, None, None, :], float("-inf"))
        attn = torch.nn.functional.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        attn = torch.nan_to_num(attn, nan=0.0)

        lid = int(getattr(layer, "layer_id", -1))
        # LLM prefix: Q covers image+lang (may be bucket-padded), longer than n_img.
        if (
            enabled[0]
            and B >= 1
            and lid >= 0
            and S_kv > int(n_img)
            and S_q > int(n_img)
        ):
            if lid not in attn_store or not attn_store[lid]:
                attn_store.setdefault(lid, []).append(attn[0].detach().float().cpu())
                # vi: (B, H, S_kv, Dh) → mean over heads → (S_kv, Dh)
                value_store.setdefault(lid, []).append(
                    vi[0].detach().float().mean(dim=0).cpu()
                )

        out = torch.matmul(attn, vi)
        return out.transpose(1, 2).reshape(q.shape)

    ag._padded_batched_attn = wrapped  # type: ignore[assignment]
    return original


def _run_capture(
    adapter,
    listed,
    thresholds,
    batch,
    sample_index,
    *,
    use_clip: bool,
    n_img: int,
):
    attn_store: dict[int, list[torch.Tensor]] = {}
    value_store: dict[int, list[torch.Tensor]] = {}
    enabled = [True]
    original = _install_attn_value_capture(
        attn_store, value_store, enabled=enabled, n_img=n_img
    )
    patched = ag.patch_attention_for_inference(
        adapter.engine.entry.scheduler,
        llm=True,
        expert=False,
        batched=True,
    )
    handles = []
    if use_clip:

        def make_hook(name: str):
            thr = thresholds[name]
            width = int(thr.numel())

            def hook(_module, inputs):
                if not inputs or not torch.is_tensor(inputs[0]):
                    return None
                live = inputs[0]
                if int(live.shape[-1]) != width:
                    return None
                return (clipcmp.apply_channel_clip(live, thr),) + tuple(inputs[1:])

            return hook

        handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in listed]

    try:
        req = screen._make_request(adapter, [batch], [sample_index], 0)
        screen._run_engine(adapter, req, lambda _s: None)
    finally:
        for h in handles:
            h.remove()
        ag.restore_attention_for_inference(patched)
        ag._padded_batched_attn = original  # type: ignore[assignment]
        enabled[0] = False
    return attn_store, value_store


def _key_mass(attn_hss: torch.Tensor, *, n_img: int, n_lang: int) -> torch.Tensor:
    """Mean over heads + real (non-pad) queries → mass on each key (S_kv,)."""
    hmean = attn_hss.mean(dim=0)  # (S_q, S_kv)
    s_kv = int(hmean.shape[1])
    q_end = min(int(hmean.shape[0]), s_kv)
    # Prefer language(+content) queries when available; else all real queries.
    q_start = n_img if q_end > n_img else 0
    q = hmean[q_start:q_end]
    if q.numel() == 0:
        q = hmean[:q_end]
    row = q.sum(dim=-1)
    keep = row > (row.max() * 0.05)
    if bool(keep.any()):
        q = q[keep]
    return q.mean(dim=0)  # (S_kv,)


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _spatial_neighbor_mask(n_img: int, grid: int) -> torch.Tensor:
    """(n_img, n_img) bool: 8-connected neighbors within the same camera grid."""
    patches = grid * grid
    if n_img % patches != 0:
        raise RuntimeError(f"n_img={n_img} not divisible by {patches}")
    n_cam = n_img // patches
    mask = torch.zeros(n_img, n_img, dtype=torch.bool)
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    for cam in range(n_cam):
        base = cam * patches
        for i in range(grid):
            for j in range(grid):
                src = base + i * grid + j
                for di, dj in offsets:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < grid and 0 <= nj < grid:
                        dst = base + ni * grid + nj
                        mask[src, dst] = True
    return mask


def _analyze_layer(
    attn_base: torch.Tensor,
    attn_clip: torch.Tensor,
    value_base: torch.Tensor,
    *,
    n_img: int,
    n_lang: int,
    neighbor_mask: torch.Tensor,
    rng: np.random.Generator,
) -> dict[str, float]:
    m0 = _key_mass(attn_base, n_img=n_img, n_lang=n_lang)
    m1 = _key_mass(attn_clip, n_img=n_img, n_lang=n_lang)
    s_kv = int(m0.numel())
    n_lang_keys = max(0, min(n_lang, s_kv - n_img))
    delta = m1 - m0
    tv = 0.5 * float(delta.abs().sum().item())  # total redistributed mass

    v = _l2_normalize(value_base[:s_kv].float())

    def region_stats(index: torch.Tensor, tag: str) -> dict[str, float]:
        if index.numel() == 0:
            return {
                f"{tag}_tv": 0.0,
                f"{tag}_cos_redistrib": float("nan"),
                f"{tag}_cos_random": float("nan"),
                f"{tag}_cos_neighbor_static": float("nan"),
                f"{tag}_neighbor_recv_frac": float("nan"),
                f"{tag}_donor_mass": 0.0,
                f"{tag}_recv_mass": 0.0,
            }
        dlt = delta[index]
        donor_w = torch.clamp(-dlt, min=0.0)
        recv_w = torch.clamp(dlt, min=0.0)
        donor_mass = float(donor_w.sum().item())
        recv_mass = float(recv_w.sum().item())
        out = {
            f"{tag}_tv": 0.5 * float(dlt.abs().sum().item()),
            f"{tag}_donor_mass": donor_mass,
            f"{tag}_recv_mass": recv_mass,
        }
        if donor_mass < 1e-12 or recv_mass < 1e-12:
            out[f"{tag}_cos_redistrib"] = float("nan")
            out[f"{tag}_neighbor_recv_frac"] = float("nan")
        else:
            # Product coupling over donors × receivers inside this region.
            wd = donor_w / donor_mass
            wr = recv_w / recv_mass
            # cos matrix on the region indices
            vr = v[index]
            cos = vr @ vr.T  # (R, R)
            out[f"{tag}_cos_redistrib"] = float((wd[:, None] * wr[None, :] * cos).sum().item())
            if tag == "image":
                # Mass-weighted fraction of (donor, receiver) pairs that are spatial neighbors.
                # Use absolute indices into full neighbor_mask.
                abs_idx = index
                # E_{d,r}[1_nbr(d,r)] under product coupling of |δ|
                nbr = neighbor_mask[abs_idx][:, abs_idx].float()
                out[f"{tag}_neighbor_recv_frac"] = float(
                    (wd[:, None] * wr[None, :] * nbr).sum().item()
                )
            else:
                out[f"{tag}_neighbor_recv_frac"] = float("nan")

        # Random pair baseline within region
        loc = index.tolist()
        if len(loc) >= 2:
            pairs = []
            for _ in range(min(256, len(loc) * 4)):
                a, b = rng.choice(loc, size=2, replace=False)
                pairs.append(float((v[a] * v[b]).sum().item()))
            out[f"{tag}_cos_random"] = float(np.mean(pairs))
        else:
            out[f"{tag}_cos_random"] = float("nan")

        # Static neighbor cosine (image only)
        if tag == "image":
            sims = []
            abs_idx = index
            for i_local, i_abs in enumerate(abs_idx.tolist()):
                nbrs = neighbor_mask[i_abs].nonzero(as_tuple=False).view(-1)
                if nbrs.numel() == 0:
                    continue
                sims.append(float((v[i_abs] * v[nbrs]).sum(dim=-1).mean().item()))
            out[f"{tag}_cos_neighbor_static"] = (
                float(np.mean(sims)) if sims else float("nan")
            )
        else:
            out[f"{tag}_cos_neighbor_static"] = float("nan")
        return out

    img_idx = torch.arange(n_img)
    lang_idx = torch.arange(n_img, n_img + n_lang_keys)
    out = {
        "tv_all": tv,
        "mean_abs_delta": float(delta.abs().mean().item()),
        "max_abs_delta": float(delta.abs().max().item()),
    }
    out.update(region_stats(img_idx, "image"))
    out.update(region_stats(lang_idx, "language"))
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
        help="Local tokenizer dir (avoids gated Hub fetch).",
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

    # Local tokenizer: from_checkpoint hard-codes Hub id, so override after.
    adapter = clipfit._adapter_from_args(args, max_batch_size=1)
    adapter.cfg.tokenizer_name = str(args.tokenizer)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)

    sched = adapter.engine.entry.scheduler
    n_img = int(sched.image_token_count)
    grid = 16
    neighbor_mask = _spatial_neighbor_mask(n_img, grid)
    print(f"n_img={n_img} samples={sample_indices} layers={layer_ids}", flush=True)

    fit_index = select_fit_indices(args.fit_samples, args.fit_pool)
    listed, thresholds = viz._fit_thresholds(
        adapter, model, batches, fit_index, fit_tokens=args.fit_tokens
    )

    rows: list[dict] = []
    rng = np.random.default_rng(0)
    for sample_index in sample_indices:
        batch = batches[sample_index]
        # language length from mask
        masks = adapter.calibration_outlier_token_keep_mask(
            batch, token_scope="image"
        )
        if isinstance(masks, tuple):
            _tip, rest = masks
        else:
            rest = ~masks
        n_lang = int(rest.sum().item())
        print(f"[capture] sample={sample_index} n_lang={n_lang}", flush=True)
        attn0, val0 = _run_capture(
            adapter, listed, thresholds, batch, sample_index, use_clip=False, n_img=n_img
        )
        attn1, _val1 = _run_capture(
            adapter, listed, thresholds, batch, sample_index, use_clip=True, n_img=n_img
        )
        for lid in layer_ids:
            if lid not in attn0 or lid not in attn1 or lid not in val0:
                print(f"  skip layer {lid}: missing", flush=True)
                continue
            stats = _analyze_layer(
                attn0[lid][0],
                attn1[lid][0],
                val0[lid][0],
                n_img=n_img,
                n_lang=n_lang,
                neighbor_mask=neighbor_mask,
                rng=rng,
            )
            row = {"sample": sample_index, "layer": lid, **stats}
            rows.append(row)
            print(
                f"  L{lid}: tv_all={stats['tv_all']:.4g} "
                f"img_cos_redist={stats['image_cos_redistrib']:.4f} "
                f"img_cos_rand={stats['image_cos_random']:.4f} "
                f"img_cos_nbr={stats['image_cos_neighbor_static']:.4f} "
                f"nbr_frac={stats['image_neighbor_recv_frac']:.4f} "
                f"lang_cos_redist={stats['language_cos_redistrib']:.4f}",
                flush=True,
            )

    csv_path = args.output_dir / "redistrib_value_sim.csv"
    if not rows:
        raise RuntimeError("no rows produced")
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate means ignoring NaNs
    summary: dict[str, float] = {}
    keys = [k for k in fieldnames if k not in ("sample", "layer")]
    for key in keys:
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
