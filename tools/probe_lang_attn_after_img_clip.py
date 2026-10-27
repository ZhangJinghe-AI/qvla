#!/usr/bin/env python
"""After image tip-clip: where does language-key attention land?

Language keys are split into three buckets:
  * bos   — tokenizer BOS (``<bos>``)
  * task  — tokens spanning the cleaned task instruction (between ``Task:``
            and ``, State:`` in the pi0.5 prompt)
  * rest  — template / state-bins / ``Action:`` / newline / etc.

Reports per layer×sample:
  * base / clip key-mass and Δmass for each bucket
  * share of language mass and share of language Δ+ (receivers) per bucket
  * top-K language keys by Δmass (receivers) with decoded token text

Example::

    CUDA_VISIBLE_DEVICES=0 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/probe_lang_attn_after_img_clip.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --output-dir /tmp/pi05_lang_attn_after_img_clip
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
from qvla.adapters.pi05.obs import build_pi05_request  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402


BUCKETS = ("bos", "task", "rest")


def _find_subseq(hay: list[int], needle: list[int]) -> int | None:
    if not needle:
        return None
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i : i + n] == needle:
            return i
    return None


def _classify_lang_tokens(
    input_ids: list[int],
    *,
    bos_id: int,
    tokenizer,
) -> tuple[dict[str, list[int]], list[str]]:
    """Classify language-prefix token positions into bos / task / rest.

    Expects the real (non-pad) language ``input_ids`` of length ``lang_len``,
    which for pi0.5 look like::

        <bos> Task : <task...> , State : <bins...> ; \\n Action : <sp>
    """
    texts = [tokenizer.decode([tid]) for tid in input_ids]
    labels = ["rest"] * len(input_ids)

    for i, tid in enumerate(input_ids):
        if tid == bos_id:
            labels[i] = "bos"

    # Prefer exact markers; fall back to first non-bos / last-before-Action heuristics.
    task_colon = _find_subseq(input_ids, tokenizer("Task:", add_special_tokens=False)["input_ids"])
    state_mark = _find_subseq(
        input_ids, tokenizer(", State:", add_special_tokens=False)["input_ids"]
    )
    if task_colon is not None and state_mark is not None and state_mark > task_colon:
        # tokens after ``Task:`` and before ``, State:``
        prefix_len = len(tokenizer("Task:", add_special_tokens=False)["input_ids"])
        start = task_colon + prefix_len
        end = state_mark  # exclusive
        for i in range(start, end):
            if labels[i] != "bos":
                labels[i] = "task"
    else:
        # discrete_state_input=false style: ``<bos> <task...> \\n``
        for i, tid in enumerate(input_ids):
            if labels[i] == "bos":
                continue
            if tid == tokenizer.convert_tokens_to_ids("\n") or texts[i] in ("\n",):
                continue
            labels[i] = "task"

    buckets: dict[str, list[int]] = {b: [] for b in BUCKETS}
    for i, lab in enumerate(labels):
        buckets[lab].append(i)
    return buckets, texts


def _key_mass(attn_hss: torch.Tensor, *, n_img: int) -> torch.Tensor:
    return s2._key_mass(attn_hss, n_img=n_img, n_lang=max(0, attn_hss.shape[-1] - n_img))


def _bucket_mass(mass: torch.Tensor, abs_idx: torch.Tensor) -> float:
    if abs_idx.numel() == 0:
        return 0.0
    return float(mass[abs_idx].sum().item())


def _analyze(
    attn_base: torch.Tensor,
    attn_clip: torch.Tensor,
    *,
    n_img: int,
    n_lang: int,
    buckets_local: dict[str, list[int]],
    token_texts: list[str],
    token_ids: list[int],
    top_k: int,
) -> tuple[dict[str, float], list[dict]]:
    m0 = _key_mass(attn_base, n_img=n_img)
    m1 = _key_mass(attn_clip, n_img=n_img)
    s_kv = int(m0.numel())
    n_lang_keys = max(0, min(n_lang, s_kv - n_img))
    lang_abs = torch.arange(n_img, n_img + n_lang_keys)

    delta = m1 - m0
    lang_m0 = float(m0[lang_abs].sum().item()) if n_lang_keys else 0.0
    lang_m1 = float(m1[lang_abs].sum().item()) if n_lang_keys else 0.0
    lang_dlt = delta[lang_abs]
    lang_recv = torch.clamp(lang_dlt, min=0.0)
    lang_recv_sum = float(lang_recv.sum().item())
    lang_donor = torch.clamp(-lang_dlt, min=0.0)
    lang_donor_sum = float(lang_donor.sum().item())

    img_dlt = delta[:n_img] if n_img else delta[:0]
    img_donor = torch.clamp(-img_dlt, min=0.0)
    img_recv = torch.clamp(img_dlt, min=0.0)
    img_donor_sum = float(img_donor.sum().item())
    img_recv_sum = float(img_recv.sum().item())

    out: dict[str, float] = {
        "n_lang": float(n_lang_keys),
        "lang_mass_base": lang_m0,
        "lang_mass_clip": lang_m1,
        "lang_delta": lang_m1 - lang_m0,
        "lang_recv_mass": lang_recv_sum,
        "lang_donor_mass": lang_donor_sum,
        "img_mass_base": float(m0[:n_img].sum().item()) if n_img else 0.0,
        "img_mass_clip": float(m1[:n_img].sum().item()) if n_img else 0.0,
        "img_delta": float(img_dlt.sum().item()) if n_img else 0.0,
        # Overflow accounting: mass leaving image keys vs landing on image/lang.
        "img_donor_mass": img_donor_sum,
        "img_recv_mass": img_recv_sum,
        # Fraction of image-lost mass that can be matched by language Δ+
        # (soft: lang also reshuffles internally; still the right order statistic).
        "lang_recv_of_img_donor": (
            lang_recv_sum / img_donor_sum if img_donor_sum > 1e-12 else float("nan")
        ),
        "img_recv_of_img_donor": (
            img_recv_sum / img_donor_sum if img_donor_sum > 1e-12 else float("nan")
        ),
    }

    bucket_recv: dict[str, float] = {}
    for name in BUCKETS:
        locs = [i for i in buckets_local[name] if i < n_lang_keys]
        abs_idx = torch.tensor([n_img + i for i in locs], dtype=torch.long)
        out[f"n_{name}"] = float(len(locs))
        b0 = _bucket_mass(m0, abs_idx)
        b1 = _bucket_mass(m1, abs_idx)
        bd = b1 - b0
        out[f"{name}_mass_base"] = b0
        out[f"{name}_mass_clip"] = b1
        out[f"{name}_delta"] = bd
        out[f"{name}_share_base"] = b0 / lang_m0 if lang_m0 > 1e-12 else float("nan")
        out[f"{name}_share_clip"] = b1 / lang_m1 if lang_m1 > 1e-12 else float("nan")
        recv_b = (
            float(torch.clamp(delta[abs_idx], min=0.0).sum().item())
            if abs_idx.numel()
            else 0.0
        )
        bucket_recv[name] = recv_b
        out[f"{name}_recv_mass"] = recv_b
        # Primary metric: of language-side overflow receivers, share per bucket.
        if lang_recv_sum > 1e-12:
            out[f"{name}_recv_share"] = recv_b / lang_recv_sum
        else:
            out[f"{name}_recv_share"] = 0.0
        # Soft attribution vs image donor mass.
        out[f"{name}_of_img_donor"] = (
            recv_b / img_donor_sum if img_donor_sum > 1e-12 else float("nan")
        )
        out[f"{name}_mean_tok_clip"] = b1 / len(locs) if locs else float("nan")

    # Top language receivers by Δ
    top_rows: list[dict] = []
    if n_lang_keys > 0:
        order = torch.argsort(lang_dlt, descending=True)
        k = min(top_k, n_lang_keys)
        for rank, li in enumerate(order[:k].tolist(), start=1):
            abs_i = n_img + li
            lab = "rest"
            for name in BUCKETS:
                if li in buckets_local[name]:
                    lab = name
                    break
            top_rows.append(
                {
                    "rank": rank,
                    "lang_pos": li,
                    "abs_pos": abs_i,
                    "bucket": lab,
                    "token_id": int(token_ids[li]) if li < len(token_ids) else -1,
                    "token": token_texts[li] if li < len(token_texts) else "",
                    "mass_base": float(m0[abs_i].item()),
                    "mass_clip": float(m1[abs_i].item()),
                    "delta": float(lang_dlt[li].item()),
                }
            )
    return out, top_rows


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
    p.add_argument("--top-k", type=int, default=15)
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

    adapter._ensure_processor()
    tokenizer = adapter._processor.tokenizer
    bos_id = int(tokenizer.bos_token_id)

    n_img = int(adapter.engine.entry.scheduler.image_token_count)
    print(f"n_img={n_img} bos_id={bos_id} samples={sample_indices} layers={layer_ids}", flush=True)

    fit_index = select_fit_indices(args.fit_samples, args.fit_pool)
    listed, thresholds = viz._fit_thresholds(
        adapter, model, batches, fit_index, fit_tokens=args.fit_tokens
    )

    rows: list[dict] = []
    top_rows: list[dict] = []
    token_dumps: list[dict] = []

    for sample_index in sample_indices:
        batch = batches[sample_index]
        req = build_pi05_request(adapter._processor, batch, state_dim=adapter.cfg.state_dim)
        lang_len = int(req.lang_lens[0].item())
        ids_full = req.input_ids[0].detach().cpu().tolist()
        # TokenizerStep uses right padding → real tokens are the prefix.
        lang_ids = [int(x) for x in ids_full[:lang_len]]
        buckets, texts = _classify_lang_tokens(lang_ids, bos_id=bos_id, tokenizer=tokenizer)
        task_str = str(batch.get("task_description", ""))
        token_dumps.append(
            {
                "sample": sample_index,
                "task": task_str,
                "lang_len": lang_len,
                "n_bos": len(buckets["bos"]),
                "n_task": len(buckets["task"]),
                "n_rest": len(buckets["rest"]),
                "tokens": [
                    {
                        "pos": i,
                        "id": lang_ids[i],
                        "text": texts[i],
                        "bucket": (
                            "bos"
                            if i in buckets["bos"]
                            else "task"
                            if i in buckets["task"]
                            else "rest"
                        ),
                    }
                    for i in range(lang_len)
                ],
            }
        )
        print(
            f"[sample {sample_index}] task={task_str!r} "
            f"lang_len={lang_len} bos={len(buckets['bos'])} "
            f"task={len(buckets['task'])} rest={len(buckets['rest'])}",
            flush=True,
        )
        print(
            "  tokens: "
            + " | ".join(
                f"{i}:{texts[i]!r}[{('B' if i in buckets['bos'] else 'T' if i in buckets['task'] else 'R')}]"
                for i in range(min(lang_len, 40))
            ),
            flush=True,
        )

        attn0, _ = s2._run_capture(
            adapter, listed, thresholds, batch, sample_index, use_clip=False, n_img=n_img
        )
        attn1, _ = s2._run_capture(
            adapter, listed, thresholds, batch, sample_index, use_clip=True, n_img=n_img
        )

        for lid in layer_ids:
            if lid not in attn0 or lid not in attn1:
                print(f"  skip L{lid}: missing", flush=True)
                continue
            stats, tops = _analyze(
                attn0[lid][0],
                attn1[lid][0],
                n_img=n_img,
                n_lang=lang_len,
                buckets_local=buckets,
                token_texts=texts,
                token_ids=lang_ids,
                top_k=args.top_k,
            )
            row = {"sample": sample_index, "layer": lid, **stats}
            rows.append(row)
            for t in tops:
                top_rows.append({"sample": sample_index, "layer": lid, **t})
            top5 = [
                f"{t['bucket']}:{t['token']!r}:{t['delta']:+.3g}" for t in tops[:5]
            ]
            print(
                f"  L{lid}: img_donor={stats['img_donor_mass']:.4g} "
                f"lang_recv={stats['lang_recv_mass']:.4g} "
                f"(of_img={stats['lang_recv_of_img_donor']:.2f}) | "
                f"overflow→lang bos/task/rest="
                f"{stats['bos_recv_share']:.2f}/"
                f"{stats['task_recv_share']:.2f}/"
                f"{stats['rest_recv_share']:.2f} "
                f"(Δnet {stats['bos_delta']:+.3g}/"
                f"{stats['task_delta']:+.3g}/"
                f"{stats['rest_delta']:+.3g}) | "
                f"topΔ={top5}",
                flush=True,
            )

    if not rows:
        raise RuntimeError("no rows produced")

    csv_path = args.output_dir / "lang_attn_buckets.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    top_path = args.output_dir / "lang_top_receivers.csv"
    if top_rows:
        with top_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(top_rows[0].keys()))
            writer.writeheader()
            writer.writerows(top_rows)

    dump_path = args.output_dir / "token_classification.json"
    dump_path.write_text(json.dumps(token_dumps, indent=2, ensure_ascii=False), encoding="utf-8")

    # Aggregate means
    summary: dict[str, float] = {}
    keys = [k for k in rows[0] if k not in ("sample", "layer")]
    for key in keys:
        vals = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        if vals:
            summary[f"mean_{key}"] = float(np.mean(vals))
            summary[f"std_{key}"] = float(np.std(vals))

    # Also: among top-1 receivers, bucket histogram
    top1 = [t for t in top_rows if int(t["rank"]) == 1]
    if top1:
        hist = {b: 0 for b in BUCKETS}
        for t in top1:
            hist[str(t["bucket"])] = hist.get(str(t["bucket"]), 0) + 1
        summary["top1_receiver_hist"] = hist  # type: ignore[assignment]
        summary["top1_n"] = float(len(top1))

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}", flush=True)
    print(f"wrote {top_path}", flush=True)
    print(f"wrote {dump_path}", flush=True)
    print(f"wrote {summary_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
