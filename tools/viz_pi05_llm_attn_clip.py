"""Visualize attention on image patches, with vs without image-token clip.

Supports:
  * ``language`` — LLM prefix, language(+pad) queries → image keys
  * ``action``   — expert joint attn, action-chunk queries → image keys
                  (averaged over denoise steps)

Uses real pi05 + a local LIBERO calibration npz. Attention is captured from the
eager torch path (FlashInfer does not expose weights). Clip matches the QVLA
image-mask selective mean+3std recipe used in analyze_llm_clip_vs_noclip.

Example::

    CUDA_VISIBLE_DEVICES=5 HF_ENDPOINT=https://hf-mirror.com uv run python \\
      tools/viz_pi05_llm_attn_clip.py \\
      --checkpoint /data/share/pi05_libero_finetuned_v044 \\
      --calibration-data ../calibration_data/libero_object_ns120_s7_c50_j2_e10_demo.npz \\
      --query-mode action \\
      --sample-index 0,8,16,24,40,56 \\
      --output-dir /tmp/pi05_attn_action_clip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from PIL import Image

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_pool_psm_clip_action_rmse as screen  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
import analyze_llm_clip_vs_noclip as clipcmp  # noqa: E402
from analyze_dit_budget_clip import select_fit_indices  # noqa: E402
from qvla.adapters.pi05 import attention_grad as ag  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import select_channels_by_robust_amax  # noqa: E402
from qvla.runtime.wrap import list_target_modules  # noqa: E402


def _entropy(p: np.ndarray) -> float:
    flat = p.reshape(-1).astype(np.float64)
    flat = flat / (flat.sum() + 1e-12)
    return float(-(flat * np.log(flat + 1e-12)).sum())


def _overlay(img: np.ndarray, attn_hw: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = img.shape[:2]
    gh, gw = attn_hw.shape
    ys = (np.linspace(0, gh - 1, h)).astype(int)
    xs = (np.linspace(0, gw - 1, w)).astype(int)
    heat = attn_hw[ys][:, xs]
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-12)
    colored = plt.get_cmap("jet")(Normalize(0, 1)(heat))[..., :3]
    return np.clip((1 - alpha) * img + alpha * colored, 0, 1)


def _to_rgb01(hwc_u8: np.ndarray, size: int = 224) -> np.ndarray:
    img = Image.fromarray(np.asarray(hwc_u8).astype(np.uint8)).convert("RGB")
    img = img.resize((size, size), Image.BICUBIC)
    return np.asarray(img).astype(np.float32) / 255.0


def _install_attn_capture(
    store: dict[int, list[torch.Tensor]],
    *,
    enabled: list[bool],
    n_img: int,
    chunk_size: int,
    query_mode: str,
):
    """Wrap ``_padded_batched_attn`` and stash maps for the chosen query mode."""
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
        if enabled[0] and B >= 1 and lid >= 0 and S_kv > int(n_img):
            keep = False
            if query_mode == "language":
                # LLM prefix: Q covers image+lang (may be bucket-padded).
                keep = S_q > int(n_img)
            elif query_mode == "action":
                # Expert joint: Q is the action chunk; KV is [prefix|suffix].
                keep = S_q == int(chunk_size)
            if keep:
                # language: first call only; action: every denoise step.
                if query_mode == "language" and lid in store and store[lid]:
                    pass
                else:
                    store.setdefault(lid, []).append(attn[0].detach().float().cpu())

        out = torch.matmul(attn, vi)
        return out.transpose(1, 2).reshape(q.shape)

    ag._padded_batched_attn = wrapped  # type: ignore[assignment]
    return original


def _mass_to_cam_maps(
    mass: np.ndarray,
    *,
    n_img: int,
    patches_per_cam: int,
    grid: int,
) -> dict[str, np.ndarray]:
    if mass.shape[0] != n_img:
        raise RuntimeError(f"mass length {mass.shape[0]} != n_img={n_img}")
    n_cam = int(n_img // patches_per_cam)
    out: dict[str, np.ndarray] = {}
    names = ("image", "wrist_image")
    for cam in range(n_cam):
        sl = mass[cam * patches_per_cam : (cam + 1) * patches_per_cam]
        out[names[cam] if cam < len(names) else f"cam{cam}"] = sl.reshape(grid, grid)
    return out


def _lang_to_image_maps(
    attn_hss: torch.Tensor,
    *,
    n_img: int,
    patches_per_cam: int,
    grid: int,
) -> dict[str, np.ndarray]:
    """Mean over heads + language queries → per-camera 16x16 maps."""
    # attn: (H, S_q, S_kv); layout [image | language | pad]. Q may be bucket-padded.
    hmean = attn_hss.mean(dim=0)  # (S_q, S_kv)
    if hmean.shape[1] < n_img:
        raise RuntimeError(f"S_kv={hmean.shape[1]} < n_img={n_img}")
    # Prefer real (non-bucket-pad) query rows when S_q > S_kv.
    q_end = min(int(hmean.shape[0]), int(hmean.shape[1]))
    q = hmean[n_img:q_end, :n_img]  # language(+pad) queries → image keys
    if q.numel() == 0:
        q = hmean[n_img:, :n_img]
    # drop near-empty pad rows
    row_mass = q.sum(dim=-1)
    keep = row_mass > (row_mass.max() * 0.05)
    if bool(keep.any()):
        q = q[keep]
    mass = q.mean(dim=0).numpy()  # (n_img,)
    return _mass_to_cam_maps(
        mass, n_img=n_img, patches_per_cam=patches_per_cam, grid=grid
    )


def _action_to_image_maps(
    attn_steps: list[torch.Tensor],
    *,
    n_img: int,
    patches_per_cam: int,
    grid: int,
    agg: str = "renorm_maxhead_last",
) -> dict[str, np.ndarray]:
    """Action queries → image keys, with sharper aggregation options.

    Joint KV layout per sample is ``[prefix(real_len) | suffix(chunk)]``.
    Image tokens are the first ``n_img`` prefix keys, i.e. columns ``[:n_img]``.

    Softmax is over *all* keys (image+lang+action). Taking raw ``[:n_img]``
    without renormalizing often looks like corner/edge noise. ``renorm_*``
    re-normalizes each query onto image keys only.
    """
    if not attn_steps:
        raise RuntimeError("no action-attention steps captured")
    for step in attn_steps:
        if step.shape[-1] < n_img:
            raise RuntimeError(f"S_kv={step.shape[-1]} < n_img={n_img}")

    if agg == "mean_all":
        # old behaviour: mean steps/heads/queries, no renorm
        stacked = torch.stack(attn_steps, dim=0).mean(dim=0)  # (H, chunk, S_kv)
        mass = stacked.mean(dim=0).mean(dim=0)[:n_img]
    elif agg == "renorm_mean_last":
        attn = attn_steps[-1][:, :, :n_img].float()  # (H, chunk, n_img)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass = attn.mean(dim=0).mean(dim=0)
    elif agg == "renorm_maxhead_last":
        # last denoise step; max over heads keeps the sharpest focus; mean queries
        attn = attn_steps[-1][:, :, :n_img].float()
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass = attn.max(dim=0).values.mean(dim=0)
    elif agg == "renorm_sharpquery_last":
        # last step; mean heads; keep the lowest-entropy action query
        attn = attn_steps[-1][:, :, :n_img].float().mean(dim=0)  # (chunk, n_img)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        # entropy per query
        ent = -(attn.clamp_min(1e-12) * attn.clamp_min(1e-12).log()).sum(dim=-1)
        mass = attn[int(ent.argmin().item())]
    else:
        raise ValueError(f"unknown agg={agg!r}")

    return _mass_to_cam_maps(
        mass.numpy(), n_img=n_img, patches_per_cam=patches_per_cam, grid=grid
    )


def _fit_thresholds(adapter, model, batches, fit_index, *, fit_tokens: str):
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

    handles = [m.register_forward_pre_hook(make_fit_hook(n)) for n, m in listed]
    try:
        for index in fit_index:
            masks = adapter.calibration_outlier_token_keep_mask(
                batches[index], token_scope=fit_tokens
            )
            if not isinstance(masks, tuple):
                masks = (masks, ~masks)
            mask_box[0] = masks
            print(f"[fit] sample {index}", flush=True)
            req = screen._make_request(adapter, [batches[index]], [index], 0)
            screen._run_engine(adapter, req, lambda _s: None)
    finally:
        for h in handles:
            h.remove()

    thresholds: dict[str, torch.Tensor] = {}
    for name, _ in listed:
        st = tip_stats[name]
        if st.mean is None or st.m2 is None or st.amax is None:
            raise RuntimeError(f"no stats for {name}")
        thresholds[name] = clipcmp.image_selective_threshold(
            st.mean, st.m2, st.n, st.amax, rest_amax[name]
        )
        sel, _, _, _ = select_channels_by_robust_amax(st.amax)
        print(
            f"[clip] {name}: selected_frac={float(sel.float().mean()):.3f}",
            flush=True,
        )
    return listed, thresholds


def _run_capture(
    adapter,
    listed,
    thresholds,
    batch,
    sample_index,
    *,
    use_clip: bool,
    n_img: int,
    chunk_size: int,
    query_mode: str,
):
    store: dict[int, list[torch.Tensor]] = {}
    enabled = [True]
    original = _install_attn_capture(
        store,
        enabled=enabled,
        n_img=n_img,
        chunk_size=chunk_size,
        query_mode=query_mode,
    )
    # action mode needs expert joint attn; language mode only needs LLM prefix.
    patch_expert = query_mode == "action"
    patched = ag.patch_attention_for_inference(
        adapter.engine.entry.scheduler,
        llm=True,
        expert=patch_expert,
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
    return store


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
        "--query-mode",
        default="action",
        choices=("language", "action"),
        help="language=LLM prefix lang→image; action=expert action→image",
    )
    p.add_argument(
        "--sample-index",
        default="0,8,16,24,40,56",
        help="comma-separated sample indices, or a single int",
    )
    p.add_argument("--layers", default="4,9,14", help="comma-separated layer ids to plot")
    p.add_argument(
        "--agg",
        default="renorm_maxhead_last",
        choices=(
            "mean_all",
            "renorm_mean_last",
            "renorm_maxhead_last",
            "renorm_sharpquery_last",
        ),
        help="how to turn action attn into an image map (action mode)",
    )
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
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    batches = list(adapter.iter_calibration_batches(n_load))
    install_per_sample_calibration_noise(adapter, build_seed=args.build_seed, noise_ensemble_k=1)

    sched = adapter.engine.entry.scheduler
    n_img = int(sched.image_token_count)
    chunk_size = int(sched.cfg.chunk_size)
    # 224 / 14 = 16 patches per side; 2 cameras → 512 tokens
    grid = 16
    patches_per_cam = grid * grid
    print(
        f"query_mode={args.query_mode} agg={args.agg} n_img={n_img} "
        f"chunk={chunk_size} patches_per_cam={patches_per_cam} samples={sample_indices}",
        flush=True,
    )

    fit_index = select_fit_indices(args.fit_samples, args.fit_pool)
    listed, thresholds = _fit_thresholds(
        adapter, model, batches, fit_index, fit_tokens=args.fit_tokens
    )

    summary_path = args.output_dir / "entropy_summary.csv"
    mode_tag = "action→image" if args.query_mode == "action" else "lang→image"
    with summary_path.open("w", encoding="utf-8") as sf:
        sf.write("sample,layer,camera,entropy_noclip,entropy_clip,delta\n")

        for sample_index in sample_indices:
            batch = batches[sample_index]
            print(f"[capture] no-clip sample={sample_index}", flush=True)
            attn_off = _run_capture(
                adapter,
                listed,
                thresholds,
                batch,
                sample_index,
                use_clip=False,
                n_img=n_img,
                chunk_size=chunk_size,
                query_mode=args.query_mode,
            )
            print(f"[capture] clip sample={sample_index}", flush=True)
            attn_on = _run_capture(
                adapter,
                listed,
                thresholds,
                batch,
                sample_index,
                use_clip=True,
                n_img=n_img,
                chunk_size=chunk_size,
                query_mode=args.query_mode,
            )
            print(
                f"captured layers no-clip={sorted(attn_off)} "
                f"steps0={len(next(iter(attn_off.values()), []))} "
                f"clip={sorted(attn_on)}",
                flush=True,
            )

            imgs = {
                "image": _to_rgb01(batch["images"]["image"]),
                "wrist_image": _to_rgb01(batch["images"]["wrist_image"]),
            }
            task = str(batch.get("task_description", ""))

            for lid in layer_ids:
                if lid not in attn_off or lid not in attn_on:
                    print(f"skip layer {lid}: missing in capture", flush=True)
                    continue
                if args.query_mode == "action":
                    maps_off = _action_to_image_maps(
                        attn_off[lid],
                        n_img=n_img,
                        patches_per_cam=patches_per_cam,
                        grid=grid,
                        agg=args.agg,
                    )
                    maps_on = _action_to_image_maps(
                        attn_on[lid],
                        n_img=n_img,
                        patches_per_cam=patches_per_cam,
                        grid=grid,
                        agg=args.agg,
                    )
                else:
                    maps_off = _lang_to_image_maps(
                        attn_off[lid][0],
                        n_img=n_img,
                        patches_per_cam=patches_per_cam,
                        grid=grid,
                    )
                    maps_on = _lang_to_image_maps(
                        attn_on[lid][0],
                        n_img=n_img,
                        patches_per_cam=patches_per_cam,
                        grid=grid,
                    )

                fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
                fig.suptitle(
                    f"pi05 {mode_tag}  agg={args.agg}  layer={lid}  "
                    f"sample={sample_index}\n{task[:80]}",
                    fontsize=11,
                )
                for row, cam in enumerate(("image", "wrist_image")):
                    axes[row, 0].imshow(imgs[cam])
                    axes[row, 0].set_title(f"{cam}")
                    axes[row, 0].axis("off")

                    e0 = _entropy(maps_off[cam])
                    e1 = _entropy(maps_on[cam])
                    axes[row, 1].imshow(_overlay(imgs[cam], maps_off[cam]))
                    axes[row, 1].set_title(f"no-clip  H={e0:.2f}")
                    axes[row, 1].axis("off")

                    axes[row, 2].imshow(_overlay(imgs[cam], maps_on[cam]))
                    axes[row, 2].set_title(f"image-clip  H={e1:.2f}")
                    axes[row, 2].axis("off")
                    print(
                        f"sample={sample_index} layer={lid} {cam}: "
                        f"entropy no-clip={e0:.3f} clip={e1:.3f} delta={e1 - e0:+.3f}",
                        flush=True,
                    )
                    sf.write(
                        f"{sample_index},{lid},{cam},{e0:.6f},{e1:.6f},{e1 - e0:.6f}\n"
                    )

                out = args.output_dir / f"attn_sample{sample_index}_layer{lid}.png"
                fig.savefig(out, dpi=150)
                plt.close(fig)
                print(f"wrote {out}", flush=True)

    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
