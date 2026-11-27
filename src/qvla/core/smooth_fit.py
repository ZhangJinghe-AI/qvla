"""Fit per-input-channel SmoothQuant scale ``s`` from calibration stats.

Given a linear layer with weight ``W ∈ R^{N×K}`` and per-input-channel
activation amax ``a ∈ R^K``, the SmoothQuant scale is ::

    w_j = max_i |W_{i,j}|
    F̃_j = F_j / max_k F_k              # ∈ (0, 1]
    g_j  = (1 + beta · F̃_j) / mean(1 + beta · F̃)
    ã_j  = a_j · g_j                    # beta=0 → ã=a
    s_j  = ã_j^alpha / w_j^{1-alpha}

``alpha`` still owns the act↔weight migration (SmoothQuant paper default
``0.5``). Fisher only reshapes the *effective* activation amax before that
power:

* larger ``a`` → larger ``s``
* larger ``F̃`` → larger ``s`` (boost)
* ``mean(g) = 1`` so Fisher redistributes mass instead of globally
  inflating/deflating ``s``
* flat Fisher (all equal) → ``g ≡ 1`` → identical to plain SmoothQuant
* peaked Fisher → only the salient tail is boosted; low-F channels stay
  near ``a`` (unlike the old ``ã = a · F̃^beta``, which crushed almost
  every channel when ``F`` was sparse and caused W4A4 collapse)

``alpha=0`` ignores Fisher entirely because ``ã^0 ≡ 1``.
"""

from __future__ import annotations

import logging
import math

import torch

logger = logging.getLogger(__name__)


def pmean_per_step_channel_amax(per_step: torch.Tensor, p: float) -> torch.Tensor:
    """``a_j = (mean_t a_{j,t}^p)^{1/p}`` over denoise steps.

    ``per_step`` is ``(num_steps, in_features)`` non-negative channel absmax.
    """
    if per_step.ndim != 2 or per_step.shape[0] < 1 or per_step.shape[1] < 1:
        raise ValueError(
            "per_step amax must have shape (num_steps>=1, in_features>=1), "
            f"got {tuple(per_step.shape)}."
        )
    p_val = float(p)
    if not math.isfinite(p_val) or p_val <= 0.0:
        raise ValueError(f"p-mean p must be finite and > 0, got {p}.")
    table = per_step.detach().to(torch.float32)
    if not bool(torch.isfinite(table).all().item()):
        raise RuntimeError("per-step channel amax contains non-finite values.")
    if bool((table < 0).any().item()):
        raise RuntimeError("per-step channel amax must be non-negative.")
    out = table.pow(p_val).mean(dim=0).pow(1.0 / p_val)
    if not bool(torch.isfinite(out).all().item()):
        raise RuntimeError(
            f"p-mean(p={p_val}) produced non-finite channel amax."
        )
    return out


def fit_smooth_scale(
    *,
    layer_name: str | None,
    weight: torch.Tensor,
    act_channel_amax: torch.Tensor,
    alpha: float,
    epsilon: float = 1e-5,
    fisher: torch.Tensor | None = None,
    fisher_beta: float = 0.0,
    s_min: float = 1e-4,
    s_max: float = 1e4,
    mxfp4_refine: bool = False,
    mxfp4_block_refine: bool = False,
    mxfp4_scale_mode: str = "ocp",
) -> torch.Tensor:
    """Fit :math:`s` for one layer.

    Parameters
    ----------
    weight:
        ``(out_features, in_features)`` weight tensor (already flattened for
        Conv2d).
    act_channel_amax:
        ``(in_features,)`` positive tensor used as the SmoothQuant numerator
        ``a_j``. Typically hard absmax ``max_t |x_{t,j}|``, or a clipped
        percentile statistic (see ``ScopeConfig.smooth_act_percentile``).
    alpha:
        Migration knob in ``[0, 1]``. ``0.5`` is a reasonable default.
    epsilon:
        Floor added to ``a`` / ``w`` / ``F̃`` before powers to avoid ``0`` on
        near-dead channels.
    fisher:
        Optional ``(in_features,)`` per-channel Fisher sensitivity. Ignored
        when ``fisher_beta == 0``. Max-normalised to ``F̃ ∈ (0, 1]`` then
        converted to a mean-1 boost ``g = (1 + beta·F̃) / mean(...)``.
    fisher_beta:
        Non-negative boost strength on ``F̃`` (see module docstring). ``0``
        disables Fisher reweighting.
    s_min, s_max:
        Hard clamps on ``s`` to bound the weight-column blow-up.
    mxfp4_refine:
        When True, apply :func:`refine_smooth_scale_mxfp4` on-device before
        the CPU copy. Default False keeps classic SmoothQuant bit-identical.
    mxfp4_block_refine:
        When True, apply :func:`refine_smooth_scale_mxfp4_block`. Mutually
        exclusive with ``mxfp4_refine``.
    mxfp4_scale_mode:
        UE8M0 formula used inside MXFP4 refine (``ocp`` / ``e2m1_max``).
        Must match the pack's quantize scale mode. Default ``ocp``.

    Raises
    ------
    ValueError
        On invalid arguments or degenerate stats (non-finite ``s``, wrong
        shapes, negative alpha/beta, missing Fisher when ``fisher_beta != 0``,
        etc.). All-zero Fisher is *not* an error: the layer is assumed off
        the action graph and Fisher reweighting is skipped (plain SQ).
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D, got {tuple(weight.shape)}.")
    N, K = int(weight.shape[0]), int(weight.shape[1])
    del N
    if act_channel_amax.ndim != 1 or int(act_channel_amax.shape[0]) != K:
        raise ValueError(
            f"act_channel_amax must have shape ({K},), got "
            f"{tuple(act_channel_amax.shape)}."
        )
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    if float(fisher_beta) < 0.0:
        raise ValueError(
            f"fisher_beta must be >= 0 (boost strength), got {fisher_beta}."
        )
    if float(epsilon) <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}.")
    if not (float(s_min) > 0.0 and float(s_max) > float(s_min)):
        raise ValueError(
            f"s_min / s_max invalid: got s_min={s_min}, s_max={s_max}."
        )

    device = weight.device
    W = weight.detach().to(device, dtype=torch.float32)
    a = act_channel_amax.detach().to(device, dtype=torch.float32).abs()
    w = W.abs().amax(dim=0)

    a_c = a.clamp_min(float(epsilon))
    w_c = w.clamp_min(float(epsilon))

    # Fold Fisher into activation amax *before* the SmoothQuant power so
    # alpha still owns act↔weight migration.
    a_eff = a_c
    used_fisher = False
    if float(fisher_beta) != 0.0:
        if fisher is None:
            raise ValueError(
                f"fisher_beta={fisher_beta} requires a Fisher tensor for "
                f"layer {layer_name!r}, got None."
            )
        if fisher.ndim != 1 or int(fisher.shape[0]) != K:
            raise ValueError(
                f"fisher must have shape ({K},), got {tuple(fisher.shape)}."
            )
        f = fisher.detach().to(device, dtype=torch.float32).clamp_min(0.0)
        f_max = f.max()
        if float(f_max.item()) <= 0.0:
            # Layers off the action graph (e.g. pi05 LLM final o_proj / MLP)
            # legitimately report all-zero Fisher. Keep plain SmoothQuant.
            logger.warning(
                "SmoothQuant %s: fisher_beta=%.2f but Fisher is all-zero "
                "(layer not on the action graph); skipping Fisher reweighting.",
                layer_name,
                float(fisher_beta),
            )
        else:
            # F̃ ∈ (0, 1]; boost-only gate with mean(g)=1 so peaked Fisher
            # raises the salient tail without crushing the bulk of channels.
            f_norm = (f / f_max).clamp_min(float(epsilon))
            g = 1.0 + float(fisher_beta) * f_norm
            g = g / g.mean().clamp_min(float(epsilon))
            a_eff = a_c * g
            used_fisher = True

    s = a_eff.pow(float(alpha)) / w_c.pow(1.0 - float(alpha))

    # Dead channels (both activation and weight zero) contribute nothing to y;
    # pin s=1 so the runtime division is a no-op there.
    dead_mask = (a == 0) & (w == 0)
    if bool(dead_mask.any().item()):
        s = torch.where(dead_mask, torch.ones_like(s), s)

    if not torch.isfinite(s).all():
        raise ValueError(
            f"SmoothQuant scale for layer {layer_name!r} contains non-finite "
            "entries after fit; inspect calibration stats."
        )

    s = s.clamp(min=float(s_min), max=float(s_max))

    logger.info(
        "SmoothQuant fit %s: alpha=%.2f fisher_beta=%.2f "
        "s in [%.3e, %.3e] log10-range=%.2f dead=%d/%d used_fisher=%s",
        layer_name,
        float(alpha),
        float(fisher_beta),
        float(s.min().item()),
        float(s.max().item()),
        float((s.max() / s.min()).log10().item()),
        int(dead_mask.sum().item()),
        K,
        used_fisher,
    )

    if bool(mxfp4_refine) and bool(mxfp4_block_refine):
        raise ValueError(
            "mxfp4_refine and mxfp4_block_refine are mutually exclusive."
        )
    if mxfp4_refine:
        return refine_smooth_scale_mxfp4(
            layer_name=layer_name,
            smooth_scale=s,
            act_channel_amax=a,
            epsilon=float(epsilon),
            s_min=float(s_min),
            s_max=float(s_max),
            scale_mode=mxfp4_scale_mode,
        )
    if mxfp4_block_refine:
        return refine_smooth_scale_mxfp4_block(
            layer_name=layer_name,
            smooth_scale=s,
            act_channel_amax=a,
            epsilon=float(epsilon),
            s_min=float(s_min),
            s_max=float(s_max),
            scale_mode=mxfp4_scale_mode,
        )

    return s.cpu().to(torch.float32).contiguous()


def refine_smooth_scale_mxfp4(
    *,
    layer_name: str | None,
    smooth_scale: torch.Tensor,
    act_channel_amax: torch.Tensor,
    block_size: int = 32,
    top_k: int = 3,
    epsilon: float = 1e-5,
    s_min: float = 1e-4,
    s_max: float = 1e4,
    scale_mode: str = "ocp",
) -> torch.Tensor:
    """Retune SmoothQuant ``s`` so MXFP4 block peaks prefer E2M1 max 6.

    After classic SmoothQuant, each MX block (size ``block_size``) ranks
    channels by calibrated ``a_j / s_j`` and keeps the top ``top_k``.  Each
    selected channel is treated as a prospective block champion and its
    ``s`` is set so ``(a/s) / ue8m0(a/s)`` lands on ``FP4_E2M1_MAX`` (6)::

        n = (a/s0) / mx_scale(a/s0; scale_mode)
        s = s0 * (n / 6)

    ``scale_mode`` must match quantize (``ocp`` → n∈[4,8); ``e2m1_max`` →
    n∈(3,6]).  Runs on ``act_channel_amax``'s device.  Returns float32 CPU
    ``s``, matching :func:`fit_smooth_scale`.
    """
    from qvla.core.quantize import (
        FP4_E2M1_MAX,
        MXFP4_BLOCK_SIZE,
        _mxfp4_scale_from_amax,
        _validate_mxfp4_scale_mode,
    )

    scale_mode = _validate_mxfp4_scale_mode(scale_mode)

    if int(block_size) != int(MXFP4_BLOCK_SIZE):
        raise ValueError(
            f"MXFP4 smooth refine requires block_size={MXFP4_BLOCK_SIZE}, "
            f"got {block_size}."
        )
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if smooth_scale.ndim != 1:
        raise ValueError(
            f"smooth_scale must be 1-D, got {tuple(smooth_scale.shape)}."
        )
    K = int(smooth_scale.numel())
    if act_channel_amax.ndim != 1 or int(act_channel_amax.numel()) != K:
        raise ValueError(
            f"act_channel_amax must have shape ({K},), got "
            f"{tuple(act_channel_amax.shape)}."
        )
    if K % int(block_size) != 0:
        raise ValueError(
            f"MXFP4 smooth refine requires K divisible by {block_size}, "
            f"got K={K}."
        )
    if not (float(s_min) > 0.0 and float(s_max) > float(s_min)):
        raise ValueError(
            f"s_min / s_max invalid: got s_min={s_min}, s_max={s_max}."
        )
    if float(epsilon) <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}.")

    device = act_channel_amax.device
    a = act_channel_amax.detach().to(device=device, dtype=torch.float32).abs()
    s0 = smooth_scale.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(s0).all() or not bool((s0 > 0).all().item()):
        raise ValueError(
            f"smooth_scale for layer {layer_name!r} must be finite and > 0."
        )

    v = a / s0.clamp_min(float(epsilon))
    n_blocks = K // int(block_size)
    v_blocks = v.view(n_blocks, int(block_size))
    k_pick = min(int(top_k), int(block_size))
    _topk_vals, topk_idx = torch.topk(v_blocks, k=k_pick, dim=1)
    del _topk_vals
    block_offsets = (
        torch.arange(n_blocks, device=device, dtype=torch.long) * int(block_size)
    )
    abs_idx = (block_offsets.unsqueeze(1) + topk_idx.to(torch.long)).reshape(-1)

    a_sel = a.index_select(0, abs_idx)
    alive = a_sel > float(epsilon)
    if not bool(alive.any().item()):
        logger.info(
            "SmoothQuant MXFP4 refine %s: no live top-%d channels; s unchanged.",
            layer_name,
            k_pick,
        )
        return s0.cpu().to(torch.float32).contiguous()

    abs_idx_alive = abs_idx[alive]
    v_sel = v.index_select(0, abs_idx_alive)
    s0_sel = s0.index_select(0, abs_idx_alive)
    n_sel = v_sel / _mxfp4_scale_from_amax(v_sel, mode=scale_mode)
    s_new_sel = (s0_sel * (n_sel / float(FP4_E2M1_MAX))).clamp(
        min=float(s_min), max=float(s_max)
    )
    if not torch.isfinite(s_new_sel).all():
        raise ValueError(
            f"MXFP4 smooth refine for layer {layer_name!r} produced "
            "non-finite s."
        )

    s_out = s0.clone()
    s_out.index_copy_(0, abs_idx_alive, s_new_sel)

    logger.info(
        "SmoothQuant MXFP4 refine %s: scale_mode=%s top_k=%d blocks=%d "
        "updated=%d/%d s in [%.3e, %.3e]",
        layer_name,
        scale_mode,
        k_pick,
        n_blocks,
        int(abs_idx_alive.numel()),
        K,
        float(s_out.min().item()),
        float(s_out.max().item()),
    )
    return s_out.cpu().to(torch.float32).contiguous()


def refine_smooth_scale_mxfp4_block(
    *,
    layer_name: str | None,
    smooth_scale: torch.Tensor,
    act_channel_amax: torch.Tensor,
    block_size: int = 32,
    near_ratio: float = 0.9,
    epsilon: float = 1e-5,
    s_min: float = 1e-4,
    s_max: float = 1e4,
    scale_mode: str = "ocp",
) -> torch.Tensor:
    """Block-max MXFP4 SmoothQuant refine (shared γ + MX QDQ pick).

    Unlike :func:`refine_smooth_scale_mxfp4` (per-channel top-k → n=6), this
    targets the quantity UE8M0 actually uses::

        M = max_j (a_j / s0_j)
        γ0 = (M / ue8m0(M; scale_mode)) / 6

    Channels with ``a_j/s0_j >= near_ratio · M`` share one γ.  Candidates
    ``γ ∈ γ0 · {0.85,0.90,0.95,1,1.05,1.10}`` are scored by MXFP4 QDQ MSE on
    the calibrated channel-amax vector (same ``scale_mode``); the best γ is
    applied.  Runs on ``act_channel_amax``'s device; returns float32 CPU ``s``.
    """
    from qvla.core.quantize import (
        FP4_E2M1_MAX,
        MXFP4_BLOCK_SIZE,
        _fp4_e2m1_quantize,
        _mxfp4_scale_from_amax,
        _validate_mxfp4_scale_mode,
    )

    scale_mode = _validate_mxfp4_scale_mode(scale_mode)

    if int(block_size) != int(MXFP4_BLOCK_SIZE):
        raise ValueError(
            f"MXFP4 block refine requires block_size={MXFP4_BLOCK_SIZE}, "
            f"got {block_size}."
        )
    if not (0.0 < float(near_ratio) <= 1.0):
        raise ValueError(
            f"near_ratio must be in (0, 1], got {near_ratio}."
        )
    if smooth_scale.ndim != 1:
        raise ValueError(
            f"smooth_scale must be 1-D, got {tuple(smooth_scale.shape)}."
        )
    K = int(smooth_scale.numel())
    if act_channel_amax.ndim != 1 or int(act_channel_amax.numel()) != K:
        raise ValueError(
            f"act_channel_amax must have shape ({K},), got "
            f"{tuple(act_channel_amax.shape)}."
        )
    if K % int(block_size) != 0:
        raise ValueError(
            f"MXFP4 block refine requires K divisible by {block_size}, "
            f"got K={K}."
        )
    if not (float(s_min) > 0.0 and float(s_max) > float(s_min)):
        raise ValueError(
            f"s_min / s_max invalid: got s_min={s_min}, s_max={s_max}."
        )
    if float(epsilon) <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}.")

    device = act_channel_amax.device
    a = act_channel_amax.detach().to(device=device, dtype=torch.float32).abs()
    s0 = smooth_scale.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(s0).all() or not bool((s0 > 0).all().item()):
        raise ValueError(
            f"smooth_scale for layer {layer_name!r} must be finite and > 0."
        )

    bs = int(block_size)
    n_blocks = K // bs
    eps = float(epsilon)
    v = a / s0.clamp_min(eps)
    a_b = a.view(n_blocks, bs)
    s0_b = s0.view(n_blocks, bs)
    v_b = v.view(n_blocks, bs)
    M = v_b.amax(dim=1)
    alive = M > eps
    if not bool(alive.any().item()):
        logger.info(
            "SmoothQuant MXFP4 block refine %s: no live blocks; s unchanged.",
            layer_name,
        )
        return s0.cpu().to(torch.float32).contiguous()

    scale_M = _mxfp4_scale_from_amax(M.clamp_min(eps), mode=scale_mode)
    gamma0 = (M / scale_M) / float(FP4_E2M1_MAX)
    near = (v_b >= (float(near_ratio) * M.unsqueeze(1))) & (a_b > eps)

    rels = torch.tensor(
        [0.85, 0.90, 0.95, 1.00, 1.05, 1.10],
        device=device,
        dtype=torch.float32,
    )
    n_cand = int(rels.numel())
    gamma_cands = gamma0.unsqueeze(0) * rels.unsqueeze(1)  # (C, nb)
    g = gamma_cands.unsqueeze(2)  # (C, nb, 1)
    near_e = near.unsqueeze(0)
    s_cand = torch.where(near_e, s0_b.unsqueeze(0) * g, s0_b.unsqueeze(0)).clamp(
        min=float(s_min), max=float(s_max)
    )
    v_cand = a_b.unsqueeze(0) / s_cand.clamp_min(eps)
    M_cand = v_cand.amax(dim=2)
    scale_cand = _mxfp4_scale_from_amax(
        M_cand.reshape(-1), mode=scale_mode
    ).view(n_cand, n_blocks)
    scaled = v_cand / scale_cand.unsqueeze(2).clamp_min(eps)
    _, q_grid = _fp4_e2m1_quantize(scaled.reshape(-1))
    q_vals = q_grid.view(n_cand, n_blocks, bs) * scale_cand.unsqueeze(2)
    x_hat = q_vals * s_cand
    err = ((x_hat - a_b.unsqueeze(0)) ** 2).sum(dim=2)  # (C, nb)
    # Dead blocks: keep s0 by forcing the γ=γ0·1.00 candidate.
    one_idx = int((rels - 1.0).abs().argmin().item())
    err = err.clone()
    err[:, ~alive] = float("inf")
    err[one_idx, ~alive] = 0.0

    best = err.argmin(dim=0)  # (nb,)
    best_gamma = gamma_cands.gather(0, best.unsqueeze(0)).squeeze(0)
    s_out_b = torch.where(
        near & alive.unsqueeze(1),
        (s0_b * best_gamma.unsqueeze(1)).clamp(min=float(s_min), max=float(s_max)),
        s0_b,
    )
    s_out = s_out_b.reshape(K)
    if not torch.isfinite(s_out).all():
        raise ValueError(
            f"MXFP4 block refine for layer {layer_name!r} produced "
            "non-finite s."
        )

    n_updated = int((near & alive.unsqueeze(1)).sum().item())
    logger.info(
        "SmoothQuant MXFP4 block refine %s: scale_mode=%s near_ratio=%.2f "
        "blocks=%d updated=%d/%d s in [%.3e, %.3e]",
        layer_name,
        scale_mode,
        float(near_ratio),
        n_blocks,
        n_updated,
        K,
        float(s_out.min().item()),
        float(s_out.max().item()),
    )
    return s_out.cpu().to(torch.float32).contiguous()


__all__ = [
    "fit_smooth_scale",
    "pmean_per_step_channel_amax",
    "refine_smooth_scale_mxfp4",
    "refine_smooth_scale_mxfp4_block",
]
