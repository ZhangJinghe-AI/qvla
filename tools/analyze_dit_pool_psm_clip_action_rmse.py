#!/usr/bin/env python
"""Clip massive vs normal DiT outliers and score action RMSE vs a noise band.

Clip tables are fit on a held-out slice of the calibration set, then the
remaining samples are generated three times (same obs, same diffusion noise):

    none     = unclipped baseline
    massive  = clamp |x| to C_psm on |x| > max(C_pool, C_psm)
    normal   = clamp the pool band C_pool < |x| <= C_psm to C_pool; leave massive

Both classes live inside the old pool selective mean+kσ envelope:

    C_pool[layer, step]  = selective mean+kσ on concatenated fit tokens
    C_psm[layer, step]   = per-sample selective mean+kσ, then max

Fit uses streaming Welford + per-sample-max (no token buffers). Scoring uses
``engine.step`` under ``inference_mode``. Activations, clip tables, actions,
and RMSE stay on GPU; one host transfer writes the CSV/summary.

Example::

    CUDA_VISIBLE_DEVICES=6 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_pool_psm_clip_action_rmse.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_object_120_7_demo.npz \
      --num-samples 80 --fit-count 40 --noise-ensemble-k 4 --microbatch-size 8 \
      --output-dir tools/img/dit_pool_psm_clip_action_rmse_pi05_f40t40n4
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.adapters.pi05.obs import build_pi05_request  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    calibration_noise_for_sample_if_enabled,
    install_per_sample_calibration_noise,
)
from qvla.config import QVLAConfig  # noqa: E402
from qvla.runtime.step_context import reset_step_counters  # noqa: E402

ARMS = ("none", "massive", "normal")
ARM_LABELS = {
    "massive": "massive |x|>C_psm → C_psm",
    "normal": "normal C_pool<|x|≤C_psm → C_pool",
    "noise": "unclipped noise band",
}
ARM_COLORS = {
    "massive": "#C44E52",
    "normal": "#DD8452",
    "noise": "#4C78A8",
}


@dataclass(frozen=True)
class ClipApply:
    activation: torch.Tensor
    n_hit: torch.Tensor


def _chunks(items: list, size: int):
    if int(size) < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}.")
    for start in range(0, len(items), int(size)):
        yield items[start : start + int(size)]


def _clip_arm(
    x: torch.Tensor,
    c_pool: torch.Tensor,
    c_psm: torch.Tensor,
    *,
    arm: str,
    skip_first_token: bool,
    n_tokens: int,
    width: int,
    count_batch: int | None = None,
) -> ClipApply:
    """Clamp one linear input on its own device. Engine batch padding is kept."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}.")
    if int(width) < 1 or int(n_tokens) < 1:
        raise ValueError(f"n_tokens/width must be >= 1, got {n_tokens}, {width}.")
    if int(x.shape[-1]) != int(width):
        raise RuntimeError(
            f"activation last dim {int(x.shape[-1])} != in_features={width}."
        )
    if arm == "none":
        zero = torch.zeros((), device=x.device, dtype=torch.float64)
        return ClipApply(activation=x, n_hit=zero)
    n_rows = int(x.numel() // int(width))
    if n_rows * int(width) != int(x.numel()):
        raise RuntimeError(
            f"activation numel={int(x.numel())} is not divisible by width={width}."
        )
    if n_rows % int(n_tokens) != 0:
        raise RuntimeError(
            f"activation rows={n_rows} not divisible by n_tokens={n_tokens}."
        )
    engine_b = n_rows // int(n_tokens)
    orig_dtype = x.dtype
    orig_shape = x.shape
    btc = x.reshape(engine_b, int(n_tokens), int(width)).to(dtype=torch.float32)
    values = btc.abs()
    channels = int(values.shape[2])
    if tuple(c_pool.shape) != (channels,) or tuple(c_psm.shape) != (channels,):
        raise ValueError(
            "clip vectors must be (C,); "
            f"got C={channels} pool={tuple(c_pool.shape)} psm={tuple(c_psm.shape)}."
        )
    if skip_first_token and int(n_tokens) < 2:
        raise ValueError("skip_first_token needs at least two token rows.")
    pool = c_pool.detach().to(device=values.device, dtype=torch.float32).view(1, 1, -1)
    psm = c_psm.detach().to(device=values.device, dtype=torch.float32).view(1, 1, -1)
    eligible = torch.ones(
        engine_b, int(n_tokens), 1, dtype=torch.bool, device=values.device
    )
    if skip_first_token:
        eligible[:, 0] = False
    if arm == "massive":
        mask = eligible & (values > pool) & (values > psm)
        cap = psm
    else:
        mask = eligible & (values > pool) & (values <= psm)
        cap = pool
    mag = torch.where(mask, cap.expand_as(values), values)
    clipped = (btc.sign() * mag).to(dtype=orig_dtype).reshape(orig_shape)
    counted = mask if count_batch is None else mask[: int(count_batch)]
    n_hit = counted.to(dtype=torch.float64).sum()
    return ClipApply(activation=clipped, n_hit=n_hit)


def _action_parts(
    pred: torch.Tensor, ref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample RMSE parts. ``pred``/``ref`` are ``(B, T, D)`` on the same device."""
    if pred.shape != ref.shape or pred.ndim != 3:
        raise ValueError(
            f"actions must be matching (B, T, D), got {tuple(pred.shape)} vs "
            f"{tuple(ref.shape)}."
        )
    if int(pred.shape[1]) < 2 or int(pred.shape[2]) < 2:
        raise ValueError(
            "Need horizon>=2 and arm+gripper dims, "
            f"got {tuple(pred.shape)}."
        )
    delta = (pred - ref).to(dtype=torch.float64)
    total = delta.square().mean(dim=(1, 2)).sqrt()
    arm = delta[..., :-1]
    endpoint = arm[:, -1, :].square().mean(dim=-1).sqrt()
    local = (arm - arm.mean(dim=1, keepdim=True)).square().mean(dim=(1, 2)).sqrt()
    gripper = delta[..., -1].square().mean(dim=-1).sqrt()
    return total, endpoint, local, gripper


def _mean_pairwise_rmse(chunks: torch.Tensor) -> torch.Tensor:
    """Mean off-diagonal action RMSE across noises. ``chunks`` is ``(K, B, T, D)``."""
    if chunks.ndim != 4:
        raise ValueError(f"chunks must be (K, B, T, D), got {tuple(chunks.shape)}.")
    k = int(chunks.shape[0])
    if k < 2:
        raise ValueError("Need at least two noises to form a noise band.")
    delta = (chunks.unsqueeze(1) - chunks.unsqueeze(0)).to(dtype=torch.float64)
    rmse = delta.square().mean(dim=(-1, -2)).sqrt()
    eye = torch.eye(k, device=chunks.device, dtype=torch.float64).view(k, k, 1)
    off = rmse * (1.0 - eye)
    return off.sum(dim=(0, 1)) / float(k * (k - 1))


def _slice_actions(
    actions: torch.Tensor,
    *,
    batch_size: int,
    horizon: int,
    action_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if not torch.is_tensor(actions):
        raise RuntimeError(f"Engine returned {type(actions)}, expected tensor.")
    if actions.ndim != 3:
        raise RuntimeError(f"Expected actions (B, T, D), got {tuple(actions.shape)}.")
    if int(actions.shape[0]) < int(batch_size):
        raise RuntimeError(
            f"action batch {int(actions.shape[0])} < request batch {batch_size}."
        )
    if int(actions.shape[1]) < int(horizon):
        raise RuntimeError(
            f"action horizon {int(actions.shape[1])} < {horizon}."
        )
    if int(actions.shape[2]) < int(action_dim):
        raise RuntimeError(
            f"action width {int(actions.shape[2])} < action_dim={action_dim}."
        )
    out = actions[: int(batch_size), : int(horizon), : int(action_dim)].detach()
    if out.device != device:
        out = out.to(device=device, non_blocking=True)
    return out.to(dtype=torch.float32)


def _make_request(adapter, obs_list: list[dict], sample_indices: list[int], noise_index: int):
    adapter._ensure_processor()
    noises = [
        calibration_noise_for_sample_if_enabled(
            adapter, idx, noise_index=int(noise_index)
        )
        for idx in sample_indices
    ]
    if not noises or any(item is None for item in noises):
        raise RuntimeError("Calibration noise is not installed for every sample.")
    noise = torch.cat(noises, dim=0)
    if adapter.model_kind == "groot_n17":
        from phyai.models.gr00t_n17.scheduler_ws1_gr00t_n17 import GR00TN17Request
        from qvla.adapters.groot.obs import build_groot_request

        raw = build_groot_request(
            adapter._processor,
            obs_list,
            device=str(adapter.cfg.device),
        )
        return GR00TN17Request(tensors=raw.tensors, noise=noise)
    request = build_pi05_request(
        adapter._processor, obs_list, state_dim=adapter.cfg.state_dim
    )
    return replace(request, noise=noise)


def _run_engine(adapter, request, step_setter) -> torch.Tensor:
    model = adapter.engine.entry.model
    reset_step_counters(model)
    with matched._with_denoise_callback(adapter, step_setter):
        step_setter(None)
        with torch.inference_mode():
            actions = adapter.engine.step(request)
    if not torch.is_tensor(actions):
        raise RuntimeError(f"Engine returned {type(actions)}, expected tensor.")
    return actions


def _fit_clip_tables_streaming(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    sample_indices: list[int],
    *,
    noise_ensemble_k: int,
    num_steps: int,
    expected_tokens: int,
    std_k: float,
    skip_first_token: bool,
    microbatch_size: int,
) -> clipfit.ClipTables:
    if len(batches) != len(sample_indices):
        raise ValueError("batches and sample_indices must have the same length.")
    widths = clipfit._widths(targets)
    pool_welford: dict[tuple[str, int], clipfit._GpuWelford] = {}
    pool_rest: dict[tuple[str, int], torch.Tensor] = {}
    psm_clip: dict[tuple[str, int], torch.Tensor] = {}
    current_step: list[int | None] = [None]
    live_batch_size: list[int] = [1]
    pairs = list(zip(sample_indices, batches))

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            abs_btc = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=live_batch_size[0],
                n_tokens=expected_tokens,
                width=width,
            ).abs()
            key = (name, current_step[0])
            tip, rest = clipfit._split_tip_rest_batch(
                abs_btc, skip_first_token=skip_first_token
            )
            if key not in pool_welford:
                pool_welford[key] = clipfit._GpuWelford()
            pool_welford[key].update(tip)
            if rest is not None:
                if key in pool_rest:
                    torch.maximum(pool_rest[key], rest, out=pool_rest[key])
                else:
                    pool_rest[key] = rest
            for sample in range(int(abs_btc.shape[0])):
                one = clipfit._clip_one_abs(
                    abs_btc[sample],
                    std_k=std_k,
                    skip_first_token=skip_first_token,
                )
                if key in psm_clip:
                    torch.maximum(psm_clip[key], one, out=psm_clip[key])
                else:
                    psm_clip[key] = one
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    try:
        for noise_index in range(int(noise_ensemble_k)):
            for chunk in _chunks(pairs, microbatch_size):
                chunk_idx = [item[0] for item in chunk]
                chunk_obs = [item[1] for item in chunk]
                live_batch_size[0] = len(chunk_obs)
                print(
                    f"[fit clip {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples={chunk_idx[0]}..{chunk_idx[-1]}",
                    flush=True,
                )
                request = _make_request(adapter, chunk_obs, chunk_idx, noise_index)
                current_step[0] = None
                _ = _run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()

    pool_tables: dict[str, torch.Tensor] = {}
    psm_tables: dict[str, torch.Tensor] = {}
    for name, _module in targets:
        pool_rows: list[torch.Tensor] = []
        psm_rows: list[torch.Tensor] = []
        for step in range(num_steps):
            key = (name, step)
            if key not in pool_welford or key not in psm_clip:
                raise RuntimeError(
                    f"{name} denoise step {step} collected no fit activations."
                )
            pool_rows.append(pool_welford[key].clip(std_k, pool_rest.get(key)))
            psm_rows.append(psm_clip[key])
        pool_tables[name] = torch.stack(pool_rows, dim=0)
        psm_tables[name] = torch.stack(psm_rows, dim=0)
    return clipfit.ClipTables(pool=pool_tables, psm=psm_tables)


def _eval_clip_rmse(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    sample_indices: list[int],
    tables: clipfit.ClipTables,
    *,
    noise_ensemble_k: int,
    expected_tokens: int,
    skip_first_token: bool,
    microbatch_size: int,
    runtime: matched.ClipRuntime,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if len(batches) != len(sample_indices):
        raise ValueError("batches and sample_indices must have the same length.")
    widths = clipfit._widths(targets)
    current_step: list[int | None] = [None]
    current_arm: list[str] = ["none"]
    live_batch_size: list[int] = [1]
    occupancy = {
        "massive": torch.zeros((), device=runtime.device, dtype=torch.float64),
        "normal": torch.zeros((), device=runtime.device, dtype=torch.float64),
    }

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            arm = current_arm[0]
            if arm == "none":
                return None
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            step = current_step[0]
            applied = _clip_arm(
                inputs[0],
                tables.pool[name][step],
                tables.psm[name][step],
                arm=arm,
                skip_first_token=skip_first_token,
                n_tokens=expected_tokens,
                width=width,
                count_batch=live_batch_size[0],
            )
            occupancy[arm] = occupancy[arm] + applied.n_hit
            return (applied.activation,) + tuple(inputs[1:])

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    sample_ids: list[int] = []
    rmse_parts: dict[str, list[torch.Tensor]] = {
        "massive": [],
        "normal": [],
        "noise": [],
    }
    extra_parts: dict[str, list[torch.Tensor]] = {
        "endpoint_massive": [],
        "endpoint_normal": [],
        "local_massive": [],
        "local_normal": [],
        "gripper_massive": [],
        "gripper_normal": [],
        "ratio_massive": [],
        "ratio_normal": [],
    }
    pairs = list(zip(sample_indices, batches))
    try:
        for chunk in _chunks(pairs, microbatch_size):
            chunk_idx = [item[0] for item in chunk]
            chunk_obs = [item[1] for item in chunk]
            live_batch_size[0] = len(chunk_obs)
            sample_ids.extend(chunk_idx)
            baselines: list[torch.Tensor] = []
            for noise_index in range(int(noise_ensemble_k)):
                print(
                    f"[eval none {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples={chunk_idx[0]}..{chunk_idx[-1]}",
                    flush=True,
                )
                current_arm[0] = "none"
                request = _make_request(adapter, chunk_obs, chunk_idx, noise_index)
                current_step[0] = None
                raw = _run_engine(adapter, request, step_setter)
                baselines.append(
                    _slice_actions(
                        raw,
                        batch_size=len(chunk_obs),
                        horizon=runtime.action_horizon,
                        action_dim=runtime.action_dim,
                        device=runtime.device,
                    )
                )
            stacked = torch.stack(baselines, dim=0)
            noise_band = _mean_pairwise_rmse(stacked)
            clip_rmse: dict[str, list[torch.Tensor]] = {
                "massive": [],
                "normal": [],
            }
            clip_end: dict[str, list[torch.Tensor]] = {
                "massive": [],
                "normal": [],
            }
            clip_local: dict[str, list[torch.Tensor]] = {
                "massive": [],
                "normal": [],
            }
            clip_grip: dict[str, list[torch.Tensor]] = {
                "massive": [],
                "normal": [],
            }
            for arm in ("massive", "normal"):
                for noise_index in range(int(noise_ensemble_k)):
                    print(
                        f"[eval {arm} {noise_index + 1}/{noise_ensemble_k}] "
                        f"samples={chunk_idx[0]}..{chunk_idx[-1]}",
                        flush=True,
                    )
                    current_arm[0] = arm
                    request = _make_request(
                        adapter, chunk_obs, chunk_idx, noise_index
                    )
                    current_step[0] = None
                    raw = _run_engine(adapter, request, step_setter)
                    pred = _slice_actions(
                        raw,
                        batch_size=len(chunk_obs),
                        horizon=runtime.action_horizon,
                        action_dim=runtime.action_dim,
                        device=runtime.device,
                    )
                    total, endpoint, local, gripper = _action_parts(
                        pred, stacked[noise_index]
                    )
                    clip_rmse[arm].append(total)
                    clip_end[arm].append(endpoint)
                    clip_local[arm].append(local)
                    clip_grip[arm].append(gripper)
            tiny = torch.tensor(1e-30, device=runtime.device, dtype=torch.float64)
            for arm in ("massive", "normal"):
                mean_rmse = torch.stack(clip_rmse[arm], dim=0).mean(dim=0)
                rmse_parts[arm].append(mean_rmse)
                extra_parts[f"endpoint_{arm}"].append(
                    torch.stack(clip_end[arm], dim=0).mean(dim=0)
                )
                extra_parts[f"local_{arm}"].append(
                    torch.stack(clip_local[arm], dim=0).mean(dim=0)
                )
                extra_parts[f"gripper_{arm}"].append(
                    torch.stack(clip_grip[arm], dim=0).mean(dim=0)
                )
                extra_parts[f"ratio_{arm}"].append(
                    mean_rmse / noise_band.clamp_min(tiny)
                )
            rmse_parts["noise"].append(noise_band)
    finally:
        for handle in handles:
            handle.remove()

    per_sample = {
        "sample": torch.tensor(sample_ids, dtype=torch.int64, device=runtime.device),
        "rmse_massive": torch.cat(rmse_parts["massive"]),
        "rmse_normal": torch.cat(rmse_parts["normal"]),
        "rmse_noise": torch.cat(rmse_parts["noise"]),
        "ratio_massive": torch.cat(extra_parts["ratio_massive"]),
        "ratio_normal": torch.cat(extra_parts["ratio_normal"]),
        "endpoint_massive": torch.cat(extra_parts["endpoint_massive"]),
        "endpoint_normal": torch.cat(extra_parts["endpoint_normal"]),
        "local_massive": torch.cat(extra_parts["local_massive"]),
        "local_normal": torch.cat(extra_parts["local_normal"]),
        "gripper_massive": torch.cat(extra_parts["gripper_massive"]),
        "gripper_normal": torch.cat(extra_parts["gripper_normal"]),
    }
    return per_sample, occupancy


def _headline(per_sample: dict[str, torch.Tensor]) -> dict[str, float]:
    out: dict[str, float] = {"n": float(int(per_sample["sample"].numel()))}
    for key, value in per_sample.items():
        if key == "sample":
            continue
        out[f"mean_{key}"] = float(value.to(dtype=torch.float64).mean().item())
        out[f"median_{key}"] = float(value.to(dtype=torch.float64).median().item())
    return out


def _write_sample_csv(per_sample: dict[str, torch.Tensor], path: Path) -> None:
    cpu = {
        key: value.detach().to(device="cpu").numpy()
        for key, value in per_sample.items()
    }
    fieldnames = [
        "sample",
        "rmse_massive",
        "rmse_normal",
        "rmse_noise",
        "ratio_massive",
        "ratio_normal",
        "endpoint_massive",
        "endpoint_normal",
        "local_massive",
        "local_normal",
        "gripper_massive",
        "gripper_normal",
    ]
    n = int(cpu["sample"].shape[0])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(n):
            writer.writerow({key: cpu[key][i] for key in fieldnames})


def _write_summary(
    path: Path,
    *,
    model: str,
    fit_count: int,
    test_count: int,
    noise_ensemble_k: int,
    microbatch_size: int,
    layers: int,
    skip_first_token: bool,
    gap: dict[str, float],
    headline: dict[str, float],
    occupancy: dict[str, float],
) -> None:
    lines = [
        f"model={model}",
        f"fit_samples={fit_count} test_samples={test_count}",
        f"noises={noise_ensemble_k} microbatch={microbatch_size} layers={layers}",
        f"skip_first_token={skip_first_token}",
        "clip: massive |x|>max(C_pool,C_psm) → C_psm",
        "      normal  C_pool<|x|<=C_psm → C_pool; massive left intact",
        "metric: action RMSE vs same-obs unclipped; "
        "noise band = mean pairwise RMSE of unclipped noises",
        "",
        "Fit clip gap (per layer x step x channel):",
        f"  n={int(gap['n_channels'])}  "
        f"P(C_psm>=C_pool)={gap['frac_psm_ge_pool']:.4f}  "
        f"median C_psm/C_pool={gap['median_psm_over_pool']:.4f}",
        "",
        "Headline mean action RMSE (over samples; each sample averages noises):",
        f"  massive  rmse={headline['mean_rmse_massive']:.6e}  "
        f"median={headline['median_rmse_massive']:.6e}  "
        f"/noise={headline['mean_ratio_massive']:.4f}",
        f"  normal   rmse={headline['mean_rmse_normal']:.6e}  "
        f"median={headline['median_rmse_normal']:.6e}  "
        f"/noise={headline['mean_ratio_normal']:.4f}",
        f"  noise    rmse={headline['mean_rmse_noise']:.6e}  "
        f"median={headline['median_rmse_noise']:.6e}",
        "",
        "Arm endpoint / local / gripper RMSE:",
        f"  massive  end={headline['mean_endpoint_massive']:.6e}  "
        f"local={headline['mean_local_massive']:.6e}  "
        f"grip={headline['mean_gripper_massive']:.6e}",
        f"  normal   end={headline['mean_endpoint_normal']:.6e}  "
        f"local={headline['mean_local_normal']:.6e}  "
        f"grip={headline['mean_gripper_normal']:.6e}",
        "",
        "Elements actually clipped on eval forwards (all layers x steps x noises):",
        f"  massive n={occupancy['massive']:.0f}",
        f"  normal  n={occupancy['normal']:.0f}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_rmse(headline: dict[str, float], path: Path, *, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("massive", "normal", "noise")
    heights = [
        headline["mean_rmse_massive"],
        headline["mean_rmse_normal"],
        headline["mean_rmse_noise"],
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    xs = np.arange(len(names))
    ax.bar(xs, heights, color=[ARM_COLORS[n] for n in names], width=0.62)
    ax.set_xticks(xs)
    ax.set_xticklabels([ARM_LABELS[n] for n in names], fontsize=8)
    ax.set_ylabel("mean action RMSE")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=60)
    parser.add_argument(
        "--fit-count",
        type=int,
        default=None,
        help="Samples used to fit C_pool/C_psm. Default: num-samples // 2.",
    )
    parser.add_argument("--noise-ensemble-k", type=int, default=4)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--embodiment-tag", default=None)
    parser.add_argument("--processor-model-name-or-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    fit_count = clipfit._resolve_fit_count(args.num_samples, args.fit_count)
    if args.noise_ensemble_k < 2:
        raise ValueError("noise-ensemble-k must be >= 2 to form a noise band.")
    if args.microbatch_size < 1:
        raise ValueError("microbatch-size must be >= 1.")
    if float(args.outlier_std_k) <= 0.0:
        raise ValueError("outlier-std-k must be > 0.")
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    test_count = args.num_samples - fit_count
    microbatch = min(int(args.microbatch_size), max(fit_count, test_count))
    adapter = clipfit._adapter_from_args(args, max_batch_size=microbatch)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, args.layer_regex, config=config)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"Calibration produced {len(batches)} samples, expected {args.num_samples}."
        )
    install_per_sample_calibration_noise(
        adapter,
        build_seed=args.build_seed,
        noise_ensemble_k=args.noise_ensemble_k,
    )
    skip_first_token = args.model == "groot_n17"
    fit_indices = list(range(fit_count))
    test_indices = list(range(fit_count, args.num_samples))
    fit_batches = [batches[i] for i in fit_indices]
    test_batches = [batches[i] for i in test_indices]
    print(
        f"model={args.model} layers={len(targets)} steps={runtime.num_steps} "
        f"tokens={runtime.n_tokens} skip_first={skip_first_token} "
        f"fit={fit_indices[0]}..{fit_indices[-1]} "
        f"test={test_indices[0]}..{test_indices[-1]} "
        f"noises={args.noise_ensemble_k} microbatch={microbatch}",
        flush=True,
    )
    tables = _fit_clip_tables_streaming(
        adapter,
        targets,
        fit_batches,
        fit_indices,
        noise_ensemble_k=args.noise_ensemble_k,
        num_steps=runtime.num_steps,
        expected_tokens=runtime.n_tokens,
        std_k=args.outlier_std_k,
        skip_first_token=skip_first_token,
        microbatch_size=microbatch,
    )
    gap = clipfit._clip_gap_stats(tables)
    print(
        f"clip tables ready: P(C_psm>=C_pool)={gap['frac_psm_ge_pool']:.4f} "
        f"median ratio={gap['median_psm_over_pool']:.4f}",
        flush=True,
    )
    per_sample, occupancy_gpu = _eval_clip_rmse(
        adapter,
        targets,
        test_batches,
        test_indices,
        tables,
        noise_ensemble_k=args.noise_ensemble_k,
        expected_tokens=runtime.n_tokens,
        skip_first_token=skip_first_token,
        microbatch_size=microbatch,
        runtime=runtime,
    )
    occupancy = {
        "massive": float(occupancy_gpu["massive"].item()),
        "normal": float(occupancy_gpu["normal"].item()),
    }
    headline = _headline(per_sample)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_sample_csv(per_sample, args.output_dir / "per_sample.csv")
    _write_summary(
        args.output_dir / "summary.txt",
        model=args.model,
        fit_count=fit_count,
        test_count=test_count,
        noise_ensemble_k=args.noise_ensemble_k,
        microbatch_size=microbatch,
        layers=len(targets),
        skip_first_token=skip_first_token,
        gap=gap,
        headline=headline,
        occupancy=occupancy,
    )
    _plot_rmse(
        headline,
        args.output_dir / "rmse_vs_noise.png",
        title=(
            f"{args.model} pool/psm clip RMSE  "
            f"fit={fit_count} test={test_count} k={args.noise_ensemble_k}"
        ),
    )
    print(
        f"massive RMSE={headline['mean_rmse_massive']:.4e} "
        f"({headline['mean_ratio_massive']:.3f}x noise)  "
        f"normal RMSE={headline['mean_rmse_normal']:.4e} "
        f"({headline['mean_ratio_normal']:.3f}x noise)  "
        f"noise={headline['mean_rmse_noise']:.4e}",
        flush=True,
    )
    print(f"wrote {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
