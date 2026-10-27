#!/usr/bin/env python
"""First-order clip impact of pool-range massive vs normal DiT outliers.

Clip tables are fit on a held-out slice of the calibration set, then scored
on the remaining samples. Both classes live inside the **pool** selective
mean+kσ envelope (the old concatenated-token clip):

    C_pool[layer, step]  = selective mean+kσ on concatenated fit tokens
    C_psm[layer, step]   = per-sample selective mean+kσ, then max

    massive = |x| > C_pool and |x| > C_psm     (per-sample-max would clip)
    normal  = |x| > C_pool and |x| <= C_psm    (only pool would clip)

Each element contributes

    impact = g * (|x| - C)

where ``g = sqrt(sum_m (d action_m / d x)^2)`` (Hutchinson) and ``C`` is
``C_psm`` for massive, ``C_pool`` for normal. The headline number is the
mean over elements in that class (sum / count). GR00T drops token 0.

Example::

    CUDA_VISIBLE_DEVICES=6 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_pool_psm_outlier_grad_impact.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \
      --num-samples 8 --fit-count 4 --noise-ensemble-k 4 --hutchinson-probes 8 \
      --output-dir tools/img/dit_pool_psm_outlier_grad_impact_pi05_f4t4n4
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
from qvla.adapters import get_adapter  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.build.collector import AmaxCollectPlan  # noqa: E402
from qvla.build.fisher import resolve_fisher_action_dim  # noqa: E402
from qvla.build.fisher.common import select_fisher_actions  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import (  # noqa: E402
    MAD_NORMAL_SCALE,
    SELECTIVE_CHANNEL_MAD_K,
)

CLASS_NAMES = ("massive", "normal")
CLASS_LABELS = {
    "massive": "massive (|x|>C_psm)",
    "normal": "normal (C_pool<|x|<=C_psm)",
}
CLASS_COLORS = {
    "massive": "#C44E52",
    "normal": "#DD8452",
}


@dataclass(frozen=True)
class ClassMasks:
    massive: torch.Tensor
    normal: torch.Tensor


@dataclass(frozen=True)
class SiteImpact:
    n_massive: int
    n_normal: int
    sum_impact_massive: float
    sum_impact_normal: float
    sum_grad_massive: float
    sum_grad_normal: float
    sum_red_massive: float
    sum_red_normal: float


@dataclass
class ImpactAccum:
    n: int = 0
    impact: float = 0.0
    grad: float = 0.0
    reduction: float = 0.0

    def add(self, n: int, impact: float, grad: float, reduction: float) -> None:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}.")
        if n == 0:
            return
        self.n += int(n)
        self.impact += float(impact)
        self.grad += float(grad)
        self.reduction += float(reduction)

    def means(self) -> dict[str, float]:
        if self.n == 0:
            nan = float("nan")
            return {
                "n": 0,
                "mean_impact": nan,
                "mean_grad": nan,
                "mean_reduction": nan,
            }
        return {
            "n": int(self.n),
            "mean_impact": self.impact / self.n,
            "mean_grad": self.grad / self.n,
            "mean_reduction": self.reduction / self.n,
        }


@dataclass
class DualAccum:
    massive: ImpactAccum = field(default_factory=ImpactAccum)
    normal: ImpactAccum = field(default_factory=ImpactAccum)

    def add_site(self, site: SiteImpact) -> None:
        self.massive.add(
            site.n_massive,
            site.sum_impact_massive,
            site.sum_grad_massive,
            site.sum_red_massive,
        )
        self.normal.add(
            site.n_normal,
            site.sum_impact_normal,
            site.sum_grad_normal,
            site.sum_red_normal,
        )

    def as_row(self) -> dict[str, float]:
        massive = self.massive.means()
        normal = self.normal.means()
        ratio = float("nan")
        if (
            massive["n"] > 0
            and normal["n"] > 0
            and math.isfinite(massive["mean_impact"])
            and math.isfinite(normal["mean_impact"])
            and massive["mean_impact"] > 0.0
        ):
            ratio = normal["mean_impact"] / massive["mean_impact"]
        return {
            "n_massive": massive["n"],
            "n_normal": normal["n"],
            "mean_impact_massive": massive["mean_impact"],
            "mean_impact_normal": normal["mean_impact"],
            "mean_grad_massive": massive["mean_grad"],
            "mean_grad_normal": normal["mean_grad"],
            "mean_red_massive": massive["mean_reduction"],
            "mean_red_normal": normal["mean_reduction"],
            "ratio_normal_over_massive": ratio,
        }


@dataclass(frozen=True)
class ClipTables:
    pool: dict[str, torch.Tensor]
    psm: dict[str, torch.Tensor]


@dataclass(frozen=True)
class SiteRow:
    sample: int
    noise: int
    step: int
    layer: str
    n_massive: int
    n_normal: int
    mean_impact_massive: float
    mean_impact_normal: float
    mean_grad_massive: float
    mean_grad_normal: float
    mean_red_massive: float
    mean_red_normal: float


def _adapter_from_args(args: argparse.Namespace, *, max_batch_size: int):
    kwargs: dict = {
        "checkpoint_path": args.checkpoint,
        "calibration_source": "file",
        "calibration_data_path": args.calibration_data,
        "device": args.device,
        "params_dtype": args.params_dtype,
        "max_batch_size": int(max_batch_size),
    }
    if args.model == "groot_n17":
        from qvla.adapters.groot.config import DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH

        kwargs["embodiment_tag"] = args.embodiment_tag or "LIBERO_PANDA"
        kwargs["processor_model_name_or_path"] = (
            args.processor_model_name_or_path
            or DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH
        )
        kwargs["action_dim"] = args.action_dim
    return get_adapter(args.model, **kwargs)


def _resolve_fit_count(num_samples: int, fit_count: int | None) -> int:
    if num_samples < 2:
        raise ValueError("Need at least 2 samples to split fit/test.")
    resolved = num_samples // 2 if fit_count is None else int(fit_count)
    if resolved < 1 or resolved >= num_samples:
        raise ValueError(
            "fit-count must be in [1, num_samples-1], "
            f"got fit_count={resolved}, num_samples={num_samples}."
        )
    return resolved


def _clip_plan(
    *,
    std_k: float,
    skip_first_token: bool,
    per_sample_max: bool,
) -> AmaxCollectPlan:
    if float(std_k) <= 0.0:
        raise ValueError(f"std_k must be > 0, got {std_k}.")
    return AmaxCollectPlan(
        collect_hessian=False,
        collect_adaptive_inner_channel=True,
        outlier_std_k=float(std_k),
        outlier_selective_channels=True,
        outlier_skip_first_token=bool(skip_first_token),
        outlier_per_sample_max=bool(per_sample_max),
    )


def _as_btc(
    x: torch.Tensor,
    *,
    batch_size: int,
    n_tokens: int,
    width: int,
) -> torch.Tensor:
    """Reshape a linear input to ``(B, T, C)``, dropping engine batch padding.

    pi0.5 expert linears see ``(max_batch * chunk, C)``. When the live
    request is smaller than ``max_batch_size``, dummy samples are appended;
    keep only the first ``batch_size`` rows of samples.
    """
    if int(width) < 1 or int(n_tokens) < 1 or int(batch_size) < 1:
        raise ValueError(
            f"batch_size/n_tokens/width must be >= 1, got "
            f"{batch_size}, {n_tokens}, {width}."
        )
    if int(x.shape[-1]) != int(width):
        raise RuntimeError(
            f"activation last dim {int(x.shape[-1])} != in_features={width}."
        )
    n_rows = int(x.numel() // int(width))
    if n_rows * int(width) != int(x.numel()):
        raise RuntimeError(
            f"activation numel={int(x.numel())} is not divisible by "
            f"in_features={width}."
        )
    if n_rows % int(n_tokens) != 0:
        raise RuntimeError(
            f"activation rows={n_rows} not divisible by n_tokens={n_tokens} "
            f"(shape={tuple(x.shape)})."
        )
    engine_b = n_rows // int(n_tokens)
    if engine_b < int(batch_size):
        raise RuntimeError(
            f"activation batch {engine_b} < request batch {batch_size}."
        )
    return x.reshape(engine_b, int(n_tokens), int(width))[: int(batch_size)]


class _GpuWelford:
    """Per-channel Welford on GPU. No CPU syncs."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: torch.Tensor | None = None
        self.m2: torch.Tensor | None = None
        self.amax: torch.Tensor | None = None

    def update(self, tip: torch.Tensor) -> None:
        if tip.ndim != 2:
            raise ValueError(f"tip must be (T, C), got {tuple(tip.shape)}.")
        tip32 = tip.detach().to(dtype=torch.float32)
        t = int(tip32.shape[0])
        if t < 1:
            raise RuntimeError("Welford tip chunk is empty.")
        b_mean = tip32.mean(dim=0)
        b_m2 = (tip32 - b_mean).square().sum(dim=0)
        b_amax = tip32.amax(dim=0)
        if self.n == 0:
            self.mean = b_mean
            self.m2 = b_m2
            self.amax = b_amax
            self.n = t
            return
        assert self.mean is not None and self.m2 is not None and self.amax is not None
        delta = b_mean - self.mean
        new_n = self.n + t
        self.mean = self.mean + delta * (t / new_n)
        self.m2 = self.m2 + b_m2 + delta.square() * (self.n * t / new_n)
        torch.maximum(self.amax, b_amax, out=self.amax)
        self.n = new_n

    def clip(self, std_k: float, rest: torch.Tensor | None) -> torch.Tensor:
        if self.n < 2 or self.mean is None or self.m2 is None or self.amax is None:
            raise RuntimeError(f"Welford clip needs >= 2 tokens, got T={self.n}.")
        std = (self.m2 / self.n).clamp_min(0.0).sqrt()
        clipped = torch.minimum(self.amax, self.mean + float(std_k) * std)
        selected = _mad_select(self.amax)
        a = torch.where(selected, clipped, self.amax)
        if rest is None:
            return a
        rest32 = rest.detach().to(device=a.device, dtype=torch.float32)
        return torch.where(
            selected,
            torch.maximum(a, rest32),
            torch.maximum(self.amax, rest32),
        )


def _mad_select(channel_amax: torch.Tensor) -> torch.Tensor:
    values = channel_amax.detach().to(dtype=torch.float32)
    center = torch.quantile(values, 0.5)
    mad = torch.quantile((values - center).abs(), 0.5)
    threshold = center + SELECTIVE_CHANNEL_MAD_K * MAD_NORMAL_SCALE * mad
    return values > threshold


def _clip_one_abs(
    abs_tokens: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> torch.Tensor:
    """Selective mean+kσ clip for one ``(T, C)`` map, all on the tensor device."""
    if abs_tokens.ndim != 2:
        raise ValueError(f"abs_tokens must be (T, C), got {tuple(abs_tokens.shape)}.")
    values = abs_tokens.detach().to(dtype=torch.float32)
    if skip_first_token:
        if int(values.shape[0]) < 2:
            raise ValueError("skip_first_token needs at least two token rows.")
        tip = values[1:]
        rest = values[0]
    else:
        tip = values
        rest = None
    if int(tip.shape[0]) < 2:
        raise ValueError(f"selective clip needs >= 2 tip tokens, got T={int(tip.shape[0])}.")
    mu = tip.mean(dim=0)
    std = tip.std(dim=0, unbiased=False)
    amax = tip.amax(dim=0)
    clipped = torch.minimum(amax, mu + float(std_k) * std)
    selected = _mad_select(amax)
    a = torch.where(selected, clipped, amax)
    if rest is None:
        return a
    return torch.where(
        selected,
        torch.maximum(a, rest),
        torch.maximum(amax, rest),
    )


def _split_tip_rest_batch(
    abs_btc: torch.Tensor,
    *,
    skip_first_token: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(tip (N, C), rest_amax (C,) or None)`` from ``(B, T, C)``."""
    if abs_btc.ndim != 3:
        raise ValueError(f"abs_btc must be (B, T, C), got {tuple(abs_btc.shape)}.")
    values = abs_btc.detach().to(dtype=torch.float32)
    if skip_first_token:
        if int(values.shape[1]) < 2:
            raise ValueError("skip_first_token needs at least two token rows.")
        tip = values[:, 1:, :].reshape(-1, values.shape[2])
        rest = values[:, 0, :].amax(dim=0)
        return tip, rest
    return values.reshape(-1, values.shape[2]), None


def _gpu_scalar(device: torch.device | str) -> torch.Tensor:
    return torch.zeros((), device=device, dtype=torch.float64)


@dataclass
class GpuAccum:
    n: torch.Tensor
    impact: torch.Tensor
    grad: torch.Tensor
    reduction: torch.Tensor

    @classmethod
    def zeros(cls, device: torch.device | str) -> "GpuAccum":
        return cls(
            n=_gpu_scalar(device),
            impact=_gpu_scalar(device),
            grad=_gpu_scalar(device),
            reduction=_gpu_scalar(device),
        )

    def add(
        self,
        n: torch.Tensor,
        impact: torch.Tensor,
        grad: torch.Tensor,
        reduction: torch.Tensor,
    ) -> None:
        self.n = self.n + n.to(dtype=torch.float64)
        self.impact = self.impact + impact.to(dtype=torch.float64)
        self.grad = self.grad + grad.to(dtype=torch.float64)
        self.reduction = self.reduction + reduction.to(dtype=torch.float64)

    def to_cpu(self) -> ImpactAccum:
        acc = ImpactAccum()
        acc.add(
            int(self.n.item()),
            float(self.impact.item()),
            float(self.grad.item()),
            float(self.reduction.item()),
        )
        return acc


@dataclass
class GpuDualAccum:
    massive: GpuAccum
    normal: GpuAccum

    @classmethod
    def zeros(cls, device: torch.device | str) -> "GpuDualAccum":
        return cls(massive=GpuAccum.zeros(device), normal=GpuAccum.zeros(device))

    def add_batch(self, stats: dict[str, torch.Tensor]) -> None:
        self.massive.add(
            stats["n_massive"].sum(),
            stats["sum_impact_massive"].sum(),
            stats["sum_grad_massive"].sum(),
            stats["sum_red_massive"].sum(),
        )
        self.normal.add(
            stats["n_normal"].sum(),
            stats["sum_impact_normal"].sum(),
            stats["sum_grad_normal"].sum(),
            stats["sum_red_normal"].sum(),
        )

    def to_cpu(self) -> DualAccum:
        out = DualAccum()
        out.massive = self.massive.to_cpu()
        out.normal = self.normal.to_cpu()
        return out


def _class_masks(
    values: torch.Tensor,
    c_pool: torch.Tensor,
    c_psm: torch.Tensor,
    *,
    skip_first_token: bool,
) -> ClassMasks:
    if values.ndim != 2:
        raise ValueError(f"values must be (T, C), got {tuple(values.shape)}.")
    if c_pool.shape != (values.shape[1],) or c_psm.shape != (values.shape[1],):
        raise ValueError(
            "clip vectors must be (C,) matching values; "
            f"got values={tuple(values.shape)} pool={tuple(c_pool.shape)} "
            f"psm={tuple(c_psm.shape)}."
        )
    if skip_first_token and int(values.shape[0]) < 2:
        raise ValueError("skip_first_token needs at least two token rows.")
    pool = c_pool.detach().to(device=values.device, dtype=values.dtype).view(1, -1)
    psm = c_psm.detach().to(device=values.device, dtype=values.dtype).view(1, -1)
    eligible = torch.ones_like(values, dtype=torch.bool)
    if skip_first_token:
        eligible[0] = False
    over_pool = values > pool
    massive = eligible & over_pool & (values > psm)
    normal = eligible & over_pool & (values <= psm)
    return ClassMasks(massive=massive, normal=normal)


def _batch_impact(
    activation: torch.Tensor,
    sensitivity: torch.Tensor,
    c_pool: torch.Tensor,
    c_psm: torch.Tensor,
    *,
    skip_first_token: bool,
) -> dict[str, torch.Tensor]:
    """First-order clip impact on ``(B, T, C)`` maps. Stays on the input device."""
    if activation.ndim != 3 or sensitivity.ndim != 3:
        raise ValueError(
            "activation/sensitivity must be (B, T, C), got "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    if activation.shape != sensitivity.shape:
        raise ValueError(
            "activation/sensitivity shape mismatch: "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    values = activation.detach().abs().to(dtype=torch.float32)
    grad = sensitivity.detach().to(device=values.device, dtype=torch.float32).abs()
    channels = int(values.shape[2])
    if tuple(c_pool.shape) != (channels,) or tuple(c_psm.shape) != (channels,):
        raise ValueError(
            "clip vectors must be (C,); "
            f"got C={channels} pool={tuple(c_pool.shape)} psm={tuple(c_psm.shape)}."
        )
    if skip_first_token and int(values.shape[1]) < 2:
        raise ValueError("skip_first_token needs at least two token rows.")
    pool = c_pool.detach().to(device=values.device, dtype=torch.float32).view(1, 1, -1)
    psm = c_psm.detach().to(device=values.device, dtype=torch.float32).view(1, 1, -1)
    eligible = torch.ones(
        values.shape[0], values.shape[1], 1, dtype=torch.bool, device=values.device
    )
    if skip_first_token:
        eligible[:, 0] = False
    over_pool = values > pool
    massive = eligible & over_pool & (values > psm)
    normal = eligible & over_pool & (values <= psm)
    red_m = (values - psm).clamp_min(0.0)
    red_n = (values - pool).clamp_min(0.0)
    m = massive.to(dtype=torch.float32)
    n = normal.to(dtype=torch.float32)
    return {
        "n_massive": m.sum(dim=(1, 2)),
        "n_normal": n.sum(dim=(1, 2)),
        "sum_impact_massive": (grad * red_m * m).sum(dim=(1, 2)),
        "sum_impact_normal": (grad * red_n * n).sum(dim=(1, 2)),
        "sum_grad_massive": (grad * m).sum(dim=(1, 2)),
        "sum_grad_normal": (grad * n).sum(dim=(1, 2)),
        "sum_red_massive": (red_m * m).sum(dim=(1, 2)),
        "sum_red_normal": (red_n * n).sum(dim=(1, 2)),
    }


def _site_impact(
    activation: torch.Tensor,
    sensitivity: torch.Tensor,
    c_pool: torch.Tensor,
    c_psm: torch.Tensor,
    *,
    skip_first_token: bool,
) -> SiteImpact:
    if activation.ndim != 2 or sensitivity.ndim != 2:
        raise ValueError(
            "activation/sensitivity must be (T, C), got "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    if activation.shape != sensitivity.shape:
        raise ValueError(
            "activation/sensitivity shape mismatch: "
            f"{tuple(activation.shape)} vs {tuple(sensitivity.shape)}."
        )
    stats = _batch_impact(
        activation.unsqueeze(0),
        sensitivity.unsqueeze(0),
        c_pool,
        c_psm,
        skip_first_token=skip_first_token,
    )

    def _take(name: str) -> float:
        return float(stats[name][0].item())

    return SiteImpact(
        n_massive=int(stats["n_massive"][0].item()),
        n_normal=int(stats["n_normal"][0].item()),
        sum_impact_massive=_take("sum_impact_massive"),
        sum_impact_normal=_take("sum_impact_normal"),
        sum_grad_massive=_take("sum_grad_massive"),
        sum_grad_normal=_take("sum_grad_normal"),
        sum_red_massive=_take("sum_red_massive"),
        sum_red_normal=_take("sum_red_normal"),
    )


def _mean_or_nan(total: float, n: int) -> float:
    if n == 0:
        return float("nan")
    return float(total) / float(n)


def _site_row(
    site: SiteImpact,
    *,
    sample: int,
    noise: int,
    step: int,
    layer: str,
) -> SiteRow:
    return SiteRow(
        sample=int(sample),
        noise=int(noise),
        step=int(step),
        layer=layer,
        n_massive=site.n_massive,
        n_normal=site.n_normal,
        mean_impact_massive=_mean_or_nan(site.sum_impact_massive, site.n_massive),
        mean_impact_normal=_mean_or_nan(site.sum_impact_normal, site.n_normal),
        mean_grad_massive=_mean_or_nan(site.sum_grad_massive, site.n_massive),
        mean_grad_normal=_mean_or_nan(site.sum_grad_normal, site.n_normal),
        mean_red_massive=_mean_or_nan(site.sum_red_massive, site.n_massive),
        mean_red_normal=_mean_or_nan(site.sum_red_normal, site.n_normal),
    )


def _clip_gap_stats(tables: ClipTables) -> dict[str, float]:
    n = 0
    ge_parts: list[torch.Tensor] = []
    ratio_parts: list[torch.Tensor] = []
    tiny = 1e-30
    for name, pool in tables.pool.items():
        psm = tables.psm[name]
        if pool.shape != psm.shape:
            raise RuntimeError(
                f"{name} pool/psm shape mismatch: {tuple(pool.shape)} vs "
                f"{tuple(psm.shape)}."
            )
        n += int(pool.numel())
        ge_parts.append((psm >= pool).to(dtype=torch.float64).sum())
        ratio = torch.where(
            pool > 0,
            psm / pool.clamp_min(tiny),
            pool.new_full(pool.shape, float("nan")),
        )
        ratio_parts.append(ratio.reshape(-1))
    if n == 0 or not ge_parts:
        nan = float("nan")
        return {
            "n_channels": 0.0,
            "frac_psm_ge_pool": nan,
            "median_psm_over_pool": nan,
        }
    frac = float(torch.stack(ge_parts).sum().item() / n)
    all_ratio = torch.cat(ratio_parts)
    finite = all_ratio[torch.isfinite(all_ratio)]
    median_ratio = (
        float(finite.median().item()) if int(finite.numel()) else float("nan")
    )
    return {
        "n_channels": float(n),
        "frac_psm_ge_pool": frac,
        "median_psm_over_pool": median_ratio,
    }


def _widths(targets: list[tuple[str, torch.nn.Module]]) -> dict[str, int]:
    return {name: int(module.weight.shape[1]) for name, module in targets}


def _fit_clip_tables(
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
) -> ClipTables:
    if len(batches) != len(sample_indices):
        raise ValueError("batches and sample_indices must have the same length.")
    engine = adapter.engine
    if engine is None:
        raise RuntimeError("Adapter has no engine.")
    model = engine.entry.model
    widths = _widths(targets)
    pool_welford: dict[tuple[str, int], _GpuWelford] = {}
    pool_rest: dict[tuple[str, int], torch.Tensor] = {}
    psm_clip: dict[tuple[str, int], torch.Tensor] = {}
    current_step: list[int | None] = [None]
    captures: dict[str, list[tuple[int, torch.Tensor]]] = {
        name: [] for name, _ in targets
    }

    def make_hook(name: str):
        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            captures[name].append((int(current_step[0]), inputs[0].detach()))

        return hook

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    try:
        with adapter.fisher_forward_context(
            lambda step: current_step.__setitem__(0, int(step))
        ):
            for noise_index in range(noise_ensemble_k):
                print(
                    f"[fit clip {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples={sample_indices[0]}..{sample_indices[-1]}",
                    flush=True,
                )
                for values in captures.values():
                    values.clear()
                current_step[0] = None
                _ = adapter.forward_differentiable(
                    batches,
                    sample_indices=sample_indices,
                    noise_index=noise_index,
                )
                missing = [name for name, _ in targets if not captures[name]]
                if missing:
                    raise RuntimeError(f"No fit activations captured for: {missing[:5]}")
                batch_size = len(batches)
                for name, _module in targets:
                    width = widths[name]
                    for step, x in captures[name]:
                        abs_btc = _as_btc(
                            x.detach(),
                            batch_size=batch_size,
                            n_tokens=expected_tokens,
                            width=width,
                        ).abs()
                        key = (name, int(step))
                        tip, rest = _split_tip_rest_batch(
                            abs_btc, skip_first_token=skip_first_token
                        )
                        if key not in pool_welford:
                            pool_welford[key] = _GpuWelford()
                        pool_welford[key].update(tip)
                        if rest is not None:
                            if key in pool_rest:
                                torch.maximum(pool_rest[key], rest, out=pool_rest[key])
                            else:
                                pool_rest[key] = rest
                        for sample in range(int(abs_btc.shape[0])):
                            one = _clip_one_abs(
                                abs_btc[sample],
                                std_k=std_k,
                                skip_first_token=skip_first_token,
                            )
                            if key in psm_clip:
                                torch.maximum(psm_clip[key], one, out=psm_clip[key])
                            else:
                                psm_clip[key] = one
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
    return ClipTables(pool=pool_tables, psm=psm_tables)


def _collect_test_impact(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    sample_indices: list[int],
    tables: ClipTables,
    *,
    noise_ensemble_k: int,
    hutchinson_probes: int,
    action_timestep: str,
    expected_tokens: int,
    skip_first_token: bool,
) -> tuple[list[SiteRow], DualAccum, dict[int, DualAccum], dict[str, DualAccum]]:
    if len(batches) != len(sample_indices):
        raise ValueError("batches and sample_indices must have the same length.")
    engine = adapter.engine
    if engine is None:
        raise RuntimeError("Adapter has no engine.")
    model = engine.entry.model
    widths = _widths(targets)
    current_step: list[int | None] = [None]
    captures: dict[str, list[tuple[int, torch.Tensor]]] = {
        name: [] for name, _ in targets
    }

    def make_hook(name: str):
        def hook(_module, inputs):
            if current_step[0] is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            x = inputs[0]
            if not (x.requires_grad or x.grad_fn is not None):
                raise RuntimeError(f"{name} input is not on the autograd graph.")
            x.retain_grad()
            captures[name].append((int(current_step[0]), x))

        return hook

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    device = next(model.parameters()).device
    total_gpu = GpuDualAccum.zeros(device)
    by_step_gpu: dict[int, GpuDualAccum] = {}
    by_layer_gpu: dict[str, GpuDualAccum] = {}
    meta_sample: list[int] = []
    meta_noise: list[int] = []
    meta_step: list[int] = []
    meta_layer: list[str] = []
    gpu_fields: dict[str, list[torch.Tensor]] = {
        "n_massive": [],
        "n_normal": [],
        "sum_impact_massive": [],
        "sum_impact_normal": [],
        "sum_grad_massive": [],
        "sum_grad_normal": [],
        "sum_red_massive": [],
        "sum_red_normal": [],
    }
    try:
        with adapter.fisher_forward_context(
            lambda step: current_step.__setitem__(0, int(step))
        ):
            for noise_index in range(noise_ensemble_k):
                print(
                    f"[test grad {noise_index + 1}/{noise_ensemble_k}] "
                    f"samples={sample_indices[0]}..{sample_indices[-1]}",
                    flush=True,
                )
                for values in captures.values():
                    values.clear()
                model.zero_grad(set_to_none=True)
                current_step[0] = None
                actions = adapter.forward_differentiable(
                    batches,
                    sample_indices=sample_indices,
                    noise_index=noise_index,
                )
                missing = [name for name, _ in targets if not captures[name]]
                if missing:
                    raise RuntimeError(f"No test activations captured for: {missing[:5]}")
                batch_size = int(actions.shape[0])
                if batch_size != len(batches):
                    raise RuntimeError(
                        f"action batch {batch_size} != n_samples {len(batches)}."
                    )
                jac_sq: dict[tuple[str, int], torch.Tensor] = {}
                acts: dict[tuple[str, int], torch.Tensor] = {}
                for name, _module in targets:
                    width = widths[name]
                    for step, x in captures[name]:
                        key = (name, step)
                        flat = _as_btc(
                            x.detach().float(),
                            batch_size=batch_size,
                            n_tokens=expected_tokens,
                            width=width,
                        )
                        acts[key] = flat
                        jac_sq[key] = torch.zeros(
                            (batch_size, expected_tokens, width),
                            dtype=torch.float32,
                            device=x.device,
                        )
                selected_actions = select_fisher_actions(
                    actions,
                    timestep=action_timestep,
                    action_dim=resolve_fisher_action_dim(adapter),
                )
                actions_flat = selected_actions.reshape(batch_size, -1)
                n_action_dims = int(actions_flat.shape[1])
                for probe in range(hutchinson_probes):
                    for layer_captures in captures.values():
                        for _step, x in layer_captures:
                            if x.grad is not None:
                                x.grad.zero_()
                    model.zero_grad(set_to_none=True)
                    signs = torch.randint(
                        0,
                        2,
                        (batch_size, n_action_dims),
                        device=actions.device,
                        dtype=torch.int64,
                    ).to(actions.dtype)
                    signs.mul_(2).sub_(1)
                    actions_flat.backward(
                        signs,
                        retain_graph=(probe < hutchinson_probes - 1),
                    )
                    scale = 1.0 / float(hutchinson_probes)
                    for name, _module in targets:
                        width = widths[name]
                        for step, x in captures[name]:
                            if x.grad is None:
                                raise RuntimeError(
                                    f"No action gradient for {name} at step {step}."
                                )
                            grad = _as_btc(
                                x.grad.detach().float(),
                                batch_size=batch_size,
                                n_tokens=expected_tokens,
                                width=width,
                            )
                            jac_sq[(name, step)].add_(grad.square(), alpha=scale)
                    print(
                        f"  probe {probe + 1}/{hutchinson_probes}",
                        flush=True,
                    )
                n_sites = 0
                for (name, step), act in acts.items():
                    if name not in tables.pool or name not in tables.psm:
                        raise RuntimeError(f"Missing clip table for {name}.")
                    pool_table = tables.pool[name]
                    psm_table = tables.psm[name]
                    if step < 0 or step >= int(pool_table.shape[0]):
                        raise RuntimeError(
                            f"{name} step={step} outside clip table "
                            f"{tuple(pool_table.shape)}."
                        )
                    sens = jac_sq[(name, step)].clamp_min(0).sqrt()
                    stats = _batch_impact(
                        act,
                        sens,
                        pool_table[step],
                        psm_table[step],
                        skip_first_token=skip_first_token,
                    )
                    by_layer_gpu.setdefault(name, GpuDualAccum.zeros(device))
                    by_step_gpu.setdefault(int(step), GpuDualAccum.zeros(device))
                    total_gpu.add_batch(stats)
                    by_layer_gpu[name].add_batch(stats)
                    by_step_gpu[int(step)].add_batch(stats)
                    bsz = int(stats["n_massive"].shape[0])
                    meta_sample.extend(sample_indices)
                    meta_noise.extend([noise_index] * bsz)
                    meta_step.extend([int(step)] * bsz)
                    meta_layer.extend([name] * bsz)
                    for field_name, parts in gpu_fields.items():
                        parts.append(stats[field_name].detach())
                    n_sites += bsz
                print(f"  recorded {n_sites} layer-step-sample sites", flush=True)
                del jac_sq, acts
    finally:
        for handle in handles:
            handle.remove()
    if not meta_sample:
        raise RuntimeError("No test sites were recorded.")
    cpu_fields = {
        name: torch.cat(parts).cpu() for name, parts in gpu_fields.items()
    }
    rows: list[SiteRow] = []
    for index in range(len(meta_sample)):
        n_m = int(cpu_fields["n_massive"][index].item())
        n_n = int(cpu_fields["n_normal"][index].item())
        rows.append(
            SiteRow(
                sample=meta_sample[index],
                noise=meta_noise[index],
                step=meta_step[index],
                layer=meta_layer[index],
                n_massive=n_m,
                n_normal=n_n,
                mean_impact_massive=_mean_or_nan(
                    float(cpu_fields["sum_impact_massive"][index].item()), n_m
                ),
                mean_impact_normal=_mean_or_nan(
                    float(cpu_fields["sum_impact_normal"][index].item()), n_n
                ),
                mean_grad_massive=_mean_or_nan(
                    float(cpu_fields["sum_grad_massive"][index].item()), n_m
                ),
                mean_grad_normal=_mean_or_nan(
                    float(cpu_fields["sum_grad_normal"][index].item()), n_n
                ),
                mean_red_massive=_mean_or_nan(
                    float(cpu_fields["sum_red_massive"][index].item()), n_m
                ),
                mean_red_normal=_mean_or_nan(
                    float(cpu_fields["sum_red_normal"][index].item()), n_n
                ),
            )
        )
    by_step = {step: acc.to_cpu() for step, acc in by_step_gpu.items()}
    by_layer = {name: acc.to_cpu() for name, acc in by_layer_gpu.items()}
    return rows, total_gpu.to_cpu(), by_step, by_layer


def _write_summary(
    path: Path,
    *,
    metadata: list[str],
    gap: dict[str, float],
    total: DualAccum,
    by_step: dict[int, DualAccum],
) -> None:
    row = total.as_row()
    lines = [
        *metadata,
        "",
        "Fit clip gap (per layer x step x channel):",
        f"  n={int(gap['n_channels'])}  "
        f"P(C_psm>=C_pool)={gap['frac_psm_ge_pool']:.4f}  "
        f"median C_psm/C_pool={gap['median_psm_over_pool']:.4f}",
        "",
        "Headline mean impact = sum g*(|x|-C) / count:",
        f"  massive n={int(row['n_massive'])}  "
        f"mean_impact={row['mean_impact_massive']:.6g}  "
        f"mean_g={row['mean_grad_massive']:.6g}  "
        f"mean_|x|-C={row['mean_red_massive']:.6g}",
        f"  normal  n={int(row['n_normal'])}  "
        f"mean_impact={row['mean_impact_normal']:.6g}  "
        f"mean_g={row['mean_grad_normal']:.6g}  "
        f"mean_|x|-C={row['mean_red_normal']:.6g}",
        f"  normal/massive mean_impact="
        f"{row['ratio_normal_over_massive']:.4f}",
        "",
        "Per denoise step:",
    ]
    for step in sorted(by_step):
        step_row = by_step[step].as_row()
        lines.append(
            f"  step={int(step):02d} n_m={int(step_row['n_massive'])} "
            f"n_n={int(step_row['n_normal'])} "
            f"impact_m={step_row['mean_impact_massive']:.4g} "
            f"impact_n={step_row['mean_impact_normal']:.4g} "
            f"n/m={step_row['ratio_normal_over_massive']:.3g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_site_csv(rows: list[SiteRow], path: Path) -> None:
    fieldnames = [
        "sample",
        "noise",
        "step",
        "layer",
        "n_massive",
        "n_normal",
        "mean_impact_massive",
        "mean_impact_normal",
        "mean_grad_massive",
        "mean_grad_normal",
        "mean_red_massive",
        "mean_red_normal",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample": row.sample,
                    "noise": row.noise,
                    "step": row.step,
                    "layer": row.layer,
                    "n_massive": row.n_massive,
                    "n_normal": row.n_normal,
                    "mean_impact_massive": row.mean_impact_massive,
                    "mean_impact_normal": row.mean_impact_normal,
                    "mean_grad_massive": row.mean_grad_massive,
                    "mean_grad_normal": row.mean_grad_normal,
                    "mean_red_massive": row.mean_red_massive,
                    "mean_red_normal": row.mean_red_normal,
                }
            )


def _write_group_csv(
    grouped: dict,
    path: Path,
    *,
    group: str,
) -> None:
    fieldnames = [group, *DualAccum().as_row().keys()]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(grouped, key=lambda item: (str(type(item)), str(item))):
            writer.writerow({group: key, **grouped[key].as_row()})


def _plot_mean_impact(total: DualAccum, path: Path, *, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row = total.as_row()
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    xs = np.arange(len(CLASS_NAMES))
    heights = [row["mean_impact_massive"], row["mean_impact_normal"]]
    colors = [CLASS_COLORS[name] for name in CLASS_NAMES]
    ax.bar(xs, heights, color=colors, width=0.62)
    ax.set_xticks(xs)
    ax.set_xticklabels([CLASS_LABELS[name] for name in CLASS_NAMES])
    ax.set_ylabel("mean g · (|x| − C)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_by_step(by_step: dict[int, DualAccum], path: Path, *, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.asarray(sorted(by_step), dtype=np.int64)
    fig, ax = plt.subplots(figsize=(9.2, 4.6), constrained_layout=True)
    for name in CLASS_NAMES:
        key = f"mean_impact_{name}"
        ys = [by_step[int(step)].as_row()[key] for step in steps]
        ax.plot(
            steps,
            ys,
            color=CLASS_COLORS[name],
            linewidth=1.8,
            marker="o",
            label=CLASS_LABELS[name],
        )
    ax.set_xlabel("denoise step")
    ax.set_ylabel("mean g · (|x| − C)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument(
        "--fit-count",
        type=int,
        default=None,
        help="Samples used to fit C_pool/C_psm. Default: num-samples // 2.",
    )
    parser.add_argument("--noise-ensemble-k", type=int, default=4)
    parser.add_argument("--hutchinson-probes", type=int, default=8)
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument(
        "--action-timestep",
        default="all",
        help="Executed action indices used by the Jacobian: 'all' or e.g. '0,1,2'.",
    )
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
    fit_count = _resolve_fit_count(args.num_samples, args.fit_count)
    if args.noise_ensemble_k < 1:
        raise ValueError("noise-ensemble-k must be positive.")
    if args.hutchinson_probes < 1:
        raise ValueError("hutchinson-probes must be positive.")
    if float(args.outlier_std_k) <= 0.0:
        raise ValueError("outlier-std-k must be > 0.")
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    test_count = args.num_samples - fit_count
    adapter = _adapter_from_args(
        args, max_batch_size=max(fit_count, test_count)
    )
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
        f"noises={args.noise_ensemble_k} probes={args.hutchinson_probes}",
        flush=True,
    )
    tables = _fit_clip_tables(
        adapter,
        targets,
        fit_batches,
        fit_indices,
        noise_ensemble_k=args.noise_ensemble_k,
        num_steps=runtime.num_steps,
        expected_tokens=runtime.n_tokens,
        std_k=args.outlier_std_k,
        skip_first_token=skip_first_token,
    )
    gap = _clip_gap_stats(tables)
    print(
        f"clip tables ready: P(C_psm>=C_pool)={gap['frac_psm_ge_pool']:.4f} "
        f"median ratio={gap['median_psm_over_pool']:.4f}",
        flush=True,
    )
    rows, total, by_step, by_layer = _collect_test_impact(
        adapter,
        targets,
        test_batches,
        test_indices,
        tables,
        noise_ensemble_k=args.noise_ensemble_k,
        hutchinson_probes=args.hutchinson_probes,
        action_timestep=args.action_timestep,
        expected_tokens=runtime.n_tokens,
        skip_first_token=skip_first_token,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    headline = total.as_row()
    summary_path = args.output_dir / "summary.txt"
    _write_summary(
        summary_path,
        metadata=[
            f"model={args.model}",
            f"fit_samples={fit_count} test_samples={args.num_samples - fit_count}",
            f"noises={args.noise_ensemble_k} hutchinson_probes={args.hutchinson_probes}",
            f"layers={len(targets)} sites={len(rows)}",
            "g=sqrt(sum_action_dims (d action / d activation)^2)",
            "massive impact = g * (|x| - C_psm) on |x|>max(C_pool, C_psm)",
            "normal  impact = g * (|x| - C_pool) on C_pool < |x| <= C_psm",
            "mean = sum over elements / count",
        ],
        gap=gap,
        total=total,
        by_step=by_step,
    )
    _write_site_csv(rows, args.output_dir / "sites.csv")
    _write_group_csv(by_step, args.output_dir / "by_step.csv", group="step")
    _write_group_csv(by_layer, args.output_dir / "by_layer.csv", group="layer")
    _plot_mean_impact(
        total,
        args.output_dir / "mean_impact.png",
        title=f"{args.model}: mean first-order clip impact",
    )
    _plot_by_step(
        by_step,
        args.output_dir / "mean_impact_by_step.png",
        title=f"{args.model}: mean impact by denoise step",
    )
    print(
        f"massive n={int(headline['n_massive'])} "
        f"mean={headline['mean_impact_massive']:.6g} | "
        f"normal n={int(headline['n_normal'])} "
        f"mean={headline['mean_impact_normal']:.6g} | "
        f"n/m={headline['ratio_normal_over_massive']:.4f}",
        flush=True,
    )
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
