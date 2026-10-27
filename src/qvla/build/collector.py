"""Activation capture for calibration.

The builder needs three statistics per target layer:

1. **Per-channel mean activation covariance** ``X.T @ X / N`` — fed into the
   svd-Hadamard rotation fit.
2. **Hessian** ``X.T @ X`` — the same matrix unnormalized, fed into GPTQ.
3. **Per-step activation amax** — for DiT ``per_step`` / ``static`` modes.

:class:`RotatedActivationCollector` owns forward pre-hooks on each target
layer. Each hook applies ``transform.apply(x)`` (the full pipeline including
optional clip) then streams ``XᵀX`` / amax per :class:`AmaxCollectPlan`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from qvla.core.clip import (
    channel_outlier_bulk_kappa_amax,
    lower_median_is_below,
    scheduled_outlier_std_k,
    select_clip_by_output_energy,
    select_outlier_channels,
    std_k_schedule_bounds,
)
from qvla.core.quantize import (
    channel_percentile_amax,
    token_percentile_amax,
)

if TYPE_CHECKING:
    from qvla.core.pipeline import Transform

logger = logging.getLogger(__name__)


@dataclass
class _TipStreamStats:
    """Online tip |x| stats: per-channel Welford + amax, and flat (layer-global)."""

    n: int = 0
    mean: torch.Tensor | None = None
    m2: torch.Tensor | None = None
    amax: torch.Tensor | None = None
    flat_n: int = 0
    flat_mean: float = 0.0
    flat_m2: float = 0.0

    def update(self, tip: torch.Tensor) -> None:
        tip32 = tip.detach().to(dtype=torch.float32)
        t = int(tip32.shape[0])
        if t < 1:
            raise RuntimeError("adaptive tip chunk is empty.")
        b_mean = tip32.mean(dim=0)
        b_m2 = (tip32 - b_mean).square().sum(dim=0)
        b_amax = tip32.amax(dim=0)
        if self.n == 0:
            self.mean = b_mean
            self.m2 = b_m2
            self.amax = b_amax
            self.n = t
        else:
            assert self.mean is not None and self.m2 is not None and self.amax is not None
            delta = b_mean - self.mean
            new_n = self.n + t
            self.mean = self.mean + delta * (t / new_n)
            self.m2 = self.m2 + b_m2 + delta.square() * (self.n * t / new_n)
            torch.maximum(self.amax, b_amax, out=self.amax)
            self.n = new_n
        flat = tip32.reshape(-1)
        bf_n = int(flat.numel())
        bf_mean = float(flat.mean().item())
        bf_m2 = float((flat - bf_mean).square().sum().item())
        if self.flat_n == 0:
            self.flat_n = bf_n
            self.flat_mean = bf_mean
            self.flat_m2 = bf_m2
        else:
            delta_f = bf_mean - self.flat_mean
            new_fn = self.flat_n + bf_n
            self.flat_mean = self.flat_mean + delta_f * (bf_n / new_fn)
            self.flat_m2 = (
                self.flat_m2
                + bf_m2
                + (delta_f * delta_f) * (self.flat_n * bf_n / new_fn)
            )
            self.flat_n = new_fn


def _update_static_token_amax(buf: torch.Tensor, row_amax: torch.Tensor) -> torch.Tensor:
    """Streaming max for ``static_token_amax``, growing along the token axis."""
    n = int(row_amax.shape[0])
    if buf.numel() == 0:
        return row_amax.clone()
    if n > buf.numel():
        buf = torch.cat(
            [buf, torch.zeros(n - buf.numel(), device=buf.device, dtype=buf.dtype)]
        )
    torch.maximum(buf[:n], row_amax, out=buf[:n])
    return buf


def _update_per_step_token_amax(
    table: torch.Tensor, step: int, row_amax: torch.Tensor
) -> torch.Tensor:
    """Streaming max for ``per_step_token_amax``, growing along the token axis."""
    n = int(row_amax.shape[0])
    if table.shape[1] < n:
        pad = torch.zeros(
            table.shape[0],
            n - table.shape[1],
            device=table.device,
            dtype=table.dtype,
        )
        table = torch.cat([table, pad], dim=1)
    torch.maximum(table[step, :n], row_amax, out=table[step, :n])
    return table


@dataclass(frozen=True)
class AmaxCollectPlan:
    """Complete specification of what a calibration pass must collect.

    Each flag controls one data stream:

    * ``collect_hessian`` — allocate and accumulate the K×K ``XᵀX`` matrix
      (needed for GPTQ weight quantisation in the final pass, not needed
      for pipeline-build passes that only fit clip/smooth/perm).
    * ``collect_cross_*`` / ``collect_inner_*`` — per-channel or per-token
      activation magnitude statistics for offline act-scale tables.
    * ``collect_adaptive_inner_channel`` — adaptive tip-clip amax.
      ``outlier_std_k>0`` streams Welford per denoise step (or one prefix
      stream), then fits mean+k·std. Selective channels keeps hard amax
      on unselected channels. ``outlier_per_sample_max`` fits each forward
      then max-reduces; selective channels is optional on that path.
      ``outlier_kappa>0`` buffers tip |x| for κ×P_β.
    """

    collect_hessian: bool = True
    collect_cross_channel: bool = False
    collect_cross_token: bool = False
    collect_inner_channel: bool = False
    collect_inner_token: bool = False
    collect_adaptive_inner_channel: bool = False
    inner_percentile: float = 99.9
    outlier_kappa: float = 0.0
    outlier_bulk_percentile: float = 95.0
    outlier_std_k: float = 0.0
    outlier_std_k_down: float = 0.0
    outlier_std_k_up: float = 0.0
    outlier_selective_channels: bool = False
    # Used only when ``outlier_selective_channels`` is True.
    # ``mad`` or ``mean_std``. Unknown values raise in the selector.
    outlier_channel_select: str = "mad"
    outlier_global: bool = False
    # DiT denoise: treat sequence position 0 as rest (GR00T state token).
    outlier_skip_first_token: bool = False
    # False concatenates tip tokens then fits; True fits each forward then
    # max-reduces (DiT). LLM True is not implemented.
    outlier_per_sample_max: bool = False
    # ``>0``: DiT per-step mean+k·std is kept only while greedy predicted
    # linear-output energy stays within this fraction of the layer energy.
    # ``0`` uses the existing mean+k·std fit. No fallback between the two.
    outlier_output_budget: float = 0.0
    # When true, the output-budget weight column energy is replaced by
    # per-step action sensitivity. The table must already be present.
    outlier_action_sensitivity: bool = False
    # ``0`` disables it. ``>0`` (e.g. 0.05) keeps mean+k·std only on channels
    # whose lower median satisfies median(|x|)/amax(|x|) < ratio. Others keep
    # hard amax. LLM image tokens only. No fallback to another selector.
    outlier_median_amax_ratio: float = 0.0

    @property
    def collect_cross(self) -> bool:
        return self.collect_cross_channel or self.collect_cross_token

    @property
    def collect_inner(self) -> bool:
        return (
            self.collect_inner_channel
            or self.collect_inner_token
            or self.collect_adaptive_inner_channel
        )


@dataclass
class LayerStats:
    """Streaming statistics for one linear layer."""

    in_features: int

    # X.T @ X accumulated; divided by ``n_tokens`` on demand.
    xtx: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    n_tokens: float = 0

    # Per-step amax over channels. Only populated when ``num_steps > 1``.
    # Shape: (num_steps, in_features). Updated with `max` in-place.
    per_step_cross_channel_amax: torch.Tensor | None = None
    # Static (cross-step) amax — always populated, used for rotation / perm fit.
    static_cross_channel_amax: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    # Static per-token amax — shape (num_tokens,), max over channels per position.
    static_cross_token_amax: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    # Per-step per-token amax. Only populated when ``num_steps > 1``.
    # Shape: (num_steps, num_tokens). Updated with `max` in-place.
    per_step_cross_token_amax: torch.Tensor | None = None
    # Fixed-percentile inner: per-forward percentile then streaming max.
    # Adaptive: buffer all |x| chunks, one global adaptive amax on read.
    inner_percentile: float = 99.9
    static_inner_channel_amax: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    static_inner_token_amax: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    per_step_inner_channel_amax: torch.Tensor | None = None
    per_step_inner_token_amax: torch.Tensor | None = None
    # Which denoise steps actually ran this layer (integer step index).
    # Prefix forwards (step=None) copy amax into every row but do not
    # set these bits, so missing step_callback cannot look like full coverage.
    # Shape: (num_steps,) bool. Only allocated with per-step cross buffers.
    per_step_seen: torch.Tensor | None = None
    amax_plan: AmaxCollectPlan = field(default_factory=AmaxCollectPlan)
    # Adaptive tip-clip. ``outlier_std_k>0``: LLM streams Welford tip stats.
    # DiT selective + ``num_steps>1``: per-forward clip, max over forwards.
    # ``outlier_kappa>0``: buffer tip |x| chunks for percentile clip.
    # Denoise-loop layers with ``num_steps>1`` use the ``*_by_step`` fields.
    _adaptive_tip_stream: _TipStreamStats = field(default_factory=_TipStreamStats)
    _adaptive_tip_chunks: list[torch.Tensor] = field(default_factory=list)
    _adaptive_rest_amax: torch.Tensor | None = None
    _adaptive_tip_stream_by_step: list[_TipStreamStats] = field(default_factory=list)
    _adaptive_tip_chunks_by_step: list[list[torch.Tensor]] = field(default_factory=list)
    _adaptive_rest_amax_by_step: list[torch.Tensor | None] = field(default_factory=list)
    _per_step_clip_seen: torch.Tensor | None = None
    _adaptive_channel_finalized: bool = False
    _collect_hessian: bool = field(default=True, repr=False)
    _adaptive_token_keep: torch.Tensor | None = field(default=None, repr=False)
    _adaptive_token_rest: torch.Tensor | None = field(default=None, repr=False)
    # Output-budget clip: column energy, frozen mean+k·std candidates, and
    # the second-pass sum of (|x|-tau)_+^2. Empty unless that pass is armed.
    _weight_col_energy: torch.Tensor | None = field(default=None, repr=False)
    _action_sensitivity_by_step: torch.Tensor | None = field(
        default=None, repr=False
    )
    _output_budget_tail: bool = False
    _budget_candidate_by_step: list[torch.Tensor] = field(default_factory=list)
    _tail_sq_by_step: list[torch.Tensor] = field(default_factory=list)
    _tail_count_by_step: list[int] = field(default_factory=list)
    _median_ratio_phase: bool = False
    _median_ratio_threshold: torch.Tensor | None = field(default=None, repr=False)
    _median_ratio_below: torch.Tensor | None = field(default=None, repr=False)
    _median_ratio_seen: int = 0
    _median_ratio_selected: torch.Tensor | None = field(default=None, repr=False)

    def init(
        self,
        in_features: int,
        num_steps: int,
        device,
        *,
        amax_plan: AmaxCollectPlan,
    ) -> None:
        """Allocate buffers based on ``amax_plan``."""
        if amax_plan.collect_inner:
            if (
                not amax_plan.collect_adaptive_inner_channel
                and not (0.0 < float(amax_plan.inner_percentile) <= 100.0)
            ):
                raise ValueError(
                    f"inner_percentile must be in (0, 100], got {amax_plan.inner_percentile}."
                )
            self.inner_percentile = float(amax_plan.inner_percentile)
        self.in_features = in_features
        self.amax_plan = amax_plan

        self._collect_hessian = bool(amax_plan.collect_hessian)
        if self._collect_hessian:
            self.xtx = torch.zeros(
                in_features, in_features, device=device, dtype=torch.float32
            )
        else:
            self.xtx = torch.zeros(0, device=device, dtype=torch.float32)
        self.n_tokens = 0

        self.static_cross_channel_amax = torch.zeros(0, device=device, dtype=torch.float32)
        self.static_cross_token_amax = torch.zeros(0, device=device, dtype=torch.float32)
        self.static_inner_channel_amax = torch.zeros(0, device=device, dtype=torch.float32)
        self.static_inner_token_amax = torch.zeros(0, device=device, dtype=torch.float32)
        self.per_step_cross_channel_amax = None
        self.per_step_cross_token_amax = None
        self.per_step_inner_channel_amax = None
        self.per_step_inner_token_amax = None
        self.per_step_seen = None
        self._adaptive_tip_stream = _TipStreamStats()
        self._adaptive_tip_chunks = []
        self._adaptive_rest_amax = None
        self._adaptive_tip_stream_by_step = []
        self._adaptive_tip_chunks_by_step = []
        self._adaptive_rest_amax_by_step = []
        self._per_step_clip_seen = None
        self._adaptive_channel_finalized = False
        self._adaptive_token_keep = None
        self._adaptive_token_rest = None
        self._weight_col_energy = None
        self._action_sensitivity_by_step = None
        self._output_budget_tail = False
        self._budget_candidate_by_step = []
        self._tail_sq_by_step = []
        self._tail_count_by_step = []
        self._median_ratio_phase = False
        self._median_ratio_threshold = None
        self._median_ratio_below = None
        self._median_ratio_seen = 0
        self._median_ratio_selected = None

        if amax_plan.collect_cross_channel:
            self.static_cross_channel_amax = torch.zeros(
                in_features, device=device, dtype=torch.float32
            )
            if num_steps > 1:
                self.per_step_cross_channel_amax = torch.zeros(
                    num_steps, in_features, device=device, dtype=torch.float32
                )
                self.per_step_seen = torch.zeros(
                    num_steps, device=device, dtype=torch.bool
                )
        if amax_plan.collect_cross_token:
            self.static_cross_token_amax = torch.zeros(0, device=device, dtype=torch.float32)
            if num_steps > 1:
                self.per_step_cross_token_amax = torch.zeros(
                    num_steps, 0, device=device, dtype=torch.float32
                )
                if self.per_step_seen is None:
                    self.per_step_seen = torch.zeros(
                        num_steps, device=device, dtype=torch.bool
                    )
        if amax_plan.collect_inner_channel or amax_plan.collect_adaptive_inner_channel:
            self.static_inner_channel_amax = torch.zeros(
                in_features, device=device, dtype=torch.float32
            )
            if amax_plan.collect_adaptive_inner_channel and num_steps > 1:
                self._adaptive_tip_stream_by_step = [
                    _TipStreamStats() for _ in range(num_steps)
                ]
                self._adaptive_tip_chunks_by_step = [[] for _ in range(num_steps)]
                self._adaptive_rest_amax_by_step = [None] * num_steps
            elif num_steps > 1:
                self.per_step_inner_channel_amax = torch.zeros(
                    num_steps, in_features, device=device, dtype=torch.float32
                )
        if amax_plan.collect_inner_token:
            self.static_inner_token_amax = torch.zeros(0, device=device, dtype=torch.float32)
            if num_steps > 1:
                self.per_step_inner_token_amax = torch.zeros(
                    num_steps, 0, device=device, dtype=torch.float32
                )

    def update(self, x: torch.Tensor, *, step: int | None, xtx_weight: float = 1.0) -> None:
        """Accumulate ``xtx`` and any requested cross/inner amax tables."""
        if self._output_budget_tail:
            self._accumulate_output_budget_tail(x, step=step)
            return
        if self._median_ratio_phase:
            self._accumulate_median_amax_ratio(x, step=step)
            return
        flat = x.reshape(-1, self.in_features).detach()
        if flat.shape[0] == 0:
            return
        if self._collect_hessian:
            if xtx_weight > 0:
                flat32 = flat.to(dtype=torch.float32)
                gram = (flat32.T @ flat32).to(device=self.xtx.device, dtype=self.xtx.dtype)
                self.xtx.add_(gram, alpha=xtx_weight)
                self.n_tokens += xtx_weight * flat.shape[0]
        else:
            self.n_tokens += flat.shape[0]
        if not (self.amax_plan.collect_cross or self.amax_plan.collect_inner):
            return
        abs_flat = flat.abs()
        if self.amax_plan.collect_cross:
            self._update_cross_amax(abs_flat, step=step)
        if self.amax_plan.collect_inner:
            self._update_inner_amax(abs_flat, step=step)

    def _update_cross_amax(self, abs_flat: torch.Tensor, *, step: int | None) -> None:
        """Streaming true max over forwards (feeds ``act_percentile_mode=cross``)."""
        plan = self.amax_plan
        stats_device = self.xtx.device
        amax_now = None
        row_amax = None
        if plan.collect_cross_channel:
            amax_now = abs_flat.amax(dim=0).to(device=stats_device, dtype=torch.float32)
            torch.maximum(
                self.static_cross_channel_amax, amax_now, out=self.static_cross_channel_amax
            )
        if plan.collect_cross_token:
            row_amax = abs_flat.amax(dim=1).to(device=stats_device, dtype=torch.float32)
            self.static_cross_token_amax = _update_static_token_amax(
                self.static_cross_token_amax, row_amax
            )
        if step is None:
            # Cached cross-attn K/V is reused at every denoise step, so write
            # the same amax into every row. p-mean of identical rows equals
            # the prefix absmax. Do not mark per_step_seen: that flag is only
            # for real denoise-step callbacks.
            if self.per_step_cross_channel_amax is not None:
                if amax_now is None:
                    raise RuntimeError(
                        "prefix forward has per-step channel amax but no amax_now."
                    )
                torch.maximum(
                    self.per_step_cross_channel_amax,
                    amax_now.unsqueeze(0),
                    out=self.per_step_cross_channel_amax,
                )
            return
        if self.per_step_cross_channel_amax is None and self.per_step_cross_token_amax is None:
            return
        num_steps = (
            self.per_step_cross_channel_amax.shape[0]
            if self.per_step_cross_channel_amax is not None
            else self.per_step_cross_token_amax.shape[0]
        )
        if step < 0 or step >= num_steps:
            raise IndexError(
                f"step={step} out of range for per-step cross amax (num_steps={num_steps})."
            )
        if self.per_step_cross_channel_amax is not None:
            assert amax_now is not None
            torch.maximum(
                self.per_step_cross_channel_amax[step],
                amax_now,
                out=self.per_step_cross_channel_amax[step],
            )
        if self.per_step_cross_token_amax is not None:
            assert row_amax is not None
            self.per_step_cross_token_amax = _update_per_step_token_amax(
                self.per_step_cross_token_amax, step, row_amax
            )
        if self.per_step_seen is None:
            raise RuntimeError(
                "per-step cross amax updated but per_step_seen was not allocated."
            )
        self.per_step_seen[step] = True

    def _update_inner_amax(self, abs_flat: torch.Tensor, *, step: int | None) -> None:
        """Fixed-percentile inner (per-forward then max), or buffer |x| for adaptive."""
        plan = self.amax_plan
        p = self.inner_percentile
        stats_device = self.xtx.device
        ch_q = None
        tok_q = None
        if plan.collect_adaptive_inner_channel:
            if self._adaptive_channel_finalized:
                raise RuntimeError(
                    "adaptive inner-channel amax already finalized; cannot add forwards."
                )
            if abs_flat.shape[-1] != self.in_features:
                raise ValueError(
                    f"adaptive abs chunk last dim {abs_flat.shape[-1]} != "
                    f"in_features={self.in_features}."
                )
            std_k = float(plan.outlier_std_k)
            kappa = float(plan.outlier_kappa)
            if std_k > 0.0 and kappa > 0.0:
                raise RuntimeError(
                    "adaptive collect: outlier_kappa and outlier_std_k both set."
                )
            if std_k > 0.0:
                tip_src = abs_flat.detach().to(
                    device=self.xtx.device, dtype=torch.float32
                )
                self._accumulate_adaptive_abs(tip_src, step=step, stream=True)
            else:
                abs16 = abs_flat.detach().to(
                    device=self.xtx.device, dtype=torch.float16
                ).clone()
                self._accumulate_adaptive_abs(abs16, step=step, stream=False)
            return
        if plan.collect_inner_channel:
            ch_q = channel_percentile_amax(abs_flat, p).to(
                device=stats_device, dtype=torch.float32
            )
            torch.maximum(
                self.static_inner_channel_amax, ch_q, out=self.static_inner_channel_amax
            )
        if plan.collect_inner_token:
            # One forward → batch=1; percentile over channels at each token position.
            tok_q = token_percentile_amax(abs_flat.unsqueeze(0), p).to(
                device=stats_device, dtype=torch.float32
            )
            self.static_inner_token_amax = _update_static_token_amax(
                self.static_inner_token_amax, tok_q
            )
        if self.per_step_inner_channel_amax is None and self.per_step_inner_token_amax is None:
            return
        if step is None:
            # Same prefix path as cross amax: encoder KV / LLM-scope forwards
            # have no denoise index. Static inner amax is already updated.
            return
        num_steps = (
            self.per_step_inner_channel_amax.shape[0]
            if self.per_step_inner_channel_amax is not None
            else self.per_step_inner_token_amax.shape[0]
        )
        if step < 0 or step >= num_steps:
            raise IndexError(
                f"step={step} out of range for per-step inner amax (num_steps={num_steps})."
            )
        if self.per_step_inner_channel_amax is not None:
            assert ch_q is not None
            torch.maximum(
                self.per_step_inner_channel_amax[step],
                ch_q,
                out=self.per_step_inner_channel_amax[step],
            )
        if self.per_step_inner_token_amax is not None:
            assert tok_q is not None
            self.per_step_inner_token_amax = _update_per_step_token_amax(
                self.per_step_inner_token_amax, step, tok_q
            )

    def _split_tip_rest(
        self, abs_act: torch.Tensor, *, step: int | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Split tip/rest. Rest amax is None when keep is unset or rest is empty.

        When ``_adaptive_token_rest`` is set, only those tokens floor ``a_j``;
        tokens in neither tip nor rest (lang pad under ``image``) are ignored.
        Otherwise rest is the complement of tip.
        """
        keep = self._adaptive_token_keep
        rest_mask = self._adaptive_token_rest
        if (
            keep is None
            and self.amax_plan.outlier_skip_first_token
            and step is not None
        ):
            n = int(abs_act.shape[0])
            if n < 2:
                raise RuntimeError(
                    "outlier_skip_first_token requires >= 2 tokens "
                    f"(state + action), got {n}."
                )
            keep = torch.ones(n, dtype=torch.bool, device=abs_act.device)
            keep[0] = False
            rest_mask = None
        if keep is None:
            return abs_act, None
        if keep.ndim != 1 or int(keep.numel()) != int(abs_act.shape[0]):
            raise ValueError(
                f"adaptive tip_keep length {int(keep.numel())} != "
                f"num_tokens={int(abs_act.shape[0])}."
            )
        keep_dev = keep.detach().to(device=abs_act.device, dtype=torch.bool)
        tip = abs_act[keep_dev]
        if tip.shape[0] == 0:
            raise RuntimeError(
                "adaptive tip_keep selected zero tokens for this forward."
            )
        if rest_mask is not None:
            if rest_mask.ndim != 1 or int(rest_mask.numel()) != int(abs_act.shape[0]):
                raise ValueError(
                    f"adaptive rest_keep length {int(rest_mask.numel())} != "
                    f"num_tokens={int(abs_act.shape[0])}."
                )
            rest_dev = rest_mask.detach().to(
                device=abs_act.device, dtype=torch.bool
            )
            if bool((keep_dev & rest_dev).any().item()):
                raise ValueError("adaptive tip and rest masks overlap.")
            rest = abs_act[rest_dev]
        else:
            rest = abs_act[~keep_dev]
        if rest.shape[0] == 0:
            return tip, None
        rest_amax = rest.amax(dim=0).to(device=self.xtx.device, dtype=torch.float32)
        return tip, rest_amax

    @staticmethod
    def _merge_rest_amax(
        current: torch.Tensor | None, rest: torch.Tensor | None
    ) -> torch.Tensor | None:
        if rest is None:
            return current
        if current is None:
            return rest
        torch.maximum(current, rest, out=current)
        return current

    def _dit_per_sample_clip(self) -> bool:
        """DiT per-sample-max: one mean+k·std fit per forward, then max."""
        return (
            bool(self.amax_plan.outlier_per_sample_max)
            and float(self.amax_plan.outlier_std_k) > 0.0
            and bool(self._adaptive_tip_stream_by_step)
        )

    def _clip_one_forward(
        self,
        tip: torch.Tensor,
        rest: torch.Tensor | None,
        *,
        std_k: float,
    ) -> torch.Tensor:
        stream = _TipStreamStats()
        stream.update(tip)
        return self._fit_adaptive_from_stream(stream, rest, std_k=std_k)

    def _reduce_step_clip(self, step: int, a: torch.Tensor) -> None:
        if self.per_step_inner_channel_amax is None:
            n_steps = len(self._adaptive_tip_stream_by_step)
            self.per_step_inner_channel_amax = torch.zeros(
                n_steps,
                self.in_features,
                device=self.xtx.device,
                dtype=torch.float32,
            )
            self._per_step_clip_seen = torch.zeros(
                n_steps, device=self.xtx.device, dtype=torch.bool
            )
        seen = self._per_step_clip_seen
        if seen is None:
            raise RuntimeError("per-step clip table allocated without a seen mask.")
        dst = self.per_step_inner_channel_amax[step]
        if bool(seen[step].item()):
            torch.maximum(dst, a, out=dst)
        else:
            dst.copy_(a)
            seen[step] = True

    def _accumulate_adaptive_abs(
        self, abs_act: torch.Tensor, *, step: int | None, stream: bool
    ) -> None:
        """Update tip/rest adaptive state for one forward.

        DiT per-sample-max: fit this forward and max-reduce.
        Otherwise ``stream=True`` (std_k) Welford-pools tip stats;
        ``stream=False`` (kappa) buffers tip |x| chunks.
        """
        tip, rest = self._split_tip_rest(abs_act, step=step)
        streams = self._adaptive_tip_stream_by_step
        buckets = self._adaptive_tip_chunks_by_step
        if self.amax_plan.outlier_per_sample_max:
            if not stream:
                raise RuntimeError(
                    "DiT per-sample clip requires outlier_std_k>0; "
                    "kappa tip buffers are not allowed."
                )
            n_steps = len(streams)
            if step < 0 or step >= n_steps:
                raise IndexError(
                    f"step={step} out of range for per-step clip "
                    f"(num_steps={n_steps})."
                )
            k_start, k_end = std_k_schedule_bounds(
                float(self.amax_plan.outlier_std_k),
                float(self.amax_plan.outlier_std_k_down),
                float(self.amax_plan.outlier_std_k_up),
            )
            self._reduce_step_clip(
                step,
                self._clip_one_forward(
                    tip,
                    rest,
                    std_k=scheduled_outlier_std_k(
                        k_start, k_end, step=step, num_steps=n_steps
                    ),
                ),
            )
            return
        if (streams or buckets) and step is not None:
            if self._adaptive_tip_stream.n > 0 or self._adaptive_tip_chunks:
                raise RuntimeError(
                    "adaptive clip mixed prefix (step=None) activations with "
                    f"denoise-step hit {step}; a layer must be prefix-only "
                    "or observed at every denoise step, not both."
                )
            n_steps = len(streams) if streams else len(buckets)
            if step < 0 or step >= n_steps:
                raise IndexError(
                    f"step={step} out of range for per-step clip "
                    f"(num_steps={n_steps})."
                )
            if stream:
                streams[step].update(tip)
            else:
                buckets[step].append(tip)
            self._adaptive_rest_amax_by_step[step] = self._merge_rest_amax(
                self._adaptive_rest_amax_by_step[step], rest
            )
            return
        if streams and any(s.n > 0 for s in streams):
            raise RuntimeError(
                "adaptive clip mixed prefix (step=None) activations with "
                "denoise-step hits; a layer must be prefix-only "
                "or observed at every denoise step, not both."
            )
        if buckets and any(buckets):
            raise RuntimeError(
                "adaptive clip mixed prefix (step=None) activations with "
                "denoise-step hits; a layer must be prefix-only "
                "or observed at every denoise step, not both."
            )
        if stream:
            self._adaptive_tip_stream.update(tip)
        else:
            self._adaptive_tip_chunks.append(tip)
        self._adaptive_rest_amax = self._merge_rest_amax(
            self._adaptive_rest_amax, rest
        )

    def _fit_adaptive_from_stream(
        self,
        stream: _TipStreamStats,
        rest_amax: torch.Tensor | None,
        *,
        std_k: float,
    ) -> torch.Tensor:
        """Fit one (C,) clip vector from streamed tip stats + rest floor."""
        std_k = float(std_k)
        if std_k <= 0.0:
            raise RuntimeError("streamed adaptive fit requires outlier_std_k>0.")
        if self.amax_plan.outlier_global and self.amax_plan.outlier_selective_channels:
            raise RuntimeError(
                "layer-global clip and selective channel clip cannot both be set."
            )
        if stream.n < 2:
            raise ValueError(
                f"channel_outlier_mean_std_amax needs >= 2 tokens, got T={stream.n}."
            )
        assert (
            stream.mean is not None
            and stream.m2 is not None
            and stream.amax is not None
        )
        tip_amax = stream.amax
        if self.amax_plan.outlier_global:
            if stream.flat_n < 2:
                raise ValueError(
                    "layer_outlier_mean_std_amax needs >= 2 |x| values, "
                    f"got {stream.flat_n}."
                )
            thr = stream.flat_mean + std_k * math.sqrt(
                stream.flat_m2 / stream.flat_n
            )
            if not math.isfinite(thr):
                raise RuntimeError(
                    f"layer-global clip threshold is not finite: {thr:.6g}."
                )
            a = torch.minimum(tip_amax, tip_amax.new_tensor(thr))
        else:
            std = (stream.m2 / stream.n).clamp_min(0.0).sqrt()
            clipped = torch.minimum(tip_amax, stream.mean + std_k * std)
            ratio = float(self.amax_plan.outlier_median_amax_ratio)
            if ratio > 0.0 and self.amax_plan.outlier_selective_channels:
                raise RuntimeError(
                    "median/amax ratio and selective channel clip cannot both be set."
                )
            if ratio > 0.0:
                selected = self._median_ratio_selected
                if selected is None:
                    raise RuntimeError(
                        "median/amax ratio pass did not finish before act_clip was read."
                    )
                if tuple(selected.shape) != tuple(tip_amax.shape):
                    raise RuntimeError(
                        "median/amax selection shape "
                        f"{tuple(selected.shape)} != {tuple(tip_amax.shape)}."
                    )
                selected = selected.to(device=tip_amax.device)
                a = torch.where(selected, clipped, tip_amax)
            elif self.amax_plan.outlier_selective_channels:
                selected, _, _, _ = select_outlier_channels(
                    tip_amax, self.amax_plan.outlier_channel_select
                )
                a = torch.where(selected, clipped, tip_amax)
                if not bool(torch.isfinite(a).all().item()):
                    raise RuntimeError(
                        "selective channel clip produced non-finite thresholds."
                    )
            else:
                a = clipped
        if rest_amax is not None:
            rest = rest_amax.to(device=a.device, dtype=torch.float32)
            if float(self.amax_plan.outlier_median_amax_ratio) > 0.0:
                selected = self._median_ratio_selected
                if selected is None:
                    raise RuntimeError(
                        "median/amax ratio pass did not finish before the rest floor."
                    )
                selected = selected.to(device=a.device)
                a = torch.where(
                    selected,
                    torch.maximum(a, rest),
                    torch.maximum(tip_amax, rest),
                )
            elif self.amax_plan.outlier_selective_channels:
                if tuple(tip_amax.shape) != tuple(rest.shape):
                    raise RuntimeError(
                        "selective rest floor shape "
                        f"{tuple(rest.shape)} != tip amax {tuple(tip_amax.shape)}."
                    )
                selected, _, _, _ = select_outlier_channels(
                    tip_amax, self.amax_plan.outlier_channel_select
                )
                a = torch.where(
                    selected,
                    torch.maximum(a, rest),
                    torch.maximum(tip_amax, rest),
                )
            else:
                a = torch.maximum(a, rest)
        return a.to(device=self.xtx.device, dtype=torch.float32)

    def _fit_adaptive_channel_amax(
        self,
        tip_abs: torch.Tensor,
        rest_amax: torch.Tensor | None,
        *,
        std_k: float,
    ) -> torch.Tensor:
        """Fit one (C,) clip vector from concatenated tip |x| (kappa path)."""
        kappa = float(self.amax_plan.outlier_kappa)
        std_k = float(std_k)
        bulk_p = float(self.amax_plan.outlier_bulk_percentile)
        if std_k > 0.0:
            raise RuntimeError(
                "adaptive finalize: std_k tip fitting must use streamed stats, "
                "not buffered tip tokens."
            )
        if kappa <= 0.0:
            raise RuntimeError(
                "adaptive finalize requires outlier_kappa>0 or outlier_std_k>0."
            )
        a = channel_outlier_bulk_kappa_amax(
            tip_abs, kappa=kappa, bulk_percentile=bulk_p
        )
        if rest_amax is not None:
            a = torch.maximum(
                a, rest_amax.to(device=a.device, dtype=torch.float32)
            )
        return a.to(device=self.xtx.device, dtype=torch.float32)

    def _clear_adaptive_buffers(self) -> None:
        self._adaptive_tip_stream = _TipStreamStats()
        self._adaptive_tip_chunks = []
        self._adaptive_rest_amax = None
        self._adaptive_tip_stream_by_step = [
            _TipStreamStats() for _ in self._adaptive_tip_stream_by_step
        ]
        self._adaptive_tip_chunks_by_step = [
            [] for _ in self._adaptive_tip_chunks_by_step
        ]
        self._adaptive_rest_amax_by_step = [
            None for _ in self._adaptive_rest_amax_by_step
        ]
        self._per_step_clip_seen = None
        self._adaptive_channel_finalized = True

    def arm_output_budget_tail(self) -> None:
        """Freeze per-step mean+k·std and start the exact-tail pass."""
        budget = float(self.amax_plan.outlier_output_budget)
        plan = self.amax_plan
        if not math.isfinite(budget) or budget <= 0.0:
            raise RuntimeError(
                "output-budget clip requires outlier_output_budget>0, "
                f"got {budget}."
            )
        if (
            float(plan.outlier_std_k) <= 0.0
            or float(plan.outlier_kappa) > 0.0
            or plan.outlier_selective_channels
            or plan.outlier_global
            or plan.outlier_per_sample_max
            or plan.outlier_skip_first_token
            or float(plan.outlier_std_k_down) != 0.0
            or float(plan.outlier_std_k_up) != 0.0
        ):
            raise RuntimeError(
                "output-budget clip requires pooled per-step mean+k·std. "
                "kappa, selective, global, per-sample max, skip_first, and "
                "a std_k schedule are rejected."
            )
        streams = self._adaptive_tip_stream_by_step
        if not streams:
            raise RuntimeError(
                "output-budget clip requires a per-step DiT stream."
            )
        if self._adaptive_tip_stream.n > 0:
            raise RuntimeError(
                "output-budget clip received a prefix stream; DiT clip is "
                "per denoise step."
            )
        if self.amax_plan.outlier_action_sensitivity:
            sens = self._action_sensitivity_by_step
            n_steps = len(streams)
            if (
                sens is None
                or sens.ndim != 2
                or tuple(sens.shape) != (n_steps, self.in_features)
            ):
                raise RuntimeError(
                    "action-sensitivity clip requires g_c shaped "
                    f"({n_steps}, {self.in_features})."
                )
            if not bool(torch.isfinite(sens).all().item()) or bool((sens < 0).any().item()):
                raise RuntimeError(
                    "action-sensitivity g_c must be finite and non-negative."
                )
            for t in range(n_steps):
                if float(sens[t].sum().item()) <= 0.0:
                    raise RuntimeError(
                        f"action sensitivity at denoise step {t} is all zero."
                    )
        elif self._weight_col_energy is None:
            raise RuntimeError(
                "output-budget clip requires the linear weight column energy."
            )
        elif int(self._weight_col_energy.numel()) != self.in_features:
            raise RuntimeError(
                "weight column energy "
                f"{int(self._weight_col_energy.numel())} != "
                f"in_features={self.in_features}."
            )
        k = float(plan.outlier_std_k)
        candidates: list[torch.Tensor] = []
        tails: list[torch.Tensor] = []
        counts: list[int] = []
        for t, stream in enumerate(streams):
            if stream.n < 2 or stream.mean is None or stream.m2 is None or stream.amax is None:
                raise RuntimeError(
                    "output-budget clip requires >= 2 tokens at every "
                    f"denoise step; step {t} has n={stream.n}."
                )
            if self._adaptive_rest_amax_by_step[t] is not None:
                raise RuntimeError(
                    "output-budget clip does not allow a rest floor."
                )
            std = (stream.m2 / stream.n).clamp_min(0.0).sqrt()
            candidate = torch.minimum(stream.amax, stream.mean + k * std)
            candidate = candidate.detach().to(dtype=torch.float32, device="cpu")
            if not bool(torch.isfinite(candidate).all().item()):
                raise RuntimeError(
                    f"output-budget candidate at step {t} is not finite."
                )
            candidates.append(candidate)
            tails.append(torch.zeros_like(candidate))
            counts.append(0)
        self._budget_candidate_by_step = candidates
        self._tail_sq_by_step = tails
        self._tail_count_by_step = counts
        self._output_budget_tail = True

    def _accumulate_output_budget_tail(
        self, x: torch.Tensor, *, step: int | None
    ) -> None:
        if step is None:
            raise RuntimeError(
                "output-budget clip is per-step DiT only; got step=None."
            )
        n_steps = len(self._budget_candidate_by_step)
        if step < 0 or step >= n_steps:
            raise IndexError(
                f"step={step} out of range for output-budget tail "
                f"(num_steps={n_steps})."
            )
        flat = x.reshape(-1, self.in_features)
        if flat.shape[0] == 0:
            return
        tip, rest = self._split_tip_rest(flat.detach().abs(), step=step)
        if rest is not None:
            raise RuntimeError("output-budget clip does not allow a rest floor.")
        threshold = self._budget_candidate_by_step[step].to(
            device=tip.device, dtype=torch.float32
        )
        excess = (tip.to(dtype=torch.float32) - threshold).clamp_min(0)
        self._tail_sq_by_step[step] += excess.square().sum(dim=0).cpu()
        self._tail_count_by_step[step] += int(tip.shape[0])

    def apply_output_budget(self) -> tuple[int, int]:
        """Greedy-select channels and write the per-step clip table."""
        if not self._output_budget_tail:
            raise RuntimeError(
                "output-budget clip was applied before the tail pass was armed."
            )
        rows: list[torch.Tensor] = []
        clipped = 0
        total = 0
        budget = float(self.amax_plan.outlier_output_budget)
        for t, stream in enumerate(self._adaptive_tip_stream_by_step):
            count = self._tail_count_by_step[t]
            if count < 1 or stream.mean is None or stream.m2 is None or stream.amax is None:
                raise RuntimeError(
                    "output-budget tail pass collected no tokens at "
                    f"denoise step {t}."
                )
            device = self.xtx.device
            amax = stream.amax.detach().to(dtype=torch.float32, device=device)
            mean = stream.mean.detach().to(dtype=torch.float32, device=device)
            m2 = stream.m2.detach().to(dtype=torch.float32, device=device)
            ex2 = (m2 / stream.n).clamp_min(0) + mean.square()
            tail_mse = (self._tail_sq_by_step[t] / count).to(
                dtype=torch.float32, device=device
            )
            energy = self._budget_channel_weight(t).to(
                dtype=torch.float32, device=device
            )
            after = select_clip_by_output_energy(
                amax,
                self._budget_candidate_by_step[t].to(
                    dtype=torch.float32, device=device
                ),
                energy * ex2,
                energy * tail_mse,
                relative_budget=budget,
            )
            clipped += int((after < amax).sum().item())
            total += int(amax.numel())
            rows.append(after.to(device=self.xtx.device, dtype=torch.float32))
        self.per_step_inner_channel_amax = torch.stack(rows, dim=0)
        self.static_inner_channel_amax = torch.zeros(
            0, device=self.xtx.device, dtype=torch.float32
        )
        self._output_budget_tail = False
        self._clear_adaptive_buffers()
        return clipped, total

    def _budget_channel_weight(self, step: int) -> torch.Tensor:
        if not self.amax_plan.outlier_action_sensitivity:
            energy = self._weight_col_energy
            if energy is None:
                raise RuntimeError(
                    "output-budget clip requires the linear weight column energy."
                )
            return energy
        sens = self._action_sensitivity_by_step
        if sens is None:
            raise RuntimeError("action-sensitivity clip requires per-step g_c.")
        return sens[step]

    def arm_median_amax_ratio(self) -> None:
        """Freeze per-channel amax and start counting values below ratio*amax."""
        ratio = float(self.amax_plan.outlier_median_amax_ratio)
        if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
            raise RuntimeError(
                "median/amax ratio must be in (0, 1), "
                f"got {self.amax_plan.outlier_median_amax_ratio}."
            )
        if self.amax_plan.outlier_selective_channels or self.amax_plan.outlier_global:
            raise RuntimeError(
                "median/amax ratio cannot be combined with selective or global clip."
            )
        if any(stream.n > 0 for stream in self._adaptive_tip_stream_by_step):
            raise RuntimeError(
                "median/amax ratio does not support per-step DiT streams."
            )
        stream = self._adaptive_tip_stream
        if stream.n < 2 or stream.amax is None:
            raise RuntimeError(
                "median/amax ratio requires >= 2 pooled tip tokens, "
                f"got n={stream.n}."
            )
        threshold = ratio * stream.amax.detach().to(dtype=torch.float32)
        if not bool(torch.isfinite(threshold).all().item()):
            raise RuntimeError("median/amax threshold is not finite.")
        self._median_ratio_threshold = threshold
        self._median_ratio_below = torch.zeros_like(threshold, dtype=torch.int64)
        self._median_ratio_seen = 0
        self._median_ratio_selected = None
        self._median_ratio_phase = True

    def _accumulate_median_amax_ratio(
        self, x: torch.Tensor, *, step: int | None
    ) -> None:
        threshold = self._median_ratio_threshold
        below = self._median_ratio_below
        if threshold is None or below is None:
            raise RuntimeError("median/amax ratio count was not armed.")
        flat = x.reshape(-1, self.in_features)
        if flat.shape[0] == 0:
            return
        tip, _rest = self._split_tip_rest(flat.detach().abs(), step=step)
        thr = threshold.to(device=tip.device, dtype=torch.float32)
        below += (tip.to(dtype=torch.float32) < thr).sum(dim=0).to(
            device=below.device, dtype=torch.int64
        )
        self._median_ratio_below = below
        self._median_ratio_seen += int(tip.shape[0])

    def finish_median_amax_ratio(self) -> int:
        """Mark channels whose lower median is below ratio*amax."""
        if not self._median_ratio_phase:
            raise RuntimeError("median/amax ratio count was not armed.")
        stream = self._adaptive_tip_stream
        below = self._median_ratio_below
        if below is None or stream.n < 2:
            raise RuntimeError("median/amax ratio has no pooled tip tokens.")
        if self._median_ratio_seen != stream.n:
            raise RuntimeError(
                "median/amax ratio saw "
                f"{self._median_ratio_seen} tip tokens, expected {stream.n}."
            )
        selected = lower_median_is_below(below, stream.n)
        self._median_ratio_selected = selected
        self._median_ratio_phase = False
        return int(selected.sum().item())

    def _finalize_adaptive_inner_channel(self) -> None:
        """Tip-clip from streamed stats (std_k) or buffered tips (kappa)."""
        if self._adaptive_channel_finalized:
            return
        if float(self.amax_plan.outlier_output_budget) > 0.0:
            raise RuntimeError(
                "output-budget clip requires the tail pass before act_clip "
                "is read."
            )
        if not self.amax_plan.collect_adaptive_inner_channel:
            raise RuntimeError(
                "_finalize_adaptive_inner_channel called without adaptive collection."
            )
        std_k = float(self.amax_plan.outlier_std_k)
        kappa = float(self.amax_plan.outlier_kappa)
        if std_k > 0.0 and kappa > 0.0:
            raise RuntimeError(
                "adaptive finalize: outlier_kappa and outlier_std_k both set."
            )
        streams = self._adaptive_tip_stream_by_step
        buckets = self._adaptive_tip_chunks_by_step
        if std_k > 0.0:
            if buckets and any(buckets):
                raise RuntimeError(
                    "adaptive std_k finalize found buffered tip chunks; "
                    "std_k must stream tip stats only."
                )
            if self._dit_per_sample_clip():
                if self._per_step_clip_seen is None:
                    raise RuntimeError(
                        "adaptive inner-channel amax: no activation chunks were collected."
                    )
                unseen = (~self._per_step_clip_seen).nonzero(as_tuple=False)
                if unseen.numel() > 0:
                    raise RuntimeError(
                        "adaptive clip requires every denoise step; denoise step "
                        f"{int(unseen[0].item())} collected no tokens."
                    )
                self._clear_adaptive_buffers()
                return
            if streams and any(s.n > 0 for s in streams):
                if self._adaptive_tip_stream.n > 0:
                    raise RuntimeError(
                        "adaptive clip mixed prefix (step=None) activations with "
                        "denoise-step hits; a layer must be prefix-only "
                        "or observed at every denoise step, not both."
                    )
                rows: list[torch.Tensor] = []
                n_steps = len(streams)
                k_start, k_end = std_k_schedule_bounds(
                    std_k,
                    float(self.amax_plan.outlier_std_k_down),
                    float(self.amax_plan.outlier_std_k_up),
                )
                for t, stream in enumerate(streams):
                    if stream.n == 0:
                        raise RuntimeError(
                            "adaptive clip requires every denoise step or "
                            "prefix-only coverage; denoise step "
                            f"{t} collected no tokens."
                        )
                    rows.append(
                        self._fit_adaptive_from_stream(
                            stream,
                            self._adaptive_rest_amax_by_step[t],
                            std_k=scheduled_outlier_std_k(
                                k_start, k_end, step=t, num_steps=n_steps
                            ),
                        )
                    )
                self.per_step_inner_channel_amax = torch.stack(rows, dim=0)
                self.static_inner_channel_amax = torch.zeros(
                    0, device=self.xtx.device, dtype=torch.float32
                )
                self._clear_adaptive_buffers()
                return
            if self._adaptive_tip_stream.n == 0:
                raise RuntimeError(
                    "adaptive inner-channel amax: no activation chunks were collected."
                )
            self.static_inner_channel_amax = self._fit_adaptive_from_stream(
                self._adaptive_tip_stream,
                self._adaptive_rest_amax,
                std_k=std_k,
            )
            self.per_step_inner_channel_amax = None
            self._clear_adaptive_buffers()
            return

        if streams and any(s.n > 0 for s in streams):
            raise RuntimeError(
                "adaptive kappa finalize found streamed tip stats; "
                "kappa must buffer tip tokens only."
            )
        if buckets and any(buckets):
            raise RuntimeError(
                "adaptive kappa clip does not support per-step tip buckets."
            )
        if not self._adaptive_tip_chunks:
            raise RuntimeError(
                "adaptive inner-channel amax: no activation chunks were collected."
            )
        tip_abs = torch.cat(self._adaptive_tip_chunks, dim=0).to(torch.float32)
        self.static_inner_channel_amax = self._fit_adaptive_channel_amax(
            tip_abs,
            self._adaptive_rest_amax,
            std_k=0.0,
        )
        self.per_step_inner_channel_amax = None
        self._clear_adaptive_buffers()

    def act_channel_cross_amax(self, *, step: int | None = None) -> torch.Tensor:
        """Hard max over |activation| (cross mode raw amax before percentile cap)."""
        if not self.amax_plan.collect_cross_channel:
            raise RuntimeError(
                "act_channel_cross_amax requested but cross-channel amax was not collected."
            )
        if step is not None:
            if self.per_step_cross_channel_amax is None:
                raise ValueError(
                    "Requested per-step channel cross amax but num_steps==1 "
                    "(no per_step_cross_channel_amax)."
                )
            return self.per_step_cross_channel_amax[step]
        return self.static_cross_channel_amax

    def act_channel_cross_amax_pmean(self, *, p: float) -> torch.Tensor:
        """``(mean_t a_{j,t}^p)^{1/p}`` over the per-step channel absmax table.

        Prefix-only layers (GR00T cross-attn K/V) have the same amax in every
        row, so the p-mean equals that absmax. Partial denoise coverage raises.
        """
        from qvla.core.smooth_fit import pmean_per_step_channel_amax

        if not self.amax_plan.collect_cross_channel:
            raise RuntimeError(
                "act_channel_cross_amax_pmean requested but cross-channel "
                "amax was not collected."
            )
        if self.per_step_cross_channel_amax is None or self.per_step_seen is None:
            raise RuntimeError(
                "act_channel_cross_amax_pmean requires per-step cross "
                "channel amax (num_steps>1)."
            )
        n_seen = int(self.per_step_seen.sum().item())
        num_steps = int(self.per_step_seen.numel())
        table = self.per_step_cross_channel_amax
        if n_seen == num_steps:
            return pmean_per_step_channel_amax(table, p)
        if n_seen == 0:
            if self.n_tokens <= 0:
                raise RuntimeError(
                    "smooth p-mean has no activations for this layer."
                )
            if not torch.equal(table, table[:1].expand_as(table)):
                raise RuntimeError(
                    "layer has no denoise-step hits but per-step amax is not "
                    "constant across steps."
                )
            return pmean_per_step_channel_amax(table, p)
        seen_idx = torch.nonzero(self.per_step_seen, as_tuple=False).view(-1).tolist()
        raise RuntimeError(
            "smooth p-mean requires every denoise step or prefix-only "
            f"coverage; got {n_seen}/{num_steps} steps {seen_idx}."
        )

    def act_token_cross_amax(self, *, step: int | None = None) -> torch.Tensor:
        """Hard max over channels per token (cross mode raw amax before percentile cap)."""
        if not self.amax_plan.collect_cross_token:
            raise RuntimeError(
                "act_token_cross_amax requested but cross-token amax was not collected."
            )
        if step is not None:
            if self.per_step_cross_token_amax is None:
                raise ValueError(
                    "Requested per-step token cross amax but num_steps==1 "
                    "(no per_step_cross_token_amax)."
                )
            return self.per_step_cross_token_amax[step]
        return self.static_cross_token_amax

    def act_channel_inner_amax(self, *, step: int | None = None) -> torch.Tensor:
        """Inner-channel amax: fixed percentile (max over forwards) or adaptive clip.

        Adaptive denoise-loop layers return ``(num_steps, C)``; LLM and
        prefix-only DiT layers return ``(C,)``.
        """
        if not (
            self.amax_plan.collect_inner_channel
            or self.amax_plan.collect_adaptive_inner_channel
        ):
            raise RuntimeError(
                "act_channel_inner_amax requested but inner-channel amax was not collected."
            )
        if self.amax_plan.collect_adaptive_inner_channel:
            self._finalize_adaptive_inner_channel()
        if step is not None:
            if self.per_step_inner_channel_amax is None:
                raise ValueError(
                    "Requested per-step channel inner amax but this layer has "
                    "no per-step table (num_steps==1 or prefix-only clip)."
                )
            return self.per_step_inner_channel_amax[step]
        if self.amax_plan.collect_adaptive_inner_channel:
            if self.per_step_inner_channel_amax is not None:
                return self.per_step_inner_channel_amax
            if self.static_inner_channel_amax.numel() == 0:
                raise RuntimeError(
                    "adaptive clip finalize produced neither a per-step table "
                    "nor a 1D prefix act_clip."
                )
            return self.static_inner_channel_amax
        return self.static_inner_channel_amax

    def act_token_inner_amax(self, *, step: int | None = None) -> torch.Tensor:
        """Per-forward token percentile, then cross-forward max (inner)."""
        if not self.amax_plan.collect_inner_token:
            raise RuntimeError(
                "act_token_inner_amax requested but inner-token amax was not collected."
            )
        if step is not None:
            if self.per_step_inner_token_amax is None:
                raise ValueError(
                    "Requested per-step token inner amax but num_steps==1 "
                    "(no per_step_inner_token_amax)."
                )
            return self.per_step_inner_token_amax[step]
        return self.static_inner_token_amax

    def covariance(self) -> torch.Tensor:
        """Return ``X.T @ X / n_tokens`` (float32)."""
        if self.n_tokens == 0:
            return torch.zeros(self.in_features, self.in_features, dtype=torch.float32)
        return (self.xtx / max(1, self.n_tokens)).to(torch.float32)

    def hessian(self) -> torch.Tensor:
        """Return ``X.T @ X`` (float32) — same matrix as covariance, unnormalized."""
        if not self._collect_hessian:
            raise RuntimeError(
                "LayerStats.hessian() called but collect_hessian=False for this pass."
            )
        return self.xtx.to(torch.float32)

    @staticmethod
    def empty(in_features: int) -> "LayerStats":
        """Placeholder when phase 1 did not run for a layer."""
        ls = LayerStats(in_features=in_features)
        ls.xtx = torch.zeros(0)
        ls.static_cross_channel_amax = torch.zeros(in_features, dtype=torch.float32)
        ls.static_cross_token_amax = torch.zeros(0, dtype=torch.float32)
        ls.static_inner_channel_amax = torch.zeros(0, dtype=torch.float32)
        ls.static_inner_token_amax = torch.zeros(0, dtype=torch.float32)
        ls.per_step_inner_channel_amax = None
        ls.per_step_inner_token_amax = None
        ls.per_step_cross_token_amax = None
        ls.per_step_cross_channel_amax = None
        ls.per_step_seen = None
        ls.amax_plan = AmaxCollectPlan()
        ls._adaptive_tip_stream = _TipStreamStats()
        ls._adaptive_tip_chunks = []
        ls._adaptive_rest_amax = None
        ls._adaptive_tip_stream_by_step = []
        ls._adaptive_tip_chunks_by_step = []
        ls._adaptive_rest_amax_by_step = []
        ls._per_step_clip_seen = None
        ls._adaptive_channel_finalized = False
        ls._collect_hessian = False
        ls.n_tokens = 0
        return ls


def assert_smooth_pmean_step_coverage(stats: dict[str, LayerStats]) -> None:
    """Require at least one layer with full denoise-step amax coverage.

    Prefix-only layers (cross-attn K/V) have ``per_step_seen`` all False
    because prefix forwards do not count as denoise callbacks; they are
    allowed. Partial coverage or zero fully-covered layers raise — missing
    ``step_callback`` must not silently look like a complete denoise loop.
    """
    if not stats:
        raise RuntimeError("smooth p-mean coverage check got an empty stats dict.")
    n_full = 0
    incomplete: list[str] = []
    for name, ls in stats.items():
        if ls.per_step_seen is None:
            raise RuntimeError(
                f"smooth p-mean layer {name!r} has no per_step_seen; "
                "num_steps>1 is required."
            )
        n_seen = int(ls.per_step_seen.sum().item())
        num_steps = int(ls.per_step_seen.numel())
        if n_seen == num_steps:
            n_full += 1
        elif n_seen != 0:
            seen_idx = torch.nonzero(ls.per_step_seen, as_tuple=False).view(-1).tolist()
            incomplete.append(f"{name}: {n_seen}/{num_steps} steps {seen_idx}")
    if incomplete:
        raise RuntimeError(
            "smooth p-mean has partial denoise-step coverage: "
            + "; ".join(incomplete)
        )
    if n_full == 0:
        raise RuntimeError(
            "smooth p-mean requires at least one layer observed at every "
            "denoise step; got none (step_callback missing, or only "
            "prefix-only layers were collected)."
        )


def assert_dit_clip_has_per_step_table(
    act_clips: dict[str, torch.Tensor],
) -> None:
    """Require at least one DiT layer with ``(num_steps, C)`` act_clip.

    Prefix-only layers store ``(C,)``. If every layer is 1D, the denoise
    callback never hit a loop linear and per-step clip did not run.
    """
    if not act_clips:
        raise RuntimeError("DiT clip coverage check got an empty act_clip dict.")
    n_per_step = 0
    missing: list[str] = []
    for name, clip in act_clips.items():
        if clip is None:
            missing.append(name)
            continue
        if clip.ndim == 2:
            if int(clip.shape[0]) < 2:
                raise RuntimeError(
                    f"DiT clip layer {name!r} per-step act_clip first dim "
                    f"must be num_steps>=2, got shape={tuple(clip.shape)}."
                )
            n_per_step += 1
        elif clip.ndim != 1:
            raise RuntimeError(
                f"DiT clip layer {name!r} act_clip must be 1D or 2D, "
                f"got shape={tuple(clip.shape)}."
            )
    if missing:
        raise RuntimeError(
            "DiT clip fitted no act_clip for: " + ", ".join(missing)
        )
    if n_per_step == 0:
        raise RuntimeError(
            "DiT clip requires at least one layer with per-step act_clip "
            "of shape (num_steps, C); every layer was prefix-only 1D. "
            "step_callback is missing or no denoise-loop linear was collected."
        )


def _keep_mask_skip_first_token(x: torch.Tensor) -> torch.Tensor | None:
    """False at sequence position 0 (GR00T state token); True elsewhere."""
    if x.ndim < 2:
        return None
    n = int(x.reshape(-1, x.shape[-1]).shape[0])
    if n < 2:
        return None
    seq = int(x.shape[-2]) if x.ndim >= 3 else n
    if seq < 2 or n % seq != 0:
        raise RuntimeError(
            "skip_first keep mask requires each sequence to have >= 2 "
            f"tokens and numel/C to divide seq; got shape={tuple(x.shape)} "
            f"n={n} seq={seq}."
        )
    keep = torch.ones(n // seq, seq, dtype=torch.bool, device=x.device)
    keep[:, 0] = False
    return keep.reshape(-1)


class RotatedActivationCollector:
    """Collect stats on ``transform.apply(x)`` for each target layer.

    Each layer's transform (a :class:`Transform`) encapsulates the full
    pipeline (clip → perm → svd → hadamard, etc.) as a single ``apply()``.

    When ``noise_ensemble_k > 1``, LLM layer hooks are skipped for
    ``noise_index > 0`` because LLM activations are diffusion-noise-invariant.
    """

    def __init__(
        self,
        targets: list[tuple[str, str, nn.Module]],
        transforms: dict[str, "Transform"],
        *,
        num_steps_by_scope: dict[str, int],
        device: str | torch.device = "cpu",
        amax_plan_by_scope: dict[str, AmaxCollectPlan],
        noise_ensemble_k: int = 1,
        dit_step_weights: dict[int, float] | None = None,
        action_sensitivity: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.stats: dict[str, LayerStats] = {}
        self.scopes: dict[str, str] = {}
        self.transforms = transforms
        self.handles: list = []
        self._current_step: int | None = None
        self._noise_index: int = 0
        self._noise_ensemble_k: int = max(1, noise_ensemble_k)
        self._dit_step_weights: dict[int, float] = dict(dit_step_weights or {})
        self._adaptive_token_keep: torch.Tensor | None = None
        self._adaptive_token_rest: torch.Tensor | None = None
        self.device = torch.device(device)

        if not amax_plan_by_scope:
            raise ValueError("amax_plan_by_scope must be a non-empty dict.")

        for name, scope, mod in targets:
            if name not in transforms:
                raise KeyError(f"Missing rotation for layer {name!r}.")
            in_f = int(getattr(mod, "in_features"))
            ls = LayerStats(in_features=in_f)
            nsteps = num_steps_by_scope.get(scope, 1)
            amax_plan = amax_plan_by_scope[scope]
            ls.init(in_f, nsteps, self.device, amax_plan=amax_plan)
            if (
                float(amax_plan.outlier_output_budget) > 0.0
                and not amax_plan.outlier_action_sensitivity
            ):
                weight = getattr(mod, "weight", None)
                if (
                    not torch.is_tensor(weight)
                    or weight.ndim != 2
                    or int(weight.shape[1]) != in_f
                ):
                    raise RuntimeError(
                        f"{name}: output-budget clip needs weight shaped "
                        f"(out, {in_f})."
                    )
                ls._weight_col_energy = (
                    weight.detach().to(dtype=torch.float32).square().sum(dim=0).cpu()
                )
            if amax_plan.outlier_action_sensitivity:
                if action_sensitivity is None or name not in action_sensitivity:
                    raise RuntimeError(
                        f"{name}: action-sensitivity clip requires per-step g_c."
                    )
                table = action_sensitivity[name]
                if (
                    not torch.is_tensor(table)
                    or tuple(table.shape) != (nsteps, in_f)
                ):
                    raise RuntimeError(
                        f"{name}: action sensitivity shape {tuple(table.shape)} "
                        f"!= ({nsteps}, {in_f})."
                    )
                ls._action_sensitivity_by_step = table.detach().to(
                    dtype=torch.float32, device=self.device
                )
            self.stats[name] = ls
            self.scopes[name] = scope
            handle = mod.register_forward_pre_hook(
                self._make_hook(name), with_kwargs=False
            )
            self.handles.append(handle)

    def _make_hook(self, name: str):
        transform = self.transforms[name]

        def hook(_mod: nn.Module, inputs: tuple):
            if not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x):
                return
            scope = self.scopes[name]
            if scope != "dit" and self._noise_ensemble_k > 1 and self._noise_index > 0:
                return
            step = self._current_step if scope == "dit" else None
            xtx_weight = 1.0
            if scope == "dit" and self._dit_step_weights and step is not None:
                xtx_weight = self._dit_step_weights.get(step, 1.0)
            x_transformed = transform.apply(x, step=step)
            keep = self._adaptive_token_keep if scope != "dit" else None
            rest = self._adaptive_token_rest if scope != "dit" else None
            if (
                scope == "dit"
                and step is not None
                and self.stats[name].amax_plan.outlier_skip_first_token
            ):
                keep = _keep_mask_skip_first_token(x_transformed)
                rest = None
            self.stats[name]._adaptive_token_keep = keep
            self.stats[name]._adaptive_token_rest = rest
            self.stats[name].update(x_transformed, step=step, xtx_weight=xtx_weight)

        return hook

    def set_current_step(self, step: int | None) -> None:
        self._current_step = step

    def set_noise_index(self, idx: int) -> None:
        self._noise_index = idx

    def set_adaptive_token_keep_mask(
        self,
        mask: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Tip mask, or ``(tip, rest)`` so ignored tokens are not in the floor."""
        rest_mask = None
        if isinstance(mask, tuple):
            if len(mask) != 2:
                raise ValueError(
                    f"adaptive keep tuple must be (tip, rest), got len={len(mask)}."
                )
            mask, rest_mask = mask
        if mask is not None:
            if mask.ndim != 1 or mask.dtype != torch.bool:
                raise ValueError(
                    f"adaptive keep mask must be 1-D bool, got shape={tuple(mask.shape)} "
                    f"dtype={mask.dtype}."
                )
        if rest_mask is not None:
            if mask is None:
                raise ValueError("adaptive rest mask requires a tip keep mask.")
            if rest_mask.ndim != 1 or rest_mask.dtype != torch.bool:
                raise ValueError(
                    "adaptive rest mask must be 1-D bool, got "
                    f"shape={tuple(rest_mask.shape)} dtype={rest_mask.dtype}."
                )
            if int(rest_mask.numel()) != int(mask.numel()):
                raise ValueError(
                    f"adaptive rest mask length {int(rest_mask.numel())} != "
                    f"tip mask length {int(mask.numel())}."
                )
        self._adaptive_token_keep = mask
        self._adaptive_token_rest = rest_mask

    def arm_output_budget_tail(self) -> None:
        if not self.stats:
            raise RuntimeError("output-budget clip has no layers.")
        for name, stats in self.stats.items():
            if float(stats.amax_plan.outlier_output_budget) <= 0.0:
                raise RuntimeError(
                    f"{name}: output-budget tail pass requires "
                    "outlier_output_budget>0."
                )
            stats.arm_output_budget_tail()

    def apply_output_budget(self) -> None:
        if not self.stats:
            raise RuntimeError("output-budget clip has no layers.")
        clipped = 0
        total = 0
        budget = 0.0
        for stats in self.stats.values():
            budget = float(stats.amax_plan.outlier_output_budget)
            n_clipped, n_total = stats.apply_output_budget()
            clipped += n_clipped
            total += n_total
        logger.info(
            "DiT output-budget clip: budget=%g clipped_channels=%d/%d",
            budget,
            clipped,
            total,
        )

    def arm_median_amax_ratio(self) -> None:
        if not self.stats:
            raise RuntimeError("median/amax ratio clip has no layers.")
        for name, stats in self.stats.items():
            if float(stats.amax_plan.outlier_median_amax_ratio) <= 0.0:
                raise RuntimeError(
                    f"{name}: median/amax ratio pass requires "
                    "outlier_median_amax_ratio>0."
                )
            stats.arm_median_amax_ratio()

    def finish_median_amax_ratio(self) -> None:
        if not self.stats:
            raise RuntimeError("median/amax ratio clip has no layers.")
        selected = 0
        total = 0
        ratio = 0.0
        for stats in self.stats.values():
            ratio = float(stats.amax_plan.outlier_median_amax_ratio)
            selected += stats.finish_median_amax_ratio()
            total += stats.in_features
        logger.info(
            "LLM median/amax clip: ratio=%g selected_channels=%d/%d",
            ratio,
            selected,
            total,
        )

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self) -> "RotatedActivationCollector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach()


__all__ = [
    "AmaxCollectPlan",
    "LayerStats",
    "RotatedActivationCollector",
    "assert_dit_clip_has_per_step_table",
    "assert_smooth_pmean_step_coverage",
]
