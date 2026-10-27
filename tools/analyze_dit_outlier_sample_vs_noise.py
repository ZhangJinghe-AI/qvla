#!/usr/bin/env python
r"""Does DiT massive height follow the demo or the diffusion noise?

Each forward is classified on its own map (MAD channels, channel-MAD band):

    massive  = |x| > μ+3σ
    shoulder = MAD floor < |x| ≤ μ+3σ

Unselected channels are not shoulder. Occupancy (which column overflows) is
scored separately from intensity (how high the overflow is when it happens).

For every linear × denoise step × channel, fill a sample×noise table. Then:

* Jaccard of selected-channel sets: same demo / different noise vs same noise /
  different demo
* Occupancy 0/1: how much of the variation is across demos vs across noises
* Intensity: excess L1 on cells that actually have massive or shoulder

Shoulder is the control: it should track the demo more than massive does.

Example::

    CUDA_VISIBLE_DEVICES=4 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_dit_outlier_sample_vs_noise.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \
      --samples 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --noise-seeds 0,1,2,3 \
      --output-dir tools/img/dit_outlier_sample_vs_noise_pi05_s16n4
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402


MIN_INTENSITY_HITS = 4
HOLDS_MARGIN = 0.15
HOLDS_MASSIVE_SAMPLE_MAX = 0.50
INCONCLUSIVE_DELTA = 0.10


@dataclass(frozen=True)
class ChannelMaps:
    selected: torch.Tensor
    has_massive: torch.Tensor
    has_shoulder: torch.Tensor
    excess_massive: torch.Tensor
    excess_shoulder: torch.Tensor


@dataclass(frozen=True)
class Spread:
    sample: float
    noise: float
    sample_share: float
    n: int


@dataclass(frozen=True)
class SiteSpread:
    layer: str
    step: int
    n_channels: int
    jaccard_same_sample: float
    jaccard_same_noise: float
    occ_massive: Spread
    occ_shoulder: Spread
    int_massive: Spread
    int_shoulder: Spread


def _channel_maps(
    live: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> ChannelMaps:
    """Per-channel occupancy and excess L1 on one ``(token, channel)`` map."""
    split = detail._normal_outlier_split(
        live,
        std_k=std_k,
        skip_first_token=skip_first_token,
        ref_mode="channel_mad",
    )
    values, selected, bounds, _over = detail._outlier_over_and_bounds(
        live,
        std_k,
        skip_first_token=skip_first_token,
    )
    t_ref = detail._bound_view(split.t_ref)
    excess_m = ((values - bounds.view(1, -1)).clamp(min=0.0) * split.massive).sum(0)
    excess_s = ((values - t_ref).clamp(min=0.0) * split.normal).sum(0)
    return ChannelMaps(
        selected=selected,
        has_massive=split.massive.any(dim=0),
        has_shoulder=split.normal.any(dim=0),
        excess_massive=excess_m,
        excess_shoulder=excess_s,
    )


def _jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=bool)
    b = np.asarray(right, dtype=bool)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return float("nan")
    return float(np.count_nonzero(a & b) / union)


def _mean_pair_jaccard(flags: np.ndarray, *, pair_axis: int) -> float:
    """Mean Jaccard over pairs along ``pair_axis``; the other axis is held fixed."""
    bits = np.asarray(flags, dtype=bool)
    if bits.ndim != 3:
        raise ValueError(f"flags must be (S, N, C), got {bits.shape}.")
    if pair_axis == 0:
        left = bits[:, None, :, :]
        right = bits[None, :, :, :]
        n_pair = bits.shape[0]
    elif pair_axis == 1:
        left = bits[:, :, None, :]
        right = bits[:, None, :, :]
        n_pair = bits.shape[1]
    else:
        raise ValueError(f"pair_axis must be 0 or 1, got {pair_axis}.")
    inter = np.logical_and(left, right).sum(axis=-1)
    union = np.logical_or(left, right).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(union > 0, inter / union, np.nan)
    if pair_axis == 0:
        mask = np.triu(np.ones((n_pair, n_pair), dtype=bool), k=1)
        chosen = scores[mask]
    else:
        mask = np.triu(np.ones((n_pair, n_pair), dtype=bool), k=1)
        chosen = scores[:, mask]
    finite = chosen[np.isfinite(chosen)]
    if finite.size == 0:
        return float("nan")
    return float(finite.mean())


def _axis_means(values: np.ndarray, finite: np.ndarray, axis: int) -> np.ndarray:
    filled = np.where(finite, values, 0.0)
    counts = finite.sum(axis=axis)
    out = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(filled.sum(axis=axis), counts, out=out, where=counts > 0)
    return out


def _var_finite(means: np.ndarray) -> np.ndarray:
    ok = np.isfinite(means)
    n_ok = ok.sum(axis=0)
    filled = np.where(ok, means, 0.0)
    totals = filled.sum(axis=0)
    sq = (filled * filled).sum(axis=0)
    n = np.maximum(n_ok, 1)
    avg = totals / n
    var = sq / n - avg * avg
    var = np.where(n_ok >= 2, np.maximum(var, 0.0), np.nan)
    return var


def _spread(matrix: np.ndarray) -> Spread:
    """How much a sample×noise table varies across samples vs across noises."""
    stacked = np.asarray(matrix, dtype=np.float64)
    if stacked.ndim != 2:
        raise ValueError(f"matrix must be (S, N), got {stacked.shape}.")
    return _channel_spreads(stacked[..., None], min_hits=0)


def _channel_spreads(tables: np.ndarray, *, min_hits: int = 0) -> Spread:
    """Median sample-share across channels of a ``(S, N, C)`` stack."""
    values = np.asarray(tables, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"tables must be (S, N, C), got {values.shape}.")
    finite = np.isfinite(values)
    hits = finite.sum(axis=(0, 1))
    keep = hits >= (min_hits if min_hits else 4)
    if not bool(keep.any()):
        nan = float("nan")
        return Spread(sample=nan, noise=nan, sample_share=nan, n=0)
    values = values[:, :, keep]
    finite = finite[:, :, keep]
    hits = hits[keep]
    sample_means = _axis_means(values, finite, axis=1)
    noise_means = _axis_means(values, finite, axis=0)
    ss_sample = _var_finite(sample_means)
    ss_noise = _var_finite(noise_means)
    denom = ss_sample + ss_noise
    share = np.where(denom > 0.0, ss_sample / denom, np.nan)
    ok = np.isfinite(share)
    if not bool(ok.any()):
        nan = float("nan")
        return Spread(sample=nan, noise=nan, sample_share=nan, n=0)
    return Spread(
        sample=float(np.median(ss_sample[ok])),
        noise=float(np.median(ss_noise[ok])),
        sample_share=float(np.median(share[ok])),
        n=int(np.median(hits[ok])),
    )


def _intensity_tables(excess: np.ndarray, present: np.ndarray) -> np.ndarray:
    out = np.asarray(excess, dtype=np.float64)
    filled = np.where(np.asarray(present, dtype=bool), out, np.nan)
    return filled


def _site_spread(
    *,
    layer: str,
    step: int,
    selected: np.ndarray,
    has_massive: np.ndarray,
    has_shoulder: np.ndarray,
    excess_massive: np.ndarray,
    excess_shoulder: np.ndarray,
    min_hits: int = MIN_INTENSITY_HITS,
) -> SiteSpread:
    return SiteSpread(
        layer=layer,
        step=step,
        n_channels=int(selected.shape[2]),
        jaccard_same_sample=_mean_pair_jaccard(selected, pair_axis=1),
        jaccard_same_noise=_mean_pair_jaccard(selected, pair_axis=0),
        occ_massive=_channel_spreads(has_massive.astype(np.float64)),
        occ_shoulder=_channel_spreads(has_shoulder.astype(np.float64)),
        int_massive=_channel_spreads(
            _intensity_tables(excess_massive, has_massive),
            min_hits=min_hits,
        ),
        int_shoulder=_channel_spreads(
            _intensity_tables(excess_shoulder, has_shoulder),
            min_hits=min_hits,
        ),
    )


def _median_share(rows: list[SiteSpread], field: str) -> float:
    values = np.asarray(
        [getattr(getattr(row, field), "sample_share") for row in rows],
        dtype=np.float64,
    )
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))


def _median_jaccard(rows: list[SiteSpread], field: str) -> float:
    values = np.asarray([getattr(row, field) for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))


def _verdict(rows: list[SiteSpread]) -> str:
    mass = _median_share(rows, "int_massive")
    shoulder = _median_share(rows, "int_shoulder")
    if not np.isfinite(mass) or not np.isfinite(shoulder):
        return (
            "verdict=INCONCLUSIVE\n"
            "  not enough columns with both massive and shoulder intensity."
        )
    delta = shoulder - mass
    if abs(delta) < INCONCLUSIVE_DELTA:
        label = "INCONCLUSIVE"
        reason = (
            "Massive and shoulder track sample vs noise about the same, "
            "so the control does not separate."
        )
    elif mass < HOLDS_MASSIVE_SAMPLE_MAX and delta >= HOLDS_MARGIN:
        label = "HOLDS"
        reason = (
            "Massive height follows noise (or barely changes) more than the "
            "demo; shoulder follows the demo more."
        )
    elif mass >= shoulder:
        label = "FAILS"
        reason = (
            "Massive height tracks the demo at least as much as shoulder, "
            "so the spikes are not shown to be non-task."
        )
    else:
        label = "MIXED"
        reason = (
            "Shoulder is more demo-like than massive, but massive still "
            "tracks the demo too much to call it non-task."
        )
    j_noise = _median_jaccard(rows, "jaccard_same_sample")
    j_sample = _median_jaccard(rows, "jaccard_same_noise")
    occ_m = _median_share(rows, "occ_massive")
    occ_s = _median_share(rows, "occ_shoulder")
    return (
        f"verdict={label}\n"
        f"  intensity sample-share massive/shoulder={mass:.3f}/{shoulder:.3f} "
        f"delta={delta:.3f}\n"
        f"  occupancy sample-share massive/shoulder={occ_m:.3f}/{occ_s:.3f}\n"
        f"  selected Jaccard same-demo/same-noise={j_noise:.3f}/{j_sample:.3f}\n"
        f"  {reason}"
    )


class CubeBook:
    """CPU ``(sample, noise, channel)`` tables for every linear × step."""

    def __init__(self, samples: list[int], noises: list[int]) -> None:
        self.sample_index = {sample: index for index, sample in enumerate(samples)}
        self.noise_index = {noise: index for index, noise in enumerate(noises)}
        self.n_sample = len(samples)
        self.n_noise = len(noises)
        self._data: dict[tuple[str, int], dict[str, np.ndarray]] = {}

    def add(
        self,
        layer: str,
        step: int,
        sample: int,
        noise: int,
        maps: ChannelMaps,
    ) -> None:
        key = (layer, int(step))
        selected = maps.selected.detach().cpu().numpy().astype(bool)
        width = int(selected.shape[0])
        if key not in self._data:
            shape = (self.n_sample, self.n_noise, width)
            self._data[key] = {
                "selected": np.zeros(shape, dtype=bool),
                "has_massive": np.zeros(shape, dtype=bool),
                "has_shoulder": np.zeros(shape, dtype=bool),
                "excess_massive": np.zeros(shape, dtype=np.float32),
                "excess_shoulder": np.zeros(shape, dtype=np.float32),
            }
        block = self._data[key]
        if block["selected"].shape[2] != width:
            raise RuntimeError(
                f"{layer} step={step} width changed {block['selected'].shape[2]} -> {width}."
            )
        si = self.sample_index[sample]
        ni = self.noise_index[noise]
        block["selected"][si, ni] = selected
        block["has_massive"][si, ni] = (
            maps.has_massive.detach().cpu().numpy().astype(bool)
        )
        block["has_shoulder"][si, ni] = (
            maps.has_shoulder.detach().cpu().numpy().astype(bool)
        )
        block["excess_massive"][si, ni] = (
            maps.excess_massive.detach().cpu().numpy().astype(np.float32)
        )
        block["excess_shoulder"][si, ni] = (
            maps.excess_shoulder.detach().cpu().numpy().astype(np.float32)
        )

    def site_rows(self, *, min_hits: int = MIN_INTENSITY_HITS) -> list[SiteSpread]:
        rows = []
        for (layer, step), block in sorted(
            self._data.items(), key=lambda item: (item[0][0], item[0][1])
        ):
            rows.append(
                _site_spread(
                    layer=layer,
                    step=step,
                    selected=block["selected"],
                    has_massive=block["has_massive"],
                    has_shoulder=block["has_shoulder"],
                    excess_massive=block["excess_massive"],
                    excess_shoulder=block["excess_shoulder"],
                    min_hits=min_hits,
                )
            )
        return rows


def _capture(
    adapter,
    request,
    layers: list[tuple[str, torch.nn.Module]],
    book: CubeBook,
    *,
    num_steps: int,
    n_tokens: int,
    std_k: float,
    skip_first_token: bool,
    sample: int,
    noise: int,
) -> None:
    widths = {name: int(module.weight.shape[1]) for name, module in layers}
    current_step: list[int | None] = [None]
    seen: dict[str, set[int]] = {name: set() for name, _ in layers}
    callbacks: list[int | None] = []

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            if int(step) in seen[name]:
                raise RuntimeError(f"{name} ran twice at step {step}.")
            seen[name].add(int(step))
            x = inputs[0]
            flat = x.reshape(-1, width)
            if int(flat.shape[0]) != n_tokens:
                raise RuntimeError(
                    f"{name}: expected {n_tokens} tokens, got {flat.shape[0]}."
                )
            maps = _channel_maps(
                detail._exact_fp32(flat),
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            book.add(name, int(step), sample, noise, maps)

        return hook

    def step_callback(step: int | None) -> None:
        value = None if step is None else int(step)
        current_step[0] = value
        callbacks.append(value)

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in layers]
    try:
        with matched._with_denoise_callback(adapter, step_callback):
            step_callback(None)
            with torch.inference_mode():
                actions = adapter.engine.step(request)
            del actions
    finally:
        for handle in handles:
            handle.remove()
    expected = [None, *range(num_steps)]
    if callbacks != expected:
        raise RuntimeError(f"Denoise callback order {callbacks} != {expected}.")
    for name, _module in layers:
        if seen[name] != set(range(num_steps)):
            raise RuntimeError(
                f"{name} saw steps {sorted(seen[name])} != {list(range(num_steps))}."
            )


def _write_site_csv(rows: list[SiteSpread], path: Path) -> None:
    fieldnames = [
        "layer",
        "step",
        "n_channels",
        "jaccard_same_sample",
        "jaccard_same_noise",
        "occ_massive_sample_share",
        "occ_shoulder_sample_share",
        "int_massive_sample_share",
        "int_shoulder_sample_share",
        "int_massive_ss_sample",
        "int_massive_ss_noise",
        "int_shoulder_ss_sample",
        "int_shoulder_ss_noise",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "layer": row.layer,
                    "step": row.step,
                    "n_channels": row.n_channels,
                    "jaccard_same_sample": row.jaccard_same_sample,
                    "jaccard_same_noise": row.jaccard_same_noise,
                    "occ_massive_sample_share": row.occ_massive.sample_share,
                    "occ_shoulder_sample_share": row.occ_shoulder.sample_share,
                    "int_massive_sample_share": row.int_massive.sample_share,
                    "int_shoulder_sample_share": row.int_shoulder.sample_share,
                    "int_massive_ss_sample": row.int_massive.sample,
                    "int_massive_ss_noise": row.int_massive.noise,
                    "int_shoulder_ss_sample": row.int_shoulder.sample,
                    "int_shoulder_ss_noise": row.int_shoulder.noise,
                }
            )


def _write_step_csv(rows: list[SiteSpread], path: Path) -> None:
    grouped: dict[int, list[SiteSpread]] = {}
    for row in rows:
        grouped.setdefault(row.step, []).append(row)
    fieldnames = [
        "step",
        "n_sites",
        "jaccard_same_sample",
        "jaccard_same_noise",
        "occ_massive_sample_share",
        "occ_shoulder_sample_share",
        "int_massive_sample_share",
        "int_shoulder_sample_share",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for step in sorted(grouped):
            items = grouped[step]
            writer.writerow(
                {
                    "step": step,
                    "n_sites": len(items),
                    "jaccard_same_sample": _median_jaccard(items, "jaccard_same_sample"),
                    "jaccard_same_noise": _median_jaccard(items, "jaccard_same_noise"),
                    "occ_massive_sample_share": _median_share(items, "occ_massive"),
                    "occ_shoulder_sample_share": _median_share(items, "occ_shoulder"),
                    "int_massive_sample_share": _median_share(items, "int_massive"),
                    "int_shoulder_sample_share": _median_share(items, "int_shoulder"),
                }
            )


def _write_summary(
    rows: list[SiteSpread],
    path: Path,
    *,
    metadata: list[str],
) -> None:
    mass = _median_share(rows, "int_massive")
    shoulder = _median_share(rows, "int_shoulder")
    lines = [
        *metadata,
        "",
        "Sample-share near 1 = follows the demo; near 0 = follows the noise.",
        f"  intensity massive={mass:.4f}  shoulder={shoulder:.4f}",
        f"  occupancy massive={_median_share(rows, 'occ_massive'):.4f}  "
        f"shoulder={_median_share(rows, 'occ_shoulder'):.4f}",
        f"  selected Jaccard same-demo={_median_jaccard(rows, 'jaccard_same_sample'):.4f}  "
        f"same-noise={_median_jaccard(rows, 'jaccard_same_noise'):.4f}",
        "",
        "Per-denoise-step intensity sample-share:",
    ]
    grouped: dict[int, list[SiteSpread]] = {}
    for row in rows:
        grouped.setdefault(row.step, []).append(row)
    for step in sorted(grouped):
        items = grouped[step]
        lines.append(
            f"  step={step:02d} massive={_median_share(items, 'int_massive'):.3f} "
            f"shoulder={_median_share(items, 'int_shoulder'):.3f} "
            f"J_same_demo={_median_jaccard(items, 'jaccard_same_sample'):.3f} "
            f"J_same_noise={_median_jaccard(items, 'jaccard_same_noise'):.3f}"
        )
    lines.extend(["", _verdict(rows)])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_by_step(rows: list[SiteSpread], path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    grouped: dict[int, list[SiteSpread]] = {}
    for row in rows:
        grouped.setdefault(row.step, []).append(row)
    steps = np.asarray(sorted(grouped), dtype=np.int64)
    mass = [_median_share(grouped[int(step)], "int_massive") for step in steps]
    shoulder = [_median_share(grouped[int(step)], "int_shoulder") for step in steps]
    j_demo = [_median_jaccard(grouped[int(step)], "jaccard_same_sample") for step in steps]
    j_noise = [_median_jaccard(grouped[int(step)], "jaccard_same_noise") for step in steps]
    fig, (ax_share, ax_jac) = plt.subplots(
        2, 1, figsize=(9.4, 6.8), sharex=True, constrained_layout=True
    )
    ax_share.plot(steps, mass, color="#C44E52", linewidth=1.8, label="massive height")
    ax_share.plot(steps, shoulder, color="#DD8452", linewidth=1.8, label="shoulder height")
    ax_share.axhline(0.5, color="0.4", linewidth=1.0)
    ax_share.set_ylabel("sample-share")
    ax_share.set_ylim(0.0, 1.0)
    ax_share.set_title(title + "\n1 = follows demo, 0 = follows noise")
    ax_share.grid(alpha=0.25)
    ax_share.legend(fontsize=8)
    ax_jac.plot(steps, j_demo, color="#4C72B0", linewidth=1.8, label="same demo, different noise")
    ax_jac.plot(steps, j_noise, color="#55A868", linewidth=1.8, label="same noise, different demo")
    ax_jac.set_xlabel("denoise step")
    ax_jac.set_ylabel("selected-channel Jaccard")
    ax_jac.set_ylim(0.0, 1.0)
    ax_jac.grid(alpha=0.25)
    ax_jac.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    matched.add_model_cli(parser)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--samples", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    parser.add_argument("--noise-seeds", default="0,1,2,3")
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument("--min-intensity-hits", type=int, default=MIN_INTENSITY_HITS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    sample_ids = detail._parse_nonneg_ints(args.samples, name="--samples")
    noise_ids = detail._parse_nonneg_ints(args.noise_seeds, name="--noise-seeds")
    if len(sample_ids) < 2 or len(noise_ids) < 2:
        raise ValueError("Need at least 2 samples and 2 noises.")
    skip_first_token = args.model == "groot_n17"
    adapter = matched.adapter_from_args(args)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    layers = matched._dit_layers(model, args.layer_regex, config=config)
    runtime = matched.clip_runtime(adapter, config)
    need = max(sample_ids) + 1
    batches = list(adapter.iter_calibration_batches(need))
    if len(batches) != need:
        raise RuntimeError(f"Calibration yielded {len(batches)}, need {need}.")
    book = CubeBook(sample_ids, noise_ids)
    conditions = [(sample, seed) for sample in sample_ids for seed in noise_ids]
    print(
        f"model={args.model} layers={len(layers)} steps={runtime.num_steps} "
        f"tokens={runtime.n_tokens} skip_first={skip_first_token} "
        f"conditions={len(conditions)}",
        flush=True,
    )
    for index, (sample, seed) in enumerate(conditions, start=1):
        request = matched._fixed_noise_request(
            adapter, batches[sample], runtime, noise_seed=seed
        )
        print(f"[{index}/{len(conditions)}] sample={sample} noise={seed}", flush=True)
        _capture(
            adapter,
            request,
            layers,
            book,
            num_steps=runtime.num_steps,
            n_tokens=runtime.n_tokens,
            std_k=args.outlier_std_k,
            skip_first_token=skip_first_token,
            sample=sample,
            noise=seed,
        )
    rows = book.site_rows(min_hits=args.min_intensity_hits)
    if not rows:
        raise RuntimeError("No linear × step tables were recorded.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.txt"
    site_csv = args.output_dir / "sample_vs_noise_by_site.csv"
    step_csv = args.output_dir / "sample_vs_noise_by_step.csv"
    plot_path = args.output_dir / "sample_vs_noise_by_step.png"
    metadata = [
        f"model={args.model}",
        f"samples={','.join(str(v) for v in sample_ids)}",
        f"noises={','.join(str(v) for v in noise_ids)}",
        f"layers={len(layers)} sites={len(rows)}",
        "classification=per forward, MAD channels, channel_mad band",
        "occupancy vs intensity are reported separately",
    ]
    _write_site_csv(rows, site_csv)
    _write_step_csv(rows, step_csv)
    _write_summary(rows, summary_path, metadata=metadata)
    _plot_by_step(
        rows,
        plot_path,
        title=f"{args.model}: massive height, demo vs noise",
    )
    print(summary_path.read_text(encoding="utf-8"), flush=True)
    for path in (summary_path, site_csv, step_csv, plot_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}.")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
