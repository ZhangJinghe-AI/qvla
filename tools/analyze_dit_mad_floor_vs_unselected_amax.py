#!/usr/bin/env python
r"""Compare selected-channel MAD floors with unselected-channel amax.

On each DiT linear input ``(token, channel)``:

* MAD-select large-amax channels
* selected MAD = that column's token median + 3×1.4826×MAD (same floor as
  the channel-MAD shoulder split)
* unselected amax = max |x| on that column

Example::

    CUDA_VISIBLE_DEVICES=5 uv run python \
      tools/analyze_dit_mad_floor_vs_unselected_amax.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \
      --samples 0,1,2,3 --noise-seeds 0,1,2,3 \
      --output-dir tools/img/dit_mad_floor_vs_unselected_amax_pi05_s4n4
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


@dataclass(frozen=True)
class SiteCompare:
    sample: int
    noise: int
    step: int
    layer: str
    n_selected: int
    n_unselected: int
    mad_sel_median: float
    mad_sel_mean: float
    amax_un_median: float
    amax_un_mean: float
    amax_un_max: float
    amax_sel_median: float
    ratio_mad_vs_un_median: float
    ratio_mad_vs_un_max: float
    frac_mad_gt_un_median: float
    frac_mad_gt_un_max: float


def _site_compare(
    live: torch.Tensor,
    *,
    sample: int,
    noise: int,
    step: int,
    layer: str,
    std_k: float,
    skip_first_token: bool,
) -> SiteCompare | None:
    values, selected, _bounds, _over = detail._outlier_over_and_bounds(
        live, std_k, skip_first_token=skip_first_token
    )
    stat = values[1:] if skip_first_token else values
    if int(selected.sum().item()) < 1 or int((~selected).sum().item()) < 1:
        return None
    t_mad = detail._channel_mad_threshold(stat)
    amax = stat.amax(dim=0)
    mad_sel = t_mad[selected]
    amax_un = amax[~selected]
    amax_sel = amax[selected]
    un_median = float(amax_un.median().item())
    un_max = float(amax_un.max().item())
    mad_median = float(mad_sel.median().item())
    tiny = torch.finfo(torch.float32).tiny
    return SiteCompare(
        sample=sample,
        noise=noise,
        step=step,
        layer=layer,
        n_selected=int(selected.sum().item()),
        n_unselected=int((~selected).sum().item()),
        mad_sel_median=mad_median,
        mad_sel_mean=float(mad_sel.mean().item()),
        amax_un_median=un_median,
        amax_un_mean=float(amax_un.mean().item()),
        amax_un_max=un_max,
        amax_sel_median=float(amax_sel.median().item()),
        ratio_mad_vs_un_median=mad_median / max(un_median, tiny),
        ratio_mad_vs_un_max=mad_median / max(un_max, tiny),
        frac_mad_gt_un_median=float((mad_sel > amax_un.median()).float().mean().item()),
        frac_mad_gt_un_max=float((mad_sel > amax_un.max()).float().mean().item()),
    )


def _capture(
    adapter,
    request,
    layers: list[tuple[str, torch.nn.Module]],
    *,
    num_steps: int,
    n_tokens: int,
    std_k: float,
    skip_first_token: bool,
    sample: int,
    noise: int,
) -> list[SiteCompare]:
    widths = {name: int(module.weight.shape[1]) for name, module in layers}
    current_step: list[int | None] = [None]
    seen: dict[str, set[int]] = {name: set() for name, _ in layers}
    callbacks: list[int | None] = []
    rows: list[SiteCompare] = []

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
            flat = inputs[0].reshape(-1, width)
            if int(flat.shape[0]) != n_tokens:
                raise RuntimeError(
                    f"{name}: expected {n_tokens} tokens, got {flat.shape[0]}."
                )
            row = _site_compare(
                detail._exact_fp32(flat),
                sample=sample,
                noise=noise,
                step=int(step),
                layer=name,
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            if row is not None:
                rows.append(row)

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
    return rows


def _median(rows: list[SiteCompare], field: str) -> float:
    values = np.asarray([getattr(row, field) for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))


def _write_csv(rows: list[SiteCompare], path: Path) -> None:
    fieldnames = list(SiteCompare.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: getattr(row, name) for name in fieldnames})


def _write_summary(rows: list[SiteCompare], path: Path, *, metadata: list[str]) -> None:
    mad = _median(rows, "mad_sel_median")
    un_med = _median(rows, "amax_un_median")
    un_max = _median(rows, "amax_un_max")
    sel_amax = _median(rows, "amax_sel_median")
    ratio_med = _median(rows, "ratio_mad_vs_un_median")
    ratio_max = _median(rows, "ratio_mad_vs_un_max")
    frac_med = _median(rows, "frac_mad_gt_un_median")
    frac_max = _median(rows, "frac_mad_gt_un_max")
    if mad > un_med:
        who = "selected MAD floor is larger than unselected amax (median)"
    elif mad < un_med:
        who = "unselected amax (median) is larger than selected MAD floor"
    else:
        who = "selected MAD floor and unselected amax (median) are about equal"
    lines = [
        *metadata,
        "",
        "Per-site medians, then median across sites:",
        f"  selected MAD floor (median of columns) = {mad:.4e}",
        f"  unselected amax median                 = {un_med:.4e}",
        f"  unselected amax max                    = {un_max:.4e}",
        f"  selected amax median                   = {sel_amax:.4e}",
        f"  MAD_floor / unselected_median          = {ratio_med:.3f}",
        f"  MAD_floor / unselected_max             = {ratio_max:.3f}",
        f"  fraction of selected columns with MAD > unselected median = {frac_med:.3f}",
        f"  fraction of selected columns with MAD > unselected max    = {frac_max:.3f}",
        "",
        who,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    matched.add_model_cli(parser)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--samples", default="0,1,2,3")
    parser.add_argument("--noise-seeds", default="0,1,2,3")
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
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
    conditions = [(sample, seed) for sample in sample_ids for seed in noise_ids]
    print(
        f"model={args.model} layers={len(layers)} steps={runtime.num_steps} "
        f"conditions={len(conditions)}",
        flush=True,
    )
    rows: list[SiteCompare] = []
    for index, (sample, seed) in enumerate(conditions, start=1):
        request = matched._fixed_noise_request(
            adapter, batches[sample], runtime, noise_seed=seed
        )
        print(f"[{index}/{len(conditions)}] sample={sample} noise={seed}", flush=True)
        rows.extend(
            _capture(
                adapter,
                request,
                layers,
                num_steps=runtime.num_steps,
                n_tokens=runtime.n_tokens,
                std_k=args.outlier_std_k,
                skip_first_token=skip_first_token,
                sample=sample,
                noise=seed,
            )
        )
    if not rows:
        raise RuntimeError("No comparable sites (need both selected and unselected).")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "mad_floor_vs_unselected_amax.csv"
    summary_path = args.output_dir / "summary.txt"
    metadata = [
        f"model={args.model}",
        f"samples={','.join(str(v) for v in sample_ids)}",
        f"noises={','.join(str(v) for v in noise_ids)}",
        f"sites={len(rows)}",
        "selected MAD = token median + 3×1.4826×MAD on that column",
        "unselected amax = max |x| on columns not MAD-selected",
    ]
    _write_csv(rows, csv_path)
    _write_summary(rows, summary_path, metadata=metadata)
    print(summary_path.read_text(encoding="utf-8"), flush=True)
    print(f"Wrote {csv_path}", flush=True)
    print(f"Wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
