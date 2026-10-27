#!/usr/bin/env python
"""Cross-sample transplant of DiT massive tips versus matched shoulder content.

For source sample A and donor sample B under the same diffusion-noise seed:

* Massive arm swaps signed activation excess above μ+3σ.
* Shoulder arm swaps signed activation excess above the per-channel MAD floor.
* At every layer×denoise-step site, both arms remove and insert the same L1.

The experiment asks whether the changed action moves from A toward B. If
massive values do not carry action-specific content, massive transplant should
leave the action near A and have little positive projection toward B, while the
matched shoulder transplant acts as a positive control.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402
import analyze_dit_outlier_action_detail_all as all_exp  # noqa: E402
import analyze_dit_outlier_types as outlier_types  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402


ARMS = ("massive", "shoulder")
ARM_COLORS = {"massive": "#C44E52", "shoulder": "#DD8452"}


@dataclass(frozen=True)
class TransplantPlan:
    delta: dict[str, torch.Tensor]
    matched_sites: int
    skipped_sites: int
    exchanged_l1: float
    source_component_l1: float
    donor_component_l1: float


@dataclass(frozen=True)
class ResultRow:
    model: str
    noise: int
    source: int
    donor: int
    arm: str
    matched_sites: int
    skipped_sites: int
    exchanged_l1: float
    source_component_l1: float
    donor_component_l1: float
    source_donor_rmse: float
    source_rmse: float
    donor_rmse: float
    relative_shift: float
    donor_projection: float
    donor_cosine: float
    arm_endpoint_rmse: float
    arm_mean_shift_rmse: float
    arm_local_rmse: float
    gripper_rmse: float
    gripper_switch_shift: float


def _signed_components(
    activation: torch.Tensor,
    *,
    std_k: float,
    skip_first_token: bool,
) -> dict[str, torch.Tensor]:
    """Return signed massive-tip and shoulder-above-floor components."""
    values, selected, bounds, massive = detail._outlier_over_and_bounds(
        activation,
        std_k,
        skip_first_token=skip_first_token,
    )
    stat = values[1:] if skip_first_token else values
    mad_floor = detail._channel_mad_threshold(stat)
    selected_2d = selected.view(1, -1)
    leftover = selected_2d & ~massive
    if skip_first_token:
        leftover = leftover.clone()
        leftover[0] = False
    shoulder = (
        leftover & (values >= mad_floor.view(1, -1)) & (values <= bounds.view(1, -1))
    )
    sign = activation.sign().to(torch.float32)
    massive_component = (
        (values - bounds.view(1, -1)).clamp_min(0) * massive.to(values.dtype) * sign
    )
    shoulder_component = (
        (values - mad_floor.view(1, -1)).clamp_min(0) * shoulder.to(values.dtype) * sign
    )
    if skip_first_token:
        massive_component[0] = 0
        shoulder_component[0] = 0
    return {"massive": massive_component, "shoulder": shoulder_component}


def _matched_delta(
    source_component: torch.Tensor,
    donor_component: torch.Tensor,
    *,
    target_l1: torch.Tensor,
) -> torch.Tensor:
    source_l1 = source_component.abs().sum()
    donor_l1 = donor_component.abs().sum()
    tiny = torch.finfo(torch.float32).tiny
    source_scale = target_l1 / source_l1.clamp_min(tiny)
    donor_scale = target_l1 / donor_l1.clamp_min(tiny)
    return -source_component * source_scale + donor_component * donor_scale


def _build_plans(
    source: dict[str, torch.Tensor],
    donor: dict[str, torch.Tensor],
    *,
    std_k: float,
    skip_first_token: bool,
) -> dict[str, TransplantPlan]:
    if source.keys() != donor.keys():
        raise RuntimeError("Source and donor activation layer sets differ.")
    deltas: dict[str, list[torch.Tensor]] = {arm: [] for arm in ARMS}
    matched = {arm: 0 for arm in ARMS}
    skipped = {arm: 0 for arm in ARMS}
    exchanged = {arm: 0.0 for arm in ARMS}
    source_l1_sum = {arm: 0.0 for arm in ARMS}
    donor_l1_sum = {arm: 0.0 for arm in ARMS}
    layer_names = list(source)

    for name in layer_names:
        source_steps = source[name]
        donor_steps = donor[name]
        if source_steps.shape != donor_steps.shape or source_steps.ndim != 3:
            raise RuntimeError(
                f"{name}: source/donor activation shape mismatch "
                f"{tuple(source_steps.shape)} vs {tuple(donor_steps.shape)}."
            )
        arm_steps: dict[str, list[torch.Tensor]] = {arm: [] for arm in ARMS}
        for step in range(int(source_steps.shape[0])):
            source_components = _signed_components(
                source_steps[step],
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            donor_components = _signed_components(
                donor_steps[step],
                std_k=std_k,
                skip_first_token=skip_first_token,
            )
            l1 = {("source", arm): source_components[arm].abs().sum() for arm in ARMS}
            l1.update(
                {("donor", arm): donor_components[arm].abs().sum() for arm in ARMS}
            )
            common_target = torch.stack(list(l1.values())).min()
            can_match = bool((common_target > 0).item())
            for arm in ARMS:
                source_value = float(l1[("source", arm)].item())
                donor_value = float(l1[("donor", arm)].item())
                source_l1_sum[arm] += source_value
                donor_l1_sum[arm] += donor_value
                if can_match:
                    delta = _matched_delta(
                        source_components[arm],
                        donor_components[arm],
                        target_l1=common_target,
                    )
                    matched[arm] += 1
                    exchanged[arm] += float(common_target.item())
                else:
                    delta = torch.zeros_like(source_steps[step])
                    skipped[arm] += 1
                arm_steps[arm].append(delta)
        for arm in ARMS:
            deltas[arm].append(torch.stack(arm_steps[arm]))

    plans = {}
    for arm in ARMS:
        plans[arm] = TransplantPlan(
            delta={
                name: delta
                for name, delta in zip(layer_names, deltas[arm], strict=True)
            },
            matched_sites=matched[arm],
            skipped_sites=skipped[arm],
            exchanged_l1=exchanged[arm],
            source_component_l1=source_l1_sum[arm],
            donor_component_l1=donor_l1_sum[arm],
        )
    if plans["massive"].matched_sites != plans["shoulder"].matched_sites:
        raise RuntimeError("Massive and shoulder matched-site counts differ.")
    if not np.isclose(
        plans["massive"].exchanged_l1,
        plans["shoulder"].exchanged_l1,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise RuntimeError("Massive and shoulder exchanged L1 differ.")
    return plans


def _run_transplant(
    adapter,
    request,
    layers: list[tuple[str, torch.nn.Module]],
    plan: TransplantPlan,
    *,
    num_steps: int,
    n_tokens: int,
    skip_first_token: bool,
) -> torch.Tensor:
    widths = {name: int(layer.weight.shape[1]) for name, layer in layers}
    current_step: list[int | None] = [None]
    seen: dict[str, set[int]] = {name: set() for name, _ in layers}

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"{name} ran outside denoise loop.")
            if step in seen[name]:
                raise RuntimeError(f"{name} ran more than once at step {step}.")
            seen[name].add(step)
            x = inputs[0]
            flat = x.reshape(-1, width)
            if tuple(flat.shape) != (n_tokens, width):
                raise RuntimeError(
                    f"{name}: expected {(n_tokens, width)}, got {tuple(flat.shape)}."
                )
            delta = plan.delta[name][step].to(
                device=flat.device,
                dtype=torch.float32,
            )
            changed = detail._exact_fp32(flat) + delta
            if skip_first_token and not torch.equal(changed[0], flat[0].float()):
                raise RuntimeError(f"{name} transplant changed GR00T state token.")
            return (changed.to(dtype=x.dtype).reshape_as(x),)

        return hook

    def step_callback(step: int | None) -> None:
        current_step[0] = None if step is None else int(step)

    handles = [
        layer.register_forward_pre_hook(make_hook(name)) for name, layer in layers
    ]
    try:
        with matched._with_denoise_callback(adapter, step_callback):
            step_callback(None)
            with torch.inference_mode():
                actions = adapter.engine.step(request)
    finally:
        for handle in handles:
            handle.remove()
    expected = set(range(num_steps))
    for name, _layer in layers:
        if seen[name] != expected:
            raise RuntimeError(
                f"{name} saw steps {sorted(seen[name])}, expected {sorted(expected)}."
            )
    return actions.detach().float().cpu()


def _rmse(values: torch.Tensor) -> float:
    return float(values.float().square().mean().sqrt().item())


def _score(
    changed: torch.Tensor,
    source: torch.Tensor,
    donor: torch.Tensor,
) -> dict[str, float]:
    delta = changed - source
    direction = donor - source
    denom = direction.square().sum().clamp_min(torch.finfo(torch.float32).tiny)
    source_donor_rmse = _rmse(direction)
    source_rmse = _rmse(delta)
    donor_rmse = _rmse(changed - donor)
    projection = float((delta * direction).sum().item() / denom.item())
    delta_norm = delta.square().sum().sqrt()
    direction_norm = direction.square().sum().sqrt()
    cosine = float(
        (delta * direction).sum().item()
        / (delta_norm * direction_norm)
        .clamp_min(torch.finfo(torch.float32).tiny)
        .item()
    )
    return {
        "source_donor_rmse": source_donor_rmse,
        "source_rmse": source_rmse,
        "donor_rmse": donor_rmse,
        "relative_shift": source_rmse / max(source_donor_rmse, 1e-12),
        "donor_projection": projection,
        "donor_cosine": cosine,
    }


def _sample_pairs(
    sample_ids: list[int],
    *,
    noise: int,
    pairing: str,
    pairing_seed: int,
) -> list[tuple[int, int]]:
    if len(sample_ids) < 2:
        raise ValueError("At least two samples are required.")
    if pairing == "all":
        return [
            (source, donor)
            for source in sample_ids
            for donor in sample_ids
            if source != donor
        ]
    if pairing != "derangement":
        raise ValueError(f"Unknown pairing mode {pairing!r}.")
    rng = np.random.default_rng(int(pairing_seed) + 1_000_003 * int(noise))
    donors = np.asarray(sample_ids, dtype=np.int64)
    for _ in range(10_000):
        shuffled = rng.permutation(donors)
        if all(
            int(source) != int(donor) for source, donor in zip(sample_ids, shuffled)
        ):
            return [
                (int(source), int(donor))
                for source, donor in zip(sample_ids, shuffled, strict=True)
            ]
    raise RuntimeError("Failed to construct donor derangement.")


def _write_csv(rows: list[ResultRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ResultRow.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def _median(rows: list[ResultRow], arm: str, field: str) -> float:
    return float(np.median([getattr(row, field) for row in rows if row.arm == arm]))


def _summary(rows: list[ResultRow]) -> str:
    lines = [
        "Cross-sample transplant: source A receives donor B activation content.",
        "Massive and shoulder exchange identical L1 at every matched layer×step site.",
        "",
    ]
    for arm in ARMS:
        arm_rows = [row for row in rows if row.arm == arm]
        lines.extend(
            [
                f"{arm}: n={len(arm_rows)}",
                f"  median relative_shift={_median(rows, arm, 'relative_shift'):.4f}",
                f"  median donor_projection={_median(rows, arm, 'donor_projection'):.4f}",
                f"  median donor_cosine={_median(rows, arm, 'donor_cosine'):.4f}",
                f"  median source_rmse={_median(rows, arm, 'source_rmse'):.4e}",
                f"  median donor_rmse={_median(rows, arm, 'donor_rmse'):.4e}",
                f"  donor closer fraction="
                f"{np.mean([row.donor_rmse < row.source_rmse for row in arm_rows]):.3f}",
            ]
        )
    massive_shift = _median(rows, "massive", "relative_shift")
    shoulder_shift = _median(rows, "shoulder", "relative_shift")
    massive_proj = _median(rows, "massive", "donor_projection")
    shoulder_proj = _median(rows, "shoulder", "donor_projection")
    lines.extend(
        [
            "",
            f"massive/shoulder relative-shift ratio={massive_shift / shoulder_shift:.4f}",
            f"massive/shoulder donor-projection ratio="
            f"{massive_proj / shoulder_proj if shoulder_proj != 0 else float('nan'):.4f}",
        ]
    )
    return "\n".join(lines)


def _plot(rows: list[ResultRow], path: Path, *, model: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    fields = (
        ("relative_shift", "||swap−A|| / ||B−A||"),
        ("donor_projection", "projection toward donor B"),
        ("donor_cosine", "cos(swap−A, B−A)"),
    )
    rng = np.random.default_rng(0)
    for axis, (field, title) in zip(axes, fields, strict=True):
        data = [
            np.asarray(
                [getattr(row, field) for row in rows if row.arm == arm],
                dtype=np.float64,
            )
            for arm in ARMS
        ]
        box = axis.boxplot(
            data,
            tick_labels=ARMS,
            showfliers=False,
            patch_artist=True,
            widths=0.55,
        )
        for patch, arm in zip(box["boxes"], ARMS, strict=True):
            patch.set_facecolor(ARM_COLORS[arm])
            patch.set_alpha(0.45)
        for index, (arm, values) in enumerate(zip(ARMS, data, strict=True), start=1):
            jitter = rng.normal(0, 0.045, size=len(values))
            axis.scatter(
                index + jitter,
                values,
                s=13,
                alpha=0.45,
                color=ARM_COLORS[arm],
                edgecolors="none",
            )
        if field != "relative_shift":
            axis.axhline(0.0, color="0.35", linestyle="--", linewidth=0.9)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"{model}: cross-sample activation-content transplant "
        "(same noise, matched exchange L1)",
        fontsize=11,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--samples", default="0,1,2,3")
    parser.add_argument("--noise-seeds", default="0,1,2,3")
    parser.add_argument(
        "--pairing",
        choices=("all", "derangement"),
        default="all",
        help="'all' uses every directed pair; 'derangement' uses one donor per source/noise.",
    )
    parser.add_argument("--pairing-seed", type=int, default=0)
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--embodiment-tag", default=None)
    parser.add_argument("--processor-model-name-or-path", default=None)
    parser.add_argument("--action-dim", type=int, default=None)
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
    if len(sample_ids) < 2:
        raise ValueError("Transplant requires at least two samples.")
    adapter = matched.adapter_from_args(args)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    layers = matched._dit_layers(model, args.layer_regex, config=config)
    runtime = matched.clip_runtime(adapter, config)
    skip_first_token = args.model == "groot_n17"
    need = max(sample_ids) + 1
    batches = list(adapter.iter_calibration_batches(need))
    if len(batches) != need:
        raise RuntimeError(f"Calibration produced {len(batches)} samples, need {need}.")

    rows: list[ResultRow] = []
    print(
        f"model={args.model} samples={sample_ids} noises={noise_ids} "
        f"layers={len(layers)} steps={runtime.num_steps}",
        flush=True,
    )
    for noise in noise_ids:
        baselines: dict[int, torch.Tensor] = {}
        activations: dict[int, dict[str, torch.Tensor]] = {}
        requests = {}
        keeps = {}
        for sample in sample_ids:
            request = matched._fixed_noise_request(
                adapter,
                batches[sample],
                runtime,
                noise_seed=noise,
            )
            actions, captured, _stats = all_exp._run_all(
                adapter,
                request,
                layers,
                num_steps=runtime.num_steps,
                n_tokens=runtime.n_tokens,
                std_k=args.outlier_std_k,
                skip_first_token=skip_first_token,
            )
            assert captured is not None
            full = actions[0, :, : runtime.action_dim]
            keep = (
                all_exp._valid_action_horizon(full)
                if skip_first_token
                else runtime.action_horizon
            )
            requests[sample] = request
            baselines[sample] = full[:keep]
            activations[sample] = captured
            keeps[sample] = keep
            print(
                f"  captured noise={noise} sample={sample} keep={keep}",
                flush=True,
            )

        pairs = _sample_pairs(
            sample_ids,
            noise=noise,
            pairing=args.pairing,
            pairing_seed=args.pairing_seed,
        )
        print(
            f"  noise={noise}: running {len(pairs)} directed donor pairs "
            f"(pairing={args.pairing})",
            flush=True,
        )
        for source, donor in pairs:
            keep = min(keeps[source], keeps[donor])
            source_action = baselines[source][:keep]
            donor_action = baselines[donor][:keep]
            plans = _build_plans(
                activations[source],
                activations[donor],
                std_k=args.outlier_std_k,
                skip_first_token=skip_first_token,
            )
            for arm in ARMS:
                changed_full = _run_transplant(
                    adapter,
                    requests[source],
                    layers,
                    plans[arm],
                    num_steps=runtime.num_steps,
                    n_tokens=runtime.n_tokens,
                    skip_first_token=skip_first_token,
                )
                changed = changed_full[0, :keep, : runtime.action_dim]
                score = _score(changed, source_action, donor_action)
                metrics = detail._action_metrics(changed, source_action)
                plan = plans[arm]
                row = ResultRow(
                    model=args.model,
                    noise=noise,
                    source=source,
                    donor=donor,
                    arm=arm,
                    matched_sites=plan.matched_sites,
                    skipped_sites=plan.skipped_sites,
                    exchanged_l1=plan.exchanged_l1,
                    source_component_l1=plan.source_component_l1,
                    donor_component_l1=plan.donor_component_l1,
                    source_donor_rmse=score["source_donor_rmse"],
                    source_rmse=score["source_rmse"],
                    donor_rmse=score["donor_rmse"],
                    relative_shift=score["relative_shift"],
                    donor_projection=score["donor_projection"],
                    donor_cosine=score["donor_cosine"],
                    arm_endpoint_rmse=metrics.arm_endpoint_rmse,
                    arm_mean_shift_rmse=metrics.arm_mean_shift_rmse,
                    arm_local_rmse=metrics.arm_local_rmse,
                    gripper_rmse=metrics.gripper_rmse,
                    gripper_switch_shift=metrics.gripper_switch_shift,
                )
                rows.append(row)
                print(
                    f"  n={noise} {source}->{donor} {arm}: "
                    f"rel={row.relative_shift:.3f} "
                    f"proj={row.donor_projection:+.3f} "
                    f"cos={row.donor_cosine:+.3f}",
                    flush=True,
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "transplant_results.csv"
    summary_path = args.output_dir / "summary.txt"
    plot_path = args.output_dir / "transplant.png"
    _write_csv(rows, csv_path)
    text = _summary(rows)
    summary_path.write_text(text + "\n", encoding="utf-8")
    _plot(rows, plot_path, model=args.model)
    print("\n" + text, flush=True)
    for path in (csv_path, summary_path, plot_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}.")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
