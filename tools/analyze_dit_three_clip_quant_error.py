#!/usr/bin/env python
"""Per-layer, per-step clip energy and NVFP4 error for three DiT clip rules.

Thresholds are fit on the calibration samples, then the same samples are
clipped and quantized. Activation values are not stored.

Rules
-----
sched_all
    Every channel uses ``min(amax, mean + k·std)``. ``k`` goes from 3.0 at
    step 0 to 3.25 at the last step.
sched_mad
    Same ``k``. Only channels whose hard amax exceeds
    ``median + 3·1.4826·MAD`` use that threshold. The rest keep amax.
output_budget
    Fixed ``k=3``. A channel keeps ``mean+3·std`` only while greedy
    predicted linear-output energy stays within 0.001 of the layer energy.

Metrics, pooled over the 120 samples at that layer and step
-----------------------------------------------------------
clip_rel_mse
    ``||x - clip(x)||^2 / ||x||^2``
quant_vs_clip_rel_mse
    ``||Q(clip(x)) - clip(x)||^2 / ||clip(x)||^2``
quant_vs_x_rel_mse
    ``||Q(clip(x)) - x||^2 / ||x||^2``

``Q`` is dynamic NVFP4 with block size 16, one global scale per sample.
``quant_only`` is the same quantizer with no clip.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_pool_psm_clip_action_rmse as rmse_tool  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import (  # noqa: E402
    scheduled_outlier_std_k,
    select_clip_by_output_energy,
    select_outlier_channels,
    std_k_schedule_bounds,
)
from qvla.core.quantize import nvfp4_quantize_activation  # noqa: E402

METHODS = ("sched_all", "sched_mad", "output_budget")
GROUP_SIZE = 16
STD_K = 3.0
STD_K_DOWN = 0.0
STD_K_UP = 0.25
BUDGET = 1e-3


def _candidate(stream: clipfit._GpuWelford, std_k: float) -> torch.Tensor:
    if stream.n < 2 or stream.mean is None or stream.m2 is None or stream.amax is None:
        raise RuntimeError(f"clip fit needs >= 2 tokens, got T={stream.n}.")
    std = (stream.m2 / stream.n).clamp_min(0.0).sqrt()
    out = torch.minimum(stream.amax, stream.mean + float(std_k) * std)
    if not bool(torch.isfinite(out).all().item()):
        raise RuntimeError("clip candidate is not finite.")
    return out


def _sched_k(step: int, num_steps: int) -> float:
    start, end = std_k_schedule_bounds(STD_K, STD_K_DOWN, STD_K_UP)
    return scheduled_outlier_std_k(start, end, step=step, num_steps=num_steps)


def _run_pass(adapter, targets, batches, *, n_tokens: int, microbatch: int, on_act, label: str) -> None:
    widths = {
        name: int(getattr(module, "weight").shape[1]) for name, module in targets
    }
    current_step: list[int | None] = [None]
    live_batch: list[int] = [1]

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            act = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=live_batch[0],
                n_tokens=n_tokens,
                width=width,
            )
            on_act(name, int(step), act)
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [
        module.register_forward_pre_hook(make_hook(name)) for name, module in targets
    ]
    pairs = list(enumerate(batches))
    try:
        for chunk in rmse_tool._chunks(pairs, microbatch):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            live_batch[0] = len(observations)
            print(
                f"[{label}] samples={indices[0]}..{indices[-1]}",
                flush=True,
            )
            request = rmse_tool._make_request(
                adapter, observations, indices, noise_index=0
            )
            current_step[0] = None
            _ = rmse_tool._run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()


def _zeros(device: torch.device) -> torch.Tensor:
    return torch.zeros((), device=device, dtype=torch.float64)


def _ratio(num: float, den: float, *, name: str) -> float:
    if not (den > 0.0):
        raise RuntimeError(f"{name} denominator is {den}.")
    return num / den


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    args = parser.parse_args()
    if args.num_samples < 1:
        raise ValueError(f"num-samples must be >= 1, got {args.num_samples}.")

    adapter = clipfit._adapter_from_args(args, max_batch_size=args.microbatch_size)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.pi05_default()
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, None, config=config)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"expected {args.num_samples} batches, got {len(batches)}."
        )
    install_per_sample_calibration_noise(
        adapter, build_seed=0, noise_ensemble_k=1
    )
    num_steps = int(runtime.num_steps)
    print(
        f"layers={len(targets)} steps={num_steps} samples={len(batches)} "
        f"tokens={runtime.n_tokens}",
        flush=True,
    )

    streams: dict[str, dict[int, clipfit._GpuWelford]] = {
        name: {step: clipfit._GpuWelford() for step in range(num_steps)}
        for name, _module in targets
    }

    def on_welford(name: str, step: int, act: torch.Tensor) -> None:
        flat = act.reshape(-1, act.shape[-1]).abs()
        streams[name][step].update(flat)

    print("pass 1: mean, std, amax", flush=True)
    _run_pass(
        adapter,
        targets,
        batches,
        n_tokens=runtime.n_tokens,
        microbatch=args.microbatch_size,
        on_act=on_welford,
        label="welford",
    )

    sched_tau: dict[str, dict[int, torch.Tensor]] = {}
    mad_tau: dict[str, dict[int, torch.Tensor]] = {}
    budget_candidate: dict[str, dict[int, torch.Tensor]] = {}
    weight_energy: dict[str, torch.Tensor] = {}
    for name, module in targets:
        weight = getattr(module, "weight").detach().to(dtype=torch.float32).cpu()
        weight_energy[name] = weight.square().sum(dim=0)
        sched_tau[name] = {}
        mad_tau[name] = {}
        budget_candidate[name] = {}
        for step in range(num_steps):
            stream = streams[name][step]
            if stream.mean is None or stream.m2 is None or stream.amax is None:
                raise RuntimeError(f"{name} step {step} has no statistics.")
            stream.mean = stream.mean.detach().cpu()
            stream.m2 = stream.m2.detach().cpu()
            stream.amax = stream.amax.detach().cpu()
            pooled = _candidate(stream, _sched_k(step, num_steps))
            sched_tau[name][step] = pooled
            selected, _, _, _ = select_outlier_channels(stream.amax, "mad")
            mad_tau[name][step] = torch.where(selected, pooled, stream.amax)
            budget_candidate[name][step] = _candidate(stream, STD_K)

    tail_sq: dict[str, dict[int, torch.Tensor]] = {
        name: {
            step: torch.zeros_like(budget_candidate[name][step])
            for step in range(num_steps)
        }
        for name, _module in targets
    }
    tail_count = {
        name: {step: 0 for step in range(num_steps)} for name, _module in targets
    }

    def on_tail(name: str, step: int, act: torch.Tensor) -> None:
        flat = act.reshape(-1, act.shape[-1]).abs().to(dtype=torch.float32)
        tau = budget_candidate[name][step].to(device=flat.device, dtype=torch.float32)
        excess = (flat - tau).clamp_min(0)
        tail_sq[name][step] += excess.square().sum(dim=0).cpu()
        tail_count[name][step] += int(flat.shape[0])

    print("pass 2: output-budget tail", flush=True)
    _run_pass(
        adapter,
        targets,
        batches,
        n_tokens=runtime.n_tokens,
        microbatch=args.microbatch_size,
        on_act=on_tail,
        label="tail",
    )

    budget_tau: dict[str, dict[int, torch.Tensor]] = {}
    for name, _module in targets:
        budget_tau[name] = {}
        energy = weight_energy[name]
        for step in range(num_steps):
            stream = streams[name][step]
            count = tail_count[name][step]
            if count < 1 or stream.mean is None or stream.m2 is None or stream.amax is None:
                raise RuntimeError(f"{name} step {step} collected no tail tokens.")
            ex2 = (stream.m2 / stream.n).clamp_min(0) + stream.mean.square()
            tail_mse = tail_sq[name][step] / count
            budget_tau[name][step] = select_clip_by_output_energy(
                stream.amax,
                budget_candidate[name][step],
                energy * ex2,
                energy * tail_mse,
                relative_budget=BUDGET,
            )

    tables = {
        "sched_all": sched_tau,
        "sched_mad": mad_tau,
        "output_budget": budget_tau,
    }
    device = torch.device(args.device)
    gpu_tau = {
        method: {
            name: {
                step: tables[method][name][step].to(device=device, dtype=torch.float32)
                for step in range(num_steps)
            }
            for name, _module in targets
        }
        for method in METHODS
    }

    stats: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for name, _module in targets:
        stats[name] = {}
        for step in range(num_steps):
            stats[name][step] = {
                key: _zeros(device)
                for key in (
                    "x2",
                    "n_elem",
                    "quant_only",
                    "clip_delta2",
                    "q_vs_clip2",
                    "q_vs_x2",
                    "clip2",
                    "n_clip",
                )
            }
            # Per-method numerators live beside the shared x2.
            for method in METHODS:
                for key in ("clip_delta2", "q_vs_clip2", "q_vs_x2", "clip2", "n_clip"):
                    stats[name][step][f"{method}:{key}"] = _zeros(device)

    def on_metrics(name: str, step: int, act: torch.Tensor) -> None:
        x = act.to(dtype=torch.float32)
        batch = int(x.shape[0])
        slot = stats[name][step]
        slot["x2"] += x.square().sum(dtype=torch.float64)
        slot["n_elem"] += x.new_tensor(x.numel(), dtype=torch.float64)
        q_raw = nvfp4_quantize_activation(
            x, group_size=GROUP_SIZE, num_samples=batch
        )
        slot["quant_only"] += (q_raw - x).square().sum(dtype=torch.float64)
        for method in METHODS:
            tau = gpu_tau[method][name][step].view(1, 1, -1)
            clipped = x.clamp(min=-tau, max=tau)
            q = nvfp4_quantize_activation(
                clipped, group_size=GROUP_SIZE, num_samples=batch
            )
            slot[f"{method}:clip_delta2"] += (x - clipped).square().sum(dtype=torch.float64)
            slot[f"{method}:q_vs_clip2"] += (q - clipped).square().sum(dtype=torch.float64)
            slot[f"{method}:q_vs_x2"] += (q - x).square().sum(dtype=torch.float64)
            slot[f"{method}:clip2"] += clipped.square().sum(dtype=torch.float64)
            slot[f"{method}:n_clip"] += (x.abs() > tau).sum(dtype=torch.float64)

    print("pass 3: clip energy and NVFP4 error", flush=True)
    _run_pass(
        adapter,
        targets,
        batches,
        n_tokens=runtime.n_tokens,
        microbatch=args.microbatch_size,
        on_act=on_metrics,
        label="metrics",
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "per_layer_step.csv"
    fields = [
        "layer_name",
        "layer",
        "kind",
        "step",
        "method",
        "k",
        "channels",
        "clipped_channels",
        "clipped_channel_frac",
        "elements",
        "clipped_elements",
        "clipped_elem_frac",
        "clip_rel_mse",
        "quant_vs_clip_rel_mse",
        "quant_vs_x_rel_mse",
        "sum_x2",
        "sum_clip_delta2",
        "sum_q_vs_clip2",
        "sum_q_vs_x2",
        "sum_clip2",
    ]
    rows: list[dict[str, object]] = []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, _module in targets:
            layer = matched._layer_idx(name)
            kind = matched._layer_kind(name)
            for step in range(num_steps):
                slot = stats[name][step]
                x2 = float(slot["x2"].item())
                n_elem = float(slot["n_elem"].item())
                amax = streams[name][step].amax
                if amax is None:
                    raise RuntimeError(f"{name} step {step} is missing amax.")
                quant_only = _ratio(float(slot["quant_only"].item()), x2, name="quant_only")
                base = {
                    "layer_name": name,
                    "layer": layer,
                    "kind": kind,
                    "step": step,
                    "method": "quant_only",
                    "k": "",
                    "channels": int(amax.numel()),
                    "clipped_channels": 0,
                    "clipped_channel_frac": 0.0,
                    "elements": int(n_elem),
                    "clipped_elements": 0,
                    "clipped_elem_frac": 0.0,
                    "clip_rel_mse": 0.0,
                    "quant_vs_clip_rel_mse": quant_only,
                    "quant_vs_x_rel_mse": quant_only,
                    "sum_x2": x2,
                    "sum_clip_delta2": 0.0,
                    "sum_q_vs_clip2": float(slot["quant_only"].item()),
                    "sum_q_vs_x2": float(slot["quant_only"].item()),
                    "sum_clip2": x2,
                }
                writer.writerow(base)
                rows.append(base)
                for method in METHODS:
                    tau = tables[method][name][step]
                    clipped_channels = int((tau < amax).sum().item())
                    channels = int(amax.numel())
                    n_clip = float(slot[f"{method}:n_clip"].item())
                    clip_delta2 = float(slot[f"{method}:clip_delta2"].item())
                    q_vs_clip2 = float(slot[f"{method}:q_vs_clip2"].item())
                    q_vs_x2 = float(slot[f"{method}:q_vs_x2"].item())
                    clip2 = float(slot[f"{method}:clip2"].item())
                    k_value = (
                        f"{_sched_k(step, num_steps):.6g}"
                        if method != "output_budget"
                        else f"{STD_K:.6g}"
                    )
                    record = {
                        "layer_name": name,
                        "layer": layer,
                        "kind": kind,
                        "step": step,
                        "method": method,
                        "k": k_value,
                        "channels": channels,
                        "clipped_channels": clipped_channels,
                        "clipped_channel_frac": clipped_channels / channels,
                        "elements": int(n_elem),
                        "clipped_elements": int(n_clip),
                        "clipped_elem_frac": n_clip / n_elem,
                        "clip_rel_mse": _ratio(clip_delta2, x2, name="clip"),
                        "quant_vs_clip_rel_mse": _ratio(
                            q_vs_clip2, clip2, name="quant_vs_clip"
                        ),
                        "quant_vs_x_rel_mse": _ratio(q_vs_x2, x2, name="quant_vs_x"),
                        "sum_x2": x2,
                        "sum_clip_delta2": clip_delta2,
                        "sum_q_vs_clip2": q_vs_clip2,
                        "sum_q_vs_x2": q_vs_x2,
                        "sum_clip2": clip2,
                    }
                    writer.writerow(record)
                    rows.append(record)
    print(f"wrote {path}", flush=True)

    summary_path = out / "by_kind_step.csv"
    summary_fields = [
        "kind",
        "step",
        "method",
        "layers",
        "clipped_channel_frac",
        "clipped_elem_frac",
        "clip_rel_mse",
        "quant_vs_clip_rel_mse",
        "quant_vs_x_rel_mse",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        kinds = []
        for name, _module in targets:
            kind = matched._layer_kind(name)
            if kind not in kinds:
                kinds.append(kind)
        for kind in kinds:
            for step in range(num_steps):
                for method in ("quant_only", *METHODS):
                    chosen = [
                        row
                        for row in rows
                        if row["kind"] == kind
                        and row["step"] == step
                        and row["method"] == method
                    ]
                    if not chosen:
                        raise RuntimeError(
                            f"missing summary rows for {kind} step {step} {method}."
                        )
                    # Re-aggregate from the stored per-layer sums via the ratios
                    # weighted by elements / energy already reduced per layer.
                    # Channel fraction is the unweighted mean across layers.
                    writer.writerow(
                        {
                            "kind": kind,
                            "step": step,
                            "method": method,
                            "layers": len(chosen),
                            "clipped_channel_frac": sum(
                                float(row["clipped_channel_frac"]) for row in chosen
                            )
                            / len(chosen),
                            "clipped_elem_frac": sum(
                                float(row["clipped_elements"]) for row in chosen
                            )
                            / sum(float(row["elements"]) for row in chosen),
                            "clip_rel_mse": _ratio(
                                sum(float(row["sum_clip_delta2"]) for row in chosen),
                                sum(float(row["sum_x2"]) for row in chosen),
                                name="clip",
                            ),
                            "quant_vs_clip_rel_mse": _ratio(
                                sum(float(row["sum_q_vs_clip2"]) for row in chosen),
                                sum(float(row["sum_clip2"]) for row in chosen),
                                name="quant_vs_clip",
                            ),
                            "quant_vs_x_rel_mse": _ratio(
                                sum(float(row["sum_q_vs_x2"]) for row in chosen),
                                sum(float(row["sum_x2"]) for row in chosen),
                                name="quant_vs_x",
                            ),
                        }
                    )
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
