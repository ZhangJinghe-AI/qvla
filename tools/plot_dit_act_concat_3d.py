#!/usr/bin/env python
"""3D |activation| of pi0.5 DiT linears, one figure per linear and denoise step.

Three concatenations, each along the token axis:

* ``sample8_noise_each`` — 8 samples, a different noise for each sample
* ``sample8_noise_shared`` — the same 8 samples, one shared noise
* ``sample1_noise8`` — the first sample, 8 different noises

Channels stay in their original order. Red is the first token of each segment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Line3DCollection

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


def _plot_one(
    values: np.ndarray,
    *,
    title: str,
    path: Path,
    segment: int,
) -> None:
    tokens, channels = values.shape
    if tokens % segment != 0:
        raise RuntimeError(f"{path.name}: T={tokens} is not a multiple of {segment}.")
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False
    x = np.arange(channels, dtype=np.float32)
    segments = []
    colors = []
    peak = max(segment - 1, 1)
    cmap = cm.viridis
    for token in range(tokens):
        y = np.full(channels, token, dtype=np.float32)
        segments.append(np.column_stack((x, y, values[token])))
        rank = token % segment
        if rank == 0:
            colors.append((0.85, 0.15, 0.15, 0.95))
        else:
            colors.append(cmap(rank / peak))
    ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=0.4))
    ax.set_xlim(0, channels - 1)
    ax.set_ylim(0, max(tokens - 1, 1))
    zmax = float(values.max())
    ax.set_zlim(0, zmax if zmax > 0 else 1)
    ax.view_init(elev=42, azim=125)
    ax.set_xlabel("channel")
    ax.set_ylabel("token")
    ax.set_zlabel("|activation|")
    for edge in range(segment, tokens, segment):
        ax.plot([0, channels - 1], [edge, edge], [0, 0], color="black", linewidth=0.6)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _collect(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    runs: list[tuple[list[dict], list[int], int]],
    *,
    n_tokens: int,
    num_steps: int,
) -> dict[str, list[np.ndarray]]:
    widths = {name: int(module.weight.shape[1]) for name, module in targets}
    store: dict[str, list[list[np.ndarray]]] = {
        name: [[] for _ in range(num_steps)] for name, _module in targets
    }
    current_step: list[int | None] = [None]
    live_batch = [1]

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"{name} ran outside the denoise loop.")
            if step < 0 or step >= num_steps:
                raise RuntimeError(f"{name} step {step} outside 0..{num_steps - 1}.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} received no activation.")
            act = clipfit._as_btc(
                inputs[0].detach(),
                batch_size=live_batch[0],
                n_tokens=n_tokens,
                width=width,
            ).abs().to(dtype=torch.float32)
            if int(act.shape[0]) != live_batch[0] or int(act.shape[1]) != n_tokens:
                raise RuntimeError(
                    f"{name} step {step} shape {tuple(act.shape)} != "
                    f"({live_batch[0]}, {n_tokens}, {width})."
                )
            for sample in range(live_batch[0]):
                store[name][int(step)].append(act[sample].cpu().numpy())
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in targets]
    try:
        for observations, indices, noise_index in runs:
            live_batch[0] = len(observations)
            print(
                f"  samples={indices[0]}..{indices[-1]} noise={noise_index}",
                flush=True,
            )
            request = rmse_tool._make_request(
                adapter, observations, indices, noise_index
            )
            current_step[0] = None
            _ = rmse_tool._run_engine(adapter, request, step_setter)
    finally:
        for handle in handles:
            handle.remove()

    out: dict[str, list[np.ndarray]] = {}
    expected = sum(len(item[0]) for item in runs)
    for name, _module in targets:
        steps = []
        for step, chunks in enumerate(store[name]):
            if len(chunks) != expected:
                raise RuntimeError(
                    f"{name} step {step} collected {len(chunks)} segments, "
                    f"expected {expected}."
                )
            steps.append(np.concatenate(chunks, axis=0))
        out[name] = steps
    return out


def _save_condition(
    store: dict[str, list[np.ndarray]],
    out_dir: Path,
    *,
    segment: int,
    title_prefix: str,
) -> None:
    written = 0
    for name, steps in store.items():
        layer = matched._layer_idx(name)
        kind = matched._layer_kind(name)
        for step, values in enumerate(steps):
            path = out_dir / f"step{step:02d}" / f"layer{layer:02d}_{kind}.png"
            _plot_one(
                values,
                title=f"{title_prefix}  L{layer} {kind}  step {step}",
                path=path,
                segment=segment,
            )
            written += 1
            if written % 40 == 0:
                print(f"  plotted {written}", flush=True)
    print(f"wrote {written} figures under {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--num-noises", type=int, default=8)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    args = parser.parse_args()

    adapter = clipfit._adapter_from_args(args, max_batch_size=args.microbatch_size)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.pi05_default()
    runtime = matched.clip_runtime(adapter, config)
    targets = matched._dit_layers(model, None, config=config)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(f"expected {args.num_samples} batches, got {len(batches)}.")
    n_tokens = int(runtime.n_tokens)
    num_steps = int(runtime.num_steps)
    print(
        f"layers={len(targets)} steps={num_steps} tokens={n_tokens} "
        f"samples={args.num_samples} noises={args.num_noises}",
        flush=True,
    )
    out = Path(args.output_dir)
    indices = list(range(args.num_samples))

    print("condition: 8 samples, different noise", flush=True)
    install_per_sample_calibration_noise(
        adapter, build_seed=0, noise_ensemble_k=1, mode="per_sample"
    )
    runs = []
    for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
        chunk_idx = [item[0] for item in chunk]
        chunk_obs = [item[1] for item in chunk]
        runs.append((chunk_obs, chunk_idx, 0))
    store = _collect(
        adapter, targets, runs, n_tokens=n_tokens, num_steps=num_steps
    )
    _save_condition(
        store,
        out / "sample8_noise_each",
        segment=n_tokens,
        title_prefix="8 samples, different noise",
    )
    del store

    print("condition: 8 samples, shared noise", flush=True)
    install_per_sample_calibration_noise(
        adapter, build_seed=0, noise_ensemble_k=1, mode="global"
    )
    runs = []
    for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
        chunk_idx = [item[0] for item in chunk]
        chunk_obs = [item[1] for item in chunk]
        runs.append((chunk_obs, chunk_idx, 0))
    store = _collect(
        adapter, targets, runs, n_tokens=n_tokens, num_steps=num_steps
    )
    _save_condition(
        store,
        out / "sample8_noise_shared",
        segment=n_tokens,
        title_prefix="8 samples, shared noise",
    )
    del store

    print("condition: 1 sample, 8 noises", flush=True)
    install_per_sample_calibration_noise(
        adapter, build_seed=0, noise_ensemble_k=args.num_noises, mode="per_sample"
    )
    runs = [([batches[0]], [indices[0]], noise) for noise in range(args.num_noises)]
    store = _collect(
        adapter, targets, runs, n_tokens=n_tokens, num_steps=num_steps
    )
    _save_condition(
        store,
        out / "sample1_noise8",
        segment=n_tokens,
        title_prefix="1 sample, 8 noises",
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
