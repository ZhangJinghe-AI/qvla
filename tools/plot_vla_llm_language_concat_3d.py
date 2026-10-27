#!/usr/bin/env python
"""3D |activation| of pi0.5 LLM language tokens, samples concatenated.

Pad is dropped. Image tokens are dropped. Each sample contributes its real
language tokens, including the first token, in order. The token axis is the
concatenation of those segments. Channels stay in their original order.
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

import analyze_dit_pool_psm_clip_action_rmse as rmse_tool  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


def _linears(model) -> list[tuple[int, str, torch.nn.Module]]:
    found = []
    for index, layer in enumerate(model.paligemma_lm.layers):
        modules = {
            "qkv_proj": layer.qkv_proj,
            "o_proj": layer.o_proj,
            "gate_up_proj": layer.mlp.gate_up_proj,
            "down_proj": layer.mlp.down_proj,
        }
        for kind, module in modules.items():
            found.append((index, kind, module))
    if len(found) != 18 * len(KINDS):
        raise RuntimeError(f"expected 72 LLM linears, found {len(found)}.")
    return found


def _plot_kind(
    kind: str,
    layers: list[tuple[np.ndarray, np.ndarray, list[int]]],
    path: Path,
    *,
    region: str,
) -> None:
    fig = plt.figure(figsize=(24, 12))
    for panel, (values, local_token, bounds) in enumerate(layers):
        ax = fig.add_subplot(3, 6, panel + 1, projection="3d")
        ax.computed_zorder = False
        tokens, channels = values.shape
        x = np.arange(channels, dtype=np.float32)
        segments = []
        colors = []
        peak = max(int(local_token.max()), 1)
        cmap = cm.viridis
        for token in range(tokens):
            y = np.full(channels, token, dtype=np.float32)
            segments.append(np.column_stack((x, y, values[token])))
            rank = int(local_token[token])
            if rank == 0:
                colors.append((0.85, 0.15, 0.15, 0.9))
            else:
                colors.append(cmap(rank / peak))
        ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=0.35))
        ax.set_xlim(0, channels - 1)
        ax.set_ylim(0, max(tokens - 1, 1))
        zmax = float(values.max())
        ax.set_zlim(0, zmax if zmax > 0 else 1)
        ax.view_init(elev=42, azim=125)
        ax.set_title(f"L{panel}  T={tokens}", fontsize=9)
        ax.set_xlabel("channel", fontsize=7)
        ax.set_ylabel("token", fontsize=7)
        ax.tick_params(labelsize=6)
        for edge in bounds[1:-1]:
            ax.plot(
                [0, channels - 1],
                [edge, edge],
                [0, 0],
                color="black",
                linewidth=0.4,
            )
    token_name = "language" if region == "language" else "image"
    fig.suptitle(
        f"pi0.5 LLM {kind} {token_name} |activation|, samples concatenated. "
        f"Red = first {token_name} token of each sample.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pi05")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--microbatch-size", type=int, default=4)
    parser.add_argument("--region", choices=("language", "image"), default="language")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    args = parser.parse_args()

    adapter = clipfit._adapter_from_args(args, max_batch_size=args.microbatch_size)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    sched = adapter.engine.entry.scheduler
    n_img = int(sched.image_token_count)
    linears = _linears(model)
    pieces: dict[tuple[int, str], list[np.ndarray]] = {
        (index, kind): [] for index, kind, _module in linears
    }
    local_ids: dict[tuple[int, str], list[np.ndarray]] = {
        key: [] for key in pieces
    }
    bounds = [0]
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]

    region = args.region

    def make_hook(index: int, kind: str, width: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"L{index} {kind} received no activation.")
            lang_lens = live_lang[0]
            n_ps = live_n_ps[0]
            actual_b = len(lang_lens)
            act = inputs[0].detach()
            if int(act.shape[-1]) != width:
                raise RuntimeError(
                    f"L{index} {kind} width {int(act.shape[-1])} != {width}."
                )
            rows = int(act.numel() // width)
            if n_ps < 1 or rows % n_ps != 0:
                raise RuntimeError(
                    f"L{index} {kind} rows={rows} not divisible by n_ps={n_ps}."
                )
            batch = act.reshape(rows // n_ps, n_ps, width)[:actual_b]
            batch = batch.abs().to(dtype=torch.float32)
            for sample, lang_len in enumerate(lang_lens):
                if lang_len < 1 or n_img + lang_len > n_ps:
                    raise RuntimeError(
                        f"lang_len={lang_len} incompatible with n_img={n_img}, n_ps={n_ps}."
                    )
                if region == "language":
                    block = batch[sample, n_img : n_img + lang_len]
                else:
                    block = batch[sample, :n_img]
                pieces[(index, kind)].append(block.cpu().numpy())
                local_ids[(index, kind)].append(
                    np.arange(int(block.shape[0]), dtype=np.int32)
                )
            return None

        return hook

    handles = []
    for index, kind, module in linears:
        width = int(getattr(module, "weight").shape[1])
        handles.append(module.register_forward_pre_hook(make_hook(index, kind, width)))

    install_per_sample_calibration_noise(adapter, build_seed=0, noise_ensemble_k=1)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(f"expected {args.num_samples} batches, got {len(batches)}.")
    print(f"samples={len(batches)} n_img={n_img}", flush=True)
    try:
        seen_batches = 0
        for chunk in rmse_tool._chunks(list(enumerate(batches)), args.microbatch_size):
            indices = [item[0] for item in chunk]
            observations = [item[1] for item in chunk]
            print(f"[{region}] samples={indices[0]}..{indices[-1]}", flush=True)
            request = rmse_tool._make_request(adapter, observations, indices, noise_index=0)
            lang_lens = [int(v) for v in request.lang_lens.tolist()]
            live_lang[0] = lang_lens
            live_n_ps[0] = int(sched._bucket_n_per_sample(max(lang_lens)))
            before = len(pieces[(0, "qkv_proj")])
            _ = rmse_tool._run_engine(adapter, request, lambda _step: None)
            added = pieces[(0, "qkv_proj")][before:]
            if len(added) != len(lang_lens):
                raise RuntimeError(
                    f"qkv hook ran {len(added)} times, expected {len(lang_lens)}."
                )
            segment = n_img if region == "image" else None
            for length in lang_lens:
                bounds.append(bounds[-1] + (n_img if segment is not None else length))
            seen_batches += len(lang_lens)
    finally:
        for handle in handles:
            handle.remove()
    if seen_batches != args.num_samples:
        raise RuntimeError(f"collected {seen_batches} samples, expected {args.num_samples}.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "sample_bounds.npy", np.asarray(bounds, dtype=np.int32))
    for kind in KINDS:
        layers = []
        for index in range(18):
            values = np.concatenate(pieces[(index, kind)], axis=0)
            local = np.concatenate(local_ids[(index, kind)], axis=0)
            if values.shape[0] != bounds[-1] or local.shape[0] != bounds[-1]:
                raise RuntimeError(
                    f"L{index} {kind} tokens {values.shape[0]} != {bounds[-1]}."
                )
            layers.append((values, local, bounds))
            np.savez_compressed(out / f"layer{index:02d}_{kind}.npz", values=values, local_token=local)
        _plot_kind(kind, layers, out / f"{kind}.png", region=region)
        pieces_of_kind = [(index, kind) for index in range(18)]
        for key in pieces_of_kind:
            pieces[key].clear()
            local_ids[key].clear()
        layers.clear()
    print(
        f"concatenated {region} tokens={bounds[-1]} bounds={bounds}",
        flush=True,
    )


if __name__ == "__main__":
    main()
