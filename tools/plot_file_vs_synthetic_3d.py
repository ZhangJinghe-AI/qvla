#!/usr/bin/env python
"""Compare |activation| 3D: file rollout vs synthetic (random image/state).

Paired prompts: the N file samples' task_descriptions are reused as the
synthetic prompts (same N prompts on both sides).

LLM: one figure per layer — 4 kinds × 2 cols (file | synthetic) = 8 panels.
DiT: one figure per (layer, kind) — num_steps × 2 cols (file | synthetic).
"""

from __future__ import annotations

import argparse
import gc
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
from qvla.adapters.pi05.calibration import _iter_synthetic_batches  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
LLM_REGIONS = ("image", "language", "all")


def _llm_linears(model) -> list[tuple[int, str, torch.nn.Module]]:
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
    return found


def _dit_linears(model) -> list[tuple[int, str, torch.nn.Module]]:
    found = []
    for index, layer in enumerate(model.expert_stack.layers):
        modules = {
            "qkv_proj": layer.qkv_proj,
            "o_proj": layer.o_proj,
            "gate_up_proj": layer.mlp.gate_up_proj,
            "down_proj": layer.mlp.down_proj,
        }
        for kind, module in modules.items():
            found.append((index, kind, module))
    return found


def _downsample(values: np.ndarray, *, token_stride: int, channel_stride: int) -> np.ndarray:
    t_s = max(int(token_stride), 1)
    c_s = max(int(channel_stride), 1)
    return values[::t_s, ::c_s]


def _plot_surface(
    ax,
    values: np.ndarray,
    *,
    title: str,
    zmax: float,
    bounds: list[int] | None,
    segment: int | None,
) -> None:
    tokens, channels = values.shape
    if tokens < 1 or channels < 1:
        ax.set_title(title + " (empty)", fontsize=8)
        return
    x = np.arange(channels, dtype=np.float32)
    segments = []
    colors = []
    cmap = cm.viridis
    if bounds is not None and len(bounds) >= 2:
        local = np.empty(tokens, dtype=np.int32)
        # bounds are in original token units; after downsample they no longer match.
        # Color by normalized token index instead when downsampled.
        peak = max(tokens - 1, 1)
        for token in range(tokens):
            y = np.full(channels, token, dtype=np.float32)
            segments.append(np.column_stack((x, y, values[token])))
            colors.append(cmap(token / peak))
        edge_color = "black"
        # Approximate sample separators after uniform token stride: keep relative positions.
        n_samp = max(len(bounds) - 1, 1)
        for s in range(1, n_samp):
            edge = int(round(s * tokens / n_samp))
            if 0 < edge < tokens:
                ax.plot(
                    [0, channels - 1],
                    [edge, edge],
                    [0, 0],
                    color=edge_color,
                    linewidth=0.35,
                )
    else:
        peak = max((segment - 1) if segment else tokens - 1, 1)
        for token in range(tokens):
            y = np.full(channels, token, dtype=np.float32)
            segments.append(np.column_stack((x, y, values[token])))
            if segment is not None:
                rank = token % max(segment, 1)
                if rank == 0:
                    colors.append((0.85, 0.15, 0.15, 0.9))
                else:
                    colors.append(cmap(rank / peak))
            else:
                colors.append(cmap(token / peak))
        if segment is not None:
            for edge in range(segment, tokens, segment):
                ax.plot(
                    [0, channels - 1],
                    [edge, edge],
                    [0, 0],
                    color="black",
                    linewidth=0.35,
                )
    ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=0.45))
    ax.set_xlim(0, max(channels - 1, 1))
    ax.set_ylim(0, max(tokens - 1, 1))
    ax.set_zlim(0, zmax if zmax > 0 else 1.0)
    ax.view_init(elev=28, azim=135)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("ch", fontsize=7)
    ax.set_ylabel("tok", fontsize=7)
    ax.tick_params(labelsize=6)


def _capture(
    *,
    adapter,
    llm_linears: list[tuple[int, str, torch.nn.Module]],
    dit_linears: list[tuple[int, str, torch.nn.Module]],
    observations: list[dict],
    sample_indices: list[int],
    n_img: int,
    n_tokens: int,
    num_steps: int,
    label: str,
    llm_regions: tuple[str, ...],
) -> tuple[
    dict[str, dict[tuple[int, str], np.ndarray]],
    dict[str, list[int]],
    dict[tuple[int, str], list[list[np.ndarray]]],
    list[dict],
]:
    """Capture LLM (by region) and DiT (per step) abs activations."""
    llm_pieces: dict[str, dict[tuple[int, str], list[np.ndarray]]] = {
        r: {(i, k): [] for i, k, _ in llm_linears} for r in llm_regions
    }
    dit_store: dict[tuple[int, str], list[list[np.ndarray]]] = {
        (i, k): [[] for _ in range(num_steps)] for i, k, _ in dit_linears
    }
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]
    current_step: list[int | None] = [None]
    llm_bounds: dict[str, list[int]] = {r: [0] for r in llm_regions}
    stats: list[dict] = []

    def make_llm_hook(index: int, kind: str, width: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"LLM L{index} {kind} bad input")
            lang_lens = live_lang[0]
            n_ps = live_n_ps[0]
            actual_b = len(lang_lens)
            act = inputs[0].detach()
            rows = int(act.numel() // width)
            batch = act.reshape(rows // n_ps, n_ps, width)[:actual_b].abs().float()
            for sample, lang_len in enumerate(lang_lens):
                blocks = {
                    "image": batch[sample, :n_img],
                    "language": batch[sample, n_img : n_img + lang_len],
                    "all": batch[sample, : n_img + lang_len],
                }
                for region in llm_regions:
                    llm_pieces[region][(index, kind)].append(blocks[region].cpu().numpy())
            return None

        return hook

    def make_dit_hook(index: int, kind: str, width: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"DiT L{index} {kind} bad input")
            step = current_step[0]
            if step is None:
                raise RuntimeError(f"DiT L{index} {kind} fired outside denoise")
            act = clipfit._as_btc(
                inputs[0].detach(), batch_size=1, n_tokens=n_tokens, width=width
            ).abs().float()
            dit_store[(index, kind)][int(step)].append(act[0].cpu().numpy())
            return None

        return hook

    handles = []
    for index, kind, module in llm_linears:
        handles.append(
            module.register_forward_pre_hook(
                make_llm_hook(index, kind, int(module.weight.shape[1]))
            )
        )
    for index, kind, module in dit_linears:
        handles.append(
            module.register_forward_pre_hook(
                make_dit_hook(index, kind, int(module.weight.shape[1]))
            )
        )

    sched = adapter.engine.entry.scheduler

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    try:
        for local_i, (obs, sid) in enumerate(zip(observations, sample_indices)):
            print(f"[{label}] sample local={local_i} noise_id={sid}", flush=True)
            request = rmse_tool._make_request(adapter, [obs], [sid], noise_index=0)
            lang_len = int(request.lang_lens.tolist()[0])
            live_lang[0] = [lang_len]
            live_n_ps[0] = int(sched._bucket_n_per_sample(lang_len))
            key0 = (llm_linears[0][0], llm_linears[0][1])
            region0 = llm_regions[0]
            before = len(llm_pieces[region0][key0])
            current_step[0] = None
            _ = rmse_tool._run_engine(adapter, request, step_setter)
            added = llm_pieces[region0][key0][before:]
            if len(added) != 1:
                raise RuntimeError(f"LLM hook fired {len(added)} times, expected 1.")
            for region in llm_regions:
                seg_t = int(llm_pieces[region][key0][before].shape[0])
                llm_bounds[region].append(llm_bounds[region][-1] + seg_t)
            for key in dit_store:
                for s in range(num_steps):
                    if len(dit_store[key][s]) != local_i + 1:
                        raise RuntimeError(
                            f"DiT {key} step {s} has {len(dit_store[key][s])} "
                            f"chunks, expected {local_i + 1}"
                        )
            stats.append(
                {
                    "group": label,
                    "local_i": local_i,
                    "noise_id": sid,
                    "lang_len": lang_len,
                    "task": str(obs.get("task_description", ""))[:80],
                }
            )
    finally:
        for handle in handles:
            handle.remove()

    llm_out: dict[str, dict[tuple[int, str], np.ndarray]] = {}
    for region in llm_regions:
        llm_out[region] = {}
        for key, chunks in llm_pieces[region].items():
            arr = np.concatenate(chunks, axis=0)
            if int(arr.shape[0]) != llm_bounds[region][-1]:
                raise RuntimeError(
                    f"{region} {key} tokens {arr.shape[0]} != {llm_bounds[region][-1]}"
                )
            llm_out[region][key] = arr
    return llm_out, llm_bounds, dit_store, stats


def _plot_llm(
    *,
    layers: list[int],
    file_acts: dict[tuple[int, str], np.ndarray],
    synth_acts: dict[tuple[int, str], np.ndarray],
    file_bounds: list[int],
    synth_bounds: list[int],
    region: str,
    per_group: int,
    out_dir: Path,
    dpi: int,
    token_stride: int,
    channel_stride: int,
    logprint,
) -> None:
    llm_dir = out_dir / "llm" / region
    llm_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "llm" / region / "amax_summary.txt"
    with summary.open("w", encoding="utf-8") as f:
        f.write("layer\tkind\tfile_amax\tsynth_amax\tratio_synth_over_file\n")
        for layer in layers:
            for kind in KINDS:
                fa = float(file_acts[(layer, kind)].max())
                sa = float(synth_acts[(layer, kind)].max())
                ratio = sa / fa if fa > 0 else float("nan")
                f.write(f"{layer}\t{kind}\t{fa:.6g}\t{sa:.6g}\t{ratio:.4f}\n")
    logprint(f"wrote {summary}")

    for layer in layers:
        fig = plt.figure(figsize=(16, 20))
        for row, kind in enumerate(KINDS):
            file_v = _downsample(
                file_acts[(layer, kind)],
                token_stride=token_stride,
                channel_stride=channel_stride,
            )
            synth_v = _downsample(
                synth_acts[(layer, kind)],
                token_stride=token_stride,
                channel_stride=channel_stride,
            )
            zmax = float(max(float(file_v.max()), float(synth_v.max()), 1e-6))
            for col, (vals, bounds, tag, raw) in enumerate(
                (
                    (file_v, file_bounds, "file", file_acts[(layer, kind)]),
                    (synth_v, synth_bounds, "synthetic", synth_acts[(layer, kind)]),
                )
            ):
                ax = fig.add_subplot(4, 2, row * 2 + col + 1, projection="3d")
                _plot_surface(
                    ax,
                    vals,
                    title=(
                        f"{kind} | {tag}  amax={float(raw.max()):.3g}  z={zmax:.3g}"
                    ),
                    zmax=zmax,
                    bounds=bounds,
                    segment=None,
                )
        fig.suptitle(
            f"LLM L{layer} |act| ({region})  4×2: kinds × (file|synthetic)  "
            f"paired prompts×{per_group}  shared zmax/row",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = llm_dir / f"layer{layer:02d}_file_vs_synthetic.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logprint(f"wrote {path}")
        gc.collect()


def _plot_dit(
    *,
    dit_linears: list[tuple[int, str, torch.nn.Module]],
    layers: set[int],
    file_store: dict[tuple[int, str], list[list[np.ndarray]]],
    synth_store: dict[tuple[int, str], list[list[np.ndarray]]],
    num_steps: int,
    per_group: int,
    out_dir: Path,
    dpi: int,
    token_stride: int,
    channel_stride: int,
    logprint,
) -> None:
    dit_dir = out_dir / "dit"
    dit_dir.mkdir(parents=True, exist_ok=True)
    summary = dit_dir / "amax_summary.txt"
    with summary.open("w", encoding="utf-8") as f:
        f.write("layer\tkind\tstep\tfile_amax\tsynth_amax\tratio_synth_over_file\n")
        for index, kind, _ in dit_linears:
            if index not in layers:
                continue
            for step in range(num_steps):
                file_v = np.concatenate(file_store[(index, kind)][step], axis=0)
                synth_v = np.concatenate(synth_store[(index, kind)][step], axis=0)
                fa = float(file_v.max())
                sa = float(synth_v.max())
                ratio = sa / fa if fa > 0 else float("nan")
                f.write(f"{index}\t{kind}\t{step}\t{fa:.6g}\t{sa:.6g}\t{ratio:.4f}\n")
    logprint(f"wrote {summary}")

    for index, kind, _ in dit_linears:
        if index not in layers:
            continue
        fig = plt.figure(figsize=(14, 2.6 * num_steps))
        for step in range(num_steps):
            file_raw = np.concatenate(file_store[(index, kind)][step], axis=0)
            synth_raw = np.concatenate(synth_store[(index, kind)][step], axis=0)
            seg = int(file_store[(index, kind)][step][0].shape[0])
            file_v = _downsample(
                file_raw, token_stride=token_stride, channel_stride=channel_stride
            )
            synth_v = _downsample(
                synth_raw, token_stride=token_stride, channel_stride=channel_stride
            )
            seg_ds = max(seg // max(token_stride, 1), 1)
            zmax = float(max(float(file_v.max()), float(synth_v.max()), 1e-6))
            for col, (vals, tag, raw) in enumerate(
                ((file_v, "file", file_raw), (synth_v, "synthetic", synth_raw))
            ):
                ax = fig.add_subplot(num_steps, 2, step * 2 + col + 1, projection="3d")
                _plot_surface(
                    ax,
                    vals,
                    title=(
                        f"step{step} | {tag}  amax={float(raw.max()):.3g}  z={zmax:.3g}"
                    ),
                    zmax=zmax,
                    bounds=None,
                    segment=seg_ds,
                )
        fig.suptitle(
            f"DiT L{index} {kind} |act|  {num_steps}×2 steps×(file|synthetic)  "
            f"paired prompts×{per_group}  shared zmax/row",
            fontsize=12,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        path = dit_dir / f"layer{index:02d}_{kind}_file_vs_synthetic.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logprint(f"wrote {path}")
        gc.collect()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument("--per-group", type=int, default=4)
    p.add_argument(
        "--llm-regions",
        type=str,
        default="image,all",
        help="Comma list subset of image,language,all.",
    )
    p.add_argument("--llm-layers", type=str, default="0,4,8,12,16")
    p.add_argument("--dit-layers", type=str, default="0,4,8,12,16")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--params-dtype", default="bfloat16")
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument("--synthetic-seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--token-stride", type=int, default=1)
    p.add_argument("--channel-stride", type=int, default=2)
    args = p.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"

    def logprint(msg: str) -> None:
        print(msg, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    n = int(args.per_group)
    llm_regions = tuple(x.strip() for x in args.llm_regions.split(",") if x.strip())
    for r in llm_regions:
        if r not in LLM_REGIONS:
            raise ValueError(f"unknown llm region {r!r}")

    ns = argparse.Namespace(
        model="pi05",
        checkpoint=args.checkpoint,
        calibration_data=args.calibration_data,
        device=args.device,
        params_dtype=args.params_dtype,
    )
    adapter = clipfit._adapter_from_args(ns, max_batch_size=1)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1, mode="reproducible"
    )

    config = QVLAConfig.for_model_kind("pi05")
    runtime = matched.clip_runtime(adapter, config)
    num_steps = int(runtime.num_steps)
    n_tokens = int(runtime.n_tokens)
    n_img = int(adapter.engine.entry.scheduler.image_token_count)

    file_obs = list(adapter.iter_calibration_batches(n))
    if len(file_obs) != n:
        raise RuntimeError(f"file calibration returned {len(file_obs)}, expected {n}.")
    # Pair prompts: synthetic reuses the exact same N real prompts.
    paired_prompts = [str(obs.get("task_description", "")) for obs in file_obs]
    if any(not p for p in paired_prompts):
        raise RuntimeError(f"file samples missing task_description: {paired_prompts!r}")
    synth_obs = list(
        _iter_synthetic_batches(
            n,
            state_dim=int(adapter.cfg.state_dim),
            seed=args.synthetic_seed,
            prompts=paired_prompts,
        )
    )
    for i in range(n):
        if str(synth_obs[i]["task_description"]) != paired_prompts[i]:
            raise RuntimeError("synthetic prompt mismatch against paired file prompt.")

    llm_linears = _llm_linears(model)
    dit_linears = _dit_linears(model)
    n_llm_layers = len({i for i, _, _ in llm_linears})
    n_dit_layers = len({i for i, _, _ in dit_linears})
    logprint(
        f"checkpoint={args.checkpoint}\n"
        f"calibration_data={args.calibration_data}\n"
        f"paired_prompts ({n}):\n"
        + "\n".join(f"  [{i}] {p}" for i, p in enumerate(paired_prompts))
        + "\n"
        f"per_group={n} llm_regions={llm_regions} "
        f"n_img={n_img} dit_steps={num_steps} dit_tokens={n_tokens}\n"
        f"llm_layers={n_llm_layers} dit_layers={n_dit_layers} "
        f"stride tok={args.token_stride} ch={args.channel_stride} dpi={args.dpi}"
    )

    file_ids = list(range(n))
    synth_ids = list(range(1000, 1000 + n))

    file_llm, file_bounds, file_dit, file_stats = _capture(
        adapter=adapter,
        llm_linears=llm_linears,
        dit_linears=dit_linears,
        observations=file_obs,
        sample_indices=file_ids,
        n_img=n_img,
        n_tokens=n_tokens,
        num_steps=num_steps,
        label="file",
        llm_regions=llm_regions,
    )
    synth_llm, synth_bounds, synth_dit, synth_stats = _capture(
        adapter=adapter,
        llm_linears=llm_linears,
        dit_linears=dit_linears,
        observations=synth_obs,
        sample_indices=synth_ids,
        n_img=n_img,
        n_tokens=n_tokens,
        num_steps=num_steps,
        label="synthetic",
        llm_regions=llm_regions,
    )

    stats_path = out / "sample_stats.txt"
    with stats_path.open("w", encoding="utf-8") as f:
        f.write("group\tlocal_i\tnoise_id\tlang_len\ttask\n")
        for row in file_stats + synth_stats:
            f.write(
                f"{row['group']}\t{row['local_i']}\t{row['noise_id']}\t"
                f"{row['lang_len']}\t{row['task']}\n"
            )
            logprint(
                f"  {row['group']}[{row['local_i']}] lang={row['lang_len']} | {row['task']}"
            )
    logprint(f"wrote {stats_path}")

    if args.llm_layers.strip() == "all":
        llm_layers = sorted({i for i, _, _ in llm_linears})
    else:
        llm_layers = [int(x) for x in args.llm_layers.split(",") if x.strip()]
    if args.dit_layers.strip() == "all":
        dit_layer_set = {i for i, _, _ in dit_linears}
    else:
        dit_layer_set = {int(x) for x in args.dit_layers.split(",") if x.strip()}

    for region in llm_regions:
        _plot_llm(
            layers=llm_layers,
            file_acts=file_llm[region],
            synth_acts=synth_llm[region],
            file_bounds=file_bounds[region],
            synth_bounds=synth_bounds[region],
            region=region,
            per_group=n,
            out_dir=out,
            dpi=args.dpi,
            token_stride=args.token_stride,
            channel_stride=args.channel_stride,
            logprint=logprint,
        )

    _plot_dit(
        dit_linears=dit_linears,
        layers=dit_layer_set,
        file_store=file_dit,
        synth_store=synth_dit,
        num_steps=num_steps,
        per_group=n,
        out_dir=out,
        dpi=args.dpi,
        token_stride=args.token_stride,
        channel_stride=args.channel_stride,
        logprint=logprint,
    )

    done = out / "DONE"
    done.write_text("ok\n", encoding="utf-8")
    logprint(f"DONE -> {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
