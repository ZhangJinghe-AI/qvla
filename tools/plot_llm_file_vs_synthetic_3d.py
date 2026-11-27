#!/usr/bin/env python
"""Compare LLM |activation| 3D: file (rollout) vs synthetic (random) samples.

For each layer, 4 kinds × 2 columns (file | synthetic). Each panel concatenates
``--per-group`` samples. Z-axis is shared across the two columns so scale
differences are visible. Pad tokens are dropped.

One forward pass stores image / language / all regions; plots are written under
``output_dir/<region>/llm/``.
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
from qvla.adapters.pi05.calibration import _iter_synthetic_batches  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.calibration.prompts import load_prompt_list  # noqa: E402

KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
REGIONS = ("image", "language", "all")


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


def _plot_surface(ax, values: np.ndarray, *, title: str, zmax: float, bounds: list[int]) -> None:
    tokens, channels = values.shape
    x = np.arange(channels, dtype=np.float32)
    segments = []
    colors = []
    cmap = cm.viridis
    local = np.empty(tokens, dtype=np.int32)
    for a, b in zip(bounds[:-1], bounds[1:]):
        local[a:b] = np.arange(b - a, dtype=np.int32)
    peak = max(int(local.max()) if tokens else 1, 1)
    for token in range(tokens):
        y = np.full(channels, token, dtype=np.float32)
        segments.append(np.column_stack((x, y, values[token])))
        rank = int(local[token])
        if rank == 0:
            colors.append((0.85, 0.15, 0.15, 0.9))
        else:
            colors.append(cmap(rank / peak))
    ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=0.3))
    ax.set_xlim(0, max(channels - 1, 1))
    ax.set_ylim(0, max(tokens - 1, 1))
    ax.set_zlim(0, zmax if zmax > 0 else 1.0)
    ax.view_init(elev=42, azim=125)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("ch", fontsize=6)
    ax.set_ylabel("tok", fontsize=6)
    ax.tick_params(labelsize=5)
    for edge in bounds[1:-1]:
        ax.plot(
            [0, channels - 1],
            [edge, edge],
            [0, 0],
            color="black",
            linewidth=0.35,
        )


def _capture_group(
    *,
    adapter,
    linears: list[tuple[int, str, torch.nn.Module]],
    observations: list[dict],
    sample_indices: list[int],
    n_img: int,
    label: str,
) -> tuple[
    dict[str, dict[tuple[int, str], np.ndarray]],
    dict[str, list[int]],
    list[dict],
]:
    """One forward set; return region->{(L,kind)->(T,C)}, region->bounds, stats."""
    pieces: dict[str, dict[tuple[int, str], list[np.ndarray]]] = {
        r: {(index, kind): [] for index, kind, _ in linears} for r in REGIONS
    }
    live_lang: list[list[int]] = [[]]
    live_n_ps = [0]
    bounds: dict[str, list[int]] = {r: [0] for r in REGIONS}
    stats: list[dict] = []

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
                blocks = {
                    "image": batch[sample, :n_img],
                    "language": batch[sample, n_img : n_img + lang_len],
                    "all": batch[sample, : n_img + lang_len],
                }
                for region, block in blocks.items():
                    pieces[region][(index, kind)].append(block.cpu().numpy())
            return None

        return hook

    handles = []
    for index, kind, module in linears:
        width = int(module.weight.shape[1])
        handles.append(module.register_forward_pre_hook(make_hook(index, kind, width)))

    sched = adapter.engine.entry.scheduler
    try:
        for local_i, (obs, sid) in enumerate(zip(observations, sample_indices)):
            print(f"[{label}] sample local={local_i} noise_id={sid}", flush=True)
            request = rmse_tool._make_request(adapter, [obs], [sid], noise_index=0)
            lang_len = int(request.lang_lens.tolist()[0])
            live_lang[0] = [lang_len]
            live_n_ps[0] = int(sched._bucket_n_per_sample(lang_len))
            before = len(pieces["all"][(0, "qkv_proj")])
            _ = rmse_tool._run_engine(adapter, request, lambda _step: None)
            added = pieces["all"][(0, "qkv_proj")][before:]
            if len(added) != 1:
                raise RuntimeError(f"qkv hook fired {len(added)} times, expected 1.")
            for region in REGIONS:
                seg_t = int(pieces[region][(0, "qkv_proj")][before].shape[0])
                bounds[region].append(bounds[region][-1] + seg_t)
            stats.append(
                {
                    "group": label,
                    "local_i": local_i,
                    "noise_id": sid,
                    "lang_len": lang_len,
                    "tokens_all": int(added[0].shape[0]),
                    "qkv_L0_amax_all": float(added[0].max()),
                    "qkv_L0_mean_all": float(added[0].mean()),
                    "task": str(obs.get("task_description", ""))[:80],
                }
            )
    finally:
        for handle in handles:
            handle.remove()

    out: dict[str, dict[tuple[int, str], np.ndarray]] = {}
    for region in REGIONS:
        out[region] = {}
        for key, chunks in pieces[region].items():
            if len(chunks) != len(observations):
                raise RuntimeError(
                    f"{region} {key} got {len(chunks)} chunks, expected {len(observations)}."
                )
            arr = np.concatenate(chunks, axis=0)
            if int(arr.shape[0]) != bounds[region][-1]:
                raise RuntimeError(
                    f"{region} {key} tokens {arr.shape[0]} != {bounds[region][-1]}."
                )
            out[region][key] = arr
    return out, bounds, stats


def _plot_layers(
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
    logprint,
) -> None:
    llm_dir = out_dir / region / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / region / "amax_summary.txt"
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
        fig = plt.figure(figsize=(12, 16))
        for row, kind in enumerate(KINDS):
            file_v = file_acts[(layer, kind)]
            synth_v = synth_acts[(layer, kind)]
            zmax = float(max(float(file_v.max()), float(synth_v.max()), 1e-6))
            for col, (vals, bounds, tag) in enumerate(
                (
                    (file_v, file_bounds, "file"),
                    (synth_v, synth_bounds, "synthetic"),
                )
            ):
                ax = fig.add_subplot(4, 2, row * 2 + col + 1, projection="3d")
                _plot_surface(
                    ax,
                    vals,
                    title=(
                        f"L{layer} {kind} {tag}  T={vals.shape[0]}  "
                        f"amax={float(vals.max()):.4g}  zmax={zmax:.4g}"
                    ),
                    zmax=zmax,
                    bounds=bounds,
                )
        fig.suptitle(
            f"LLM L{layer} |act| ({region}): "
            f"left=file×{per_group}, right=synthetic×{per_group}  (shared zmax/row)",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = llm_dir / f"layer{layer:02d}_file_vs_synthetic.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        logprint(f"wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument("--per-group", type=int, default=4, help="Samples per group.")
    p.add_argument(
        "--regions",
        type=str,
        default="image,language,all",
        help="Comma list subset of image,language,all.",
    )
    p.add_argument(
        "--llm-layers",
        type=str,
        default="0,4,8,12,16",
        help="Comma list or 'all'.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--params-dtype", default="bfloat16")
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument("--synthetic-seed", type=int, default=0)
    p.add_argument(
        "--synthetic-prompts",
        default="calvin_abc_d",
        help="Prompt set name under qvla.calibration.prompt_sets.",
    )
    p.add_argument("--dpi", type=int, default=110)
    args = p.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"

    def logprint(msg: str) -> None:
        print(msg, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    n = int(args.per_group)
    if n < 1:
        raise ValueError("--per-group must be >= 1")
    plot_regions = [x.strip() for x in args.regions.split(",") if x.strip()]
    for r in plot_regions:
        if r not in REGIONS:
            raise ValueError(f"unknown region {r!r}; expected one of {REGIONS}")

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

    file_obs = list(adapter.iter_calibration_batches(n))
    if len(file_obs) != n:
        raise RuntimeError(f"file calibration returned {len(file_obs)}, expected {n}.")
    synth_obs = list(
        _iter_synthetic_batches(
            n,
            state_dim=int(adapter.cfg.state_dim),
            seed=args.synthetic_seed,
            prompts=load_prompt_list(args.synthetic_prompts),
        )
    )
    linears = _linears(model)
    n_img = int(adapter.engine.entry.scheduler.image_token_count)
    logprint(
        f"checkpoint={args.checkpoint}\n"
        f"calibration_data={args.calibration_data}\n"
        f"per_group={n} regions={plot_regions} n_img={n_img} "
        f"state_dim={adapter.cfg.state_dim}"
    )

    file_ids = list(range(n))
    synth_ids = list(range(1000, 1000 + n))

    file_acts, file_bounds, file_stats = _capture_group(
        adapter=adapter,
        linears=linears,
        observations=file_obs,
        sample_indices=file_ids,
        n_img=n_img,
        label="file",
    )
    synth_acts, synth_bounds, synth_stats = _capture_group(
        adapter=adapter,
        linears=linears,
        observations=synth_obs,
        sample_indices=synth_ids,
        n_img=n_img,
        label="synthetic",
    )

    stats_path = out / "sample_stats.txt"
    with stats_path.open("w", encoding="utf-8") as f:
        f.write(
            "group\tlocal_i\tnoise_id\tlang_len\ttokens_all\t"
            "qkv_L0_amax_all\tqkv_L0_mean_all\ttask\n"
        )
        for row in file_stats + synth_stats:
            f.write(
                f"{row['group']}\t{row['local_i']}\t{row['noise_id']}\t"
                f"{row['lang_len']}\t{row['tokens_all']}\t"
                f"{row['qkv_L0_amax_all']:.6g}\t{row['qkv_L0_mean_all']:.6g}\t"
                f"{row['task']}\n"
            )
    logprint(f"wrote {stats_path}")
    for row in file_stats + synth_stats:
        logprint(
            f"  {row['group']}[{row['local_i']}] lang={row['lang_len']} "
            f"T={row['tokens_all']} L0_qkv_amax={row['qkv_L0_amax_all']:.4g} "
            f"mean={row['qkv_L0_mean_all']:.4g} | {row['task']}"
        )

    if args.llm_layers.strip() == "all":
        layers = list(range(18))
    else:
        layers = [int(x) for x in args.llm_layers.split(",") if x.strip() != ""]

    for region in plot_regions:
        _plot_layers(
            layers=layers,
            file_acts=file_acts[region],
            synth_acts=synth_acts[region],
            file_bounds=file_bounds[region],
            synth_bounds=synth_bounds[region],
            region=region,
            per_group=n,
            out_dir=out,
            dpi=args.dpi,
            logprint=logprint,
        )

    done = out / "DONE"
    done.write_text("ok\n", encoding="utf-8")
    logprint(f"DONE -> {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
