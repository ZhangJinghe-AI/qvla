#!/usr/bin/env python
"""Token×channel 3D |activation| before/after pack act_clip (pi0.5).

LLM: one figure per layer, 4 kinds × (before|after) side-by-side.
DiT: one figure per linear, 10 denoise steps × (before|after).

Uses calibrated ``rotation.act_clip`` from a pack; model stays FP.
"""

from __future__ import annotations

import argparse
import gc
import re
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
import analyze_dit_pool_psm_clip_action_rmse as screen  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.build.calibration_noise import install_per_sample_calibration_noise  # noqa: E402
from qvla.core.pack import Pack  # noqa: E402
LLM_KINDS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def _layer_idx(name: str) -> int:
    m = _LAYER_RE.search(name)
    if m is None:
        raise ValueError(f"no layer index in {name!r}")
    return int(m.group(1))


def _kind(name: str) -> str:
    for k in LLM_KINDS:
        if name.endswith(k) or name.endswith(f"mlp.{k}"):
            return k
    raise ValueError(f"unknown kind in {name!r}")


def _apply_clip(abs_btc: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
    """``abs_btc`` is (B,T,C) abs activations; ``clip`` is (C,) or (steps,C)."""
    if clip.ndim == 1:
        c = clip.to(device=abs_btc.device, dtype=abs_btc.dtype).view(1, 1, -1)
        return torch.minimum(abs_btc, c)
    raise ValueError(f"expected 1D clip for this call, got {tuple(clip.shape)}")


def _plot_surface(
    ax,
    values: np.ndarray,
    *,
    title: str,
    zmax: float,
    segment: int | None,
) -> None:
    tokens, channels = values.shape
    x = np.arange(channels, dtype=np.float32)
    segments = []
    colors = []
    cmap = cm.viridis
    peak = max((segment - 1) if segment else tokens - 1, 1)
    for token in range(tokens):
        y = np.full(channels, token, dtype=np.float32)
        segments.append(np.column_stack((x, y, values[token])))
        if segment is not None:
            rank = token % segment
            if rank == 0:
                colors.append((0.85, 0.15, 0.15, 0.9))
            else:
                colors.append(cmap(rank / peak))
        else:
            colors.append(cmap(token / peak))
    ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=0.25))
    ax.set_xlim(0, max(channels - 1, 1))
    ax.set_ylim(0, max(tokens - 1, 1))
    ax.set_zlim(0, zmax if zmax > 0 else 1.0)
    ax.view_init(elev=42, azim=125)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("ch", fontsize=6)
    ax.set_ylabel("tok", fontsize=6)
    ax.tick_params(labelsize=5)
    if segment is not None:
        for edge in range(segment, tokens, segment):
            ax.plot(
                [0, channels - 1],
                [edge, edge],
                [0, 0],
                color="black",
                linewidth=0.35,
            )


def _concat_samples(chunks: list[np.ndarray]) -> tuple[np.ndarray, int]:
    if not chunks:
        raise RuntimeError("empty activation chunks")
    seg = int(chunks[0].shape[0])
    for c in chunks:
        if int(c.shape[0]) != seg:
            # LLM padded length may match; DiT should be fixed horizon
            pass
    return np.concatenate(chunks, axis=0), seg


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration-data", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--build-seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument(
        "--llm-layers",
        type=str,
        default="all",
        help="Comma list or 'all'.",
    )
    p.add_argument(
        "--dit-layers",
        type=str,
        default="all",
        help="Comma list or 'all'.",
    )
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"

    def logprint(msg: str) -> None:
        print(msg, flush=True)
        with log.open("a") as f:
            f.write(msg + "\n")

    pack = Pack.load(args.pack, map_location="cpu")
    clips: dict[str, torch.Tensor] = {}
    for name, lp in pack.layers.items():
        ac = lp.rotation.act_clip
        if ac is None or ac.numel() == 0:
            raise RuntimeError(f"{name} has empty act_clip")
        clips[name] = ac.detach().float().cpu()

    adapter = clipfit._adapter_from_args(
        argparse.Namespace(
            model="pi05",
            checkpoint=args.checkpoint,
            calibration_data=args.calibration_data,
            device="cuda",
            params_dtype="bfloat16",
        ),
        max_batch_size=1,
    )
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1, mode="reproducible"
    )
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) < args.num_samples:
        raise RuntimeError(f"need {args.num_samples} samples, got {len(batches)}")
    indices = list(range(args.num_samples))
    num_steps = int(pack.config.dit.num_steps)
    runtime = matched.clip_runtime(adapter, pack.config)
    n_tokens = int(runtime.n_tokens)
    logprint(
        f"pack={args.pack}\nsamples={args.num_samples} dit_steps={num_steps} "
        f"dit_n_tokens={n_tokens} clip_layers={len(clips)}"
    )

    llm_names = sorted(
        [n for n in clips if n.startswith("paligemma_lm.")],
        key=lambda n: (_layer_idx(n), LLM_KINDS.index(_kind(n))),
    )
    dit_names = sorted(
        [n for n in clips if n.startswith("expert_stack.")],
        key=lambda n: (_layer_idx(n), LLM_KINDS.index(_kind(n))),
    )

    def parse_layers(spec: str, names: list[str]) -> set[int]:
        if spec.strip() == "all":
            return {_layer_idx(n) for n in names}
        return {int(x) for x in spec.split(",") if x.strip() != ""}

    llm_keep = parse_layers(args.llm_layers, llm_names)
    dit_keep = parse_layers(args.dit_layers, dit_names)
    llm_names = [n for n in llm_names if _layer_idx(n) in llm_keep]
    dit_names = [n for n in dit_names if _layer_idx(n) in dit_keep]
    targets = []
    name_to_mod = dict(model.named_modules())
    for name in llm_names + dit_names:
        if name not in name_to_mod:
            raise RuntimeError(f"module missing: {name}")
        targets.append((name, name_to_mod[name]))

    # Collect abs activations: LLM name -> list[(T,C)], DiT name -> list[list[(T,C)]] per step
    llm_store: dict[str, list[np.ndarray]] = {n: [] for n in llm_names}
    dit_store: dict[str, list[list[np.ndarray]]] = {
        n: [[] for _ in range(num_steps)] for n in dit_names
    }
    current_step: list[int | None] = [None]
    widths = {n: int(m.weight.shape[1]) for n, m in targets}

    def make_hook(name: str):
        width = widths[name]
        is_dit = name.startswith("expert_stack.")

        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} bad input")
            x = inputs[0].detach()
            if is_dit:
                step = current_step[0]
                if step is None:
                    raise RuntimeError(f"{name} outside denoise")
                act = clipfit._as_btc(
                    x, batch_size=1, n_tokens=n_tokens, width=width
                ).abs().float()
                dit_store[name][int(step)].append(act[0].cpu().numpy())
            else:
                # LLM: (rows, C) or (B,T,C) — take first sample rows
                flat = x.reshape(-1, width).abs().float()
                # engine may pad batch; with B=1 take all rows as one sample sequence
                llm_store[name].append(flat.cpu().numpy())
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in targets]
    try:
        for i in indices:
            logprint(f"[capture] sample {i}")
            for n in llm_names:
                # one append per sample
                pass
            before_counts = {n: len(llm_store[n]) for n in llm_names}
            request = screen._make_request(adapter, [batches[i]], [i], 0)
            current_step[0] = None
            _ = screen._run_engine(adapter, request, step_setter)
            for n in llm_names:
                if len(llm_store[n]) != before_counts[n] + 1:
                    raise RuntimeError(
                        f"{n} fired {len(llm_store[n]) - before_counts[n]} times"
                    )
            for n in dit_names:
                for s in range(num_steps):
                    if len(dit_store[n][s]) != i + 1:
                        raise RuntimeError(
                            f"{n} step {s} has {len(dit_store[n][s])} chunks, "
                            f"expected {i + 1}"
                        )
    finally:
        for h in handles:
            h.remove()

    logprint("[plot] LLM figures")
    llm_dir = out / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted({_layer_idx(n) for n in llm_names})
    for layer in layers:
        fig = plt.figure(figsize=(12, 16))
        for row, kind in enumerate(LLM_KINDS):
            name = f"paligemma_lm.layers.{layer}.mlp.{kind}" if kind in (
                "gate_up_proj",
                "down_proj",
            ) else f"paligemma_lm.layers.{layer}.{kind}"
            # gate_up/down use mlp. prefix
            if kind in ("gate_up_proj", "down_proj"):
                name = f"paligemma_lm.layers.{layer}.mlp.{kind}"
            else:
                name = f"paligemma_lm.layers.{layer}.{kind}"
            if name not in llm_store:
                raise RuntimeError(f"missing {name}")
            raw, seg = _concat_samples(llm_store[name])
            clip = clips[name].numpy()
            if clip.ndim != 1 or clip.shape[0] != raw.shape[1]:
                raise RuntimeError(
                    f"{name} clip {clip.shape} vs act C={raw.shape[1]}"
                )
            clipped = np.minimum(raw, clip.reshape(1, -1))
            # Independent z-scale per panel: each uses its own max so the
            # post-clip bulk shape is visible (shared zmax hides it).
            for col, (vals, tag) in enumerate(((raw, "before"), (clipped, "after"))):
                ax = fig.add_subplot(4, 2, row * 2 + col + 1, projection="3d")
                zmax = float(max(float(vals.max()), 1e-6))
                _plot_surface(
                    ax,
                    vals,
                    title=f"L{layer} {kind} {tag}  zmax={zmax:.4g}",
                    zmax=zmax,
                    segment=seg,
                )
        fig.suptitle(
            f"LLM layer {layer}: |act| token×channel, 8 samples concat "
            f"(before|after clip)",
            fontsize=12,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = llm_dir / f"layer{layer:02d}_four_linears.png"
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        logprint(f"wrote {path}")

    logprint("[plot] DiT figures")
    dit_dir = out / "dit"
    dit_dir.mkdir(parents=True, exist_ok=True)
    for name in dit_names:
        layer = _layer_idx(name)
        kind = _kind(name)
        clip_tab = clips[name]
        if clip_tab.ndim != 2 or int(clip_tab.shape[0]) != num_steps:
            raise RuntimeError(
                f"{name} expected act_clip ({num_steps}, C), got {tuple(clip_tab.shape)}"
            )
        fig = plt.figure(figsize=(10, 28))
        for step in range(num_steps):
            raw, seg = _concat_samples(dit_store[name][step])
            c = clip_tab[step].numpy()
            if c.shape[0] != raw.shape[1]:
                raise RuntimeError(f"{name} step {step} C mismatch")
            clipped = np.minimum(raw, c.reshape(1, -1))
            for col, (vals, tag) in enumerate(((raw, "before"), (clipped, "after"))):
                ax = fig.add_subplot(num_steps, 2, step * 2 + col + 1, projection="3d")
                zmax = float(max(float(vals.max()), 1e-6))
                _plot_surface(
                    ax,
                    vals,
                    title=f"step{step} {tag}  zmax={zmax:.4g}",
                    zmax=zmax,
                    segment=seg,
                )
        fig.suptitle(
            f"DiT L{layer} {kind}: 10 steps × before|after, 8 samples concat",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        path = dit_dir / f"layer{layer:02d}_{kind}.png"
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        logprint(f"wrote {path}")
        gc.collect()

    done = out / "DONE"
    done.write_text("ok\n", encoding="utf-8")
    logprint(f"DONE -> {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
