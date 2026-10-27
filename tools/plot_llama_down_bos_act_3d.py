#!/usr/bin/env python
"""3D |o_proj / down_proj input| for Llama; BOS-only or all tokens.

Prompts concatenated on the token axis. Blue overlay = paper massive
(|x|>100 and |x|>=1000 * layer median over full T×C).

Examples::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/plot_llama_down_bos_act_3d.py \\
    --site o --bos-only \\
    --output /tmp/llama_massive_3d/o_bos_act_blue.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = Path("/data/share/Llama-3.2-3B")
ABS_MIN = 100.0
MEDIAN_RATIO = 1000.0
PROMPTS = [
    "The capital of France is Paris.",
    "Hello world",
    "1 + 1 = 2. Please solve this.",
    "A quick brown fox jumps over the lazy dog. Then it sleeps.",
    "Massive activations are rare but very large",
    "Yesterday I walked to the store, bought milk, and came home.",
]


def plot_grid(
    layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]],
    path: Path,
    *,
    nrows: int,
    ncols: int,
    title: str,
    bos_only: bool,
) -> None:
    BOS_COLOR = (0.95, 0.05, 0.75, 0.98) if not bos_only else (0.85, 0.15, 0.15, 0.95)
    OTHER_COLOR = (0.55, 0.55, 0.55, 0.35)
    MASSIVE_COLOR = (0.12, 0.35, 0.95, 1.0)

    fig = plt.figure(figsize=(4.0 * ncols, 3.2 * nrows))
    for panel, (values, local_token, massive, bounds) in enumerate(layers):
        ax = fig.add_subplot(nrows, ncols, panel + 1, projection="3d")
        ax.computed_zorder = False
        tokens, channels = values.shape
        bos = local_token == 0
        if bos_only:
            shown = np.zeros_like(values)
            shown[bos] = values[bos]
        else:
            shown = values
        x = np.arange(channels, dtype=np.float32)
        segments_other, widths_other = [], []
        segments_bos, widths_bos = [], []
        for token in range(tokens):
            y = np.full(channels, token, dtype=np.float32)
            seg = np.column_stack((x, y, shown[token]))
            if bos[token]:
                segments_bos.append(seg)
                widths_bos.append(1.15 if not bos_only else 0.9)
            elif not bos_only:
                segments_other.append(seg)
                widths_other.append(0.35)
            else:
                # bos_only: still draw zero rows faintly for axis extent
                segments_other.append(seg)
                widths_other.append(0.15)
        if segments_other:
            ax.add_collection3d(
                Line3DCollection(
                    segments_other,
                    colors=[OTHER_COLOR if not bos_only else (0.75, 0.75, 0.75, 0.2)]
                    * len(segments_other),
                    linewidths=widths_other,
                )
            )
        if segments_bos:
            ax.add_collection3d(
                Line3DCollection(
                    segments_bos,
                    colors=[BOS_COLOR] * len(segments_bos),
                    linewidths=widths_bos,
                )
            )
        blue = []
        n_blue_bos = 0
        for token, channel in np.argwhere(massive).tolist():
            height = float(shown[int(token), int(channel)])
            if height > 0.0:
                blue.append([[channel, token, 0.0], [channel, token, height]])
                if bos[int(token)]:
                    n_blue_bos += 1
        if blue:
            ax.add_collection3d(
                Line3DCollection(blue, colors=MASSIVE_COLOR, linewidths=2.2)
            )
        ax.set_xlim(0, channels - 1)
        ax.set_ylim(0, max(tokens - 1, 1))
        zmax = float(shown.max())
        ax.set_zlim(0, zmax if zmax > 0 else 1)
        ax.view_init(elev=42, azim=125)
        ax.set_title(f"L{panel}  blue={len(blue)} (bos={n_blue_bos})", fontsize=8)
        ax.set_xlabel("channel", fontsize=7)
        ax.set_ylabel("token", fontsize=7)
        ax.tick_params(labelsize=6)
        for edge in bounds[1:-1]:
            ax.plot(
                [0, channels - 1],
                [edge - 0.5, edge - 0.5],
                [0, 0],
                color="black",
                linewidth=0.4,
            )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}", flush=True)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--site", choices=("o", "down"), default="down")
    p.add_argument(
        "--bos-only",
        action="store_true",
        help="Only draw BOS (|x|); other tokens zeroed.",
    )
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    args = p.parse_args()
    if args.output is None:
        tag = "bos" if args.bos_only else "all"
        args.output = Path(f"/tmp/llama_massive_3d/{args.site}_{tag}_act_blue.png")

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, add_bos_token=False, add_eos_token=False, use_fast=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.config.use_cache = False
    n_layers = len(model.model.layers)
    nrows, ncols = 4, 7

    captured: dict[int, torch.Tensor] = {}

    def make_pre(idx: int):
        def hook(_m, inputs):
            captured[idx] = inputs[0].detach().float().cpu()

        return hook

    handles = []
    for i, layer in enumerate(model.model.layers):
        mod = layer.self_attn.o_proj if args.site == "o" else layer.mlp.down_proj
        handles.append(mod.register_forward_pre_hook(make_pre(i)))

    pieces: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    masks: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    local_ids: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    bounds = [0]

    for prompt in PROMPTS:
        captured.clear()
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(
            device
        )
        model(input_ids=input_ids, use_cache=False)
        n_tokens = int(input_ids.shape[1])
        bounds.append(bounds[-1] + n_tokens)
        local = np.arange(n_tokens, dtype=np.int32)
        for L in range(n_layers):
            values = captured[L][0].abs().numpy()
            median = float(np.median(values))
            massive = (values > ABS_MIN) & (values >= MEDIAN_RATIO * median)
            pieces[L].append(values)
            masks[L].append(massive)
            local_ids[L].append(local)
        print(f"captured {prompt!r} tokens={n_tokens} total={bounds[-1]}", flush=True)

    for h in handles:
        h.remove()

    site_name = "o_proj" if args.site == "o" else "down_proj"
    layers = []
    print(f"\n=== BOS {site_name} |x| stats ===", flush=True)
    print(
        f"{'L':>3} {'blue':>5} {'bos_max':>10} {'bos_med':>10} {'bos_p99':>10} "
        f"{'max/med':>10} {'top2_ids':>20}",
        flush=True,
    )
    for L in range(n_layers):
        values = np.concatenate(pieces[L], axis=0)
        local = np.concatenate(local_ids[L], axis=0)
        massive = np.concatenate(masks[L], axis=0)
        layers.append((values, local, massive, bounds))

        bos = values[local == 0]
        bos_blue = massive[local == 0]
        n_blue = int(bos_blue.sum())
        bos_max = float(bos.max())
        bos_med = float(np.median(bos))
        bos_p99 = float(np.percentile(bos, 99))
        mean_abs = bos.mean(axis=0)
        top2 = np.argsort(-mean_abs)[:2]
        print(
            f"{L:3d} {n_blue:5d} {bos_max:10.2f} {bos_med:10.4f} {bos_p99:10.2f} "
            f"{bos_max / max(bos_med, 1e-12):10.1f} {list(map(int, top2))!s:>20}",
            flush=True,
        )

    if args.bos_only:
        title = (
            f"Llama-3.2-3B {site_name} input |activation|. "
            "Only <bos> is drawn; other tokens are 0. "
            "Blue = massive (|x|>100 and >=1000x layer median)."
        )
    else:
        title = (
            f"Llama-3.2-3B {site_name} input |activation| (all tokens). "
            "Magenta = <bos>; gray = other tokens; "
            "blue overlay = massive (|x|>100 and >=1000x layer median)."
        )
    plot_grid(
        layers,
        args.output,
        nrows=nrows,
        ncols=ncols,
        title=title,
        bos_only=args.bos_only,
    )


if __name__ == "__main__":
    main()
