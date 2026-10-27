#!/usr/bin/env python
"""3D |layer-input| (pre input-RMSNorm) for Llama, BOS only; blue = paper massive.

Same style as /tmp/paligemma_massive_3d/layer_output_bos_blue.png /
prenorm_layer_input.png: concatenate prompts on the token axis; only local
token 0 (<bos>) is drawn; blue = |x|>100 and |x|>=1000 * layer median.

Examples::

  CUDA_VISIBLE_DEVICES=0 uv run python tools/plot_llama_prenorm_input_massive_3d.py \\
    --output /tmp/llama_massive_3d/prenorm_layer_input_bos_blue.png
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
) -> None:
    fig = plt.figure(figsize=(4.0 * ncols, 3.2 * nrows))
    for panel, (values, local_token, massive, bounds) in enumerate(layers):
        ax = fig.add_subplot(nrows, ncols, panel + 1, projection="3d")
        ax.computed_zorder = False
        tokens, channels = values.shape
        shown = np.zeros_like(values)
        bos = local_token == 0
        shown[bos] = values[bos]
        x = np.arange(channels, dtype=np.float32)
        segments, colors, widths = [], [], []
        for token in range(tokens):
            y = np.full(channels, token, dtype=np.float32)
            segments.append(np.column_stack((x, y, shown[token])))
            if bos[token]:
                colors.append((0.85, 0.15, 0.15, 0.95))
                widths.append(0.9)
            else:
                colors.append((0.75, 0.75, 0.75, 0.25))
                widths.append(0.15)
        ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=widths))
        blue = []
        for token, channel in np.argwhere(massive).tolist():
            height = float(shown[int(token), int(channel)])
            if height > 0.0:
                blue.append([[channel, token, 0.0], [channel, token, height]])
        if blue:
            ax.add_collection3d(
                Line3DCollection(blue, colors=(0.12, 0.35, 0.95, 1.0), linewidths=2.2)
            )
        ax.set_xlim(0, channels - 1)
        ax.set_ylim(0, max(tokens - 1, 1))
        zmax = float(shown.max())
        ax.set_zlim(0, zmax if zmax > 0 else 1)
        ax.view_init(elev=42, azim=125)
        ax.set_title(f"L{panel}  blue={len(blue)}", fontsize=9)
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
    p.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/llama_massive_3d/prenorm_layer_input_bos_blue.png"),
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    args = p.parse_args()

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
    # 28 layers -> 4x7
    nrows, ncols = 4, 7
    assert nrows * ncols >= n_layers

    captured: dict[int, torch.Tensor] = {}

    def make_pre(idx: int):
        def hook(_m, inputs):
            # inputs[0] = residual into input_layernorm (pre-RMSNorm layer input)
            captured[idx] = inputs[0].detach().float().cpu()

        return hook

    handles = [
        layer.input_layernorm.register_forward_pre_hook(make_pre(i))
        for i, layer in enumerate(model.model.layers)
    ]

    pieces: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    masks: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    local_ids: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    bounds = [0]
    blue_per_layer_prompt: list[dict] = []

    for prompt in PROMPTS:
        captured.clear()
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(
            device
        )
        model(input_ids=input_ids, use_cache=False)
        n_tokens = int(input_ids.shape[1])
        bounds.append(bounds[-1] + n_tokens)
        local = np.arange(n_tokens, dtype=np.int32)
        rec = {"prompt": prompt, "n_tokens": n_tokens, "layers": {}}
        for L in range(n_layers):
            values = captured[L][0].abs().numpy()  # [T, C]
            median = float(np.median(values))
            massive = (values > ABS_MIN) & (values >= MEDIAN_RATIO * median)
            pieces[L].append(values)
            masks[L].append(massive)
            local_ids[L].append(local)
            # BOS-only blue count for log
            bos_blue = int(massive[0].sum()) if n_tokens > 0 else 0
            bos_chs = np.where(massive[0])[0].tolist()
            rec["layers"][L] = {
                "median": median,
                "bos_blue": bos_blue,
                "bos_blue_channels": bos_chs,
                "bos_abs_max": float(values[0].max()),
            }
        blue_per_layer_prompt.append(rec)
        print(f"captured {prompt!r} tokens={n_tokens} total={bounds[-1]}", flush=True)

    for h in handles:
        h.remove()

    layers = []
    summary_blue = []
    for L in range(n_layers):
        values = np.concatenate(pieces[L], axis=0)
        local = np.concatenate(local_ids[L], axis=0)
        massive = np.concatenate(masks[L], axis=0)
        # count blue on drawn BOS rows only
        bos_rows = local == 0
        n_blue = int(massive[bos_rows].sum())
        summary_blue.append(n_blue)
        layers.append((values, local, massive, bounds))

    plot_grid(
        layers,
        args.output,
        nrows=nrows,
        ncols=ncols,
        title=(
            "Llama-3.2-3B layer input (pre input-RMSNorm) |activation|. "
            "Only <bos> is drawn; other tokens are 0. "
            "Blue = massive (|x|>100 and >=1000x layer median)."
        ),
    )
    print("bos blue counts by layer (sum over prompts):", summary_blue, flush=True)
    # sticky check
    sticky = [588, 1016, 1731, 3046]
    print("\n=== BOS massive channels (union over prompts) ===", flush=True)
    for L in range(n_layers):
        chs = set()
        for rec in blue_per_layer_prompt:
            chs.update(rec["layers"][L]["bos_blue_channels"])
        if chs:
            hit = sorted(set(sticky) & chs)
            print(
                f"  L{L:02d}  n={len(chs)}  sticky∩={hit}  sample={sorted(chs)[:12]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
