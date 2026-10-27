"""Tiny demo: overlay (fake) attention heatmaps on a real image, side-by-side.

Run:
  python tools/demo_attn_heatmap_overlay.py
  # -> /tmp/demo_attn_heatmap_overlay.png

By default uses /tmp/demo_real_scene.jpg (download a photo there first if missing).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from PIL import Image


def load_image(path: Path, size: int = 224) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    # center-crop to square then resize (ViT-style)
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
    return np.asarray(img).astype(np.float32) / 255.0


def gaussian_blob(grid_hw: tuple[int, int], cy: float, cx: float, sigma: float) -> np.ndarray:
    gh, gw = grid_hw
    ys = np.linspace(0, 1, gh)[:, None]
    xs = np.linspace(0, 1, gw)[None, :]
    g = np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * sigma**2))
    g = g / (g.sum() + 1e-12)
    return g.astype(np.float32)


def attn_entropy(attn: np.ndarray) -> float:
    p = attn.reshape(-1)
    p = p / (p.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum())


def overlay_heatmap(img: np.ndarray, attn_grid: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Upsample attn to image size and blend with a hot colormap."""
    h, w = img.shape[:2]
    # nearest upsample of patch grid
    gh, gw = attn_grid.shape
    ys = (np.linspace(0, gh - 1, h)).astype(int)
    xs = (np.linspace(0, gw - 1, w)).astype(int)
    heat = attn_grid[ys][:, xs]
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-12)

    cmap = plt.get_cmap("jet")
    colored = cmap(Normalize(0, 1)(heat))[..., :3]  # RGB
    out = (1 - alpha) * img + alpha * colored
    return np.clip(out, 0, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, default=Path("/tmp/demo_real_scene.jpg"))
    p.add_argument("--out", type=Path, default=Path("/tmp/demo_attn_heatmap_overlay.png"))
    args = p.parse_args()

    if not args.image.is_file():
        raise SystemExit(f"missing image: {args.image}")

    img = load_image(args.image)

    # Fake attentions on a 14x14 patch grid (like ViT-style image tokens)
    grid = (14, 14)
    # focused: tight blob on a salient object region
    attn_focus = gaussian_blob(grid, cy=0.42, cx=0.55, sigma=0.07)
    # dispersed: after "clip", attention spreads
    attn_spread = (
        0.40 * gaussian_blob(grid, cy=0.42, cx=0.55, sigma=0.16)
        + 0.35 * gaussian_blob(grid, cy=0.70, cx=0.30, sigma=0.14)
        + 0.25 * np.ones(grid, dtype=np.float32) / (grid[0] * grid[1])
    )
    attn_spread = attn_spread / attn_spread.sum()

    left = overlay_heatmap(img, attn_focus)
    right = overlay_heatmap(img, attn_spread)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    axes[0].imshow(img)
    axes[0].set_title("image (real)")
    axes[0].axis("off")

    axes[1].imshow(left)
    axes[1].set_title(f"no-clip (entropy={attn_entropy(attn_focus):.2f})")
    axes[1].axis("off")

    axes[2].imshow(right)
    axes[2].set_title(f"clip image tokens (entropy={attn_entropy(attn_spread):.2f})")
    axes[2].axis("off")

    fig.suptitle(
        "Demo: attention overlay on real photo — heatmap still synthetic; higher entropy ≈ more dispersed",
        fontsize=10,
    )
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"wrote {args.out}  (image={args.image})")


if __name__ == "__main__":
    main()
