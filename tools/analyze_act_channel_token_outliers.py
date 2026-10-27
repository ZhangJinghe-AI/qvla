#!/usr/bin/env python
"""Locate activation outlier channels and classify which tokens cause them.

For target LLM linears matching ``--layer-regex`` (one or many), runs
calibration samples, then for each linear:

* writes a scatter of per-channel outlier clip % (all channels)
* for the worst ``--top-channels`` (by ``--top-by amax`` or ``clip``), prints
  a report and keeps the existing per-channel scatter / image-patch plots

Token labels::

    image[<cam>] | task | state | action_prompt | lang_pad

Outlier rule (matches QVLA adaptive act_clip; pick exactly one method)::

    tip / rest from --fit-tokens (default image_lang_pad)::
          image (pi05): tip=image, rest=task/state/action; lang_pad is in
            neither and does **not** floor a_j (same as adapter (tip, rest))
          image (groot): tip=image, rest=complement (pad floors; adapter
            returns a single mask)
          image_lang_pad: tip=image+lang_pad, rest=complement
          all: every token, no rest floor
    A) κ × P_β:  tip_thr = κ · P_β(|x_tip|)
    B) mean+k·std: tip_thr = μ + k · σ  (|x_tip|; population std)
    a_j = min(max(|x_tip|), tip_thr)
    a_j = max(a_j, max(|x_rest|))   # rest floor only; ignored tokens excluded
    outlier iff |x| > a_j   # pad can still clip at runtime

Default: ``--outlier-kappa/--outlier-std-k/--outlier-bulk-percentile`` are all
``0`` (off). Enable exactly one method by setting its args ``>0``:

* κ × P_β: ``--outlier-kappa 2 --outlier-bulk-percentile 95``
* mean+k·std: ``--outlier-std-k 3``

Tip scope is set by ``--fit-tokens`` (default ``image_lang_pad``).

``--outlier-std-k`` does **not** store the concatenated activation matrix.
Pass 1 pools tip tokens with Welford (population mean / std, same rule as
QVLA's streamed act_clip) plus rest-floor and per-channel amax. Pass 2
re-forwards the same samples to count clip % and keep only the plotted
channels. That is the same samples twice, not a hold-out split. ``κ×P_β``
still materializes activations (percentile needs the values).

Supports ``--model pi05`` and ``--model groot_n17``.

pi0.5 prefix layout (per sample)::

    [ image tokens | language tokens (task + state bins + Action: ...) | pad ]

GR00T-N1.7 VLM layout (per sample, Qwen3-VL)::

    left pad | chat/image tokens (interleaved) | task text
    image tokens are labeled from ``input_ids == image_token_id``;
    non-image content tokens are labeled ``task`` (no State:/Action: split).

Example::

    # pi0.5 — mean+3σ, image tip, pad ignored
    CUDA_VISIBLE_DEVICES=4 uv run python tools/analyze_act_channel_token_outliers.py \\
        --model pi05 \\
        --checkpoint /data/share/pi05_libero_finetuned_v044 \\
        --calibration-data ../calibration_data/libero_object_30_7_demo.npz \\
        --num-samples 8 \\
        --layer-regex 'paligemma_lm\\.layers\\.\\d+\\.mlp\\.down_proj$' \\
        --outlier-std-k 3 --fit-tokens image

    # Fit on 120, draw image_outliers.png for the first 8 of the 30-sample file.
    CUDA_VISIBLE_DEVICES=4 uv run python tools/analyze_act_channel_token_outliers.py \\
        --model pi05 \\
        --checkpoint /data/share/pi05_libero_finetuned_v044 \\
        --calibration-data ../calibration_data/libero_object_120_7_demo.npz \\
        --num-samples 120 \\
        --plot-calibration-data ../calibration_data/libero_object_30_7_demo.npz \\
        --plot-num-samples 8 \\
        --outlier-std-k 3 --fit-tokens image

    # GR00T-N1.7 — mean + 3·std
    CUDA_VISIBLE_DEVICES=4 uv run python tools/analyze_act_channel_token_outliers.py \\
        --model groot_n17 \\
        --checkpoint /data/share/GR00T-N1.7-LIBERO/libero_goal \\
        --embodiment-tag LIBERO_PANDA \\
        --calibration-data ../calibration_data/libero_goal_30_7_demo.npz \\
        --num-samples 8 \\
        --layer-regex 'backbone\\.qwen3vl_model\\.model\\.language_model\\.layers\\.\\d+\\.mlp\\.down_proj$' \\
        --outlier-std-k 3
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qvla.adapters import get_adapter  # noqa: E402
from qvla.adapters.groot.config import (  # noqa: E402
    DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH,
)
from qvla.adapters.groot.obs import build_groot_request  # noqa: E402
from qvla.adapters.pi05.obs import build_pi05_request  # noqa: E402
from qvla.config import QVLAConfig  # noqa: E402
from qvla.core.clip import (  # noqa: E402
    channel_outlier_bulk_kappa_amax,
    channel_outlier_mean_std_amax,
    select_channels_by_robust_amax,
)
from qvla.runtime import list_target_modules  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_FIT_TOKENS = "image_lang_pad"
MODEL_CHOICES = ("pi05", "groot_n17")
DEFAULT_LAYER_REGEX = {
    "pi05": r"paligemma_lm\.layers\.15\.mlp\.down_proj$",
    "groot_n17": (
        r"backbone\.qwen3vl_model\.model\.language_model\.layers\.15"
        r"\.mlp\.down_proj$"
    ),
}

TOKEN_TYPES = (
    "image",
    "task",
    "state",
    "action_prompt",
    "lang_pad",
)
TOKEN_COLORS = {
    "image": "#4C78A8",
    "task": "#F58518",
    "state": "#E45756",
    "action_prompt": "#72B7B2",
    "lang_pad": "#B8B8B8",
}


@dataclass(frozen=True)
class SampleMeta:
    sample_index: int
    n_per_sample: int
    n_img: int
    num_patches: int
    num_images: int
    lang_len: int
    lang_bucket: int
    prompt: str
    labels: tuple[str, ...]  # length == n_per_sample
    # Display images (num_images, H, W, 3) uint8 — model-facing for pi05,
    # raw video frames for groot (overlay may be approximate / skipped).
    images: np.ndarray
    # Per-image merged patch counts; empty means uniform ``num_patches``.
    patches_per_image: tuple[int, ...] = ()
    # Per-image merged (grid_h, grid_w); empty → derive square grid from patches.
    image_grids: tuple[tuple[int, int], ...] = ()
    # False → included in the clip fit, omitted from image_outliers.png.
    for_plot: bool = True


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING - 10 * min(verbosity, 2)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _prompt_char_spans(prompt: str) -> dict[str, tuple[int, int]]:
    """Character spans for task / state / action_prompt inside a pi0.5 prompt.

    ``"State: "`` is included in ``task`` so every character maps to exactly one
    span; ``state`` covers only the bin digits; ``action_prompt`` includes
    ``"Action: "``.
    """
    state_marker = "State: "
    action_marker = "Action: "
    state_at = prompt.find(state_marker)
    action_at = prompt.find(action_marker)
    if state_at < 0 or action_at < 0 or action_at < state_at:
        raise ValueError(
            "Prompt missing expected 'State: ' / 'Action: ' layout: "
            f"state_at={state_at} action_at={action_at} prompt={prompt!r}"
        )
    state_body = state_at + len(state_marker)
    return {
        "task": (0, state_body),
        "state": (state_body, action_at),
        "action_prompt": (action_at, len(prompt)),
    }


def _classify_lang_token(
    start: int,
    end: int,
    spans: dict[str, tuple[int, int]],
) -> str:
    """Map one token's character span to task / state / action_prompt."""
    # PaliGemma BOS (and similar specials) use an empty offset mapping (0, 0);
    # they sit at the start of the language prefix, so count them as task.
    if end <= start:
        return "task"
    mid = (start + end) // 2
    for name in ("state", "action_prompt", "task"):
        a, b = spans[name]
        if a <= mid < b:
            return name
    for name in ("state", "action_prompt", "task"):
        a, b = spans[name]
        if start < b and end > a:
            return name
    raise ValueError(
        f"Lang token offsets [{start}, {end}) fall outside prompt spans {spans}."
    )


def _label_prefix_tokens(
    *,
    tokenizer,
    prompt: str,
    n_img: int,
    num_patches: int,
    num_images: int,
    lang_len: int,
    n_per_sample: int,
) -> list[str]:
    """Build per-position labels for one packed prefix of length ``n_per_sample``."""
    if n_per_sample < n_img:
        raise ValueError(f"n_per_sample={n_per_sample} < n_img={n_img}.")
    if lang_len < 0 or lang_len > n_per_sample - n_img:
        raise ValueError(
            f"lang_len={lang_len} incompatible with n_img={n_img}, "
            f"n_per_sample={n_per_sample}."
        )

    if num_patches <= 0:
        raise ValueError(f"num_patches must be > 0, got {num_patches}.")
    if n_img != num_patches * num_images:
        raise ValueError(
            f"n_img={n_img} != num_patches*num_images="
            f"{num_patches * num_images}."
        )

    labels: list[str] = []
    for i in range(n_img):
        cam = i // num_patches
        labels.append(f"image[{cam}]")

    enc = tokenizer(
        prompt,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_attention_mask=False,
        truncation=False,
    )
    offsets = list(enc["offset_mapping"])
    # Match the processor path: right-pad / truncate is applied separately;
    # real lang tokens are the first ``lang_len`` ids.
    if len(offsets) < lang_len:
        raise RuntimeError(
            f"Tokenizer produced {len(offsets)} tokens but lang_len={lang_len}. "
            f"prompt[:80]={prompt[:80]!r}"
        )
    spans = _prompt_char_spans(prompt)
    for tok_i in range(lang_len):
        start, end = offsets[tok_i]
        labels.append(_classify_lang_token(int(start), int(end), spans))

    lang_bucket = n_per_sample - n_img
    for _ in range(lang_len, lang_bucket):
        labels.append("lang_pad")
    if len(labels) != n_per_sample:
        raise RuntimeError(
            f"Label length {len(labels)} != n_per_sample={n_per_sample}."
        )
    return labels


def _patches_per_image(meta: SampleMeta) -> tuple[int, ...]:
    if meta.patches_per_image:
        return meta.patches_per_image
    if meta.num_images <= 0:
        return ()
    return tuple(meta.num_patches for _ in range(meta.num_images))


def _label_groot_tokens(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_token_id: int,
    patches_per_image: list[int] | tuple[int, ...],
) -> list[str]:
    """Label one GR00T/Qwen3-VL sequence (left-pad + interleaved image tokens)."""
    if input_ids.ndim != 1 or attention_mask.ndim != 1:
        raise ValueError(
            "input_ids/attention_mask must be 1-D; "
            f"got {tuple(input_ids.shape)} / {tuple(attention_mask.shape)}."
        )
    if input_ids.numel() != attention_mask.numel():
        raise ValueError(
            f"input_ids len {input_ids.numel()} != attention_mask "
            f"len {attention_mask.numel()}."
        )
    ids = input_ids.detach().to(torch.long).cpu()
    attn = attention_mask.detach().to(torch.long).cpu()
    ppi = [int(p) for p in patches_per_image]
    if any(p <= 0 for p in ppi):
        raise ValueError(f"patches_per_image must be >0, got {ppi}.")

    n_img_expected = int(sum(ppi))
    n_img_ids = int((ids == int(image_token_id)).sum().item())
    if n_img_ids != n_img_expected:
        raise RuntimeError(
            f"image token count from input_ids={n_img_ids} != "
            f"sum(patches_per_image)={n_img_expected} (ppi={ppi})."
        )

    # Cumulative ends so image token i maps to camera cam.
    ends: list[int] = []
    acc = 0
    for p in ppi:
        acc += p
        ends.append(acc)

    labels: list[str] = []
    img_seen = 0
    for pos in range(ids.numel()):
        if int(attn[pos].item()) == 0:
            labels.append("lang_pad")
            continue
        if int(ids[pos].item()) == int(image_token_id):
            cam = 0
            while cam < len(ends) and img_seen >= ends[cam]:
                cam += 1
            if cam >= len(ends):
                raise RuntimeError(
                    f"Ran out of cameras while labeling image token "
                    f"{img_seen}/{n_img_expected}."
                )
            labels.append(f"image[{cam}]")
            img_seen += 1
        else:
            labels.append("task")
    if img_seen != n_img_expected:
        raise RuntimeError(
            f"Labeled {img_seen} image tokens, expected {n_img_expected}."
        )
    return labels


def _extend_labels_to_length(labels: list[str], n: int) -> list[str]:
    """Pad trailing bucket / CUDA-graph right-pad tokens as ``lang_pad``."""
    if n < len(labels):
        raise RuntimeError(
            f"Activation length {n} < labeled tokens {len(labels)}."
        )
    if n == len(labels):
        return labels
    return labels + ["lang_pad"] * (n - len(labels))


def _groot_patches_and_grids(
    image_grid_thw: torch.Tensor,
    *,
    merge_size: int,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Merged patch counts and (H,W) grids from Qwen3-VL ``image_grid_thw``."""
    if image_grid_thw.ndim != 2 or image_grid_thw.shape[-1] != 3:
        raise ValueError(
            f"image_grid_thw must be (N,3), got {tuple(image_grid_thw.shape)}."
        )
    if merge_size <= 0:
        raise ValueError(f"merge_size must be >0, got {merge_size}.")
    merge_area = int(merge_size) ** 2
    patches: list[int] = []
    grids: list[tuple[int, int]] = []
    for row in image_grid_thw.detach().to(torch.long).cpu():
        t, h, w = (int(row[0]), int(row[1]), int(row[2]))
        if t <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"bad image_grid_thw row={(t, h, w)}.")
        if h % merge_size != 0 or w % merge_size != 0:
            raise ValueError(
                f"grid_thw H/W={(h, w)} not divisible by merge_size={merge_size}."
            )
        gh, gw = h // merge_size, w // merge_size
        n = (t * h * w) // merge_area
        if n != t * gh * gw:
            raise RuntimeError(
                f"patch count mismatch: n={n} vs t*gh*gw={t * gh * gw}."
            )
        # Temporal>1 is flattened into one logical "image" stream for overlay;
        # use spatial grid of one frame (t copies of tokens still share cam id).
        patches.append(n)
        grids.append((gh * t, gw) if t > 1 else (gh, gw))
    return patches, grids


def _groot_display_images(batch: dict, processor) -> np.ndarray:
    """Stack video frames as (num_images, H, W, 3) uint8 in VLM image order."""
    keys = list(processor.modality_config["video"].modality_keys)
    frames: list[np.ndarray] = []
    for key in keys:
        arr = batch["video"][key]
        if not isinstance(arr, np.ndarray) or arr.ndim != 5:
            raise RuntimeError(
                f"video[{key!r}] must be (B,T,H,W,3) ndarray, got "
                f"{type(arr)} / {getattr(arr, 'shape', None)}."
            )
        for t in range(arr.shape[1]):
            frames.append(np.asarray(arr[0, t], dtype=np.uint8))
    if not frames:
        raise RuntimeError("No video frames found for GR00T display images.")
    return np.stack(frames, axis=0)


def _extract_groot_prompt(batch: dict) -> str:
    language = batch.get("language")
    if not isinstance(language, dict) or not language:
        return ""
    key = next(iter(language))
    hist = language[key]
    if isinstance(hist, list) and hist:
        first = hist[0]
        if isinstance(first, list) and first:
            return str(first[0])
        return str(first)
    return str(hist)


def _coarse_type(label: str) -> str:
    if label.startswith("image"):
        return "image"
    if label in TOKEN_TYPES:
        return label
    raise ValueError(f"Unexpected token label {label!r}.")


def _find_layers(
    model: torch.nn.Module,
    config: QVLAConfig,
    layer_regex: str,
) -> list[tuple[str, str, torch.nn.Module]]:
    pat = re.compile(layer_regex)
    hits = [
        (name, scope, mod)
        for name, scope, mod in list_target_modules(model, config)
        if pat.search(name)
    ]
    if not hits:
        raise SystemExit(f"No target layer matched --layer-regex={layer_regex!r}.")
    return hits


def _down_layer_index(layer_name: str) -> int:
    """Parse ``layers.<i>`` from a module name like ``...layers.15.mlp.down_proj``."""
    m = re.search(r"\.layers\.(\d+)\.", layer_name)
    if m is None:
        raise ValueError(
            f"Cannot parse down-layer index from layer name {layer_name!r}."
        )
    return int(m.group(1))


def _layer_out_dir(output_dir: Path, layer_name: str, *, disambiguate: bool) -> Path:
    """``output_dir/<layer_idx>/`` (or ``<layer_idx>_<leaf>/`` if needed)."""
    idx = _down_layer_index(layer_name)
    if disambiguate:
        leaf = layer_name.rsplit(".", 1)[-1]
        return output_dir / f"{idx}_{leaf}"
    return output_dir / str(idx)


def _pixel_values_to_uint8(pixel_values: torch.Tensor) -> np.ndarray:
    """Convert one sample ``(num_images, C, H, W)`` model pixels to uint8 RGB."""
    if pixel_values.ndim != 4:
        raise ValueError(
            f"Expected pixel_values (num_images, C, H, W), got {tuple(pixel_values.shape)}."
        )
    x = pixel_values.detach().to(dtype=torch.float32).cpu()
    # SigLIP path uses [-1, 1]; raw [0, 1] is left unchanged.
    if float(x.min().item()) < -1e-3:
        x = (x + 1.0) * 0.5
    x = x.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
    return np.rint(x * 255.0).astype(np.uint8)


def _install_act_hooks(
    layers: list[tuple[str, torch.nn.Module]],
    chunks: dict[str, list[torch.Tensor]],
    *,
    on_act=None,
    label_box: dict | None = None,
):
    """Pre-hooks. ``on_act is None`` stores full rows; otherwise reduces in place.

    ``on_act(layer_name, flat, labels)`` sees one sample's ``(T, K)`` activation
    and must not keep ``flat``. ``label_box['labels']`` is set by the collector
    before the forward; trailing pad is extended to ``T`` on the first layer.
    """
    hits = {name: 0 for name, _ in layers}

    def _make_hook(layer_name: str):
        def hook(_mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{layer_name}: expected tensor input.")
            x = inputs[0]
            if x.ndim < 2:
                raise RuntimeError(
                    f"{layer_name}: expected ndim>=2, got {tuple(x.shape)}."
                )
            flat = x.reshape(-1, x.shape[-1]).detach()
            hits[layer_name] += 1
            if on_act is None:
                chunks[layer_name].append(flat.to(dtype=torch.float32).cpu())
                return
            if label_box is None or label_box.get("labels") is None:
                raise RuntimeError(
                    f"{layer_name}: streaming hook missing token labels."
                )
            n = int(flat.shape[0])
            prev = label_box.get("n_tokens")
            if prev is None:
                label_box["n_tokens"] = n
            elif int(prev) != n:
                raise RuntimeError(
                    f"{layer_name}: activation tokens={n} != {prev} "
                    "from a sibling layer in this sample."
                )
            labs = label_box["labels"]
            if len(labs) != n:
                label_box["labels"] = _extend_labels_to_length(list(labs), n)
            on_act(layer_name, flat, label_box["labels"])

        return hook

    handles = [
        module.register_forward_pre_hook(_make_hook(name)) for name, module in layers
    ]
    return handles, hits


def _pi05_batch_key(batch: dict) -> bytes:
    """Identity of one pi05 calibration sample (image, wrist, state, task)."""
    images = batch.get("images")
    if not isinstance(images, dict) or "image" not in images or "wrist_image" not in images:
        raise RuntimeError(
            "Plot-sample matching expects pi05 batches with "
            "images.image and images.wrist_image."
        )
    image = np.ascontiguousarray(images["image"], dtype=np.uint8)
    wrist = np.ascontiguousarray(images["wrist_image"], dtype=np.uint8)
    state = np.ascontiguousarray(batch["states"], dtype=np.float32)
    task = str(batch.get("task_description", "")).encode()
    return b"\0".join((image.tobytes(), wrist.tobytes(), state.tobytes(), task))


def _plot_sample_keys(path: str, num_samples: int) -> set[bytes]:
    """Leading ``num_samples`` of a calibration npz, in file order."""
    from qvla.calibration.file import load_calibration_dataset

    batches, _meta = load_calibration_dataset(path)
    if num_samples < 1:
        raise SystemExit("--plot-num-samples must be >= 1.")
    if num_samples > len(batches):
        raise SystemExit(
            f"--plot-num-samples={num_samples} exceeds {path} ({len(batches)} samples)."
        )
    keys = [_pi05_batch_key(batch) for batch in batches[:num_samples]]
    if len(set(keys)) != len(keys):
        raise RuntimeError(
            f"First {num_samples} plot samples in {path} are not unique."
        )
    return set(keys)


def _check_plot_samples(
    metas: list[SampleMeta], plot_keys: set[bytes] | None
) -> None:
    if plot_keys is None:
        return
    idxs = [meta.sample_index for meta in metas if meta.for_plot]
    if len(idxs) != len(plot_keys):
        raise RuntimeError(
            f"Matched {len(idxs)} plot samples in the fit set, expected "
            f"{len(plot_keys)}. Each leading sample of --plot-calibration-data "
            "must appear in --calibration-data."
        )
    print(f"image_outliers.png fit-set indices: {idxs}")


def _take_plot_tokens(
    col: torch.Tensor,
    mask: torch.Tensor,
    metas: list[SampleMeta],
    *,
    sample_order: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[SampleMeta]]:
    """Keep tokens for plotted samples.

    ``sample_order`` is the row order in ``image_outliers.png``. When omitted,
    every ``for_plot`` sample is kept in fit-set order.
    """
    offset = 0
    spans: dict[int, tuple[slice, SampleMeta]] = {}
    for meta in metas:
        sl = slice(offset, offset + meta.n_per_sample)
        spans[meta.sample_index] = (sl, meta)
        offset += meta.n_per_sample
    if offset != int(col.shape[0]) or offset != int(mask.shape[0]):
        raise RuntimeError(
            f"token length {int(col.shape[0])} != metas covering {offset}."
        )
    if sample_order is None:
        order = [meta.sample_index for meta in metas if meta.for_plot]
    else:
        order = list(sample_order)
    cols: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    kept: list[SampleMeta] = []
    for sample_index in order:
        if sample_index not in spans:
            raise RuntimeError(f"plot sample {sample_index} is not in the fit set.")
        sl, meta = spans[sample_index]
        cols.append(col[sl])
        masks.append(mask[sl])
        kept.append(meta)
    if not kept:
        raise RuntimeError("No samples selected for image_outliers.png.")
    return torch.cat(cols), torch.cat(masks), kept


def _collect_layers(
    adapter,
    model: torch.nn.Module,
    layers: list[tuple[str, torch.nn.Module]],
    *,
    num_samples: int,
    model_kind: str,
    on_act=None,
    plot_keys: set[bytes] | None = None,
    store_images: bool = True,
) -> tuple[dict[str, torch.Tensor], list[SampleMeta]]:
    """One calib pass.

    ``on_act is None`` returns ``{name: activation[T,K]}``. Otherwise each
    sample is reduced in the hook and the activation dict is empty.
    """
    if model_kind == "pi05":
        return _collect_layers_pi05(
            adapter,
            model,
            layers,
            num_samples=num_samples,
            on_act=on_act,
            plot_keys=plot_keys,
            store_images=store_images,
        )
    if model_kind == "groot_n17":
        return _collect_layers_groot(
            adapter,
            model,
            layers,
            num_samples=num_samples,
            on_act=on_act,
            plot_keys=plot_keys,
            store_images=store_images,
        )
    raise ValueError(f"Unsupported model_kind={model_kind!r}.")


def _collect_layers_pi05(
    adapter,
    model: torch.nn.Module,
    layers: list[tuple[str, torch.nn.Module]],
    *,
    num_samples: int,
    on_act=None,
    plot_keys: set[bytes] | None = None,
    store_images: bool = True,
) -> tuple[dict[str, torch.Tensor], list[SampleMeta]]:
    """pi0.5: contiguous ``[image | lang | pad]`` prefix."""
    if not layers:
        raise ValueError("layers must be non-empty.")
    sched = adapter.engine.entry.scheduler
    tokenizer = adapter._processor.tokenizer
    n_img = int(sched.image_token_count)
    num_images = int(sched.num_images)
    num_patches = int(sched.cfg.vision.num_patches)
    chunks: dict[str, list[torch.Tensor]] = {name: [] for name, _ in layers}
    metas: list[SampleMeta] = []
    label_box: dict = {"labels": None, "n_tokens": None}

    handles, hits = _install_act_hooks(
        layers, chunks, on_act=on_act, label_box=label_box
    )
    try:
        n_seen = 0
        for batch in adapter.iter_calibration_batches(num_samples):
            before = {name: len(chunks[name]) for name, _ in layers}
            for name, _ in layers:
                hits[name] = 0
            label_box["labels"] = None
            label_box["n_tokens"] = None
            request = build_pi05_request(
                adapter._processor, batch, state_dim=adapter.cfg.state_dim
            )
            if request.pixel_values.shape[0] != 1:
                raise RuntimeError(
                    "Expected batch size 1 for image overlay; got "
                    f"pixel_values shape {tuple(request.pixel_values.shape)}."
                )
            lang_len = int(request.lang_lens[0].item())
            n_ps = int(sched._bucket_n_per_sample(lang_len))
            prompt = _extract_prompt(adapter, batch)
            images = _pixel_values_to_uint8(request.pixel_values[0])
            if images.shape[0] != num_images:
                raise RuntimeError(
                    f"Sample {n_seen}: images={images.shape[0]} != num_images={num_images}."
                )
            for_plot = plot_keys is None or _pi05_batch_key(batch) in plot_keys
            if not (store_images and for_plot):
                images = np.zeros((num_images, 1, 1, 3), dtype=np.uint8)
            labels = _label_prefix_tokens(
                tokenizer=tokenizer,
                prompt=prompt,
                n_img=n_img,
                num_patches=num_patches,
                num_images=num_images,
                lang_len=lang_len,
                n_per_sample=n_ps,
            )
            label_box["labels"] = labels

            adapter.forward_for_calibration(
                model, batch, step_callback=lambda _s: None
            )
            for name, _ in layers:
                if on_act is None:
                    got = len(chunks[name]) - before[name]
                    if got != 1:
                        raise RuntimeError(
                            f"{name}: expected 1 activation chunk for sample "
                            f"{n_seen}, got {got}."
                        )
                    act = chunks[name][-1]
                    if act.shape[0] != n_ps:
                        raise RuntimeError(
                            f"{name} sample {n_seen}: activation tokens={act.shape[0]} != "
                            f"n_per_sample={n_ps} (lang_len={lang_len}, n_img={n_img})."
                        )
                elif hits[name] != 1:
                    raise RuntimeError(
                        f"{name}: expected 1 activation chunk for sample "
                        f"{n_seen}, got {hits[name]}."
                    )
            if on_act is not None and int(label_box["n_tokens"]) != n_ps:
                raise RuntimeError(
                    f"sample {n_seen}: activation tokens={label_box['n_tokens']} != "
                    f"n_per_sample={n_ps} (lang_len={lang_len}, n_img={n_img})."
                )
            metas.append(
                SampleMeta(
                    sample_index=n_seen,
                    n_per_sample=n_ps,
                    n_img=n_img,
                    num_patches=num_patches,
                    num_images=num_images,
                    lang_len=lang_len,
                    lang_bucket=n_ps - n_img,
                    prompt=prompt,
                    labels=tuple(labels),
                    images=images,
                    patches_per_image=tuple(
                        num_patches for _ in range(num_images)
                    ),
                    for_plot=for_plot,
                )
            )
            n_seen += 1
        if n_seen != num_samples:
            raise RuntimeError(f"Expected {num_samples} samples, got {n_seen}.")
    finally:
        for handle in handles:
            handle.remove()

    if on_act is not None:
        return {}, metas
    activations = {
        name: torch.cat(chunks[name], dim=0) for name, _ in layers
    }
    return activations, metas


def _collect_layers_groot(
    adapter,
    model: torch.nn.Module,
    layers: list[tuple[str, torch.nn.Module]],
    *,
    num_samples: int,
    on_act=None,
    plot_keys: set[bytes] | None = None,
    store_images: bool = True,
) -> tuple[dict[str, torch.Tensor], list[SampleMeta]]:
    """GR00T-N1.7: Qwen3-VL interleaved image tokens + left/right pad."""
    if not layers:
        raise ValueError("layers must be non-empty.")
    qwen = model.backbone.qwen3vl_model
    image_token_id = int(qwen.config.image_token_id)
    merge_size = int(qwen.model.visual.spatial_merge_size)
    chunks: dict[str, list[torch.Tensor]] = {name: [] for name, _ in layers}
    metas: list[SampleMeta] = []
    label_box: dict = {"labels": None, "n_tokens": None}

    handles, hits = _install_act_hooks(
        layers, chunks, on_act=on_act, label_box=label_box
    )
    try:
        n_seen = 0
        for batch in adapter.iter_calibration_batches(num_samples):
            before = {name: len(chunks[name]) for name, _ in layers}
            for name, _ in layers:
                hits[name] = 0
            label_box["labels"] = None
            label_box["n_tokens"] = None
            request = build_groot_request(
                adapter._processor, batch, device=adapter.cfg.device
            )
            tensors = request.tensors
            input_ids = tensors["input_ids"]
            attention_mask = tensors["attention_mask"]
            image_grid_thw = tensors["image_grid_thw"]
            if input_ids.shape[0] != 1:
                raise RuntimeError(
                    "Expected batch size 1 for GR00T token labeling; got "
                    f"input_ids shape {tuple(input_ids.shape)}."
                )
            ppi, grids = _groot_patches_and_grids(
                image_grid_thw, merge_size=merge_size
            )
            num_images = len(ppi)
            n_img = int(sum(ppi))
            num_patches = int(ppi[0]) if ppi else 0
            prompt = _extract_groot_prompt(batch)
            images = _groot_display_images(batch, adapter._processor)
            if images.shape[0] != num_images:
                raise RuntimeError(
                    f"Sample {n_seen}: display images={images.shape[0]} != "
                    f"num_images={num_images} from image_grid_thw."
                )
            for_plot = plot_keys is None or _pi05_batch_key(batch) in plot_keys
            if not (store_images and for_plot):
                images = np.zeros((num_images, 1, 1, 3), dtype=np.uint8)

            labels = _label_groot_tokens(
                input_ids=input_ids[0],
                attention_mask=attention_mask[0],
                image_token_id=image_token_id,
                patches_per_image=ppi,
            )
            lang_len = int((attention_mask[0] != 0).sum().item())
            label_box["labels"] = labels

            adapter.forward_for_calibration(
                model, batch, step_callback=lambda _s: None
            )
            n_ps = None
            for name, _ in layers:
                if on_act is None:
                    got = len(chunks[name]) - before[name]
                    if got != 1:
                        raise RuntimeError(
                            f"{name}: expected 1 activation chunk for sample "
                            f"{n_seen}, got {got}."
                        )
                    act = chunks[name][-1]
                    if n_ps is None:
                        n_ps = int(act.shape[0])
                    elif int(act.shape[0]) != n_ps:
                        raise RuntimeError(
                            f"{name} sample {n_seen}: activation tokens="
                            f"{act.shape[0]} != {n_ps} from sibling layer."
                        )
                elif hits[name] != 1:
                    raise RuntimeError(
                        f"{name}: expected 1 activation chunk for sample "
                        f"{n_seen}, got {hits[name]}."
                    )
            if on_act is not None:
                if label_box["n_tokens"] is None:
                    raise RuntimeError(
                        f"sample {n_seen}: streaming hook saw no activations."
                    )
                n_ps = int(label_box["n_tokens"])
                labels = list(label_box["labels"])
            assert n_ps is not None
            labels = _extend_labels_to_length(labels, n_ps)
            metas.append(
                SampleMeta(
                    sample_index=n_seen,
                    n_per_sample=n_ps,
                    n_img=n_img,
                    num_patches=num_patches,
                    num_images=num_images,
                    lang_len=lang_len,
                    lang_bucket=n_ps - lang_len,
                    prompt=prompt,
                    labels=tuple(labels),
                    images=images,
                    patches_per_image=tuple(ppi),
                    image_grids=tuple(grids),
                    for_plot=for_plot,
                )
            )
            n_seen += 1
        if n_seen != num_samples:
            raise RuntimeError(f"Expected {num_samples} samples, got {n_seen}.")
    finally:
        for handle in handles:
            handle.remove()

    if on_act is not None:
        return {}, metas
    activations = {
        name: torch.cat(chunks[name], dim=0) for name, _ in layers
    }
    return activations, metas


def _extract_prompt(adapter, batch: dict) -> str:
    """Re-run the preprocessor's prompt assembly for one observation."""
    from qvla.adapters.pi05.obs import obs_to_transition
    from phyai_utils_tools.processing.transition import PROMPT, TASK

    transition = obs_to_transition(batch, state_dim=adapter.cfg.state_dim)
    # Walk preprocessor steps until PROMPT exists (StateTokenizerPrepareStep).
    cur = transition
    for step in adapter._processor.preprocessor.steps:
        cur = step(cur)
        if PROMPT in cur:
            prompts = cur[PROMPT]
            if isinstance(prompts, list):
                return str(prompts[0])
            return str(prompts)
    tasks = transition.get(TASK, "")
    if isinstance(tasks, list):
        return str(tasks[0])
    return str(tasks)


def _all_labels(metas: list[SampleMeta]) -> list[str]:
    out: list[str] = []
    for m in metas:
        out.extend(m.labels)
    return out


class _StdKStream:
    """Online tip |x| Welford + rest floor + full-token amax.

    Chunk merges match QVLA's collector: population variance ``m2 / n``,
    ``a_j = max(min(tip_amax, mean + k·std), rest_amax)``.
    """

    def __init__(self) -> None:
        self.n = 0
        self.mean: torch.Tensor | None = None
        self.m2: torch.Tensor | None = None
        self.tip_amax: torch.Tensor | None = None
        self.rest_amax: torch.Tensor | None = None
        self.token_amax: torch.Tensor | None = None
        self.token_n = 0

    def update(
        self,
        act: torch.Tensor,
        labels: list[str],
        *,
        fit_tokens: str,
        model_kind: str,
    ) -> None:
        if act.ndim != 2:
            raise ValueError(f"Expected (T,K), got {tuple(act.shape)}.")
        abs_x = act.detach().to(dtype=torch.float32).abs()
        if int(abs_x.shape[0]) != len(labels):
            raise RuntimeError(
                f"activation tokens={int(abs_x.shape[0])} != labels={len(labels)}."
            )
        row_amax = abs_x.amax(dim=0).cpu()
        if self.token_amax is None:
            self.token_amax = row_amax
        else:
            torch.maximum(self.token_amax, row_amax, out=self.token_amax)
        self.token_n += int(abs_x.shape[0])

        tip_keep, rest_keep = _tip_rest_masks(
            labels, fit_tokens=fit_tokens, model_kind=model_kind
        )
        tip_keep = tip_keep.to(device=abs_x.device)
        if bool(tip_keep.any().item()):
            self._welford(abs_x[tip_keep])
        if rest_keep is not None:
            rest_keep = rest_keep.to(device=abs_x.device)
            if bool(rest_keep.any().item()):
                rest_max = abs_x[rest_keep].amax(dim=0).cpu()
                if self.rest_amax is None:
                    self.rest_amax = rest_max
                else:
                    torch.maximum(self.rest_amax, rest_max, out=self.rest_amax)

    def _welford(self, tip: torch.Tensor) -> None:
        t = int(tip.shape[0])
        if t < 1:
            raise RuntimeError("tip chunk is empty.")
        b_mean_g = tip.mean(dim=0)
        b_mean = b_mean_g.cpu()
        b_m2 = (tip - b_mean_g).square().sum(dim=0).cpu()
        b_amax = tip.amax(dim=0).cpu()
        if self.n == 0:
            self.mean = b_mean
            self.m2 = b_m2
            self.tip_amax = b_amax
            self.n = t
            return
        assert self.mean is not None and self.m2 is not None and self.tip_amax is not None
        delta = b_mean - self.mean
        new_n = self.n + t
        self.mean = self.mean + delta * (t / new_n)
        self.m2 = self.m2 + b_m2 + delta.square() * (self.n * t / new_n)
        torch.maximum(self.tip_amax, b_amax, out=self.tip_amax)
        self.n = new_n

    def fit(self, std_k: float) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Return ``(clip_level, rest_max, tip_detail)``."""
        std_k = float(std_k)
        if std_k <= 0.0:
            raise RuntimeError("std-k stream fit requires std_k>0.")
        if self.n < 2 or self.mean is None or self.m2 is None or self.tip_amax is None:
            raise RuntimeError(
                f"mean+std tip-clip needs >= 2 tip tokens, got T={self.n}."
            )
        std = (self.m2 / self.n).clamp_min(0.0).sqrt()
        tip_clip = torch.minimum(self.tip_amax, self.mean + std_k * std)
        if self.rest_amax is None:
            rest = torch.zeros_like(tip_clip)
            clip = tip_clip
        else:
            rest = self.rest_amax
            clip = torch.maximum(tip_clip, rest)
        mean0 = float(self.mean[0].item())
        std0 = float(std[0].item())
        detail = (
            f"mean={mean0:.4g} std={std0:.4g} → mean+{std_k:g}·std="
            f"{mean0 + std_k * std0:.4g}"
        )
        return clip, rest, detail


class _ClipReplay:
    """Second forward: clip-% counts, optionally a few channel columns."""

    def __init__(
        self, clip_level: torch.Tensor, channels: list[int] | None
    ) -> None:
        self.clip_level = clip_level.detach().to(dtype=torch.float32).cpu()
        self.channels = channels
        self.exceed = torch.zeros(self.clip_level.numel(), dtype=torch.int64)
        self.n = 0
        self.parts: list[torch.Tensor] = []

    def update(
        self,
        act: torch.Tensor,
        labels: list[str],
        *,
        fit_tokens: str,
        model_kind: str,
    ) -> None:
        del fit_tokens, model_kind
        if act.ndim != 2:
            raise ValueError(f"Expected (T,K), got {tuple(act.shape)}.")
        abs_x = act.detach().to(dtype=torch.float32).abs()
        if int(abs_x.shape[0]) != len(labels):
            raise RuntimeError(
                f"activation tokens={int(abs_x.shape[0])} != labels={len(labels)}."
            )
        if int(abs_x.shape[1]) != int(self.clip_level.numel()):
            raise RuntimeError(
                f"channels={int(abs_x.shape[1])} != clip={int(self.clip_level.numel())}."
            )
        level = self.clip_level.to(device=abs_x.device)
        self.exceed += (abs_x > level).sum(dim=0).to(dtype=torch.int64, device="cpu")
        self.n += int(abs_x.shape[0])
        if self.channels is not None:
            idx = torch.as_tensor(
                self.channels, dtype=torch.long, device=abs_x.device
            )
            self.parts.append(abs_x.index_select(1, idx).cpu())

    def clip_pct(self) -> np.ndarray:
        if self.n < 1:
            raise RuntimeError("clip replay saw zero tokens.")
        frac = self.exceed.to(dtype=torch.float64) / float(self.n)
        return (frac * 100.0).numpy()

    def columns(self) -> torch.Tensor:
        if self.channels is None or not self.parts:
            raise RuntimeError("clip replay has no channel columns.")
        return torch.cat(self.parts, dim=0)


def _rank_by_amax(
    ch_amax: torch.Tensor, *, top_k: int
) -> list[tuple[int, float, float, float]]:
    """``(channel, amax, median_over_ch, amax/median)`` for the largest channels."""
    if ch_amax.ndim != 1:
        raise ValueError(f"Expected (K,), got {tuple(ch_amax.shape)}.")
    median = float(ch_amax.median().item())
    if median <= 0:
        raise RuntimeError("Channel-amax median is non-positive.")
    top_vals, top_idx = torch.topk(ch_amax, k=min(top_k, ch_amax.numel()))
    return [
        (int(i.item()), float(v.item()), median, float(v.item()) / median)
        for i, v in zip(top_idx, top_vals)
    ]


def _smallest_selected_by_amax(
    ch_amax: torch.Tensor, *, top_k: int
) -> list[tuple[int, float, float, float]]:
    """Smallest-amax channels among the MAD-selected outlier channels.

    Selection matches pack ``--*-act-outlier-selective-channels``:
    ``amax > median + 3*1.4826*MAD``. Ranking uses the same per-channel amax
    as :func:`_rank_by_amax`.
    """
    if ch_amax.ndim != 1:
        raise ValueError(f"Expected (K,), got {tuple(ch_amax.shape)}.")
    selected, _center, _mad, _threshold = select_channels_by_robust_amax(ch_amax)
    idx = torch.nonzero(selected, as_tuple=False).flatten()
    if idx.numel() < 1:
        raise RuntimeError("MAD selection marked no outlier channels.")
    order = torch.argsort(ch_amax[idx], descending=False)
    take = idx[order[: min(top_k, int(idx.numel()))]]
    median = float(ch_amax.median().item())
    if median <= 0:
        raise RuntimeError("Channel-amax median is non-positive.")
    return [
        (
            int(i),
            float(ch_amax[i].item()),
            median,
            float(ch_amax[i].item()) / median,
        )
        for i in take.tolist()
    ]


def _channel_outliers(
    activation: torch.Tensor,
    *,
    top_k: int,
) -> list[tuple[int, float, float, float]]:
    """Return ``(channel, amax, median_over_ch, amax/median)`` for top channels."""
    if activation.ndim != 2:
        raise ValueError(f"Expected (T,K), got {tuple(activation.shape)}.")
    return _rank_by_amax(activation.abs().amax(dim=0), top_k=top_k)


def _channel_outliers_by_clip(
    clip_pct: np.ndarray,
    activation: torch.Tensor,
    *,
    top_k: int,
) -> list[tuple[int, float, float, float]]:
    """Like ``_channel_outliers`` but ranked by clip% instead of amax.

    ``activation`` may be ``(T,K)`` or a precomputed per-channel amax ``(K,)``.
    """
    if activation.ndim == 2:
        ch_amax = activation.abs().amax(dim=0)
    elif activation.ndim == 1:
        ch_amax = activation
    else:
        raise ValueError(f"Expected (T,K) or (K,), got {tuple(activation.shape)}.")
    if ch_amax.numel() != len(clip_pct):
        raise ValueError(
            f"clip_pct length {len(clip_pct)} != channels={int(ch_amax.numel())}."
        )
    median = float(ch_amax.median().item())
    if median <= 0:
        raise RuntimeError("Channel-amax median is non-positive.")
    order = np.argsort(-clip_pct)[: min(top_k, len(clip_pct))]
    return [
        (
            int(i),
            float(ch_amax[i].item()),
            median,
            float(ch_amax[i].item()) / median,
        )
        for i in order
    ]


def _tip_rest_masks(
    labels: list[str],
    *,
    fit_tokens: str = DEFAULT_FIT_TOKENS,
    model_kind: str = "pi05",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Tip / rest masks matching QVLA ``calibration_outlier_token_keep_mask``.

    pi05 ``image`` returns ``(tip, rest)`` so lang_pad is in neither and does
    not floor ``a_j``. Groot ``image`` returns a single mask, so rest is the
    complement (pad floors). ``image_lang_pad`` / ``all`` match both adapters.
    """
    n = len(labels)
    if fit_tokens not in ("all", "image", "image_lang_pad"):
        raise ValueError(
            "fit_tokens must be 'all'|'image'|'image_lang_pad', "
            f"got {fit_tokens!r}."
        )
    if model_kind not in MODEL_CHOICES:
        raise ValueError(f"Unknown model_kind={model_kind!r}.")
    if fit_tokens == "all":
        return torch.ones(n, dtype=torch.bool), None
    types = [_coarse_type(lab) for lab in labels]
    image = torch.tensor([t == "image" for t in types], dtype=torch.bool)
    pad = torch.tensor([t == "lang_pad" for t in types], dtype=torch.bool)
    if fit_tokens == "image_lang_pad":
        tip = image | pad
        rest = ~tip
        return tip, rest
    tip = image
    if model_kind == "pi05":
        rest = ~image & ~pad
    else:
        rest = ~image
    if bool((tip & rest).any().item()):
        raise RuntimeError("tip and rest masks overlap.")
    return tip, rest


def _tip_token_keep(
    labels: list[str],
    *,
    fit_tokens: str = DEFAULT_FIT_TOKENS,
    model_kind: str = "pi05",
) -> torch.Tensor:
    """Bool mask over tokens used for tip-clip (same scopes as QVLA collector)."""
    tip, _rest = _tip_rest_masks(
        labels, fit_tokens=fit_tokens, model_kind=model_kind
    )
    return tip


def _resolve_outlier_rule(
    *,
    kappa: float,
    bulk_percentile: float,
    std_k: float,
) -> tuple[float, float | None, float]:
    """Return ``(kappa, bulk_percentile, std_k)`` with exactly one method on.

    Defaults are all ``0`` (off). Exactly one of ``kappa`` / ``std_k`` must be
    ``>0``. When ``kappa>0``, ``bulk_percentile`` must be in ``(0, 100)``; when
    ``std_k>0``, ``bulk_percentile`` must stay ``0``.
    """
    kappa_f = float(kappa)
    std_k_f = float(std_k)
    bulk_f = float(bulk_percentile)
    if kappa_f < 0.0:
        raise SystemExit(f"--outlier-kappa must be >= 0, got {kappa_f}.")
    if std_k_f < 0.0:
        raise SystemExit(f"--outlier-std-k must be >= 0, got {std_k_f}.")
    if bulk_f < 0.0:
        raise SystemExit(
            f"--outlier-bulk-percentile must be >= 0, got {bulk_f}."
        )
    if kappa_f > 0.0 and std_k_f > 0.0:
        raise SystemExit(
            "--outlier-kappa>0 and --outlier-std-k>0 are mutually exclusive "
            f"(got kappa={kappa_f}, std_k={std_k_f})."
        )
    if kappa_f <= 0.0 and std_k_f <= 0.0:
        raise SystemExit(
            "Enable exactly one outlier method: set --outlier-kappa>0 or "
            f"--outlier-std-k>0 (got kappa={kappa_f}, std_k={std_k_f})."
        )
    if kappa_f > 0.0:
        if not (0.0 < bulk_f < 100.0):
            raise SystemExit(
                "--outlier-bulk-percentile must be in (0, 100) when "
                f"--outlier-kappa>0, got {bulk_f}."
            )
        return kappa_f, bulk_f, std_k_f
    if bulk_f != 0.0:
        raise SystemExit(
            "--outlier-bulk-percentile must be 0 when using --outlier-std-k "
            f"(got bulk={bulk_f} with std_k={std_k_f})."
        )
    return kappa_f, None, std_k_f


def _outlier_rule_label(
    *, kappa: float, bulk_percentile: float | None, std_k: float
) -> str:
    if std_k > 0.0 and kappa > 0.0:
        raise ValueError(
            f"both methods on: kappa={kappa}, std_k={std_k}."
        )
    if std_k > 0.0:
        return f"mean+{std_k:g}·std"
    if kappa > 0.0:
        if bulk_percentile is None:
            raise ValueError("kappa>0 requires bulk_percentile.")
        return f"κ={kappa:g}×P{bulk_percentile:g}"
    raise ValueError(
        f"no outlier method enabled (kappa={kappa}, std_k={std_k})."
    )


def _tip_clip_levels(
    tip: torch.Tensor,
    *,
    kappa: float,
    bulk_percentile: float | None,
    std_k: float,
) -> tuple[torch.Tensor, str]:
    """Per-channel tip clip + one-line detail (from channel 0 if K>1)."""
    if tip.ndim != 2:
        raise ValueError(f"tip must be (T,K), got {tuple(tip.shape)}.")
    if std_k > 0.0 and kappa > 0.0:
        raise ValueError(
            f"both methods on: kappa={kappa}, std_k={std_k}."
        )
    tip_f = tip.to(torch.float32)
    if std_k > 0.0:
        if tip_f.shape[0] < 2:
            raise RuntimeError(
                f"mean+std tip-clip needs >= 2 tip tokens, got T={int(tip_f.shape[0])}."
            )
        clip = channel_outlier_mean_std_amax(tip_f, std_k=std_k)
        mean0 = float(tip_f[:, 0].mean().item())
        std0 = float(tip_f[:, 0].std(unbiased=False).item())
        thr0 = mean0 + float(std_k) * std0
        detail = (
            f"mean={mean0:.4g} std={std0:.4g} → mean+{std_k:g}·std={thr0:.4g}"
        )
        return clip, detail
    if kappa > 0.0:
        if bulk_percentile is None:
            raise ValueError("kappa>0 requires bulk_percentile.")
        if tip_f.shape[0] < 1:
            raise RuntimeError("κ×P_β tip-clip needs >= 1 tip token.")
        clip = channel_outlier_bulk_kappa_amax(
            tip_f, kappa=kappa, bulk_percentile=bulk_percentile
        )
        ref0 = float(
            torch.quantile(tip_f[:, 0], float(bulk_percentile) / 100.0).item()
        )
        thr0 = float(kappa) * max(ref0, 1e-30)
        detail = (
            f"κ={kappa:g}×P{bulk_percentile:g}={ref0:.4g} → tip_thr={thr0:.4g}"
        )
        return clip, detail
    raise ValueError(
        f"no outlier method enabled (kappa={kappa}, std_k={std_k})."
    )


def _fit_clip_levels(
    activation: torch.Tensor,
    labels: list[str],
    *,
    kappa: float,
    bulk_percentile: float | None,
    std_k: float,
    fit_tokens: str = DEFAULT_FIT_TOKENS,
    model_kind: str = "pi05",
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Fit per-channel ``a_j`` with QVLA tip-clip + rest floor (pad ignored).

    Returns ``(clip_level, rest_max, tip_detail)``.
    """
    if activation.ndim != 2:
        raise ValueError(f"Expected (T,K), got {tuple(activation.shape)}.")
    if int(activation.shape[0]) != len(labels):
        raise ValueError(
            f"activation tokens={activation.shape[0]} != labels={len(labels)}."
        )
    abs_x = activation.abs().to(torch.float32)
    if abs_x.shape[0] < 1:
        raise ValueError("activation has zero tokens.")
    tip_keep, rest_keep = _tip_rest_masks(
        labels, fit_tokens=fit_tokens, model_kind=model_kind
    )
    tip = abs_x[tip_keep]
    if tip.shape[0] < 1:
        raise RuntimeError(
            f"fit_tokens={fit_tokens!r} selected zero tip tokens."
        )
    tip_clip, tip_detail = _tip_clip_levels(
        tip,
        kappa=kappa,
        bulk_percentile=bulk_percentile,
        std_k=std_k,
    )
    rest_max = torch.zeros(abs_x.shape[1], dtype=torch.float32)
    if rest_keep is not None and bool(rest_keep.any().item()):
        rest_max = abs_x[rest_keep].amax(dim=0)
        return torch.maximum(tip_clip, rest_max), rest_max, tip_detail
    return tip_clip, rest_max, tip_detail


def _token_outlier_mask(
    col: torch.Tensor,
    clip_level: float,
) -> torch.Tensor:
    """Mask ``|x| > a_j`` for one channel, including ignored tokens (pad)."""
    v = col.abs().to(torch.float32)
    if v.numel() < 1:
        raise ValueError("token column is empty.")
    return v > float(clip_level)


def _channel_outlier_clip_pct(
    activation: torch.Tensor,
    clip_level: torch.Tensor,
) -> np.ndarray:
    """Per-channel outlier fraction (%) under fitted ``a_j``."""
    if activation.ndim != 2:
        raise ValueError(f"Expected (T,K), got {tuple(activation.shape)}.")
    if clip_level.ndim != 1 or int(clip_level.numel()) != int(activation.shape[1]):
        raise ValueError(
            f"clip_level shape {tuple(clip_level.shape)} != "
            f"channels={int(activation.shape[1])}."
        )
    abs_x = activation.abs().to(torch.float32)
    frac = (abs_x > clip_level.unsqueeze(0)).to(torch.float64).mean(dim=0)
    return (frac * 100.0).cpu().numpy()


def _plot_clip_pct_by_channel(
    pct: np.ndarray,
    *,
    output_path: Path,
    title: str,
) -> None:
    """Scatter: channel idx → outlier clip % for one linear."""
    if pct.ndim != 1:
        raise ValueError(f"Expected 1-D pct, got shape {pct.shape}.")
    xs = np.arange(int(pct.shape[0]))
    fig, ax = plt.subplots(figsize=(14, 4.5), constrained_layout=True)
    ax.scatter(xs, pct, s=6, c="#4C78A8", alpha=0.85, linewidths=0)
    ax.set_xlabel("channel idx")
    ax.set_ylabel("outlier clip %")
    ax.set_ylim(bottom=0.0)
    mean_pct = float(pct.mean()) if pct.size else 0.0
    max_pct = float(pct.max()) if pct.size else 0.0
    n_pos = int((pct > 0.0).sum()) if pct.size else 0
    ax.set_title(
        f"{title}\n"
        f"channels={pct.shape[0]}  clip%>0: {n_pos}  "
        f"mean={mean_pct:.2f}%  max={max_pct:.2f}%",
        fontsize=10,
    )
    ax.grid(True, alpha=0.3)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {output_path}")


def _summarize_by_type(
    labels: list[str],
    mask: torch.Tensor,
    values: torch.Tensor,
) -> list[tuple[str, int, int, float, float]]:
    """Per coarse type: (type, n_outlier, n_total, max_abs, mean_abs_outliers)."""
    abs_v = values.abs().cpu().numpy()
    m = mask.cpu().numpy().astype(bool)
    rows: list[tuple[str, int, int, float, float]] = []
    for t in TOKEN_TYPES:
        idxs = [i for i, lab in enumerate(labels) if _coarse_type(lab) == t]
        if not idxs:
            continue
        sub_m = m[idxs]
        n_out = int(sub_m.sum())
        max_abs = float(abs_v[idxs].max()) if idxs else 0.0
        mean_out = float(abs_v[idxs][sub_m].mean()) if n_out else 0.0
        rows.append((t, n_out, len(idxs), max_abs, mean_out))
    return rows


def _print_channel_report(
    *,
    channel: int,
    ch_amax: float,
    ch_med: float,
    ratio: float,
    labels: list[str],
    col: torch.Tensor,
    clip_level: float,
    rest_max: float,
    tip_detail: str,
    metas: list[SampleMeta],
    max_list: int,
    fit_tokens: str = DEFAULT_FIT_TOKENS,
) -> torch.Tensor:
    mask = _token_outlier_mask(col, clip_level)
    thr = float(clip_level)
    n_out = int(mask.sum().item())
    n_tok = int(col.numel())
    abs_col = col.abs()
    print("\n" + "=" * 72)
    print(
        f"channel={channel}  channel_amax={ch_amax:.4g}  "
        f"ch_amax/median={ratio:.2f}  (median_ch_amax={ch_med:.4g})"
    )
    print(
        f"token outliers: {n_out}/{n_tok}  "
        f"(tip={fit_tokens}: {tip_detail}; "
        f"rest_max={rest_max:.4g} → clip={thr:.4g})"
    )
    print(
        f"token |x| stats: min={float(abs_col.min()):.4g}  "
        f"median={float(abs_col.median()):.4g}  "
        f"mean={float(abs_col.mean()):.4g}  "
        f"max={float(abs_col.max()):.4g}"
    )
    if n_out == n_tok:
        print(">>> ALL tokens are outliers on this channel.")
    elif n_out == 0:
        print(">>> No tokens exceed the token-level threshold.")
    else:
        print(">>> Only a SUBSET of tokens are outliers on this channel.")

    print("\nBy token type:")
    print(
        f"{'type':16s}  {'out':>6s}  {'total':>6s}  {'out%':>7s}  "
        f"{'max|x|':>10s}  {'mean|x|_out':>12s}"
    )
    for t, n_o, n_t, mx, mean_o in _summarize_by_type(labels, mask, col):
        pct = 100.0 * n_o / n_t if n_t else 0.0
        print(
            f"{t:16s}  {n_o:6d}  {n_t:6d}  {pct:6.1f}%  "
            f"{mx:10.4g}  {mean_o:12.4g}"
        )

    # Per-sample breakdown for image vs state vs task.
    print("\nPer-sample outlier counts (coarse types):")
    offset = 0
    for meta in metas:
        sl = slice(offset, offset + meta.n_per_sample)
        m_s = mask[sl]
        labs = list(meta.labels)
        counts: dict[str, int] = {}
        for i, flag in enumerate(m_s.tolist()):
            if not flag:
                continue
            counts[_coarse_type(labs[i])] = counts.get(_coarse_type(labs[i]), 0) + 1
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "(none)"
        print(
            f"  sample {meta.sample_index:02d}: lang_len={meta.lang_len}  "
            f"n_ps={meta.n_per_sample}  outliers={int(m_s.sum())}  [{parts}]"
        )
        print(f"    prompt: {meta.prompt[:100]!r}...")
        offset += meta.n_per_sample

    # List top individual outlier tokens.
    out_idx = torch.nonzero(mask, as_tuple=False).flatten()
    if out_idx.numel() > 0:
        scores = abs_col[out_idx]
        order = torch.argsort(scores, descending=True)
        show = order[:max_list]
        print(f"\nTop-{min(max_list, int(out_idx.numel()))} outlier tokens:")
        print(
            f"{'rank':>4s}  {'tok':>6s}  {'sample':>6s}  {'local':>6s}  "
            f"{'|x|':>10s}  {'type':16s}  detail"
        )
        for rank, oi in enumerate(show.tolist(), start=1):
            global_i = int(out_idx[oi].item())
            sample_i, local_i, detail = _locate_token(global_i, metas)
            lab = labels[global_i]
            print(
                f"{rank:4d}  {global_i:6d}  {sample_i:6d}  {local_i:6d}  "
                f"{float(abs_col[global_i]):10.4g}  {lab:16s}  {detail}"
            )
    return mask


def _locate_token(
    global_i: int, metas: list[SampleMeta]
) -> tuple[int, int, str]:
    offset = 0
    for meta in metas:
        if offset <= global_i < offset + meta.n_per_sample:
            local = global_i - offset
            label = meta.labels[local] if local < len(meta.labels) else "?"
            if label.startswith("image["):
                try:
                    cam = int(label[len("image[") : -1])
                except ValueError:
                    cam = -1
                ppi = _patches_per_image(meta)
                cam_locals = [
                    i
                    for i, lab in enumerate(meta.labels)
                    if lab == f"image[{cam}]"
                ]
                try:
                    patch = cam_locals.index(local)
                except ValueError:
                    patch = -1
                detail = (
                    f"{label} cam={cam} patch={patch}"
                    f"/{ppi[cam] if 0 <= cam < len(ppi) else '?'}"
                )
            else:
                detail = f"{label} local={local}/{meta.n_per_sample}"
            return meta.sample_index, local, detail
        offset += meta.n_per_sample
    return -1, -1, "?"


def _patch_grid(num_patches: int, image_hw: tuple[int, int]) -> tuple[int, int]:
    """Return ``(grid_side, patch_size)`` for a square patch grid on ``(H, W)``."""
    h, w = image_hw
    if h != w:
        raise ValueError(f"Expected square image for patch overlay, got H={h} W={w}.")
    grid = int(round(num_patches**0.5))
    if grid * grid != num_patches:
        raise ValueError(f"num_patches={num_patches} is not a square grid.")
    if h % grid != 0:
        raise ValueError(f"image size {h} not divisible by grid {grid}.")
    return grid, h // grid


def _image_grid_for_cam(meta: SampleMeta, cam: int) -> tuple[int, int] | None:
    """Merged (grid_h, grid_w) for one camera, or None if unknown/non-rect."""
    if 0 <= cam < len(meta.image_grids):
        return meta.image_grids[cam]
    ppi = _patches_per_image(meta)
    if not (0 <= cam < len(ppi)):
        return None
    n = ppi[cam]
    g = int(round(n**0.5))
    if g * g != n:
        return None
    return g, g


def _can_overlay_image_patches(metas: list[SampleMeta]) -> bool:
    """True when every sample/cam has a rectangular grid that tiles the display."""
    if not metas:
        return False
    for meta in metas:
        if meta.images.ndim != 4 or meta.images.shape[0] != meta.num_images:
            return False
        for cam in range(meta.num_images):
            grid = _image_grid_for_cam(meta, cam)
            if grid is None:
                return False
            gh, gw = grid
            h, w = int(meta.images.shape[1]), int(meta.images.shape[2])
            if gh <= 0 or gw <= 0 or h % gh != 0 or w % gw != 0:
                return False
            ppi = _patches_per_image(meta)
            if cam >= len(ppi) or ppi[cam] != gh * gw:
                return False
    return True


def _prompt_for_display(prompt: str, *, width: int = 42) -> str:
    """Wrapped prompt text for the per-sample label column."""
    text = " ".join(prompt.split())
    return textwrap.fill(text, width=width)


def _plot_image_outlier_patches(
    *,
    col: torch.Tensor,
    mask: torch.Tensor,
    metas: list[SampleMeta],
    channel: int,
    output_path: Path,
    title: str,
) -> None:
    """Overlay outlier image-patch boxes on the model-facing camera frames."""
    del channel  # reserved for callers / future per-channel styling
    if not metas:
        raise ValueError("metas is empty.")
    if not _can_overlay_image_patches(metas):
        print(
            f"Skip image patch overlay ({output_path}): non-square / "
            "non-tiling GR00T grids or missing display images; "
            "by_token.png is still written."
        )
        return
    num_images = metas[0].num_images
    n_samples = len(metas)
    abs_col = col.abs().cpu()
    # Extra left column holds the per-sample prompt text.
    fig, axes = plt.subplots(
        n_samples,
        num_images + 1,
        figsize=(3.2 + 4.2 * num_images, 4.0 * n_samples),
        squeeze=False,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15] + [1.0] * num_images},
    )
    fig.suptitle(title, fontsize=12)
    cam_names = {0: "cam0/image", 1: "cam1/wrist"}

    offset = 0
    for row, meta in enumerate(metas):
        if meta.images.ndim != 4 or meta.images.shape[0] != num_images:
            raise RuntimeError(
                f"sample {meta.sample_index}: bad images shape {meta.images.shape}."
            )
        h, w = int(meta.images.shape[1]), int(meta.images.shape[2])
        sample_mask = mask[offset : offset + meta.n_per_sample]
        sample_abs = abs_col[offset : offset + meta.n_per_sample]

        text_ax = axes[row, 0]
        text_ax.set_axis_off()
        text_ax.text(
            0.0,
            0.5,
            f"s{meta.sample_index:02d}\n{_prompt_for_display(meta.prompt)}",
            transform=text_ax.transAxes,
            va="center",
            ha="left",
            fontsize=8,
            wrap=True,
        )

        for cam in range(num_images):
            ax = axes[row, cam + 1]
            ax.imshow(meta.images[cam])
            ax.set_axis_off()
            cam_locals = [
                i
                for i, lab in enumerate(meta.labels)
                if lab == f"image[{cam}]"
            ]
            cam_out = [i for i in cam_locals if bool(sample_mask[i].item())]
            grid = _image_grid_for_cam(meta, cam)
            assert grid is not None
            gh, gw = grid
            patch_h, patch_w = h // gh, w // gw
            if cam_out:
                vmax = float(sample_abs[cam_out].max().item())
            else:
                vmax = 1.0
            for local_i in cam_out:
                patch_i = cam_locals.index(local_i)
                r, c = divmod(patch_i, gw)
                mag = float(sample_abs[local_i].item())
                # Hotter color = larger |activation|.
                t = mag / max(vmax, 1e-30)
                color = (1.0, 1.0 - 0.7 * t, 0.0)
                ax.add_patch(
                    Rectangle(
                        (c * patch_w, r * patch_h),
                        patch_w,
                        patch_h,
                        fill=False,
                        edgecolor=color,
                        linewidth=1.6,
                    )
                )
            name = cam_names.get(cam, f"cam{cam}")
            ax.set_title(
                f"{name}  out={len(cam_out)}",
                fontsize=9,
            )
        offset += meta.n_per_sample

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    print(f"Wrote {output_path}")


def _plot_channel(
    *,
    col: torch.Tensor,
    labels: list[str],
    mask: torch.Tensor,
    channel: int,
    thr: float,
    output_path: Path,
    title: str,
) -> None:
    abs_v = col.abs().cpu().numpy()
    xs = np.arange(abs_v.shape[0])
    fig, ax = plt.subplots(figsize=(14, 5.2), constrained_layout=True)
    plotted = set()
    for t in TOKEN_TYPES:
        idxs = [i for i, lab in enumerate(labels) if _coarse_type(lab) == t]
        if not idxs:
            continue
        ax.scatter(
            xs[idxs],
            abs_v[idxs],
            s=8,
            c=TOKEN_COLORS[t],
            label=t,
            alpha=0.85,
            linewidths=0,
        )
        plotted.add(t)
    # Highlight outliers with a black edge.
    out_i = torch.nonzero(mask, as_tuple=False).flatten().cpu().numpy()
    n_tok = int(mask.numel())
    n_out = int(out_i.size)
    n_norm = n_tok - n_out
    out_pct = 100.0 * n_out / n_tok if n_tok else 0.0
    norm_pct = 100.0 * n_norm / n_tok if n_tok else 0.0
    if out_i.size:
        ax.scatter(
            xs[out_i],
            abs_v[out_i],
            s=28,
            facecolors="none",
            edgecolors="black",
            linewidths=0.6,
            label="outlier",
        )

    # Reference lines: outlier threshold + channel |x| percentiles over all tokens.
    # (SmoothQuant's smooth_act_percentile is per-forward then max; these global
    # lines are still a useful visual of how aggressive each cut is on this plot.)
    pct_specs = (
        (50.0, "#7f7f7f", ":"),
        (95.0, "#2ca02c", "-"),
        (99.0, "#1f77b4", "-"),
        (99.5, "#9467bd", "-"),
        (99.9, "#ff7f0e", "-"),
    )
    pct_vals = {
        p: float(np.percentile(abs_v, p)) for p, _, _ in pct_specs
    }
    amax = float(abs_v.max()) if abs_v.size else 0.0
    ax.axhline(thr, color="red", linestyle="--", linewidth=1.0, label=f"thr={thr:.3g}")
    for p, color, ls in pct_specs:
        v = pct_vals[p]
        ax.axhline(
            v,
            color=color,
            linestyle=ls,
            linewidth=1.1,
            label=f"p{p:g}={v:.3g}",
        )
    ax.axhline(
        amax,
        color="black",
        linestyle=":",
        linewidth=1.0,
        label=f"max={amax:.3g}",
    )
    ax.set_xlabel("token index (concatenated samples)")
    ax.set_ylabel(f"|activation[:, {channel}]|")
    ax.set_title(
        f"{title}\n"
        f"outlier={n_out}/{n_tok} ({out_pct:.1f}%)  |  "
        f"normal={n_norm}/{n_tok} ({norm_pct:.1f}%)  |  "
        f"p95={pct_vals[95.0]:.3g}  p99={pct_vals[99.0]:.3g}  "
        f"p99.5={pct_vals[99.5]:.3g}  p99.9={pct_vals[99.9]:.3g}  max={amax:.3g}",
        fontsize=10,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncols=3, loc="upper right")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {output_path}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="pi05",
        help="Model kind: selects adapter, default config, and token layout.",
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--calibration-data", required=True)
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument(
        "--plot-calibration-data",
        default=None,
        help=(
            "Calibration npz whose leading samples are drawn in "
            "image_outliers.png. Clip thresholds still use --calibration-data "
            "and --num-samples. Those plot samples must occur in the fit set."
        ),
    )
    p.add_argument(
        "--plot-top-clip-samples",
        type=int,
        default=0,
        help=(
            "Draw image_outliers.png for this many fit samples with the most "
            "clipped image tokens (summed over layers). 0 keeps the previous "
            "plot-sample rule. Mutually exclusive with --plot-calibration-data."
        ),
    )
    p.add_argument(
        "--plot-smallest-selected",
        action="store_true",
        help=(
            "Also write image/token plots for the MAD-selected outlier channels "
            "with the smallest amax, under selected_amax_smallest/. The amax "
            "largest channels go under amax_largest/."
        ),
    )
    p.add_argument(
        "--plot-num-samples",
        type=int,
        default=8,
        help=(
            "How many leading samples of --plot-calibration-data to draw. "
            "Ignored when --plot-calibration-data is omitted (every fit sample is drawn)."
        ),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--params-dtype", default="bfloat16")
    p.add_argument(
        "--embodiment-tag",
        default=None,
        dest="embodiment_tag",
        help="GR00T processor embodiment tag (e.g. LIBERO_PANDA). Only with --model groot_n17.",
    )
    p.add_argument(
        "--processor-model-name-or-path",
        default=None,
        dest="processor_model_name_or_path",
        help=(
            "Local Cosmos/VLM path for GR00T tokenizer + image preprocessor "
            f"(default: {DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH}). "
            "Only with --model groot_n17."
        ),
    )
    p.add_argument(
        "--layer-regex",
        default=None,
        help=(
            "Regex over target module names; may match multiple linears. "
            "Default depends on --model "
            f"(pi05: {DEFAULT_LAYER_REGEX['pi05']!r}; "
            f"groot_n17: {DEFAULT_LAYER_REGEX['groot_n17']!r})."
        ),
    )
    p.add_argument(
        "--top-channels",
        type=int,
        default=3,
        help="How many worst channels to inspect per linear.",
    )
    p.add_argument(
        "--top-by",
        choices=("amax", "clip"),
        default="amax",
        help=(
            "Rank channels by 'amax' (channel abs-max, default) or "
            "'clip' (outlier clip %%). 'clip' picks the channels where "
            "tip-clip removes the most tokens."
        ),
    )
    p.add_argument(
        "--outlier-kappa",
        type=float,
        default=0.0,
        help=(
            "κ for tip-clip a_j=min(max, κ·P_β(|tip|)); 0=off (default). "
            "With --outlier-bulk-percentile. Mutually exclusive with "
            "--outlier-std-k>0."
        ),
    )
    p.add_argument(
        "--outlier-bulk-percentile",
        type=float,
        default=0.0,
        help=(
            "Bulk percentile β for κ×P_β; 0=off (default). Required in "
            "(0, 100) when --outlier-kappa>0; must stay 0 with --outlier-std-k."
        ),
    )
    p.add_argument(
        "--outlier-std-k",
        type=float,
        default=0.0,
        help=(
            "k for tip-clip a_j=min(max, mean+k·std); 0=off (default). "
            "Mutually exclusive with --outlier-kappa>0."
        ),
    )
    p.add_argument(
        "--fit-tokens",
        choices=("image", "image_lang_pad", "all"),
        default=DEFAULT_FIT_TOKENS,
        help=(
            "Tip-token scope for outlier clip "
            f"(default {DEFAULT_FIT_TOKENS})."
        ),
    )
    p.add_argument("--max-list", type=int, default=40)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tools/img/act_channel_token_outliers"),
    )
    p.add_argument("-v", "--verbose", action="count", default=1)
    return p


def _adapter_kwargs(args: argparse.Namespace) -> dict:
    kwargs: dict = {
        "checkpoint_path": args.checkpoint,
        "device": args.device,
        "params_dtype": args.params_dtype,
        "calibration_source": "file",
        "calibration_data_path": args.calibration_data,
    }
    if args.model == "groot_n17":
        if args.embodiment_tag is not None:
            kwargs["embodiment_tag"] = args.embodiment_tag
        kwargs["processor_model_name_or_path"] = (
            args.processor_model_name_or_path
            or DEFAULT_PROCESSOR_MODEL_NAME_OR_PATH
        )
    else:
        if args.embodiment_tag is not None:
            raise SystemExit(
                "--embodiment-tag is only valid with --model groot_n17."
            )
        if args.processor_model_name_or_path is not None:
            raise SystemExit(
                "--processor-model-name-or-path is only valid with "
                "--model groot_n17."
            )
    return kwargs


def _print_sample_banner(metas: list[SampleMeta], labels: list[str]) -> None:
    type_counts: dict[str, int] = {}
    for lab in labels:
        type_counts[_coarse_type(lab)] = type_counts.get(_coarse_type(lab), 0) + 1
    print(
        f"samples={len(metas)}  n_img={metas[0].n_img}  "
        f"num_images={metas[0].num_images}  "
        f"patches/image={_patches_per_image(metas[0])}"
    )
    print("token type counts:", dict(sorted(type_counts.items())))


def _write_layer_reports(
    *,
    layer_name: str,
    layer_dir: Path,
    labels: list[str],
    metas: list[SampleMeta],
    fit_tokens: str,
    rule_label: str,
    top_channels: int,
    top_by: str,
    max_list: int,
    clip_level: torch.Tensor,
    rest_max: torch.Tensor,
    tip_detail: str,
    clip_pct: np.ndarray,
    ch_amax: torch.Tensor,
    column_of,
    channels: list[tuple[int, float, float, float]] | None = None,
    image_sample_order: list[int] | None = None,
) -> None:
    """Plot clip% and the top channels. ``column_of(ch)`` is that channel's |x|."""
    layer_dir.mkdir(parents=True, exist_ok=True)
    _plot_clip_pct_by_channel(
        clip_pct,
        output_path=layer_dir / "clip_pct_by_channel.png",
        title=(
            f"{layer_name}  outlier clip % by channel  "
            f"(tip={fit_tokens}, {rule_label})"
        ),
    )
    if channels is None:
        if top_by == "clip":
            channels = _channel_outliers_by_clip(
                clip_pct, ch_amax, top_k=top_channels
            )
        else:
            channels = _rank_by_amax(ch_amax, top_k=top_channels)
    for ch, ch_max, ch_med, ratio in channels:
        col = column_of(ch)
        thr = float(clip_level[ch].item())
        mask = _print_channel_report(
            channel=ch,
            ch_amax=ch_max,
            ch_med=ch_med,
            ratio=ratio,
            labels=labels,
            col=col,
            clip_level=thr,
            rest_max=float(rest_max[ch].item()),
            tip_detail=tip_detail,
            metas=metas,
            max_list=max_list,
            fit_tokens=fit_tokens,
        )
        ch_dir = layer_dir / str(ch)
        ch_dir.mkdir(parents=True, exist_ok=True)
        title = (
            f"{layer_name}  ch={ch}  "
            f"|amax|={ch_max:.3g} ({ratio:.1f}×med)  "
            f"token_out={int(mask.sum())}/{mask.numel()}"
        )
        _plot_channel(
            col=col,
            labels=labels,
            mask=mask,
            channel=ch,
            thr=float(thr),
            output_path=ch_dir / "by_token.png",
            title=title,
        )
        plot_col, plot_mask, plot_metas = _take_plot_tokens(
            col, mask, metas, sample_order=image_sample_order
        )
        _plot_image_outlier_patches(
            col=plot_col,
            mask=plot_mask,
            metas=plot_metas,
            channel=ch,
            output_path=ch_dir / "image_outliers.png",
            title=title + "  |  image patch boxes (yellow→red = larger |x|)",
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    if args.num_samples < 1:
        raise SystemExit("--num-samples must be >= 1.")
    if args.plot_top_clip_samples < 0:
        raise SystemExit("--plot-top-clip-samples must be >= 0.")
    if args.plot_calibration_data is not None and args.plot_top_clip_samples > 0:
        raise SystemExit(
            "--plot-calibration-data and --plot-top-clip-samples are mutually exclusive."
        )
    if args.plot_smallest_selected and args.outlier_std_k <= 0:
        raise SystemExit("--plot-smallest-selected requires --outlier-std-k > 0.")
    if args.layer_regex is None:
        args.layer_regex = DEFAULT_LAYER_REGEX[args.model]
    kappa, bulk_p, std_k = _resolve_outlier_rule(
        kappa=args.outlier_kappa,
        bulk_percentile=args.outlier_bulk_percentile,
        std_k=args.outlier_std_k,
    )
    rule_label = _outlier_rule_label(
        kappa=kappa, bulk_percentile=bulk_p, std_k=std_k
    )
    print(
        f"model={args.model}  outlier rule: tip={args.fit_tokens}, "
        f"{rule_label}"
    )

    adapter = get_adapter(args.model, **_adapter_kwargs(args))
    model = adapter.build_model()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    hits = _find_layers(model, config, args.layer_regex)
    layer_idxs = [_down_layer_index(name) for name, _, _ in hits]
    disambiguate = len(layer_idxs) != len(set(layer_idxs))
    print(f"matched {len(hits)} linear(s):")
    for name, scope, _ in hits:
        print(f"  {name}  (scope={scope})")

    plot_keys = (
        None
        if args.plot_calibration_data is None
        else _plot_sample_keys(args.plot_calibration_data, args.plot_num_samples)
    )
    layers = [(name, mod) for name, _, mod in hits]
    if std_k > 0.0:
        return _analyze_std_k_streaming(
            adapter,
            model,
            hits,
            layers,
            args,
            std_k=std_k,
            rule_label=rule_label,
            disambiguate=disambiguate,
            plot_keys=plot_keys,
        )

    activations, metas = _collect_layers(
        adapter,
        model,
        layers,
        num_samples=args.num_samples,
        model_kind=args.model,
        plot_keys=plot_keys,
    )
    _check_plot_samples(metas, plot_keys)
    labels = _all_labels(metas)
    _print_sample_banner(metas, labels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for layer_name, _scope, _mod in hits:
        activation = activations[layer_name]
        if len(labels) != activation.shape[0]:
            raise RuntimeError(
                f"{layer_name}: labels={len(labels)} != "
                f"activation tokens={activation.shape[0]}."
            )
        print(f"\nlayer={layer_name}  activation shape={tuple(activation.shape)}")
        clip_level, rest_max, tip_detail = _fit_clip_levels(
            activation,
            labels,
            kappa=kappa,
            bulk_percentile=bulk_p,
            std_k=std_k,
            fit_tokens=args.fit_tokens,
            model_kind=args.model,
        )
        clip_pct = _channel_outlier_clip_pct(activation, clip_level)
        ch_amax = activation.abs().amax(dim=0)

        def column_of(ch: int, _activation=activation) -> torch.Tensor:
            return _activation[:, ch]

        _write_layer_reports(
            layer_name=layer_name,
            layer_dir=_layer_out_dir(
                args.output_dir, layer_name, disambiguate=disambiguate
            ),
            labels=labels,
            metas=metas,
            fit_tokens=args.fit_tokens,
            rule_label=rule_label,
            top_channels=args.top_channels,
            top_by=args.top_by,
            max_list=args.max_list,
            clip_level=clip_level,
            rest_max=rest_max,
            tip_detail=tip_detail,
            clip_pct=clip_pct,
            ch_amax=ch_amax,
            column_of=column_of,
        )
    return 0


def _analyze_std_k_streaming(
    adapter,
    model,
    hits,
    layers: list[tuple[str, torch.nn.Module]],
    args,
    *,
    std_k: float,
    rule_label: str,
    disambiguate: bool,
    plot_keys: set[bytes] | None = None,
) -> int:
    """Fit mean+k·std without storing activations, then replay plotted columns."""
    streams = {name: _StdKStream() for name, _ in layers}

    def on_fit(name: str, flat: torch.Tensor, labels: list[str]) -> None:
        streams[name].update(
            flat, labels, fit_tokens=args.fit_tokens, model_kind=args.model
        )

    print("std-k pass 1: streaming tip mean+std (activations are not stored)")
    _, metas = _collect_layers(
        adapter,
        model,
        layers,
        num_samples=args.num_samples,
        model_kind=args.model,
        on_act=on_fit,
        plot_keys=plot_keys,
    )
    _check_plot_samples(metas, plot_keys)
    labels = _all_labels(metas)
    _print_sample_banner(metas, labels)

    fitted: dict[str, tuple[torch.Tensor, torch.Tensor, str]] = {}
    for name, _scope, _mod in hits:
        stream = streams[name]
        if stream.token_amax is None or stream.token_n != len(labels):
            raise RuntimeError(
                f"{name}: streamed tokens={stream.token_n} != labels={len(labels)}."
            )
        fitted[name] = stream.fit(std_k)
        k = int(stream.token_amax.numel())
        print(f"\nlayer={name}  activation shape=({stream.token_n}, {k})")

    def _replay(
        channels_for: dict[str, list[int] | None],
        *,
        image_clip_counts: list[int] | None = None,
    ) -> dict[str, _ClipReplay]:
        replays = {
            name: _ClipReplay(fitted[name][0], channels_for[name])
            for name, _, _ in hits
        }
        cursor = {"sample": 0, "layers": 0}
        n_layers = len(layers)

        def on_replay(name: str, flat: torch.Tensor, labs: list[str]) -> None:
            replays[name].update(
                flat, labs, fit_tokens=args.fit_tokens, model_kind=args.model
            )
            if image_clip_counts is not None:
                abs_x = flat.detach().to(dtype=torch.float32).abs()
                level = fitted[name][0].to(device=abs_x.device)
                image = torch.tensor(
                    [_coarse_type(lab) == "image" for lab in labs],
                    dtype=torch.bool,
                    device=abs_x.device,
                )
                if int(abs_x.shape[0]) != int(image.numel()):
                    raise RuntimeError(
                        f"{name}: tokens={int(abs_x.shape[0])} != labels={int(image.numel())}."
                    )
                hit = (abs_x > level).any(dim=1) & image
                image_clip_counts[cursor["sample"]] += int(hit.sum().item())
            cursor["layers"] += 1
            if cursor["layers"] == n_layers:
                cursor["layers"] = 0
                cursor["sample"] += 1

        _collect_layers(
            adapter,
            model,
            layers,
            num_samples=args.num_samples,
            model_kind=args.model,
            on_act=on_replay,
            store_images=False,
        )
        if cursor["sample"] != args.num_samples or cursor["layers"] != 0:
            raise RuntimeError(
                "Replay sample cursor ended at "
                f"sample={cursor['sample']} layers={cursor['layers']}."
            )
        return replays

    image_clip_counts = (
        [0] * args.num_samples if args.plot_top_clip_samples > 0 else None
    )
    if args.top_by == "amax":
        largest = {
            name: _rank_by_amax(streams[name].token_amax, top_k=args.top_channels)
            for name, _, _ in hits
        }
        smallest = None
        if args.plot_smallest_selected:
            smallest = {
                name: _smallest_selected_by_amax(
                    streams[name].token_amax, top_k=args.top_channels
                )
                for name, _, _ in hits
            }
        chosen_idx = {
            name: list(
                dict.fromkeys(
                    [ch for ch, _, _, _ in largest[name]]
                    + (
                        [ch for ch, _, _, _ in smallest[name]]
                        if smallest is not None
                        else []
                    )
                )
            )
            for name, _, _ in hits
        }
        print("std-k pass 2: clip counts + plotted channels")
        replays = _replay(chosen_idx, image_clip_counts=image_clip_counts)
        clip_pcts = {name: replays[name].clip_pct() for name, _, _ in hits}
        views: list[tuple[str, dict]] = [("amax_largest", largest)]
        if smallest is not None:
            views.append(("selected_amax_smallest", smallest))
        elif not args.plot_smallest_selected:
            views = [("", largest)]
    else:
        if args.plot_smallest_selected:
            raise SystemExit(
                "--plot-smallest-selected only supports --top-by amax."
            )
        print("std-k pass 2: clip counts")
        count_only = _replay(
            {name: None for name, _, _ in hits},
            image_clip_counts=image_clip_counts,
        )
        clip_pcts = {name: count_only[name].clip_pct() for name, _, _ in hits}
        largest = {
            name: _channel_outliers_by_clip(
                clip_pcts[name],
                streams[name].token_amax,
                top_k=args.top_channels,
            )
            for name, _, _ in hits
        }
        chosen_idx = {
            name: [ch for ch, _, _, _ in largest[name]] for name, _, _ in hits
        }
        print("std-k pass 3: plotted channels")
        replays = _replay(chosen_idx)
        views = [("", largest)]

    image_sample_order = None
    if image_clip_counts is not None:
        ranked = sorted(
            range(args.num_samples),
            key=lambda i: (-image_clip_counts[i], i),
        )
        n_plot = min(args.plot_top_clip_samples, args.num_samples)
        image_sample_order = ranked[:n_plot]
        print(
            "image_outliers.png samples, ranked by clipped image tokens "
            "(a token counts once per layer if any channel exceeds a_j):"
        )
        for sample_index in image_sample_order:
            prompt = metas[sample_index].prompt.replace("\n", " ")
            print(
                f"  sample {sample_index:3d}  image_clips={image_clip_counts[sample_index]:6d}  "
                f"{prompt[:80]!r}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for view_name, view_channels in views:
        if view_name:
            print(f"\nwriting {view_name}")
        for name, _scope, _mod in hits:
            clip_level, rest_max, tip_detail = fitted[name]
            cols = replays[name].columns()
            if int(cols.shape[0]) != len(labels):
                raise RuntimeError(
                    f"{name}: replay tokens={int(cols.shape[0])} != labels={len(labels)}."
                )
            index = {ch: i for i, ch in enumerate(chosen_idx[name])}

            def column_of(ch: int, _cols=cols, _index=index) -> torch.Tensor:
                return _cols[:, _index[ch]]

            layer_root = (
                args.output_dir / view_name if view_name else args.output_dir
            )
            _write_layer_reports(
                layer_name=name,
                layer_dir=_layer_out_dir(
                    layer_root, name, disambiguate=disambiguate
                ),
                labels=labels,
                metas=metas,
                fit_tokens=args.fit_tokens,
                rule_label=rule_label,
                top_channels=args.top_channels,
                top_by=args.top_by,
                max_list=args.max_list,
                clip_level=clip_level,
                rest_max=rest_max,
                tip_detail=tip_detail,
                clip_pct=clip_pcts[name],
                ch_amax=streams[name].token_amax,
                column_of=column_of,
                channels=view_channels[name],
                image_sample_order=image_sample_order,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
