#!/usr/bin/env python
"""Are LLM activation outliers stuck on the same channels across samples?

Same three numbers as the DiT stickiness tools, but on paligemma / Qwen
prefix linears. MAD uses pack clip's selector on the tip tokens chosen by
``--fit-tokens`` (default ``image_lang_pad``). The spike view marks a
channel if any tip token has ``|x| > μ+3σ``. LLM prefix does not depend on
diffusion noise, so this run varies samples only.

Example::

    CUDA_VISIBLE_DEVICES=6 HF_ENDPOINT=https://hf-mirror.com uv run python \
      tools/analyze_llm_outlier_channel_stickiness.py \
      --checkpoint /data/share/pi05_libero_finetuned_v044 \
      --calibration-data ../calibration_data/libero_object_120_7_demo.npz \
      --num-samples 40 \
      --output-dir tools/img/llm_outlier_channel_stickiness_pi05_s40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_TOOLS))

import analyze_dit_matched_clip_action_impact as matched  # noqa: E402
import analyze_dit_outlier_channel_stickiness as stick  # noqa: E402
import analyze_dit_pool_psm_clip_action_rmse as rmse_tool  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402
from qvla.build.calibration_noise import (  # noqa: E402
    install_per_sample_calibration_noise,
)
from qvla.config import QVLAConfig  # noqa: E402
from qvla.runtime import list_target_modules  # noqa: E402

FIT_TOKENS = ("image", "image_lang_pad", "all")
LLM_VIEWS = ("topk", "mad")


def _llm_layers(model, regex: str | None, *, config: QVLAConfig):
    hits = [
        (name, module)
        for name, scope, module in list_target_modules(model, config)
        if scope == "llm"
    ]
    if regex:
        import re

        pattern = re.compile(regex)
        hits = [(name, module) for name, module in hits if pattern.search(name)]
    if not hits:
        raise RuntimeError("No LLM linears matched.")
    return sorted(
        hits,
        key=lambda item: (
            matched._layer_idx(item[0]),
            matched.KIND_ORDER.index(matched._layer_kind(item[0])),
        ),
    )


def _llm_channel_masks(
    abs_tc: torch.Tensor,
    tip_mask: torch.Tensor,
    *,
    std_k: float,
    topk: int,
) -> dict[str, torch.Tensor]:
    """MAD / top-k-amax on tip tokens. ``abs_tc`` is ``(T, C)``; mask is ``(T,)``."""
    if abs_tc.ndim != 2:
        raise ValueError(f"abs_tc must be (T, C), got {tuple(abs_tc.shape)}.")
    if tip_mask.ndim != 1 or int(tip_mask.shape[0]) != int(abs_tc.shape[0]):
        raise ValueError(
            "tip_mask must be (T,) matching abs_tc, "
            f"got {tuple(tip_mask.shape)} vs T={int(abs_tc.shape[0])}."
        )
    if tip_mask.dtype != torch.bool:
        raise ValueError(f"tip_mask must be bool, got {tip_mask.dtype}.")
    if float(std_k) <= 0.0:
        raise ValueError(f"std_k must be > 0, got {std_k}.")
    values = abs_tc.detach().to(dtype=torch.float32)
    keep = tip_mask.view(-1, 1)
    tip_abs = values.masked_fill(~keep, 0.0)
    amax = tip_abs.amax(dim=0, keepdim=True)
    return {
        "topk": stick._topk_select(amax[0], topk),
        "mad": stick._mad_select_batch(amax)[0],
    }


def _as_tc(
    x: torch.Tensor,
    *,
    n_tokens: int,
    width: int,
) -> torch.Tensor:
    """First sample's ``(T, C)``, dropping engine batch padding."""
    if int(x.shape[-1]) != int(width):
        raise RuntimeError(
            f"activation last dim {int(x.shape[-1])} != in_features={width}."
        )
    n_rows = int(x.numel() // int(width))
    if n_rows * int(width) != int(x.numel()):
        raise RuntimeError(
            f"activation numel={int(x.numel())} is not divisible by width={width}."
        )
    if n_rows < int(n_tokens):
        raise RuntimeError(
            f"activation rows={n_rows} < n_tokens={n_tokens}."
        )
    if n_rows % int(n_tokens) != 0:
        raise RuntimeError(
            f"activation rows={n_rows} not divisible by n_tokens={n_tokens}."
        )
    return x.reshape(n_rows // int(n_tokens), int(n_tokens), int(width))[0]


def _collect_llm_masks(
    adapter,
    targets: list[tuple[str, torch.nn.Module]],
    batches: list[dict],
    *,
    fit_tokens: str,
    std_k: float,
    topk: int,
) -> tuple[dict[str, dict[str, torch.Tensor]], torch.Tensor]:
    if fit_tokens not in FIT_TOKENS:
        raise ValueError(f"fit_tokens must be one of {FIT_TOKENS}, got {fit_tokens!r}.")
    num_samples = len(batches)
    device = next(adapter.engine.entry.model.parameters()).device
    widths = clipfit._widths(targets)
    buffers = {
        view: {
            name: torch.zeros(num_samples, int(widths[name]), dtype=torch.bool, device=device)
            for name, _ in targets
        }
        for view in LLM_VIEWS
    }
    sample_ids = torch.arange(num_samples, device=device, dtype=torch.int64)
    current_step: list[int | None] = [None]
    live_row: list[int] = [0]
    live_tip: list[torch.Tensor | None] = [None]
    live_n_tokens: list[int] = [1]
    captured: list[set[str]] = [set()]

    def make_hook(name: str):
        width = widths[name]

        def hook(_module, inputs):
            if current_step[0] is not None:
                return None
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"{name} did not receive a tensor input.")
            if live_tip[0] is None:
                raise RuntimeError("tip mask was not set.")
            if name in captured[0]:
                raise RuntimeError(f"{name} ran more than once during prefix.")
            abs_tc = _as_tc(
                inputs[0].detach(),
                n_tokens=live_n_tokens[0],
                width=width,
            ).abs()
            masks = _llm_channel_masks(
                abs_tc, live_tip[0], std_k=std_k, topk=topk
            )
            row = live_row[0]
            for view in LLM_VIEWS:
                buffers[view][name][row] = masks[view]
            captured[0].add(name)
            return None

        return hook

    def step_setter(step):
        current_step[0] = None if step is None else int(step)

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in targets
    ]
    try:
        for sample_index, batch in enumerate(batches):
            keep = adapter.calibration_outlier_token_keep_mask(
                batch, token_scope=fit_tokens
            )
            tip = keep[0] if isinstance(keep, tuple) else keep
            if tip.ndim != 1 or tip.dtype != torch.bool:
                raise RuntimeError(
                    f"tip mask must be 1-D bool, got {tuple(tip.shape)} {tip.dtype}."
                )
            live_n_tokens[0] = int(tip.shape[0])
            live_tip[0] = tip.to(device=device)
            live_row[0] = int(sample_index)
            captured[0] = set()
            print(
                f"[collect llm {sample_index + 1}/{num_samples}] tokens={live_n_tokens[0]}",
                flush=True,
            )
            request = rmse_tool._make_request(adapter, [batch], [sample_index], 0)
            current_step[0] = None
            _ = rmse_tool._run_engine(adapter, request, step_setter)
            missing = [name for name, _ in targets if name not in captured[0]]
            if missing:
                raise RuntimeError(
                    f"LLM prefix did not run: {missing[:5]}."
                )
    finally:
        for handle in handles:
            handle.remove()
    return buffers, sample_ids


def _score_llm(
    buffers: dict[str, dict[str, torch.Tensor]],
    sample_ids: torch.Tensor,
    targets: list[tuple[str, torch.nn.Module]],
) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {view: [] for view in LLM_VIEWS}
    for view in LLM_VIEWS:
        for name, _module in targets:
            stats = stick._site_stats(
                buffers[view][name], sample_ids, scope="sample"
            )
            stats["curve"] = stick._freq_curve(stats["freq"], stats["n_fwd"])
            rows[view].append(
                {
                    "layer": name,
                    "layer_idx": matched._layer_idx(name),
                    "kind": matched._layer_kind(name),
                    "step": 0,
                    "n": stats["n"],
                    "union": stats["union"],
                    "persist": stats["persist"],
                    "n_channels": stats["n_channels"],
                    "curve": stats["curve"],
                }
            )
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pi05", "groot_n17"), default="pi05")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-data", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument(
        "--fit-tokens",
        choices=FIT_TOKENS,
        default="image_lang_pad",
    )
    parser.add_argument("--outlier-std-k", type=float, default=3.0)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--layer-regex", default=None)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--embodiment-tag", default=None)
    parser.add_argument("--processor-model-name-or-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params-dtype", default="bfloat16")
    parser.add_argument("--build-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.num_samples < 2:
        raise ValueError("Need at least 2 samples to compare across samples.")
    if args.topk < 1:
        raise ValueError("topk must be >= 1.")
    if float(args.outlier_std_k) <= 0.0:
        raise ValueError("outlier-std-k must be > 0.")
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(args.checkpoint)
    if not args.calibration_data.is_file():
        raise FileNotFoundError(args.calibration_data)
    adapter = clipfit._adapter_from_args(args, max_batch_size=1)
    model = adapter.build_model()
    model.eval()
    adapter.warmup_for_calibration(model)
    config = QVLAConfig.for_model_kind(args.model)
    targets = _llm_layers(model, args.layer_regex, config=config)
    batches = list(adapter.iter_calibration_batches(args.num_samples))
    if len(batches) != args.num_samples:
        raise RuntimeError(
            f"Calibration produced {len(batches)} samples, expected {args.num_samples}."
        )
    install_per_sample_calibration_noise(
        adapter, build_seed=args.build_seed, noise_ensemble_k=1
    )
    print(
        f"model={args.model} scope=llm layers={len(targets)} "
        f"fit_tokens={args.fit_tokens} topk={args.topk} "
        f"samples=0..{args.num_samples - 1}",
        flush=True,
    )
    buffers, sample_ids = _collect_llm_masks(
        adapter,
        targets,
        batches,
        fit_tokens=args.fit_tokens,
        std_k=args.outlier_std_k,
        topk=args.topk,
    )
    gpu_rows = _score_llm(buffers, sample_ids, targets)
    by_view = {view: stick._to_cpu_rows(gpu_rows[view]) for view in LLM_VIEWS}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for view in LLM_VIEWS:
        stick._write_site_csv(by_view[view], args.output_dir / f"by_site_{view}.csv")
    stick._write_summary(
        args.output_dir / "summary.txt",
        model=args.model,
        num_samples=args.num_samples,
        noise_ensemble_k=1,
        layers=len(targets),
        skip_first_token=False,
        persist_scope="sample",
        by_view=by_view,
    )
    header = (
        f"scope=llm fit_tokens={args.fit_tokens} topk={args.topk}\n"
        + (args.output_dir / "summary.txt").read_text(encoding="utf-8")
    )
    (args.output_dir / "summary.txt").write_text(header, encoding="utf-8")
    stick._plot_freq(
        by_view,
        args.output_dir / "appearance_rate.png",
        title=(
            f"{args.model} LLM outlier-channel appearance  "
            f"n={args.num_samples} topk={args.topk} tokens={args.fit_tokens}"
        ),
    )
    topk = stick._mean_fields(by_view["topk"])
    mad = stick._mean_fields(by_view["mad"])
    print(
        f"topk n={topk['n']:.2f} N={topk['union']:.2f} N/n={topk['union_over_n']:.2f} "
        f"persist={topk['persist']:.3f} {stick._verdict(topk['n'], topk['union'], topk['persist'])}",
        flush=True,
    )
    print(
        f"MAD n={mad['n']:.2f} N={mad['union']:.2f} N/n={mad['union_over_n']:.2f} "
        f"persist={mad['persist']:.3f} {stick._verdict(mad['n'], mad['union'], mad['persist'])}",
        flush=True,
    )
    print(f"wrote {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
