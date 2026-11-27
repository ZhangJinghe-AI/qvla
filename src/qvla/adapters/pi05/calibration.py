"""Calibration batch iterators for PI05."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Iterator

import numpy as np

from qvla.adapters.pi05.config import PI05AdapterConfig


logger = logging.getLogger(__name__)


def iter_calibration_batches(cfg: PI05AdapterConfig, num_samples: int, *, state_dim: int) -> Iterator[dict]:
    if cfg.calibration_source == "file":
        yield from _iter_file_batches(cfg, num_samples)
        return
    if not cfg.calibration_prompts:
        raise ValueError(
            "calibration_source='synthetic' requires calibration_prompts "
            "(e.g. 'calvin_abc_d' under qvla.calibration.prompt_sets)."
        )
    from qvla.calibration.prompts import load_prompt_list

    prompts = load_prompt_list(cfg.calibration_prompts)
    logger.info(
        "PI05Adapter: synthetic image/state with enumerated prompts "
        "(%s, n_prompts=%d).",
        cfg.calibration_prompts,
        len(prompts),
    )
    yield from _iter_synthetic_batches(
        num_samples,
        state_dim=state_dim,
        seed=cfg.seed,
        prompts=prompts,
    )


def _iter_synthetic_batches(
    num_samples: int,
    *,
    state_dim: int,
    seed: int,
    prompts: Sequence[str],
) -> Iterator[dict]:
    """Synthetic random image/state; prompts cycle through ``prompts``."""
    if not prompts:
        raise ValueError("Synthetic calibration requires a non-empty prompt pool.")
    rng = np.random.default_rng(seed)
    for i in range(num_samples):
        yield {
            "images": {
                "image": rng.integers(0, 255, (256, 256, 3), dtype=np.uint8),
                "wrist_image": rng.integers(0, 255, (256, 256, 3), dtype=np.uint8),
            },
            "states": rng.standard_normal(state_dim).astype(np.float32),
            "task_description": prompts[i % len(prompts)],
        }


def _iter_file_batches(cfg: PI05AdapterConfig, num_samples: int) -> Iterator[dict]:
    from qvla.calibration.file import make_file_calibration_provider

    if cfg.calibration_data_path is None:
        raise ValueError("calibration_source='file' requires calibration_data_path.")
    provider = make_file_calibration_provider(cfg.calibration_data_path)
    meta = getattr(provider, "__calibration_meta__", {})
    logger.info(
        "PI05Adapter: file calibration (%s, source=%s, suite=%s).",
        cfg.calibration_data_path,
        meta.get("source", "unknown"),
        meta.get("suite", "n/a"),
    )
    yield from provider(num_samples)
