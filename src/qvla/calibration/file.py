"""Offline calibration datasets — export in Docker, load during pack build.

File format (``.npz``)::

Version 2 (current) — arbitrary camera layout per benchmark::

    camera_keys        object  (C,)  e.g. ``head_camera``, ``primary``, …
    camera_images      uint8   (N, C, H, W, 3)
    states             float32 (N, D)
    task_descriptions  object  length N
    meta_json          str — provenance (``version``: 2, source, …)

Version 1 (legacy LIBERO two-cam layout) is still readable::

    images / wrist_images / states / task_descriptions / meta_json
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CALIBRATION_FILE_VERSION = 2
_SUPPORTED_VERSIONS = frozenset({1, 2})


def _camera_keys_from_batch(batch: dict) -> list[str]:
    images = batch.get("images", {})
    if not isinstance(images, dict) or not images:
        raise ValueError(
            "Each calibration batch must contain a non-empty 'images' dict; "
            f"got keys {sorted(batch)}."
        )
    return [str(key) for key in images.keys()]


def batches_to_arrays(batches: list[dict]) -> dict[str, Any]:
    """Stack calibration batches with whatever camera keys they carry."""
    if not batches:
        raise ValueError("Cannot save an empty calibration dataset.")
    camera_keys = _camera_keys_from_batch(batches[0])
    per_cam: list[list[np.ndarray]] = [[] for _ in camera_keys]
    states: list[np.ndarray] = []
    tasks: list[str] = []
    for batch in batches:
        keys = _camera_keys_from_batch(batch)
        if keys != camera_keys:
            raise ValueError(
                f"Camera key mismatch across batches: expected {camera_keys}, got {keys}."
            )
        images = batch["images"]
        for index, key in enumerate(camera_keys):
            per_cam[index].append(np.asarray(images[key], dtype=np.uint8))
        states.append(np.asarray(batch["states"], dtype=np.float32).reshape(-1))
        tasks.append(str(batch.get("task_description", "")))
    state_lens = {int(state.size) for state in states}
    if len(state_lens) != 1:
        raise ValueError(f"Inconsistent state dims across batches: {sorted(state_lens)}.")
    stacked = [np.stack(frames, axis=0) for frames in per_cam]
    return {
        "camera_keys": np.asarray(camera_keys, dtype=object),
        "camera_images": np.stack(stacked, axis=1),
        "states": np.stack(states, axis=0),
        "task_descriptions": np.asarray(tasks, dtype=object),
    }


def arrays_to_batches(arrays: dict[str, Any]) -> list[dict]:
    """Expand stacked v2 arrays back into calibration batches."""
    keys = [str(key) for key in np.asarray(arrays["camera_keys"]).tolist()]
    cams = np.asarray(arrays["camera_images"])
    if cams.ndim != 5:
        raise ValueError(
            f"camera_images must be (N, C, H, W, 3); got shape {tuple(cams.shape)}."
        )
    if cams.shape[1] != len(keys):
        raise ValueError(
            f"camera_images C={cams.shape[1]} does not match "
            f"camera_keys length {len(keys)}."
        )
    n = int(cams.shape[0])
    tasks = arrays["task_descriptions"]
    batches: list[dict] = []
    for i in range(n):
        batches.append(
            {
                "images": {
                    key: np.asarray(cams[i, c], dtype=np.uint8) for c, key in enumerate(keys)
                },
                "states": np.asarray(arrays["states"][i], dtype=np.float32),
                "task_description": str(tasks[i]),
            }
        )
    return batches


def _arrays_to_batches_v1(arrays: dict[str, Any]) -> list[dict]:
    n = int(arrays["images"].shape[0])
    tasks = arrays["task_descriptions"]
    batches: list[dict] = []
    for i in range(n):
        batches.append(
            {
                "images": {
                    "image": np.asarray(arrays["images"][i], dtype=np.uint8),
                    "wrist_image": np.asarray(arrays["wrist_images"][i], dtype=np.uint8),
                },
                "states": np.asarray(arrays["states"][i], dtype=np.float32),
                "task_description": str(tasks[i]),
            }
        )
    return batches


def save_calibration_dataset(
    path: str | Path,
    batches: list[dict],
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    """Write a version-2 calibration ``.npz`` (arbitrary camera layout)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = batches_to_arrays(batches)
    camera_keys = [str(key) for key in np.asarray(arrays["camera_keys"]).tolist()]
    header = {
        "version": CALIBRATION_FILE_VERSION,
        "num_samples": len(batches),
        "camera_keys": camera_keys,
    }
    if meta:
        header.update(meta)
        header["version"] = CALIBRATION_FILE_VERSION
        header["num_samples"] = len(batches)
        header["camera_keys"] = camera_keys
    np.savez_compressed(path, **arrays, meta_json=json.dumps(header))
    logger.info(
        "Wrote %d calibration samples (%d cams: %s) to %s",
        len(batches),
        len(camera_keys),
        camera_keys,
        path,
    )


def load_calibration_dataset(path: str | Path) -> tuple[list[dict], dict[str, Any]]:
    """Load a calibration ``.npz`` (v1 or v2) and return ``(batches, meta)``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration dataset not found: {path}")
    with np.load(path, allow_pickle=True) as data:
        if "meta_json" not in data.files:
            raise ValueError(f"Calibration file {path} is missing meta_json.")
        meta = json.loads(str(data["meta_json"]))
        version = int(meta.get("version", 0))
        if version not in _SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported calibration file version {version} "
                f"(supported: {sorted(_SUPPORTED_VERSIONS)})."
            )
        if version == 1:
            required = ("images", "wrist_images", "states", "task_descriptions")
            missing = [k for k in required if k not in data.files]
            if missing:
                raise ValueError(
                    f"Calibration file {path} is missing keys: {missing}. "
                    f"Found: {list(data.files)}"
                )
            arrays = {k: data[k] for k in required}
            batches = _arrays_to_batches_v1(arrays)
        else:
            required = ("camera_keys", "camera_images", "states", "task_descriptions")
            missing = [k for k in required if k not in data.files]
            if missing:
                raise ValueError(
                    f"Calibration file {path} is missing keys: {missing}. "
                    f"Found: {list(data.files)}"
                )
            arrays = {k: data[k] for k in required}
            batches = arrays_to_batches(arrays)
    logger.info("Loaded %d calibration samples from %s", len(batches), path)
    return batches, meta


def make_file_calibration_provider(path: str | Path) -> Callable[[int], Iterator[dict]]:
    """Return a provider that cycles through samples stored in ``path``."""
    batches, meta = load_calibration_dataset(path)
    stored = len(batches)

    def provider(num_samples: int) -> Iterator[dict]:
        if num_samples > stored:
            logger.warning(
                "Requested %d calibration samples but file %s only has %d; "
                "cycling through stored samples.",
                num_samples,
                path,
                stored,
            )
        for i in range(num_samples):
            yield batches[i % stored]

    provider.__calibration_meta__ = meta  # type: ignore[attr-defined]
    return provider


__all__ = [
    "CALIBRATION_FILE_VERSION",
    "arrays_to_batches",
    "batches_to_arrays",
    "load_calibration_dataset",
    "make_file_calibration_provider",
    "save_calibration_dataset",
]
