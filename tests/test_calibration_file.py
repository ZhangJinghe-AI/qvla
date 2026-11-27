"""Tests for offline calibration file I/O (path B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PKG_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from qvla.calibration.file import (
    load_calibration_dataset,
    make_file_calibration_provider,
    save_calibration_dataset,
)
from qvla.calibration.prompts import load_prompt_list
from qvla.adapters.pi05 import PI05Adapter, PI05AdapterConfig
from qvla.adapters.pi05.calibration import _iter_synthetic_batches


def _write_min_pi05_checkpoint_config(checkpoint_dir: Path) -> None:
    (checkpoint_dir / "config.json").write_text(
        json.dumps(
            {
                "input_features": {"observation.state": {"shape": [8]}},
                "output_features": {"action": {"shape": [7]}},
                "image_resolution": [224, 224],
                "empty_cameras": 1,
                "tokenizer_max_length": 200,
            }
        ),
        encoding="utf-8",
    )


def _sample_batch(i: int) -> dict:
    rng = np.random.default_rng(i)
    img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    return {
        "images": {"image": img, "wrist_image": img.copy()},
        "states": rng.standard_normal(8).astype(np.float32),
        "task_description": f"task {i}",
    }


def test_save_load_roundtrip(tmp_path):
    batches = [_sample_batch(i) for i in range(3)]
    path = tmp_path / "calib.npz"
    save_calibration_dataset(path, batches, meta={"source": "test", "suite": "libero_object"})
    loaded, meta = load_calibration_dataset(path)
    assert meta["source"] == "test"
    assert meta["version"] == 2
    assert meta["num_samples"] == 3
    assert meta["camera_keys"] == ["image", "wrist_image"]
    assert len(loaded) == 3
    assert loaded[1]["task_description"] == "task 1"
    assert loaded[1]["images"]["image"].shape == (256, 256, 3)


def test_save_load_preserves_arbitrary_camera_keys(tmp_path):
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    batches = [
        {
            "images": {
                "head_camera": img,
                "left_camera": img + 1,
                "right_camera": img + 2,
            },
            "states": np.zeros(14, dtype=np.float32),
            "task_description": "robotwin",
        },
        {
            "images": {
                "head_camera": img + 3,
                "left_camera": img + 4,
                "right_camera": img + 5,
            },
            "states": np.ones(14, dtype=np.float32),
            "task_description": "robotwin-2",
        },
    ]
    path = tmp_path / "calib.npz"
    save_calibration_dataset(path, batches, meta={"source": "rollout"})
    loaded, meta = load_calibration_dataset(path)
    assert meta["camera_keys"] == ["head_camera", "left_camera", "right_camera"]
    assert list(loaded[0]["images"]) == ["head_camera", "left_camera", "right_camera"]
    assert loaded[1]["states"].shape == (14,)


def test_load_legacy_v1_file(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez_compressed(
        path,
        images=np.zeros((2, 4, 4, 3), dtype=np.uint8),
        wrist_images=np.ones((2, 4, 4, 3), dtype=np.uint8),
        states=np.zeros((2, 8), dtype=np.float32),
        task_descriptions=np.asarray(["a", "b"], dtype=object),
        meta_json=json.dumps({"version": 1, "num_samples": 2, "source": "legacy"}),
    )
    loaded, meta = load_calibration_dataset(path)
    assert meta["version"] == 1
    assert list(loaded[0]["images"]) == ["image", "wrist_image"]
    assert loaded[1]["task_description"] == "b"


def test_file_provider_cycles_when_requesting_more(tmp_path):
    path = tmp_path / "calib.npz"
    save_calibration_dataset(path, [_sample_batch(0), _sample_batch(1)])
    provider = make_file_calibration_provider(path)
    out = list(provider(5))
    assert len(out) == 5
    assert out[0]["task_description"] == "task 0"
    assert out[2]["task_description"] == "task 0"


def test_pi05_adapter_file_source(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    _write_min_pi05_checkpoint_config(ckpt)
    path = tmp_path / "calib.npz"
    save_calibration_dataset(path, [_sample_batch(0)])
    adapter = PI05Adapter(
        PI05AdapterConfig.from_checkpoint(
            ckpt,
            calibration_source="file",
            calibration_data_path=path,
        )
    )
    batches = list(adapter.iter_calibration_batches(1))
    assert batches[0]["task_description"] == "task 0"


def test_pi05_adapter_file_source_requires_path(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    _write_min_pi05_checkpoint_config(ckpt)
    adapter = PI05Adapter(
        PI05AdapterConfig.from_checkpoint(ckpt, calibration_source="file")
    )
    with pytest.raises(ValueError, match="calibration_data_path"):
        list(adapter.iter_calibration_batches(1))


def test_pi05_synthetic_uses_enumerated_prompts(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    _write_min_pi05_checkpoint_config(ckpt)
    adapter = PI05Adapter(
        PI05AdapterConfig.from_checkpoint(
            ckpt,
            calibration_source="synthetic",
            calibration_prompts="calvin_abc_d",
            seed=123,
        )
    )
    batches = list(adapter.iter_calibration_batches(3))
    prompts = load_prompt_list("calvin_abc_d")
    assert [b["task_description"] for b in batches] == [
        prompts[0],
        prompts[1],
        prompts[2],
    ]
    assert batches[0]["images"]["image"].dtype == np.uint8
    assert batches[0]["states"].shape == (8,)


def test_synthetic_requires_calibration_prompts(tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    _write_min_pi05_checkpoint_config(ckpt)
    adapter = PI05Adapter(
        PI05AdapterConfig.from_checkpoint(ckpt, calibration_source="synthetic")
    )
    with pytest.raises(ValueError, match="requires calibration_prompts"):
        list(adapter.iter_calibration_batches(1))


def test_iter_synthetic_batches_rejects_empty_prompts():
    with pytest.raises(ValueError, match="non-empty prompt pool"):
        list(_iter_synthetic_batches(1, state_dim=8, seed=0, prompts=()))


def test_load_prompt_list_calvin_abc_d():
    prompts = load_prompt_list("calvin_abc_d")
    assert len(prompts) == 32
    assert "grasp and lift the red block" in prompts
    assert load_prompt_list("calvin_abc_d.py") == prompts


def test_load_prompt_list_unknown():
    with pytest.raises(ValueError, match="Unknown calibration prompt set"):
        load_prompt_list("does_not_exist")
