"""Tests for GR00T calibration file → obs conversion."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qvla.adapters.groot.calibration import (
    _iter_synthetic_batches,
    file_batch_to_groot_obs,
    groot_outlier_token_keep_mask,
    iter_calibration_batches,
)
from qvla.adapters.groot.config import GR00TAdapterConfig
from qvla.calibration.prompts import load_prompt_list


def _libero_processor_stub():
    video = SimpleNamespace(modality_keys=["image", "wrist_image"], delta_indices=[0])
    state = SimpleNamespace(
        modality_keys=["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        delta_indices=[0],
    )
    language = SimpleNamespace(
        modality_keys=["annotation.human.action.task_description"],
        delta_indices=[0],
    )
    dims = {"x": 1, "y": 1, "z": 1, "roll": 1, "pitch": 1, "yaw": 1, "gripper": 2}
    norm_state = {k: {"dim": d} for k, d in dims.items()}
    return SimpleNamespace(
        embodiment_tag="libero_sim",
        modality_config={"video": video, "state": state, "language": language},
        norm_params={"libero_sim": {"state": norm_state}},
    )


def test_file_batch_to_groot_obs_libero_shape():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    batch = {
        "images": {"image": img, "wrist_image": img + 1},
        "states": np.arange(8, dtype=np.float32),
        "task_description": "pick up the bowl",
    }
    obs = file_batch_to_groot_obs(batch, _libero_processor_stub())
    assert set(obs) == {"video", "state", "language"}
    assert obs["video"]["image"].shape == (1, 1, 256, 256, 3)
    assert obs["video"]["wrist_image"].shape == (1, 1, 256, 256, 3)
    assert obs["state"]["x"].shape == (1, 1, 1)
    assert obs["state"]["gripper"].shape == (1, 1, 2)
    np.testing.assert_array_equal(obs["state"]["gripper"][0, 0], [6.0, 7.0])
    assert obs["language"]["annotation.human.action.task_description"] == [
        ["pick up the bowl"]
    ]


def test_file_batch_to_groot_obs_passthrough():
    ready = {"video": {"image": 1}, "state": {"x": 2}, "language": {"t": [["a"]]}}
    assert file_batch_to_groot_obs(ready, _libero_processor_stub()) is ready


def test_file_batch_to_groot_obs_maps_harness_camera_order():
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    batch = {
        "images": {"agentview": img, "wrist": img + 1},
        "states": np.arange(8, dtype=np.float32),
        "task_description": "pick",
    }
    obs = file_batch_to_groot_obs(batch, _libero_processor_stub())
    np.testing.assert_array_equal(obs["video"]["image"][0, 0], img)
    np.testing.assert_array_equal(obs["video"]["wrist_image"][0, 0], img + 1)


def test_file_batch_to_groot_obs_single_camera_simpler():
    video = SimpleNamespace(modality_keys=["primary"], delta_indices=[0])
    state = SimpleNamespace(modality_keys=["x"], delta_indices=[0])
    language = SimpleNamespace(
        modality_keys=["annotation.human.action.task_description"],
        delta_indices=[0],
    )
    processor = SimpleNamespace(
        embodiment_tag="simpler",
        modality_config={"video": video, "state": state, "language": language},
        norm_params={"simpler": {"state": {"x": {"dim": 3}}}},
    )
    img = np.full((8, 8, 3), 7, dtype=np.uint8)
    batch = {
        "images": {"primary": img},
        "states": np.arange(3, dtype=np.float32),
        "task_description": "move near",
    }
    obs = file_batch_to_groot_obs(batch, processor)
    assert list(obs["video"]) == ["primary"]
    np.testing.assert_array_equal(obs["video"]["primary"][0, 0], img)


def test_groot_outlier_token_keep_mask_image_and_pad():
    # left pad | img img | task | img | task | pad
    ids = torch.tensor([0, 10, 10, 5, 10, 6, 0])
    attn = torch.tensor([0, 1, 1, 1, 1, 1, 0])
    image = groot_outlier_token_keep_mask(
        ids, attn, token_scope="image", image_token_id=10
    )
    both = groot_outlier_token_keep_mask(
        ids, attn, token_scope="image_lang_pad", image_token_id=10
    )
    all_keep = groot_outlier_token_keep_mask(
        ids, attn, token_scope="all", image_token_id=10
    )
    assert image.tolist() == [False, True, True, False, True, False, False]
    assert both.tolist() == [True, True, True, False, True, False, True]
    assert all_keep.tolist() == [True] * 7


def test_groot_outlier_token_keep_mask_rejects_bad_scope():
    with pytest.raises(ValueError, match="token_scope"):
        groot_outlier_token_keep_mask(
            torch.tensor([1]),
            torch.tensor([1]),
            token_scope="task",
            image_token_id=10,
        )


def test_groot_synthetic_requires_calibration_prompts(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    cfg = GR00TAdapterConfig.from_checkpoint(ckpt, calibration_source="synthetic")
    with pytest.raises(ValueError, match="requires calibration_prompts"):
        list(iter_calibration_batches(cfg, _libero_processor_stub(), 1))


def test_groot_synthetic_uses_enumerated_prompts(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    cfg = GR00TAdapterConfig.from_checkpoint(
        ckpt,
        calibration_source="synthetic",
        calibration_prompts="calvin_abc_d",
        seed=0,
    )
    batches = list(iter_calibration_batches(cfg, _libero_processor_stub(), 2))
    prompts = load_prompt_list("calvin_abc_d")
    lang_key = "annotation.human.action.task_description"
    assert batches[0]["language"][lang_key] == [[prompts[0]]]
    assert batches[1]["language"][lang_key] == [[prompts[1]]]
    assert "image" in batches[0]["video"]
    assert "x" in batches[0]["state"]


def test_groot_iter_synthetic_rejects_empty_prompts():
    cfg = GR00TAdapterConfig(checkpoint_path="/tmp", calibration_prompts="x")
    with pytest.raises(ValueError, match="non-empty prompt pool"):
        next(
            _iter_synthetic_batches(
                cfg,
                _libero_processor_stub(),
                1,
                seed=0,
                prompts=tuple(),
            )
        )
