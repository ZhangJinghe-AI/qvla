"""Tests for batched GR00T request building with variable prompt lengths."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qvla.adapters.groot.obs import _merge_groot_observations, build_groot_request


def _sample(task: str) -> dict:
    return {
        "video": {"image": np.zeros((1, 1, 4, 4, 3), dtype=np.uint8)},
        "state": {"x": np.zeros((1, 1, 1), dtype=np.float32)},
        "language": {"annotation.human.action.task_description": [[task]]},
    }


def test_merge_groot_observations_stacks_batch_axis():
    merged = _merge_groot_observations([_sample("a"), _sample("bb")])
    assert merged["video"]["image"].shape == (2, 1, 4, 4, 3)
    assert merged["state"]["x"].shape == (2, 1, 1)
    assert merged["language"]["annotation.human.action.task_description"] == [
        ["a"],
        ["bb"],
    ]


def test_merge_groot_observations_rejects_key_mismatch():
    left = _sample("a")
    right = _sample("b")
    right["video"] = {"primary": right["video"]["image"]}
    with pytest.raises(ValueError, match="video keys"):
        _merge_groot_observations([left, right])


def test_merge_groot_observations_rejects_multi_row_language():
    bad = _sample("a")
    bad["language"]["annotation.human.action.task_description"] = [["a"], ["b"]]
    with pytest.raises(ValueError, match="exactly one language row"):
        _merge_groot_observations([bad])


def test_build_groot_request_processes_batch_once_with_padding():
    calls: list[object] = []

    def process_observation(observation):
        calls.append(observation)
        batch = int(observation.video["image"].shape[0])
        return SimpleNamespace(
            tensors={
                "input_ids": torch.arange(batch * 5).view(batch, 5),
                "attention_mask": torch.ones(batch, 5, dtype=torch.long),
                "state": torch.zeros(batch, 1, 8),
                "embodiment_id": torch.zeros(batch, dtype=torch.int32),
                "action_mask": torch.ones(batch, 4),
                "pixel_values": torch.zeros(batch * 10, 8),
                "image_grid_thw": torch.ones(batch, 3, dtype=torch.long),
            }
        )

    processor = SimpleNamespace(process_observation=process_observation)
    request = build_groot_request(
        processor,
        [_sample("open top drawer"), _sample("place apple into top drawer")],
        device="cpu",
    )
    assert len(calls) == 1
    assert int(calls[0].video["image"].shape[0]) == 2
    assert tuple(request.tensors["input_ids"].shape) == (2, 5)
    assert tuple(request.tensors["pixel_values"].shape) == (20, 8)


def test_build_groot_request_rejects_missing_processor_tensors():
    processor = SimpleNamespace(
        process_observation=lambda observation: SimpleNamespace(
            tensors={"input_ids": torch.zeros(1, 3, dtype=torch.long)}
        )
    )
    with pytest.raises(RuntimeError, match="missing required tensors"):
        build_groot_request(processor, _sample("a"), device="cpu")
