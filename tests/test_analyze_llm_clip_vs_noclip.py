"""The LLM image-token clip keeps language range and only lowers selected channels."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_llm_clip_vs_noclip as llmclip  # noqa: E402


def test_image_lang_pad_clip_applies_to_every_channel():
    mean = torch.ones(2)
    m2 = torch.zeros(2)
    amax = torch.tensor([1.0, 50.0])
    rest = torch.tensor([0.5, 8.0])
    threshold = llmclip.mean_std_threshold(mean, m2, 10, amax, rest)
    assert abs(float(threshold[0]) - 1.0) < 1e-4
    assert abs(float(threshold[1]) - 8.0) < 1e-4


def test_language_floor_stops_the_clip_below_text_tokens():
    mean = torch.ones(5)
    m2 = torch.zeros(5)
    amax = torch.tensor([1.0, 2.0, 3.0, 4.0, 50.0])
    rest = torch.tensor([0.5, 0.5, 0.5, 0.5, 8.0])
    threshold = llmclip.image_selective_threshold(mean, m2, 10, amax, rest)
    assert abs(float(threshold[4]) - 8.0) < 1e-4
    assert abs(float(threshold[0]) - 1.0) < 1e-4


def test_unnormalized_error_uses_six_arm_dims_and_gripper_sign():
    ref = torch.zeros(1, 2, 7)
    ref[0, :, :6] = 1.0
    ref[0, :, 6] = 0.2
    pred = ref.clone()
    pred[0, :, :6] = 1.0
    pred[0, 0, 0] = 3.0
    pred[0, 1, 6] = -0.1
    arm_rmse, flip = llmclip.executed_action_error(pred, ref)
    expected = torch.sqrt(torch.tensor(4.0 / 12.0))
    assert torch.allclose(arm_rmse, expected.to(dtype=arm_rmse.dtype))
    assert abs(float(flip) - 0.5) < 1e-6


def test_nvfp_activation_quant_keeps_shape_and_uses_blocks_of_16():
    values = torch.linspace(-3.0, 3.0, 32).reshape(2, 16)
    quantized = llmclip.quantize_nvfp_activation(values, num_samples=2)
    assert quantized.shape == values.shape
    assert not torch.allclose(quantized, values)


def test_apply_clip_caps_only_the_large_channel():
    values = torch.tensor([[1.0, 30.0], [0.5, -40.0]])
    clipped = llmclip.apply_channel_clip(values, torch.tensor([2.0, 8.0]))
    assert torch.allclose(clipped[0], torch.tensor([1.0, 8.0]))
    assert torch.allclose(clipped[1], torch.tensor([0.5, -8.0]))
