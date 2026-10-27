"""Output-weighted clip keeps a shared 4-bit scale off low-energy outliers."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_llm_w4a4_clip as clipw  # noqa: E402


def test_activation_clip_removes_a_low_energy_outlier():
    values = torch.tensor([[1.0, 1.0, 1.0, 50.0]])
    energy = torch.tensor([10.0, 10.0, 10.0, 1e-4])
    clipped, fired, _groups, _rank, _scale = clipw.quantize_shared_int4(
        values, energy, block=None, clip=True
    )
    plain, _fired, _groups, _rank, _scale = clipw.quantize_shared_int4(
        values, energy, block=None, clip=False
    )
    assert float(fired) == 1.0
    assert (clipped[0, :3] - 1).abs().mean() < (plain[0, :3] - 1).abs().mean()


def test_activation_clip_keeps_a_high_energy_outlier():
    values = torch.tensor([[0.5, 0.4, 0.3, 20.0]])
    energy = torch.tensor([1.0, 1.0, 1.0, 100.0])
    clipped, fired, _groups, _rank, _scale = clipw.quantize_shared_int4(
        values, energy, block=None, clip=True
    )
    assert float(fired) == 0.0
    assert abs(float(clipped[0, 3]) - 20.0) < 1.0


def test_weight_clip_pulls_down_a_dead_channel_spike():
    weight = torch.tensor([[1.0, 1.0, 1.0, 100.0]])
    dead = clipw.clip_weight_groups(weight, torch.tensor([1.0, 1.0, 1.0, 1e-6]), group=4)
    kept = clipw.clip_weight_groups(weight, torch.tensor([1.0, 1.0, 1.0, 50.0]), group=4)
    assert float(dead.abs().amax()) < 10.0
    assert abs(float(kept[0, 3]) - 100.0) < 1e-3


def test_block_clip_does_not_touch_the_other_block():
    values = torch.tensor([[1.0, 1.0, 1.0, 40.0, 2.0, 2.0, 2.0, 2.0]])
    energy = torch.tensor([5.0, 5.0, 5.0, 1e-4, 5.0, 5.0, 5.0, 5.0])
    clipped, fired, _groups, _rank, _scale = clipw.quantize_shared_int4(
        values, energy, block=4, clip=True
    )
    assert float(fired) == 1.0
    assert abs(float(clipped[0, 4]) - 2.0) < 0.2
