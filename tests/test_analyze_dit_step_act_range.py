"""Tests for DiT per-step activation-range streaming stats."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_step_act_range as analysis  # noqa: E402


def test_range_acc_mean_and_channel_amax():
    acc = analysis._GpuRangeAcc(3, device=torch.device("cpu"))
    first = torch.tensor([[[1.0, 2.0, 0.5], [0.5, 4.0, 0.25]]])
    second = torch.tensor([[[3.0, 1.0, 8.0]]])
    acc.update(first)
    acc.update(second)
    stats = analysis._site_scalars(acc)
    np.testing.assert_allclose(float(stats["n"].item()), 9.0)
    np.testing.assert_allclose(float(stats["mean_abs"].item()), 20.25 / 9.0)
    torch.testing.assert_close(acc.ch_amax, torch.tensor([3.0, 4.0, 8.0]))
    np.testing.assert_allclose(float(stats["global_amax"].item()), 8.0)
    np.testing.assert_allclose(float(stats["mean_ch_amax"].item()), 5.0)


def test_trend_thresholds():
    assert analysis._trend(1.20) == "larger"
    assert analysis._trend(0.80) == "smaller"
    assert analysis._trend(1.02) == "flat"
    assert analysis._trend(0.97) == "flat"


def test_mean_by_step_averages_layers():
    rows = [
        {"step": 0, "mean_abs": 1.0},
        {"step": 0, "mean_abs": 3.0},
        {"step": 1, "mean_abs": 8.0},
    ]
    curve = analysis._mean_by_step(rows, "mean_abs")
    np.testing.assert_allclose(curve[0], 2.0)
    np.testing.assert_allclose(curve[1], 8.0)
    np.testing.assert_allclose(analysis._ratio(curve[1], curve[0]), 4.0)
