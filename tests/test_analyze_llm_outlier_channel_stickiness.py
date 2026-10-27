"""Tests for LLM outlier-channel stickiness scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_outlier_channel_stickiness as stick  # noqa: E402
import analyze_llm_outlier_channel_stickiness as analysis  # noqa: E402


def test_llm_mad_uses_only_tip_tokens():
    abs_tc = torch.ones(20, 4)
    abs_tc[:, 1] = 1.1
    abs_tc[:, 2] = 1.2
    abs_tc[:, 3] = 1.05
    abs_tc[0, 3] = 100.0
    abs_tc[5, 0] = 100.0
    tip = torch.ones(20, dtype=torch.bool)
    tip[0] = False
    masks = analysis._llm_channel_masks(abs_tc, tip, std_k=3.0, topk=1)
    assert bool(masks["mad"][0].item())
    assert not bool(masks["mad"][3].item())
    assert bool(masks["topk"][0].item())
    assert not bool(masks["topk"][3].item())


def test_topk_picks_largest_amax_channels():
    amax = torch.tensor([1.0, 9.0, 2.0, 8.0, 3.0])
    mask = stick._topk_select(amax, 2)
    assert bool(mask[1].item())
    assert bool(mask[3].item())
    assert int(mask.sum().item()) == 2


def test_as_tc_drops_engine_padding():
    x = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(10, 3)
    out = analysis._as_tc(x, n_tokens=5, width=3)
    assert tuple(out.shape) == (5, 3)
    torch.testing.assert_close(out, x[:5])
