"""Tests for selected MAD floor vs unselected amax."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_mad_floor_vs_unselected_amax as analysis  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402


def test_selected_mad_floor_exceeds_unselected_amax_on_tipped_map():
    x = torch.ones(32, 8)
    x[:, 0] = 2.0
    x[0, 0] = 80.0
    x[1:5, 0] = 12.0
    row = analysis._site_compare(
        x, sample=0, noise=0, step=0, layer="linear", std_k=3.0, skip_first_token=False
    )
    assert row is not None
    _, selected, _, _ = detail._outlier_over_and_bounds(x, 3.0)
    assert bool(selected[0].item())
    assert row.mad_sel_median > row.amax_un_median
    assert row.ratio_mad_vs_un_median > 1.0
    assert row.frac_mad_gt_un_median > 0.5


def test_skip_first_fits_mad_on_action_tokens():
    x = torch.ones(33, 8)
    x[0, 0] = 100.0
    x[1:, 0] = 2.0
    x[2, 0] = 80.0
    row = analysis._site_compare(
        x, sample=0, noise=0, step=0, layer="linear", std_k=3.0, skip_first_token=True
    )
    assert row is not None
    stat = x[1:].abs()
    t_mad = detail._channel_mad_threshold(stat)
    _, selected, _, _ = detail._outlier_over_and_bounds(x, 3.0, skip_first_token=True)
    assert bool(selected[0].item())
    assert abs(row.mad_sel_median - float(t_mad[selected].median().item())) < 1e-5
