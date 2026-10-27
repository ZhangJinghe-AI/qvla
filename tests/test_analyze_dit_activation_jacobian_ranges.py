"""Unit tests for per-activation Jacobian range analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_activation_jacobian_ranges as analysis  # noqa: E402


def test_class_masks_partition_values_and_mark_tip():
    values = torch.ones(32, 8)
    values[3, 0] = 80.0
    masks = analysis._class_masks(
        values,
        std_k=3.0,
        skip_first_token=False,
    )
    assert bool(masks["massive"][3, 0].item())
    assert not bool((masks["massive"] & masks["shoulder"]).any().item())
    assert torch.equal(
        masks["massive"] | masks["shoulder"] | masks["normal"],
        torch.ones_like(masks["normal"]),
    )


def test_class_masks_skip_groot_state():
    values = torch.ones(33, 8)
    values[0, 0] = 100.0
    values[2, 1] = 80.0
    masks = analysis._class_masks(
        values,
        std_k=3.0,
        skip_first_token=True,
    )
    assert all(not bool(mask[0].any().item()) for mask in masks.values())
    assert bool(masks["massive"][2, 1].item())


def test_histogram_summary_stays_compact(tmp_path: Path):
    act = torch.ones(32, 8)
    act[3, 0] = 80.0
    jac = torch.linspace(1e-6, 1e-2, act.numel()).reshape_as(act).square()
    accum = {
        ("layer", 0): analysis.SiteAccum(
            activation_abs_sum=act * 4,
            jacobian_sq_sum=jac * 4,
        )
    }
    rows, edges, hist = analysis._histogram_summaries(
        accum,
        n_conditions=4,
        std_k=3.0,
        skip_first_token=False,
        log_min=-8.0,
        log_max=0.0,
        bins=64,
    )
    by_name = {row.name: row for row in rows}
    assert by_name["massive"].count >= 1
    assert sum(row.count for row in rows) == act.numel()
    assert edges.shape == (65,)
    assert all(values.shape == (64,) for values in hist.values())
    assert analysis._max_density(hist) > 0
    output = tmp_path / "jacobian_ranges_by_step.csv"
    analysis._write_step_csv({0: rows, 1: rows}, output)
    text = output.read_text(encoding="utf-8")
    assert text.startswith("step,name,count")
    assert "\n0,massive," in text
    assert "\n1,normal," in text
