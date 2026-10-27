"""Tests for within-channel class-mean gradient ranking."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_activation_jacobian_within_channel as within  # noqa: E402
import analyze_dit_class_mean_grad_rank as analysis  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402


def _manual_table(**kwargs) -> within.ColumnTable:
    n = kwargs["n_massive"].shape[0]
    defaults = dict(
        layer=np.array(["a"] * n),
        step=np.zeros(n, dtype=np.int64),
        sample=np.zeros(n, dtype=np.int64),
        noise=np.zeros(n, dtype=np.int64),
        n_ordinary=np.full(n, 8.0),
        mean_ordinary=np.ones(n),
        med_ordinary=np.ones(n),
        rank_massive=np.full(n, 0.9),
        rank_shoulder=np.full(n, 0.5),
        rank_ordinary=np.full(n, 0.3),
    )
    defaults.update(kwargs)
    if "mean_massive" not in defaults:
        defaults["mean_massive"] = defaults.get("med_massive", np.ones(n))
    if "mean_shoulder" not in defaults:
        defaults["mean_shoulder"] = defaults.get("med_shoulder", np.ones(n))
    if "mean_ordinary" not in defaults:
        defaults["mean_ordinary"] = defaults.get("med_ordinary", np.ones(n))
    if "n_shoulder" not in defaults:
        defaults["n_shoulder"] = np.full(n, 4.0)
    if "med_massive" not in defaults:
        defaults["med_massive"] = defaults["mean_massive"]
    if "med_shoulder" not in defaults:
        defaults["med_shoulder"] = defaults["mean_shoulder"]
    if "med_ordinary" not in defaults:
        defaults["med_ordinary"] = defaults["mean_ordinary"]
    return within.ColumnTable(**defaults)


def test_competition_ranks_mark_largest_mean_as_one():
    ranks = analysis._competition_ranks(np.array([[3.0, 2.0, 1.0], [1.0, 4.0, 2.0]]))
    np.testing.assert_array_equal(ranks, [[1, 2, 3], [3, 1, 2]])


def test_competition_ranks_share_ties():
    ranks = analysis._competition_ranks(np.array([[5.0, 5.0, 1.0]]))
    np.testing.assert_array_equal(ranks, [[1, 1, 3]])


def test_incomplete_columns_are_dropped_from_one_two_three():
    table = _manual_table(
        n_massive=np.array([1.0, 0.0, 1.0]),
        n_shoulder=np.array([4.0, 4.0, 0.0]),
        n_ordinary=np.array([8.0, 8.0, 8.0]),
        mean_massive=np.array([3.0, np.nan, 9.0]),
        mean_shoulder=np.array([2.0, 4.0, np.nan]),
        mean_ordinary=np.array([1.0, 1.0, 1.0]),
    )
    ranked = analysis._rank_complete_columns(table)
    assert ranked.n_selected == 3
    assert ranked.n_complete == 1
    np.testing.assert_array_equal(ranked.rank_massive, [1])
    np.testing.assert_array_equal(ranked.rank_normal_outlier, [2])
    np.testing.assert_array_equal(ranked.rank_ordinary, [3])


def test_average_rank_is_unweighted_mean_over_complete_columns():
    table = _manual_table(
        layer=np.array(["low", "high"]),
        step=np.array([0, 1], dtype=np.int64),
        n_massive=np.array([1.0, 1.0]),
        n_shoulder=np.array([4.0, 4.0]),
        mean_massive=np.array([3.0, 10.0]),
        mean_shoulder=np.array([2.0, 30.0]),
        mean_ordinary=np.array([1.0, 20.0]),
    )
    ranked = analysis._rank_complete_columns(table)
    massive = analysis._summarize_ranks(ranked.rank_massive)
    normal = analysis._summarize_ranks(ranked.rank_normal_outlier)
    ordinary = analysis._summarize_ranks(ranked.rank_ordinary)
    np.testing.assert_allclose(massive.mean, 2.0)
    np.testing.assert_allclose(normal.mean, 1.5)
    np.testing.assert_allclose(ordinary.mean, 2.5)
    np.testing.assert_allclose(massive.p_rank1, 0.5)
    np.testing.assert_allclose(normal.p_rank1, 0.5)
    np.testing.assert_allclose(ordinary.p_rank1, 0.0)


def test_layer_scale_does_not_change_within_channel_ranks():
    table = _manual_table(
        layer=np.array(["tiny", "huge"]),
        n_massive=np.array([1.0, 1.0]),
        n_shoulder=np.array([2.0, 2.0]),
        mean_massive=np.array([0.03, 300.0]),
        mean_shoulder=np.array([0.02, 200.0]),
        mean_ordinary=np.array([0.01, 100.0]),
    )
    ranked = analysis._rank_complete_columns(table)
    np.testing.assert_array_equal(ranked.rank_massive, [1, 1])
    np.testing.assert_array_equal(ranked.rank_normal_outlier, [2, 2])
    np.testing.assert_array_equal(ranked.rank_ordinary, [3, 3])


def test_site_means_then_rank_use_channel_mad_classes():
    x = torch.ones(32, 8)
    x[:, 0] = 2.0
    x[0, 0] = 80.0
    x[1:5, 0] = 12.0
    split = detail._normal_outlier_split(
        x, std_k=3.0, skip_first_token=False, ref_mode="channel_mad"
    )
    g = torch.zeros_like(x)
    g[split.massive] = 4.0
    g[split.normal] = 2.0
    g[split.selected_bulk] = 1.0
    g[:, ~split.massive.any(dim=0)] = 1000.0
    site = analysis._site_class_means(x, g, std_k=3.0, skip_first_token=False)
    table = analysis._site_to_table(site, layer="linear", step=0, sample=0, noise=0)
    ranked = analysis._rank_complete_columns(table)
    assert ranked.n_complete >= 1
    np.testing.assert_array_equal(ranked.rank_massive, np.ones(ranked.n_complete))
    np.testing.assert_array_equal(
        ranked.rank_normal_outlier, np.full(ranked.n_complete, 2)
    )
    np.testing.assert_array_equal(ranked.rank_ordinary, np.full(ranked.n_complete, 3))


def test_script_ranks_class_means_not_token_midranks():
    text = (TOOLS / "analyze_dit_class_mean_grad_rank.py").read_text(encoding="utf-8")
    assert "analyze_dit_channel_grad_rank.py" in text
    assert "class-mean" in text
    assert "_site_class_means" in text
    assert "_mean_column_rank" not in text
    assert "complete_columns" in text
