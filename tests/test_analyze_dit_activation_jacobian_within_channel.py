"""Tests for within-channel DiT activation Jacobian comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_activation_jacobian_within_channel as analysis  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402


def _tipped_map() -> torch.Tensor:
    x = torch.ones(32, 8)
    x[:, 0] = 2.0
    x[0, 0] = 80.0
    x[1:5, 0] = 12.0
    return x


def test_column_masks_use_channel_mad_and_ignore_unselected():
    x = _tipped_map()
    split = detail._normal_outlier_split(
        x, std_k=3.0, skip_first_token=False, ref_mode="channel_mad"
    )
    _, selected, _, _ = detail._outlier_over_and_bounds(x, 3.0)
    masks = analysis._column_class_masks(x, std_k=3.0, skip_first_token=False)
    assert torch.equal(masks.selected, selected)
    assert torch.equal(masks.massive, split.massive)
    assert torch.equal(masks.shoulder, split.normal)
    assert torch.equal(masks.ordinary, split.selected_bulk)
    assert bool(masks.massive[0, 0].item())
    assert not bool(masks.shoulder[0, 0].item())
    assert not bool((masks.massive | masks.shoulder | masks.ordinary)[:, ~selected].any())
    partition = masks.massive | masks.shoulder | masks.ordinary
    assert torch.equal(partition, selected.view(1, -1).expand_as(partition))


def test_column_masks_skip_groot_state_row():
    x = torch.ones(33, 8)
    x[0, 0] = 100.0
    x[1:, 0] = 2.0
    x[2, 0] = 80.0
    x[3:6, 0] = 12.0
    masks = analysis._column_class_masks(x, std_k=3.0, skip_first_token=True)
    assert not bool(masks.massive[0].any().item())
    assert not bool(masks.shoulder[0].any().item())
    assert not bool(masks.ordinary[0].any().item())
    assert bool(masks.massive[2, 0].item())


def test_within_channel_ratio_ignores_other_channel_scale():
    x = _tipped_map()
    masks = analysis._column_class_masks(x, std_k=3.0, skip_first_token=False)
    g = torch.zeros_like(x)
    g[masks.massive] = 4.0
    g[masks.shoulder] = 2.0
    g[masks.ordinary] = 1.0
    g[:, ~masks.selected] = 1000.0
    site = analysis._site_column_stats(x, g, std_k=3.0, skip_first_token=False)
    assert site.n_selected >= 1
    table = analysis._site_to_table(site, layer="linear", step=0, sample=0, noise=0)
    ms = table.ratio("massive", "shoulder")
    mo = table.ratio("massive", "ordinary")
    finite_ms = ms[np.isfinite(ms)]
    finite_mo = mo[np.isfinite(mo)]
    assert finite_ms.size >= 1
    np.testing.assert_allclose(finite_ms, 2.0, atol=1e-5)
    np.testing.assert_allclose(finite_mo, 4.0, atol=1e-5)
    assert np.nanmax(site.med_massive) < 10.0
    np.testing.assert_allclose(site.mean_massive, site.med_massive, equal_nan=True)


def test_two_layers_different_grad_scale_do_not_pool():
    x = _tipped_map()
    masks = analysis._column_class_masks(x, std_k=3.0, skip_first_token=False)
    low = torch.ones_like(x)
    high = torch.full_like(x, 100.0)
    low_site = analysis._site_column_stats(x, low, std_k=3.0, skip_first_token=False)
    high_site = analysis._site_column_stats(x, high, std_k=3.0, skip_first_token=False)
    table = analysis._concat_tables(
        [
            analysis._site_to_table(low_site, layer="low", step=0, sample=0, noise=0),
            analysis._site_to_table(high_site, layer="high", step=0, sample=0, noise=0),
        ]
    )
    ms = table.ratio("massive", "shoulder")
    finite = ms[np.isfinite(ms)]
    np.testing.assert_allclose(finite, 1.0, atol=1e-5)
    assert float(np.nanmax(low_site.mean_massive)) < 2.0
    assert float(np.nanmin(high_site.mean_massive)) > 50.0
    assert bool(masks.massive.any().item())


def _manual_table(**kwargs) -> analysis.ColumnTable:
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
        defaults["mean_massive"] = defaults["med_massive"]
    if "mean_shoulder" not in defaults:
        defaults["mean_shoulder"] = defaults["med_shoulder"]
    if "mean_ordinary" not in defaults:
        defaults["mean_ordinary"] = defaults["med_ordinary"]
    return analysis.ColumnTable(**defaults)


def test_median_of_ratios_is_not_ratio_of_pooled_medians():
    table = _manual_table(
        layer=np.array(["a", "b"]),
        n_massive=np.array([1.0, 1.0]),
        n_shoulder=np.array([4.0, 4.0]),
        med_massive=np.array([1.0, 100.0]),
        med_shoulder=np.array([1.0, 10.0]),
    )
    ratios = table.ratio("massive", "shoulder")
    summary = analysis._summarize_finite(ratios)
    pooled = float(np.median(table.med_massive) / np.median(table.med_shoulder))
    np.testing.assert_allclose(ratios, [1.0, 10.0])
    np.testing.assert_allclose(summary.p50, 5.5)
    assert pooled > 8.0


def test_empty_class_ratio_is_nan_and_dropped():
    table = _manual_table(
        n_massive=np.array([0.0]),
        n_shoulder=np.array([4.0]),
        med_massive=np.array([np.nan]),
        med_shoulder=np.array([2.0]),
        rank_massive=np.array([np.nan]),
        rank_shoulder=np.array([0.6]),
    )
    assert not np.isfinite(table.ratio("massive", "shoulder")[0])
    assert analysis._summarize_finite(table.ratio("massive", "shoulder")).n == 0
    so = analysis._summarize_finite(table.ratio("shoulder", "ordinary"))
    assert so.n == 1
    np.testing.assert_allclose(so.p50, 2.0)


def test_mean_column_rank_orders_classes_inside_one_column():
    values = torch.tensor(
        [
            [4.0, 1.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        ]
    )
    massive = torch.tensor(
        [[True, False], [False, False], [False, False], [False, False]]
    )
    shoulder = torch.tensor(
        [[False, False], [True, False], [False, False], [False, False]]
    )
    eligible = torch.ones_like(values, dtype=torch.bool)
    eligible[:, 1] = False
    rank_m = analysis._mean_column_rank(values, massive, eligible)
    rank_s = analysis._mean_column_rank(values, shoulder, eligible)
    assert float(rank_m[0].item()) > float(rank_s[0].item())
    assert torch.isnan(rank_m[1])
    assert torch.isnan(rank_s[1])


def test_script_wires_channel_mad_mean_win_and_does_not_pool():
    text = (TOOLS / "analyze_dit_activation_jacobian_within_channel.py").read_text(
        encoding="utf-8"
    )
    assert 'ref_mode="channel_mad"' in text
    assert "mean_shoulder > mean_massive" in text
    assert "_histogram_summaries" not in text
    assert "g /" not in text.replace("d action_j / d x", "")


def test_mean_win_shoulder_greater_is_one_else_zero():
    win = analysis._win_summary(
        left=np.array([3.0, 1.0, 2.0, np.nan]),
        right=np.array([2.0, 4.0, 2.0, 1.0]),
        n_left=np.array([4.0, 4.0, 4.0, 4.0]),
        n_right=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    assert win.n == 3
    assert win.n_greater == 1
    assert win.n_less == 1
    assert win.n_tie == 1
    np.testing.assert_allclose(win.p_greater, 1 / 3)
    np.testing.assert_allclose(win.p_less, 1 / 3)
    np.testing.assert_allclose(win.p_tie, 1 / 3)


def test_mean_win_skips_empty_class():
    table = _manual_table(
        n_massive=np.array([0.0, 1.0]),
        n_shoulder=np.array([4.0, 4.0]),
        med_massive=np.array([np.nan, 1.0]),
        med_shoulder=np.array([5.0, 2.0]),
        mean_massive=np.array([np.nan, 1.0]),
        mean_shoulder=np.array([5.0, 2.0]),
    )
    win = table.mean_win("shoulder", "massive")
    assert win.n == 1
    np.testing.assert_allclose(win.p_greater, 1.0)


def test_column_mean_can_flip_median_bit():
    x = _tipped_map()
    masks = analysis._column_class_masks(x, std_k=3.0, skip_first_token=False)
    g = torch.ones_like(x)
    g[masks.massive] = 3.0
    g[masks.shoulder] = 2.0
    shoulder_idx = masks.shoulder[:, 0].nonzero(as_tuple=False).view(-1)
    assert int(shoulder_idx.numel()) >= 3
    g[int(shoulder_idx[-1].item()), 0] = 20.0
    site = analysis._site_column_stats(x, g, std_k=3.0, skip_first_token=False)
    table = analysis._site_to_table(site, layer="linear", step=0, sample=0, noise=0)
    selected = int(np.argmax(site.n_shoulder))
    assert site.mean_shoulder[selected] > site.med_shoulder[selected]
    median_bit = float(site.med_shoulder[selected] > site.med_massive[selected])
    mean_bit = float(site.mean_shoulder[selected] > site.mean_massive[selected])
    assert median_bit == 0.0
    assert mean_bit == 1.0
    win = table.mean_win("shoulder", "massive")
    assert win.n_greater >= 1
