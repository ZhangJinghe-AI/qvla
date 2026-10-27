"""Tests for pool vs per-sample-max first-order clip-impact scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_pool_psm_outlier_grad_impact as analysis  # noqa: E402
from qvla.build.collector import LayerStats  # noqa: E402
from qvla.core.clip import selective_channel_outlier_mean_std_amax  # noqa: E402


def _selective_tokens(n_tokens: int, n_channels: int, *, spike: float) -> torch.Tensor:
    maxima = torch.linspace(1.0, 1.5, n_channels - 1)
    normal = torch.stack(
        [torch.linspace(0.0, float(v), n_tokens) for v in maxima],
        dim=1,
    )
    outlier = torch.full((n_tokens, 1), 0.1)
    outlier[0, 0] = spike
    return torch.cat((normal, outlier), dim=1)


def test_resolve_fit_count_defaults_to_half():
    assert analysis._resolve_fit_count(8, None) == 4
    assert analysis._resolve_fit_count(8, 3) == 3


def test_as_btc_keeps_unpadded_batch():
    x = torch.arange(4 * 50 * 8, dtype=torch.float32).reshape(4 * 50, 8)
    out = analysis._as_btc(x, batch_size=4, n_tokens=50, width=8)
    assert tuple(out.shape) == (4, 50, 8)
    torch.testing.assert_close(out[1, 0], x[50])


def test_as_btc_drops_engine_batch_padding():
    x = torch.arange(8 * 50 * 1024, dtype=torch.float32).reshape(8 * 50, 1024)
    out = analysis._as_btc(x, batch_size=4, n_tokens=50, width=1024)
    assert tuple(out.shape) == (4, 50, 1024)
    torch.testing.assert_close(out.reshape(-1, 1024), x[: 4 * 50])


def test_as_btc_rejects_token_mismatch():
    short = torch.zeros(3 * 50, 1024)
    ragged = torch.zeros(201, 1024)
    try:
        analysis._as_btc(short, batch_size=4, n_tokens=50, width=1024)
    except RuntimeError as exc:
        assert "batch 3" in str(exc)
    else:
        raise AssertionError("expected RuntimeError for short batch")
    try:
        analysis._as_btc(ragged, batch_size=4, n_tokens=50, width=1024)
    except RuntimeError as exc:
        assert "not divisible" in str(exc)
    else:
        raise AssertionError("expected RuntimeError for ragged tokens")


def test_masks_split_pool_band_and_psm_tail():
    values = torch.tensor(
        [
            [1.0, 20.0],
            [5.0, 12.0],
            [11.0, 3.0],
        ]
    )
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    masks = analysis._class_masks(
        values, c_pool, c_psm, skip_first_token=False
    )
    assert not bool(masks.massive[0, 0].item())
    assert bool(masks.normal[1, 0].item())
    assert bool(masks.massive[2, 0].item())
    assert bool(masks.massive[0, 1].item())
    assert bool(masks.massive[1, 1].item())
    assert not bool(masks.normal[2, 1].item())
    assert not bool((masks.massive & masks.normal).any().item())


def test_masks_skip_groot_state_row():
    values = torch.tensor(
        [
            [100.0, 100.0],
            [20.0, 5.0],
        ]
    )
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    masks = analysis._class_masks(values, c_pool, c_psm, skip_first_token=True)
    assert not bool(masks.massive[0].any().item())
    assert not bool(masks.normal[0].any().item())
    assert bool(masks.massive[1, 0].item())
    assert bool(masks.normal[1, 1].item())


def test_psm_below_pool_leaves_normal_empty():
    values = torch.tensor([[12.0, 6.0]])
    c_pool = torch.tensor([10.0, 10.0])
    c_psm = torch.tensor([4.0, 4.0])
    masks = analysis._class_masks(
        values, c_pool, c_psm, skip_first_token=False
    )
    assert bool(masks.massive[0, 0].item())
    assert not bool(masks.normal.any().item())
    assert not bool(masks.massive[0, 1].item())


def test_site_impact_is_grad_times_abs_minus_cap():
    activation = torch.tensor(
        [
            [1.0, -20.0],
            [5.0, 12.0],
        ]
    )
    sensitivity = torch.full_like(activation, 2.0)
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    site = analysis._site_impact(
        activation,
        sensitivity,
        c_pool,
        c_psm,
        skip_first_token=False,
    )
    # massive: | -20 | and 12; reductions 10 and 2; g=2 -> 20 and 4
    assert site.n_massive == 2
    assert site.n_normal == 1
    np.testing.assert_allclose(site.sum_impact_massive, 24.0)
    np.testing.assert_allclose(site.sum_impact_normal, 2.0)
    np.testing.assert_allclose(site.sum_grad_massive, 4.0)
    np.testing.assert_allclose(site.sum_red_massive, 12.0)
    np.testing.assert_allclose(
        analysis._mean_or_nan(site.sum_impact_massive, site.n_massive),
        12.0,
    )
    np.testing.assert_allclose(
        analysis._mean_or_nan(site.sum_impact_normal, site.n_normal),
        2.0,
    )


def test_global_mean_weights_by_element_count_not_sites():
    total = analysis.DualAccum()
    total.add_site(
        analysis.SiteImpact(
            n_massive=1,
            n_normal=1,
            sum_impact_massive=10.0,
            sum_impact_normal=4.0,
            sum_grad_massive=1.0,
            sum_grad_normal=1.0,
            sum_red_massive=10.0,
            sum_red_normal=4.0,
        )
    )
    total.add_site(
        analysis.SiteImpact(
            n_massive=9,
            n_normal=1,
            sum_impact_massive=9.0,
            sum_impact_normal=1.0,
            sum_grad_massive=9.0,
            sum_grad_normal=1.0,
            sum_red_massive=9.0,
            sum_red_normal=1.0,
        )
    )
    row = total.as_row()
    np.testing.assert_allclose(row["mean_impact_massive"], 1.9)
    np.testing.assert_allclose(row["mean_impact_normal"], 2.5)
    np.testing.assert_allclose(row["n_massive"], 10)
    np.testing.assert_allclose(row["ratio_normal_over_massive"], 2.5 / 1.9)


def test_empty_class_mean_is_nan_and_skipped_in_ratio():
    total = analysis.DualAccum()
    total.add_site(
        analysis.SiteImpact(
            n_massive=0,
            n_normal=2,
            sum_impact_massive=0.0,
            sum_impact_normal=6.0,
            sum_grad_massive=0.0,
            sum_grad_normal=2.0,
            sum_red_massive=0.0,
            sum_red_normal=3.0,
        )
    )
    row = total.as_row()
    assert row["n_massive"] == 0
    assert not np.isfinite(row["mean_impact_massive"])
    assert not np.isfinite(row["ratio_normal_over_massive"])
    np.testing.assert_allclose(row["mean_impact_normal"], 3.0)


def test_pool_and_psm_tables_match_collector_reduce():
    a0 = _selective_tokens(32, 7, spike=40.0)
    a1 = _selective_tokens(32, 7, spike=200.0)
    pool_stats = LayerStats(in_features=7)
    psm_stats = LayerStats(in_features=7)
    pool_stats.init(
        7,
        num_steps=2,
        device="cpu",
        amax_plan=analysis._clip_plan(
            std_k=3.0, skip_first_token=False, per_sample_max=False
        ),
    )
    psm_stats.init(
        7,
        num_steps=2,
        device="cpu",
        amax_plan=analysis._clip_plan(
            std_k=3.0, skip_first_token=False, per_sample_max=True
        ),
    )
    for tensor in (a0, a1):
        pool_stats.update(tensor, step=0)
        psm_stats.update(tensor, step=0)
    dummy = _selective_tokens(32, 7, spike=80.0)
    pool_stats.update(dummy, step=1)
    psm_stats.update(dummy, step=1)
    pool = pool_stats.act_channel_inner_amax()[0]
    psm = psm_stats.act_channel_inner_amax()[0]
    expected_pool = selective_channel_outlier_mean_std_amax(
        torch.cat((a0, a1), dim=0).abs(), std_k=3.0
    )
    expected_psm = torch.maximum(
        selective_channel_outlier_mean_std_amax(a0.abs(), std_k=3.0),
        selective_channel_outlier_mean_std_amax(a1.abs(), std_k=3.0),
    )
    torch.testing.assert_close(pool, expected_pool)
    torch.testing.assert_close(psm, expected_psm)
    assert not torch.equal(pool, psm)


def test_live_test_sample_classified_with_fit_tables():
    fit0 = _selective_tokens(32, 7, spike=40.0)
    fit1 = _selective_tokens(32, 7, spike=200.0)
    live = _selective_tokens(32, 7, spike=80.0)
    pool_stats = LayerStats(in_features=7)
    psm_stats = LayerStats(in_features=7)
    pool_stats.init(
        7,
        num_steps=2,
        device="cpu",
        amax_plan=analysis._clip_plan(
            std_k=3.0, skip_first_token=False, per_sample_max=False
        ),
    )
    psm_stats.init(
        7,
        num_steps=2,
        device="cpu",
        amax_plan=analysis._clip_plan(
            std_k=3.0, skip_first_token=False, per_sample_max=True
        ),
    )
    dummy = _selective_tokens(32, 7, spike=30.0)
    for stats in (pool_stats, psm_stats):
        stats.update(fit0, step=0)
        stats.update(fit1, step=0)
        stats.update(dummy, step=1)
    c_pool = pool_stats.act_channel_inner_amax()[0]
    c_psm = psm_stats.act_channel_inner_amax()[0]
    g = torch.ones_like(live)
    site = analysis._site_impact(
        live, g, c_pool, c_psm, skip_first_token=False
    )
    values = live.abs()
    masks = analysis._class_masks(values, c_pool, c_psm, skip_first_token=False)
    assert site.n_massive == int(masks.massive.sum().item())
    assert site.n_normal == int(masks.normal.sum().item())
    assert site.n_normal >= 1
    expected = float(((values - c_pool.view(1, -1)) * masks.normal).sum().item())
    np.testing.assert_allclose(site.sum_impact_normal, expected, rtol=1e-5)


def test_gpu_welford_matches_concatenated_selective_clip():
    a0 = _selective_tokens(32, 7, spike=40.0)
    a1 = _selective_tokens(32, 7, spike=200.0)
    welford = analysis._GpuWelford()
    stacked = torch.stack((a0.abs(), a1.abs()), dim=0)
    tip, rest = analysis._split_tip_rest_batch(
        stacked, skip_first_token=False
    )
    welford.update(tip)
    got = welford.clip(3.0, rest)
    expected = selective_channel_outlier_mean_std_amax(
        torch.cat((a0, a1), dim=0).abs(), std_k=3.0
    )
    torch.testing.assert_close(got, expected)


def test_clip_one_abs_then_max_matches_per_sample_max():
    a0 = _selective_tokens(32, 7, spike=40.0)
    a1 = _selective_tokens(32, 7, spike=200.0)
    c0 = analysis._clip_one_abs(a0.abs(), std_k=3.0, skip_first_token=False)
    c1 = analysis._clip_one_abs(a1.abs(), std_k=3.0, skip_first_token=False)
    got = torch.maximum(c0, c1)
    expected = torch.maximum(
        selective_channel_outlier_mean_std_amax(a0.abs(), std_k=3.0),
        selective_channel_outlier_mean_std_amax(a1.abs(), std_k=3.0),
    )
    torch.testing.assert_close(got, expected)


def test_batch_impact_matches_per_sample_site_impact():
    activation = torch.tensor(
        [
            [[1.0, 20.0], [5.0, 12.0]],
            [[11.0, 3.0], [6.0, 9.0]],
        ]
    )
    sensitivity = torch.full_like(activation, 2.0)
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    batch = analysis._batch_impact(
        activation,
        sensitivity,
        c_pool,
        c_psm,
        skip_first_token=False,
    )
    sites = [
        analysis._site_impact(
            activation[i],
            sensitivity[i],
            c_pool,
            c_psm,
            skip_first_token=False,
        )
        for i in range(2)
    ]
    np.testing.assert_allclose(
        float(batch["sum_impact_massive"].sum().item()),
        sites[0].sum_impact_massive + sites[1].sum_impact_massive,
    )
    np.testing.assert_allclose(
        float(batch["n_normal"].sum().item()),
        sites[0].n_normal + sites[1].n_normal,
    )
