"""Tests for DiT outlier-channel stickiness scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_outlier_channel_stickiness as analysis  # noqa: E402
import analyze_dit_pool_psm_outlier_grad_impact as clipfit  # noqa: E402


def test_identical_masks_are_fixed():
    mask = torch.zeros(6, 8, dtype=torch.bool)
    mask[:, [1, 4]] = True
    sample_ids = torch.tensor([0, 0, 1, 1, 2, 2])
    stats = analysis._site_stats(mask, sample_ids)
    np.testing.assert_allclose(float(stats["n"].item()), 2.0)
    np.testing.assert_allclose(float(stats["union"].item()), 2.0)
    np.testing.assert_allclose(float(stats["persist"].item()), 1.0)
    assert analysis._verdict(2.0, 2.0, 1.0) == "basically_fixed"


def test_disjoint_masks_do_not_persist():
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 1] = True
    mask[2, 2] = True
    mask[3, 3] = True
    sample_ids = torch.arange(4)
    stats = analysis._site_stats(mask, sample_ids)
    np.testing.assert_allclose(float(stats["n"].item()), 1.0)
    np.testing.assert_allclose(float(stats["union"].item()), 4.0)
    np.testing.assert_allclose(float(stats["persist"].item()), 0.0)
    assert analysis._verdict(1.0, 4.0, 0.0) == "not_fixed"


def test_persist_ignores_same_sample_noises():
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 0] = True
    mask[2, 1] = True
    mask[3, 1] = True
    sample_ids = torch.tensor([0, 0, 1, 1])
    persist = analysis._mean_persist(mask, sample_ids)
    np.testing.assert_allclose(float(persist.item()), 0.0)


def test_mad_batch_matches_per_row():
    amax = torch.tensor(
        [
            [1.0, 1.1, 1.2, 20.0],
            [0.5, 8.0, 0.6, 0.4],
        ]
    )
    batch = analysis._mad_select_batch(amax)
    row0 = clipfit._mad_select(amax[0])
    row1 = clipfit._mad_select(amax[1])
    torch.testing.assert_close(batch[0].to(torch.float32), row0.to(torch.float32))
    torch.testing.assert_close(batch[1].to(torch.float32), row1.to(torch.float32))


def test_spike_mask_skips_first_token():
    abs_btc = torch.ones(1, 20, 3)
    abs_btc[0, 0, 0] = 100.0
    abs_btc[0, 5, 1] = 100.0
    spike = analysis._spike_mask(abs_btc, skip_first_token=True, std_k=3.0)
    assert not bool(spike[0, 0].item())
    assert bool(spike[0, 1].item())


def test_persist_noise_scope_compares_noises_of_same_sample():
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[0, [0, 1]] = True
    mask[1, [0, 1]] = True
    mask[2, [2, 3]] = True
    mask[3, [2, 3]] = True
    sample_ids = torch.tensor([0, 0, 1, 1])
    persist = analysis._mean_persist(mask, sample_ids, scope="noise")
    np.testing.assert_allclose(float(persist.item()), 1.0)


def test_noise_scope_union_is_within_sample_not_across():
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0:2, 0] = True
    mask[2:4, 1] = True
    sample_ids = torch.tensor([0, 0, 1, 1])
    stats = analysis._site_stats_for_scope(
        mask, sample_ids, scope="noise", noise_ensemble_k=2
    )
    np.testing.assert_allclose(float(stats["n"].item()), 1.0)
    np.testing.assert_allclose(float(stats["union"].item()), 1.0)
    np.testing.assert_allclose(float(stats["persist"].item()), 1.0)


def test_sample_fixed_noise_union_is_within_noise():
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 1] = True
    mask[2, 0] = True
    mask[3, 1] = True
    sample_ids = torch.tensor([0, 0, 1, 1])
    stats = analysis._site_stats_for_scope(
        mask, sample_ids, scope="sample_fixed_noise", noise_ensemble_k=2
    )
    np.testing.assert_allclose(float(stats["n"].item()), 1.0)
    np.testing.assert_allclose(float(stats["union"].item()), 1.0)
    np.testing.assert_allclose(float(stats["persist"].item()), 1.0)


def test_never_selected_pct_is_channels_outside_union():
    pct = analysis._never_selected_pct(union=3.0, n_channels=10.0)
    np.testing.assert_allclose(pct, 70.0)
    rows = [
        {"never_selected_pct": 20.0},
        {"never_selected_pct": 40.0},
        {"never_selected_pct": 90.0},
    ]
    summary = analysis._never_selected_summary(rows)
    np.testing.assert_allclose(summary["mean"], 50.0)
    np.testing.assert_allclose(summary["min"], 20.0)
    np.testing.assert_allclose(summary["max"], 90.0)


def test_freq_curve_puts_always_on_channels_first():
    freq = torch.tensor([0.0, 10.0, 5.0, 0.0, 0.0])
    curve = analysis._freq_curve(freq, torch.tensor(10.0), n_grid=5)
    np.testing.assert_allclose(float(curve[0].item()), 1.0)
    assert float(curve[-1].item()) == 0.0
