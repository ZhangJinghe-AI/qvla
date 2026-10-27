"""Tests for demo-vs-noise DiT outlier variation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_outlier_action_detail as detail  # noqa: E402
import analyze_dit_outlier_sample_vs_noise as analysis  # noqa: E402


def _tipped_map() -> torch.Tensor:
    x = torch.ones(32, 8)
    x[:, 0] = 2.0
    x[0, 0] = 80.0
    x[1:5, 0] = 12.0
    return x


def test_channel_maps_put_excess_only_on_selected_tip_column():
    x = _tipped_map()
    split = detail._normal_outlier_split(
        x, std_k=3.0, skip_first_token=False, ref_mode="channel_mad"
    )
    maps = analysis._channel_maps(x, std_k=3.0, skip_first_token=False)
    assert bool(maps.selected[0].item())
    assert bool(maps.has_massive[0].item())
    assert float(maps.excess_massive[0].item()) > 0.0
    assert not bool(maps.has_massive[1:].any().item())
    assert torch.equal(maps.has_massive, split.massive.any(dim=0))
    assert torch.equal(maps.has_shoulder, split.normal.any(dim=0))
    assert not bool((maps.excess_shoulder[1:] > 0).any().item())


def test_skip_first_does_not_count_state_row():
    x = torch.ones(33, 8)
    x[0, 0] = 100.0
    x[1:, 0] = 2.0
    x[2, 0] = 80.0
    x[3:6, 0] = 12.0
    maps = analysis._channel_maps(x, std_k=3.0, skip_first_token=True)
    split = detail._normal_outlier_split(
        x, std_k=3.0, skip_first_token=True, ref_mode="channel_mad"
    )
    assert not bool(split.massive[0].any().item())
    assert bool(maps.has_massive[0].item())
    assert bool(split.massive[2, 0].item())


def test_spread_follows_sample_axis():
    matrix = np.arange(8, dtype=np.float64).reshape(4, 2)
    # rows are samples: [[0,1],[2,3],[4,5],[6,7]] — dominated by sample
    spread = analysis._spread(matrix)
    assert spread.sample_share > 0.9


def test_spread_follows_noise_axis():
    matrix = np.tile(np.array([0.0, 10.0, 20.0, 30.0]), (5, 1))
    spread = analysis._spread(matrix)
    assert spread.sample_share < 0.1


def test_jaccard_same_demo_higher_when_channels_track_sample():
    flags = np.zeros((3, 2, 4), dtype=bool)
    flags[0, :, 0] = True
    flags[1, :, 1] = True
    flags[2, :, 2] = True
    same_demo = analysis._mean_pair_jaccard(flags, pair_axis=1)
    same_noise = analysis._mean_pair_jaccard(flags, pair_axis=0)
    np.testing.assert_allclose(same_demo, 1.0)
    assert same_noise < 0.1


def test_intensity_ignores_empty_cells_and_empty_jaccard_is_nan():
    left = np.zeros(4, dtype=bool)
    right = np.zeros(4, dtype=bool)
    assert np.isnan(analysis._jaccard(left, right))
    excess = np.array([[[1.0, 0.0], [3.0, 0.0]], [[2.0, 0.0], [4.0, 0.0]]])
    present = np.array(
        [[[True, False], [True, False]], [[True, False], [True, False]]]
    )
    filled = analysis._intensity_tables(excess, present)
    assert np.isnan(filled[0, 0, 1])
    spread = analysis._channel_spreads(filled, min_hits=2)
    assert spread.n > 0
    assert np.isfinite(spread.sample_share)


def test_verdict_holds_when_shoulder_tracks_demo_and_massive_does_not():
    def _row(mass: float, shoulder: float) -> analysis.SiteSpread:
        occ = analysis.Spread(sample=0.1, noise=0.1, sample_share=0.5, n=16)
        return analysis.SiteSpread(
            layer="linear",
            step=0,
            n_channels=8,
            jaccard_same_sample=0.6,
            jaccard_same_noise=0.2,
            occ_massive=occ,
            occ_shoulder=occ,
            int_massive=analysis.Spread(0.1, 0.4, mass, 16),
            int_shoulder=analysis.Spread(0.4, 0.1, shoulder, 16),
        )

    holds = analysis._verdict([_row(0.25, 0.80)])
    fails = analysis._verdict([_row(0.80, 0.30)])
    unclear = analysis._verdict([_row(0.55, 0.58)])
    assert holds.startswith("verdict=HOLDS")
    assert fails.startswith("verdict=FAILS")
    assert unclear.startswith("verdict=INCONCLUSIVE")


def test_script_wires_channel_mad_and_splits_occupancy_from_height():
    text = (TOOLS / "analyze_dit_outlier_sample_vs_noise.py").read_text(encoding="utf-8")
    assert 'ref_mode="channel_mad"' in text
    assert "occupancy vs intensity" in text
    assert "engine.step" in text
    assert "backward" not in text
