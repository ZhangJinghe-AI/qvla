"""Tests for cross-sample DiT outlier transplant analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_outlier_transplant as analysis  # noqa: E402


def _activation(spike_token: int, spike_value: float) -> torch.Tensor:
    values = torch.ones(32, 8)
    values[spike_token, 0] = spike_value
    values[4:8, 0] = torch.tensor([7.0, 6.0, 5.0, 4.0])
    return values


def test_signed_components_separate_tip_and_shoulder():
    components = analysis._signed_components(
        _activation(2, 80.0),
        std_k=3.0,
        skip_first_token=False,
    )
    assert float(components["massive"][2, 0]) > 0
    assert float(components["shoulder"][2, 0]) == 0
    assert float(components["shoulder"].abs().sum()) > 0


def test_matched_delta_removes_and_inserts_equal_l1():
    source = torch.tensor([[3.0, 0.0], [0.0, 1.0]])
    donor = torch.tensor([[0.0, -4.0], [2.0, 0.0]])
    target = torch.tensor(2.0)
    delta = analysis._matched_delta(source, donor, target_l1=target)
    expected = -source * (2.0 / 4.0) + donor * (2.0 / 6.0)
    torch.testing.assert_close(delta, expected)


def test_build_plans_matches_massive_and_shoulder_exchange():
    source = {"layer": torch.stack([_activation(2, 80.0)])}
    donor = {"layer": torch.stack([_activation(3, -70.0)])}
    plans = analysis._build_plans(
        source,
        donor,
        std_k=3.0,
        skip_first_token=False,
    )
    assert plans["massive"].matched_sites == 1
    assert plans["shoulder"].matched_sites == 1
    assert plans["massive"].exchanged_l1 == plans["shoulder"].exchanged_l1
    assert tuple(plans["massive"].delta["layer"].shape) == (1, 32, 8)


def test_score_detects_motion_toward_donor():
    source = torch.zeros(4, 2)
    donor = torch.ones(4, 2)
    halfway = torch.full((4, 2), 0.5)
    score = analysis._score(halfway, source, donor)
    assert abs(score["relative_shift"] - 0.5) < 1e-6
    assert abs(score["donor_projection"] - 0.5) < 1e-6
    assert abs(score["donor_cosine"] - 1.0) < 1e-6
    assert abs(score["source_rmse"] - score["donor_rmse"]) < 1e-6


def test_derangement_pairing_covers_each_source_once():
    samples = list(range(30))
    pairs = analysis._sample_pairs(
        samples,
        noise=2,
        pairing="derangement",
        pairing_seed=7,
    )
    assert len(pairs) == 30
    assert sorted(source for source, _donor in pairs) == samples
    assert sorted(donor for _source, donor in pairs) == samples
    assert all(source != donor for source, donor in pairs)
    assert pairs == analysis._sample_pairs(
        samples,
        noise=2,
        pairing="derangement",
        pairing_seed=7,
    )


def test_all_pairing_uses_every_directed_pair():
    pairs = analysis._sample_pairs(
        [3, 5, 8],
        noise=0,
        pairing="all",
        pairing_seed=0,
    )
    assert len(pairs) == 6
    assert (3, 5) in pairs and (5, 3) in pairs
