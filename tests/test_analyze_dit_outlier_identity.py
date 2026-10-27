"""Tests for DiT massive identity energy and full-support overwrite."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_outlier_identity as analysis  # noqa: E402


def _activation(spike_token: int, spike_value: float) -> torch.Tensor:
    values = torch.ones(32, 8)
    values[spike_token, 0] = spike_value
    values[4:8, 0] = torch.tensor([7.0, 6.0, 5.0, 4.0])
    return values


def test_site_masks_skip_groot_state_token():
    values = torch.ones(33, 8)
    values[0, 0] = 400.0
    values[2, 0] = 80.0
    values[4:8, 0] = torch.tensor([7.0, 6.0, 5.0, 4.0])
    _live, massive, shoulder = analysis._site_masks(
        values,
        std_k=3.0,
        skip_first_token=True,
    )
    assert not bool(massive[0].any().item())
    assert not bool(shoulder[0].any().item())
    assert bool(massive[2, 0].item())


def test_topk_among_picks_highest_candidate_scores():
    scores = torch.tensor([[1.0, 8.0], [3.0, 2.0], [9.0, 4.0]])
    candidate = torch.tensor(
        [[True, True], [True, False], [False, True]],
        dtype=torch.bool,
    )
    chosen = analysis._topk_among(scores, candidate, k=2)
    assert int(chosen.sum().item()) == 2
    assert bool(chosen[0, 1].item())
    assert bool(chosen[2, 1].item())
    assert not bool(chosen[2, 0].item())


def test_energy_identical_activations_are_stereotyped():
    stacked = torch.stack([_activation(2, 80.0)])
    energy = analysis._energy_from_pair(
        {"layer": stacked},
        {"layer": stacked.clone()},
        std_k=3.0,
        skip_first_token=False,
    )
    assert energy["cosine_massive"] > 0.999
    assert energy["cosine_shoulder"] > 0.999
    assert energy["rel_diff_massive"] == 0.0
    assert energy["l1_share_massive"] == 0.0
    assert energy["jaccard_massive_channels"] == 1.0


def test_energy_difference_on_massive_spike_is_attributed_to_massive():
    source = torch.stack([_activation(2, 80.0)])
    donor_live = _activation(2, 80.0)
    donor_live[2, 0] = 50.0
    energy = analysis._energy_from_pair(
        {"layer": source},
        {"layer": torch.stack([donor_live])},
        std_k=3.0,
        skip_first_token=False,
    )
    assert energy["l1_share_massive"] > 0.99
    assert energy["l1_share_shoulder"] < 0.01
    assert energy["rel_diff_massive"] > energy["rel_diff_shoulder"]


def test_live_overwrite_writes_donor_not_old_additive_delta():
    captured_a = 50.0
    captured_b = 40.0
    live = _activation(2, 58.0)
    donor = _activation(2, captured_b)
    result = analysis._apply_live_overwrite(
        live,
        donor,
        arm="massive",
        std_k=3.0,
        skip_first_token=False,
    )
    assert bool(result.mask[2, 0].item())
    assert abs(float(result.changed[2, 0].item()) - captured_b) < 1e-5
    old_additive = 58.0 + (captured_b - captured_a)
    assert abs(float(result.changed[2, 0].item()) - old_additive) > 1.0
    assert torch.allclose(result.changed[~result.mask], live[~result.mask])


def test_live_overwrite_circles_the_live_tensor():
    source_live = _activation(2, 80.0)
    donor_live = _activation(2, 70.0)
    donor_live[3, 0] = 12.0
    massive = analysis._apply_live_overwrite(
        source_live,
        donor_live,
        arm="massive",
        std_k=3.0,
        skip_first_token=False,
    )
    assert bool(massive.mask[2, 0].item())
    assert not bool(massive.mask[3, 0].item())
    assert abs(float(massive.changed[2, 0].item()) - 70.0) < 1e-5
    shoulder_k = analysis._apply_live_overwrite(
        source_live,
        donor_live,
        arm="shoulder_k",
        std_k=3.0,
        skip_first_token=False,
    )
    assert int(shoulder_k.mask.sum().item()) == int(massive.mask.sum().item())
    assert not bool((massive.mask & shoulder_k.mask).any().item())


def test_full_overwrite_copies_donor_except_groot_state():
    live = _activation(2, 80.0)
    donor = _activation(3, 70.0)
    result = analysis._apply_live_overwrite(
        live,
        donor,
        arm="all",
        std_k=3.0,
        skip_first_token=False,
    )
    assert torch.equal(result.changed, donor)
    assert bool(result.mask.all().item())

    groot_live = torch.ones(33, 8)
    groot_live[0, 0] = 400.0
    groot_live[2, 0] = 80.0
    groot_donor = groot_live.clone()
    groot_donor[0, 0] = 10.0
    groot_donor[2, 0] = 20.0
    groot = analysis._apply_live_overwrite(
        groot_live,
        groot_donor,
        arm="all",
        std_k=3.0,
        skip_first_token=True,
    )
    assert torch.equal(groot.changed[0], groot_live[0])
    assert torch.equal(groot.changed[1:], groot_donor[1:])
    assert not bool(groot.mask[0].any().item())


def test_normal_overwrite_is_complement_of_massive_and_shoulder():
    live = _activation(2, 80.0)
    donor = torch.full_like(live, 3.0)
    massive = analysis._apply_live_overwrite(
        live, donor, arm="massive", std_k=3.0, skip_first_token=False
    )
    shoulder = analysis._apply_live_overwrite(
        live, donor, arm="shoulder", std_k=3.0, skip_first_token=False
    )
    normal = analysis._apply_live_overwrite(
        live, donor, arm="normal", std_k=3.0, skip_first_token=False
    )
    assert not bool((normal.mask & massive.mask).any().item())
    assert not bool((normal.mask & shoulder.mask).any().item())
    assert torch.equal(
        normal.mask | massive.mask | shoulder.mask,
        torch.ones_like(normal.mask),
    )
    assert torch.allclose(normal.changed[normal.mask], donor[normal.mask])
    assert torch.allclose(normal.changed[~normal.mask], live[~normal.mask])


def test_normal_overwrite_skips_groot_state_token():
    live = torch.ones(33, 8)
    live[0, 0] = 400.0
    live[2, 0] = 80.0
    live[4:8, 0] = torch.tensor([7.0, 6.0, 5.0, 4.0])
    donor = live.clone()
    donor[0, 0] = 10.0
    donor[2, 0] = 20.0
    for arm in analysis.ARMS:
        result = analysis._apply_live_overwrite(
            live,
            donor,
            arm=arm,
            std_k=3.0,
            skip_first_token=True,
        )
        assert torch.equal(result.changed[0], live[0])
        assert not bool(result.mask[0].any().item())


def test_plumbing_verdict_ok_when_action_becomes_donor():
    def _row(*, closer: bool, cosine: float) -> analysis.OverwriteRow:
        return analysis.OverwriteRow(
            model="pi05",
            noise=0,
            source=0,
            donor=1,
            arm="all",
            n_sites=1,
            skipped_sites=0,
            n_coords=100,
            exchanged_l1=1.0,
            source_l1=1.0,
            donor_l1=1.0,
            source_donor_rmse=1.0,
            source_rmse=0.9 if closer else 0.1,
            donor_rmse=0.1 if closer else 0.9,
            relative_shift=0.9 if closer else 0.1,
            donor_projection=cosine,
            donor_cosine=cosine,
            arm_endpoint_rmse=0.0,
            arm_mean_shift_rmse=0.0,
            arm_local_rmse=0.0,
            gripper_rmse=0.0,
            gripper_switch_shift=0.0,
        )

    ok = analysis._verdict([], [_row(closer=True, cosine=0.95) for _ in range(8)])
    assert ok.startswith("verdict=PLUMBING_OK")
    fail = analysis._verdict([], [_row(closer=False, cosine=0.05) for _ in range(8)])
    assert fail.startswith("verdict=PLUMBING_FAIL")
    live = torch.ones(33, 8)
    live[0, 0] = 400.0
    live[2, 0] = 80.0
    live[4:8, 0] = torch.tensor([7.0, 6.0, 5.0, 4.0])
    donor = live.clone()
    donor[0, 0] = 10.0
    donor[2, 0] = 20.0
    for arm in analysis.ARMS:
        result = analysis._apply_live_overwrite(
            live,
            donor,
            arm=arm,
            std_k=3.0,
            skip_first_token=True,
        )
        assert torch.equal(result.changed[0], live[0])
        assert not bool(result.mask[0].any().item())


def test_score_or_nan_blank_when_nothing_is_exchanged():
    source = torch.zeros(4, 2)
    donor = torch.ones(4, 2)
    score = analysis._score_or_nan(source, source, donor, exchanged_l1=0.0)
    assert math.isnan(score["donor_cosine"])
    assert math.isnan(score["donor_projection"])


def test_verdict_holds_when_shoulder_moves_and_massive_does_not():
    energy = [
        analysis.EnergyRow(
            model="pi05",
            noise=0,
            source=0,
            donor=1,
            cosine_massive=0.98,
            cosine_shoulder=0.4,
            cosine_all=0.5,
            l1_share_massive=0.01,
            l1_share_shoulder=0.4,
            rel_diff_massive=0.02,
            rel_diff_shoulder=0.3,
            rel_diff_all=0.2,
            jaccard_massive_channels=0.9,
            n_massive=10,
            n_shoulder=100,
            n_shoulder_k=10,
            l1_diff_massive=1.0,
            l1_diff_shoulder=40.0,
            l1_diff_all=100.0,
        )
    ]

    def _row(arm: str, cosine: float, closer: bool) -> analysis.OverwriteRow:
        source_rmse = 0.1 if not closer else 0.8
        donor_rmse = 0.8 if not closer else 0.1
        return analysis.OverwriteRow(
            model="pi05",
            noise=0,
            source=0,
            donor=1,
            arm=arm,
            n_sites=1,
            skipped_sites=0,
            n_coords=10,
            exchanged_l1=1.0,
            source_l1=1.0,
            donor_l1=1.0,
            source_donor_rmse=1.0,
            source_rmse=source_rmse,
            donor_rmse=donor_rmse,
            relative_shift=source_rmse,
            donor_projection=cosine,
            donor_cosine=cosine,
            arm_endpoint_rmse=0.0,
            arm_mean_shift_rmse=0.0,
            arm_local_rmse=0.0,
            gripper_rmse=0.0,
            gripper_switch_shift=0.0,
        )

    overwrite = [
        _row("massive", 0.02, False),
        _row("shoulder_k", 0.1, False),
        _row("shoulder", 0.6, True),
    ]
    text = analysis._verdict(energy, overwrite)
    assert text.startswith("verdict=HOLDS")
