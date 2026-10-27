"""Tests for pool vs per-sample-max clip-intervention action RMSE."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_pool_psm_clip_action_rmse as analysis  # noqa: E402


def test_chunks_covers_ragged_tail():
    groups = list(analysis._chunks([0, 1, 2, 3, 4], 2))
    assert groups == [[0, 1], [2, 3], [4]]


def test_clip_massive_caps_only_psm_tail():
    x = torch.tensor(
        [
            [1.0, -20.0],
            [5.0, 12.0],
            [11.0, 3.0],
        ],
        dtype=torch.float32,
    )
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    out = analysis._clip_arm(
        x,
        c_pool,
        c_psm,
        arm="massive",
        skip_first_token=False,
        n_tokens=3,
        width=2,
    )
    want = torch.tensor(
        [
            [1.0, -10.0],
            [5.0, 10.0],
            [10.0, 3.0],
        ]
    )
    torch.testing.assert_close(out.activation, want)
    assert int(out.n_hit.item()) == 3


def test_clip_normal_caps_band_and_leaves_massive():
    x = torch.tensor(
        [
            [1.0, -20.0],
            [5.0, 12.0],
            [11.0, 3.0],
        ],
        dtype=torch.float32,
    )
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    out = analysis._clip_arm(
        x,
        c_pool,
        c_psm,
        arm="normal",
        skip_first_token=False,
        n_tokens=3,
        width=2,
    )
    want = torch.tensor(
        [
            [1.0, -20.0],
            [4.0, 12.0],
            [11.0, 3.0],
        ]
    )
    torch.testing.assert_close(out.activation, want)
    assert int(out.n_hit.item()) == 1


def test_clip_skip_first_token_leaves_state_row():
    x = torch.tensor(
        [
            [100.0, -100.0],
            [20.0, 5.0],
        ],
        dtype=torch.float32,
    )
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    massive = analysis._clip_arm(
        x,
        c_pool,
        c_psm,
        arm="massive",
        skip_first_token=True,
        n_tokens=2,
        width=2,
    )
    normal = analysis._clip_arm(
        x,
        c_pool,
        c_psm,
        arm="normal",
        skip_first_token=True,
        n_tokens=2,
        width=2,
    )
    torch.testing.assert_close(massive.activation[0], x[0])
    torch.testing.assert_close(normal.activation[0], x[0])
    torch.testing.assert_close(massive.activation[1], torch.tensor([10.0, 5.0]))
    torch.testing.assert_close(normal.activation[1], torch.tensor([20.0, 4.0]))


def test_clip_keeps_engine_padding_and_counts_live_batch():
    live = torch.tensor([[20.0, 1.0], [2.0, 1.0]])
    pad = torch.zeros(2, 2)
    x = torch.cat([live, pad], dim=0)
    c_pool = torch.tensor([4.0, 4.0])
    c_psm = torch.tensor([10.0, 10.0])
    out = analysis._clip_arm(
        x,
        c_pool,
        c_psm,
        arm="massive",
        skip_first_token=False,
        n_tokens=2,
        width=2,
        count_batch=1,
    )
    assert tuple(out.activation.shape) == (4, 2)
    torch.testing.assert_close(out.activation[:2, 0], torch.tensor([10.0, 2.0]))
    torch.testing.assert_close(out.activation[2:], pad)
    assert int(out.n_hit.item()) == 1


def test_clip_none_is_identity():
    x = torch.randn(6, 3)
    out = analysis._clip_arm(
        x,
        torch.ones(3),
        torch.ones(3) * 2,
        arm="none",
        skip_first_token=False,
        n_tokens=3,
        width=3,
    )
    assert out.activation is x
    assert int(out.n_hit.item()) == 0


def test_action_parts_match_manual_rmse():
    ref = torch.zeros(2, 4, 3)
    pred = torch.zeros(2, 4, 3)
    pred[0, :, :] = 2.0
    pred[1, -1, :-1] = 4.0
    pred[1, :, -1] = 1.0
    total, endpoint, local, gripper = analysis._action_parts(pred, ref)
    np.testing.assert_allclose(float(total[0].item()), 2.0)
    np.testing.assert_allclose(float(endpoint[1].item()), 4.0)
    np.testing.assert_allclose(float(gripper[1].item()), 1.0)
    assert total.device == pred.device
    assert local.shape == (2,)


def test_mean_pairwise_rmse_is_off_diagonal_mean():
    chunks = torch.zeros(3, 1, 2, 2)
    chunks[1] = 3.0
    chunks[2] = 6.0
    band = analysis._mean_pairwise_rmse(chunks)
    pair_01 = 3.0
    pair_02 = 6.0
    pair_12 = 3.0
    want = (2 * pair_01 + 2 * pair_02 + 2 * pair_12) / 6.0
    np.testing.assert_allclose(float(band[0].item()), want)
    assert band.device == chunks.device
