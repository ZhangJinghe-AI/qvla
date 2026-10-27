"""Collector rest mask: floor by language, ignoring tokens in neither mask."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_PKG_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from qvla.build.collector import AmaxCollectPlan, LayerStats
from qvla.core.clip import selective_channel_outlier_mean_std_amax


def test_split_tip_rest_image_does_not_floor_by_pad():
    ls = LayerStats(in_features=2)
    ls.xtx = torch.zeros(2, 2)
    # img, img, lang, pad
    abs_act = torch.tensor(
        [[4.0, 4.0], [5.0, 5.0], [3.0, 3.0], [100.0, 100.0]]
    )
    ls._adaptive_token_keep = torch.tensor([True, True, False, False])
    ls._adaptive_token_rest = torch.tensor([False, False, True, False])
    tip, rest_amax = ls._split_tip_rest(abs_act, step=None)
    assert tip.tolist() == [[4.0, 4.0], [5.0, 5.0]]
    assert rest_amax.tolist() == [3.0, 3.0]


def test_split_tip_rest_without_rest_mask_uses_complement():
    ls = LayerStats(in_features=2)
    ls.xtx = torch.zeros(2, 2)
    abs_act = torch.tensor(
        [[4.0, 4.0], [5.0, 5.0], [3.0, 3.0], [100.0, 100.0]]
    )
    ls._adaptive_token_keep = torch.tensor([True, True, False, False])
    tip, rest_amax = ls._split_tip_rest(abs_act, step=None)
    assert tip.shape[0] == 2
    assert rest_amax.tolist() == [100.0, 100.0]


def _selective_image_tokens(n_tokens: int, n_channels: int, *, spike: float) -> torch.Tensor:
    maxima = torch.linspace(1.0, 1.5, n_channels - 1)
    normal = torch.stack(
        [torch.linspace(0.0, float(v), n_tokens) for v in maxima],
        dim=1,
    )
    outlier = torch.full((n_tokens, 1), 0.1)
    outlier[0, 0] = spike
    return torch.cat((normal, outlier), dim=1)


def test_selective_unselected_ignores_pad_and_still_clips_it():
    """PI05 ``image``: pad must not set a_j, including MAD-unselected channels."""
    n_ch = 7
    n_img, n_lang, n_pad = 16, 4, 8
    plan = AmaxCollectPlan(
        collect_hessian=False,
        collect_adaptive_inner_channel=True,
        outlier_std_k=3.0,
        outlier_selective_channels=True,
    )
    ls = LayerStats(in_features=n_ch)
    ls.init(n_ch, num_steps=1, device="cpu", amax_plan=plan)

    image = _selective_image_tokens(n_img, n_ch, spike=40.0)
    lang = torch.full((n_lang, n_ch), 0.5)
    pad = torch.full((n_pad, n_ch), 100.0)
    x = torch.cat((image, lang, pad), dim=0)

    keep = torch.zeros(n_img + n_lang + n_pad, dtype=torch.bool)
    keep[:n_img] = True
    rest = torch.zeros_like(keep)
    rest[n_img : n_img + n_lang] = True
    ls._adaptive_token_keep = keep
    ls._adaptive_token_rest = rest
    ls.update(x, step=None)

    a = ls.act_channel_inner_amax()
    assert a.shape == (n_ch,)
    assert bool((a < 50.0).all().item()), a.tolist()

    expected_tip = selective_channel_outlier_mean_std_amax(image.abs(), std_k=3.0)
    expected = torch.maximum(expected_tip, lang.abs().to(torch.float32).amax(dim=0))
    torch.testing.assert_close(a, expected)
    # Unselected channels keep tip hard amax (no-op on image), not pad.
    assert torch.equal(a[:-1], expected_tip[:-1])
    assert float(a[-1].item()) < 40.0
