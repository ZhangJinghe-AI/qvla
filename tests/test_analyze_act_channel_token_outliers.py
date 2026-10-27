"""Viz clip masks must match QVLA collector tip/rest (pad does not floor)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_act_channel_token_outliers as viz  # noqa: E402


def _pi05_image_labels() -> list[str]:
    return ["image[0]", "image[0]", "task", "lang_pad"]


def test_pi05_image_rest_excludes_lang_pad():
    tip, rest = viz._tip_rest_masks(
        _pi05_image_labels(), fit_tokens="image", model_kind="pi05"
    )
    assert tip.tolist() == [True, True, False, False]
    assert rest is not None
    assert rest.tolist() == [False, False, True, False]


def test_groot_image_rest_is_complement_including_pad():
    labels = ["lang_pad", "image[0]", "task"]
    tip, rest = viz._tip_rest_masks(
        labels, fit_tokens="image", model_kind="groot_n17"
    )
    assert tip.tolist() == [False, True, False]
    assert rest is not None
    assert rest.tolist() == [True, False, True]


def test_image_lang_pad_tip_includes_pad():
    tip, rest = viz._tip_rest_masks(
        _pi05_image_labels(),
        fit_tokens="image_lang_pad",
        model_kind="pi05",
    )
    assert tip.tolist() == [True, True, False, True]
    assert rest is not None
    assert rest.tolist() == [False, False, True, False]


def test_pi05_image_pad_does_not_floor_clip():
    labels = _pi05_image_labels()
    activation = torch.tensor(
        [[4.0, 4.0], [5.0, 5.0], [3.0, 3.0], [100.0, 100.0]]
    )
    clip_level, rest_max, _ = viz._fit_clip_levels(
        activation,
        labels,
        kappa=0.0,
        bulk_percentile=None,
        std_k=3.0,
        fit_tokens="image",
        model_kind="pi05",
    )
    assert rest_max.tolist() == [3.0, 3.0]
    assert bool((clip_level < 50.0).all().item()), clip_level.tolist()
    mask0 = viz._token_outlier_mask(activation[:, 0], float(clip_level[0].item()))
    assert mask0.tolist() == [False, False, False, True]


def test_pi05_image_lang_pad_complement_floors_by_lang_not_as_tip_only():
    labels = _pi05_image_labels()
    activation = torch.tensor(
        [[4.0], [5.0], [3.0], [6.0]]
    )
    _, rest_max, _ = viz._fit_clip_levels(
        activation,
        labels,
        kappa=0.0,
        bulk_percentile=None,
        std_k=3.0,
        fit_tokens="image_lang_pad",
        model_kind="pi05",
    )
    assert rest_max.tolist() == [3.0]


def test_std_k_stream_matches_concat_fit_and_clip_pct():
    """Chunked Welford + replay counts match the concatenated mean+k·std path."""
    labels = ["image[0]", "image[0]", "task", "lang_pad", "image[1]", "state"]
    activation = torch.tensor(
        [
            [4.0, 1.0],
            [8.0, 2.0],
            [3.0, 9.0],
            [100.0, 100.0],
            [6.0, 1.5],
            [2.0, 4.0],
        ],
        dtype=torch.float32,
    )
    clip, rest, _ = viz._fit_clip_levels(
        activation,
        labels,
        kappa=0.0,
        bulk_percentile=None,
        std_k=3.0,
        fit_tokens="image",
        model_kind="pi05",
    )
    stream = viz._StdKStream()
    replay = viz._ClipReplay(clip, channels=[1, 0])
    for chunk, labs in (
        (activation[:2], labels[:2]),
        (activation[2:4], labels[2:4]),
        (activation[4:], labels[4:]),
    ):
        stream.update(chunk, labs, fit_tokens="image", model_kind="pi05")
        replay.update(chunk, labs, fit_tokens="image", model_kind="pi05")
    got, got_rest, _ = stream.fit(3.0)
    torch.testing.assert_close(got, clip, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_rest, rest, rtol=1e-5, atol=1e-5)
    assert stream.token_n == activation.shape[0]
    torch.testing.assert_close(stream.token_amax, activation.abs().amax(dim=0))
    np.testing.assert_allclose(
        replay.clip_pct(),
        viz._channel_outlier_clip_pct(activation, clip),
        rtol=1e-6,
        atol=1e-6,
    )
    cols = replay.columns()
    torch.testing.assert_close(cols[:, 0], activation[:, 1].abs())
    torch.testing.assert_close(cols[:, 1], activation[:, 0].abs())


def test_take_plot_tokens_keeps_marked_samples_in_order():
    def meta(n: int, *, sample_index: int, for_plot: bool) -> viz.SampleMeta:
        return viz.SampleMeta(
            sample_index=sample_index,
            n_per_sample=n,
            n_img=1,
            num_patches=1,
            num_images=1,
            lang_len=1,
            lang_bucket=1,
            prompt="",
            labels=tuple("image[0]" for _ in range(n)),
            images=np.zeros((1, 1, 1, 3), dtype=np.uint8),
            for_plot=for_plot,
        )

    metas = [meta(2, sample_index=0, for_plot=True), meta(1, sample_index=1, for_plot=False), meta(2, sample_index=2, for_plot=True)]
    col = torch.tensor([1.0, 2.0, 9.0, 3.0, 4.0])
    mask = torch.tensor([False, True, True, False, True])
    got_col, got_mask, kept = viz._take_plot_tokens(col, mask, metas)
    assert got_col.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert got_mask.tolist() == [False, True, False, True]
    assert [m.sample_index for m in kept] == [0, 2]


def test_take_plot_tokens_follows_requested_sample_order():
    def meta(n: int, *, sample_index: int) -> viz.SampleMeta:
        return viz.SampleMeta(
            sample_index=sample_index,
            n_per_sample=n,
            n_img=1,
            num_patches=1,
            num_images=1,
            lang_len=1,
            lang_bucket=1,
            prompt="",
            labels=tuple("image[0]" for _ in range(n)),
            images=np.zeros((1, 1, 1, 3), dtype=np.uint8),
        )

    metas = [meta(1, sample_index=0), meta(1, sample_index=1), meta(1, sample_index=2)]
    col = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([False, False, True])
    got_col, _got_mask, kept = viz._take_plot_tokens(
        col, mask, metas, sample_order=[2, 0]
    )
    assert got_col.tolist() == [3.0, 1.0]
    assert [m.sample_index for m in kept] == [2, 0]


def test_smallest_selected_channels_are_the_mad_tail_closest_to_the_bulk():
    ch_amax = torch.tensor([1.0, 1.1, 0.9, 1.05, 8.0, 3.2, 20.0])
    largest = [ch for ch, _, _, _ in viz._rank_by_amax(ch_amax, top_k=3)]
    smallest = [
        ch for ch, _, _, _ in viz._smallest_selected_by_amax(ch_amax, top_k=3)
    ]
    assert largest[0] == 6
    assert 6 in smallest or 4 in smallest
    assert smallest[0] != largest[0]
    assert smallest == sorted(smallest, key=lambda i: float(ch_amax[i]))


def test_object30_plot_samples_are_inside_object120():
    from qvla.calibration.file import load_calibration_dataset

    p30 = Path("/phyai_workspace/calibration_data/libero_object_30_7_demo.npz")
    p120 = Path("/phyai_workspace/calibration_data/libero_object_120_7_demo.npz")
    keys = viz._plot_sample_keys(str(p30), 8)
    batches, _meta = load_calibration_dataset(p120)
    hit = [i for i, batch in enumerate(batches) if viz._pi05_batch_key(batch) in keys]
    assert hit == [0, 1, 2, 18, 19, 20, 24, 25]

