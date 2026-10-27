"""Tests for MAD-selected vs total-gradient channel ranking."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import analyze_dit_channel_grad_rank as analysis  # noqa: E402
import analyze_dit_outlier_action_detail as detail  # noqa: E402


def test_competition_ranks_share_ties_and_mark_largest_as_one():
    scores = torch.tensor([3.0, 5.0, 5.0, 1.0])
    ranks, order = analysis._competition_ranks(scores)
    assert ranks.tolist() == [3, 1, 1, 4]
    assert order.tolist()[:2] == [1, 2]
    pct = analysis._percentiles(ranks, 4)
    np.testing.assert_allclose(pct.tolist(), [2 / 3, 0.0, 0.0, 1.0])


def test_channel_score_sums_tokens_and_skips_groot_state():
    g = torch.tensor(
        [
            [100.0, 0.0],
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )
    np.testing.assert_allclose(
        analysis._channel_total_sensitivity(g, skip_first_token=False).tolist(),
        [104.0, 6.0],
    )
    np.testing.assert_allclose(
        analysis._channel_total_sensitivity(g, skip_first_token=True).tolist(),
        [4.0, 6.0],
    )


def test_mad_selection_skips_groot_state_amax():
    x = torch.ones(8, 6)
    x[0, 0] = 80.0
    selected_with_state = analysis._mad_selected_channels(x, skip_first_token=False)
    selected_skip = analysis._mad_selected_channels(x, skip_first_token=True)
    assert bool(selected_with_state[0].item())
    assert not bool(selected_skip.any().item())


def _tipped_activation(n_tokens: int = 16, n_channels: int = 8) -> torch.Tensor:
    x = torch.ones(n_tokens, n_channels)
    x[:, 0] = 4.0
    x[0, 0] = 40.0
    return x


def test_p_at_k_is_one_when_selected_are_the_top_scores():
    x = _tipped_activation()
    selected = analysis._mad_selected_channels(x, skip_first_token=False)
    assert int(selected.sum().item()) >= 1
    g = torch.zeros_like(x)
    g[:, selected] = 10.0
    g[:, ~selected] = 0.1
    site = analysis._site_rank(x, g, skip_first_token=False)
    assert site is not None
    assert site.k == int(selected.sum().item())
    np.testing.assert_allclose(site.p_at_k, 1.0)
    np.testing.assert_allclose(site.baseline, site.k / site.n_channels)
    np.testing.assert_allclose(site.enrichment, 1.0 / site.baseline)
    assert float(site.percentiles[selected].max().item()) < 0.2


def test_p_at_k_is_zero_when_selected_are_the_bottom_scores():
    x = _tipped_activation()
    selected = analysis._mad_selected_channels(x, skip_first_token=False)
    g = torch.zeros_like(x)
    g[:, selected] = 0.01
    g[:, ~selected] = 5.0
    site = analysis._site_rank(x, g, skip_first_token=False)
    assert site is not None
    np.testing.assert_allclose(site.p_at_k, 0.0)
    np.testing.assert_allclose(site.enrichment, 0.0)
    assert float(site.percentiles[selected].min().item()) > 0.5


def test_k0_table_is_skipped():
    x = torch.ones(16, 8)
    g = torch.ones_like(x)
    assert analysis._site_rank(x, g, skip_first_token=False) is None


def test_layers_are_ranked_separately():
    x = _tipped_activation()
    selected = analysis._mad_selected_channels(x, skip_first_token=False)
    low = torch.full_like(x, 0.01)
    high = torch.full_like(x, 50.0)
    low[:, selected] = 1.0
    high[:, selected] = 80.0
    low_site = analysis._site_rank(x, low, skip_first_token=False)
    high_site = analysis._site_rank(x, high, skip_first_token=False)
    assert low_site is not None and high_site is not None
    assert torch.equal(low_site.ranks, high_site.ranks)
    assert float(low_site.scores.max().item()) < 20.0
    assert float(high_site.scores.min().item()) > 20.0


def test_groot_state_row_does_not_enter_score_or_selection():
    x = torch.ones(17, 8)
    x[0, 0] = 80.0
    g = torch.zeros_like(x)
    g[0] = 100.0
    g[1:, 1] = 3.0
    assert analysis._site_rank(x, g, skip_first_token=True) is None
    x[2, 1] = 40.0
    selected = analysis._mad_selected_channels(x, skip_first_token=True)
    assert bool(selected[1].item())
    assert not bool(selected[0].item())
    g[1:, 1] = 7.0
    g[1:, 0] = 0.2
    site = analysis._site_rank(x, g, skip_first_token=True)
    assert site is not None
    assert int(site.order[0].item()) == 1


def test_plots_and_summary_write(tmp_path: Path):
    x = _tipped_activation()
    g = torch.linspace(0.1, 2.0, x.numel()).reshape_as(x)
    g[:, 0] = 8.0
    site = analysis._site_rank(x, g, skip_first_token=False)
    assert site is not None
    row = analysis._row_from_site(site, layer="linear", step=3, sample=0, noise=0)
    p_sel = site.percentiles[site.selected].detach().cpu().numpy()
    p_uns = site.percentiles[~site.selected].detach().cpu().numpy()
    selected_hist = np.zeros(analysis.PERCENTILE_BINS)
    unselected_hist = np.zeros(analysis.PERCENTILE_BINS)
    analysis._hist_add(selected_hist, p_sel)
    analysis._hist_add(unselected_hist, p_uns)
    bundle = analysis.RankBundle(
        rows=[row, analysis.TableRow(**{**row.__dict__, "step": 4, "enrichment": 3.0})],
        n_empty=1,
        selected_percentiles=np.asarray(p_sel, dtype=np.float64),
        selected_hist=selected_hist,
        unselected_hist=unselected_hist,
        example=analysis._example_from_site(
            site, layer="linear", step=3, sample=0, noise=0
        ),
    )
    summary = tmp_path / "summary.txt"
    analysis._write_summary(bundle, summary, metadata=["model=pi05"])
    text = summary.read_text(encoding="utf-8")
    assert "mean_P@k=" in text
    assert "selected percentile" in text
    assert "step=03" in text
    csv_path = tmp_path / "tables.csv"
    analysis._write_tables_csv(bundle.rows, csv_path)
    assert "p_at_k" in csv_path.read_text(encoding="utf-8").splitlines()[0]
    analysis._plot_percentile_cdf(bundle, tmp_path / "cdf.png", title="cdf")
    analysis._plot_enrichment(bundle, tmp_path / "enrich.png", title="enrich")
    analysis._plot_example_table(bundle.example, tmp_path / "ex.png", title="ex")
    assert (tmp_path / "cdf.png").is_file()
    assert (tmp_path / "enrich.png").is_file()
    assert (tmp_path / "ex.png").is_file()


def test_output_hessian_scores_weight_energy_by_token_s():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.0, 1.0]])
    token_s = torch.tensor([1.0, 2.0, 4.0])
    scores = analysis._output_hessian_scores(
        x, token_s, skip_first_token=False
    )
    np.testing.assert_allclose(scores.tolist(), [19.0, 40.0])
    skipped = analysis._output_hessian_scores(
        x, token_s, skip_first_token=True
    )
    np.testing.assert_allclose(skipped.tolist(), [18.0, 36.0])


def test_output_hessian_rank_follows_F_not_input_jacobian():
    x = _tipped_activation()
    selected = analysis._mad_selected_channels(x, skip_first_token=False)
    token_s = torch.ones(x.shape[0])
    scores = analysis._output_hessian_scores(
        x, token_s, skip_first_token=False
    )
    site = analysis._site_rank_from_scores(
        x, scores, skip_first_token=False
    )
    assert site is not None
    assert int(site.order[0].item()) == 0
    assert bool(selected[0].item())
    np.testing.assert_allclose(site.p_at_k, 1.0)


def test_script_wires_agreed_protocol():
    text = (TOOLS / "analyze_dit_channel_grad_rank.py").read_text(encoding="utf-8")
    assert "P@k = |Sel ∩ Top-k(S)| / k" in text
    assert "p_j = (rank_j - 1) / (C - 1)" in text
    assert "S_j = sum_t g_{t,j}" in text
    assert "F_c = sum_t s_t x_{t,c}^2" in text
    assert "skip_first_token = args.model == \"groot_n17\"" in text
    assert "massive" not in text
    assert "shoulder" not in text
    assert "_histogram_summaries" not in text
    assert detail._select_channels_device is not None
