"""Tests for sensitivity-budgeted block clipping and the clip Pareto edits."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import analyze_dit_budget_clip as budget  # noqa: E402
import analyze_dit_clip_pareto as pareto  # noqa: E402
import analyze_dit_w4a4_gptq as gptq_screen  # noqa: E402
import analyze_dit_w4a4_granularity as w4a4  # noqa: E402
import analyze_dit_w4a4_migrate as migrate  # noqa: E402
from qvla.core.quantize import _int_fp_dequantize, gptq_quantize, rtn_quantize  # noqa: E402


def test_select_fit_indices_span_the_pool():
    indices = budget.select_fit_indices(8, 80)
    assert indices[0] == 0
    assert indices[-1] == 79
    assert len(set(indices)) == 8
    assert budget.select_fit_indices(1, 10) == [0]


def test_layer_mask_keeps_the_lowest_sensitivities():
    mask = budget.layer_low_g_mask(torch.tensor([4.0, 3.0, 2.0, 1.0]), 0.5)
    assert mask.tolist() == [False, False, True, True]


def test_within_block_mask_is_local_to_each_group():
    mean_g = torch.tensor([1.0, 4.0, 3.0, 2.0, 8.0, 7.0, 6.0, 5.0])
    mask = budget.within_block_low_g_mask(mean_g, 0.5, block=4)
    assert mask.tolist() == [True, False, False, True, False, False, True, True]


def test_clip_pulls_a_cheap_spike_down_to_the_protected_max():
    values = torch.tensor([[-10.0, 2.0, 0.5, 0.5]])
    mask = torch.tensor([True, False, False, False])
    out = budget.clip_low_g_blocks(values, mask, ratio=1.0, block=4)
    assert torch.allclose(out, torch.tensor([[-2.0, 2.0, 0.5, 0.5]]))
    sensitivity = torch.tensor([[0.1, 4.0, 4.0, 4.0]])
    stats = budget.clip_block_stats(values, sensitivity, mask, ratio=1.0, block=4)
    assert stats.n_changed == 1
    assert stats.n_cheap_argmax == 1
    assert abs(stats.sum_impact - 0.8) < 1e-5
    assert abs(stats.sum_scale_before - 10.0) < 1e-5
    assert abs(stats.sum_scale_after - 2.0) < 1e-5


def test_ratio_gate_leaves_a_moderate_spike_untouched():
    values = torch.tensor([[3.0, 2.0, 0.5, 0.5]])
    mask = torch.tensor([True, False, False, False])
    out = budget.clip_low_g_blocks(values, mask, ratio=2.0, block=4)
    assert torch.allclose(out, values)
    stats = budget.clip_block_stats(
        values, torch.ones_like(values), mask, ratio=2.0, block=4
    )
    assert stats.n_changed == 0
    assert abs(stats.sum_scale_after - stats.sum_scale_before) < 1e-5


def test_protected_spike_is_not_clipped():
    values = torch.tensor([[10.0, 1.0, 1.0, 1.0]])
    mask = torch.tensor([False, True, True, True])
    out = budget.clip_low_g_blocks(values, mask, ratio=1.0, block=4)
    assert torch.allclose(out, values)


def test_smooth_scale_balances_activation_and_weight():
    scale = migrate.smooth_scales(
        torch.tensor([8.0, 1.0]),
        torch.tensor([2.0, 4.0]),
        0.5,
    )
    assert torch.allclose(scale, torch.tensor([2.0, 0.5]))


def test_hadamard_weight_and_activation_preserve_the_product():
    matrix = pareto.hadamard_matrix(4)
    weight = torch.tensor([[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 3.0, -2.0]])
    activation = torch.tensor([[[0.5, -1.0, 2.0, 0.25]]])
    baseline = torch.nn.functional.linear(activation, weight)
    rotated_x = pareto.mix_blocks(activation, matrix)
    rotated_w = migrate.mix_weight(weight, matrix)
    out = torch.nn.functional.linear(rotated_x, rotated_w)
    assert torch.allclose(out, baseline, atol=1e-5)


def test_per_channel_int4_uses_one_scale_per_channel():
    values = torch.tensor([[[1.0, 10.0], [1.0, 0.0], [1.0, 0.0]]])
    out = w4a4.quantize_activation(values, "int_channel")
    assert out.shape == values.shape
    assert abs(float(out[0, 0, 1]) - 10.0) < 1e-4
    assert abs(float(out[0, 0, 0]) - 1.0) < 1e-4


def test_token_groups_keep_a_spike_inside_its_group():
    values = torch.zeros(1, 20, 1)
    values[0, 0, 0] = 100.0
    values[0, 10, 0] = 1.0
    out = w4a4.quantize_activation(values, "int_channel_g10")
    assert abs(float(out[0, 0, 0]) - 100.0) < 1e-3
    assert abs(float(out[0, 10, 0]) - 1.0) < 1e-3
    shared = w4a4.quantize_activation(values, "int_channel")
    assert abs(float(shared[0, 10, 0])) < 0.2


def test_percentile_channel_scale_saturates_the_spike():
    tokens = torch.ones(1, 20, 1)
    tokens[0, 0, 0] = 100.0
    out = w4a4.quantize_activation(tokens, "fp_channel_p95")
    assert float(out.abs().amax()) < 100.0
    full = w4a4.quantize_activation(tokens, "fp_channel")
    assert abs(float(full[0, 0, 0]) - 100.0) < 1e-3


def test_cap_stops_at_k_times_the_second_max():
    values = torch.tensor([[10.0, 1.0, 1.0, 1.0], [3.0, 1.0, 1.0, 1.0]])
    out = pareto.cap_block_spike(values, 4.0, block=4)
    assert torch.allclose(out[0], torch.tensor([4.0, 1.0, 1.0, 1.0]))
    assert torch.allclose(out[1], values[1])


def test_hadamard_roundtrip_is_identity():
    matrix = pareto.hadamard_matrix(4)
    values = torch.tensor([[1.5, -2.0, 0.25, 8.0], [0.0, 1.0, -1.0, 0.5]])
    out = pareto.mix_blocks(pareto.mix_blocks(values, matrix), matrix.T)
    assert torch.allclose(out, values, atol=1e-5)


def test_step_weight_emphasizes_later_denoising():
    assert gptq_screen.step_xtx_weight(0, "uniform") == 1.0
    assert gptq_screen.step_xtx_weight(9, "uniform") == 1.0
    assert gptq_screen.step_xtx_weight(0, "weighted") == 1.0
    assert gptq_screen.step_xtx_weight(9, "weighted") == 10.0


def test_smoothed_hessian_matches_scaled_activations():
    activation = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
    scale = torch.tensor([2.0, 0.5])
    hessian = activation.T @ activation
    got = gptq_screen.smoothed_hessian(hessian, scale)
    scaled = activation / scale.view(1, -1)
    assert torch.allclose(got, scaled.T @ scaled)


def test_gptq_output_error_is_at_most_rtn():
    torch.manual_seed(0)
    weight = torch.randn(8, 32)
    activation = torch.randn(64, 32)
    hessian = activation.T @ activation
    rtn = rtn_quantize(weight, group_size=16, weight_bits=4, weight_format="int")
    gptq = gptq_quantize(
        weight,
        hessian,
        group_size=16,
        block_size=16,
        damp_percent=0.01,
        weight_bits=4,
        weight_format="int",
    )

    def output_mse(packed) -> float:
        dequant = _int_fp_dequantize(
            packed.qweight,
            packed.weight_scale,
            packed.group_size,
            weight_format="int",
        )
        reference = torch.nn.functional.linear(activation, weight)
        pred = torch.nn.functional.linear(activation, dequant)
        return float((pred - reference).square().mean())

    assert output_mse(gptq) <= output_mse(rtn) + 1e-8


def test_all_clippable_block_falls_back_to_the_second_max():
    values = torch.tensor([[10.0, 3.0, 1.0, 1.0]])
    mask = torch.ones(4, dtype=torch.bool)
    out = budget.clip_low_g_blocks(values, mask, ratio=1.0, block=4)
    assert torch.allclose(out, torch.tensor([[3.0, 3.0, 1.0, 1.0]]))
