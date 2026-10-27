"""Per-step DiT adaptive clip: fit, coverage errors, and runtime indexing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_PKG_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from qvla.build.collector import (
    AmaxCollectPlan,
    LayerStats,
    assert_dit_clip_has_per_step_table,
)
from qvla.config import QVLAConfig, ScopeConfig
from qvla.core.clip import (
    channel_outlier_mean_std_amax,
    scheduled_outlier_std_k,
    select_clip_by_output_energy,
    std_k_schedule_bounds,
    selective_channel_outlier_mean_std_amax,
)
from qvla.core.pack import LayerPack
from qvla.core.pipeline import PipelineBuild, Transform
from qvla.core.quantize import no_quantize
from qvla.runtime.quant_linear import QuantLinear


def _adaptive_plan(**kwargs) -> AmaxCollectPlan:
    return AmaxCollectPlan(collect_hessian=False, collect_adaptive_inner_channel=True, **kwargs)


def _selective_tokens(
    n_tokens: int, n_channels: int, *, spike: float
) -> torch.Tensor:
    """Varied-amax channels plus one MAD outlier so selective clip is defined."""
    maxima = torch.linspace(1.0, 1.5, n_channels - 1)
    normal = torch.stack(
        [torch.linspace(0.0, float(v), n_tokens) for v in maxima],
        dim=1,
    )
    outlier = torch.full((n_tokens, 1), 0.1)
    outlier[0, 0] = spike
    return torch.cat((normal, outlier), dim=1)


def test_qvla_config_dit_clip_requires_num_steps():
    with pytest.raises(ValueError, match="num_steps>1"):
        QVLAConfig(
            dit=ScopeConfig(
                pipeline=("clip",),
                num_steps=1,
                act_outlier_std_k=3.0,
                act_outlier_selective_channels=True,
                act_outlier_channel_select="mad",
                act_outlier_fit_tokens="all",
            )
        )


def test_qvla_config_dit_clip_accepts_all_channel_mean_std():
    cfg = QVLAConfig(
        dit=ScopeConfig(
            pipeline=("clip",),
            num_steps=10,
            act_outlier_std_k=3.0,
            act_outlier_fit_tokens="all",
        )
    )
    assert cfg.dit.clip_enabled
    assert cfg.dit.act_outlier_selective_channels is False
    assert cfg.dit.act_outlier_channel_select is None


def test_qvla_config_dit_clip_rejects_kappa_and_non_dit_fit_tokens():
    with pytest.raises(ValueError, match="act_outlier_kappa"):
        QVLAConfig(
            dit=ScopeConfig(
                pipeline=("clip",),
                num_steps=10,
                act_outlier_kappa=2.0,
                act_outlier_fit_tokens="all",
            )
        )
    with pytest.raises(ValueError, match="act_outlier_fit_tokens"):
        QVLAConfig(
            dit=ScopeConfig(
                pipeline=("clip",),
                num_steps=10,
                act_outlier_std_k=3.0,
                act_outlier_selective_channels=True,
                act_outlier_channel_select="mad",
                act_outlier_fit_tokens="image_lang_pad",
            )
        )


def test_std_k_down_up_require_std_k_and_dit_steps():
    with pytest.raises(ValueError, match="act_outlier_std_k_down/up require act_outlier_std_k>0"):
        ScopeConfig(
            pipeline=("clip",),
            num_steps=4,
            act_outlier_kappa=2.0,
            act_outlier_std_k_down=0.5,
        )
    with pytest.raises(ValueError, match="act_outlier_std_k_down/up require num_steps>1"):
        ScopeConfig(
            pipeline=("clip",),
            act_outlier_std_k=3.0,
            act_outlier_std_k_up=0.5,
        )
    with pytest.raises(ValueError, match="std_k - act_outlier_std_k_down must be > 0"):
        ScopeConfig(
            pipeline=("clip",),
            num_steps=4,
            act_outlier_std_k=3.0,
            act_outlier_std_k_down=3.0,
            act_outlier_selective_channels=True,
            act_outlier_channel_select="mad",
            act_outlier_fit_tokens="all",
        )
    with pytest.raises(ValueError, match="DiT-only"):
        QVLAConfig(
            llm=ScopeConfig(
                pipeline=("clip",),
                num_steps=4,
                act_outlier_std_k=3.0,
                act_outlier_std_k_down=0.5,
                act_outlier_fit_tokens="image_lang_pad",
            )
        )


def test_qvla_config_dit_clip_accepts_selective_all_tokens():
    cfg = QVLAConfig(
        dit=ScopeConfig(
            pipeline=("clip",),
            num_steps=10,
            act_outlier_std_k=3.0,
            act_outlier_selective_channels=True,
            act_outlier_channel_select="mad",
            act_outlier_fit_tokens="all",
        )
    )
    assert cfg.dit.clip_enabled
    assert cfg.dit.num_steps == 10
    assert cfg.dit.act_outlier_per_sample_max is False


def test_qvla_config_dit_clip_accepts_per_sample_max_reduce():
    cfg = QVLAConfig(
        dit=ScopeConfig(
            pipeline=("clip",),
            num_steps=10,
            act_outlier_std_k=3.0,
            act_outlier_selective_channels=True,
            act_outlier_channel_select="mad",
            act_outlier_fit_tokens="all",
            act_outlier_per_sample_max=True,
        )
    )
    assert cfg.dit.act_outlier_per_sample_max is True


def test_qvla_config_llm_per_sample_max_is_not_implemented():
    with pytest.raises(NotImplementedError, match="not implemented"):
        QVLAConfig(
            llm=ScopeConfig(
                pipeline=("clip",),
                act_outlier_std_k=3.0,
                act_outlier_fit_tokens="image_lang_pad",
                act_outlier_per_sample_max=True,
            )
        )


def test_qvla_config_dit_clip_accepts_skip_first():
    cfg = QVLAConfig(
        model_kind="groot_n17",
        dit=ScopeConfig(
            pipeline=("clip",),
            num_steps=4,
            act_outlier_std_k=3.0,
            act_outlier_selective_channels=True,
            act_outlier_channel_select="mad",
            act_outlier_fit_tokens="skip_first",
        )
    )
    assert cfg.dit.act_outlier_fit_tokens == "skip_first"


def test_qvla_config_pi05_rejects_skip_first():
    with pytest.raises(ValueError, match="GR00T-only"):
        QVLAConfig(
            model_kind="pi05",
            dit=ScopeConfig(
                pipeline=("clip",),
                num_steps=10,
                act_outlier_std_k=3.0,
                act_outlier_selective_channels=True,
                act_outlier_channel_select="mad",
                act_outlier_fit_tokens="skip_first",
            )
        )


def test_per_step_all_channel_clip_is_independent():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=False)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    x0 = _selective_tokens(32, 7, spike=40.0)
    x1 = _selective_tokens(32, 7, spike=200.0)
    stats.update(x0, step=0)
    stats.update(x1, step=1)
    table = stats.act_channel_inner_amax()
    assert table.shape == (2, 7)
    expected0 = channel_outlier_mean_std_amax(x0.abs(), std_k=3.0)
    expected1 = channel_outlier_mean_std_amax(x1.abs(), std_k=3.0)
    torch.testing.assert_close(table[0], expected0)
    torch.testing.assert_close(table[1], expected1)
    selective0 = selective_channel_outlier_mean_std_amax(x0.abs(), std_k=3.0)
    assert not torch.equal(table[0], selective0)


def test_per_step_selective_clip_is_independent():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    x0 = _selective_tokens(32, 7, spike=40.0)
    x1 = _selective_tokens(32, 7, spike=200.0)
    stats.update(x0, step=0)
    stats.update(x1, step=1)
    table = stats.act_channel_inner_amax()
    assert table.shape == (2, 7)
    expected0 = selective_channel_outlier_mean_std_amax(
        x0.abs(), std_k=3.0
    )
    expected1 = selective_channel_outlier_mean_std_amax(
        x1.abs(), std_k=3.0
    )
    torch.testing.assert_close(table[0], expected0)
    torch.testing.assert_close(table[1], expected1)
    assert not torch.equal(table[0], table[1])
    pooled = selective_channel_outlier_mean_std_amax(
        torch.cat((x0, x1), dim=0).abs(), std_k=3.0
    )
    assert not torch.equal(table[0], pooled)
    assert not torch.equal(table[1], pooled)


def test_per_step_all_channel_clip_max_across_samples():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_selective_channels=False,
        outlier_per_sample_max=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    a0 = _selective_tokens(32, 7, spike=40.0)
    a1 = _selective_tokens(32, 7, spike=200.0)
    b0 = _selective_tokens(32, 7, spike=80.0)
    stats.update(a0, step=0)
    stats.update(a1, step=0)
    stats.update(b0, step=1)
    table = stats.act_channel_inner_amax()
    expected0 = torch.maximum(
        channel_outlier_mean_std_amax(a0.abs(), std_k=3.0),
        channel_outlier_mean_std_amax(a1.abs(), std_k=3.0),
    )
    expected1 = channel_outlier_mean_std_amax(b0.abs(), std_k=3.0)
    torch.testing.assert_close(table[0], expected0)
    torch.testing.assert_close(table[1], expected1)


def test_per_step_clip_max_across_samples():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_selective_channels=True,
        outlier_per_sample_max=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    a0 = _selective_tokens(32, 7, spike=40.0)
    a1 = _selective_tokens(32, 7, spike=200.0)
    b0 = _selective_tokens(32, 7, spike=80.0)
    stats.update(a0, step=0)
    stats.update(a1, step=0)
    stats.update(b0, step=1)
    table = stats.act_channel_inner_amax()
    expected0 = torch.maximum(
        selective_channel_outlier_mean_std_amax(a0.abs(), std_k=3.0),
        selective_channel_outlier_mean_std_amax(a1.abs(), std_k=3.0),
    )
    expected1 = selective_channel_outlier_mean_std_amax(b0.abs(), std_k=3.0)
    torch.testing.assert_close(table[0], expected0)
    torch.testing.assert_close(table[1], expected1)
    pooled0 = selective_channel_outlier_mean_std_amax(
        torch.cat((a0, a1), dim=0).abs(), std_k=3.0
    )
    assert not torch.equal(table[0], pooled0)


def test_per_step_clip_pool_across_samples():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    a0 = _selective_tokens(32, 7, spike=40.0)
    a1 = _selective_tokens(32, 7, spike=200.0)
    b0 = _selective_tokens(32, 7, spike=80.0)
    stats.update(a0, step=0)
    stats.update(a1, step=0)
    stats.update(b0, step=1)
    table = stats.act_channel_inner_amax()
    pooled0 = selective_channel_outlier_mean_std_amax(
        torch.cat((a0, a1), dim=0).abs(), std_k=3.0
    )
    torch.testing.assert_close(table[0], pooled0)
    torch.testing.assert_close(
        table[1],
        selective_channel_outlier_mean_std_amax(b0.abs(), std_k=3.0),
    )
    per_max = torch.maximum(
        selective_channel_outlier_mean_std_amax(a0.abs(), std_k=3.0),
        selective_channel_outlier_mean_std_amax(a1.abs(), std_k=3.0),
    )
    assert not torch.equal(table[0], per_max)


def test_llm_selective_clip_still_pools_across_forwards():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=1, device="cpu", amax_plan=plan)
    x0 = _selective_tokens(32, 7, spike=40.0)
    x1 = _selective_tokens(32, 7, spike=200.0)
    stats.update(x0, step=None)
    stats.update(x1, step=None)
    got = stats.act_channel_inner_amax()
    pooled = selective_channel_outlier_mean_std_amax(
        torch.cat((x0, x1), dim=0).abs(), std_k=3.0
    )
    torch.testing.assert_close(got, pooled)


def test_scheduled_outlier_std_k_endpoints():
    assert scheduled_outlier_std_k(2.5, 3.5, step=0, num_steps=5) == 2.5
    assert scheduled_outlier_std_k(2.5, 3.5, step=4, num_steps=5) == 3.5
    mid = scheduled_outlier_std_k(2.5, 3.5, step=2, num_steps=5)
    assert mid == pytest.approx(3.0)
    assert std_k_schedule_bounds(3.0, 0.5, 0.5) == (2.5, 3.5)
    assert std_k_schedule_bounds(3.0, 0.0, 0.0) == (3.0, 3.0)
    with pytest.raises(ValueError, match="num_steps>=2"):
        scheduled_outlier_std_k(2.5, 3.5, step=0, num_steps=1)
    with pytest.raises(ValueError, match="k_end"):
        scheduled_outlier_std_k(2.5, 0.0, step=0, num_steps=4)
    with pytest.raises(ValueError, match="std_k - down must be > 0"):
        std_k_schedule_bounds(3.0, 3.0, 0.5)


def test_per_step_std_k_down_up_around_3():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_std_k_down=0.5,
        outlier_std_k_up=0.5,
        outlier_selective_channels=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=3, device="cpu", amax_plan=plan)
    xs = [
        _selective_tokens(32, 7, spike=40.0),
        _selective_tokens(32, 7, spike=80.0),
        _selective_tokens(32, 7, spike=160.0),
    ]
    for t, x in enumerate(xs):
        stats.update(x, step=t)
    table = stats.act_channel_inner_amax()
    ks = (2.5, 3.0, 3.5)
    for t, (x, k) in enumerate(zip(xs, ks)):
        expected = selective_channel_outlier_mean_std_amax(
            x.abs(), std_k=k
        )
        torch.testing.assert_close(table[t], expected)
    unchanged = [
        selective_channel_outlier_mean_std_amax(
            x.abs(), std_k=2.5
        )
        for x in xs
    ]
    assert not torch.equal(table[2], unchanged[2])


def test_per_step_clip_rejects_missing_step():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    stats.update(_selective_tokens(16, 7, spike=50.0), step=0)
    with pytest.raises(RuntimeError, match="every denoise step or prefix-only"):
        stats.act_channel_inner_amax()


def test_per_step_clip_rejects_mixed_prefix_and_steps():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    x = _selective_tokens(16, 7, spike=50.0)
    stats.update(x, step=None)
    with pytest.raises(RuntimeError, match="mixed prefix"):
        stats.update(x, step=0)

    stats_rev = LayerStats(in_features=7)
    stats_rev.init(7, num_steps=2, device="cpu", amax_plan=plan)
    stats_rev.update(x, step=0)
    with pytest.raises(RuntimeError, match="mixed prefix"):
        stats_rev.update(x, step=None)


def test_prefix_only_clip_is_1d():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=4, device="cpu", amax_plan=plan)
    x = _selective_tokens(16, 7, spike=80.0)
    stats.update(x, step=None)
    clip = stats.act_channel_inner_amax()
    assert clip.ndim == 1
    assert clip.shape == (7,)
    expected = selective_channel_outlier_mean_std_amax(
        x.abs(), std_k=3.0
    )
    torch.testing.assert_close(clip, expected)


def test_prefix_only_clip_ignores_std_k_down_up():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_std_k_down=0.5,
        outlier_std_k_up=0.5,
        outlier_selective_channels=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=4, device="cpu", amax_plan=plan)
    x = _selective_tokens(16, 7, spike=80.0)
    stats.update(x, step=None)
    clip = stats.act_channel_inner_amax()
    expected = selective_channel_outlier_mean_std_amax(
        x.abs(), std_k=3.0
    )
    torch.testing.assert_close(clip, expected)


def test_per_step_skip_first_floors_by_token0():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_selective_channels=True,
        outlier_skip_first_token=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    x0 = _selective_tokens(16, 7, spike=40.0)
    state0 = torch.zeros(7)
    state0[3] = 400.0
    x0 = torch.cat((state0.unsqueeze(0), x0), dim=0)
    x1 = _selective_tokens(16, 7, spike=90.0)
    state1 = torch.zeros(7)
    state1[3] = 250.0
    x1 = torch.cat((state1.unsqueeze(0), x1), dim=0)
    stats.update(x0, step=0)
    stats.update(x1, step=1)
    table = stats.act_channel_inner_amax()

    def expected(x: torch.Tensor) -> torch.Tensor:
        abs16 = x.abs()
        a = selective_channel_outlier_mean_std_amax(abs16[1:], std_k=3.0)
        return torch.maximum(a, abs16[0].to(torch.float32))

    torch.testing.assert_close(table[0], expected(x0))
    torch.testing.assert_close(table[1], expected(x1))
    included = selective_channel_outlier_mean_std_amax(
        x0.abs(), std_k=3.0
    )
    assert not torch.equal(table[0], included)


def test_per_step_skip_first_max_across_samples():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_selective_channels=True,
        outlier_skip_first_token=True,
        outlier_per_sample_max=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)

    def with_state(spike: float, state_val: float) -> torch.Tensor:
        x = _selective_tokens(16, 7, spike=spike)
        state = torch.zeros(7)
        state[3] = state_val
        return torch.cat((state.unsqueeze(0), x), dim=0)

    s0a = with_state(40.0, 400.0)
    s0b = with_state(200.0, 10.0)
    s1 = with_state(90.0, 250.0)
    stats.update(s0a, step=0)
    stats.update(s0b, step=0)
    stats.update(s1, step=1)
    table = stats.act_channel_inner_amax()

    def expected(x: torch.Tensor) -> torch.Tensor:
        abs16 = x.abs()
        a = selective_channel_outlier_mean_std_amax(abs16[1:], std_k=3.0)
        return torch.maximum(a, abs16[0].to(torch.float32))

    torch.testing.assert_close(
        table[0], torch.maximum(expected(s0a), expected(s0b))
    )
    torch.testing.assert_close(table[1], expected(s1))


def test_prefix_skip_first_still_uses_all_tokens():
    plan = _adaptive_plan(
        outlier_std_k=3.0,
        outlier_selective_channels=True,
        outlier_skip_first_token=True,
    )
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=4, device="cpu", amax_plan=plan)
    x = _selective_tokens(16, 7, spike=80.0)
    stats.update(x, step=None)
    clip = stats.act_channel_inner_amax()
    expected = selective_channel_outlier_mean_std_amax(
        x.abs(), std_k=3.0
    )
    torch.testing.assert_close(clip, expected)


def test_llm_num_steps_1_clip_stays_1d():
    plan = _adaptive_plan(outlier_std_k=3.0)
    stats = LayerStats(in_features=4)
    stats.init(4, num_steps=1, device="cpu", amax_plan=plan)
    x = torch.randn(20, 4)
    x[0, 0] = 50.0
    stats.update(x, step=0)
    clip = stats.act_channel_inner_amax()
    assert clip.shape == (4,)


def test_pipeline_build_stores_per_step_table():
    plan = _adaptive_plan(outlier_std_k=3.0, outlier_selective_channels=True)
    stats = LayerStats(in_features=7)
    stats.init(7, num_steps=2, device="cpu", amax_plan=plan)
    stats.update(_selective_tokens(16, 7, spike=40.0), step=0)
    stats.update(_selective_tokens(16, 7, spike=90.0), step=1)
    build = PipelineBuild(
        d=7,
        block_size=1,
        weight=torch.randn(3, 7),
        pipeline=("clip",),
        perm_score="weight",
        svd_source="weight",
        clip_std_k=3.0,
        clip_selective_channels=True,
    )
    build.fit_step(0, stats=stats)
    assert build.act_clip is not None
    assert build.act_clip.shape == (2, 7)


def test_transform_apply_indexes_per_step_clip():
    table = torch.tensor([[0.1, 0.1], [2.0, 2.0]])
    rot = Transform(
        mode="clip",
        block_size=2,
        d=2,
        act_clip=table,
        pipeline=("clip",),
    )
    x = torch.tensor([[10.0, -10.0]])
    out0 = rot.apply(x, step=0)
    out1 = rot.apply(x, step=1)
    assert torch.allclose(out0, torch.tensor([[0.1, -0.1]]))
    assert torch.allclose(out1, torch.tensor([[2.0, -2.0]]))
    with pytest.raises(RuntimeError, match="requires the current denoise step"):
        rot.apply(x)


def test_assert_dit_clip_requires_a_2d_table():
    with pytest.raises(RuntimeError, match="prefix-only"):
        assert_dit_clip_has_per_step_table(
            {"kv": torch.ones(8), "kv2": torch.ones(8)}
        )
    assert_dit_clip_has_per_step_table(
        {"kv": torch.ones(8), "ff": torch.ones(4, 8)}
    )


def _clip_layer_pack(act_clip: torch.Tensor, *, k: int = 8, n: int = 4) -> LayerPack:
    w = torch.randn(n, k) * 0.1
    qw = no_quantize(w.to(torch.bfloat16))
    rot = Transform(
        mode="clip",
        block_size=k,
        d=k,
        act_clip=act_clip,
        pipeline=("clip",),
    )
    return LayerPack(
        name="dit.layer",
        scope="dit",
        in_features=k,
        out_features=n,
        bias_present=False,
        qweight=qw.qweight,
        weight_scale=qw.weight_scale,
        group_size=qw.group_size,
        weight_bits=qw.weight_bits,
        rotation=rot,
        act_bits=16,
        act_scale_mode="dynamic",
        act_scale_table=None,
        bias=None,
        residual=None,
        extras={"fp_weight": w.to(torch.bfloat16)},
    )


def test_quant_linear_per_step_clip_indexes_rows():
    k, n = 8, 4
    table = torch.stack(
        (torch.full((k,), 0.25), torch.full((k,), 1.5)),
        dim=0,
    )
    pack = _clip_layer_pack(table, k=k, n=n)
    w = pack.extras["fp_weight"].float()
    layer = QuantLinear(
        pack,
        return_tuple=False,
        skip_bias_add=False,
        output_dtype=torch.float32,
        device="cpu",
    )
    x = torch.randn(3, k) * 8.0
    y0 = layer(x)
    y1 = layer(x)
    ref0 = x.clamp(min=-0.25, max=0.25) @ w.T
    ref1 = x.clamp(min=-1.5, max=1.5) @ w.T
    assert torch.allclose(y0, ref0, rtol=5e-2, atol=5e-2)
    assert torch.allclose(y1, ref1, rtol=5e-2, atol=5e-2)
    assert not torch.allclose(y0, y1, rtol=1e-3, atol=1e-3)


def test_pack_save_load_preserves_per_step_act_clip(tmp_path):
    from qvla.core.pack import Pack

    cfg = QVLAConfig(
        dit=ScopeConfig(
            pipeline=("clip",),
            num_steps=4,
            act_outlier_std_k=3.0,
            act_outlier_selective_channels=True,
            act_outlier_channel_select="mad",
            act_outlier_fit_tokens="all",
        )
    )
    table = torch.rand(4, 32) + 0.5
    pack_layer = _clip_layer_pack(table, k=32, n=16)
    path = tmp_path / "dit_clip.pt"
    Pack(config=cfg, layers={"dit.layer": pack_layer}).save(path)
    loaded = Pack.load(path).layers["dit.layer"]
    assert loaded.rotation.act_clip is not None
    assert loaded.rotation.act_clip.shape == (4, 32)
    assert torch.allclose(loaded.rotation.act_clip, table.to(torch.float32))


def test_output_budget_refuses_mean_std_without_tail_pass():
    stats = LayerStats(in_features=4)
    stats.init(
        4,
        2,
        "cpu",
        amax_plan=_adaptive_plan(outlier_std_k=3.0, outlier_output_budget=1e-3),
    )
    with pytest.raises(RuntimeError, match="tail pass"):
        stats.act_channel_inner_amax()


def test_output_budget_tail_matches_output_energy_selector():
    channels = 4
    steps = 2
    energy = torch.tensor([1.0, 10.0, 1.0, 100.0])
    stats = LayerStats(in_features=channels)
    stats.init(
        channels,
        steps,
        "cpu",
        amax_plan=_adaptive_plan(outlier_std_k=3.0, outlier_output_budget=1e-3),
    )
    stats._weight_col_energy = energy
    batches = []
    for step in range(steps):
        x = torch.rand(32, channels) + 0.1
        x[0, step] = 30.0
        batches.append(x)
        stats.update(x, step=step)
    stats.arm_output_budget_tail()
    for step, x in enumerate(batches):
        stats.update(x, step=step)
    stats.apply_output_budget()
    table = stats.act_channel_inner_amax()

    expected = []
    for x in batches:
        mean = x.mean(dim=0)
        m2 = (x - mean).square().sum(dim=0)
        n = x.shape[0]
        amax = x.amax(dim=0)
        candidate = torch.minimum(amax, mean + 3.0 * (m2 / n).clamp_min(0).sqrt())
        tail_mse = (x - candidate).clamp_min(0).square().sum(dim=0) / n
        ex2 = (m2 / n).clamp_min(0) + mean.square()
        expected.append(
            select_clip_by_output_energy(
                amax,
                candidate,
                energy * ex2,
                energy * tail_mse,
                relative_budget=1e-3,
            )
        )
    assert torch.allclose(table, torch.stack(expected))


def _run_budget(stats: LayerStats, batches: list[torch.Tensor]) -> torch.Tensor:
    for step, x in enumerate(batches):
        stats.update(x, step=step)
    stats.arm_output_budget_tail()
    for step, x in enumerate(batches):
        stats.update(x, step=step)
    stats.apply_output_budget()
    return stats.act_channel_inner_amax()


def _budget_batches(channels: int, steps: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    batches = []
    for step in range(steps):
        x = torch.rand(32, channels, generator=generator) + 0.1
        x[0, step] = 30.0
        batches.append(x)
    return batches


def test_action_sensitivity_replaces_weight_energy():
    channels = 2
    steps = 2
    weight = torch.tensor([1.0, 100.0])
    sens = torch.tensor([[100.0, 1.0], [100.0, 1.0]])
    x = torch.ones(16, channels)
    x[0] = 40.0
    batches = [x, x.clone()]
    stats = LayerStats(in_features=channels)
    stats.init(
        channels,
        steps,
        "cpu",
        amax_plan=_adaptive_plan(
            outlier_std_k=3.0,
            outlier_output_budget=1e-3,
            outlier_action_sensitivity=True,
        ),
    )
    stats._weight_col_energy = weight
    stats._action_sensitivity_by_step = sens
    table = _run_budget(stats, batches)

    mean = x.mean(dim=0)
    m2 = (x - mean).square().sum(dim=0)
    n = x.shape[0]
    amax = x.amax(dim=0)
    candidate = torch.minimum(amax, mean + 3.0 * (m2 / n).clamp_min(0).sqrt())
    tail_mse = (x - candidate).clamp_min(0).square().sum(dim=0) / n
    ex2 = (m2 / n).clamp_min(0) + mean.square()
    expected = select_clip_by_output_energy(
        amax,
        candidate,
        sens[0] * ex2,
        sens[0] * tail_mse,
        relative_budget=1e-3,
    )
    weight_only = select_clip_by_output_energy(
        amax,
        candidate,
        weight * ex2,
        weight * tail_mse,
        relative_budget=1e-3,
    )
    assert torch.allclose(table, expected.expand(steps, -1))
    assert not torch.allclose(expected, weight_only)


def test_output_budget_ignores_action_sensitivity_when_flag_is_off():
    channels = 4
    steps = 2
    weight = torch.tensor([1.0, 10.0, 1.0, 100.0])
    batches = _budget_batches(channels, steps)
    stats = LayerStats(in_features=channels)
    stats.init(
        channels,
        steps,
        "cpu",
        amax_plan=_adaptive_plan(outlier_std_k=3.0, outlier_output_budget=1e-3),
    )
    stats._weight_col_energy = weight
    stats._action_sensitivity_by_step = torch.ones(steps, channels)
    table = _run_budget(stats, batches)
    plain = LayerStats(in_features=channels)
    plain.init(
        channels,
        steps,
        "cpu",
        amax_plan=_adaptive_plan(outlier_std_k=3.0, outlier_output_budget=1e-3),
    )
    plain._weight_col_energy = weight
    assert torch.equal(table, _run_budget(plain, batches))


def test_action_sensitivity_refuses_a_zero_step():
    stats = LayerStats(in_features=2)
    stats.init(
        2,
        2,
        "cpu",
        amax_plan=_adaptive_plan(
            outlier_std_k=3.0,
            outlier_output_budget=1e-3,
            outlier_action_sensitivity=True,
        ),
    )
    stats._action_sensitivity_by_step = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    stats.update(torch.rand(8, 2) + 0.2, step=0)
    stats.update(torch.rand(8, 2) + 0.2, step=1)
    with pytest.raises(RuntimeError, match="all zero"):
        stats.arm_output_budget_tail()


def test_action_sensitivity_requires_output_budget():
    with pytest.raises(ValueError, match="act_outlier_output_budget>0"):
        ScopeConfig(
            pipeline=("clip",),
            act_outlier_std_k=3.0,
            act_outlier_fit_tokens="all",
            act_outlier_action_sensitivity=True,
        )


def test_input_grad_per_step_rejects_a_missing_step():
    from qvla.build.fisher.driver import _input_grad_per_step
    from qvla.build.fisher.result import LayerFisherResult

    result = LayerFisherResult(name="dit.qkv", scope="dit", in_features=2)
    result._step_accum[0] = torch.ones(2)
    result._n_samples = 1
    with pytest.raises(RuntimeError, match="steps"):
        _input_grad_per_step({"dit.qkv": result}, num_steps=2)


def test_median_amax_ratio_keeps_only_sparse_channels():
    stats = LayerStats(in_features=2)
    stats.init(
        2,
        1,
        "cpu",
        amax_plan=_adaptive_plan(outlier_std_k=3.0, outlier_median_amax_ratio=0.05),
    )
    values = torch.ones(21, 2)
    values[:, 0] = 1
    values[0, 0] = 100
    values[:, 1] = 4
    stats.update(values, step=None)
    stats.arm_median_amax_ratio()
    stats.update(values, step=None)
    stats.finish_median_amax_ratio()
    assert stats._median_ratio_selected.tolist() == [True, False]
    clip = stats.act_channel_inner_amax()
    assert float(clip[1]) == pytest.approx(4.0)
    assert float(clip[0]) < 100.0


def test_median_amax_ratio_refuses_to_fit_without_count_pass():
    stats = LayerStats(in_features=2)
    stats.init(
        2,
        1,
        "cpu",
        amax_plan=_adaptive_plan(outlier_std_k=3.0, outlier_median_amax_ratio=0.05),
    )
    stats.update(torch.rand(8, 2).abs() + 0.2, step=None)
    with pytest.raises(RuntimeError, match="median/amax ratio"):
        stats.act_channel_inner_amax()
