from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from qvla.config import QVLAConfig
from qvla.core.pack import LayerPack, Pack
from qvla.core.pipeline import identity_transform
from qvla.core.quantize import (
    _fp4_e2m1_dequantize,
    _fp4_e2m1_quantize,
    nvfp4_dequantize,
    nvfp4_quantize_activation,
    rtn_quantize,
)
from qvla.runtime import enable_quantization


def _model_and_pack():
    model = nn.Module()
    model.paligemma_lm = nn.Module()
    block = nn.Module()
    block.qkv_proj = nn.Linear(32, 7, bias=True, dtype=torch.bfloat16)
    model.paligemma_lm.layers = nn.ModuleList([block])
    name = "paligemma_lm.layers.0.qkv_proj"
    linear = block.qkv_proj
    weight = rtn_quantize(linear.weight.detach(), group_size=16, weight_format="nvfp")
    layer = LayerPack(
        name=name,
        scope="llm",
        in_features=32,
        out_features=7,
        bias_present=True,
        qweight=weight.qweight,
        weight_scale=weight.weight_scale,
        weight_scale_2=weight.weight_scale_2,
        weight_format="nvfp",
        weight_bits=4,
        group_size=16,
        rotation=identity_transform(32, 16),
        act_bits=4,
        act_format="nvfp",
        act_scale_granularity="per_block",
        act_scale_mode="dynamic",
        act_scale_table=None,
        bias=linear.bias.detach(),
        residual=None,
    )
    return model, Pack(config=QVLAConfig.pi05_default(), layers={name: layer}), name


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_same_pack_selects_bf16_or_fp32_global_post(tmp_path, device):
    torch.manual_seed(17)
    legacy, pack, name = _model_and_pack()
    post, _, _ = _model_and_pack()
    path = tmp_path / "nvfp4.pt"
    pack.save(path)
    pack = Pack.load(path)
    options = dict(
        device=device, output_dtype=torch.bfloat16, nvfp_activation_num_samples=2
    )
    assert enable_quantization(legacy, pack, **options) == [name]
    assert enable_quantization(
        post, pack, fake_quant_mode="fp32_global_post", **options
    ) == [name]

    generator = torch.Generator().manual_seed(923)
    x = torch.randn(2, 3, 32, generator=generator)
    x[1] *= 20
    x[1, 0, :16] *= 1e-8  # FP8 block scale underflows for this block.
    x = x.to(device=device, dtype=torch.bfloat16)
    layer = pack.layers[name]
    codes = layer.qweight.to(device)
    gw, sw, bias = (
        value.to(device)
        for value in (layer.weight_scale, layer.weight_scale_2, layer.bias)
    )
    weight_local = (
        _fp4_e2m1_dequantize(codes, device=codes.device).reshape(7, 2, 16)
        * sw.unsqueeze(-1)
    ).reshape(7, 32)

    blocks = x.float().reshape(2, 3, 2, 16)
    gx = blocks.abs().amax((1, 2, 3)).clamp_min(1e-12) / (448 * 6)
    block_max = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    block_fp8 = ((block_max / 6) / gx[:, None, None]).clamp(0, 448)
    sx = block_fp8.to(torch.float8_e4m3fn).float()
    assert sx[1, 0, 0] == 0
    sx = sx.clamp_min(1e-12)
    _, q = _fp4_e2m1_quantize(blocks / (gx[:, None, None] * sx).unsqueeze(-1))
    x_local = (q * sx.unsqueeze(-1)).reshape(6, 32)
    expected_post = (
        F.linear(x_local, weight_local).reshape(2, 3, 7) * (gx * gw)[:, None, None]
    ).bfloat16() + bias
    expected_legacy = (
        F.linear(
            nvfp4_quantize_activation(x, num_samples=2).bfloat16(),
            nvfp4_dequantize(codes, gw, sw).bfloat16(),
        )
        + bias
    )

    assert torch.equal(legacy.get_submodule(name)(x), expected_legacy)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        actual_post = post.get_submodule(name)(x)
    assert actual_post.dtype == torch.bfloat16
    assert torch.equal(actual_post, expected_post)
    assert not torch.equal(expected_post, expected_legacy)


def test_fp32_global_post_rejects_static_activation():
    model, pack, name = _model_and_pack()
    original = model.get_submodule(name)
    pack.layers[name] = replace(pack.layers[name], act_scale_mode="static")
    with pytest.raises(ValueError, match="requires dynamic per-block NVFP4 W4A4"):
        enable_quantization(model, pack, fake_quant_mode="fp32_global_post")
    assert model.get_submodule(name) is original
