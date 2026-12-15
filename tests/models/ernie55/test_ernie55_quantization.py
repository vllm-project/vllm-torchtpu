# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ERNIE 5.5's quant config (``models/ernie55/adapter/quantization.py``): its
registration and the checkpoint-block FP8 / MXFP4 weight layouts (CPU)."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.model_executor.layers.quantization as vllm_quantization
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.platforms import current_platform

from vllm_torchtpu.layers.adapter import quantization as tpu_quantization
from vllm_torchtpu.layers.adapter.quantization import fp8
from vllm_torchtpu.models.ernie55.adapter import quantization
from vllm_torchtpu.models.ernie55.kernels.fp4_kmajor import (
    quantize_to_native_fp4_kmajor_with_scale,
)

_QUANT = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": quantization.ERNIE55_FP8,
    "expert_dtype": "mxfp4",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}


@pytest.fixture
def registry(monkeypatch):
    """The process-wide quant registries, restored after the test."""
    monkeypatch.setattr(tpu_quantization, "_MODEL_QUANT_CONFIGS", {})
    platform_cls = type(current_platform)
    monkeypatch.setattr(
        platform_cls,
        "supported_quantization",
        list(platform_cls.supported_quantization),
    )
    monkeypatch.setattr(
        vllm_quantization,
        "QUANTIZATION_METHODS",
        list(vllm_quantization.QUANTIZATION_METHODS),
    )
    monkeypatch.setattr(
        vllm_quantization,
        "_CUSTOMIZED_METHOD_TO_QUANT_CONFIG",
        dict(vllm_quantization._CUSTOMIZED_METHOD_TO_QUANT_CONFIG),
    )


def test_register_serves_ernie55_fp8_once(registry):
    quantization.register()
    quantization.register()
    cls = quantization.Ernie55Fp8Config
    served = tpu_quantization._MODEL_QUANT_CONFIGS
    assert served == {quantization.ERNIE55_FP8: cls}
    assert vllm_quantization.QUANTIZATION_METHODS.count(quantization.ERNIE55_FP8) == 1
    assert vllm_quantization.get_quantization_config("tpu-ernie55_fp8") is cls
    # Probed first by vLLM's checkpoint detection, it claims nothing.
    for hf_quant in ({**_QUANT, "quant_method": "fp8"}, _QUANT):
        for hf_config in (None, SimpleNamespace(model_type="deepseek_v4")):
            assert cls.override_quantization_method(hf_quant, None, hf_config) is None


def test_mxfp4_experts_get_the_checkpoint_block_method(monkeypatch):
    quant_config = quantization.Ernie55Fp8Config.from_config(_QUANT)
    quant_config._resolved_expert_dtype = "fp4"
    quant_config._resolved_moe_quant_algo = ""
    moe = SimpleNamespace()
    monkeypatch.setattr(quant_config, "get_moe_config", lambda layer: moe)
    method = quant_config.get_quant_method(
        RoutedExperts.__new__(RoutedExperts), "model.layers.1.mlp.experts"
    )
    assert type(method) is quantization.Ernie55Mxfp4MoEMethod
    assert method.moe is moe


def _layer(activation: str, beta=None, linear_beta=None):
    return SimpleNamespace(
        activation=activation,
        moe_config=SimpleNamespace(
            activation_situ_beta=beta,
            activation_situ_linear_beta=linear_beta,
            swiglu_limit=None,
        ),
    )


@pytest.mark.parametrize(
    "layer, expected",
    [
        # gmm_v2 applies situ only with its betas encoded in the name.
        (_layer("situ", 4.0, 25.0), "situ:4.0:25.0"),
        (_layer("situ", 4.0, None), "situ:4.0:none"),
        (_layer("silu"), "silu_and_mul_with_clamp"),
    ],
)
def test_mxfp4_moe_activation_string(layer, expected):
    cls = quantization.Ernie55Mxfp4MoEMethod
    assert cls.__new__(cls)._resolve_tpu_activation(layer) == expected


def test_fixed_scale_fp4_quantization_round_trips_exactly():
    """With power-of-two block scales, fp4-grid weights quantize exactly."""
    rng = np.random.default_rng(0)
    grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6])
    experts, k, n, block = 2, 64, 8, 32
    codes = rng.choice(grid, size=(experts, k, n))
    scale = 2.0 ** rng.integers(-12, 2, size=(experts, k // block, 1, n))
    w = codes * np.repeat(scale[:, :, 0, :], block, axis=1)
    quantized, out_scale = quantize_to_native_fp4_kmajor_with_scale(
        jnp.asarray(w, jnp.float32), jnp.asarray(scale, jnp.float32), block, False
    )
    np.testing.assert_array_equal(np.asarray(out_scale), scale)
    np.testing.assert_array_equal(np.asarray(quantized.astype(jnp.float32)), codes)


def test_checkpoint_kmajor_scales_layout():
    """[E, N, K/b] e8m0 bytes -> [E, K/b, 1, N] f32 (w1 | w3), padded with 1."""
    experts, inter, hidden, block = 2, 4, 64, 32
    w13_scale = (
        torch.arange(
            experts * 2 * inter * (hidden // block), dtype=torch.uint8
        ).reshape(experts, 2 * inter, hidden // block)
        + 100
    )
    w2_scale = (
        torch.arange(experts * hidden * (inter // 2), dtype=torch.uint8).reshape(
            experts, hidden, inter // 2
        )
        % 50
        + 100
    )
    layer = SimpleNamespace(
        w13_weight=torch.zeros(experts, 2 * inter, hidden // 2, dtype=torch.uint8),
        w13_weight_scale=w13_scale,
        w2_weight=torch.zeros(experts, hidden, inter // 2, dtype=torch.uint8),
        w2_weight_scale=w2_scale,
    )
    cls = quantization.Ernie55Mxfp4MoEMethod
    method = cls.__new__(cls)
    assert method._block_sizes(layer) == (block, 2)
    w13, w2 = method._checkpoint_kmajor_scales(layer, hidden, 2 * inter)
    assert w13.shape == (experts, hidden // block, 1, 2 * 2 * inter)
    expected_w1 = 2.0 ** (w13_scale[:, :inter].float() - 127)
    torch.testing.assert_close(w13[:, :, 0, :inter], expected_w1.transpose(1, 2))
    assert (w13[:, :, 0, inter : 2 * inter] == 1).all()  # padded columns
    expected_w3 = 2.0 ** (w13_scale[:, inter:].float() - 127)
    torch.testing.assert_close(
        w13[:, :, 0, 2 * inter : 3 * inter], expected_w3.transpose(1, 2)
    )
    # w2: K = 2 * inter (padded), checkpoint blocks inter // 2 of size 2.
    assert w2.shape == (experts, 2 * inter // 2, 1, hidden)
    expected_w2 = 2.0 ** (w2_scale.float() - 127)
    torch.testing.assert_close(w2[:, : inter // 2, 0], expected_w2.transpose(1, 2))
    assert (w2[:, inter // 2 :] == 1).all()  # padded K blocks


def _fp8_linear(weight, tiles, quant_config):
    return SimpleNamespace(
        weight=SimpleNamespace(data=weight),
        weight_scale_inv=SimpleNamespace(data=tiles, shape=tiles.shape),
        prefix="m.proj",
        quant_method=SimpleNamespace(quant_config=quant_config),
    )


def test_checkpoint_block_fp8_linear_weights_keep_values_and_tile_scales():
    """A merged block-FP8 weight keeps its fp8 values; each output row reads
    its own 128x128 tile scale, laid out for the blockwise matmul."""
    # Shards of 128 and 64 rows (the second a partial tile), K = 2 blocks.
    weight = torch.randn(192, 256).to(torch.float8_e4m3fn)
    tiles = torch.tensor([[2.0**-3, 2.0**-4], [2.0**-5, 2.0**-6]])
    layer = _fp8_linear(weight, tiles, None)
    kept = quantization._checkpoint_block_fp8_linear_weights(layer, (128, 128))
    assert kept is not None
    kept_weight, scale = kept
    assert kept_weight.dtype == torch.float8_e4m3fn
    assert torch.equal(kept_weight.view(torch.uint8), weight.view(torch.uint8))
    assert scale.shape == (1, 2, 1, 192)
    assert torch.equal(scale[0, :, 0, :128], tiles[0][:, None].expand(2, 128))
    assert torch.equal(scale[0, :, 0, 128:], tiles[1][:, None].expand(2, 64))
    # K not split into whole blocks: the caller requantizes.
    narrow = SimpleNamespace(
        **{**vars(layer), "weight": SimpleNamespace(data=weight[:, :64])}
    )
    assert quantization._checkpoint_block_fp8_linear_weights(narrow, (128, 128)) is None


def test_fp8_linear_conversion_keeps_blocks_only_for_ernie55(monkeypatch):
    shared_calls = []

    def shared(layer, **kwargs):
        shared_calls.append(layer)
        return "shared"

    monkeypatch.setattr(quantization, "_shared_process_fp8_linear_weights", shared)
    # Restored after the test.
    monkeypatch.setattr(
        fp8, "_process_fp8_linear_weights", fp8._process_fp8_linear_weights
    )
    quantization.install()
    assert fp8._process_fp8_linear_weights is quantization._process_fp8_linear_weights

    weight = torch.randn(128, 256).to(torch.float8_e4m3fn)
    tiles = torch.tensor([[2.0**-3, 2.0**-4]])
    ernie = quantization.Ernie55Fp8Config.__new__(quantization.Ernie55Fp8Config)
    kwargs = dict(block_quant=True, weight_block_size=(128, 128), linear_config=None)
    weight_out, _, dtype, block = fp8._process_fp8_linear_weights(
        _fp8_linear(weight, tiles, ernie), **kwargs
    )
    assert (dtype, block) == ("float8_e4m3fn", 128)
    assert torch.equal(weight_out.view(torch.uint8), weight.view(torch.uint8))
    assert not shared_calls
    other = _fp8_linear(weight, tiles, SimpleNamespace())
    assert fp8._process_fp8_linear_weights(other, **kwargs) == "shared"
    assert shared_calls == [other]
