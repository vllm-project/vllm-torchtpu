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
"""Channel-wise INT8 checkpoints kept in their own format at load (CPU only).

Each test compares the native path with the float32 round trip
(dequantize, then requantize to per-channel INT8) that the same weights took
before. With a full-range checkpoint (every channel reaches +-127) the two
must agree, so the native path changes no layout.
"""

import pytest
import torch

from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.quantization import fp8
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    _get_linear_quant_config,
    _get_moe_quant_config,
    _process_fp8_linear_weights,
    _process_fp8_moe_weights,
)

pytestmark = pytest.mark.cpu_test

E, H = 2, 256
INT8_CHANNEL = ("int8", torch.int8, None, False)


def _int8_channel(*shape, peak=127, seed=0):
    """Random INT8 values whose largest magnitude per row is `peak`, at column 0."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randint(-peak, peak + 1, shape, generator=gen, dtype=torch.int32)
    q[..., 0] = peak
    scale = torch.rand(*shape[:-1], 1, generator=gen) * 0.01 + 1e-3
    return q.to(torch.int8), scale


class _Experts(torch.nn.Module):
    """The attributes `_process_fp8_moe_weights` reads from a routed-experts layer."""

    def __init__(self, inter, *, unpadded=None, peak=127):
        super().__init__()
        w13, s13 = _int8_channel(E, 2 * inter, H, peak=peak, seed=1)
        w2, s2 = _int8_channel(E, H, inter, peak=peak, seed=2)
        self.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(s13, requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(s2, requires_grad=False)
        self.moe_config = type(
            "MoEConfig",
            (),
            {
                "intermediate_size_per_partition": inter,
                "intermediate_size_per_partition_unpadded": unpadded or inter,
            },
        )()


def _moe(layer, monkeypatch, *, native, activation="silu"):
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "int8")
    if not native:
        monkeypatch.setattr(fp8, "_is_runtime_int8_channel", lambda *args: False)
    return _process_fp8_moe_weights(layer, activation=activation)


@pytest.mark.parametrize(
    "inter,unpadded,activation",
    [
        # Gemma 4 26B-A4B: 704 is padded to 768 for the GMM kernel.
        pytest.param(704, None, "silu", id="align-704"),
        pytest.param(256, None, "swigluoai", id="swigluoai"),
        # Rows past the unpadded size hold no checkpoint data and are zeroed.
        pytest.param(768, 704, "silu", id="tp-padded"),
    ],
)
def test_moe_native_matches_round_trip(monkeypatch, inter, unpadded, activation):
    layer = _Experts(inter, unpadded=unpadded)
    native = _moe(layer, monkeypatch, native=True, activation=activation)
    ref = _moe(layer, monkeypatch, native=False, activation=activation)

    assert native[4:] == ref[4:] == ("int8", None)
    for got, want in zip(native[:4], ref[:4]):
        assert got.shape == want.shape and got.dtype == want.dtype
    torch.testing.assert_close(native[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(native[2], ref[2], rtol=0, atol=0)
    torch.testing.assert_close(native[1], ref[1], rtol=1e-6, atol=0)
    torch.testing.assert_close(native[3], ref[3], rtol=1e-6, atol=0)


def test_moe_native_keeps_checkpoint_values(monkeypatch):
    """A channel that peaks below 127 is kept; the round trip rescales it."""
    layer = _Experts(256, peak=100)
    w13_ckpt = layer.w13_weight.data.clone()
    w2_ckpt = layer.w2_weight.data.clone()
    w13, w13_scale, w2, w2_scale, *_ = _moe(layer, monkeypatch, native=True)

    torch.testing.assert_close(w13.transpose(1, 2), w13_ckpt, rtol=0, atol=0)
    torch.testing.assert_close(
        w13_scale.reshape(E, -1, 1), layer.w13_weight_scale.data, rtol=0, atol=0
    )
    torch.testing.assert_close(w2.transpose(1, 2), w2_ckpt, rtol=0, atol=0)
    torch.testing.assert_close(
        w2_scale.reshape(E, -1, 1), layer.w2_weight_scale.data, rtol=0, atol=0
    )
    ref, *_ = _moe(layer, monkeypatch, native=False)
    assert ref.abs().amax().item() == 127
    assert not torch.equal(ref, w13)


class _Linear(torch.nn.Module):
    def __init__(self, peak=127):
        super().__init__()
        w, s = _int8_channel(96, 64, peak=peak, seed=3)
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        self.logical_widths = [32, 64]


def _linear(layer, monkeypatch, *, native):
    if not native:
        monkeypatch.setattr(fp8, "_is_runtime_int8_channel", lambda *args: False)
    return _process_fp8_linear_weights(
        layer,
        block_quant=False,
        weight_block_size=None,
        linear_config=None,
        linear_quant_config=INT8_CHANNEL,
    )


def test_linear_native_matches_round_trip(monkeypatch):
    layer = _Linear()
    w, s, dtype_name, block = _linear(layer, monkeypatch, native=True)
    w_ref, s_ref, *_ = _linear(layer, monkeypatch, native=False)

    assert (dtype_name, block) == ("int8", None)
    assert w.dtype == torch.int8 and s.shape == s_ref.shape == (96,)
    torch.testing.assert_close(w, w_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=1e-6, atol=0)


def test_linear_native_keeps_checkpoint_values(monkeypatch):
    layer = _Linear(peak=100)
    w, s, *_ = _linear(layer, monkeypatch, native=True)
    torch.testing.assert_close(w, layer.weight.data, rtol=0, atol=0)
    torch.testing.assert_close(s, layer.weight_scale.data.squeeze(-1))


def test_default_runtime_dtype_yields_to_env(monkeypatch):
    monkeypatch.delenv("MOE_REQUANTIZE_WEIGHT_DTYPE", raising=False)
    monkeypatch.delenv("REQUANTIZE_WEIGHT_DTYPE", raising=False)
    assert _get_moe_quant_config("test", "int8")[1] == torch.int8
    assert _get_linear_quant_config(None, "int8")[1] == torch.int8
    # Without a default, the env default (FP8) still applies.
    assert _get_moe_quant_config("test")[1] == torch.float8_e4m3fn
    assert _get_linear_quant_config(None)[1] == torch.float8_e4m3fn

    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn")
    monkeypatch.setenv("REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn")
    assert _get_moe_quant_config("test", "int8")[1] == torch.float8_e4m3fn
    assert _get_linear_quant_config(None, "int8")[1] == torch.float8_e4m3fn


def test_int8_checkpoint_requantizes_to_fp8_when_asked(monkeypatch):
    """An explicit FP8 runtime format still takes the round trip."""
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn")
    w13, *_, dtype_name, _ = _process_fp8_moe_weights(
        _Experts(256), activation="silu", default_dtype="int8"
    )
    assert dtype_name == "float8_e4m3fn" and w13.dtype == torch.float8_e4m3fn


# Real layers built through VllmCompressedTensorsConfig, with the requant env
# vars unset: the INT8 classes must allocate int8 checkpoint weights and pick
# the int8 runtime format on their own.


def _w8a8_int8_config(*, fp8=False):
    """A channel-wise W8A8 INT8 scheme, or its FP8 counterpart with `fp8`."""
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        VllmCompressedTensorsConfig,
    )

    qtype = QuantizationType.FLOAT if fp8 else QuantizationType.INT
    weights = QuantizationArgs(
        num_bits=8,
        type=qtype,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    )
    tokens = QuantizationArgs(
        num_bits=8,
        type=qtype,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
    )
    return VllmCompressedTensorsConfig(
        target_scheme_map={"re:.*": {"weights": weights, "input_activations": tokens}},
        ignore=[],
        quant_format="int-quantized",
    )


def _unset_requant_env(monkeypatch):
    monkeypatch.delenv("MOE_REQUANTIZE_WEIGHT_DTYPE", raising=False)
    monkeypatch.delenv("REQUANTIZE_WEIGHT_DTYPE", raising=False)


def _mock_tp1(monkeypatch):
    for target in (
        "vllm.distributed",
        "vllm.distributed.parallel_state",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(
            f"{target}.get_tensor_model_parallel_world_size", lambda: 1, raising=False
        )
        monkeypatch.setattr(
            f"{target}.get_tensor_model_parallel_rank", lambda: 0, raising=False
        )


def _gate_up_linear(quant_config, *, keep_vllm_layout):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    layer = MergedColumnParallelLinear(
        input_size=128,
        output_sizes=[64, 96],
        bias=False,
        quant_config=quant_config,
        params_dtype=torch.bfloat16,
        prefix="model.layers.0.mlp.gate_up_proj",
    )
    if keep_vllm_layout:
        # As GDN in_proj_qkvz and Muse Spark gate_proj set it at construction.
        setattr(layer, KEEP_VLLM_LAYOUT_ATTR, True)
    return layer


@pytest.mark.parametrize("keep_vllm_layout", [False, True])
def test_linear_layer_loads_int8_checkpoint(monkeypatch, keep_vllm_layout):
    from vllm_torchtpu.layers.adapter.quantization.int8 import (
        VllmInt8LinearMethodTPU,
    )

    _unset_requant_env(monkeypatch)
    _mock_tp1(monkeypatch)
    layer = _gate_up_linear(_w8a8_int8_config(), keep_vllm_layout=keep_vllm_layout)
    assert type(layer.quant_method) is VllmInt8LinearMethodTPU
    assert layer.weight.dtype == torch.int8
    assert layer.weight_scale.shape == (160, 1)
    # Fused layers load per-shard channel scales through weight_loader_v2,
    # which vLLM enables by exact class name.
    assert layer.weight.weight_loader == layer.weight_loader_v2

    gate, gate_s = _int8_channel(64, 128, peak=100, seed=4)
    up, up_s = _int8_channel(96, 128, peak=90, seed=5)
    layer.weight.weight_loader(layer.weight, gate, 0)
    layer.weight.weight_loader(layer.weight, up, 1)
    layer.weight_scale.weight_loader(layer.weight_scale, gate_s, 0)
    layer.weight_scale.weight_loader(layer.weight_scale, up_s, 1)

    layer.quant_method.process_weights_after_loading(layer)
    want_w = torch.cat([gate, up])
    if not keep_vllm_layout:
        want_w = want_w.T
    want_s = torch.cat([gate_s, up_s]).squeeze(-1)
    assert layer.weight.dtype == torch.int8
    torch.testing.assert_close(layer.weight.data, want_w, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale.data.float(), want_s, rtol=0, atol=0)

    # Reload paths re-enter the hook on the runtime layout; it must be a no-op.
    layer.quant_method.process_weights_after_loading(layer)
    torch.testing.assert_close(layer.weight.data, want_w, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale.data.float(), want_s, rtol=0, atol=0)


@pytest.mark.parametrize("keep_vllm_layout", [False, True])
def test_fp8_channel_checkpoint_to_int8_runtime_reenters(monkeypatch, keep_vllm_layout):
    """A per-channel FP8 checkpoint requantized to INT8 is also left as is."""
    from vllm_torchtpu.layers.adapter.quantization.int8 import (
        VllmInt8LinearMethodTPU,
    )

    monkeypatch.setenv("REQUANTIZE_WEIGHT_DTYPE", "int8")
    _mock_tp1(monkeypatch)
    layer = _gate_up_linear(
        _w8a8_int8_config(fp8=True), keep_vllm_layout=keep_vllm_layout
    )
    assert not isinstance(layer.quant_method, VllmInt8LinearMethodTPU)
    assert layer.weight.dtype == torch.float8_e4m3fn
    w = torch.randn(layer.weight.shape, generator=torch.Generator().manual_seed(8))
    layer.weight.data.copy_(w.to(torch.float8_e4m3fn))
    layer.weight_scale.data.fill_(0.01)

    layer.quant_method.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.int8 and layer.weight_scale.ndim == 1
    want_w = layer.weight.data.clone()
    want_s = layer.weight_scale.data.clone()

    layer.quant_method.process_weights_after_loading(layer)
    torch.testing.assert_close(layer.weight.data, want_w, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale.data, want_s, rtol=0, atol=0)


class _StopAfterLayout(Exception):
    """Stops process_weights_after_loading before the TPU kernel prebuild."""


def test_moe_layer_loads_int8_checkpoint(monkeypatch, make_fp8_experts):
    from vllm_torchtpu.layers.adapter.quantization.int8 import VllmInt8MoEMethodTPU

    _unset_requant_env(monkeypatch)
    layer = make_fp8_experts(_w8a8_int8_config(), 256, tp_size=1, tp_rank=0)
    assert type(layer.quant_method) is VllmInt8MoEMethodTPU
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.int8

    w13, s13 = _int8_channel(*layer.w13_weight.shape, peak=100, seed=6)
    w2, s2 = _int8_channel(*layer.w2_weight.shape, peak=90, seed=7)
    assert layer.w13_weight_scale.shape == s13.shape
    assert layer.w2_weight_scale.shape == s2.shape
    layer.w13_weight.data.copy_(w13)
    layer.w2_weight.data.copy_(w2)
    layer.w13_weight_scale.data.copy_(s13)
    layer.w2_weight_scale.data.copy_(s2)

    # Run the real hook up to the weight layout; the GMM kernel prebuild that
    # follows needs a TPU.
    out = {}
    real = fp8._process_fp8_moe_weights

    def layout_then_stop(*args, **kwargs):
        out["weights"] = real(*args, **kwargs)
        raise _StopAfterLayout

    monkeypatch.setattr(fp8, "_process_fp8_moe_weights", layout_then_stop)
    with pytest.raises(_StopAfterLayout):
        layer.quant_method.process_weights_after_loading(layer)

    got_w13, got_s13, got_w2, got_s2, dtype_name, block = out["weights"]
    assert (dtype_name, block) == ("int8", None)
    assert got_w13.dtype == got_w2.dtype == torch.int8
    torch.testing.assert_close(got_w13.transpose(1, 2), w13, rtol=0, atol=0)
    torch.testing.assert_close(got_w2.transpose(1, 2), w2, rtol=0, atol=0)
    torch.testing.assert_close(got_s13.reshape(s13.shape), s13, rtol=0, atol=0)
    torch.testing.assert_close(got_s2.reshape(s2.shape), s2, rtol=0, atol=0)
