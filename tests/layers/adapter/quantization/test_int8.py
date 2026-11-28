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
    w13, w13_scale, *_ = _moe(layer, monkeypatch, native=True)

    torch.testing.assert_close(w13.transpose(1, 2), w13_ckpt, rtol=0, atol=0)
    torch.testing.assert_close(
        w13_scale.reshape(E, -1, 1), layer.w13_weight_scale.data, rtol=0, atol=0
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
