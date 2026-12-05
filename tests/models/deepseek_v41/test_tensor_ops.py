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
"""CPU checks of the DeepSeek-V4.1 tensor helpers and upstream bindings."""

import math
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41 import upstream_bindings
from vllm_torchtpu.models.deepseek_v41.ops import tensor

CONFIG = {"qk_rope_head_dim": 64, "rope_theta": 10000.0, "compress_rope_theta": 1e6}


def test_rotary_inverse_undoes_rotary_and_keeps_the_nope_part():
    x = torch.randn(1, 5, 2, 128)
    positions = torch.arange(5) * 7
    rotated = tensor.rotary(x, positions, CONFIG, compressed=False)
    assert torch.equal(rotated[..., :64], x[..., :64])
    assert not torch.allclose(rotated[..., 64:], x[..., 64:])
    restored = tensor.rotary(rotated, positions, CONFIG, compressed=False, inverse=True)
    torch.testing.assert_close(restored, x, atol=1e-5, rtol=1e-5)


def test_rotary_at_position_zero_is_the_identity():
    x = torch.randn(1, 1, 128)
    out = tensor.rotary(x, torch.zeros(1), CONFIG, compressed=True)
    torch.testing.assert_close(out, x)


def test_rotary_rejects_an_invalid_dimension():
    with pytest.raises(ValueError, match="rotary dimension"):
        tensor.rotary(torch.randn(1, 1, 32), torch.zeros(1), CONFIG, compressed=False)


def test_fp8_activation_scales_are_powers_of_two_and_round_trip():
    x = torch.randn(3, 64) * 10
    values, scales = tensor.quantize_fp8_activation(x)
    assert values.dtype == torch.float8_e4m3fn and scales.shape == (3, 2)
    assert torch.equal(torch.log2(scales), torch.log2(scales).round())
    restored = (values.float().unflatten(-1, (-1, 32)) * scales[..., None]).flatten(-2)
    # Three mantissa bits; the smallest values of a block may be subnormal.
    atol = float(scales.max()) * 2.0**-6
    torch.testing.assert_close(restored, x, atol=atol, rtol=2.0**-4)
    with pytest.raises(ValueError):
        tensor.quantize_fp8_activation(torch.randn(3, 48))


def test_rms_norm_accumulates_in_fp32():
    x = torch.randn(4, 256).bfloat16()
    weight = torch.rand(256).bfloat16()
    expected = x.float() / x.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    out = tensor.rms_norm(x, weight, 1e-6)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, (expected * weight.float()).bfloat16())


def test_compact_rope_caches_share_one_copy_per_table():
    shared = torch.randn(10, 4)
    other = torch.randn(3, 4)
    layers = [
        SimpleNamespace(rotary_emb=SimpleNamespace(cos_sin_cache=table))
        for table in (shared, shared, other)
    ]
    tensor.compact_rope_caches(layers, max_model_len=5)
    assert layers[0]._tpu_rope_cache is layers[1]._tpu_rope_cache
    assert torch.equal(layers[0]._tpu_rope_cache, shared[:5])
    assert layers[2]._tpu_rope_cache is other
    with pytest.raises(ValueError):
        tensor.compact_rope_caches(layers, max_model_len=0)


def test_device_hooks_restore_the_module_attributes():
    module = types.ModuleType("_dsv41_hooked")
    module.op = math.sqrt
    with upstream_bindings.device_hooks(module, op=math.floor):
        assert module.op is math.floor
    assert module.op is math.sqrt
    with pytest.raises(RuntimeError), upstream_bindings.device_hooks(module, op=abs):
        raise RuntimeError
    assert module.op is math.sqrt


def test_bind_device_ops_rebinds_globals_without_touching_the_original():
    def upstream(x):
        return op(x)  # noqa: F821  # resolved in the bound namespace

    bound = upstream_bindings.bind_device_ops(upstream, op=lambda x: x + 1)
    assert bound(1) == 2
    assert bound.__qualname__ == upstream.__qualname__
    assert bound.__module__ in sys.modules
    with pytest.raises(NameError):
        upstream(1)
