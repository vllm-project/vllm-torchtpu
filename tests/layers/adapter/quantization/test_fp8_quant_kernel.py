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
"""FP8 dense-linear steps quantizing activations in the Pallas row kernel
(TPU_FP8_QUANT_KERNEL_MAX_ROWS)."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.quantization.fp8 import Fp8Config

from vllm_torchtpu.kernels.quantized_matmul import row_quant
from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.adapter.quantization import fp8
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

_K, _N = 256, 128


def _weights(seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((_K, _N)).astype(np.float32)
    scale = np.abs(w).max(axis=0) / 448.0
    w_q = jnp.asarray(w / scale, dtype=jnp.float8_e4m3fn)
    return w_q, jnp.asarray(scale, dtype=jnp.float32)


@pytest.fixture
def kernel_calls(monkeypatch):
    """Runs the row kernel in interpret mode (CPU) and counts its calls."""
    calls = []
    real = row_quant.quantize_rows

    def spy(x, quant_dtype):
        calls.append(x.shape)
        return real(x, quant_dtype, interpret=True)

    monkeypatch.setattr(row_quant, "quantize_rows", spy)
    return calls


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows,max_rows,expect_kernel",
    [(16, 0, False), (16, 16, True), (64, 64, True), (128, 64, False), (24, 64, False)],
)
def test_kernel_follows_threshold_and_matches_xla(
    kernel_calls, rows, max_rows, expect_kernel
):
    rng = np.random.default_rng(rows)
    x = jnp.asarray(rng.standard_normal((rows, _K)) * 3, jnp.bfloat16)
    w_q, w_s = _weights()
    out = _quantized_matmul_jax(x, w_q, w_s, quant_kernel_max_rows=max_rows)
    ref = linear_common.xla_quantized_matmul(x, w_q, w_s)
    assert bool(kernel_calls) is expect_kernel
    np.testing.assert_array_equal(
        np.asarray(out.view(jnp.uint16)), np.asarray(ref.view(jnp.uint16))
    )


@pytest.mark.cpu_test
def test_w8a16_and_int8_steps_skip_the_kernel(kernel_calls):
    w_q, w_s = _weights()
    x = jnp.ones((16, _K), jnp.bfloat16)
    _quantized_matmul_jax(x, w_q, w_s, w8a16_max_rows=16, quant_kernel_max_rows=16)
    w_int8 = jnp.ones((_K, _N), jnp.int8)
    _quantized_matmul_jax(x, w_int8, w_s, quant_kernel_max_rows=16)
    assert not kernel_calls


@pytest.mark.cpu_test
def test_fp8_linear_method_forwards_quant_kernel_max_rows(monkeypatch):
    monkeypatch.setenv("TPU_FP8_QUANT_KERNEL_MAX_ROWS", "64")
    method = VllmFp8LinearMethodTPU(Fp8Config(is_checkpoint_fp8_serialized=True))
    assert method.quant_kernel_max_rows == 64
    seen = {}

    def fake_quantized_matmul(x, w_q, w_s, **kwargs):
        seen.update(kwargs)
        return torch.zeros((x.shape[0], w_q.shape[-1]), dtype=x.dtype)

    monkeypatch.setattr(fp8, "quantized_matmul", fake_quantized_matmul)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.zeros((_K, _N), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.ones((_N,), dtype=torch.float32), requires_grad=False
    )
    method.apply(layer, torch.ones((16, _K), dtype=torch.bfloat16))
    assert seen["quant_kernel_max_rows"] == 64
