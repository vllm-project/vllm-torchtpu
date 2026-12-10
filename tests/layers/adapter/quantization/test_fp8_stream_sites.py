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
"""Routing of FP8 dense linears to fp8_stream (TPU_FP8_STREAM_MATMUL_SITES)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.adapter.quantization import fp8

_K, _N = 256, 128


def _weights():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((_K, _N)).astype(np.float32)
    scale = np.abs(w).max(axis=0) / 448.0
    return jnp.asarray(w / scale, jnp.float8_e4m3fn), jnp.asarray(scale, jnp.float32)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows,stream_max_rows,w8a16_max_rows,expect_stream",
    [
        (16, 0, 0, False),  # default: XLA
        (16, 32, 0, True),
        (32, 32, 0, True),
        (64, 32, 0, False),  # above the kernel's row limit
        (16, 32, 16, False),  # W8A16 takes the call
    ],
)
def test_stream_kernel_follows_row_limit(
    monkeypatch, rows, stream_max_rows, w8a16_max_rows, expect_stream
):
    calls = []

    def fake_stream(x, w_q, w_s):
        calls.append(x.shape)
        return jnp.zeros((x.shape[0], w_q.shape[1]), x.dtype)

    monkeypatch.setattr(linear_common.fp8_stream, "fp8_stream_matmul", fake_stream)
    w_q, w_s = _weights()
    out = _quantized_matmul_jax(
        jnp.ones((rows, _K), jnp.bfloat16),
        w_q,
        w_s,
        w8a16_max_rows=w8a16_max_rows,
        stream_max_rows=stream_max_rows,
    )
    assert out.shape == (rows, _N)
    assert bool(calls) is expect_stream


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "sites,prefix,expected",
    [
        ("", "model.layers.0.mlp.down_proj", False),
        ("mlp.down_proj", "model.layers.0.mlp.down_proj", True),
        ("mlp.gate_up_proj, mlp.down_proj", "model.layers.3.mlp.down_proj", True),
        ("down_proj", "model.layers.0.mlp.xdown_proj", False),
        ("self_attn.o_proj", "model.layers.0.mlp.down_proj", False),
    ],
)
def test_site_selection(monkeypatch, sites, prefix, expected):
    monkeypatch.setenv("TPU_FP8_STREAM_MATMUL_SITES", sites)
    assert fp8._fp8_stream_site_selected(prefix) is expected


@pytest.mark.cpu_test
@pytest.mark.parametrize("rows,expect_fused", [(16, True), (32, True), (64, False)])
def test_gated_mlp_streams_only_decode_rows(monkeypatch, rows, expect_fused):
    calls = []

    def fake_fused(x, w1, s1, w2, s2):
        calls.append(x.shape)
        return jnp.zeros((x.shape[0], w2.shape[1]), x.dtype)

    monkeypatch.setattr(linear_common.fp8_stream, "fp8_stream_gated_mlp", fake_fused)
    inter = 128
    w1 = jnp.ones((_K, 2 * inter), jnp.float8_e4m3fn)
    s1 = jnp.full((2 * inter,), 1e-3, jnp.float32)
    w2 = jnp.ones((inter, _K), jnp.float8_e4m3fn)
    s2 = jnp.full((_K,), 1e-3, jnp.float32)
    out = linear_common._quantized_gated_mlp_jax(
        jnp.ones((rows, _K), jnp.bfloat16), w1, s1, w2, s2
    )
    assert out.shape == (rows, _K)
    assert bool(calls) is expect_fused
