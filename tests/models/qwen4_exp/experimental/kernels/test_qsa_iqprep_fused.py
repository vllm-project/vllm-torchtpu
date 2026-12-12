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
"""Fused indexer query prep (VLLM_TPU_QSA_PREFILL_IQPREP_FUSED) is bit-exact with
``qsa.index_rope(qsa.gemma_norm(...))``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental.kernels import qsa
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    qsa_qprep_fused as qpf,
)

HEADS, DIM, EPS = 4, 128, 1e-6


def _inputs(rows, rotary_dim, max_pos=300_000):
    rng = np.random.default_rng(rows + rotary_dim)
    index_qk = jnp.asarray(rng.normal(size=(rows, (HEADS + 1) * DIM)) * 3, jnp.bfloat16)
    niq = jnp.asarray(rng.normal(size=DIM) * 0.3, jnp.bfloat16)
    positions = jnp.asarray(rng.integers(0, max_pos, rows), jnp.int32)
    inv = 1.0 / 1e7 ** (np.arange(0, rotary_dim, 2) / rotary_dim)
    angles = np.arange(max_pos)[:, None] * inv[None]
    trig = np.zeros((max_pos, 128), np.float32)
    trig[:, : rotary_dim // 2] = np.cos(angles)
    trig[:, rotary_dim // 2 : rotary_dim] = np.sin(angles)
    return index_qk, niq, positions, jnp.asarray(trig, jnp.bfloat16)


def _reference(index_qk, niq, positions, trig, rotary_dim):
    x = index_qk[:, :-DIM].reshape(len(index_qk), HEADS, DIM)
    return qsa.index_rope(qsa.gemma_norm(x, niq, EPS), positions, trig, rotary_dim)


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [1024, 6400, 8192])
@pytest.mark.parametrize("rotary_dim", [64, 128, 32])
def test_fused_index_qprep_matches_xla_bits(rows, rotary_dim):
    args = _inputs(rows, rotary_dim)
    expected = jax.jit(_reference, static_argnums=4)(*args, rotary_dim)
    actual = jax.jit(qpf.fused_index_qprep, static_argnums=(4, 5))(
        *args, EPS, rotary_dim
    )
    np.testing.assert_array_equal(_bits(actual), _bits(expected))


def test_index_applies():
    assert qpf.index_applies(6400, HEADS, DIM, 64)
    assert not qpf.index_applies(512, HEADS, DIM, 64)  # below MIN_ROWS
    assert not qpf.index_applies(6400 + 64, HEADS, DIM, 64)  # partial token block
    assert not qpf.index_applies(6400, HEADS, 256, 64)  # head_dim off lanes
    assert not qpf.index_applies(6400, HEADS, DIM, 63)  # odd rotary


def test_fma_bf16_matches_two_sum_rounding():
    rng = np.random.default_rng(3)
    a, b, c = (
        jnp.asarray(rng.normal(size=4096).astype(np.float32))
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
        for _ in range(3)
    )
    expected = qsa._fma(a, b, c).astype(jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(qpf._fma_bf16(a, b, c)), np.asarray(expected)
    )
