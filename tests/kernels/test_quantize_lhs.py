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
"""Tests for gmm_v2's packed lhs: quantize_lhs_packed and lhs_packed_dtype."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    LHS_QUANT_BLOCK_SIZE,
    PACKED_LHS_SCALE_COLS,
    gmm_v2,
    pack_lhs_scales,
    packed_lhs_supported,
    quantize_lhs_block,
    unpack_lhs_scales,
)
from vllm_torchtpu.kernels.megablox.quantize_lhs import quantize_lhs_packed


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")


@pytest.mark.parametrize("num_blocks", [1, 16, 64])
def test_lhs_scales_round_trip_bitwise(num_blocks):
    """Every non-NaN bf16 bit pattern survives packing (a NaN scale, from a
    NaN in its block, stays NaN, payload aside)."""
    bits = np.arange(0, 1 << 16, 7, dtype=np.uint16)
    exponent_ones = (bits & 0x7F80) == 0x7F80
    bits = bits[~(exponent_ones & ((bits & 0x7F) != 0))]
    bits = bits[: len(bits) // num_blocks * num_blocks].reshape(-1, num_blocks)
    scales = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)
    packed = pack_lhs_scales(scales)
    assert packed.shape == (bits.shape[0], PACKED_LHS_SCALE_COLS)
    assert packed.dtype == jnp.int8
    back = unpack_lhs_scales(packed, num_blocks, jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(back, jnp.uint16)), bits
    )


def test_lhs_scales_layout():
    """Lane b holds block b's low byte, lane num_blocks + b its high byte."""
    scales = jnp.asarray([[1.0, -2.5]], jnp.bfloat16)  # 0x3F80, 0xC020
    packed = np.asarray(pack_lhs_scales(scales)).view(np.uint8)[0]
    assert list(packed[:4]) == [0x80, 0x20, 0x3F, 0xC0]
    assert not packed[4:].any()


def _quantized_rows(x):
    """quantize_lhs_block per block, as gmm_v2's kernel calls it."""
    blocks = [
        quantize_lhs_block(x[:, s : s + LHS_QUANT_BLOCK_SIZE], jnp.float8_e4m3fn)
        for s in range(0, x.shape[1], LHS_QUANT_BLOCK_SIZE)
    ]
    q = jnp.concatenate([b[0] for b in blocks], axis=1)
    return q, jnp.concatenate([b[1] for b in blocks], axis=1)


def _activations(m, k, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k)).astype(np.float32)
    x[:, rng.choice(k, 16, replace=False)] *= 30.0
    x[m // 2] = 0.0  # an all-zero row: zero scales
    return jnp.asarray(x, jnp.bfloat16)


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [16, 64, 144, 256])
def test_quantize_lhs_packed_matches_quantize_lhs_block(m):
    _require_tpu()
    k = 2048
    x = _activations(m, k)
    packed = quantize_lhs_packed(x)
    assert packed.shape == (m, k + PACKED_LHS_SCALE_COLS)
    q, scales = _quantized_rows(x)
    np.testing.assert_array_equal(
        np.asarray(packed[:, :k]).view(np.uint8),
        np.asarray(jax.lax.bitcast_convert_type(q, jnp.uint8)),
    )
    np.testing.assert_array_equal(
        np.asarray(packed[:, k:]), np.asarray(pack_lhs_scales(scales))
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("size_m", [512, 2048])
@pytest.mark.parametrize("size_n", [1408, 1536])
def test_packed_lhs_is_bit_identical_to_in_kernel_quantization(size_m, size_n):
    """The served sequence-parallel shapes (GDN in_proj, attention qkv)."""
    _require_tpu()
    size_k = 8192
    k_rhs, k_scale = jax.random.split(jax.random.key(0))
    lhs = _activations(size_m, size_k)
    rhs = jax.random.uniform(k_rhs, (1, size_k, size_n), jnp.float32, -448, 448)
    rhs = rhs.astype(jnp.float8_e4m3fn)
    rhs_scale = jax.random.uniform(
        k_scale, (1, size_k // 512, 1, size_n), jnp.float32, 1e-5, 1e-4
    )
    kwargs = dict(
        rhs_scale=rhs_scale,
        group_offset=jnp.array([0], dtype=jnp.int32),
        preferred_element_type=jnp.bfloat16,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    group_sizes = jnp.array([size_m], dtype=jnp.int32)
    assert packed_lhs_supported(size_k, size_n)

    reference = gmm_v2(lhs, rhs, group_sizes, **kwargs)
    packed = gmm_v2(
        quantize_lhs_packed(lhs),
        rhs,
        group_sizes,
        lhs_packed_dtype=jnp.bfloat16,
        **kwargs,
    )

    np.testing.assert_array_equal(
        np.asarray(packed).view(np.uint16), np.asarray(reference).view(np.uint16)
    )
