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
"""GMM block quantization, physical strides and independent packed rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox import packed_lhs
from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as dispatch


def test_block_quantization():
    x = jnp.array([[0, 0, 0], [1, -448, 128], [-2, 0, 0]], jnp.bfloat16)
    dtype = jnp.dtype(jnp.float8_e4m3fn)
    q, scale = packed_lhs.quantize_block(x, dtype, 448.0)
    np.testing.assert_array_equal(scale[:, 0], jnp.array([0, 1, 2 / 448], jnp.bfloat16))
    np.testing.assert_array_equal(
        q.astype(jnp.float32), [[0, 0, 0], [1, -448, 128], [-448, 0, 0]]
    )


@pytest.mark.parametrize("stride", [3072, 3201])
def test_stride_must_cover_payload_and_align(monkeypatch, stride):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(dispatch, "get_sparse_core_info", lambda: info.sparse_core)
    index = jnp.zeros((1,), jnp.int32)
    with pytest.raises(ValueError, match="output_stride"):
        dispatch.ragged_gather_v2(
            jnp.zeros((16, 3200), jnp.bfloat16),
            index,
            index,
            index,
            output_stride=stride,
        )


def _require_v7x():
    if (
        jax.default_backend() != "tpu"
        or pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X
    ):
        pytest.skip("Requires TPU7x")


@pytest.mark.tpu_test
def test_packed_rows_are_independently_addressable():
    _require_v7x()
    rows, width = 128, packed_lhs.HIDDEN
    x = jax.random.normal(jax.random.key(30), (1024, width), jnp.bfloat16)
    x = x.at[0].set(0).at[1, ::512].set(64).at[-1].set(jnp.nan)
    order = (jnp.arange(rows) * 71) % 1023
    words = packed_lhs.pack(x)[order]

    # Re-quantize the independently permuted source with the native GMM
    # arithmetic. Include all blocks so scale and lane swaps are visible.
    def compare(src, payload, out):
        for k in range(0, width, packed_lhs.BLOCK):
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            q, s = packed_lhs.quantize_block(
                src[:, k : k + packed_lhs.BLOCK], dtype, 448.0
            )
            got, scale = packed_lhs.unpack_block(payload[...], k)
            out[:, k : k + packed_lhs.BLOCK] = jnp.where(
                (q.astype(jnp.bfloat16) == got.astype(jnp.bfloat16)) & (s == scale),
                jnp.int32(0),
                jnp.int32(1),
            )

    diff = pl.pallas_call(
        compare, out_shape=jax.ShapeDtypeStruct((rows, width), jnp.int32)
    )(x[order], words)
    np.testing.assert_array_equal(diff, 0)
