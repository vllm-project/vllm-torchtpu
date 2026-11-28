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
"""The row gathers' word-stride unflatten writes the bits of the wire's reshape
(Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.megakernel.common import pool_alias
from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test

HIDDEN = 7168


@pytest.mark.parametrize("rows", [4, 12, 16])
def test_store_wire_rows_writes_the_reshapes_bits(rows):
    payload = rows * HIDDEN // 128
    stride = -(-payload // 16) * 16
    slots = 3
    rng = np.random.default_rng(rows)
    words = rng.integers(0, 2**32, (slots, stride // 2, 128), dtype=np.uint32)
    local = jnp.asarray(words).view(jnp.float32)

    def kernel(local_ref, reshaped_ref, stored_ref):
        wires = pool_alias.view(local_ref, (slots, stride, 128), jnp.bfloat16)
        words = pool_alias.view(local_ref, (slots, stride // 2, 128), jnp.uint32)
        for slot in range(slots):
            first = (slots - 1 - slot) * rows
            wire = wires[slot, pl.ds(0, payload)]
            reshaped_ref[first : first + rows, :] = wire.reshape(rows, HIDDEN)
            decode_megakernel._store_wire_rows(words.at[slot], stored_ref, first, rows)

    out = jax.ShapeDtypeStruct((slots * rows, HIDDEN), jnp.bfloat16)
    call = pl.pallas_call(kernel, out_shape=(out, out), interpret=True)
    reshaped, stored = call(local)
    np.testing.assert_array_equal(
        np.asarray(stored).view(np.uint16), np.asarray(reshaped).view(np.uint16)
    )


@pytest.mark.parametrize(
    ("rows", "first", "count"), [(4, 0, 2), (8, 0, 4), (16, 4, 4), (12, 4, 2)]
)
def test_store_wire_pieces_writes_the_reshapes_bits(rows, first, count):
    tiles = HIDDEN // 128
    rng = np.random.default_rng(rows + first)
    values = jnp.asarray(rng.standard_normal((rows, HIDDEN), dtype=np.float32)).astype(
        jnp.bfloat16
    )

    def kernel(rows_ref, reshaped_ref, stored_ref):
        pieces = pl.ds(2 * first * tiles, 2 * count * tiles)
        reshaped_ref[...] = jnp.zeros(reshaped_ref.shape, reshaped_ref.dtype)
        stored_ref[...] = jnp.zeros(stored_ref.shape, stored_ref.dtype)
        reshaped_ref[pieces] = rows_ref[2 * first : 2 * (first + count)].reshape(
            2 * count * tiles, 128
        )
        decode_megakernel._store_wire_pieces(
            rows_ref.bitcast(jnp.uint32),
            first,
            count,
            stored_ref.bitcast(jnp.uint32).at[pl.ds(first * tiles, count * tiles)],
        )

    out = jax.ShapeDtypeStruct((rows * tiles, 128), jnp.bfloat16)
    call = pl.pallas_call(kernel, out_shape=(out, out), interpret=True)
    reshaped, stored = call(values)
    np.testing.assert_array_equal(
        np.asarray(stored).view(np.uint16), np.asarray(reshaped).view(np.uint16)
    )
