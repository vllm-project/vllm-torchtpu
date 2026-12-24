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
"""The v2 down combine's token table holds each visit row's token (a junk row past
the visit's length) at its packed-mid word, and nothing else changes (Pallas TPU
interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2 import loops

pytestmark = pytest.mark.cpu_test

ROUTES = 4096
JUNK = 8192
UNTOUCHED = -1


@pytest.mark.parametrize("rows", [128, 192, 256])
def test_token_rows_hold_each_rows_token_at_its_word(rows):
    rng = np.random.default_rng(rows)
    ids = rng.integers(0, JUNK, ROUTES).astype(np.int32)
    starts = [
        0,
        1,
        127,
        128,
        129,
        1000,
        ROUTES - rows,
        ROUTES - rows + 5,
        ROUTES - 1,
        0,
    ]
    lengths = [rows, 1, rows - 1, 64, 65, 3, rows, rows - 5, 1, 0]
    bases, word = [], 64
    for _ in starts:  # disjoint runs at word offsets 64 apart (both halves of a row)
        bases.append(word)
        word += rows + 64 * int(rng.integers(0, 3))
    words = -(-word // 128) * 128
    tables = jnp.asarray(np.array([starts, lengths, bases], np.int32))

    def kernel(tables_ref, ids_ref, out_ref):
        out_ref[...] = jnp.full(out_ref.shape, UNTOUCHED, jnp.int32)
        for visit in range(len(starts)):
            loops.resolve_token_rows(
                ids_ref,
                tables_ref[0, visit],
                tables_ref[1, visit],
                tables_ref[2, visit],
                rows,
                JUNK,
                out_ref,
            )

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((words // 128 + 1, 128), jnp.int32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        interpret=True,
    )(tables, jnp.asarray(ids.reshape(-1, 128)))
    out = np.asarray(out).reshape(-1)
    expected = np.full_like(out, UNTOUCHED)
    for start, length, base in zip(starts, lengths, bases):
        r = np.arange(rows)
        listed = np.minimum(start + r, ROUTES - 1)
        expected[base : base + rows] = np.where(r < length, ids[listed], JUNK + r)
    np.testing.assert_array_equal(out, expected)
