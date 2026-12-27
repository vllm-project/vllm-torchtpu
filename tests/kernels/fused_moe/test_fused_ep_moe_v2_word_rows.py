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
"""The fused EP kernel's word-row staging (`host.lhs_word_rows`,
`host.out_word_rows`) reproduces the bytes of the [rows, lane blocks, 128]
forms it replaces: the token operand read out of staged e4m3 words, and the
bf16 wire rows written as word pairs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2 import host, kernel


@pytest.fixture(autouse=True)
def _require_tpu():
    """At setup, not collection: asking for the backend builds it, which
    tests/conftest.py refuses during collection."""
    if jax.default_backend() != "tpu":
        pytest.skip("the word layouts are Mosaic's")


ROWS = 64


def _operand(hidden, words):
    """[ROWS, hidden] token rows, DMA'd one by one from [ROWS, lane blocks,
    128] e4m3 into the staging and read back as the matrix unit's operand
    (as f32, exact); ``words`` stages them as word rows."""
    blocks = host.row_lane_blocks(hidden)
    word_rows = host.lhs_word_rows(hidden, host.FP8) if words else None

    def body(x_hbm, o_ref, lhs_vm, sem):
        src = x_hbm.bitcast(jnp.uint32) if word_rows else x_hbm
        for r in range(ROWS):
            dst = (
                lhs_vm.at[1, pl.ds(r * word_rows[1], word_rows[0])]
                if word_rows
                else lhs_vm.at[1, r]
            )
            pltpu.make_async_copy(src.at[r], dst, sem).start()
        # One wait for all rows, as the kernel's `lhs_ready_tile` waits.
        rows = (
            lhs_vm.at[1, pl.ds(0, ROWS * word_rows[0])] if word_rows else lhs_vm.at[1]
        )
        pltpu.make_async_copy(rows, rows, sem).wait()
        rows = (
            kernel._rows_from_words(lhs_vm, 1, ROWS, *word_rows, host.FP8)
            if word_rows
            else lhs_vm[1].reshape(ROWS, hidden)
        )
        o_ref[...] = rows.astype(jnp.float32)

    scratch = (
        pltpu.VMEM((2, ROWS * word_rows[1], 128), jnp.uint32)
        if word_rows
        else pltpu.VMEM((2, ROWS, blocks, 128), host.FP8)
    )
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((ROWS, hidden), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        scratch_shapes=[scratch, pltpu.SemaphoreType.DMA],
    )


def _wire(hidden, words):
    """f32 rows [ROWS, hidden] staged as bf16 wire rows and copied out as
    [ROWS, lane blocks, 128]; ``words`` stages them as word pairs."""
    blocks = host.row_lane_blocks(hidden)
    out_words = host.out_word_rows(hidden, host.BF16) if words else None

    def body(acc_ref, o_hbm, out_vm, sem):
        if out_words:
            kernel._store_wire_words(out_vm, 1, acc_ref[...], out_words)
            dst = o_hbm.bitcast(jnp.uint32)
        else:
            out_vm[1] = acc_ref[...].astype(jnp.bfloat16).reshape(ROWS, blocks, 128)
            dst = o_hbm
        copy = pltpu.make_async_copy(out_vm.at[1], dst, sem)
        copy.start()
        copy.wait()

    scratch = (
        pltpu.VMEM((2, ROWS, out_words, 128), jnp.uint32)
        if out_words
        else pltpu.VMEM((2, ROWS, blocks, 128), host.BF16)
    )
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((ROWS, blocks, 128), host.BF16),
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[scratch, pltpu.SemaphoreType.DMA],
    )


@pytest.mark.parametrize("hidden", [2048, 6144])
def test_token_word_rows_match_the_row_form(hidden):
    assert host.lhs_word_rows(hidden, host.FP8) is not None
    rng = np.random.default_rng(hidden)
    blocks = host.row_lane_blocks(hidden)
    x = jnp.asarray(rng.standard_normal((ROWS, blocks, 128)) * 4).astype(host.FP8)
    want = np.asarray(x.astype(jnp.float32)).reshape(ROWS, hidden)
    np.testing.assert_array_equal(np.asarray(_operand(hidden, False)(x)), want)
    np.testing.assert_array_equal(np.asarray(_operand(hidden, True)(x)), want)


@pytest.mark.parametrize("hidden", [2048, 6144])
def test_wire_word_pairs_match_the_row_form(hidden):
    assert host.out_word_rows(hidden, host.BF16) is not None
    rng = np.random.default_rng(hidden + 1)
    acc = jnp.asarray(rng.standard_normal((ROWS, hidden)) * 3, jnp.float32)
    want = np.asarray(acc.astype(jnp.bfloat16)).reshape(ROWS, -1, 128)
    for words in (False, True):
        got = np.asarray(_wire(hidden, words)(acc))
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
