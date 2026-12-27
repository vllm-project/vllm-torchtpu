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
"""`msa_attention_lse._compact_cols` gives `_bitonic_sort_cols`'s bits on
ascending columns with `_NO_PAGE` holes (and their key counts),
`_compact_unions_t` (from the rows' transpose) and `_sorted_unions_t` give
the sorted distinct keys of each row (and their counts), and
`_work_list_kernel` with ``keys_t`` gives the rows path's work list, in Pallas
interpret mode: random hole patterns, all holes, no holes, a single key, a key
on the last row, duplicates and `_NO_PAGE` fill, at every power-of-two width
it serves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
)

NO_PAGE = int(msa_attention._NO_PAGE)


def _call(fn, x, shape=None):
    def kernel(x_ref, o_ref):
        o_ref[...] = fn(x_ref[...])

    return np.asarray(
        pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct(shape or x.shape, x.dtype),
            interpret=True,
        )(jnp.asarray(x))
    )


def _compact(x):
    """`_compact_cols`' columns with their key counts as one more row."""

    def fn(v):
        y, counts = msa_attention_lse._compact_cols(v, NO_PAGE)
        return jnp.concatenate([y, jnp.broadcast_to(counts, (8, v.shape[1]))], 0)

    out = _call(fn, x, (x.shape[0] + 8, x.shape[1]))
    np.testing.assert_array_equal(out[-1], (x != NO_PAGE).sum(0))
    return out[: x.shape[0]]


def _holey_columns(rng, n, m):
    """[n, m] ascending columns, a random share of rows `_NO_PAGE`."""
    keys = np.sort(rng.integers(-(2**31), 2**31 - 1, (n, m), dtype=np.int64), axis=0)
    keep = rng.random((n, m)) < rng.random((1, m))
    x = np.where(keep, keys, NO_PAGE)
    x[:, 0] = NO_PAGE  # all holes
    x[:, 1] = keys[:, 1]  # none
    x[:, 2] = NO_PAGE
    x[0, 2] = keys[0, 2]  # one key on top
    x[:, 3] = NO_PAGE
    x[-1, 3] = keys[-1, 3]  # one key at the bottom
    x[:, 4] = np.where(np.arange(n) % 2 == 1, keys[:, 4], NO_PAGE)
    x[:, 5] = np.where(np.arange(n) < n // 2, NO_PAGE, keys[:, 5])
    return x.astype(np.int32)


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("seed", range(4))
def test_compact_matches_sort(n, seed):
    rng = np.random.default_rng(1000 * n + seed)
    x = _holey_columns(rng, n, 256)
    got = _compact(x)
    ref = _call(msa_attention_lse._bitonic_sort_cols, x)
    np.testing.assert_array_equal(got, ref)


def _unions(x):
    out = np.full_like(x, NO_PAGE)
    for r, row in enumerate(x):
        u = np.unique(row[row != NO_PAGE])
        out[r, : len(u)] = u
    return out


@pytest.mark.parametrize(
    "rows,n,pool", [(12, 128, 40), (16, 128, 400), (5, 48, 10), (130, 64, 2**31 - 1)]
)
@pytest.mark.parametrize("compact", [False, True])
def test_sorted_unions(rows, n, pool, compact):
    rng = np.random.default_rng(rows * n)
    x = rng.integers(0, pool, (rows, n)).astype(np.int32)
    x = np.where(rng.random((rows, n)) < rng.random((rows, 1)), x, NO_PAGE)
    x[0] = NO_PAGE
    x[1] = 7
    x[2] = np.arange(n)[::-1]

    want = _unions(x)
    if not compact:
        np.testing.assert_array_equal(_call(msa_attention_lse._sorted_unions_t, x), want)
        return

    def fn(v):
        union, counts = msa_attention_lse._compact_unions_t(v, count_lanes=n)
        return jnp.concatenate([union, counts], 1)

    out = _call(fn, x.T.copy(), (rows, 2 * n))
    np.testing.assert_array_equal(out[:, :n], want)
    np.testing.assert_array_equal(
        out[:, n:], np.broadcast_to((want != NO_PAGE).sum(1, keepdims=True), (rows, n))
    )


@pytest.mark.parametrize("n", [8, 16])
def test_compact_every_hole_pattern(n):
    pattern = np.arange(2**n)[None] >> np.arange(n)[:, None] & 1
    x = np.where(pattern == 1, np.arange(n)[:, None], NO_PAGE).astype(np.int32)
    got = _compact(x)
    np.testing.assert_array_equal(got, np.sort(x, axis=0))


@pytest.mark.parametrize("tiles", [1, 3, 8, 12, 16])
@pytest.mark.parametrize("pages", [msa_dcp._SMALL_BATCH_PAGES_PER_STEP, msa_dcp_fused._G32_PAGES])
@pytest.mark.parametrize("fill", [0.0, 0.6, 1.0])
def test_work_list_keys_t_same_bits(tiles, pages, fill):
    """`_work_list_kernel` from the keys transposed (``keys_t``, the fused
    body's `lean_select`) writes the rows path's work list, bit for bit."""
    block_q, topk = msa_dcp_fused._BLOCK_Q, 16
    n = block_q * topk
    rng = np.random.default_rng(tiles * 100 + pages + int(fill * 10))
    rows = rng.integers(0, 3 * n, (tiles, n)).astype(np.int32)
    rows = np.where(rng.random((tiles, n)) < fill * rng.random((tiles, 1)), rows, -1)
    if tiles > 2:
        rows[1] = -1  # an empty tile
        rows[2] = 5  # one page
    offsets, length = msa_attention_lse._work_offsets(tiles, block_q, topk, pages, tiles)
    tiles_p = -(-tiles // 8) * 8

    def run(transposed):
        def kernel(rows_ref, o_ref):
            keys_t = None
            if transposed:
                x = rows_ref[...]
                if tiles_p > tiles:
                    x = jnp.concatenate([x, jnp.full((tiles_p - tiles, n), -1, jnp.int32)], 0)
                keys_t = jnp.transpose(x)
            msa_attention_lse._work_list_kernel(
                rows_ref, o_ref, block_q=block_q, pages_per_step=pages, tiles_per_step=tiles,
                offsets=offsets, keys_t=keys_t,
            )

        return np.asarray(
            pl.pallas_call(
                kernel, out_shape=jax.ShapeDtypeStruct((1, length), jnp.int32), interpret=True
            )(jnp.asarray(rows))
        )

    np.testing.assert_array_equal(run(True), run(False))
