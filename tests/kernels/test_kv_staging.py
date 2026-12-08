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
"""The Pallas staging pack/unpack against the pure-JAX programs, bitwise."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import kv_staging as sk
from vllm_torchtpu.offload import raiden_staging as rs

pytestmark = pytest.mark.tpu_test

NUM_BLOCKS = 40
ROWS = 32

GEOMETRIES = [
    # One MiniMax M3 int4 layer (K/V, index keys with a scale row, f32
    # scales) and a drafter fp8 page, as the served P/D staging row holds them.
    ((NUM_BLOCKS, 16, 4, 1024), "uint8"),
    ((NUM_BLOCKS, 17, 4, 128), "uint8"),
    ((NUM_BLOCKS, 8, 128), "float32"),
    ((NUM_BLOCKS, 128, 2, 4, 128), "float8_e4m3fn"),
    # RPA v3 caches `(blocks, block_size, kv_heads_x2 // packing, packing,
    # head_dim)`, bf16 and fp8, and a bf16 array with two rows per block.
    ((NUM_BLOCKS, 64, 4, 2, 128), "bfloat16"),
    ((NUM_BLOCKS, 64, 2, 4, 128), "float8_e4m3fn"),
    ((NUM_BLOCKS * 2, 16, 128), "bfloat16"),
]


def _random(shape, dtype, rng, *, canonical=False):
    """Random bytes; with `canonical`, none that XLA may rewrite on TPU
    (fp8 e4m3fn NaN bytes, f32 NaN/inf patterns), so the pure-JAX programs
    are a bitwise reference."""
    dt = np.dtype(getattr(ml_dtypes, dtype, None) or dtype)
    if canonical and dt == np.float32:
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32))
    raw = rng.integers(0, 256, size=int(np.prod(shape)) * dt.itemsize, dtype=np.uint8)
    if canonical:
        raw[(raw & 0x7F) == 0x7F] = 0x7E
    return jnp.asarray(raw.view(dt).reshape(shape))


def _layout(pools):
    return rs.StagingLayout(
        num_blocks=NUM_BLOCKS,
        rows=ROWS,
        pools=tuple(
            rs.PoolGeometry(shape=p.shape, dtype=str(p.dtype), itemsize=p.itemsize)
            for p in pools
        ),
    )


@pytest.fixture(scope="module")
def setup():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the staging kernels need a TPU")
    rng = np.random.default_rng(0)
    pools = [_random(s, d, rng, canonical=True) for s, d in GEOMETRIES]
    layout = _layout(pools)
    assert sk.supports(layout)
    staging = _random(layout.staging_shape, "int8", rng, canonical=True)
    return layout, pools, staging, rng


def _pairs(rng, num_pairs, first, second):
    a = rng.permutation(first)[:num_pairs].tolist()
    b = rng.permutation(second)[:num_pairs].tolist()
    return (jnp.asarray(x, jnp.int32) for x in rs.pad_pairs(a, b))


@pytest.mark.parametrize("num_pairs", [1, 5, 8, 20, 32])
def test_pack_matches_reference(setup, num_pairs):
    layout, pools, staging, rng = setup
    b, r = _pairs(rng, num_pairs, NUM_BLOCKS, ROWS)
    want = jax.jit(rs.make_pack_fn(layout))(staging, pools, b, r)
    got = jax.jit(lambda *a: sk.pack(*a, layout=layout))(staging, pools, b, r)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("num_pairs", [1, 5, 8, 20, 32])
def test_unpack_matches_reference(setup, num_pairs):
    layout, pools, staging, rng = setup
    # Staging rows of valid pages: the reference reads them as typed values.
    b, r = _pairs(rng, ROWS, NUM_BLOCKS, ROWS)
    staging = jax.jit(rs.make_pack_fn(layout))(staging, pools, b, r)
    r, b = _pairs(rng, num_pairs, ROWS, NUM_BLOCKS)
    want = jax.jit(rs.make_unpack_fn(layout))(pools, staging, r, b)
    got = jax.jit(lambda *a: sk.unpack(*a, layout=layout))(pools, staging, r, b)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint8), np.asarray(w).view(np.uint8)
        )


def test_round_trip_keeps_every_bit(setup):
    """Raw bytes, NaN patterns included, come back exactly."""
    layout, _, staging, rng = setup
    src = [_random(s, d, rng) for s, d in GEOMETRIES]
    dst = [_random(s, d, rng) for s, d in GEOMETRIES]
    src_blocks = [3, 17, 0, 39, 8]
    dst_blocks = [5, 1, 30, 2, 22]
    rows = [7, 0, 31, 12, 4]
    b, r = (jnp.asarray(x, jnp.int32) for x in rs.pad_pairs(src_blocks, rows))
    staging = jax.jit(lambda *a: sk.pack(*a, layout=layout))(staging, src, b, r)
    r, b = (jnp.asarray(x, jnp.int32) for x in rs.pad_pairs(rows, dst_blocks))
    got = jax.jit(lambda *a: sk.unpack(*a, layout=layout))(dst, staging, r, b)
    for g, s_, d in zip(got, src, dst):
        g, s_, d = (np.asarray(x).view(np.uint8) for x in (g, s_, d))
        split = g.shape[0] // NUM_BLOCKS
        for blk in range(NUM_BLOCKS):
            want = s_ if blk in dst_blocks else d
            src_blk = src_blocks[dst_blocks.index(blk)] if blk in dst_blocks else blk
            np.testing.assert_array_equal(
                g[blk * split : (blk + 1) * split],
                want[src_blk * split : (src_blk + 1) * split],
            )


def test_precompile_pattern_unpacks_once(setup):
    """`StagingBuffer.precompile` unpacks every row into block 0 (all rows
    hold block 0's pages); the kernel moves the first pair only."""
    layout, pools, staging, _ = setup
    k = 8
    b, r = (jnp.asarray(x, jnp.int32) for x in rs.pad_pairs([11] * k, list(range(k))))
    staging = jax.jit(lambda *a: sk.pack(*a, layout=layout))(staging, pools, b, r)
    r, b = (jnp.asarray(x, jnp.int32) for x in rs.pad_pairs(list(range(k)), [0] * k))
    got = jax.jit(lambda *a: sk.unpack(*a, layout=layout))(pools, staging, r, b)
    for g, p in zip(got, pools):
        g, p = np.asarray(g).view(np.uint8), np.asarray(p).view(np.uint8)
        split = g.shape[0] // NUM_BLOCKS
        np.testing.assert_array_equal(g[:split], p[11 * split : 12 * split])
        np.testing.assert_array_equal(g[split:], p[split:])


def test_rows_beyond_half_the_vmem_keep_the_xla_programs(setup):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("reads the TPU's VMEM capacity")
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    # One bf16 RPA v3 array whose page alone is an eighth of the VMEM: two
    # buffered pages and two buffered rows are half of it, plus the padding.
    page_rows = capacity // 8 // (4 * 2 * 128 * 2)
    big = rs.StagingLayout(
        num_blocks=2,
        rows=4,
        pools=(
            rs.PoolGeometry(
                shape=(2, page_rows + 8, 4, 2, 128), dtype="bfloat16", itemsize=2
            ),
        ),
    )
    assert big.word_rows[0] is not None
    assert not sk.supports(big)


def test_padded_word_tiles_keep_the_xla_programs(setup):
    """f32 `(3, 128)` pages: 3 word rows pad to a tile in VMEM."""
    odd = rs.StagingLayout(
        num_blocks=4,
        rows=4,
        pools=(rs.PoolGeometry(shape=(4, 3, 128), dtype="float32", itemsize=4),),
    )
    assert odd.word_rows[0] is not None
    assert not sk.supports(odd)
