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
"""MoE output combine on the TensorCore, by contiguous expert row ranges.

The GMM output holds the routed rows grouped by local expert and, within an
expert, in token order (the counting sort is stable). So the rows that one
block of tokens needs are, for each expert, one contiguous range. Widened to
whole 16-row tiles, a block's ranges are a list of tiles; the kernel copies
them into VMEM in chunks (the next chunk's copies overlapping this one's
matmul; most blocks fit one chunk) and weights and sums each chunk into the
block's tokens with one one-hot matmul.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

# VMEM holds 16 bf16 rows per tile: ranges are copied from and to tile rows.
_ALIGN = 16
_BLOCK_TOKENS = 256
# Tiles per chunk, the copies in flight: most blocks take one chunk.
_CHUNK_TILES = 96
# A chunk's matmul contracts its copied tiles rounded up to this many.
_STEP_TILES = 32
_VMEM_FRACTION = 0.75
# The tile table sits in SMEM, one int32 per tile of every block.
_MAX_TILES = 16384


def _max_block_tiles(topk: int, num_experts: int) -> int:
    # Every route of the block local, plus each range's tile padding.
    return (_BLOCK_TOKENS * topk + 2 * (_ALIGN - 1) * num_experts) // _ALIGN + 1


def _vmem_bytes(hidden: int, topk: int, chunk_tiles: int = _CHUNK_TILES) -> int:
    rows = 2 * chunk_tiles * _ALIGN * hidden * 2  # double-buffered chunk
    acc = _BLOCK_TOKENS * hidden * 4
    out = 2 * _BLOCK_TOKENS * hidden * 2
    meta = 2 * 2 * _BLOCK_TOKENS * 128 * 4
    routes = 2 * topk * _BLOCK_TOKENS * 128 * 4  # broadcast rows and weights
    sel = chunk_tiles * _ALIGN * _BLOCK_TOKENS * (4 + 2)
    return rows + acc + out + meta + routes + sel


def can_use_range_onehot_unpermute(
    route_output: jax.Array, topk_weights: jax.Array, group_sizes: jax.Array, topk: int
) -> bool:
    """Whether the kernel takes this shape and fits VMEM on this chip."""
    rows, hidden = route_output.shape
    num_experts = group_sizes.shape[0]
    if route_output.dtype != jnp.bfloat16 or hidden % 128 or rows % _ALIGN:
        return False
    # The one-hot matmul carries the weights in the rows' dtype: f32 weights
    # (tpu_moe_topk_weights_float32) keep the f32 gather-reduce.
    if topk_weights.dtype != route_output.dtype:
        return False
    blocks = pl.cdiv(rows // topk, _BLOCK_TOKENS)
    if blocks * _max_block_tiles(topk, num_experts) > _MAX_TILES:
        return False
    # Below one block of tokens the SparseCore wrapper's own small-input path
    # is faster (10.3 vs 14.3 us at 128 tokens, top-8, hidden 2304).
    if rows < _BLOCK_TOKENS * topk:
        return False
    # Each (block, expert) range pads up to two partial tiles, which the
    # matmul contracts too. Measured to win at 72 local experts, top-8
    # (padding ~1.05x the block's routes); past twice them it is unmeasured.
    if 2 * (_ALIGN - 1) * num_experts > 2 * _BLOCK_TOKENS * topk:
        return False
    # Off TPU (CPU tests) the caller's SparseCore wrapper takes its XLA path.
    if get_sparse_core_info() is None:
        return False
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    return _vmem_bytes(hidden, topk) <= int(capacity * _VMEM_FRACTION)


def _zero_non_finite(rows: jax.Array) -> jax.Array:
    """Zeroes the non-finite values of ``rows``.

    In the matmul every token of the block multiplies each row, by a zero
    weight unless the row is its own, and 0 * NaN is NaN: a non-finite value
    would reach the whole block. So a routed row's non-finite value is
    dropped from its own token's sum too (the SparseCore gather-reduce would
    pass it to that token only), and no other token sees it. The same guard
    zeroes the
    stale rows of a chunk past the block's tiles and the rows a range tail
    copied past the GMM's computed rows: finite, they meet zero weights only.
    """
    finite = jnp.abs(rows) <= jnp.finfo(rows.dtype).max
    return jnp.where(finite, rows, jnp.zeros_like(rows))


def _kernel(
    tiles_ref,
    ntiles_ref,
    q_ref,
    w_ref,
    x_hbm,
    o_ref,
    buf,
    sems,
    slot_ref,
    acc,
    qb_ref,
    wb_ref,
    *,
    max_tiles: int,
    chunk_tiles: int,
):
    b = pl.program_id(0)
    num_blocks = pl.num_programs(0)

    def chunks(blk):
        # Chunk 0 runs even for a block with no local route (its rows are zeroed).
        return jnp.maximum(pl.cdiv(ntiles_ref[blk], chunk_tiles), 1)

    def copies(blk, j):
        return jnp.clip(ntiles_ref[blk] - j * chunk_tiles, 0, chunk_tiles)

    def issue(blk, j, slot):
        n = copies(blk, j)
        base = blk * max_tiles + j * chunk_tiles
        for i in range(chunk_tiles):

            @pl.when(i < n)
            def _(i=i):
                src = pl.multiple_of(tiles_ref[base + i] * _ALIGN, _ALIGN)
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(src, _ALIGN)],
                    buf.at[slot, pl.ds(i * _ALIGN, _ALIGN)],
                    sems.at[slot],
                ).start()

    def wait(blk, j, slot):
        def one(i, carry):
            pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, _ALIGN)],
                buf.at[slot, pl.ds(0, _ALIGN)],
                sems.at[slot],
            ).wait()
            return carry

        lax.fori_loop(0, copies(blk, j), one, 0)

    # The chunks of all blocks run as one sequence: each requests the next
    # one's copies, across the block boundary too.
    @pl.when(b == 0)
    def _():
        slot_ref[0] = 0
        issue(0, 0, 0)

    # Each route's buffer row and weight, broadcast over a lane tile once per
    # block: per chunk, a lane broadcast of them would be the serial path.
    q = q_ref[...]
    w = w_ref[...].astype(jnp.float32)
    topk = q.shape[1]
    for k in range(topk):
        qb_ref[k] = jnp.broadcast_to(q[:, k : k + 1], (_BLOCK_TOKENS, 128))
        wb_ref[k] = jnp.broadcast_to(w[:, k : k + 1], (_BLOCK_TOKENS, 128))
    lanes = lax.broadcasted_iota(jnp.int32, (_BLOCK_TOKENS, 128), 1)
    num_chunks = chunks(b)

    def combine(rows, start):
        """The block's tokens' weighted sum of ``rows`` (buffer rows from ``start``)."""
        tiles = []
        for g in range(rows.shape[0] // 128):
            here = lanes + (start + g * 128)
            sel = jnp.zeros((_BLOCK_TOKENS, 128), jnp.float32)
            for k in range(topk):
                sel = jnp.where(here == qb_ref[k], wb_ref[k], sel)
            tiles.append(sel.astype(rows.dtype))
        sel = jnp.concatenate(tiles, axis=1)
        return jnp.dot(sel, rows, preferred_element_type=jnp.float32)

    def chunk(j, carry):
        slot = slot_ref[0]
        last = j + 1 == num_chunks

        @pl.when(jnp.logical_not(last))
        def _():
            issue(b, j + 1, 1 - slot)

        @pl.when(last & (b + 1 < num_blocks))
        def _():
            issue(b + 1, 0, 1 - slot)

        wait(b, j, slot)
        # One matmul over the chunk's copied tiles, rounded up to a whole
        # step: the MXU sums the rows itself, and only a block of several
        # chunks keeps a partial sum in VMEM.
        steps = jnp.maximum(pl.cdiv(copies(b, j), _STEP_TILES), 1)
        for n in range(1, chunk_tiles // _STEP_TILES + 1):

            @pl.when(steps == n)
            def _(n=n):
                rows = _zero_non_finite(buf[slot, : n * _STEP_TILES * _ALIGN])
                part = combine(rows, j * chunk_tiles * _ALIGN)

                @pl.when((j == 0) & last)
                def _():
                    o_ref[...] = part.astype(o_ref.dtype)

                @pl.when((j == 0) & jnp.logical_not(last))
                def _():
                    acc[...] = part

                @pl.when(j > 0)
                def _():
                    acc[...] += part

        slot_ref[0] = 1 - slot
        return carry

    lax.fori_loop(0, num_chunks, chunk, 0)

    @pl.when(num_chunks > 1)
    def _():
        o_ref[...] = acc[...].astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("topk", "chunk_tiles", "interpret"))
def range_onehot_unpermute(
    route_output: jax.Array,
    argsort_revert_indices: jax.Array,
    topk_weights: jax.Array,
    valid_mask: jax.Array,
    group_sizes: jax.Array,
    *,
    topk: int,
    chunk_tiles: int = _CHUNK_TILES,
    interpret: bool = False,
) -> jax.Array:
    """``out[t] = sum_k valid[t, k] * weights[t, k] * route_output[revert[t, k]]``.

    ``route_output`` rows ``[0, sum(group_sizes))`` are the valid routes,
    grouped by expert in ``group_sizes`` order and token-ordered within one;
    rows past them may hold anything. Returns ``route_output.dtype``.
    """
    rows, hidden = route_output.shape
    tokens = argsort_revert_indices.shape[0] // topk
    num_experts = group_sizes.shape[0]
    blocks = pl.cdiv(tokens, _BLOCK_TOKENS)
    pad = blocks * _BLOCK_TOKENS - tokens
    max_tiles = _max_block_tiles(topk, num_experts)
    if chunk_tiles % _STEP_TILES:
        raise ValueError(
            f"chunk_tiles={chunk_tiles} is not a multiple of {_STEP_TILES}"
        )

    revert = argsort_revert_indices.reshape(tokens, topk)
    valid = valid_mask.reshape(tokens, topk)
    ends = jnp.cumsum(group_sizes)
    expert = jnp.sum(revert[..., None] >= ends, axis=-1)
    in_expert = valid[..., None] & (
        expert[..., None] == jnp.arange(num_experts, dtype=expert.dtype)
    )
    counts = (
        jnp.pad(in_expert, ((0, pad), (0, 0), (0, 0)))
        .reshape(blocks, _BLOCK_TOKENS * topk, num_experts)
        .sum(axis=1, dtype=jnp.int32)
    )
    # First row of each (block, expert) range, then the range widened to tiles.
    first = (ends - group_sizes)[None, :] + jnp.cumsum(counts, axis=0) - counts
    lo = first & ~(_ALIGN - 1)
    span = jnp.where(
        counts > 0, ((first + counts + _ALIGN - 1) & ~(_ALIGN - 1)) - lo, 0
    )
    slot = jnp.cumsum(span, axis=1) - span
    # Buffer row of each route, relative to its block's tile list.
    shift = jnp.repeat(slot - lo, _BLOCK_TOKENS, axis=0)[:tokens]
    q = revert + jnp.sum(jnp.where(in_expert, shift[:, None, :], 0), axis=-1)
    q = jnp.pad(jnp.where(valid, q, -1), ((0, pad), (0, 0)), constant_values=-1)
    w = jnp.pad(
        jnp.where(valid, topk_weights.reshape(tokens, topk), 0), ((0, pad), (0, 0))
    )
    # Source tile of each of a block's tiles: tile j lies in the range whose
    # tiles start at or before it, at its offset into that range.
    tile = jnp.arange(max_tiles, dtype=jnp.int32) * _ALIGN
    range_end = slot + span
    owner = jnp.sum(tile[None, :, None] >= range_end[:, None, :], axis=-1)
    # A select over the experts, not a gather: XLA's gather here costs more
    # than the kernel's own copies.
    is_owner = owner[..., None] == jnp.arange(num_experts, dtype=owner.dtype)
    tiles = jnp.sum(jnp.where(is_owner, (lo - slot)[:, None, :], 0), axis=-1)
    tiles = (tiles + tile[None, :]) // _ALIGN
    ntiles = span.sum(axis=1, dtype=jnp.int32) // _ALIGN

    vmem_limit = _vmem_bytes(hidden, topk, chunk_tiles) + 8 * 1024 * 1024
    out = pl.pallas_call(
        functools.partial(_kernel, max_tiles=max_tiles, chunk_tiles=chunk_tiles),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(blocks,),
            in_specs=[
                pl.BlockSpec((_BLOCK_TOKENS, topk), lambda i, *_: (i, 0)),
                pl.BlockSpec((_BLOCK_TOKENS, topk), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((_BLOCK_TOKENS, hidden), lambda i, *_: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, chunk_tiles * _ALIGN, hidden), route_output.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.VMEM((_BLOCK_TOKENS, hidden), jnp.float32),
                pltpu.VMEM((topk, _BLOCK_TOKENS, 128), jnp.int32),
                pltpu.VMEM((topk, _BLOCK_TOKENS, 128), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(
            (blocks * _BLOCK_TOKENS, hidden), route_output.dtype
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit
        ),
        interpret=interpret,
    )(
        tiles.reshape(-1).astype(jnp.int32),
        ntiles,
        q.astype(jnp.int32),
        w,
        route_output,
    )
    return out[:tokens]
