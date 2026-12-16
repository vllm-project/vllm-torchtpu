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
block of tokens needs are, for each expert, one contiguous range. Per token
block the kernel copies those ranges into VMEM -- as whole 16-row tiles, in
power-of-two pieces -- while the previous block computes, then weights and
sums them into the block's tokens with a one-hot matmul.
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
_CHUNK_ROWS = 256
_LOW_BIT = _ALIGN.bit_length() - 1
_MAX_EXPERTS = 64
_MAX_TABLE = 8192  # SMEM entries per (block, expert) scalar-prefetch table


def _buffer_rows(topk: int, num_experts: int) -> int:
    # Every route of the block local, plus each range's tile padding.
    rows = _BLOCK_TOKENS * topk + 2 * (_ALIGN - 1) * num_experts
    return pl.cdiv(rows, _CHUNK_ROWS) * _CHUNK_ROWS


def _vmem_bytes(hidden: int, topk: int, num_experts: int) -> int:
    rows = 2 * _buffer_rows(topk, num_experts) * hidden * 2  # double-buffered
    acc = _BLOCK_TOKENS * hidden * 4
    out = 2 * _BLOCK_TOKENS * hidden * 2
    meta = 2 * 2 * _BLOCK_TOKENS * 128 * 4
    return rows + acc + out + meta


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
    # Four of the scalar-prefetch tables hold one entry per (block, expert).
    if pl.cdiv(rows // topk, _BLOCK_TOKENS) * num_experts > _MAX_TABLE:
        return False
    # Below one block of tokens the SparseCore wrapper's own small-input path
    # is faster (10.3 vs 14.3 us at 128 tokens, top-8, hidden 2304).
    if num_experts > _MAX_EXPERTS or rows < _BLOCK_TOKENS * topk:
        return False
    # Off TPU (CPU tests) the caller's SparseCore wrapper takes its XLA path.
    if get_sparse_core_info() is None:
        return False
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    return _vmem_bytes(hidden, topk, num_experts) <= int(capacity * 0.75)


def _zero_non_finite(rows: jax.Array) -> jax.Array:
    """Zeroes the non-finite bf16 values of ``rows``.

    In the matmul every token of the block multiplies each row, by a zero
    weight unless the row is its own, and 0 * NaN is NaN: a non-finite value
    would reach the whole block. Zeroed, it drops out of its own token's sum
    too, as the one-hot path's input guard does. Tested on the exponent bits
    of the packed pairs (Mosaic has no bf16 isfinite).
    """
    words = pltpu.bitcast(rows, jnp.uint32)
    u32 = functools.partial(jnp.asarray, dtype=jnp.uint32)
    low = (words & u32(0x7F80)) == u32(0x7F80)
    high = (words & u32(0x7F800000)) == u32(0x7F800000)
    words = jnp.where(low, words & u32(0xFFFF0000), words)
    words = jnp.where(high, words & u32(0x0000FFFF), words)
    return pltpu.bitcast(words, rows.dtype)


def _issue(
    blk, buf_idx, lo_ref, span_ref, slot_ref, x_hbm, buf, sems, *, num_experts, bits
):
    def issue(e, carry):
        i = blk * num_experts + e
        src0 = lo_ref[i]
        span = span_ref[i]
        dst0 = slot_ref[i]
        for bit in range(bits - 1, _LOW_BIT - 1, -1):
            size = 1 << bit
            off = span & ~((size << 1) - 1)

            @pl.when((span & size) != 0)
            def _(off=off, size=size, bit=bit):
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(pl.multiple_of(src0 + off, _ALIGN), size)],
                    buf.at[buf_idx, pl.ds(pl.multiple_of(dst0 + off, _ALIGN), size)],
                    sems.at[buf_idx, bit],
                ).start()

        return carry

    lax.fori_loop(0, num_experts, issue, 0)


def _wait(blk, buf_idx, span_ref, x_hbm, buf, sems, *, num_experts, bits):
    for bit in range(_LOW_BIT, bits):
        size = 1 << bit

        def count(e, n, bit=bit):
            return n + ((span_ref[blk * num_experts + e] >> bit) & 1)

        def wait(i, carry, size=size, bit=bit):
            pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, size)],
                buf.at[buf_idx, pl.ds(0, size)],
                sems.at[buf_idx, bit],
            ).wait()
            return carry

        lax.fori_loop(0, lax.fori_loop(0, num_experts, count, 0), wait, 0)


def _kernel(
    lo_ref,
    span_ref,
    slot_ref,
    total_ref,
    over_ref,
    q_ref,
    w_ref,
    x_hbm,
    o_ref,
    buf,
    sems,
    acc,
    *,
    num_experts: int,
    bits: int,
):
    b = pl.program_id(0)
    cur = b % 2
    kw = dict(num_experts=num_experts, bits=bits)
    refs = (lo_ref, span_ref, slot_ref, x_hbm, buf, sems)

    # Block b's ranges were requested during block b - 1; request block
    # b + 1's now, so their copies overlap this block's matmuls.
    @pl.when(b == 0)
    def _():
        _issue(b, cur, *refs, **kw)

    @pl.when(b + 1 < pl.num_programs(0))
    def _():
        _issue(b + 1, 1 - cur, *refs, **kw)

    _wait(b, cur, span_ref, x_hbm, buf, sems, **kw)

    # A range ending in the last tile of computed rows also copied rows past
    # them, which the GMM never wrote. Zero them: a zero weight does not
    # cancel a NaN in the matmul. They sit in the range's last tile.
    tile_rows = lax.broadcasted_iota(jnp.int32, (_ALIGN, 1), 0)

    def zero_tail(e, carry):
        i = b * num_experts + e
        over = over_ref[i]

        @pl.when(over > 0)
        def _():
            start = pl.multiple_of(slot_ref[i] + span_ref[i] - _ALIGN, _ALIGN)
            tile = buf[cur, pl.ds(start, _ALIGN), :]
            buf[cur, pl.ds(start, _ALIGN), :] = jnp.where(
                tile_rows < _ALIGN - over, tile, jnp.zeros_like(tile)
            )

        return carry

    lax.fori_loop(0, num_experts, zero_tail, 0)

    total = total_ref[b]
    q = q_ref[...]
    w = w_ref[...].astype(jnp.float32)
    lanes = lax.broadcasted_iota(jnp.int32, (_BLOCK_TOKENS, _CHUNK_ROWS), 1)
    rows_iota = lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, 1), 0)

    def part(j):
        start = pl.multiple_of(j * _CHUNK_ROWS, _CHUNK_ROWS)
        rows = buf[cur, pl.ds(start, _CHUNK_ROWS), :]
        # Rows past the block's ranges are stale.
        rows = jnp.where(rows_iota < total - start, rows, jnp.zeros_like(rows))
        rows = _zero_non_finite(rows)
        sel = jnp.zeros((_BLOCK_TOKENS, _CHUNK_ROWS), jnp.float32)
        for k in range(q.shape[1]):
            sel = jnp.where(lanes == q[:, k : k + 1] - start, w[:, k : k + 1], sel)
        return jnp.dot(sel.astype(rows.dtype), rows, preferred_element_type=jnp.float32)

    acc[...] = part(0)

    def accumulate(j, carry):
        acc[...] += part(j)
        return carry

    lax.fori_loop(1, pl.cdiv(total, _CHUNK_ROWS), accumulate, 0)
    o_ref[...] = acc[...].astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("topk", "interpret"))
def range_onehot_unpermute(
    route_output: jax.Array,
    argsort_revert_indices: jax.Array,
    topk_weights: jax.Array,
    valid_mask: jax.Array,
    group_sizes: jax.Array,
    *,
    topk: int,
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
    # Buffer row of each route, relative to its block.
    shift = jnp.repeat(slot - lo, _BLOCK_TOKENS, axis=0)[:tokens]
    q = revert + jnp.sum(jnp.where(in_expert, shift[:, None, :], 0), axis=-1)
    q = jnp.pad(jnp.where(valid, q, -1), ((0, pad), (0, 0)), constant_values=-1)
    w = jnp.pad(
        jnp.where(valid, topk_weights.reshape(tokens, topk), 0), ((0, pad), (0, 0))
    )
    # Rows each range copies from past the last computed row (< one tile).
    over = jnp.clip(lo + span - ends[-1], 0, span)

    # A range holds at most one row per token of the block, plus its padding.
    bits = (_BLOCK_TOKENS + 2 * _ALIGN).bit_length()
    buffer_rows = _buffer_rows(topk, num_experts)
    vmem_limit = _vmem_bytes(hidden, topk, num_experts) + 8 * 1024 * 1024
    out = pl.pallas_call(
        functools.partial(_kernel, num_experts=num_experts, bits=bits),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(blocks,),
            in_specs=[
                pl.BlockSpec((_BLOCK_TOKENS, topk), lambda i, *_: (i, 0)),
                pl.BlockSpec((_BLOCK_TOKENS, topk), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((_BLOCK_TOKENS, hidden), lambda i, *_: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, buffer_rows, hidden), route_output.dtype),
                pltpu.SemaphoreType.DMA((2, bits)),
                pltpu.VMEM((_BLOCK_TOKENS, hidden), jnp.float32),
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
        lo.reshape(-1).astype(jnp.int32),
        span.reshape(-1).astype(jnp.int32),
        slot.reshape(-1).astype(jnp.int32),
        span.sum(axis=1, dtype=jnp.int32),
        over.reshape(-1).astype(jnp.int32),
        q.astype(jnp.int32),
        w,
        route_output,
    )
    return out[:tokens]
