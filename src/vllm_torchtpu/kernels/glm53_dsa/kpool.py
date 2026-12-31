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
"""GLM-5.3-Flash kpool indexer math in JAX.

The GLM-5.3-Flash sparse-attention indexer scores *pools* of ``kpool = 4``
consecutive tokens instead of single tokens:

* Query: ``q = wq_b(qr)`` is ``[T, 32, 128]`` bf16. Each head vector is rotated
  by the FWHT-128 in fp32, rounded to bf16 and quantized to FP8 E4M3 with one
  power-of-two (ue8m0) scale per vector.
* Head weights: ``w = H_fp32 @ wp_fp32`` scaled by ``q_scale / sqrt(128 * 32)``.
* Key: ``k = LayerNorm_fp32(wk(H))`` cast to bf16, pooled per dimension with
  ``softmax(gate + ape)`` over the four tokens of each pool, rounded to bf16,
  rotated by the FWHT-128, rounded to bf16 again and quantized like the query.
  One 132-byte record (128 FP8 bytes plus an fp32 scale) is written per
  completed pool, i.e. at every position with ``pos % 4 == 3``.
* Selection: the top 512 visible pools are expanded to their tokens and the
  0..3 tokens of the trailing incomplete pool are appended, prefix-packed.

The tokens of a pool can straddle engine steps (decode, speculative verify
windows, chunked prefill). A per-request *tail ring* of raw ``k`` and ``gate``
rows keeps the most recent tokens so that a pool completed in a later step can
read its earlier tokens. The ring is a runner-owned buffer, not a vLLM KV spec.

Rounding points mirror the reference GPU kernels exactly: fp32 FWHT, bf16
round, absmax floor ``1e-4``, ``scale = 2^ceil(log2(absmax * (1/448)))``,
saturating cast to E4M3.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

INDEX_HEAD_DIM = 128
INDEX_N_HEADS = 32
INDEX_KPOOL = 4
INDEX_TOPK_TOKENS = 2048
INDEX_TOPK_POOLS = INDEX_TOPK_TOKENS // INDEX_KPOOL
# Fill of a packed pool row (`pack_pools`) past its selected pools.
PACKED_POOL_NONE = int(np.iinfo(np.int32).max)

FP8_E4M3_MAX = 448.0
# The ue8m0 scale is derived from max(absmax, AMAX_FLOOR).
AMAX_FLOOR = 1e-4
# 1/sqrt(128) as the fp32 constant the reference kernels multiply by.
FWHT128_SCALE = 0.08838834764831845
# softmax_scale (head_dim**-0.5) folded with n_heads**-0.5.
INDEXER_WEIGHT_SCALE = INDEX_HEAD_DIM**-0.5 * INDEX_N_HEADS**-0.5

# Packed record: 32 words of 4 FP8 bytes (byte d % 4 of word d // 4 holds
# feature d) followed by one word holding the fp32 scale bits.
RECORD_WORDS = INDEX_HEAD_DIM // 4 + 1

_FP8_MAX_INV = np.float32(1.0 / FP8_E4M3_MAX)
_FP32_EXPONENT_BIAS = 127
_FP32_MANTISSA_BITS = 23


def topk_buffer_width(
    topk_tokens: int = INDEX_TOPK_TOKENS, kpool: int = INDEX_KPOOL, align: int = 128
) -> int:
    """Width of the token top-k rows: history plus the kpool-1 tail, aligned."""
    return -(-(topk_tokens + kpool - 1) // align) * align


def tail_ring_size(kpool: int, num_speculative_tokens: int) -> int:
    """Tail ring slots per request.

    Draft tokens are stashed before acceptance, so the ring must cover a pool
    plus the speculative window: a rejected pool-completing draft must not
    overwrite the earlier tokens that its re-run reads. The span is rounded up
    to a power-of-two number of pools.
    """
    if kpool < 2 or num_speculative_tokens < 0:
        raise ValueError("kpool must be >= 2 and num_speculative_tokens >= 0")
    span = kpool + num_speculative_tokens
    pools = -(-span // kpool)
    return kpool * (1 << (pools - 1).bit_length())


def fwht128(x: jax.Array) -> jax.Array:
    """Orthonormal Walsh-Hadamard transform over the last (128-wide) axis, fp32.

    Seven butterfly stages with strides 1, 2, ..., 64, each mapping a pair
    ``(a, b)`` to ``(a + b, a - b)``, then a multiply by ``1/sqrt(128)``.
    """
    if x.shape[-1] != INDEX_HEAD_DIM:
        raise ValueError(f"fwht128 expects 128 channels, got {x.shape}")
    lead = x.shape[:-1]
    x = x.astype(jnp.float32)
    stride = 1
    while stride < INDEX_HEAD_DIM:
        pairs = x.reshape(*lead, INDEX_HEAD_DIM // (2 * stride), 2, stride)
        a, b = pairs[..., 0, :], pairs[..., 1, :]
        x = jnp.stack((a + b, a - b), axis=-2).reshape(*lead, INDEX_HEAD_DIM)
        stride *= 2
    return x * jnp.float32(FWHT128_SCALE)


def _ceil_log2(x: jax.Array) -> jax.Array:
    """Exact ``ceil(log2(x))`` for positive normal fp32 ``x``, from its bits."""
    bits = jax.lax.bitcast_convert_type(x, jnp.int32)
    exponent = (bits >> _FP32_MANTISSA_BITS) - _FP32_EXPONENT_BIAS
    mantissa = bits & ((1 << _FP32_MANTISSA_BITS) - 1)
    return exponent + (mantissa != 0).astype(jnp.int32)


def ue8m0_quantize(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Quantize 128-wide vectors to E4M3 with one power-of-two scale each.

    Args:
        x: ``[..., 128]`` values (any float dtype; computed in fp32).

    Returns:
        ``(values [..., 128] float8_e4m3fn, scales [...] float32)`` with
        ``scale = 2^ceil(log2(max(absmax, 1e-4) * (1/448)))``.
    """
    x = x.astype(jnp.float32)
    scales, _ = ue8m0_scale(jnp.max(jnp.abs(x), axis=-1))
    values = jnp.clip(x / scales[..., None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return values.astype(jnp.float8_e4m3fn), scales


def ue8m0_scale(amax: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``(scale, 1 / scale)`` for fp32 absmax values, both exact powers of two.

    ``scale = 2^ceil(log2(max(amax, 1e-4) * (1/448)))``.
    """
    amax = jnp.maximum(amax, jnp.float32(AMAX_FLOOR))
    exponent = _ceil_log2(amax * _FP8_MAX_INV)
    scale = jax.lax.bitcast_convert_type(
        (exponent + _FP32_EXPONENT_BIAS) << _FP32_MANTISSA_BITS, jnp.float32
    )
    inverse = jax.lax.bitcast_convert_type(
        (_FP32_EXPONENT_BIAS - exponent) << _FP32_MANTISSA_BITS, jnp.float32
    )
    return scale, inverse


def quantize_query(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    """FWHT-128 then ue8m0 FP8 per head vector.

    On TPU, XLA elides the bf16 round of the rotation (excess precision), so
    the compiled op quantizes the fp32 rotation, as does the TPU kernel
    ``query_quant.quantize_query_weights``; eagerly on CPU it rounds.

    Args:
        q: ``[T, H, 128]`` bf16 indexer queries (``wq_b(qr)``).

    Returns:
        ``(q_fp8 [T, H, 128] float8_e4m3fn, q_scale [T, H] float32)``.
    """
    rotated = fwht128(q.astype(jnp.float32)).astype(jnp.bfloat16)
    return ue8m0_quantize(rotated)


def indexer_weights(weights: jax.Array, q_scale: jax.Array) -> jax.Array:
    """Fold the query scale and the softmax/head scale into fp32 head weights.

    Args:
        weights: ``[T, H]`` fp32 ``H_fp32 @ wp_fp32``.
        q_scale: ``[T, H]`` fp32 query scales from :func:`quantize_query`.
    """
    return weights.astype(jnp.float32) * q_scale * jnp.float32(INDEXER_WEIGHT_SCALE)


def pool_compress(
    slot_k: jax.Array, slot_gate: jax.Array, ape: jax.Array, round_bf16: bool = True
) -> jax.Array:
    """Softmax-pool ``kpool`` tokens per dimension, then FWHT-128.

    On TPU, XLA elides both bf16 rounds below (excess precision), so the
    compiled op returns the fp32 rotation of the fp32 pooled key, as does the
    TPU kernel ``key_write.write_pool_keys``; ``round_bf16=False`` computes that
    on any backend.

    Args:
        slot_k: ``[N, kpool, 128]`` bf16 LayerNorm'd keys in position order.
        slot_gate: ``[N, kpool, 128]`` bf16 gate scores.
        ape: ``[kpool, 128]`` fp32 per-slot position bias.
        round_bf16: Round the pooled and the rotated keys to bf16.

    Returns:
        ``[N, 128]`` rotated pooled keys (bf16, or fp32 without rounding),
        ready for :func:`ue8m0_quantize`.
    """
    kpool = slot_k.shape[1]
    scores = [
        slot_gate[:, j].astype(jnp.float32) + ape[j].astype(jnp.float32)
        for j in range(kpool)
    ]
    max_score = scores[0]
    for score in scores[1:]:
        max_score = jnp.maximum(max_score, score)
    acc = jnp.zeros_like(max_score)
    denom = jnp.zeros_like(max_score)
    for j, score in enumerate(scores):
        prob = jnp.exp(score - max_score)
        denom = denom + prob
        acc = acc + slot_k[:, j].astype(jnp.float32) * prob
    pooled = acc / denom
    if not round_bf16:
        return fwht128(pooled)
    return fwht128(pooled.astype(jnp.bfloat16)).astype(jnp.bfloat16)


def pack_index_records(values: jax.Array, scales: jax.Array) -> jax.Array:
    """Pack E4M3 vectors and fp32 scales into ``[..., 33]`` int32 records."""
    lead = values.shape[:-1]
    bits = jax.lax.bitcast_convert_type(values, jnp.uint8).astype(jnp.uint32)
    bits = bits.reshape(*lead, INDEX_HEAD_DIM // 4, 4)
    words = bits[..., 0] | (bits[..., 1] << 8) | (bits[..., 2] << 16)
    words = words | (bits[..., 3] << 24)
    scale_bits = jax.lax.bitcast_convert_type(scales.astype(jnp.float32), jnp.int32)
    return jnp.concatenate(
        (jax.lax.bitcast_convert_type(words, jnp.int32), scale_bits[..., None]),
        axis=-1,
    )


def unpack_index_records(records: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Inverse of :func:`pack_index_records`."""
    lead = records.shape[:-1]
    # Byte d % 4 of word d // 4 is feature d: a little-endian byte view.
    bits = jax.lax.bitcast_convert_type(records[..., :-1], jnp.uint8)
    values = jax.lax.bitcast_convert_type(
        bits.reshape(*lead, INDEX_HEAD_DIM), jnp.float8_e4m3fn
    )
    scales = jax.lax.bitcast_convert_type(records[..., -1], jnp.float32)
    return values, scales


class KpoolUpdate(NamedTuple):
    """Result of :func:`kpool_update` for one indexer layer and step."""

    # [T, 128] bf16 rotated pooled key of the pool completed at each row.
    pooled: jax.Array
    # [T] bool: the row is valid and completes a pool (pos % kpool == kpool-1).
    complete: jax.Array
    # [num_slots, 2, ring, 128] bf16 updated tail ring.
    ring: jax.Array


# Reads ring entries: (slots [T], phys [T]) -> (k [T, 128], gate [T, 128]) bf16.
RingReader = Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]


def gather_pool_tokens_from(
    k: jax.Array,
    gate: jax.Array,
    positions: jax.Array,
    ring_slots: jax.Array,
    read_ring: RingReader,
    ring_size: int,
    kpool: int = INDEX_KPOOL,
) -> tuple[jax.Array, jax.Array]:
    """Collect the ``kpool`` raw (k, gate) rows of the pool ending at each row.

    Token ``pos - d`` is read from row ``t - d`` of this batch when that row
    belongs to the same ring slot and holds that position; otherwise it is
    read through ``read_ring`` at ring entry ``(pos - d) % ring_size`` of the
    row's slot. Row ``t - d`` is taken by a static shift of the batch, not a
    gather, and token ``pos`` is the row itself.

    Returns:
        ``(slot_k, slot_gate)``, each ``[T, kpool, 128]`` bf16.
    """
    tokens = k.shape[0]
    rows = jnp.arange(tokens, dtype=jnp.int32)
    safe_slots = jnp.maximum(ring_slots, 0)

    def shift(x, back):  # x[t - back]; rows t < back are masked out by in_batch
        if back >= tokens:
            return jnp.zeros_like(x)
        return jnp.pad(x[: tokens - back], ((back, 0),) + ((0, 0),) * (x.ndim - 1))

    slot_k, slot_gate = [], []
    for j in range(kpool - 1):
        back = kpool - 1 - j
        position = positions - back
        in_batch = (
            (rows >= back)
            & (shift(ring_slots, back) == ring_slots)
            & (shift(positions, back) == position)
        )
        ring_k, ring_gate = read_ring(safe_slots, jnp.mod(position, ring_size))
        slot_k.append(jnp.where(in_batch[:, None], shift(k, back), ring_k))
        slot_gate.append(jnp.where(in_batch[:, None], shift(gate, back), ring_gate))
    slot_k.append(k)
    slot_gate.append(gate)
    return jnp.stack(slot_k, axis=1), jnp.stack(slot_gate, axis=1)


def gather_pool_tokens(
    k: jax.Array,
    gate: jax.Array,
    positions: jax.Array,
    ring_slots: jax.Array,
    ring: jax.Array,
    kpool: int = INDEX_KPOOL,
) -> tuple[jax.Array, jax.Array]:
    """:func:`gather_pool_tokens_from` over a ``[slots, 2, ring, 128]`` ring."""

    def read_ring(slots: jax.Array, phys: jax.Array) -> tuple[jax.Array, jax.Array]:
        return ring[slots, 0, phys], ring[slots, 1, phys]

    return gather_pool_tokens_from(
        k, gate, positions, ring_slots, read_ring, ring.shape[2], kpool
    )


def ring_write_mask(
    positions: jax.Array, ring_slots: jax.Array, num_slots: int, ring_size: int
) -> jax.Array:
    """Rows whose (k, gate) a position-ordered sequential update leaves behind.

    When several rows of one slot map to the same ring entry (prefill chunks
    longer than the ring), only the row with the largest position is kept.
    """
    valid = (ring_slots >= 0) & (positions >= 0)
    sentinel = num_slots * ring_size
    flat = jnp.where(
        valid, ring_slots * ring_size + jnp.mod(positions, ring_size), sentinel
    )
    latest = jnp.full((sentinel + 1,), -1, jnp.int32).at[flat].max(positions)
    return valid & (latest[flat] == positions)


def update_tail_ring(
    ring: jax.Array,
    k: jax.Array,
    gate: jax.Array,
    positions: jax.Array,
    ring_slots: jax.Array,
) -> jax.Array:
    """Stash every valid row's (k, gate) at ``ring[slot, :, pos % ring]``."""
    num_slots, _, ring_size, _ = ring.shape
    write = ring_write_mask(positions, ring_slots, num_slots, ring_size)
    slot = jnp.where(write, ring_slots, num_slots)
    phys = jnp.mod(positions, ring_size)
    rows = jnp.stack((k, gate), axis=1).astype(ring.dtype)
    return ring.at[slot, :, phys].set(rows, mode="drop")


def kpool_complete(positions: jax.Array, ring_slots: jax.Array, kpool: int):
    """Rows that complete a pool: valid and ``pos % kpool == kpool - 1``."""
    return (
        (ring_slots >= 0) & (positions >= 0) & (jnp.mod(positions, kpool) == kpool - 1)
    )


def kpool_update(
    k: jax.Array,
    gate: jax.Array,
    ape: jax.Array,
    positions: jax.Array,
    ring_slots: jax.Array,
    ring: jax.Array,
) -> KpoolUpdate:
    """Pool completed groups and advance the tail ring for one step.

    Works for any mix of prefill chunks, decode tokens and verify windows:
    pools whose earlier tokens precede this step (a chunk starting mid-pool,
    decode, verify) read them from the ring, so no 4-aligned chunk start is
    assumed. Rows of one request must be contiguous and in position order, as
    vLLM lays out the flattened batch.

    Args:
        k: ``[T, 128]`` bf16 keys, LayerNorm'd in fp32 (eps 1e-6) then cast.
        gate: ``[T, 128]`` bf16 ``H @ index_kpool_compress_gate.T``.
        ape: ``[kpool, 128]`` fp32 ``index_kpool_compress_ape``.
        positions: ``[T]`` int32 token positions; negative for padding.
        ring_slots: ``[T]`` int32 runner slot of each row's request, -1 for
            padding.
        ring: ``[num_slots, 2, ring, 128]`` bf16 tail ring (``[:, 0]`` holds k,
            ``[:, 1]`` the gate).

    Returns:
        :class:`KpoolUpdate`. ``pooled`` is meaningful where ``complete``.
    """
    kpool = ape.shape[0]
    if ring.shape[2] < kpool or ring.shape[2] % kpool:
        raise ValueError(f"ring size {ring.shape[2]} must be a multiple of {kpool}")
    slot_k, slot_gate = gather_pool_tokens(k, gate, positions, ring_slots, ring, kpool)
    complete = kpool_complete(positions, ring_slots, kpool)
    pooled = pool_compress(slot_k, slot_gate, ape)
    new_ring = update_tail_ring(ring, k, gate, positions, ring_slots)
    return KpoolUpdate(pooled, complete, new_ring)


def compress_pools(
    k: jax.Array,
    gate: jax.Array,
    ape: jax.Array,
    positions: jax.Array,
    ring_slots: jax.Array,
    ring: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """:func:`kpool_update` plus quantization into packed Index-K records.

    Returns:
        ``(records [T, 33] int32, complete [T] bool, ring)``. Records of rows
        that do not complete a pool are undefined.
    """
    update = kpool_update(k, gate, ape, positions, ring_slots, ring)
    values, scales = ue8m0_quantize(update.pooled)
    return pack_index_records(values, scales), update.complete, update.ring


def index_record_ids(
    positions: jax.Array,
    complete: jax.Array,
    block_table: jax.Array,
    records_per_block: int,
    kpool: int = INDEX_KPOOL,
) -> jax.Array:
    """Logical Index-K record slot of each completed pool, -1 elsewhere.

    Args:
        positions: ``[T]`` int32 token positions.
        complete: ``[T]`` bool from :func:`kpool_update`.
        block_table: ``[T, blocks]`` int32 block ids of each row's request.
        records_per_block: pool records per KV block (block_size // kpool).
    """
    pool = jnp.maximum(positions, 0) // kpool
    column = jnp.clip(pool // records_per_block, 0, block_table.shape[1] - 1)
    block = jnp.take_along_axis(block_table, column[:, None], axis=1)[:, 0]
    record = block * records_per_block + pool % records_per_block
    return jnp.where(complete & (block >= 0), record, -1)


def visible_pools(
    positions: jax.Array, seq_lens: jax.Array, kpool: int = INDEX_KPOOL
) -> jax.Array:
    """Visible completed pools per row: ``min(seq//kpool, (pos+1)//kpool)``."""
    return jnp.maximum(
        jnp.minimum(seq_lens // kpool, (positions + 1) // kpool), 0
    ).astype(jnp.int32)


def pack_pools(
    pool_ids: jax.Array, positions: jax.Array, *, kpool: int = INDEX_KPOOL
) -> jax.Array:
    """Sort a row's visible selected pools to the front.

    Args:
        pool_ids: ``[T, P]`` int32 pool ids in any order, -1 for none. Ids at or
            beyond the row's visible pool count are dropped.
        positions: ``[T]`` int32 token positions; negative rows drop every id.

    Returns:
        ``[T, P]`` int32 ascending visible ids, then ``PACKED_POOL_NONE``.
    """
    visible = jnp.maximum(positions + 1, 0) // kpool
    valid = (pool_ids >= 0) & (pool_ids < visible[:, None])
    packed = jnp.where(valid, pool_ids, PACKED_POOL_NONE).astype(jnp.int32)
    return jnp.sort(packed, axis=1)


# :func:`pack_pools` ids in 16 bits (ids below it; the none sentinel as it).
PACKED_POOL_NONE_U16 = 0xFFFF


def packed_pools_to_u16(packed: jax.Array) -> jax.Array:
    """:func:`pack_pools` output as uint16, for ids below ``PACKED_POOL_NONE_U16``."""
    none = packed == PACKED_POOL_NONE
    return jnp.where(none, PACKED_POOL_NONE_U16, packed).astype(jnp.uint16)


def packed_pools_from_u16(packed: jax.Array) -> jax.Array:
    """Inverse of :func:`packed_pools_to_u16`."""
    none = packed == PACKED_POOL_NONE_U16
    return jnp.where(none, PACKED_POOL_NONE, packed.astype(jnp.int32))


def causal_packed_pools(
    positions: jax.Array, selected: int, *, kpool: int = INDEX_KPOOL
) -> jax.Array:
    """:func:`pack_pools` of every visible pool, for rows with at most ``selected``."""
    columns = jnp.arange(selected, dtype=jnp.int32)[None, :]
    visible = jnp.maximum(positions + 1, 0) // kpool
    return jnp.where(columns < visible[:, None], columns, PACKED_POOL_NONE)


def expand_packed_pools(
    packed: jax.Array,
    positions: jax.Array,
    *,
    kpool: int = INDEX_KPOOL,
    width: int | None = None,
) -> jax.Array:
    """Token rows of :func:`pack_pools` output plus the trailing incomplete pool.

    With ``n`` packed pools in a row, columns ``[0, kpool*n)`` hold the tokens
    of those pools in ascending order, columns ``[kpool*n, kpool*n + tail)``
    hold the incomplete pool ``[kpool*((pos+1)//kpool), pos]`` and the rest are
    -1. Ids are logical token positions within the row's request.

    Args:
        packed: ``[T, P]`` int32 from :func:`pack_pools`.
        positions: ``[T]`` int32; negative rows produce all -1.
        width: Output width, at least ``kpool*P + kpool - 1``; defaults to
            :func:`topk_buffer_width`.

    Returns:
        ``[T, width]`` int32 token ids.
    """
    rows, selected = packed.shape
    if width is None:
        width = topk_buffer_width(selected * kpool, kpool)
    if width < selected * kpool + kpool - 1:
        raise ValueError(f"width {width} cannot hold {selected} pools and the tail")
    visible = jnp.maximum(positions + 1, 0) // kpool
    count = jnp.sum(packed != PACKED_POOL_NONE, axis=1, dtype=jnp.int32)
    columns = jnp.arange(width, dtype=jnp.int32)[None, :]
    # Column c holds pool c // kpool: a static repeat, not a per-element gather.
    # Columns past selected * kpool are never history (count <= selected).
    pools = jnp.pad(
        jnp.repeat(packed, kpool, axis=1), ((0, 0), (0, width - selected * kpool))
    )
    history = pools * kpool + columns % kpool
    tail_start = visible * kpool
    tail_count = jnp.maximum(positions + 1, 0) - tail_start
    tail_offset = columns - (count * kpool)[:, None]
    is_history = columns < (count * kpool)[:, None]
    is_tail = (tail_offset >= 0) & (tail_offset < tail_count[:, None])
    tail = tail_start[:, None] + tail_offset
    return jnp.where(is_history, history, jnp.where(is_tail, tail, -1)).astype(
        jnp.int32
    )


def expand_pools_and_append_tail(
    pool_ids: jax.Array,
    positions: jax.Array,
    *,
    kpool: int = INDEX_KPOOL,
    width: int | None = None,
) -> jax.Array:
    """Expand selected pools to tokens and append the tail, prefix-packed.

    :func:`pack_pools` then :func:`expand_packed_pools`; ``pool_ids`` is
    ``[T, P]`` int32 in any order, -1 for none.
    """
    packed = pack_pools(pool_ids, positions, kpool=kpool)
    return expand_packed_pools(packed, positions, kpool=kpool, width=width)


def causal_token_rows(positions: jax.Array, width: int) -> jax.Array:
    """``[T, width]`` rows ``0..pos`` then -1, for rows that fit in ``width``."""
    columns = jnp.arange(width, dtype=jnp.int32)[None, :]
    return jnp.where(columns <= positions[:, None], columns, -1)
