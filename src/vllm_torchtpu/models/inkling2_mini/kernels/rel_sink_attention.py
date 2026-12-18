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
"""Ragged paged attention with Inkling2's relative position bias and sink.

Same contract as ``ops.attention.rel_sink_paged_attention``. The pipeline is
the RPA v3 kernel's (``kernels/ragged_paged_attention/v3``): one loop over the
sequences, double-buffered query, KV and output blocks, the next block's DMA
started before the current one is computed, and this step's K/V read from
``kv`` and written to the cache from the KV block of the last query block.
What differs:

* query rows are head-major, ``(head, token)``, so each head's bias is one
  matrix whose row ``t`` is shifted by ``t``: per (query, KV) tile, the bias
  is ``rel_states @ W`` with ``W`` a column window of the reversed
  ``rel_proj`` (a lane rotation of a VMEM table), then a strided lane
  rotation (the relative-shift trick), never an HBM tensor;
* the sink is the softmax's initial state (running max ``sink``, sum 1);
* scores, the running max and sum and the accumulator are fp32, the
  probabilities bf16 for the PV matmul;
* sliding-window KV blocks start at the page holding the window's first key
  (decode blocks and the mixed blocks of wide buckets: at that key);
* decode sequences (one token) run in their own kernel, ``_decode_kernel``;
* queries and auxiliary lanes move as fp32 rows, or in wide buckets as one
  u32 word per lane holding both in bf16 (``packed_rows``); outputs as fp32:
  a 16-bit HBM array cannot be sliced at an odd token on its tiled token
  dimension.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NEG = float(jnp.finfo(jnp.float32).min)
# The bias-table entry of a masked distance: exact in bf16, far below any
# score, and finite, so a masked score is never NaN.
_MASKED = -(2.0**100)
# Lanes of the per-token auxiliary rows (bias lanes, then the sink). They travel
# beside the query rows, so the kernels need head_dim == _AUX_LANES.
_AUX_LANES = 128


def _cdiv(a, b):
    return (a + b - 1) // b


def _align(x: int, a: int) -> int:
    return _cdiv(x, a) * a


# The _nn_* helpers need x >= 0: a negative x reads as a huge unsigned value.
def _nn_div(x, m: int):
    """``x // m`` for a traced ``x >= 0``: no sign fix-ups in the scalar code."""
    if m & (m - 1) == 0:
        return lax.shift_right_logical(x, m.bit_length() - 1)
    return lax.div(x.astype(jnp.uint32), jnp.uint32(m)).astype(jnp.int32)


def _nn_rem(x, m: int):
    """``x % m`` for a traced ``x >= 0``."""
    if m & (m - 1) == 0:
        return lax.bitwise_and(x, m - 1)
    return lax.rem(x.astype(jnp.uint32), jnp.uint32(m)).astype(jnp.int32)


def _nn_cdiv(x, m: int):
    return _nn_div(x + (m - 1), m)


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """``bq``: query tokens per block (1 with ``decode``); ``bkv``: KV tokens
    per fetched block, a multiple of the page size; ``bkv_c``: KV tokens per
    compute tile, dividing ``bkv``; ``seqs``: decode sequences per step."""

    bq: int
    bkv: int
    bkv_c: int
    decode: bool = False
    seqs: int = 1


# Double-buffered KV blocks of the decode kernel's sequences.
_DECODE_KV_BUDGET_BYTES = 32 << 20
# Mixed calls of at least this many (padded) tokens get wide blocks: 256-token
# query blocks and, with a window, one compute tile per query block. Their
# code is several times larger, which costs every attention call of the
# program; smaller buckets are decode steps whose mixed call is mostly empty.
WIDE_MIXED_MIN_TOKENS = 1024


def default_block_sizes(
    page_size: int,
    pages_per_seq: int,
    sliding_window: int | None,
    *,
    decode: bool,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    num_tokens: int = 0,
) -> BlockSizes | None:
    """None for decode when one sequence's keys do not fit the decode kernel's
    budget as one block; its decodes then run in the mixed kernel. Mixed blocks
    depend on the call's padded ``num_tokens`` (``WIDE_MIXED_MIN_TOKENS``)."""
    max_kv = pages_per_seq * page_size
    if decode:
        # One block per sequence, in whole lane groups (``_decode_kernel``).
        lanes = math.lcm(page_size, 128)
        if sliding_window is None:
            bkv_c = _align(8 * page_size, lanes)
            bkv = _align(max_kv, bkv_c)
        else:
            # From the window's first key (``_decode_kernel``).
            bkv = bkv_c = _align(sliding_window, lanes)
        block_bytes = 2 * bkv * num_kv_heads * 2 * head_dim * 2
        seqs = min(8, _DECODE_KV_BUDGET_BYTES // block_bytes)
        return BlockSizes(1, bkv, bkv_c, decode=True, seqs=seqs) if seqs else None
    wide = num_tokens >= WIDE_MIXED_MIN_TOKENS
    bq = 256 if wide else 128
    if 0 < num_tokens < bq:
        # Decode buckets: query blocks no longer than the bucket, so the
        # (mostly empty) mixed call's code is small.
        bq = _align(num_tokens, 16)
    if sliding_window is not None and wide:
        # The keys of one query block, from its first key (``_kernel``).
        bkv = bkv_c = min(_align(sliding_window + bq - 1, page_size), max_kv)
    elif sliding_window is not None:
        # Pages spanned by the keys of one query block.
        pages = _cdiv(sliding_window + bq - 1 + page_size - 1, page_size)
        bkv = min(pages * page_size, max_kv)
        bkv_c = min(2 * page_size, bkv)
    else:
        # Capped in tokens (not below a page) for large pages and many KV heads.
        bkv = min(32 * page_size, max(4096, page_size), max_kv)
        bkv_c = min(8 * page_size, max(1024, page_size), bkv)
    # The largest whole-page tile dividing the block: uneven widths (e.g. 640
    # keys) when max_model_len is short.
    while bkv % bkv_c:
        bkv_c -= page_size
    return BlockSizes(bq=bq, bkv=bkv, bkv_c=bkv_c)


def _bias_width(bs: BlockSizes) -> int:
    """Distances in a tile's bias window: ``bq`` rows x ``bkv_c`` keys."""
    return _align(bs.bkv_c + bs.bq - 1, 128)


def _hi_lo(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """bf16 ``(hi, lo)`` with ``hi + lo`` = ``x`` to about 2^-17 relative."""
    hi = x.astype(jnp.bfloat16)
    return hi, (x - hi.astype(jnp.float32)).astype(jnp.bfloat16)


def bias_operands(
    rel_states: jax.Array,
    rel_proj: jax.Array,
    pad: int,
    *,
    mask_row: bool = False,
    sliding_window: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``(lanes [T, Hq, K], table [K, E + 2 pad (+)])``, fp32 holding bf16
    values: one bf16 matmul of a token's lanes against a window of the table is
    its bias, with
    ``table[:, y]`` holding distance ``E - 1 + pad - y`` (zero outside
    ``[0, E)``, at least ``pad`` zero columns on either side). bf16 inputs make
    it exact (fp32 products and sums); others are split ``[hi, lo, hi]`` x
    ``[hi; hi; lo]``, exact to about 2^-16 relative. ``mask_row`` appends
    the mixed kernel's mask row (``masks_in_table``)."""
    rel_extent = rel_proj.shape[1]
    right = _align(rel_extent + 2 * pad, 128) - rel_extent - pad
    table = jnp.pad(rel_proj.astype(jnp.float32)[:, ::-1], ((0, 0), (pad, right)))
    if rel_states.dtype == rel_proj.dtype == jnp.bfloat16:
        lanes = rel_states.astype(jnp.float32)
    else:
        rs_hi, rs_lo = _hi_lo(rel_states.astype(jnp.float32))
        t_hi, t_lo = _hi_lo(table)
        lanes = jnp.concatenate([rs_hi, rs_lo, rs_hi], -1).astype(jnp.float32)
        table = jnp.concatenate([t_hi, t_hi, t_lo], 0).astype(jnp.float32)
    if mask_row:
        # A last row of _MASKED at the distances a query may not attend to
        # (the future and, with a window, past its end), zero elsewhere: the
        # mixed kernel multiplies it by a lane of ones.
        dist = rel_extent - 1 + pad - np.arange(table.shape[1])
        masked = dist < 0
        if sliding_window is not None:
            masked |= dist >= sliding_window
        row = np.where(masked, _MASKED, 0.0).astype(np.float32)[None]
        table = jnp.concatenate([table, jnp.asarray(row)], 0)
    return lanes, table


def exact_window_start(num_tokens: int, sliding_window: int | None) -> bool:
    """Whether the mixed kernel's window blocks start at their first key
    (wide buckets) rather than at its page (``_kernel``)."""
    return sliding_window is not None and num_tokens >= WIDE_MIXED_MIN_TOKENS


def masks_in_table(
    bs: BlockSizes,
    num_tokens: int,
    page_size: int,
    rel_extent: int,
    sliding_window: int | None,
) -> bool:
    """Whether the mixed kernel masks through the bias table's mask row, which
    needs all of:

    * a bucket that runs wide blocks (``WIDE_MIXED_MIN_TOKENS``). Decode
      buckets keep the explicit mask: their mixed call is nearly always empty,
      and the extra row only changed their programs (the decode step's other
      ops moved by +0.2 ms in the A/B);
    * every distance of a near tile inside the table: no window, or one that
      ends inside the bias extent;
    * no far tile holding a masked key: with a window, tiles of at least a
      page (its KV blocks start within a page of the window).
    """
    return num_tokens >= WIDE_MIXED_MIN_TOKENS and (
        sliding_window is None
        or (sliding_window <= rel_extent and bs.bkv_c >= page_size)
    )


def packed_kv(k: jax.Array, v: jax.Array) -> jax.Array:
    """``[T, Hkv, 1, D]`` u32: a bf16 (k, v) pair per word, k in the low half,
    the bits of a cache row ``[Hkv, 2, D]``. Unlike a concatenation of k and v,
    it needs no relayout of k and v from their lane-dense layout."""
    return (_bits(k) | _bits(v) << 16)[:, :, None, :]


def _bits(x):
    """The bits of ``x`` rounded to bf16, in the low half of a u32."""
    return lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16).astype(
        jnp.uint32
    )


def packed_rows(q: jax.Array, aux: jax.Array) -> jax.Array:
    """``[..., 128]`` u32: the bf16 query (low half) and auxiliary lanes (high
    half) of a row in one word, so one fusion writes and one DMA moves both.
    ``q`` is rounded to bf16 (the kernels' matmul operand); ``aux`` holds
    bf16 values (``bias_operands``, ``_bf16_pieces``)."""
    return _bits(q) | _bits(aux) << 16


def _unpack_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """fp32 ``(q, aux)`` of ``packed_rows`` words: each half placed in the high
    half of an fp32 word is its bf16 value."""
    q = lax.bitcast_convert_type(x << 16, jnp.float32)
    aux = lax.bitcast_convert_type(x & jnp.uint32(0xFFFF0000), jnp.float32)
    return q, aux


def _bf16_pieces(x: jax.Array) -> list[jax.Array]:
    """bf16 values summing to ``x``: ``x`` itself in bf16, else three, exact
    for ``|x|`` up to the bf16 maximum (an fp32 significand is three of 8
    bits; a non-finite ``x`` is the first)."""
    if x.dtype == jnp.bfloat16:
        return [x]
    x = x.astype(jnp.float32)
    pieces = []
    for _ in range(3):
        pieces.append(x.astype(jnp.bfloat16))
        x = x - pieces[-1].astype(jnp.float32)
        x = jnp.where(jnp.isfinite(x), x, 0.0)
    return pieces


def _sink(aux: jax.Array, num_rel: int, num_pieces: int) -> jax.Array:
    """``[rows, 1]`` sink of aux rows: its ``_bf16_pieces`` from lane
    ``num_rel`` on, summed in order (exact)."""
    total = aux
    for i in range(1, num_pieces):
        total = total + pltpu.roll(aux, aux.shape[1] - i, 1)
    lanes = lax.broadcasted_iota(jnp.int32, aux.shape, 1)
    return jnp.sum(jnp.where(lanes == num_rel, total, 0.0), axis=1, keepdims=True)


def _as_kv(ref, kv_dtype):
    """``ref`` viewed with the element type of the ``kv`` operand: u32 for the
    ``packed_kv`` words, else the bf16 ``[T, Hkv, 2, D]`` rows (interpret mode)."""
    return ref.bitcast(jnp.uint32) if kv_dtype == jnp.uint32 else ref


class _Copies:
    """DMAs started and waited together."""

    def __init__(self, copies):
        self.copies = tuple(copies)

    def start(self):
        for c in self.copies:
            c.start()

    def wait(self):
        for c in self.copies:
            c.wait()


def _with_rows(kernel, num_rows, *refs):
    """Calls ``kernel`` with its row operands (after the four scalar
    operands) grouped into one tuple."""
    kernel(*refs[:4], refs[4 : 4 + num_rows], *refs[4 + num_rows :])


def _kernel(
    # Scalar prefetch.
    kv_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    seq_range_ref,  # [2]: this call's sequences
    # Inputs.
    rows_hbm_refs,  # (qa,) ``packed_rows`` u32, or (q, aux) f32; [Hkv, G, T, 128]
    kv_hbm_ref,  # [T, Hkv, 2, D], or ``packed_kv`` [T, Hkv, 1, D] u32
    kv_cache_hbm_ref,  # [pages, page_size, Hkv, 2, D]
    rel_ref,  # [K, E + 2 pad (+)] f32, ``bias_operands``
    # Outputs.
    o_hbm_ref,  # [Hkv, G, T, D] f32
    out_cache_hbm_ref,  # aliases kv_cache_hbm_ref
    # Scratch.
    bkv_x2_ref,  # [2, bkv, Hkv, 2, D]
    bq_x2_ref,  # [2, Hkv, len(rows_hbm_refs), G, bq, 128]
    bo_x2_ref,  # [2, Hkv, G, bq, D] f32
    sems,  # DMA [4 (5), 2]: kv, q, o, kv write (, kv gap write)
    l_ref,  # [Hkv, G * bq, 128] f32
    m_ref,  # [Hkv, G * bq, 128] f32
    acc_ref,  # [Hkv, G * bq, D] f32
    sem_ids_ref,  # SMEM [3]: (bq, bkv, bo) buffer in use
    bo_ids_ref,  # SMEM [4]: (seq, block) of each bo buffer in flight
    upd_ids_ref,  # SMEM [8]: (seq, offset, size, buffer row) of each KV write
    *,
    sm_scale: float,
    sliding_window: int | None,
    rel_extent: int,
    table_pad: int,
    table_masks: bool,
    sink_pieces: int,
    bs: BlockSizes,
    interpret: bool,
):
    num_kv_heads, group, num_tokens, _ = rows_hbm_refs[0].shape
    packed = len(rows_hbm_refs) == 1
    head_dim = o_hbm_ref.shape[-1]
    _, page_size = kv_cache_hbm_ref.shape[:2]
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]
    pages_per_seq = num_page_indices // max_num_seqs
    num_rel, table_lanes = rel_ref.shape
    if table_masks:
        num_rel -= 1  # the mask row
    width = _bias_width(bs)
    bq, bkv, bkv_c = bs.bq, bs.bkv, bs.bkv_c
    bkv_p = bkv // page_size
    rows = group * bq
    kv_dtype = kv_cache_hbm_ref.dtype
    start_seq, end_seq = seq_range_ref[0], seq_range_ref[1]

    def seq_info(seq):
        q_start = cu_q_lens_ref[seq]
        q_len = cu_q_lens_ref[seq + 1] - q_start
        kv_len = kv_lens_ref[seq]
        return q_start, q_len, kv_len, kv_len - q_len

    def num_q_blocks(q_len):
        return _cdiv(q_len, bq)

    # Wide buckets read a query block's keys from its first window key; others
    # from that key's page, so their (mostly empty) calls keep a small body.
    exact_start = exact_window_start(num_tokens, sliding_window)
    # Pages a block's keys can span, from its first key.
    block_pages = _cdiv(bkv + page_size - 1, page_size)

    def kv_start(seq, bq_idx):
        """First key position read by query block ``bq_idx``."""
        if sliding_window is None:
            return 0
        _, _, _, ctx = seq_info(seq)
        first = jnp.maximum(ctx + bq_idx * bq - sliding_window + 1, 0)
        if exact_start:
            return first
        return first // page_size * page_size

    # ---- DMAs ----

    def kv_block(seq, bq_idx, bkv_idx):
        """(first position, rows from the cache, rows from ``kv``)."""
        q_start, q_len, kv_len, ctx = seq_info(seq)
        start = kv_start(seq, bq_idx) + bkv_idx * bkv
        left = kv_len - start
        left_cache = jnp.maximum(ctx - start, 0)
        n_cache = jnp.minimum(left_cache, bkv)
        n_new = jnp.minimum(bkv - n_cache, left - left_cache)
        return start, n_cache, n_new

    def fetch_kv(seq, bq_idx, bkv_idx, buf, *, wait):
        sem = sems.at[0, buf]
        vmem = bkv_x2_ref.at[buf]
        start, n_cache, n_new = kv_block(seq, bq_idx, bkv_idx)
        if wait:
            dst = vmem.at[pl.ds(0, n_cache + n_new)]
            pltpu.make_async_copy(dst, dst, sem).wait()
            return start, n_cache, n_new
        # The buffer's previous KV write must be done before it is refilled.
        wait_kv_write(buf)
        page0 = seq * pages_per_seq + start // page_size
        if exact_start:
            # Block row r is key ``start + r``: page i's rows land at
            # ``i * page_size - off``, the first page's from row ``off``.
            off = _nn_rem(start, page_size)
            for i in range(block_pages):
                idx = jnp.minimum(page0 + i, num_page_indices - 1)
                if i == 0:
                    src_row, dst_row = off, 0
                    sz = jnp.minimum(n_cache, page_size - off)
                else:
                    src_row, dst_row = 0, i * page_size - off
                    sz = jnp.clip(n_cache - dst_row, 0, page_size)
                pltpu.make_async_copy(
                    kv_cache_hbm_ref.at[page_indices_ref[idx], pl.ds(src_row, sz)],
                    vmem.at[pl.ds(dst_row, sz)],
                    sem,
                ).start()
        else:
            for i in range(bkv_p):
                sz = jnp.clip(n_cache - i * page_size, 0, page_size)
                idx = jnp.minimum(page0 + i, num_page_indices - 1)
                pltpu.make_async_copy(
                    kv_cache_hbm_ref.at[page_indices_ref[idx], pl.ds(0, sz)],
                    vmem.at[pl.ds(i * page_size, sz)],
                    sem,
                ).start()
        q_start, _, _, ctx = seq_info(seq)
        new_start = q_start + jnp.maximum(start - ctx, 0)
        pltpu.make_async_copy(
            kv_hbm_ref.at[pl.ds(new_start, n_new)],
            _as_kv(bkv_x2_ref, kv_hbm_ref.dtype).at[buf, pl.ds(n_cache, n_new)],
            sem,
        ).start()
        return start, n_cache, n_new

    def kv_write(seq, offset, size, row0, buf, *, wait):
        """Copies buffer rows ``[row0, row0 + size)`` to positions
        ``[offset, offset + size)`` of the sequence's pages."""
        sem = sems.at[3, buf]
        vmem = bkv_x2_ref.at[buf]
        if wait:
            dst = vmem.at[pl.ds(0, size)]
            pltpu.make_async_copy(dst, dst, sem).wait()
            return
        p_start = offset // page_size
        p_end = _cdiv(offset + size, page_size)
        page0 = seq * pages_per_seq + p_start

        def body(i, carry):
            left, skip, row = carry
            sz = jnp.minimum(page_size - skip, left)
            pltpu.make_async_copy(
                vmem.at[pl.ds(row, sz)],
                out_cache_hbm_ref.at[page_indices_ref[page0 + i], pl.ds(skip, sz)],
                sem,
            ).start()
            return left - sz, 0, row + sz

        lax.fori_loop(0, p_end - p_start, body, (size, offset % page_size, row0))

    def start_kv_write(seq, offset, size, row0, buf):
        upd_ids_ref[buf] = seq
        upd_ids_ref[buf + 2] = offset
        upd_ids_ref[buf + 4] = size
        upd_ids_ref[buf + 6] = row0
        kv_write(seq, offset, size, row0, buf, wait=False)

    def wait_kv_write(buf):
        size = upd_ids_ref[buf + 4]

        @pl.when(size > 0)
        def _():
            upd_ids_ref[buf + 4] = 0
            kv_write(
                upd_ids_ref[buf],
                upd_ids_ref[buf + 2],
                size,
                upd_ids_ref[buf + 6],
                buf,
                wait=True,
            )

    def gap_copy(seq, *, wait):
        """This step's K/V between the page of the last query block's first
        key and that key, straight to the cache. The block does not hold
        them, and a later call that reads from that page (``kv_start`` of a
        small bucket) must find them written."""
        q_start, q_len, _, ctx = seq_info(seq)
        start = kv_start(seq, num_q_blocks(q_len) - 1)
        g0 = jnp.maximum(ctx, start - _nn_rem(start, page_size))
        n = start - g0

        @pl.when(n > 0)
        def _():
            page = page_indices_ref[seq * pages_per_seq + _nn_div(g0, page_size)]
            copy = pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(q_start + g0 - ctx, n)],
                _as_kv(out_cache_hbm_ref, kv_hbm_ref.dtype).at[
                    page, pl.ds(_nn_rem(g0, page_size), n)
                ],
                sems.at[4, 0],
            )
            copy.wait() if wait else copy.start()

    def q_copy(seq, bq_idx, buf):
        q_start, q_len, _, _ = seq_info(seq)
        first = q_start + bq_idx * bq
        sz = jnp.minimum(bq, q_start + q_len - first)
        return _Copies(
            pltpu.make_async_copy(
                src.at[:, :, pl.ds(first, sz)],
                bq_x2_ref.at[buf, :, i, :, pl.ds(0, sz)],
                sems.at[1, buf],
            )
            for i, src in enumerate(rows_hbm_refs)
        )

    def o_copy(seq, bq_idx, buf):
        q_start, q_len, _, _ = seq_info(seq)
        first = q_start + bq_idx * bq
        sz = jnp.minimum(bq, q_start + q_len - first)
        src = bo_x2_ref.at[buf, :, :, pl.ds(0, sz)]
        dst = o_hbm_ref.at[:, :, pl.ds(first, sz)]
        return pltpu.make_async_copy(src, dst, sems.at[2, buf])

    def start_send_o(seq, bq_idx, buf):
        bo_ids_ref[buf] = seq
        bo_ids_ref[buf + 2] = bq_idx
        o_copy(seq, bq_idx, buf).start()

    def wait_send_o(buf, seq):
        old_seq = bo_ids_ref[buf]

        @pl.when(jnp.logical_and(start_seq <= old_seq, old_seq <= seq))
        def _():
            o_copy(old_seq, bo_ids_ref[buf + 2], buf).wait()

    # ---- Compute ----

    def load_kv(buf, kv_head, start, valid=None):
        """K, V ``[bkv_c, D]`` of buffer rows ``[start, start + bkv_c)``, the
        rows from ``valid`` on zeroed: stale VMEM, which may hold NaN."""
        if interpret:
            # The interpreter has no ref bitcast; same values.
            kv = bkv_x2_ref[buf, pl.ds(start, bkv_c), kv_head]
            if valid is not None:
                rows = lax.broadcasted_iota(jnp.int32, kv.shape, 0)
                kv = jnp.where(rows < valid, kv, jnp.zeros_like(kv))
            return kv[:, 0], kv[:, 1]
        packed = (
            bkv_x2_ref.bitcast(jnp.uint32).at[buf].reshape(bkv * num_kv_heads, head_dim)
        )
        if num_kv_heads == 1:
            kv = packed[pl.ds(start, bkv_c)]
        else:
            kv = packed[pl.ds(start * num_kv_heads + kv_head, bkv_c, num_kv_heads)]
        if valid is not None:
            rows = lax.broadcasted_iota(jnp.int32, kv.shape, 0)
            kv = jnp.where(rows < valid, kv, jnp.zeros_like(kv))
        k = pltpu.bitcast(kv.astype(jnp.uint16), kv_dtype)
        v = pltpu.bitcast((kv >> 16).astype(jnp.uint16), kv_dtype)
        return k, v

    def load_rows(buf, kv_head):
        """Query ``[G * bq, D]`` (bf16) and auxiliary ``[G * bq, A]`` rows."""
        if packed:
            q, aux = _unpack_rows(bq_x2_ref[buf, kv_head, 0].reshape(rows, 128))
        else:
            q, aux = (bq_x2_ref[buf, kv_head, i].reshape(rows, 128) for i in range(2))
        return q.astype(kv_dtype), aux

    def bias_window(q0, k0):
        """The bias table's window of a tile: lane u holds distance
        q0 - k0 + bq - 1 - u."""
        top = rel_extent - 1 + table_pad  # distance at table lane 0
        # Windows that would leave the table lie in its zero padding: clamp.
        y0 = jnp.clip(top - (q0 - k0 + bq - 1), 0, table_lanes - width)
        # Rotated in fp32: rotating the bf16 table gave wrong windows on
        # tpu7x (an fp32 rotation and a bf16 cast of the window do not).
        window = pltpu.roll(rel_ref[...], (table_lanes - y0) % table_lanes, 1)
        return window[:, :width].astype(jnp.bfloat16)

    def bias_tile(rel_states, window):
        """``rel_states[r] @ rel_proj[:, q0 + t(r) - k0 - j]`` as ``[rows,
        bkv_c]`` for rows of whole heads, zero for distances outside
        ``[0, E)``."""
        g = jnp.dot(
            rel_states.astype(jnp.bfloat16), window, preferred_element_type=jnp.float32
        )
        if bq > 1:
            # Row t of each head needs lanes j + bq - 1 - t: roll it by t - bq + 1.
            g = jnp.concatenate(
                [
                    pltpu.roll(
                        g[h * bq : (h + 1) * bq],
                        width - bq + 1,
                        1,
                        stride=1,
                        stride_axis=0,
                    )
                    for h in range(g.shape[0] // bq)
                ],
                axis=0,
            )
        return g[:, :bkv_c]

    # Wide blocks attend head by head: every head's scores first, then each
    # head's softmax and PV, so the MXU computes the next heads' scores
    # while the VPU and XLU work on one head's (one chain of the whole block
    # left every unit under half busy). Smaller buckets keep one chain:
    # their mixed call is mostly empty and a larger body costs every call.
    heads_per_chain = 1 if num_tokens >= WIDE_MIXED_MIN_TOKENS else group

    def scores_tile(q, aux, k, window, *, q0, k0, kv_end):
        """Scores, with bias (``window`` of near tiles) and masks, of rows of
        whole heads."""
        s = lax.dot_general(
            q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        s = s * sm_scale
        if table_masks:
            # Far tiles hold no masked key; near ones mask through the bias:
            # the sink's lane, replaced by ones, meets the table's mask row.
            if window is not None:
                lanes = lax.broadcasted_iota(jnp.int32, aux.shape, 1)
                ones = jnp.where(lanes == num_rel, 1.0, aux)
                s = s + bias_tile(ones[:, : num_rel + 1], window)
        else:
            if window is not None:
                s = s + bias_tile(aux[:, :num_rel], window)
            q_pos = q0 + lax.broadcasted_iota(jnp.int32, s.shape, 0) % bq
            k_pos = k0 + lax.broadcasted_iota(jnp.int32, s.shape, 1)
            mask = (k_pos <= q_pos) & (k_pos < kv_end)
            if sliding_window is not None:
                mask &= k_pos > q_pos - sliding_window
            s = jnp.where(mask, s, _NEG)
        return s

    def attend_tile(q, aux, k, v, kv_head, *, q0, k0, kv_end, near):
        """Online-softmax update of one (query block, KV tile)."""
        window = bias_window(q0, k0) if near else None
        n = heads_per_chain * bq
        scores = [
            scores_tile(
                q[r : r + n], aux[r : r + n], k, window, q0=q0, k0=k0, kv_end=kv_end
            )
            for r in range(0, rows, n)
        ]
        if not table_masks:
            v_pos = k0 + lax.broadcasted_iota(jnp.int32, v.shape, 0)
            v = jnp.where(v_pos < kv_end, v, jnp.zeros_like(v))
        for i, s in enumerate(scores):
            r = pl.ds(i * n, n)
            m_prev = m_ref[kv_head, r]
            m_curr = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            p = jnp.exp(s - m_curr[:, :1])
            alpha = jnp.exp(m_prev - m_curr)
            m_ref[kv_head, r] = m_curr
            l_ref[kv_head, r] = alpha * l_ref[kv_head, r] + jnp.sum(
                p, axis=1, keepdims=True
            )
            pv = jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)
            acc_ref[kv_head, r] = alpha[:, :1] * acc_ref[kv_head, r] + pv

    def process_seq(seq):
        q_start, q_len, kv_len, ctx = seq_info(seq)
        n_bq = num_q_blocks(q_len)

        def next_ids(bq_idx, bkv_idx, n_bkv):
            nxt_bkv = bkv_idx + 1
            last_bkv = nxt_bkv == n_bkv
            nxt_bq = lax.select(last_bkv, bq_idx + 1, bq_idx)
            last_bq = nxt_bq == n_bq
            return (
                lax.select(last_bq, seq + 1, seq),
                lax.select(last_bq, 0, nxt_bq),
                lax.select(last_bkv, 0, nxt_bkv),
            )

        @pl.loop(0, n_bq)
        def _(bq_idx):
            q_buf = sem_ids_ref[0]
            nxt_bq = bq_idx + 1
            nxt_seq = lax.select(nxt_bq == n_bq, seq + 1, seq)
            nxt_bq = lax.select(nxt_bq == n_bq, 0, nxt_bq)

            @pl.when(nxt_seq < end_seq)
            def _():
                sem_ids_ref[0] = 1 - q_buf
                q_copy(nxt_seq, nxt_bq, 1 - q_buf).start()

            q_copy(seq, bq_idx, q_buf).wait()
            if exact_start:

                @pl.when(bq_idx == n_bq - 1)
                def _():
                    gap_copy(seq, wait=False)

            q0 = ctx + bq_idx * bq
            kv_end = jnp.minimum(kv_len, q0 + bq)
            start0 = kv_start(seq, bq_idx)
            n_bkv = _cdiv(kv_end - start0, bkv)
            for h in range(num_kv_heads):
                _, aux = load_rows(q_buf, h)
                sink = _sink(aux, num_rel, sink_pieces)
                m_ref[h] = jnp.broadcast_to(sink, m_ref.shape[1:])
                l_ref[h] = jnp.ones(l_ref.shape[1:], jnp.float32)
                acc_ref[h] = jnp.zeros(acc_ref.shape[1:], jnp.float32)

            @pl.loop(0, n_bkv)
            def _(bkv_idx):
                kv_buf = sem_ids_ref[1]
                n_seq, n_bq_idx, n_bkv_idx = next_ids(bq_idx, bkv_idx, n_bkv)

                @pl.when(n_seq < end_seq)
                def _():
                    sem_ids_ref[1] = 1 - kv_buf
                    fetch_kv(n_seq, n_bq_idx, n_bkv_idx, 1 - kv_buf, wait=False)

                start, n_cache, n_new = fetch_kv(
                    seq, bq_idx, bkv_idx, kv_buf, wait=True
                )

                @pl.when(jnp.logical_and(n_new > 0, bq_idx == n_bq - 1))
                def _():
                    start_kv_write(seq, start + n_cache, n_new, n_cache, kv_buf)

                n_tiles = _cdiv(jnp.minimum(kv_end - start, bkv), bkv_c)
                # Far tiles (every distance >= E) carry no bias.
                n_far = jnp.clip((q0 - rel_extent - start + 1) // bkv_c, 0, n_tiles)

                def tiles(lo, hi, near):
                    @pl.loop(lo, hi)
                    def _(tile):
                        for h in range(num_kv_heads):
                            # Far tiles end before kv_end.
                            valid = kv_end - start - tile * bkv_c
                            k, v = load_kv(
                                kv_buf,
                                h,
                                tile * bkv_c,
                                valid if near and table_masks else None,
                            )
                            attend_tile(
                                *load_rows(q_buf, h),
                                k,
                                v,
                                h,
                                q0=q0,
                                k0=start + tile * bkv_c,
                                kv_end=kv_end,
                                near=near,
                            )

                tiles(0, n_far, near=False)
                tiles(n_far, n_tiles, near=True)

            o_buf = sem_ids_ref[2]
            sem_ids_ref[2] = 1 - o_buf
            wait_send_o(o_buf, seq)
            for h in range(num_kv_heads):
                out = acc_ref[h] / l_ref[h][:, :1]
                bo_x2_ref[o_buf, h] = out.reshape(group, bq, head_dim)
            start_send_o(seq, bq_idx, o_buf)
            if exact_start:

                @pl.when(bq_idx == n_bq - 1)
                def _():
                    gap_copy(seq, wait=True)

    sem_ids_ref[0] = sem_ids_ref[1] = sem_ids_ref[2] = 0
    for i in range(4):
        bo_ids_ref[i] = -1
    for i in range(8):
        upd_ids_ref[i] = 0

    @pl.when(start_seq < end_seq)
    def _():
        q_copy(start_seq, 0, 0).start()
        fetch_kv(start_seq, 0, 0, 0, wait=False)

        @pl.loop(start_seq, end_seq)
        def _(seq):
            process_seq(seq)

        for buf in range(2):
            wait_send_o(buf, end_seq - 1)
            wait_kv_write(buf)

    # Rows past the last request are padding: zeros, as the XLA reference.
    total = cu_q_lens_ref[end_seq]
    zeros = bo_x2_ref.at[0]
    zeros[...] = jnp.zeros(zeros.shape, zeros.dtype)

    def pad_copy(i):
        sz = jnp.minimum(bq, num_tokens - total - i * bq)
        return pltpu.make_async_copy(
            zeros.at[:, :, pl.ds(0, sz)],
            o_hbm_ref.at[:, :, pl.ds(total + i * bq, sz)],
            sems.at[2, 0],
        )

    num_pad = _cdiv(num_tokens - total, bq)
    pl.loop(0, num_pad)(lambda i: pad_copy(i).start())
    pl.loop(0, num_pad)(lambda i: pad_copy(i).wait())


def _decode_kernel(
    # Scalar prefetch.
    kv_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    seq_range_ref,  # [2]: this call's sequences, all one-token decodes
    # Inputs.
    rows_hbm_refs,  # (qa,) ``packed_rows`` u32, or (q, aux) f32; [Hkv, G, T, 128]
    kv_hbm_ref,  # [T, Hkv, 2, D], or ``packed_kv`` [T, Hkv, 1, D] u32
    kv_cache_hbm_ref,  # [pages, page_size, Hkv, 2, D]
    rel_ref,  # [K, E + 2 pad (+)] f32, ``bias_operands``
    # Outputs.
    o_hbm_ref,  # [Hkv, G, T, D] f32
    out_cache_hbm_ref,  # aliases kv_cache_hbm_ref
    # Scratch.
    kv_ref,  # [2, n, bkv, Hkv, 2, D]
    q_ref,  # [2, n, Hkv, len(rows_hbm_refs), 8, 128]: rows are heads, padded to 8
    o_ref,  # [n, Hkv, G, D] f32
    s_ref,  # [n, Hkv, 8, bkv] f32 scores
    sems,  # DMA [4, 2]: kv, q, o, kv write
    *,
    sm_scale: float,
    sliding_window: int | None,
    rel_extent: int,
    table_pad: int,
    table_masks: bool,
    sink_pieces: int,
    bs: BlockSizes,
    interpret: bool,
):
    """Decode tokens, ``n = bs.seqs`` sequences per step: their straight-line
    code is independent, so the scheduler overlaps their latency chains. Each
    sequence's keys are one KV block, attended in two passes (scores and their
    max, then probabilities, sum and PV), so the only cross-lane reductions are
    one max and one sum per sequence; the bias of every table distance is formed
    once per sequence and each tile takes its window by a lane rotation."""
    num_kv_heads, group, _, _ = rows_hbm_refs[0].shape
    packed = len(rows_hbm_refs) == 1
    head_dim = o_hbm_ref.shape[-1]
    page_size = kv_cache_hbm_ref.shape[1]
    max_num_seqs = kv_lens_ref.shape[0]
    pages_per_seq = page_indices_ref.shape[0] // max_num_seqs
    num_rel, table_lanes = rel_ref.shape
    if table_masks:
        num_rel -= 1  # the mixed kernel's mask row; this kernel masks itself
    width = _bias_width(bs)
    bkv, bkv_c, n = bs.bkv, bs.bkv_c, bs.seqs
    assert bkv_c % 128 == 0, bkv_c
    heads = q_ref.shape[4]
    kv_dtype = kv_cache_hbm_ref.dtype
    start_seq, end_seq = seq_range_ref[0], seq_range_ref[1]
    num_steps = _nn_cdiv(end_seq - start_seq, n)
    top = rel_extent - 1 + table_pad  # distance at table lane 0

    def info(seq):
        """(live, q index, position, first key read) of sequence ``seq``."""
        s = jnp.minimum(seq, max_num_seqs - 1)
        pos = kv_lens_ref[s] - 1
        first = 0
        if sliding_window is not None:
            first = jnp.maximum(pos - sliding_window + 1, 0)
        return seq < end_seq, s, cu_q_lens_ref[s], pos, first

    def step_tiles(seq0):
        """Tiles the step of sequences ``[seq0, seq0 + n)`` computes."""
        if bkv == bkv_c:
            return 1  # one block, one tile
        n_tiles = 0
        for slot in range(n):
            live, _, _, p, f = info(seq0 + slot)
            n_tiles = jnp.maximum(
                n_tiles, jnp.where(live, _nn_cdiv(p + 1 - f, bkv_c), 0)
            )
        return n_tiles

    def q_copy(seq, slot, buf):
        _, _, qi, _, _ = info(seq)
        return _Copies(
            pltpu.make_async_copy(
                src.at[:, :, qi],
                q_ref.at[buf, slot, :, i, pl.ds(0, group)],
                sems.at[1, buf],
            )
            for i, src in enumerate(rows_hbm_refs)
        )

    num_page_indices = page_indices_ref.shape[0]
    assert bkv % page_size == 0, (bkv, page_size)
    bkv_p = bkv // page_size
    # A window block starts at the window's first key, mid-page: its keys
    # span one page more than the block.
    window_pages = _cdiv(bkv + page_size - 1, page_size)
    # Page DMAs per loop step of a full-attention block, straight-line so their
    # scalar work overlaps: the whole block when short, else 8 pages (one tile
    # at 128-token pages). Window blocks have their own (``window_pages``).
    dma_group = bkv_p if bkv_p <= 16 else max(g for g in range(1, 9) if bkv_p % g == 0)

    def fetch(seq, slot, buf):
        live, s, qi, pos, first = info(seq)

        @pl.when(live)
        def _():
            q_copy(seq, slot, buf).start()
            n_cache = pos - first
            page0 = s * pages_per_seq + _nn_div(first, page_size)

            def window_pages_copy():
                # Block row r is key ``first + r``: page j's rows land at
                # ``j * page_size - off``, the first page's from row ``off``.
                off = _nn_rem(first, page_size)
                for j in range(window_pages):
                    idx = page0 + j
                    if j == window_pages - 1 or window_pages > pages_per_seq:
                        idx = jnp.minimum(idx, num_page_indices - 1)
                    if j == 0:
                        src_row, dst_row = off, 0
                        sz = jnp.minimum(n_cache, page_size - off)
                    else:
                        src_row, dst_row = 0, j * page_size - off
                        sz = jnp.clip(n_cache - dst_row, 0, page_size)
                    pltpu.make_async_copy(
                        kv_cache_hbm_ref.at[page_indices_ref[idx], pl.ds(src_row, sz)],
                        kv_ref.at[buf, slot, pl.ds(dst_row, sz)],
                        sems.at[0, buf],
                    ).start()

            # Short full blocks: one group, sizes per page.
            def pages(g, carry):
                for j in range(dma_group):
                    i = g * dma_group + j
                    sz = jnp.clip(n_cache - i * page_size, 0, page_size)
                    idx = jnp.minimum(page0 + i, num_page_indices - 1)
                    pltpu.make_async_copy(
                        kv_cache_hbm_ref.at[page_indices_ref[idx], pl.ds(0, sz)],
                        kv_ref.at[buf, slot, pl.ds(i * page_size, sz)],
                        sems.at[0, buf],
                    ).start()
                return carry

            if sliding_window is not None:
                window_pages_copy()
            elif dma_group == bkv_p:
                pages(0, 0)
            else:
                # Whole pages need no per-page size: groups of them, then the
                # last few one by one, then the partial page.
                def page(i, size=page_size):
                    pltpu.make_async_copy(
                        kv_cache_hbm_ref.at[
                            page_indices_ref[page0 + i], pl.ds(0, size)
                        ],
                        kv_ref.at[buf, slot, pl.ds(i * page_size, size)],
                        sems.at[0, buf],
                    ).start()

                def group(g, carry):
                    for j in range(dma_group):
                        page(g * dma_group + j)
                    return carry

                def one(i, carry):
                    page(i)
                    return carry

                n_full = _nn_div(n_cache, page_size)
                n_groups = _nn_div(n_full, dma_group)
                lax.fori_loop(0, n_groups, group, 0)
                lax.fori_loop(n_groups * dma_group, n_full, one, 0)
                page(n_full, n_cache - n_full * page_size)
            pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(qi, 1)],
                _as_kv(kv_ref, kv_hbm_ref.dtype).at[buf, slot, pl.ds(n_cache, 1)],
                sems.at[0, buf],
            ).start()

    def zero_tail(buf, slot, valid, end):
        """Zeros block rows ``[valid, end)``: their probabilities are 0, and
        0 * (stale VMEM) could be NaN, so V needs no mask. Rows below ``valid``
        are never read or written: the slots share a DMA semaphore, so some of
        them may still be landing."""
        if interpret:
            rows = lax.broadcasted_iota(jnp.int32, kv_ref.shape[2:], 0)
            kv_ref[buf, slot] = jnp.where(rows < valid, kv_ref[buf, slot], 0)
            return
        packed = (
            kv_ref.bitcast(jnp.uint32)
            .at[buf, slot]
            .reshape(bkv * num_kv_heads, head_dim)
        )
        valid, end = valid * num_kv_heads, end * num_kv_heads
        # The vreg holding row ``valid``, inside the block when it is full.
        r0 = jnp.minimum(valid - _nn_rem(valid, 8), bkv * num_kv_heads - 8)
        r0 = pl.multiple_of(r0, 8)
        rows = r0 + lax.broadcasted_iota(jnp.int32, (8, head_dim), 0)
        pltpu.store(
            packed.at[pl.ds(r0, 8)],
            jnp.zeros((8, head_dim), jnp.uint32),
            mask=rows >= valid,
        )
        n_zero = jnp.maximum(_nn_div(end - r0, 8) - 1, 0)  # whole vregs after r0's

        def zero(i, carry, size):
            packed[pl.ds(pl.multiple_of(r0 + 8 + i * 8, 8), size)] = jnp.zeros(
                (size, head_dim), jnp.uint32
            )
            return carry

        n_big = _nn_div(n_zero, 8)
        lax.fori_loop(0, n_big, lambda i, c: zero(8 * i, c, 64), 0)
        lax.fori_loop(n_big * 8, n_zero, lambda i, c: zero(i, c, 8), 0)

    def wait_fetch(seq, slot, buf, n_tiles):
        live, s, qi, pos, first = info(seq)

        @pl.when(live)
        def _():
            q_copy(seq, slot, buf).wait()
            rows = kv_ref.at[buf, slot, pl.ds(0, pos - first + 1)]
            pltpu.make_async_copy(rows, rows, sems.at[0, buf]).wait()
            # This step's K/V straight to the cache: nothing here reads it there.
            page = page_indices_ref[s * pages_per_seq + _nn_div(pos, page_size)]
            pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(qi, 1)],
                _as_kv(out_cache_hbm_ref, kv_hbm_ref.dtype).at[
                    page, pl.ds(_nn_rem(pos, page_size), 1)
                ],
                sems.at[3, 0],
            ).start()
            zero_tail(buf, slot, pos - first + 1, n_tiles * bkv_c)

    def o_copy(seq, slot):
        _, _, qi, _, _ = info(seq)
        return pltpu.make_async_copy(
            o_ref.at[slot], o_hbm_ref.at[:, :, qi], sems.at[2, 0]
        )

    def out_dma(seq, slot, *, wait):
        @pl.when(seq < end_seq)
        def _():
            copy = o_copy(seq, slot)
            copy.wait() if wait else copy.start()

    def wait_out(seq0):
        for slot in range(n):
            out_dma(seq0 + slot, slot, wait=True)

    def load_kv(buf, slot, kv_head, start):
        """K, V ``[bkv_c, D]`` of block rows ``[start, start + bkv_c)``."""
        if interpret:
            # The interpreter has no ref bitcast; same values.
            kv = kv_ref[buf, slot, pl.ds(start, bkv_c), kv_head]
            return kv[:, 0], kv[:, 1]
        packed = (
            kv_ref.bitcast(jnp.uint32)
            .at[buf, slot]
            .reshape(bkv * num_kv_heads, head_dim)
        )
        if num_kv_heads == 1:
            kv = packed[pl.ds(start, bkv_c)]
        else:
            kv = packed[pl.ds(start * num_kv_heads + kv_head, bkv_c, num_kv_heads)]
        k = pltpu.bitcast(kv.astype(jnp.uint16), kv_dtype)
        v = pltpu.bitcast((kv >> 16).astype(jnp.uint16), kv_dtype)
        return k, v

    def chunk_reduce(op, acc, x):
        for c in range(bkv_c // 128):
            acc = op(acc, x[:, c * 128 : (c + 1) * 128])
        return acc

    def compute(seq0, buf, n_tiles, n_live):
        """Outputs of the step's first ``n_live`` slots."""
        units = [(slot, h) for slot in range(n_live) for h in range(num_kv_heads)]
        pos, first = [], []
        for slot in range(n_live):
            _, _, _, p, f = info(seq0 + slot)
            pos.append(p)
            first.append(f)
        if packed:
            rows = {u: _unpack_rows(q_ref[buf, u[0], u[1], 0]) for u in units}
            q = {u: rows[u][0].astype(kv_dtype) for u in units}
            aux = {u: rows[u][1] for u in units}
        else:
            q = {u: q_ref[buf, u[0], u[1], 0].astype(kv_dtype) for u in units}
            aux = {u: q_ref[buf, u[0], u[1], 1] for u in units}
        if sink_pieces == 1:
            sink = {u: aux[u][:, num_rel : num_rel + 1] for u in units}
        else:
            sink = {u: _sink(aux[u], num_rel, sink_pieces) for u in units}
        table = (rel_ref[:num_rel] if table_masks else rel_ref[...]).astype(
            jnp.bfloat16
        )
        # One matmul for every unit's bias: the table is pushed to the MXU once.
        all_bias = jnp.dot(
            jnp.concatenate([aux[u][:, :num_rel] for u in units], 0).astype(
                jnp.bfloat16
            ),
            table,
            preferred_element_type=jnp.float32,
        )
        bias = {u: all_bias[i * heads : (i + 1) * heads] for i, u in enumerate(units)}

        def scores_tile(tile, ms):
            out = []
            for u, m in zip(units, ms):
                slot, h = u
                k0 = first[slot] + tile * bkv_c
                k, _ = load_kv(buf, slot, h, tile * bkv_c)
                s = lax.dot_general(
                    q[u],
                    k,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                # Lane j of the window is distance pos - k0 - j; windows that
                # would leave the table lie in its zero padding, so clamp.
                y0 = jnp.clip(top - (pos[slot] - k0), 0, table_lanes - width)
                window = pltpu.roll(bias[u], _nn_rem(table_lanes - y0, table_lanes), 1)
                s = s * sm_scale + window[:, :bkv_c]
                k_pos = k0 + lax.broadcasted_iota(jnp.int32, s.shape, 1)
                mask = k_pos <= pos[slot]
                if sliding_window is not None:
                    mask &= k_pos > pos[slot] - sliding_window
                s = jnp.where(mask, s, _NEG)
                s_ref[slot, h, :, pl.ds(pl.multiple_of(tile * bkv_c, 128), bkv_c)] = s
                out.append(chunk_reduce(jnp.maximum, m, s))
            return tuple(out)

        def weights_tile(tile, carry):
            out = []
            for u, mb, (denom, acc) in zip(units, mbs, carry):
                slot, h = u
                # Rows past the keys are zeros (``zero_tail``): no V mask.
                _, v = load_kv(buf, slot, h, tile * bkv_c)
                start = pl.multiple_of(tile * bkv_c, 128)
                p = jnp.exp(s_ref[slot, h, :, pl.ds(start, bkv_c)] - mb)
                pv = jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)
                out.append((chunk_reduce(jnp.add, denom, p), acc + pv))
            return tuple(out)

        def tiles(body, init):
            """``body`` over tiles ``[0, n_tiles)``, two per loop step."""
            if bkv == bkv_c:  # n_tiles is 1
                return body(0, init)
            carry = lax.fori_loop(
                0,
                _nn_div(n_tiles, 2),
                lambda i, c: body(2 * i + 1, body(2 * i, c)),
                init,
            )
            return lax.cond(
                _nn_rem(n_tiles, 2) == 1,
                lambda c: body(n_tiles - 1, c),
                lambda c: c,
                carry,
            )

        neg = jnp.full((heads, 128), _NEG, jnp.float32)
        ms = tiles(scores_tile, tuple(neg for _ in units))
        ms = [
            jnp.maximum(jnp.max(m, axis=1, keepdims=True), sink[u])
            for u, m in zip(units, ms)
        ]
        mbs = [
            jnp.concatenate([jnp.broadcast_to(m, (heads, 128))] * (bkv_c // 128), 1)
            for m in ms
        ]
        zero = (
            jnp.zeros((heads, 128), jnp.float32),
            jnp.zeros((heads, head_dim), jnp.float32),
        )
        carry = tiles(weights_tile, tuple(zero for _ in units))
        return {
            u: acc / (jnp.sum(denom, axis=1, keepdims=True) + jnp.exp(sink[u] - m))
            for u, m, (denom, acc) in zip(units, ms, carry)
        }

    # Slot counts with a compute body of their own: one (a lone decode, the
    # commonest partial step) and n. Each extra body grows the kernel's code,
    # which costs every call of it in the served program.
    widths = sorted({0, 1, n})

    def compute_width(step, seq0, buf, n_tiles, live, lo, hi):
        """Writes the step's outputs to ``o_ref`` from the ``hi``-slot body when
        ``lo < live <= hi``."""

        @pl.when(jnp.logical_and(lo < live, live <= hi))
        def _():
            out = compute(seq0, buf, n_tiles, hi)

            # Only the stores wait for the previous step's output copies.
            @pl.when(step > 0)
            def _():
                wait_out(seq0 - n)

            for (slot, h), o in out.items():
                o_ref[slot, h] = o[:group]

    @pl.when(start_seq < end_seq)
    def _():
        for slot in range(n):
            fetch(start_seq + slot, slot, 0)

        @pl.loop(0, num_steps)
        def _(step):
            buf = _nn_rem(step, 2)
            seq0 = start_seq + step * n

            @pl.when(step + 1 < num_steps)
            def _():
                for slot in range(n):
                    fetch(seq0 + n + slot, slot, 1 - buf)

            n_tiles = step_tiles(seq0)
            for slot in range(n):
                wait_fetch(seq0 + slot, slot, buf, n_tiles)

            # Only the last step can have dead slots: its live ones run in the
            # smallest straight-line body that holds them.
            live = jnp.minimum(end_seq - seq0, n)
            for lo, hi in zip(widths[:-1], widths[1:]):
                compute_width(step, seq0, buf, n_tiles, live, lo, hi)

            for slot in range(n):
                out_dma(seq0 + slot, slot, wait=False)

        wait_out(start_seq + (num_steps - 1) * n)

        @pl.loop(start_seq, end_seq)
        def _(seq):
            row = out_cache_hbm_ref.at[0, pl.ds(0, 1)]
            pltpu.make_async_copy(row, row, sems.at[3, 0]).wait()


def _call(
    rows,
    kv,
    kv_cache,
    rel,
    kv_lens,
    page_indices,
    cu_q_lens,
    seq_range,
    out=None,
    *,
    sm_scale,
    sliding_window,
    rel_extent,
    table_pad,
    table_masks,
    sink_pieces,
    bs: BlockSizes,
    interpret=False,
):
    """One kernel call; ``out`` (the previous call's output, updated in place)
    or a new output."""
    scalars = [kv_lens, page_indices, cu_q_lens, seq_range]
    kernel_fn = _decode_kernel if bs.decode else _kernel
    scratch = _scratch(rows, kv_cache, bs, sliding_window)
    body = functools.partial(
        kernel_fn,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        rel_extent=rel_extent,
        table_pad=table_pad,
        table_masks=table_masks,
        sink_pieces=sink_pieces,
        bs=bs,
        interpret=bool(interpret),
    )
    body = functools.partial(_with_rows, body, len(rows))
    name = f"inkling2_rel_sink_attn_{'d' if bs.decode else 'm'}_bkv{bs.bkv}"
    vmem = None if interpret else _vmem_limit(scratch, bs, rows[0].shape[1])
    inputs = [*rows, kv, kv_cache, rel]
    return _pallas(
        body, name, scalars, inputs, out, scratch, vmem, sliding_window, interpret
    )


def _scratch(rows, kv_cache, bs: BlockSizes, sliding_window):
    """Scratch shapes of one kernel (``_decode_kernel`` or ``_kernel``)."""
    num_kv_heads, group, num_tokens, head_dim = rows[0].shape
    num_rows, rows_dtype = len(rows), rows[0].dtype
    if bs.decode:
        heads = _align(group, 8)
        scratch = [
            pltpu.VMEM((2, bs.seqs, bs.bkv, *kv_cache.shape[2:]), kv_cache.dtype),
            pltpu.VMEM((2, bs.seqs, num_kv_heads, num_rows, heads, 128), rows_dtype),
            pltpu.VMEM((bs.seqs, num_kv_heads, group, head_dim), jnp.float32),
            pltpu.VMEM((bs.seqs, num_kv_heads, heads, bs.bkv), jnp.float32),
            pltpu.SemaphoreType.DMA((4, 2)),
        ]
    else:
        exact_start = exact_window_start(num_tokens, sliding_window)
        q_rows = group * bs.bq
        scratch = [
            pltpu.VMEM((2, bs.bkv, *kv_cache.shape[2:]), kv_cache.dtype),
            pltpu.VMEM((2, num_kv_heads, num_rows, group, bs.bq, 128), rows_dtype),
            pltpu.VMEM((2, num_kv_heads, group, bs.bq, head_dim), jnp.float32),
            # The gap write (``gap_copy``) of wide window blocks has a fifth.
            pltpu.SemaphoreType.DMA((5 if exact_start else 4, 2)),
            pltpu.VMEM((num_kv_heads, q_rows, 128), jnp.float32),
            pltpu.VMEM((num_kv_heads, q_rows, 128), jnp.float32),
            pltpu.VMEM((num_kv_heads, q_rows, head_dim), jnp.float32),
            pltpu.SMEM((3,), jnp.int32),
            pltpu.SMEM((4,), jnp.int32),
            pltpu.SMEM((8,), jnp.int32),
        ]
    return scratch


def _pallas(
    body, name, scalars, inputs, out, scratch, vmem_limit, sliding_window, interpret
):
    """The ``pallas_call`` of a kernel body; ``inputs`` are the row operands,
    kv, the KV cache and the bias table."""
    q, kv_cache = inputs[0], inputs[-2]
    num_kv_heads, group, num_tokens, head_dim = q.shape
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [hbm] * (len(inputs) - 1) + [pl.BlockSpec(memory_space=pltpu.VMEM)]
    aliases = {len(scalars) + len(inputs) - 2: 1}
    if out is not None:
        # The previous call's output, aliased to this one's; the body never reads it.
        aliases[len(scalars) + len(inputs)] = 0
        inputs.append(out)
        body = functools.partial(_drop_ref, body, len(scalars) + len(inputs) - 1)
    if sliding_window is not None:
        name += f"_sw{sliding_window}"
    kernel = pl.pallas_call(
        body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            in_specs=in_specs + [hbm] * (len(inputs) - len(in_specs)),
            out_specs=[hbm, hbm],
            grid=(1,),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(
                (num_kv_heads, group, num_tokens, head_dim), jnp.float32
            ),
            jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
        ],
        input_output_aliases=aliases,
        name=name,
        interpret=interpret,
    )
    return kernel(*scalars, *inputs)


def _merged_kernel(n_dscratch, num_rows, decode_body, mixed_body, *refs):
    """``_decode_kernel`` then ``_kernel`` in one call. Scalars: kv_lens,
    page_indices, cu_q_lens, then each kernel's sequence range; the inputs and
    outputs are shared, the scratch is the decode kernel's then the mixed one's."""
    shared, range_d, range_m = refs[:3], refs[3], refs[4]
    rows = refs[5 : 5 + num_rows]
    io, scratch = refs[5 + num_rows : 10 + num_rows], refs[10 + num_rows :]
    decode_body(*shared, range_d, rows, *io, *scratch[:n_dscratch])
    mixed_body(*shared, range_m, rows, *io, *scratch[n_dscratch:])


def _call_merged(
    rows,
    kv,
    kv_cache,
    rel,
    kv_lens,
    page_indices,
    cu_q_lens,
    range_d,
    range_m,
    *,
    decode_bs: BlockSizes,
    mixed_bs: BlockSizes,
    interpret=False,
    **kw,
):
    """The decode and the mixed kernel as one call, for buckets of fewer than
    ``WIDE_MIXED_MIN_TOKENS`` tokens. In the decode buckets among them the
    mixed kernel's sequence range is nearly always empty, and as a call of its
    own it still paid a call's fixed time (~0.8 us) per attention layer."""
    kw = dict(kw, interpret=bool(interpret))
    dscratch = _scratch(rows, kv_cache, decode_bs, kw["sliding_window"])
    mscratch = _scratch(rows, kv_cache, mixed_bs, kw["sliding_window"])
    body = functools.partial(
        _merged_kernel,
        len(dscratch),
        len(rows),
        functools.partial(_decode_kernel, bs=decode_bs, **kw),
        functools.partial(_kernel, bs=mixed_bs, **kw),
    )
    scratch = dscratch + mscratch
    group = rows[0].shape[1]
    vmem = None if interpret else _vmem_limit(scratch, decode_bs, group, mixed_bs)
    return _pallas(
        body,
        f"inkling2_rel_sink_attn_dm_bkv{decode_bs.bkv}",
        [kv_lens, page_indices, cu_q_lens, range_d, range_m],
        [*rows, kv, kv_cache, rel],
        None,
        scratch,
        vmem,
        kw["sliding_window"],
        interpret,
    )


# Room for the kernel's own temporaries (score and bias tiles) beyond its scratch.
_VMEM_TEMP_BYTES = 8 << 20


def _vmem_limit(scratch, bs: BlockSizes, group: int, *more: BlockSizes) -> int:
    """The scoped VMEM a call reserves: its scratch plus the temporaries of its
    kernel (of the largest one, for a call that runs the kernels of ``bs`` and
    ``more`` in turn). Not the whole VMEM: that would also evict what XLA keeps
    resident across the call (the short-conv states, which then ran from HBM
    ~45% slower per access)."""
    used = sum(
        math.prod(buf.shape) * jnp.dtype(buf.dtype).itemsize
        for buf in scratch
        if buf.memory_space == pltpu.VMEM
    )
    temps = _VMEM_TEMP_BYTES
    for b in (bs, *more):
        if not b.decode:
            # A few fp32 tiles of query rows x bias width (scores, bias,
            # weights): ~14 MiB at the wide blocks of the TP8 shard (3 heads).
            temps = max(temps, 3 * group * b.bq * _bias_width(b) * 4)
    limit = _align(used + temps, 1 << 20)
    return min(limit, pltpu.get_tpu_info().vmem_capacity_bytes)


def _drop_ref(body, index, *refs):
    body(*refs[:index], *refs[index + 1 :])


def rel_sink_ragged_paged_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj: jax.Array,
    sink: jax.Array,
    kv_cache: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
    decode_block_sizes: BlockSizes | None = None,
    mixed_block_sizes: BlockSizes | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(out [T, Hq, D] in q.dtype, updated kv_cache)``; arguments as
    ``ops.attention.rel_sink_paged_attention``. Requests
    ``[0, request_distribution[0])`` must be one-token decodes."""
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group = num_q_heads // num_kv_heads
    num_rel = rel_proj.shape[0]
    page_size = kv_cache.shape[1]
    pages_per_seq = block_tables.shape[0] // seq_lens.shape[0]
    if kv_cache.shape[2:] != (num_kv_heads, 2, head_dim) or kv_cache.dtype != (
        jnp.bfloat16
    ):
        raise NotImplementedError(
            f"Needs a bf16 cache [pages, page, {num_kv_heads}, 2, {head_dim}], "
            f"got {kv_cache.dtype}{list(kv_cache.shape)}."
        )
    if head_dim != _AUX_LANES:
        raise NotImplementedError(f"head_dim={head_dim}")

    if interpret:  # The interpreter has no ref bitcast; same bytes.
        kv = jnp.concatenate([k, v], -1).reshape(num_tokens, num_kv_heads, 2, head_dim)
    else:
        kv = packed_kv(k, v)
    seq_lens = seq_lens.astype(jnp.int32)
    page_indices = block_tables.astype(jnp.int32)
    cu_q_lens = query_start_loc.astype(jnp.int32)
    num_decode = request_distribution[0].astype(jnp.int32)
    num_seqs = request_distribution[2].astype(jnp.int32)
    decode_bs = decode_block_sizes or default_block_sizes(
        page_size,
        pages_per_seq,
        sliding_window,
        decode=True,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    mixed_bs = mixed_block_sizes or default_block_sizes(
        page_size, pages_per_seq, sliding_window, decode=False, num_tokens=num_tokens
    )
    if decode_bs is None:
        num_decode = jnp.int32(0)
        calls = ((mixed_bs, jnp.stack([num_decode, num_seqs])),)
    else:
        calls = (
            (decode_bs, jnp.stack([jnp.int32(0), num_decode])),
            (mixed_bs, jnp.stack([num_decode, num_seqs])),
        )
    table_pad = max(_bias_width(bs) for bs, _ in calls)
    masks = masks_in_table(
        mixed_bs, num_tokens, page_size, rel_proj.shape[1], sliding_window
    )
    lanes, table = bias_operands(
        rel_states, rel_proj, table_pad, mask_row=masks, sliding_window=sliding_window
    )
    # Wide buckets move the query and aux lanes in one u32 word: half the
    # bytes, one fusion and one DMA. Decode buckets keep two fp32 operands:
    # there the packing fusion slowed the neighbouring ops.
    packed = num_tokens >= WIDE_MIXED_MIN_TOKENS
    sink_pieces = _bf16_pieces(sink) if packed else [sink.astype(jnp.float32)]
    if lanes.shape[-1] + len(sink_pieces) > _AUX_LANES:
        raise NotImplementedError(f"d_rel={num_rel}: aux lanes past {_AUX_LANES}")
    aux = jnp.concatenate(
        [lanes, *(x.astype(jnp.float32)[..., None] for x in sink_pieces)], -1
    )
    aux = jnp.pad(aux, ((0, 0), (0, 0), (0, _AUX_LANES - aux.shape[-1])))

    def heads_major(x):  # [T, Hq, 128] -> [Hkv, G, T, 128]
        return x.reshape(num_tokens, num_kv_heads, group, -1).transpose(1, 2, 0, 3)

    if packed:
        rows = (heads_major(packed_rows(q, aux)),)
    else:
        # Heads major, each written once: a stacked operand cost one more f32 pass.
        rows = (heads_major(q.astype(jnp.float32)), heads_major(aux))
    out = None
    if len(calls) == 2 and num_tokens < WIDE_MIXED_MIN_TOKENS:
        # Below the wide buckets: both kernels in one call (``_call_merged``).
        (_, range_d), (_, range_m) = calls
        calls = ()
        out, kv_cache = _call_merged(
            rows,
            kv,
            kv_cache,
            table,
            seq_lens,
            page_indices,
            cu_q_lens,
            range_d,
            range_m,
            decode_bs=decode_bs,
            mixed_bs=mixed_bs,
            interpret=interpret,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            rel_extent=rel_proj.shape[1],
            table_pad=table_pad,
            table_masks=masks,
            sink_pieces=len(sink_pieces),
        )
    for bs, seq_range in calls:
        out, kv_cache = _call(
            rows,
            kv,
            kv_cache,
            table,
            seq_lens,
            page_indices,
            cu_q_lens,
            seq_range,
            out,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            rel_extent=rel_proj.shape[1],
            table_pad=table_pad,
            table_masks=masks,
            sink_pieces=len(sink_pieces),
            bs=bs,
            interpret=interpret,
        )
    out = out.transpose(2, 0, 1, 3).reshape(num_tokens, num_q_heads, head_dim)
    return out.astype(q.dtype), kv_cache
