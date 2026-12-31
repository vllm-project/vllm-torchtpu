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
"""Hy4-Flash MLA attention on the TensorCore: paged, masked, with sinks.

Each query token attends to a subset of its causal KV positions in the
paged sparse-MLA caches (layout in `kernels/mla/masked_dense/kernel.py`):

- sliding-window layers: the last `window` positions, from the positions;
- DSA layers: the 4-token groups IndexPool selected plus the token's own
  group, as one bit per group in `mask_words` (`[T, 1, W]` int32: bit `b` of
  word `w` is group `32 * w + b`, i.e. KV positions `128 * w + 4 * b + 0..3`).

The kernels stream the KV blocks covering each query block straight from the
cache pages (no gather) and run an online softmax. Each head's learnable
sink logit `s` joins the softmax denominator, so the output is
`acc / (l + exp(s - m))`. Queries and outputs are latent (absorbed) MLA:
`q_nope [T, H, 512]`, `q_pe [T, H, 64]`, output `[T, H, 512]`.

The work runs as two calls. The decode call (one query per request) walks a
flat list of KV items, two at a time with a deep DMA queue, since, measured
on a v6e, a few heads left the MXU idle on any single item. The other call
loops over its requests with a double-buffered pipeline of query and KV
blocks. Under speculative decoding, a third call between them runs the full
verify windows (`1 + K` queries each) in query blocks of a few rows, where
the prefill blocks of 128 would multiply every window's MXU work. Measured
on a v6e, a window's block was too small to keep the MXU or the vector units
busy alone, so that call (`_verify_kernel`) runs in two stages: one block's
scores while the previous block's softmax update and `p v` run.

The caches' (4, 128) u8 tiles load as u32 rows, and the FP8 bytes become bf16
with integer ops (`_raw_rope`, `_raw_nope`): this rescales every value by a
power of two (folded into the scores and output) and permutes the keys in a
block (`raw_key_order`, which the masks follow).
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate
from vllm_torchtpu.kernels.mla import tensorcore_kv_write
from vllm_torchtpu.kernels.pow2_div import floor_div as div
from vllm_torchtpu.kernels.pow2_div import floor_mod as mod
from vllm_torchtpu.models.hy_v4_flash.kernels import scoped_vmem_limit

MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
# The log-sum-exp of a row that sees none of a rank's keys (`shards`).
LSE_NONE = -1e30
LATENT = 512
ROPE = 64
ROPE_LANES = 128
GROUP = 4
TOKENS_PER_WORD = 32 * GROUP

# Scalar state slots (SMEM scratch).
_KV_SLOT, _Q_SLOT, _O_Q0, _O_NQ, _BLOCK = 0, 1, 2, 4, 6
# `_verify_kernel`'s: the (request, KV block) the DMAs, the scores and the
# updates reach next, the query blocks each of them has reached, and each
# output slot's first row and row count.
_V_P, _V_A, _V_B, _V_QP, _V_QA, _V_QB, _V_OQ0, _V_ONQ = 0, 2, 4, 6, 7, 8, 9, 11


# `_raw_rope` reads an FP8 byte as bf16 `value * 2**-RAW_SHIFT`; queries and
# probabilities are scaled by the exact `2**PRE_SHIFT` before multiplying raw
# keys so that no product falls below the f32 normal range.
RAW_SHIFT = 120
PRE_SHIFT = 64


def _u32(v):
    return jnp.uint32(v)


def _widen(z):
    """Two FP8 bytes at bits 0..7 and 16..23 -> two raw bf16 in one word."""
    return ((z << 8) & _u32(0x80008000)) | ((z << 4) & _u32(0x07F007F0))


def _byte_pair(a, c, b):
    """Byte `b` of `a` at bits 0..7 and byte `b` of `c` at bits 16..23."""
    lo = a >> (8 * b)
    if b < 3:
        lo &= _u32(0xFF)
    hi = c << (16 - 8 * b) if b < 2 else c >> (8 * b - 16)
    return lo | (hi & _u32(0xFF0000))


def _raw_rope(words):
    """`[n / 4, L]` u32, tokens `4k..4k+3` in bytes 0..3 -> raw bf16 `[n, L]`.

    A raw bf16 is an FP8 e4m3 byte shifted into bf16 (sign to bit 15,
    exponent and mantissa to bits 4..10): `value * 2**-RAW_SHIFT` for every
    byte, subnormals included, and finite for any byte, so stale cache bytes
    never make NaN. Row `r` holds token `raw_key_order(r, n)`.
    """
    even = _widen(words & _u32(0x00FF00FF))  # tokens 4k, 4k + 2
    odd = _widen((words >> 8) & _u32(0x00FF00FF))  # tokens 4k + 1, 4k + 3
    return pltpu.bitcast(jnp.concatenate([even, odd], axis=0), jnp.bfloat16)


def _raw_nope(ref):
    """`[n, 128]` u32 ref of tokens (word `l` holds dims `l + 128 * b` in byte
    `b`) -> raw bf16 `[n, 512]` in the token order of `_raw_rope`."""
    n = ref.shape[0]
    t = [ref[pl.ds(c, n // 4, stride=4), :] for c in range(GROUP)]
    blocks = []
    for b in range(4):
        even = _widen(_byte_pair(t[0], t[2], b))
        odd = _widen(_byte_pair(t[1], t[3], b))
        blocks.append(pltpu.bitcast(jnp.concatenate([even, odd], axis=0), jnp.bfloat16))
    return jnp.concatenate(blocks, axis=1)


def _block_words(tile, first, bkv):
    """The 128-lane tile `[bq, 128]` i32 of group words holding word `first`
    -> the word of each key of the `bkv`-key block from key
    `TOKENS_PER_WORD * first`, in `raw_key_order` `[bq, bkv]`: the tile
    rotated so words `first..` sit in lanes `0..`, then each key's lane
    takes its word."""
    count = bkv // TOKENS_PER_WORD
    offset = mod(first, 128)
    tile = pltpu.roll(tile, jnp.where(offset == 0, 0, 128 - offset), 1)
    return _key_words([tile[:, c : c + 1] for c in range(count)], bkv)


def _key_words(word, bkv):
    """`[bq, 1]` i32 words of the `bkv // 128` pieces of a block, in order ->
    the word of each key of the block in `raw_key_order` `[bq, bkv]`."""
    bq = word[0].shape[0]
    lane = lax.broadcasted_iota(jnp.int32, (bq, 128), 1)
    columns = {}
    parts = []
    for k in range(bkv // 128):
        index = [raw_key_order(128 * k + i, bkv) // TOKENS_PER_WORD for i in range(128)]
        runs = []  # (end lane, word) of each run of one word
        for i, c in enumerate(index):
            if runs and runs[-1][1] == c:
                runs[-1] = (i + 1, c)
            else:
                runs.append((i + 1, c))
        key = tuple(runs)
        if key not in columns:
            value = jnp.broadcast_to(word[runs[-1][1]], (bq, 128))
            for end, c in reversed(runs[:-1]):
                value = jnp.where(lane < end, word[c], value)
            columns[key] = value
        parts.append(columns[key])
    return jnp.concatenate(parts, axis=1)


def raw_key_order(r, n):
    """Token of row `r` of `_raw_rope` and `_raw_nope` on `n` tokens."""
    half = n // 2
    rr = mod(r, half)
    return 4 * div(rr, 2) + 2 * mod(rr, 2) + div(r, half)


def _cdiv(a, b):
    return div(a + b - 1, b)


def _window_bkv(window: int, bq: int, chunk: int) -> int:
    """Keys of a sliding-window item of `bq` queries read in `chunk`-token
    pieces from the piece holding its first key: the window, the block and
    up to `chunk - 1` keys before the window."""
    return chunk * (_cdiv(window + bq - 1, chunk) + 1)


def _kv_copies(copy, refs, tables, row0, pages, page_size, start, bkv, chunk):
    """The copies of KV positions `start .. start + bkv` of the request whose
    `pages` page table entries start at `tables[row0]`: one block within a
    page, or with `chunk` pieces of that many tokens, where a piece past the
    table's end reads the request's last page (its keys are masked).
    `refs`: the flat u32 caches, the VMEM slot's two buffers and their
    semaphores."""
    nope_flat, rope_flat, kvn, kvr, sem_n, sem_r = refs
    size = bkv if chunk is None else chunk
    copies = []
    for at in range(0, bkv, size):
        pos = start + at
        index = div(pos, page_size)
        if chunk is not None:
            index = jnp.minimum(index, pages - 1)
        row = tables[row0 + index] * page_size + mod(pos, page_size)
        copies += [
            copy(nope_flat.at[pl.ds(row, size)], kvn.at[pl.ds(at, size)], sem_n),
            copy(
                rope_flat.at[pl.ds(div(row, GROUP), size // GROUP)],
                kvr.at[pl.ds(at // GROUP, size // GROUP)],
                sem_r,
            ),
        ]
    return copies


def _page_copies(copy, refs, tables, row0, page_size, pages):
    """The copies of the listed local `pages` of a request (its page table
    entries from `tables[row0]`) into one block, in order; `refs` as
    `_kv_copies`'s."""
    nope_flat, rope_flat, kvn, kvr, sem_n, sem_r = refs
    copies = []
    for c, page in enumerate(pages):
        at = c * page_size
        row = tables[row0 + page] * page_size
        copies += [
            copy(
                nope_flat.at[pl.ds(row, page_size)], kvn.at[pl.ds(at, page_size)], sem_n
            ),
            copy(
                rope_flat.at[pl.ds(div(row, GROUP), page_size // GROUP)],
                kvr.at[pl.ds(at // GROUP, page_size // GROUP)],
                sem_r,
            ),
        ]
    return copies


def _sink_pattern(sinks_ref, col, heads, rows):
    """`[rows, 128]` f32 with row `r` holding sink `r % heads`, from column
    `col` of the SMEM stack of the layers' sinks: `heads` divides 8 or 8
    divides it, so `max(8, heads)` rows repeat whole vregs."""
    period = max(8, heads)
    head = lax.broadcasted_iota(jnp.int32, (period, 128), 0) % heads
    pattern = jnp.zeros((period, 128), jnp.float32)
    for h in range(heads):
        pattern = jnp.where(head == h, sinks_ref[h, col], pattern)
    return jnp.broadcast_to(pattern[None], (rows // period, period, 128)).reshape(
        rows, 128
    )


def _kernel(
    # Scalar prefetch.
    seq_lens_ref,  # [S]
    block_tables_ref,  # [S * pages_per_seq]
    cu_q_ref,  # [S + 1]
    segment_ref,  # [2]: first, end request of this call
    # Inputs.
    q_nope_hbm,  # [T, H, 512] bf16
    q_pe_hbm,  # [T, H, 128] bf16
    nope_hbm,  # [P, ps, 4, 128] u8
    rope_hbm,  # [P, ps // 4, 4, 128] u8
    words_hbm,  # [T, 1, W] i32 (DSA) or [1, 1, 128] (unused)
    sinks_ref,  # SMEM [H, layers] f32
    sink_col_ref,  # SMEM [1] i32: this layer's column of the sinks
    out_in_hbm,  # [T, H, 512] bf16 with the decode rows, aliased to the output
    # Output.
    out_hbm,
    # Scratch.
    qn_buf,  # [2, bq, H, 512] bf16
    qp_buf,  # [2, bq, H, 128] bf16
    w_buf,  # [2, bq, 1, W] i32
    kvn_buf,  # [2, bkv, 128] u32: one token per row
    kvr_buf,  # [2, bkv // 4, 128] u32: four tokens per row
    o_buf,  # [2, bq, H, 512] bf16
    sems,  # DMA [6, 2]
    state,  # SMEM i32[8]
    m_ref,  # [bq * H, 128] f32
    l_ref,  # [bq * H, 128] f32
    acc_ref,  # [bq * H, 512] f32
    sink_ref,  # [bq * H, 128] f32: row r holds sink r % H
    *,
    bq: int,
    bkv: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    use_words: bool,
    zero_tail: bool,
    chunk: int | None = None,
    shards: int | None = None,
    lse: tuple | None = None,
    live: tuple | None = None,
):
    """The requests `first..end` of `segment_ref`, then, with `zero_tail`,
    zeros in the rows past the scheduled tokens. A query block reads its KV
    blocks, or with `chunk` (sliding windows) one item: `bkv` keys from the
    chunk holding its window's first, in `chunk`-token pieces.

    With `shards` (DSA), the caches hold this rank's share of every request:
    `segment_ref[2]` is the rank, and its page `k` holds positions
    `k * shards * page_size + rank * page_size` on, in local order. Blocks
    of `bkv` local keys read whole pages, the causal limits come from the
    rows' positions, the words are this rank's (`shard_words`), and with
    `lse = (lse_hbm, lse_buf, lse_sems)` the rows leave out the sinks and
    write their log-sum-exp (`[T * H, 128]`, every lane) for the merge.
    With `live = (lists_ref, counts_ref)` (SMEM, `page_lists`), query block
    `g` of the call (numbered across its requests) reads only the
    `counts_ref[g]` local pages its rows select, from its list, `bkv`
    keys' worth at a time."""
    del out_in_hbm
    num_pages, page_size = nope_hbm.shape[:2]
    num_seqs = seq_lens_ref.shape[0]
    pages_per_seq = block_tables_ref.shape[0] // num_seqs
    heads = q_nope_hbm.shape[1]
    rows = bq * heads
    if use_words and (w_buf.shape[-1] % 128 or 128 % (bkv // TOKENS_PER_WORD)):
        raise ValueError(f"words {w_buf.shape[-1]} must be 128-lane tiles of blocks")
    # The caches' (4, 128) u8 tiles as u32 rows (bytes 0..3 = tile rows 0..3).
    nope_flat = nope_hbm.reshape(num_pages * page_size * 4, 128).bitcast(jnp.uint32)
    rope_flat = rope_hbm.reshape(num_pages * page_size, 128).bitcast(jnp.uint32)

    first, end = segment_ref[0], segment_ref[1]
    # Keys from item `j` of a query block on: block `j`, or chunk `j`.
    stride = bkv if chunk is None else chunk
    if shards is not None:
        rank_start = segment_ref[2] * page_size
        span = shards * page_size

    def local_count(p):
        """This rank's keys before position `p`."""
        within = jnp.clip(mod(p, span) - rank_start, 0, page_size)
        return div(p, span) * page_size + within

    if live is not None:
        lists_ref, counts_ref = live
        pieces = bkv // page_size
        list_words = lists_ref.shape[0] // counts_ref.shape[0]
        if pieces % 4:
            raise ValueError(f"blocks of {pieces} pages don't fill list words")

        def live_page(g, j, c):
            """Page `c` of block `j` of query block `g`'s list (four 8-bit
            entries a word), 0 past the list's end (its keys are masked)."""
            word = lists_ref[g * list_words + j * (pieces // 4) + c // 4]
            page = (word >> (8 * (c % 4))) & 0xFF
            return jnp.where(j * pieces + c < counts_ref[g], page, 0)

    def info(s, b, g=None):
        q_start, q_end = cu_q_ref[s], cu_q_ref[s + 1]
        q_len = q_end - q_start
        q0 = q_start + b * bq
        nq = jnp.minimum(bq, q_end - q0)
        kv_len = seq_lens_ref[s]
        p0 = kv_len - q_len + b * bq
        lo = 0 if window is None else jnp.maximum(p0 - window + 1, 0)
        if chunk is not None:
            return q0, nq, p0, kv_len, div(lo, chunk), div(lo, chunk) + 1
        if shards is not None:
            # At least one block, so the prefetched block is always waited.
            if live is None:
                count = _cdiv(local_count(p0 + nq), bkv)
            else:
                count = _cdiv(counts_ref[g], pieces)
            return (q0, nq, p0, kv_len, 0, jnp.maximum(count, 1))
        j_lo = div(lo, bkv)
        j_hi = div(p0 + nq - 1, bkv) + 1
        return q0, nq, p0, kv_len, j_lo, j_hi

    def num_blocks(s):
        return _cdiv(cu_q_ref[s + 1] - cu_q_ref[s], bq)

    def copy(src, dst, sem):
        return pltpu.make_async_copy(src, dst, sem)

    def kv_copies(s, j, slot, g=None):
        refs = (nope_flat, rope_flat, kvn_buf.at[slot], kvr_buf.at[slot])
        refs += (sems.at[0, slot], sems.at[1, slot])
        if live is not None:
            return _page_copies(
                copy,
                refs,
                block_tables_ref,
                s * pages_per_seq,
                page_size,
                [live_page(g, j, c) for c in range(pieces)],
            )
        return _kv_copies(
            copy,
            refs,
            block_tables_ref,
            s * pages_per_seq,
            pages_per_seq,
            page_size,
            j * stride,
            bkv,
            page_size if shards is not None else chunk,
        )

    def kv_waits(slot):
        return (
            copy(kvn_buf.at[slot], kvn_buf.at[slot], sems.at[0, slot]),
            copy(kvr_buf.at[slot], kvr_buf.at[slot], sems.at[1, slot]),
        )

    def q_copies(q0, nq, slot):
        cps = [
            copy(
                q_nope_hbm.at[pl.ds(q0, nq)],
                qn_buf.at[slot, pl.ds(0, nq)],
                sems.at[2, slot],
            ),
            copy(
                q_pe_hbm.at[pl.ds(q0, nq)],
                qp_buf.at[slot, pl.ds(0, nq)],
                sems.at[3, slot],
            ),
        ]
        if use_words:
            cps.append(
                copy(
                    words_hbm.at[pl.ds(q0, nq)],
                    w_buf.at[slot, pl.ds(0, nq)],
                    sems.at[4, slot],
                )
            )
        return cps

    def start_block(s, b, q_slot, kv_slot, g=None):
        q0, nq, _, _, j_lo, _ = info(s, b, g)
        for cp in q_copies(q0, nq, q_slot):
            cp.start()
        for cp in kv_copies(s, j_lo, kv_slot, g):
            cp.start()

    def out_copy(q0, nq, slot):
        return copy(
            o_buf.at[slot, pl.ds(0, nq)], out_hbm.at[pl.ds(q0, nq)], sems.at[5, slot]
        )

    def lse_copy(q0, nq, slot):
        assert lse is not None
        lse_hbm, lse_buf, lse_sems = lse
        return copy(
            lse_buf.at[slot, pl.ds(0, nq * heads)],
            lse_hbm.at[pl.ds(q0 * heads, nq * heads)],
            lse_sems.at[slot],
        )

    def wait_out(slot):
        nq = state[_O_NQ + slot]

        @pl.when(nq > 0)
        def _():
            out_copy(state[_O_Q0 + slot], nq, slot).wait()
            if lse is not None:
                lse_copy(state[_O_Q0 + slot], nq, slot).wait()
            state[_O_NQ + slot] = 0

    def load_rows(buf, slot, lanes):
        """`[bq, H, lanes]` bf16 VMEM block as `[bq * H, lanes]` rows."""
        packed = buf.bitcast(jnp.uint32).at[slot].reshape(rows // 2, lanes)
        return pltpu.bitcast(packed[...], jnp.bfloat16)

    def request(seq, carry):
        @pl.when(seq == first)
        def _():
            state[_KV_SLOT] = 0
            state[_Q_SLOT] = 0
            state[_O_NQ] = 0
            state[_O_NQ + 1] = 0
            state[_BLOCK] = 0
            start_block(seq, 0, 0, 0, 0)
            sink_ref[...] = _sink_pattern(sinks_ref, sink_col_ref[0], heads, rows)

        def q_block(b, carry):
            g = state[_BLOCK] if live is not None else None
            q0, nq, p0, _, j_lo, j_hi = info(seq, b, g)
            q_slot = state[_Q_SLOT]
            for cp in q_copies(q0, nq, q_slot):
                cp.wait()
            m_ref[...] = jnp.full_like(m_ref, MASK_VALUE)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)
            pre = jnp.bfloat16(2.0**PRE_SHIFT)
            q_nope = load_rows(qn_buf, q_slot, LATENT) * pre
            q_pe = load_rows(qp_buf, q_slot, ROPE_LANES) * pre
            # Key `j * stride + col` is at or before query `p0 + t` when
            # `col - t <= p0 - j * stride`: one compare per block.
            col = raw_key_order(lax.broadcasted_iota(jnp.int32, (bq, bkv), 1), bkv)
            delta = col - lax.broadcasted_iota(jnp.int32, (bq, bkv), 0)
            if use_words:
                group_shift = 31 - div(mod(col, TOKENS_PER_WORD), GROUP)
            if shards is not None:
                # Row `t` sees this rank's keys before position `p0 + t + 1`.
                row_end = local_count(
                    p0 + 1 + lax.broadcasted_iota(jnp.int32, (bq, bkv), 0)
                )
            if live is not None:
                piece = div(col, page_size)
                within = mod(col, page_size)
                word_lane = lax.broadcasted_iota(jnp.int32, (bq, 128), 1)

            def kv_block(j, carry):
                slot = state[_KV_SLOT]
                last = j + 1 == j_hi

                g_next = None if g is None else g + 1

                @pl.when(jnp.logical_not(last))
                def _():
                    for cp in kv_copies(seq, j + 1, 1 - slot, g):
                        cp.start()

                @pl.when(last & (b + 1 < num_blocks(seq)))
                def _():
                    start_block(seq, b + 1, 1 - q_slot, 1 - slot, g_next)

                @pl.when(last & (b + 1 == num_blocks(seq)) & (seq + 1 < end))
                def _():
                    start_block(seq + 1, 0, 1 - q_slot, 1 - slot, g_next)

                for cp in kv_waits(slot):
                    cp.wait()

                # Keys in `raw_key_order`; masked scores drop them, and raw
                # keys are finite, so stale rows need no zeroing.
                nope = _raw_nope(kvn_buf.at[slot])
                rope = _raw_rope(kvr_buf[slot])
                s = jnp.einsum(
                    "nd,md->nm", q_nope, nope, preferred_element_type=jnp.float32
                )
                s += jnp.einsum(
                    "nd,md->nm", q_pe, rope, preferred_element_type=jnp.float32
                )
                s *= sm_scale * k_scale * 2.0 ** (RAW_SHIFT - PRE_SHIFT)

                limit = p0 - j * stride
                if live is not None:
                    # The listed pages' keys: their local indices for the
                    # causal limit, their words for the selection.
                    pages = [live_page(g, j, c) for c in range(pieces)]
                    start = jnp.zeros_like(col)
                    for c in range(pieces):
                        start = jnp.where(piece == c, pages[c] * page_size, start)
                    mask = start + within < row_end
                    columns = []
                    for c in range(pieces):
                        lanes = pl.ds(
                            pl.multiple_of(div(pages[c], 128) * 128, 128), 128
                        )
                        tile = w_buf[q_slot, :, 0, lanes]
                        pick = word_lane == mod(pages[c], 128)
                        column = jnp.sum(
                            jnp.where(pick, tile, 0), axis=1, keepdims=True
                        )
                        listed = j * pieces + c < counts_ref[g]
                        columns.append(jnp.where(listed, column, 0))
                    mask &= (_key_words(columns, bkv) << group_shift) < 0
                elif shards is not None:
                    mask = col < row_end - j * stride
                else:
                    mask = delta <= limit
                if window is not None:
                    mask &= delta > limit - window
                if use_words and live is None:
                    first = j * (bkv // TOKENS_PER_WORD)
                    lanes = pl.ds(pl.multiple_of(div(first, 128) * 128, 128), 128)
                    words = _block_words(w_buf[q_slot, :, 0, lanes], first, bkv)
                    # The key's group bit moved to the sign bit.
                    mask &= (words << group_shift) < 0
                s = jnp.where(mask[:, None, :], s.reshape(bq, heads, bkv), MASK_VALUE)
                s = s.reshape(rows, bkv)

                m_prev = m_ref[:, :1]
                m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                # A masked score's term is exp(MASK_VALUE - m_new), 0 once
                # the row has seen a key; before that, alpha = 0 erases it.
                p = jnp.exp(s - m_new)
                alpha = jnp.exp(m_prev - m_new)
                # Lane 0 only: the readers take `[:, :1]`, and a broadcast
                # store of every lane cost a fifth of the block on a v6e.
                l_ref[:, :1] = alpha * l_ref[:, :1] + jnp.sum(p, axis=1, keepdims=True)
                m_ref[:, :1] = m_new
                pv = jnp.einsum(
                    "nm,md->nd",
                    (p * 2.0**PRE_SHIFT).astype(jnp.bfloat16),
                    nope,
                    preferred_element_type=jnp.float32,
                )
                acc_ref[...] = alpha * acc_ref[...] + pv
                state[_KV_SLOT] = 1 - slot
                return carry

            lax.fori_loop(j_lo, j_hi, kv_block, None)

            sink = sink_ref[:, :1]
            m = m_ref[:, :1]
            scale = k_scale * 2.0 ** (RAW_SHIFT - PRE_SHIFT)
            if lse is None:
                out = acc_ref[...] * scale / (l_ref[:, :1] + jnp.exp(sink - m))
                lse_out = None
            else:
                # A masked score counts exp(MASK_VALUE - MASK_VALUE) = 1 until
                # the row sees a key, so only the max tells whether it saw one.
                row_sum = l_ref[:, :1]
                seen = m > 0.5 * MASK_VALUE
                out = jnp.where(seen, acc_ref[...] * scale / row_sum, 0.0)
                lse_out = (lse[1], seen, row_sum)
            wait_out(q_slot)
            o_buf.bitcast(jnp.uint32).at[q_slot].reshape(rows // 2, LATENT)[...] = (
                pltpu.bitcast(out.astype(jnp.bfloat16), jnp.uint32)
            )
            out_copy(q0, nq, q_slot).start()
            if lse_out is not None:
                lse_buf, seen, row_sum = lse_out
                log_sum = jnp.where(seen, m + jnp.log(row_sum), LSE_NONE)
                lse_buf.at[q_slot][...] = jnp.broadcast_to(log_sum, (rows, 128))
                lse_copy(q0, nq, q_slot).start()
            state[_O_Q0 + q_slot] = q0
            state[_O_NQ + q_slot] = nq
            state[_Q_SLOT] = 1 - q_slot
            if live is not None:
                assert g is not None
                state[_BLOCK] = g + 1
            return carry

        lax.fori_loop(0, num_blocks(seq), q_block, None)

        @pl.when(seq + 1 == end)
        def _():
            wait_out(0)
            wait_out(1)

        return carry

    # One grid step: an empty call (no prefill requests) costs no grid steps.
    lax.fori_loop(first, end, request, None)
    if not zero_tail:
        return

    # The rows past the scheduled tokens, which no call wrote.
    num_tokens = out_hbm.shape[0]
    pad_start = cu_q_ref[end]

    @pl.when(pad_start < num_tokens)
    def _():
        o_buf[0] = jnp.zeros(o_buf.shape[1:], o_buf.dtype)

        def zero(i, carry):
            r0 = pad_start + i * bq
            nr = jnp.minimum(bq, num_tokens - r0)
            cp = copy(
                o_buf.at[0, pl.ds(0, nr)], out_hbm.at[pl.ds(r0, nr)], sems.at[5, 0]
            )
            cp.start()
            cp.wait()
            return carry

        lax.fori_loop(0, _cdiv(num_tokens - pad_start, bq), zero, None)


def _verify_kernel(
    # Scalar prefetch.
    seq_lens_ref,  # [S]
    block_tables_ref,  # [S * pages_per_seq]
    cu_q_ref,  # [S + 1]
    segment_ref,  # [2]: first, end request of this call
    # Inputs.
    q_nope_hbm,  # [T, H, 512] bf16
    q_pe_hbm,  # [T, H, 128] bf16
    nope_hbm,  # [P, ps, 4, 128] u8
    rope_hbm,  # [P, ps // 4, 4, 128] u8
    words_hbm,  # [T, 1, W] i32 (DSA) or [1, 1, 128] (unused)
    sinks_ref,  # SMEM [H, layers] f32
    sink_col_ref,  # SMEM [1] i32: this layer's column of the sinks
    out_in_hbm,  # [T, H, 512] bf16 with the decode rows, aliased to the output
    # Output.
    out_hbm,
    # Scratch.
    qn_buf,  # [D, bq, H, 512] bf16
    qp_buf,  # [D, bq, H, 128] bf16
    w_buf,  # [D, bq, 1, W] i32
    kvn_buf,  # [D, bkv, 128] u32: one token per row
    kvr_buf,  # [D, bkv // 4, 128] u32: four tokens per row
    o_buf,  # [2, bq, H, 512] bf16
    s_bufs,  # 2 x [bq * H, bkv] f32: an item's masked scores
    v_bufs,  # 2 x [bkv, 512] bf16: an item's keys (the values)
    sems,  # DMA [6, D]
    state,  # SMEM i32[16]
    m_ref,  # [bq * H, 128] f32
    l_ref,  # [bq * H, 128] f32
    acc_ref,  # [bq * H, 512] f32
    sink_ref,  # [bq * H, 128] f32: row r holds sink r % H
    *,
    bq: int,
    bkv: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    use_words: bool,
    chunk: int | None = None,
):
    """`_kernel` for verify windows (each request one query block), as a
    flat list of items, one per KV block of a request (with `chunk`, a
    sliding window's one item: `bkv` keys from the chunk holding the
    window's first, copied in `chunk`-token pieces), in two stages: an
    item's scores (key decode, `q k`, mask), then its softmax update and
    `p v`. A step runs the scores of item `i + 1` and the update of item
    `i`, which don't depend on each other, so the MXU work of one can
    overlap the vector work of the other: on a v6e-8 the output throughput
    rose with the two stages (measured). Each item runs the same operations
    as in `_kernel`, in the same order. The KV blocks of the next `D - 1`
    items and their queries are in flight."""
    del out_in_hbm
    num_pages, page_size = nope_hbm.shape[:2]
    num_seqs = seq_lens_ref.shape[0]
    pages_per_seq = block_tables_ref.shape[0] // num_seqs
    heads = q_nope_hbm.shape[1]
    rows = bq * heads
    width = w_buf.shape[-1]
    depth = kvn_buf.shape[0]
    nope_flat = nope_hbm.reshape(num_pages * page_size * 4, 128).bitcast(jnp.uint32)
    rope_flat = rope_hbm.reshape(num_pages * page_size, 128).bitcast(jnp.uint32)
    first, end = segment_ref[0], segment_ref[1]

    # Keys from item `j` of a request on: block `j`, or chunk `j`.
    stride = bkv if chunk is None else chunk

    def info(s):
        q0 = cu_q_ref[s]
        nq = cu_q_ref[s + 1] - q0
        kv_len = seq_lens_ref[s]
        p0 = kv_len - nq
        lo = 0 if window is None else jnp.maximum(p0 - window + 1, 0)
        if chunk is not None:
            return q0, nq, p0, div(lo, chunk), div(lo, chunk) + 1
        return q0, nq, p0, div(lo, bkv), div(kv_len - 1, bkv) + 1

    def next_item(s, j):
        more = j + 1 < info(s)[4]
        ns = jnp.where(more, s, s + 1)
        return ns, jnp.where(more, j + 1, info(jnp.minimum(ns, end - 1))[3])

    def copy(src, dst, sem):
        return pltpu.make_async_copy(src, dst, sem)

    def kv_copies(s, j, slot):
        refs = (nope_flat, rope_flat, kvn_buf.at[slot], kvr_buf.at[slot])
        refs += (sems.at[0, slot], sems.at[1, slot])
        return _kv_copies(
            copy,
            refs,
            block_tables_ref,
            s * pages_per_seq,
            pages_per_seq,
            page_size,
            j * stride,
            bkv,
            chunk,
        )

    def kv_waits(slot):
        return (
            copy(kvn_buf.at[slot], kvn_buf.at[slot], sems.at[0, slot]),
            copy(kvr_buf.at[slot], kvr_buf.at[slot], sems.at[1, slot]),
        )

    def q_copies(q0, nq, slot):
        pairs = [(q_nope_hbm, qn_buf, 2), (q_pe_hbm, qp_buf, 3)]
        if use_words:
            pairs.append((words_hbm, w_buf, 4))
        return [
            copy(src.at[pl.ds(q0, nq)], dst.at[slot, pl.ds(0, nq)], sems.at[k, slot])
            for src, dst, k in pairs
        ]

    def issue(k):
        """Start item `k`'s copies at the DMA cursor (its queries too if it
        is its request's first) and move the cursor past it."""
        s, j = state[_V_P], state[_V_P + 1]
        q0, nq, _, j_lo, _ = info(s)

        @pl.when(j == j_lo)
        def _():
            for cp in q_copies(q0, nq, mod(state[_V_QP], depth)):
                cp.start()
            state[_V_QP] = state[_V_QP] + 1

        for cp in kv_copies(s, j, mod(k, depth)):
            cp.start()
        ns, nj = next_item(s, j)
        state[_V_P] = ns
        state[_V_P + 1] = nj

    def out_copy(q0, nq, slot):
        return copy(
            o_buf.at[slot, pl.ds(0, nq)], out_hbm.at[pl.ds(q0, nq)], sems.at[5, slot]
        )

    def wait_out(slot):
        nq = state[_V_ONQ + slot]

        @pl.when(nq > 0)
        def _():
            out_copy(state[_V_OQ0 + slot], nq, slot).wait()
            state[_V_ONQ + slot] = 0

    def load_rows(buf, slot, lanes):
        packed = buf.bitcast(jnp.uint32).at[slot].reshape(rows // 2, lanes)
        return pltpu.bitcast(packed[...], jnp.bfloat16)

    def scores(i, s, j, par):
        """Stage one of item `i`, `(s, j)` (its blocks waited for): decode
        its keys into `v_bufs[par]` and write its masked scores to
        `s_bufs[par]` (`par`, static, is `i % 2`)."""
        _, _, p0, _, _ = info(s)
        q_slot = mod(state[_V_QA], depth)
        slot = mod(i, depth)
        pre = jnp.bfloat16(2.0**PRE_SHIFT)
        q_nope = load_rows(qn_buf, q_slot, LATENT) * pre
        q_pe = load_rows(qp_buf, q_slot, ROPE_LANES) * pre
        # Keys in `raw_key_order`; masked scores drop them, and raw keys are
        # finite, so stale rows need no zeroing.
        nope = _raw_nope(kvn_buf.at[slot])
        rope = _raw_rope(kvr_buf[slot])
        v_bufs[par][...] = nope
        s_ = jnp.einsum("nd,md->nm", q_nope, nope, preferred_element_type=jnp.float32)
        s_ += jnp.einsum("nd,md->nm", q_pe, rope, preferred_element_type=jnp.float32)
        s_ *= sm_scale * k_scale * 2.0 ** (RAW_SHIFT - PRE_SHIFT)
        token = lax.broadcasted_iota(jnp.int32, (bq, bkv), 0)
        position = p0 + token
        col = raw_key_order(lax.broadcasted_iota(jnp.int32, (bq, bkv), 1), bkv)
        key_row = j * stride + col
        mask = key_row <= position
        if window is not None:
            mask &= key_row > position - window
        if use_words:
            words = w_buf[q_slot, :, 0, :]  # [bq, W]
            word_lane = lax.broadcasted_iota(jnp.int32, (bq, width), 1)
            local_word = div(col, TOKENS_PER_WORD)
            value = jnp.zeros((bq, bkv), jnp.int32)
            for c in range(bkv // TOKENS_PER_WORD):
                index = j * (bkv // TOKENS_PER_WORD) + c
                word = jnp.max(
                    jnp.where(word_lane == index, words, jnp.iinfo(jnp.int32).min),
                    axis=1,
                    keepdims=True,
                )
                value = jnp.where(local_word == c, word, value)
            mask &= ((value >> div(mod(col, TOKENS_PER_WORD), GROUP)) & 1) == 1
        s_ = jnp.where(mask[:, None, :], s_.reshape(bq, heads, bkv), MASK_VALUE)
        s_bufs[par][...] = s_.reshape(rows, bkv)

    def wait_scores_inputs(i, s, j):
        """Wait for item `i`'s KV blocks, and its queries if it is its
        request's first item."""
        q0, nq, _, j_lo, _ = info(s)

        @pl.when(j == j_lo)
        def _():
            for cp in q_copies(q0, nq, mod(state[_V_QA], depth)):
                cp.wait()

        for cp in kv_waits(mod(i, depth)):
            cp.wait()

    def update(s, j, par):
        """Stage two of the item `(s, j)` whose scores are in slot `par`: the
        online softmax update and `p v` (a request's first item starts from
        an empty softmax)."""
        j_lo = info(s)[3]
        fresh = j == j_lo
        s_ = s_bufs[par][...]
        m_prev = jnp.where(fresh, MASK_VALUE, m_ref[:, :1])
        m_new = jnp.maximum(m_prev, jnp.max(s_, axis=1, keepdims=True))
        p = jnp.exp(s_ - m_new)  # As `_kernel`: alpha erases masked terms.
        alpha = jnp.exp(m_prev - m_new)
        l_prev = jnp.where(fresh, 0.0, l_ref[:, :1])
        # Lane 0 only, as `_kernel`.
        l_ref[:, :1] = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True)
        m_ref[:, :1] = m_new
        pv = jnp.einsum(
            "nm,md->nd",
            (p * 2.0**PRE_SHIFT).astype(jnp.bfloat16),
            v_bufs[par][...],
            preferred_element_type=jnp.float32,
        )
        acc_ref[...] = alpha * jnp.where(fresh, 0.0, acc_ref[...]) + pv

    def finish(s, j):
        """After item `(s, j)`'s update: its request's output if it was the
        request's last item."""
        q0, nq, _, _, j_hi = info(s)

        @pl.when(j + 1 == j_hi)
        def _():
            sink = sink_ref[:, :1]
            m = m_ref[:, :1]
            scale = k_scale * 2.0 ** (RAW_SHIFT - PRE_SHIFT)
            out = acc_ref[...] * scale / (l_ref[:, :1] + jnp.exp(sink - m))
            o_slot = mod(state[_V_QB], 2)
            wait_out(o_slot)
            o_buf.bitcast(jnp.uint32).at[o_slot].reshape(rows // 2, LATENT)[...] = (
                pltpu.bitcast(out.astype(jnp.bfloat16), jnp.uint32)
            )
            out_copy(q0, nq, o_slot).start()
            state[_V_OQ0 + o_slot] = q0
            state[_V_ONQ + o_slot] = nq
            state[_V_QB] = state[_V_QB] + 1

    def advance(at, s, j, counter=None):
        """Move the cursor at `at` past `(s, j)`; with `counter`, count the
        requests it enters."""
        ns, nj = next_item(s, j)
        state[at] = ns
        state[at + 1] = nj
        if counter is not None:
            state[counter] = state[counter] + (ns != s).astype(jnp.int32)

    def step(i, items, par):
        """The update of item `i` and the scores of item `i + 1` (`par`,
        static, is `i % 2`), with the copies of item `i + D` started; no
        branch between the two stages' work, and static slots, so their
        instructions can interleave."""

        @pl.when(i + depth < items)
        def _():
            issue(i + depth)

        bs, bj = state[_V_B], state[_V_B + 1]
        as_, aj = state[_V_A], state[_V_A + 1]
        wait_scores_inputs(i + 1, as_, aj)
        update(bs, bj, par)
        scores(i + 1, as_, aj, 1 - par)
        finish(bs, bj)
        advance(_V_B, bs, bj)
        advance(_V_A, as_, aj, _V_QA)

    def pair(t, items):
        step(2 * t, items, 0)
        step(2 * t + 1, items, 1)
        return items

    def count(s, n):
        _, _, _, j_lo, j_hi = info(s)
        return n + j_hi - j_lo

    @pl.when(end > first)
    def _():
        items = lax.fori_loop(first, end, count, jnp.int32(0))
        for at in (_V_P, _V_A, _V_B):
            state[at] = first
            state[at + 1] = info(first)[3]
        for at in (_V_QP, _V_QA, _V_QB, _V_ONQ, _V_ONQ + 1):
            state[at] = 0
        sink_ref[...] = _sink_pattern(sinks_ref, sink_col_ref[0], heads, rows)
        for k in range(depth):

            @pl.when(k < items)
            def _(*, k=k):
                issue(k)

        as_, aj = state[_V_A], state[_V_A + 1]
        wait_scores_inputs(0, as_, aj)
        scores(0, as_, aj, 0)
        advance(_V_A, as_, aj, _V_QA)
        # Steps 0 .. items - 2 in pairs, then the odd one out and the last
        # item's update.
        lax.fori_loop(0, div(items - 1, 2), pair, items)

        @pl.when(mod(items - 1, 2) == 1)
        def _():
            step(items - 2, items, 0)

        bs, bj = state[_V_B], state[_V_B + 1]
        for par in (0, 1):

            @pl.when(mod(items - 1, 2) == par)
            def _(*, par=par):
                update(bs, bj, par)

        finish(bs, bj)
        wait_out(0)
        wait_out(1)


def _decode_kernel(
    # Scalar prefetch.
    seq_lens_ref,  # [S]
    block_tables_ref,  # [S * pages_per_seq]
    cu_q_ref,  # [S + 1]
    segment_ref,  # [2]: first, end request of this call
    # Inputs.
    q_nope_hbm,  # [T, H, 512] bf16
    q_pe_hbm,  # [T, H, 128] bf16
    nope_hbm,  # [P, ps, 4, 128] u8
    rope_hbm,  # [P, ps // 4, 4, 128] u8
    words_hbm,  # [T, 1, W] i32 (DSA) or [1, 1, 128] (unused)
    sinks_ref,  # SMEM [H, layers] f32
    sink_col_ref,  # SMEM [1] i32: this layer's column of the sinks
    # Output.
    out_hbm,  # [T, H, 512] bf16: only the decode rows are written
    # Scratch.
    qn_all,  # [D, H, 512] bf16: the first D query rows
    qp_all,  # [D, H, 128] bf16
    w_all,  # [D, 1, W] i32 (DSA) or [1, 1, 128]
    kvn_buf,  # [NB, bkv, 128] u32: one token per row
    kvr_buf,  # [NB, bkv // 4, 128] u32: four tokens per row
    o_buf,  # [2, 1, H, 512] bf16
    kv_sems,  # DMA [2, NB]
    io_sems,  # DMA [5]: q nope, q pe, words, out slot 0, out slot 1
    items,  # SMEM [3, max_items]: request, first chunk, chunk count
    state,  # SMEM i32[1]: finished requests
    m_ref,  # [H, 128] f32
    l_ref,  # [H, 128] f32
    acc_ref,  # [H, 512] f32
    *,
    bkv: int,
    chunk: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    use_words: bool,
):
    """One query per request: a flat list of items, each up to `bkv` KV tokens
    of one request DMAed in `chunk`-token pieces (a sliding window fits one
    item). Items run in pairs, each with its own softmax merged into its
    request afterwards, so the two dependency chains can overlap (measured
    on a v6e, a single item left the MXU idle); `NB - 2` items are in
    flight."""
    num_pages, page_size = nope_hbm.shape[:2]
    num_seqs = seq_lens_ref.shape[0]
    pages_per_seq = block_tables_ref.shape[0] // num_seqs
    heads = q_nope_hbm.shape[1]
    q_rows = qn_all.shape[0]
    width = w_all.shape[-1]
    nbuf = kvn_buf.shape[0]
    max_items = items.shape[1]
    # The caches' (4, 128) u8 tiles as u32 rows (bytes 0..3 = tile rows 0..3).
    nope_flat = nope_hbm.reshape(num_pages * page_size * 4, 128).bitcast(jnp.uint32)
    rope_flat = rope_hbm.reshape(num_pages * page_size, 128).bitcast(jnp.uint32)
    first, end = segment_ref[0], segment_ref[1]

    def copy(src, dst, sem):
        return pltpu.make_async_copy(src, dst, sem)

    def chunk_copies(slot, k, s=0, c=0):
        start = c * chunk
        page = block_tables_ref[s * pages_per_seq + div(start, page_size)]
        row = page * page_size + mod(start, page_size)
        return (
            copy(
                nope_flat.at[pl.ds(row, chunk)],
                kvn_buf.at[slot, pl.ds(k * chunk, chunk)],
                kv_sems.at[0, slot],
            ),
            copy(
                rope_flat.at[pl.ds(div(row, GROUP), chunk // GROUP)],
                kvr_buf.at[slot, pl.ds(k * chunk // GROUP, chunk // GROUP)],
                kv_sems.at[1, slot],
            ),
        )

    def kv_start(i, slot):
        for k in range(bkv // chunk):

            @pl.when(k < items[2, i])
            def _(*, k=k):
                for cp in chunk_copies(slot, k, items[0, i], items[1, i] + k):
                    cp.start()

    def kv_wait(i, slot):
        for k in range(bkv // chunk):

            @pl.when(k < items[2, i])
            def _(*, k=k):
                for cp in chunk_copies(slot, k):
                    cp.wait()

    def out_copy(row, slot):
        return copy(o_buf.at[slot], out_hbm.at[pl.ds(row, 1)], io_sems.at[3 + slot])

    @pl.when(end > first)
    def _():
        q_cps = [
            copy(q_nope_hbm.at[pl.ds(0, q_rows)], qn_all, io_sems.at[0]),
            copy(q_pe_hbm.at[pl.ds(0, q_rows)], qp_all, io_sems.at[1]),
        ]
        if use_words:
            q_cps.append(copy(words_hbm.at[pl.ds(0, q_rows)], w_all, io_sems.at[2]))
        for cp in q_cps:
            cp.start()
        sink = _sink_pattern(sinks_ref, sink_col_ref[0], heads, max(8, heads))
        sink = sink[:heads, :1]

        def add_request(s, n):
            pos = seq_lens_ref[s] - 1
            lo = 0 if window is None else jnp.maximum(pos - window + 1, 0)
            c_lo, c_hi = div(lo, chunk), div(pos, chunk) + 1
            per_item = bkv // chunk

            def add(k, n):
                c0 = c_lo + k * per_item
                items[0, n] = s
                items[1, n] = c0
                items[2, n] = jnp.minimum(per_item, c_hi - c0)
                return n + 1

            return lax.fori_loop(0, _cdiv(c_hi - c_lo, per_item), add, n)

        num_items = lax.fori_loop(first, end, add_request, jnp.int32(0))
        state[0] = 0
        for k in range(nbuf - 2):

            @pl.when(k < num_items)
            def _(*, k=k):
                kv_start(k, k)

        for cp in q_cps:
            cp.wait()

        def local(i, slot):
            """Block-local softmax of item `i`: (max, sum, unnormalized out)."""
            s = items[0, i]
            base = items[1, i] * chunk
            position = seq_lens_ref[s] - 1
            row = cu_q_ref[s]
            pre = jnp.bfloat16(2.0**PRE_SHIFT)
            q_nope = pltpu.bitcast(
                qn_all.bitcast(jnp.uint32).at[row][...], jnp.bfloat16
            )
            q_pe = pltpu.bitcast(qp_all.bitcast(jnp.uint32).at[row][...], jnp.bfloat16)
            # Keys in `raw_key_order`; masked scores drop them, and raw keys
            # are finite, so stale rows need no zeroing.
            nope = _raw_nope(kvn_buf.at[slot])
            rope = _raw_rope(kvr_buf[slot])
            s_ = jnp.einsum(
                "nd,md->nm", q_nope * pre, nope, preferred_element_type=jnp.float32
            )
            s_ += jnp.einsum(
                "nd,md->nm", q_pe * pre, rope, preferred_element_type=jnp.float32
            )
            s_ *= sm_scale * k_scale * 2.0 ** (RAW_SHIFT - PRE_SHIFT)

            col = raw_key_order(lax.broadcasted_iota(jnp.int32, (1, bkv), 1), bkv)
            key_row = base + col
            mask = key_row <= position
            if window is not None:
                mask &= key_row > position - window
            if use_words:
                words = w_all[row]  # [1, W]
                word_lane = lax.broadcasted_iota(jnp.int32, (1, width), 1)
                local_word = div(col, TOKENS_PER_WORD)
                value = jnp.zeros((1, bkv), jnp.int32)
                for c in range(bkv // TOKENS_PER_WORD):
                    index = div(base, TOKENS_PER_WORD) + c
                    word = jnp.max(
                        jnp.where(word_lane == index, words, jnp.iinfo(jnp.int32).min),
                        axis=1,
                        keepdims=True,
                    )
                    value = jnp.where(local_word == c, word, value)
                mask &= ((value >> div(mod(col, TOKENS_PER_WORD), GROUP)) & 1) == 1
            s_ = jnp.where(mask, s_, MASK_VALUE)
            m = jnp.max(s_, axis=1, keepdims=True)
            # An item without keys for a row sums its masked terms; the merge
            # scales them by exp(MASK_VALUE - m) = 0.
            p = jnp.exp(s_ - m)
            acc = jnp.einsum(
                "nm,md->nd",
                (p * 2.0**PRE_SHIFT).astype(jnp.bfloat16),
                nope,
                preferred_element_type=jnp.float32,
            )
            return m, jnp.sum(p, axis=1, keepdims=True), acc

        def merge(i, m, total, acc):
            """Fold item `i`'s local softmax into its request; finish it."""
            s = items[0, i]
            first_block = (i == 0) | (items[0, jnp.maximum(i - 1, 0)] != s)
            last_block = (i + 1 == num_items) | (
                items[0, jnp.minimum(i + 1, max_items - 1)] != s
            )

            @pl.when(first_block)
            def _():
                m_ref[:, :1] = m
                l_ref[:, :1] = total
                acc_ref[...] = acc

            @pl.when(jnp.logical_not(first_block))
            def _():
                m_prev = m_ref[:, :1]
                m_new = jnp.maximum(m_prev, m)
                a_prev = jnp.exp(m_prev - m_new)
                a_new = jnp.exp(m - m_new)
                l_ref[:, :1] = a_prev * l_ref[:, :1] + a_new * total
                m_ref[:, :1] = m_new
                acc_ref[...] = a_prev * acc_ref[...] + a_new * acc

            @pl.when(last_block)
            def _():
                m_fin = m_ref[:, :1]
                scale = k_scale * 2.0 ** (RAW_SHIFT - PRE_SHIFT)
                out = acc_ref[...] * scale / (l_ref[:, :1] + jnp.exp(sink - m_fin))
                done = state[0]
                o_slot = lax.rem(done, 2)

                @pl.when(done >= 2)
                def _():
                    out_copy(0, o_slot).wait()

                o_buf.bitcast(jnp.uint32).at[o_slot].reshape(heads // 2, LATENT)[
                    ...
                ] = pltpu.bitcast(out.astype(jnp.bfloat16), jnp.uint32)
                out_copy(cu_q_ref[s], o_slot).start()
                state[0] = done + 1

        def pair(t, carry):
            """Items `2t` and `2t + 1`: two independent chains to overlap."""
            i0, i1 = 2 * t, 2 * t + 1
            for k in (i0 + nbuf - 2, i0 + nbuf - 1):

                @pl.when(k < num_items)
                def _(*, k=k):
                    kv_start(k, lax.rem(k, nbuf))

            slot0, slot1 = lax.rem(i0, nbuf), lax.rem(i1, nbuf)
            has1 = i1 < num_items
            kv_wait(i0, slot0)

            @pl.when(has1)
            def _():
                kv_wait(i1, slot1)

            r0 = local(i0, slot0)
            # Past the last item, run on stale bytes and drop the result.
            r1 = local(jnp.minimum(i1, num_items - 1), slot1)
            merge(i0, *r0)

            @pl.when(has1)
            def _():
                merge(i1, *r1)

            return carry

        lax.fori_loop(0, _cdiv(num_items, 2), pair, None)
        for k in range(2):

            @pl.when(state[0] > k)
            def _(*, k=k):
                out_copy(0, k).wait()


def _cost_estimate(
    queries: int,
    span: int,
    kv_reads: int,
    q_nope: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    words: jax.Array | None,
) -> pl.CostEstimate:
    """`queries` tokens each attending to `span` KV positions, `kv_reads`
    positions read from the caches in all (a block of queries shares its
    reads): the score and output matmuls and an exp per head and pair; the
    queries' rows in and out."""
    heads = q_nope.shape[1]
    pairs = queries * span
    token_bytes = cache_nope.shape[2] * cache_nope.shape[3]
    token_bytes += cache_rope.shape[2] * cache_rope.shape[3] // GROUP
    row_bytes = 2 * heads * (2 * LATENT + ROPE_LANES)  # q_nope, q_pe, out
    if words is not None:
        row_bytes += words.shape[-1] * words.dtype.itemsize
    return estimate(
        flops=2 * pairs * heads * (2 * LATENT + ROPE),
        transcendentals=pairs * heads,
        bytes_accessed=kv_reads * token_bytes + queries * row_bytes,
    )


def _context(cache_nope, block_tables, num_seqs, words, use_words) -> int:
    """The most KV positions a request can attend to: its pages, and with
    the DSA's mask its words' positions."""
    context = block_tables.shape[0] // num_seqs * cache_nope.shape[1]
    if use_words:
        context = min(context, words.shape[-1] * TOKENS_PER_WORD)
    return context


def _decode_parts(
    q_nope,
    cache_nope,
    cache_rope,
    words,
    seq_lens,
    block_tables,
    *,
    bkv: int,
    window_chunk: int,
    num_bufs: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
):
    """`_decode_kernel` with its static arguments, its scratch, its cost
    estimate and its name."""
    num_tokens, heads, _ = q_nope.shape
    num_seqs = seq_lens.shape[0]
    page_size = cache_nope.shape[1]
    pages_per_seq = block_tables.shape[0] // num_seqs
    use_words = window is None
    if use_words:
        chunk = bkv
        if page_size % bkv or bkv % TOKENS_PER_WORD:
            raise ValueError(
                f"bkv {bkv} must divide the page ({page_size}) and be a multiple of 128"
            )
        blocks = pages_per_seq * (page_size // bkv)
    else:
        # One item covers the window: its chunks starting at most `chunk - 1`
        # tokens early.
        chunk = window_chunk
        if page_size % chunk or chunk % 32:
            raise ValueError(f"window chunk {chunk} must divide the page, % 32")
        bkv = chunk * (_cdiv(window - 1, chunk) + 1)
        blocks = 1
    if heads % 2 or num_bufs < 4 or num_bufs % 2:
        raise ValueError("need an even head count and an even num_bufs >= 4")
    q_rows = min(num_seqs, num_tokens)
    width = words.shape[-1]
    # Upper bounds: a query per request, reading the window (sliding-window
    # layers) or the whole context (DSA: the decode walks every block and
    # masks the unselected groups).
    span = _context(cache_nope, block_tables, num_seqs, words, use_words)
    span = span if use_words else bkv
    cost = _cost_estimate(
        q_rows,
        span,
        q_rows * span,
        q_nope,
        cache_nope,
        cache_rope,
        words if use_words else None,
    )
    kernel = functools.partial(
        _decode_kernel,
        bkv=bkv,
        chunk=chunk,
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        use_words=use_words,
    )
    scratch = [
        pltpu.VMEM((q_rows, heads, LATENT), jnp.bfloat16),
        pltpu.VMEM((q_rows, heads, ROPE_LANES), jnp.bfloat16),
        pltpu.VMEM((q_rows, 1, width) if use_words else (1, 1, 128), jnp.int32),
        pltpu.VMEM((num_bufs, bkv, 128), jnp.uint32),
        pltpu.VMEM((num_bufs, bkv // GROUP, 128), jnp.uint32),
        pltpu.VMEM((2, 1, heads, LATENT), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2, num_bufs)),
        pltpu.SemaphoreType.DMA((5,)),
        pltpu.SMEM((3, q_rows * blocks), jnp.int32),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.VMEM((heads, 128), jnp.float32),
        pltpu.VMEM((heads, 128), jnp.float32),
        pltpu.VMEM((heads, LATENT), jnp.float32),
    ]
    name = f"hy4_flash_mla_decode-{'swa' if window else 'dsa'}-bkv{bkv}-h{heads}"
    return kernel, scratch, cost, name


def _decode_call(
    q_nope,
    q_pe,
    cache_nope,
    cache_rope,
    words,
    sinks,
    sink_col,
    seq_lens,
    block_tables,
    cu_q,
    segment,
    *,
    bkv: int,
    window_chunk: int,
    num_bufs: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    vmem_limit_bytes: int | None,
):
    kernel, scratch, cost, name = _decode_parts(
        q_nope,
        cache_nope,
        cache_rope,
        words,
        seq_lens,
        block_tables,
        bkv=bkv,
        window_chunk=window_chunk,
        num_bufs=num_bufs,
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=[hbm, hbm, hbm, hbm, hbm, smem, smem],
            out_specs=hbm,
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(q_nope.shape, jnp.bfloat16),
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=name,
    )(
        seq_lens,
        block_tables,
        cu_q,
        segment,
        q_nope,
        q_pe,
        cache_nope,
        cache_rope,
        words,
        sinks.astype(jnp.float32),
        sink_col,
    )


def _call_parts(
    q_nope,
    cache_nope,
    cache_rope,
    words,
    seq_lens,
    block_tables,
    *,
    bq: int,
    bkv: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    zero_tail: bool = True,
    max_q_len: int | None = None,
    verify_depth: int | None = None,
    window_chunk: int | None = None,
):
    """`_kernel`, or with `verify_depth` (verify windows of at most `bq`
    queries, no `zero_tail`) `_verify_kernel` with that many KV blocks in
    VMEM, where with `window_chunk` a sliding window's query block reads one
    item of keys (their `chunk`): the kernel with its static arguments, its
    scratch, its cost estimate and its name."""
    _, heads, _ = q_nope.shape
    page_size = cache_nope.shape[1]
    chunk = None
    if window is not None and window_chunk:
        chunk = window_chunk
        if page_size % chunk or chunk % 32:
            raise ValueError(f"window chunk {chunk} must divide the page, % 32")
        bkv = _window_bkv(window, bq, chunk)
    elif page_size % bkv or bkv % TOKENS_PER_WORD:
        raise ValueError(
            f"bkv {bkv} must divide the page ({page_size}) and be a multiple of 128"
        )
    if heads % 2 or (8 % heads and heads % 8):
        raise ValueError("the head count must be even and divide 8 or be a multiple")
    use_words = window is None
    rows = bq * heads
    width = words.shape[-1]
    # Upper bounds: the tokens past one per request (at most `max_q_len` per
    # request), each block of `bq` reading its window and the block
    # (sliding-window layers) or the whole context (DSA).
    num_tokens, num_seqs = q_nope.shape[0], seq_lens.shape[0]
    queries = num_tokens - min(num_seqs, num_tokens)
    if max_q_len is not None:
        queries = min(queries, num_seqs * max_q_len)
    span = _context(cache_nope, block_tables, num_seqs, words, use_words)
    if not use_words:
        assert window is not None
        span = min(span, window + bq)
    cost = _cost_estimate(
        queries,
        span,
        pl.cdiv(queries, bq) * span,
        q_nope,
        cache_nope,
        cache_rope,
        words if use_words else None,
    )
    common = dict(
        bq=bq,
        bkv=bkv,
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        use_words=use_words,
    )
    depth = 2 if verify_depth is None else verify_depth
    staged = []
    if verify_depth is None:
        kernel = functools.partial(_kernel, zero_tail=zero_tail, chunk=chunk, **common)
        state = 8
    else:
        if zero_tail or max_q_len is None or max_q_len > bq:
            raise ValueError("verify_depth needs windows of at most bq queries")
        if depth < 2 or depth & (depth - 1):
            raise ValueError(f"verify_depth {depth} must be a power of two from 2")
        kernel = functools.partial(_verify_kernel, chunk=chunk, **common)
        staged = [
            [pltpu.VMEM((rows, bkv), jnp.float32)] * 2,
            [pltpu.VMEM((bkv, LATENT), jnp.bfloat16)] * 2,
        ]
        state = 16
    scratch = [
        pltpu.VMEM((depth, bq, heads, LATENT), jnp.bfloat16),
        pltpu.VMEM((depth, bq, heads, ROPE_LANES), jnp.bfloat16),
        pltpu.VMEM((depth, bq, 1, width if use_words else 128), jnp.int32),
        pltpu.VMEM((depth, bkv, 128), jnp.uint32),
        pltpu.VMEM((depth, bkv // GROUP, 128), jnp.uint32),
        pltpu.VMEM((2, bq, heads, LATENT), jnp.bfloat16),
        *staged,
        pltpu.SemaphoreType.DMA((6, depth)),
        pltpu.SMEM((state,), jnp.int32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((rows, LATENT), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
    ]
    name = f"hy4_flash_mla-{'swa' if window else 'dsa'}-bq{bq}-bkv{bkv}-h{heads}"
    return kernel, scratch, cost, name


def _call(
    q_nope,
    q_pe,
    cache_nope,
    cache_rope,
    words,
    sinks,
    sink_col,
    out,
    seq_lens,
    block_tables,
    cu_q,
    segment,
    *,
    bq: int,
    bkv: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    vmem_limit_bytes: int | None,
    zero_tail: bool = True,
    max_q_len: int | None = None,
    verify_depth: int | None = None,
    window_chunk: int | None = None,
):
    """One `pallas_call` over the requests of `segment` (`_call_parts`)."""
    kernel, scratch, cost, name = _call_parts(
        q_nope,
        cache_nope,
        cache_rope,
        words,
        seq_lens,
        block_tables,
        bq=bq,
        bkv=bkv,
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        zero_tail=zero_tail,
        max_q_len=max_q_len,
        verify_depth=verify_depth,
        window_chunk=window_chunk,
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=[hbm, hbm, hbm, hbm, hbm, smem, smem, hbm],
            out_specs=hbm,
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(out.shape, out.dtype),
        input_output_aliases={11: 0},
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=name,
    )(
        seq_lens,
        block_tables,
        cu_q,
        segment,
        q_nope,
        q_pe,
        cache_nope,
        cache_rope,
        words,
        sinks.astype(jnp.float32),
        sink_col,
        out,
    )


def _sharded_kernel(*refs, skip_pages: bool, **kwargs):
    """`_kernel` over this rank's share of the caches (`shards`), with the
    rows' log-sum-exp as a second output; with `skip_pages`, two more scalar
    prefetch operands, the query blocks' page lists (`page_lists`)."""
    prefetch = 6 if skip_pages else 4
    seq_lens_ref, block_tables_ref, cu_q_ref, segment_ref = refs[:4]
    live = tuple(refs[4:6]) if skip_pages else None
    (
        q_nope_hbm,
        q_pe_hbm,
        nope_hbm,
        rope_hbm,
        words_hbm,
        sinks_ref,
        sink_col_ref,
        out_in_hbm,
        lse_in_hbm,
        out_hbm,
        lse_hbm,
        *scratch,
    ) = refs[prefetch:]
    del lse_in_hbm
    *scratch, lse_buf, lse_sems = scratch
    _kernel(
        seq_lens_ref,
        block_tables_ref,
        cu_q_ref,
        segment_ref,
        q_nope_hbm,
        q_pe_hbm,
        nope_hbm,
        rope_hbm,
        words_hbm,
        sinks_ref,
        sink_col_ref,
        out_in_hbm,
        out_hbm,
        *scratch,
        lse=(lse_hbm, lse_buf, lse_sems),
        live=live,
        **kwargs,
    )


def _sharded_call(
    q_nope,
    q_pe,
    cache_nope,
    cache_rope,
    words,
    out,
    lse,
    seq_lens,
    block_tables,
    cu_q,
    segment,
    lists=None,
    *,
    shards: int,
    bq: int,
    bkv: int,
    sm_scale: float,
    k_scale: float,
    zero_tail: bool,
    vmem_limit_bytes: int | None,
):
    """One `pallas_call` of `_sharded_kernel` over the requests of `segment`
    (`[3]`: first, end request, rank); `out` and `lse` keep the other rows.
    `lists`: the query blocks' `(page_lists, counts)`, to read only the pages
    their rows select."""
    num_tokens, heads, _ = q_nope.shape
    num_seqs = seq_lens.shape[0]
    page_size = cache_nope.shape[1]
    if bkv % page_size or bkv % TOKENS_PER_WORD:
        raise ValueError(f"bkv {bkv} must span whole pages of {page_size}")
    if heads % 2 or (8 % heads and heads % 8):
        raise ValueError("the head count must be even and divide 8 or be a multiple")
    rows = bq * heads
    width = words.shape[-1]
    span = _context(cache_nope, block_tables, num_seqs, words, True)
    cost = _cost_estimate(
        num_tokens,
        span,
        pl.cdiv(num_tokens, bq) * span,
        q_nope,
        cache_nope,
        cache_rope,
        words,
    )
    kernel = functools.partial(
        _sharded_kernel,
        bq=bq,
        bkv=bkv,
        window=None,
        sm_scale=sm_scale,
        k_scale=k_scale,
        use_words=True,
        zero_tail=zero_tail,
        shards=shards,
        skip_pages=lists is not None,
    )
    scratch = [
        pltpu.VMEM((2, bq, heads, LATENT), jnp.bfloat16),
        pltpu.VMEM((2, bq, heads, ROPE_LANES), jnp.bfloat16),
        pltpu.VMEM((2, bq, 1, width), jnp.int32),
        pltpu.VMEM((2, bkv, 128), jnp.uint32),
        pltpu.VMEM((2, bkv // GROUP, 128), jnp.uint32),
        pltpu.VMEM((2, bq, heads, LATENT), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((6, 2)),
        pltpu.SMEM((8,), jnp.int32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((rows, LATENT), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((2, rows, 128), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    prefetch = () if lists is None else tuple(lists)
    mode = "_skip" if prefetch else ""
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4 + len(prefetch),
            grid=(1,),
            in_specs=[hbm, hbm, hbm, hbm, hbm, smem, smem, hbm, hbm],
            out_specs=[hbm, hbm],
            scratch_shapes=scratch,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(out.shape, out.dtype),
            jax.ShapeDtypeStruct(lse.shape, lse.dtype),
        ],
        input_output_aliases={11 + len(prefetch): 0, 12 + len(prefetch): 1},
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=f"hy4_flash_mla-dsa_shard{mode}-bq{bq}-bkv{bkv}-h{heads}",
    )(
        seq_lens,
        block_tables,
        cu_q,
        segment,
        *prefetch,
        q_nope,
        q_pe,
        cache_nope,
        cache_rope,
        words,
        jnp.zeros((heads, 1), jnp.float32),
        jnp.zeros((1,), jnp.int32),
        out,
        lse,
    )


def local_kv_lens(kv_lens: jax.Array, rank: jax.Array, shards: int, page_size: int):
    """This rank's keys among the first `kv_lens` positions: position `p` is
    on rank `p // page_size % shards`."""
    span = shards * page_size
    within = jnp.clip(kv_lens % span - rank * page_size, 0, page_size)
    return kv_lens // span * page_size + within


def shard_words(mask_words: jax.Array, rank: jax.Array, shards: int) -> jax.Array:
    """This rank's `[T, 1, W']` words: a word covers 128 positions, one
    page's share, so local word `k` is word `k * shards + rank`; padded to
    whole 128-lane tiles."""
    width = mask_words.shape[-1]
    if width % shards:
        raise ValueError(f"{width} words don't split over {shards} ranks")
    local = width // shards
    words = jnp.take(mask_words, rank + shards * jnp.arange(local), axis=2)
    return jnp.pad(words, ((0, 0), (0, 0), (0, -local % 128)))


def page_lists(
    words: jax.Array, cu_q: jax.Array, first, end, bq: int
) -> tuple[jax.Array, jax.Array]:
    """The local pages each query block of requests `first..end` reads.

    A call of `_kernel` walks those requests' rows in blocks of `bq` from
    each request's first row; block `g` (numbered across the requests) needs
    the pages whose word is nonzero in any of its rows.

    Args:
        words: `[T, 1, W]` i32 this rank's words (`shard_words`), `W <= 256`.
        cu_q: `[S + 1]` i32 query start of each request.
        first, end: The call's requests.
        bq: Query rows a block.

    Returns:
        `[G * W / 4]` i32 lists, block `g`'s live pages in ascending order
        from entry `g * W` (then zeros), four 8-bit entries a word; `[G]` i32
        their counts. `G = ceil(T / bq) + S` bounds the blocks.
    """
    num_tokens, _, width = words.shape
    num_seqs = cu_q.shape[0] - 1
    if width > 256 or width % 4:
        raise ValueError(f"page lists take up to 256 local pages, not {width}")
    blocks = _cdiv(num_tokens, bq) + num_seqs
    seqs = jnp.arange(num_seqs, dtype=jnp.int32)
    in_call = (seqs >= first) & (seqs < end)
    per_seq = jnp.where(in_call, (cu_q[1:] - cu_q[:-1] + bq - 1) // bq, 0)
    seq_start = jnp.cumsum(per_seq) - per_seq
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.clip(jnp.searchsorted(cu_q, rows, side="right") - 1, 0, num_seqs - 1)
    block = seq_start[seq] + (rows - cu_q[seq]) // bq
    rows_in_call = (rows >= cu_q[first]) & (rows < cu_q[end])
    block = jnp.where(rows_in_call, block, blocks)
    # A block's pages from its rows' words through a one-hot matmul, and
    # each live page's place in the list from a running count: no sort or
    # scatter, which cost XLA far more on these sizes when measured on a v6e.
    one_hot = (block[:, None] == jnp.arange(blocks)[None, :]).astype(jnp.bfloat16)
    nonzero = (words[:, 0, :] != 0).astype(jnp.bfloat16)
    hits = jnp.einsum("tg,tw->gw", one_hot, nonzero, preferred_element_type=jnp.float32)
    live = hits > 0
    counts = live.sum(axis=1).astype(jnp.int32)
    place = jnp.cumsum(live.astype(jnp.int32), axis=1) - 1
    pages = jnp.arange(width, dtype=jnp.int32)
    at = live[:, :, None] & (place[:, :, None] == pages[None, None, :])
    entries = jnp.sum(jnp.where(at, pages[None, :, None], 0), axis=1)
    shifts = 8 * jnp.arange(4, dtype=jnp.int32)
    packed = entries.reshape(blocks, width // 4, 4) << shifts
    return packed.sum(axis=-1).reshape(-1).astype(jnp.int32), counts


def write_kv_sharded(
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    kv_c: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    rank: jax.Array,
    *,
    shards: int,
    k_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """`tensorcore_kv_write.write_kv` of the step's latents on this rank: a
    request's tokens here are consecutive in its local order, so the rows
    move up into one run per request, written at the local lengths."""
    page_size = cache_nope.shape[1]
    if page_size != TOKENS_PER_WORD:
        raise ValueError(
            f"sharded pages hold {TOKENS_PER_WORD} tokens, not {page_size}"
        )
    num_tokens, num_seqs = kv_c.shape[0], seq_lens.shape[0]
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.minimum(
        jnp.searchsorted(query_start_loc[1:], rows, side="right"), num_seqs - 1
    )
    pos = seq_lens[seq] - (query_start_loc[seq + 1] - rows)
    owned = (rows < query_start_loc[distribution[2]]) & (
        pos // page_size % shards == rank
    )
    ahead = jnp.cumsum(owned.astype(jnp.int32))
    dest = jnp.where(owned, ahead - 1, num_tokens)
    kv_local = jnp.zeros_like(kv_c).at[dest].set(kv_c, mode="drop")
    pe_local = jnp.zeros_like(k_pe).at[dest].set(k_pe, mode="drop")
    before = jnp.concatenate([jnp.zeros((1,), jnp.int32), ahead])
    return tensorcore_kv_write.write_kv(
        cache_nope,
        cache_rope,
        kv_local,
        pe_local,
        local_kv_lens(seq_lens, rank, shards, page_size),
        block_tables,
        before[query_start_loc],
        distribution,
        k_scale=k_scale,
    )


def hy4_flash_mla_sharded(
    q_nope: jax.Array,
    q_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    mask_words: jax.Array,
    rank: jax.Array,
    *,
    shards: int,
    sm_scale: float,
    k_scale: float = 1.0,
    window_bq: int = 8,
    prefill_bq: int = 16,
    bkv: int = 1024,
    skip_pages: bool = False,
    skip_min_context: int = 8192,
    compact_prefill: Callable | None = None,
    compact_bq: int = 16,
    compact_bkv: int = 512,
    compact_windows: Callable | None = None,
    compact_windows_min_context: int = 16384,
) -> tuple[jax.Array, jax.Array]:
    """DSA latent attention over this rank's share of the caches.

    Position `p` is on rank `p // page_size % shards` (`write_kv_sharded`),
    so each rank attends every query against its own keys, without sinks;
    the ranks then weigh their outputs by the log-sum-exp (the merge).

    Args:
        q_nope, q_pe, cache_nope, cache_rope, seq_lens, block_tables,
            query_start_loc, distribution, mask_words: as `hy4_flash_mla`;
            `seq_lens` count every position, and the caches hold this rank's.
        rank: `[]` int32 rank.
        shards: Ranks sharing the caches.
        window_bq, prefill_bq: Query tokens per block for the requests before
            `distribution[1]` (decodes and verify windows) and after.
        bkv: Local keys per streamed block.
        skip_pages: Each block of prefill rows reads only the local pages its
            rows select (`page_lists`), `bkv` keys' worth at a time. On a v6e,
            a verify window's time goes mostly to its fixed costs, so the
            windows read every page.
        skip_min_context: With `skip_pages`, a step skips pages only when a
            prefill request reaches this many positions: building the lists
            costs about 60 us on a v6e, more than shorter prefills save.
        compact_prefill: In such a step, `dsa_compact_sc.compact_prefill_blocks`
            with its keyword arguments bound (`bq=compact_bq`,
            `bkv=compact_bkv`): each block of prefill rows attends over its
            selected groups copied to compact pages, when they fit, instead
            of streaming the pages it touches.
        compact_bq, compact_bkv: The blocks' rows and the compact KV block.
        compact_windows: With `compact_prefill`, the same function with its
            own compact pages, for the decodes and verify windows: each
            window (one block of `compact_bq` rows or fewer) attends over its
            selected groups in compact pages instead of every local page. A
            step with a long prefill compacts them, its copies first, so
            their attention overlaps the prefill blocks' copies; another
            step compacts them when a window reaches
            `compact_windows_min_context` positions.

    Returns:
        `[T, H, 512]` bf16 output over this rank's keys (zero for rows that
        see none, and past the scheduled tokens) and its `[T, H]` f32
        log-sum-exp (`LSE_NONE` for those rows).
    """
    if q_pe.shape[-1] != ROPE_LANES:
        assert q_pe.shape[-1] == ROPE, q_pe.shape
        q_pe = jnp.pad(q_pe, ((0, 0), (0, 0), (0, ROPE_LANES - ROPE)))
    num_tokens, heads, _ = q_nope.shape
    rank = jnp.asarray(rank, jnp.int32).reshape(())
    words = shard_words(mask_words, rank, shards)
    out = jnp.zeros(q_nope.shape, jnp.bfloat16)
    lse = jnp.full((num_tokens * heads, 128), LSE_NONE, jnp.float32)
    meta = (seq_lens, block_tables, query_start_loc)
    common = dict(
        shards=shards,
        bkv=bkv,
        sm_scale=sm_scale,
        k_scale=k_scale,
        vmem_limit_bytes=scoped_vmem_limit(0.75),
    )
    bounds = ((0, distribution[1], window_bq, False),)
    bounds += ((distribution[1], distribution[2], prefill_bq, True),)
    # With compaction, the windows' call runs inside the prefill branches,
    # after the SparseCore copy starts, so the copy overlaps it (xprof traces
    # on a v6e).
    windows = None
    if compact_windows is not None and compact_prefill is None:
        raise ValueError("compact_windows needs compact_prefill")

    def compacted_call(kv, plan, out, lse, zero_tail):
        blocks = jnp.stack([jnp.int32(0), plan.count, jnp.int32(0)])
        return _sharded_call(
            q_nope,
            q_pe,
            kv.cache_nope,
            kv.cache_rope,
            kv.words,
            out,
            lse,
            kv.seq_lens,
            kv.block_tables,
            plan.query_start_loc,
            blocks.astype(jnp.int32),
            bq=compact_bq,
            zero_tail=zero_tail,
            **{**common, "shards": 1, "bkv": compact_bkv},
        )

    def window_copies():
        assert compact_windows is not None
        return compact_windows(
            words,
            seq_lens,
            block_tables,
            query_start_loc,
            jnp.int32(0),
            distribution[1],
            cache_nope,
            cache_rope,
            rank,
        )

    for first, end, bq, zero_tail in bounds:
        segment = jnp.stack([jnp.int32(first), end, rank]).astype(jnp.int32)
        call = functools.partial(
            _sharded_call,
            q_nope,
            q_pe,
            cache_nope,
            cache_rope,
            words,
            bq=bq,
            zero_tail=zero_tail,
            **common,
        )
        if compact_prefill is not None and not zero_tail:

            def windows(out, lse, copies=None, segment=segment, call=call):
                """The windows' attention: over the pages, or over the
                compact pages of `copies` (`window_copies`) where they fit."""

                def pages(out, lse):
                    return call(out, lse, *meta, segment)

                if copies is None:
                    return pages(out, lse)
                kv, plan = copies

                def compact(out, lse):
                    return compacted_call(kv, plan, out, lse, False)

                return lax.cond(plan.use, compact, pages, out, lse)

            continue
        if not ((skip_pages or compact_prefill is not None) and zero_tail):
            out, lse = call(out, lse, *meta, segment)
            continue
        seqs = jnp.arange(seq_lens.shape[0], dtype=jnp.int32)
        in_call = (seqs >= first) & (seqs < end)
        longest = jnp.max(jnp.where(in_call, seq_lens, 0))

        def skipping(out, lse, segment=segment, first=first, end=end, bq=bq, call=call):
            lists = page_lists(words, query_start_loc, first, end, bq)
            return call(out, lse, *meta, segment, lists)

        def reading_all(out, lse, segment=segment, call=call):
            return call(out, lse, *meta, segment)

        long_path = skipping if skip_pages else reading_all
        short_path = reading_all
        if compact_prefill is not None:
            assert windows is not None

            def compacting(out, lse, first=first, end=end, fallback=long_path):
                assert compact_prefill is not None and windows is not None
                copies = None if compact_windows is None else window_copies()
                kv, plan = compact_prefill(
                    words,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    first,
                    end,
                    cache_nope,
                    cache_rope,
                    rank,
                )
                out, lse = windows(out, lse, copies)

                def compacted(out, lse):
                    return compacted_call(kv, plan, out, lse, True)

                return lax.cond(plan.use, compacted, fallback, out, lse)

            def plain(out, lse, read=reading_all, seqs=seqs):
                assert windows is not None
                if compact_windows is None:
                    return read(*windows(out, lse))
                in_windows = seqs < distribution[1]
                longest_window = jnp.max(jnp.where(in_windows, seq_lens, 0))

                def compacting_windows(out, lse):
                    assert windows is not None
                    return windows(out, lse, window_copies())

                out, lse = lax.cond(
                    longest_window >= compact_windows_min_context,
                    compacting_windows,
                    windows,
                    out,
                    lse,
                )
                return read(out, lse)

            long_path, short_path = compacting, plain
        out, lse = lax.cond(
            longest >= skip_min_context, long_path, short_path, out, lse
        )
    return out, lse.reshape(num_tokens, heads, 128)[..., 0]


def _fused_kernel(
    seq_lens_ref, block_tables_ref, cu_q_ref, dist_ref, *refs, phases, write
):
    """The phases' kernels one after another in one call: each `(kernel,
    scratch count, first, end, takes out_in)` attends the requests from
    `dist_ref[first]` (0 for None) to `dist_ref[end]`, writing its rows of
    the one output. With `write`, `(kernel, scratch count)` of
    `tensorcore_kv_write`, the step's latents go into the caches first (its
    copies end before it returns), and the phases read the written caches.
    """
    q_nope, q_pe, nope_in, rope_in, words, sinks, sink_col = refs[:7]
    refs = refs[7:]
    caches = (nope_in, rope_in)
    written = None
    if write is not None:
        kv_c, k_pe, out_hbm, nope_out, rope_out, *refs = refs
        written = (kv_c, k_pe, nope_in, rope_in, nope_out, rope_out)
    else:
        out_hbm, *refs = refs
    segments, scratch = refs[: len(phases)], refs[len(phases) :]
    if write is not None:
        assert written is not None
        write_kernel, count = write
        num_seqs, *scratch = scratch
        num_seqs[0] = dist_ref[2]
        write_kernel(
            seq_lens_ref,
            block_tables_ref,
            cu_q_ref,
            num_seqs,
            *written,
            *scratch[:count],
        )
        scratch = scratch[count:]
        caches = written[4:]
    at = 0
    for (kernel, count, first, end, out_in), segment in zip(phases, segments):
        segment[0] = jnp.int32(0) if first is None else dist_ref[first]
        segment[1] = dist_ref[end]
        args = (seq_lens_ref, block_tables_ref, cu_q_ref, segment, q_nope, q_pe)
        args += (*caches, words, sinks, sink_col)
        if out_in:
            args += (None,)
        kernel(*args, out_hbm, *scratch[at : at + count])
        at += count


def _fused_call(
    args,
    meta,
    distribution,
    decode_kw,
    verify_kw,
    prefill_kw,
    *,
    prefill_first: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    vmem_limit_bytes: int | None,
    write: tuple[jax.Array, jax.Array] | None = None,
):
    """The decode call, the verify call if `verify_kw` and the prefill call
    as one `pallas_call` (`_fused_kernel`), after the cache write of the
    step's latents `write` (`kv_c`, `k_pe`) if given: each call costs a
    launch and a copy of the page table into SMEM, 2 to 3 us on a v6e even
    with no requests, and a one-request step runs about 80 such calls.
    Returns the output, and with `write` the written caches."""
    q_nope, q_pe, cache_nope, cache_rope, words, sinks, sink_col = args
    seq_lens, block_tables, cu_q = meta
    statics = dict(window=window, sm_scale=sm_scale, k_scale=k_scale)
    kv = (q_nope, cache_nope, cache_rope, words, seq_lens, block_tables)
    # Each phase's (kernel, scratch, cost, name), first and end entries of the
    # distribution, and whether its kernel takes `out_in`.
    Parts = tuple[Callable[..., None], list, pl.CostEstimate, str]
    parts: list[tuple[Parts, int | None, int, bool]] = [
        (_decode_parts(*kv, **decode_kw, **statics), None, 0, False)
    ]
    if verify_kw is not None:
        parts.append((_call_parts(*kv, **verify_kw, **statics), 0, 1, True))
    parts.append((_call_parts(*kv, **prefill_kw, **statics), prefill_first, 2, True))
    phases, scratch, costs = [], [], []
    write_phase = None
    if write is not None:
        latents = (cache_nope, cache_rope, *write, seq_lens, block_tables, cu_q)
        write_kernel, write_scratch, write_cost = tensorcore_kv_write.write_kv_parts(
            *latents, k_scale=k_scale
        )
        write_phase = (write_kernel, len(write_scratch))
        scratch += [pltpu.SMEM((1,), jnp.int32), *write_scratch]
        costs.append(write_cost)
    for (kernel, phase_scratch, cost, _), first, end, out_in in parts:
        phases.append((kernel, len(phase_scratch), first, end, out_in))
        scratch.extend(phase_scratch)
        costs.append(cost)
    cost = estimate(
        flops=sum(c.flops for c in costs),
        transcendentals=sum(c.transcendentals for c in costs),
        bytes_accessed=sum(c.bytes_accessed for c in costs),
    )
    heads = q_nope.shape[1]
    name = f"hy4_flash_mla_fused-{'swa' if window else 'dsa'}-h{heads}"
    if verify_kw is not None:
        name += f"-v{verify_kw['bq']}"
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    in_specs = [hbm, hbm, hbm, hbm, hbm, smem, smem]
    out_shape = jax.ShapeDtypeStruct(q_nope.shape, jnp.bfloat16)
    extra, aliases, out_specs = (), {}, hbm
    if write is not None:
        name += "-kv"
        extra = write
        in_specs += [vmem, vmem]
        # The caches (call arguments 6 and 7) come back written.
        aliases = {6: 1, 7: 2}
        out_specs = [hbm, hbm, hbm]
        out_shape = (
            out_shape,
            jax.ShapeDtypeStruct(cache_nope.shape, cache_nope.dtype),
            jax.ShapeDtypeStruct(cache_rope.shape, cache_rope.dtype),
        )
    return pl.pallas_call(
        functools.partial(_fused_kernel, phases=tuple(phases), write=write_phase),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[pltpu.SMEM((2,), jnp.int32) for _ in phases] + scratch,
        ),
        out_shape=out_shape,
        input_output_aliases=aliases,
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=name,
    )(
        seq_lens,
        block_tables,
        cu_q,
        distribution.astype(jnp.int32),
        q_nope,
        q_pe,
        cache_nope,
        cache_rope,
        words,
        sinks.astype(jnp.float32),
        sink_col,
        *extra,
    )


def hy4_flash_mla(
    q_nope: jax.Array,
    q_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    sinks: jax.Array,
    sink_col: jax.Array,
    mask_words: jax.Array | None,
    *,
    window: int | None,
    sm_scale: float,
    k_scale: float = 1.0,
    prefill_bq: int = 128,
    decode_bkv: int = 1024,
    window_chunk: int = 256,
    decode_bufs: int = 6,
    prefill_bkv: int = 512,
    verify_bq: int | None = None,
    compact_verify: Callable[[Callable[..., jax.Array], jax.Array], jax.Array]
    | None = None,
    verify_depth: int | None = 4,
    verify_chunk: int | None = 64,
    prefill_chunk: int | None = 64,
    fused: bool = True,
    write: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """Latent MLA attention with sinks over the paged caches.

    Args:
        q_nope: `[T, H, 512]` bf16 absorbed queries.
        q_pe: `[T, H, 64]` bf16 RoPE queries, or `[T, H, 128]` with zeros past
            lane 64 (then not padded here).
        cache_nope: `u8[pages, page_size, 4, 128]`, this step's keys written.
        cache_rope: `u8[pages, page_size // 4, 4, 128]`.
        seq_lens: `[S]` KV lengths including this step's tokens.
        block_tables: `[S * pages_per_seq]` page table.
        query_start_loc: `[S + 1]`.
        distribution: `[3]` (decode end, verify end, request count); requests
            before the decode end have one query each, and with `verify_bq`
            the requests from there to the verify end at most `verify_bq`.
        sinks: `[H, L]` f32 stack of the layers' sink logits (columns).
        sink_col: `[1]` int32: this layer's column of `sinks`.
        mask_words: `[T, 1, W]` int32 group bits (DSA), or None with `window`.
        window: Sliding window, or None for DSA.
        sm_scale: Softmax scale.
        k_scale: FP8 cache scale.
        prefill_bq: Query tokens per block outside the decode call.
        decode_bkv, prefill_bkv: KV tokens per streamed block (`decode_bkv`
            at most the page).
        window_chunk: DMA tokens per piece of a sliding-window decode block,
            which spans the window in such pieces.
        decode_bufs: KV block buffers of the decode call, even (two in use,
            the rest in flight).
        verify_bq: Query tokens per block of the speculative verify windows,
            or None to run them with the prefill blocks.
        compact_verify: DSA only, with `verify_bq`: runs the verify windows
            as `compact_verify(run, out)`, where `run(out, kv, segment)`
            attends the requests of `segment` (default: the windows) over
            `kv`, `(cache_nope, cache_rope, mask_words, seq_lens,
            block_tables)` over pages holding just their selected groups, or
            over the caches without it (`dsa_compact_sc.attend_compacted`).
        verify_depth: KV blocks of the verify call in VMEM (a power of two:
            `verify_depth - 1` in flight) for its two-stage pipeline
            (`_verify_kernel`), or None to run the windows as `_kernel`.
        verify_chunk, prefill_chunk: A sliding-window verify window or
            prefill block reads its keys as one item in pieces of this many
            tokens, or with None as the aligned `prefill_bkv` blocks it spans
            (2 of 512 for a window of 8 queries, 2 or 3 for 128).
        fused: run the calls as one (`_fused_call`); a compacted verify call
            stays its own, after it.
        write: `(kv_c [T, 512], k_pe [T, 64])` bf16, this step's latents for
            the caches (`tensorcore_kv_write.write_kv`), written by the fused
            call before it attends; then `cache_nope` and `cache_rope` hold
            the caches before the write. Needs `fused` and no
            `compact_verify`.

    Returns:
        `[T, H, 512]` bf16; rows past the scheduled tokens are zero. With
        `write`, then the written caches.
    """
    if (window is None) == (mask_words is None):
        raise ValueError("give exactly one of window and mask_words")
    if q_pe.shape[-1] != ROPE_LANES:
        assert q_pe.shape[-1] == ROPE, q_pe.shape
        q_pe = jnp.pad(q_pe, ((0, 0), (0, 0), (0, ROPE_LANES - ROPE)))
    words = mask_words if mask_words is not None else jnp.zeros((1, 1, 128), jnp.int32)
    decode_end = distribution[0]
    common = dict(
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        vmem_limit_bytes=scoped_vmem_limit(0.75),
    )
    assert sinks.shape[0] == q_nope.shape[1], (sinks.shape, q_nope.shape)
    assert sink_col.shape == (1,) and sink_col.dtype == jnp.int32, sink_col
    args = (q_nope, q_pe, cache_nope, cache_rope, words, sinks, sink_col)
    meta = (seq_lens, block_tables, query_start_loc)
    decode_kw = dict(
        bkv=min(decode_bkv, cache_nope.shape[1]),
        window_chunk=min(window_chunk, cache_nope.shape[1]),
        num_bufs=decode_bufs,
    )
    if write is not None and not (fused and compact_verify is None):
        raise ValueError("write needs the fused call without compact_verify")
    if fused:
        verify_kw = None
        if verify_bq is not None and compact_verify is None:
            verify_kw = dict(
                bq=verify_bq,
                bkv=prefill_bkv,
                zero_tail=False,
                max_q_len=verify_bq,
                verify_depth=verify_depth,
                window_chunk=verify_chunk,
            )
        out = _fused_call(
            args,
            meta,
            distribution,
            decode_kw,
            verify_kw,
            dict(bq=prefill_bq, bkv=prefill_bkv, window_chunk=prefill_chunk),
            prefill_first=0 if verify_bq is None else 1,
            write=write,
            **common,
        )
        if verify_bq is None or compact_verify is None:
            return out
    else:
        out = _decode_call(
            *args,
            *meta,
            jnp.stack([jnp.int32(0), decode_end]).astype(jnp.int32),
            **decode_kw,
            **common,
        )
    prefill_start = decode_end
    if verify_bq is not None:
        prefill_start = distribution[1]
        verify = functools.partial(
            _call,
            q_nope,
            q_pe,
            cu_q=query_start_loc,
            sinks=sinks,
            sink_col=sink_col,
            bq=verify_bq,
            bkv=prefill_bkv,
            zero_tail=False,
            max_q_len=verify_bq,
            verify_depth=verify_depth,
            window_chunk=verify_chunk,
            **common,
        )
        windows = jnp.stack([decode_end, prefill_start]).astype(jnp.int32)

        def run(out, kv=None, segment=windows):
            if kv is None:
                kv = (cache_nope, cache_rope, words, seq_lens, block_tables)
            nope, rope, kv_words, kv_lens, kv_tables = kv
            return verify(
                cache_nope=nope,
                cache_rope=rope,
                words=kv_words,
                out=out,
                seq_lens=kv_lens,
                block_tables=kv_tables,
                segment=segment.astype(jnp.int32),
            )

        if compact_verify is None:
            out = run(out)
        else:
            assert window is None, "only DSA layers select groups to compact"
            out = compact_verify(run, out)
        if fused:
            return out
    return _call(
        *args,
        out,
        *meta,
        jnp.stack([prefill_start, distribution[2]]).astype(jnp.int32),
        bq=prefill_bq,
        bkv=prefill_bkv,
        window_chunk=prefill_chunk,
        **common,
    )
