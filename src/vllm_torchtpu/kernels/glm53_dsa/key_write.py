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
"""Pallas kernel for the GLM-5.3-Flash indexer key side: pool records and tail ring.

One call replaces the XLA program of ``glm53_dsa_indexer_write``: the ring
reads, softmax pooling, FWHT-128, ue8m0 FP8 quantization and record packing of
:mod:`kpool`, the ring scatter and the Index-K page writer. It updates ``aux``
in place (``input_output_aliases``).

The batch is walked as *segments*: the rows of one request inside one block,
which hold consecutive positions (vLLM lays out each request's rows
contiguously in position order). A segment with a pool completion reads its
block rows ``[0, ring_row0 + ring_size)`` (Index-K page and ring) into VMEM,
merges its records and ring entries there and writes the rows back; one
without moves only its new ring rows.

Records are computed 128 at a time with features on sublanes and records on
lanes, which is the page layout: field ``f`` of record ``r`` is word ``r % 128``
of page row ``(r // 128) + f * index_k_records // 128``. A step of at most 128
rows is one tile whose row t is batch row t, its pool tokens taken by static
shifts of the batch, as the XLA op does (decode, verify windows). Longer steps
put 128 consecutive records of a segment in a tile (strided row loads) and
gather the records of short segments row by row.

A decode step, one row per request, skips the segment walk: each row that
completes a pool reads its block's page, the others write their ring entry
directly, and records are computed in tiles of 128 batch rows (any number of
tiles) whose earlier pool tokens come from the pages read.

Numerics are those of the XLA program on TPU, bit for bit, in its operation
order. XLA's default ``xla_allow_excess_precision`` elides both
``f32 -> bf16 -> f32`` round trips of :func:`kpool.pool_compress` (after the
pooling and after the FWHT), so the served program rotates and quantizes
unrounded fp32 values; this kernel does the same
(``kpool.pool_compress(..., round_bf16=False)``).
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.glm53_dsa_pool_layout import Glm53DsaPoolLayout
from vllm_torchtpu.kernels.glm53_dsa import kpool

_LANES = 128
_SUBLANES = 8
# Records per compute tile (one per lane).
_TILE = 128
_FIELDS = kpool.RECORD_WORDS
_FIELD_ROWS = 40  # _FIELDS rounded up to whole sublane tiles
_WIDEN_ROWS = 256  # bf16 -> f32 rows per step
# Decode rows per loop step: records merged, copies started.
_MERGE_GROUP = 8
_DECODE_UNROLL = 8
# Segments with at least this many records are computed in dense tiles.
_DENSE_RECORDS = 16
_VMEM_LIMIT = 64 * 1024 * 1024
_VMEM_BUDGET = 48 * 1024 * 1024  # scratch; the rest is Mosaic's
# Half of the 1 MiB SMEM for prefetched rows + scratch, counted unpadded: the
# other half absorbs Mosaic's tile padding of the 2-D scratch.
_SMEM_BUDGET = 512 * 1024


def _butterfly(tiles: list[jax.Array], stride: int) -> list[jax.Array]:
    out = list(tiles)
    for k in range(len(tiles)):
        if k & stride == 0:
            a, b = tiles[k], tiles[k + stride]
            out[k], out[k + stride] = a + b, a - b
    return out


def _lane_gather(x: jax.Array, index: jax.Array) -> jax.Array:
    """``out[:, l] = x[:, index[:, l]]`` within one vreg row block."""
    return jnp.take_along_axis(x, index, axis=1, mode="promise_in_bounds")


def _ring_to_rows(word: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``[8, 128]`` ring words -> (k, gate) ``[8, 128]`` f32 in feature order.

    Word ``i`` holds bf16 features ``2i`` (low half) and ``2i + 1`` of
    ``concat(k, gate)``.
    """
    lane = jax.lax.broadcasted_iota(jnp.int32, word.shape, 1)
    odd = (lane & 1) == 1

    def half(base: int) -> jax.Array:
        w = _lane_gather(word, base + (lane >> 1))
        bits = jnp.where(odd, w & jnp.uint32(0xFFFF0000), w << 16)
        return jax.lax.bitcast_convert_type(bits, jnp.float32)

    return half(0), half(_LANES // 2)


def _rows_to_ring(k_bits: jax.Array, gate_bits: jax.Array) -> jax.Array:
    """Inverse of :func:`_ring_to_rows` on f32 bit patterns of bf16 values."""
    lane = jax.lax.broadcasted_iota(jnp.int32, k_bits.shape, 1)
    even = (lane * 2) & (_LANES - 1)
    low = lane < _LANES // 2
    lo = jnp.where(low, _lane_gather(k_bits, even), _lane_gather(gate_bits, even))
    hi = jnp.where(
        low, _lane_gather(k_bits, even + 1), _lane_gather(gate_bits, even + 1)
    )
    return (lo >> 16) | (hi & jnp.uint32(0xFFFF0000))


def _key_write_kernel(
    pos_ref,
    block_ref,
    qsl_ref,
    nseq_ref,
    k_hbm,
    gate_hbm,
    ape_ref,
    aux_in,
    aux_ref,
    k_ref,
    gate_ref,
    kf_ref,
    gf_ref,
    pages_ref,
    slot_k_ref,
    slot_g_ref,
    ring_raw_ref,
    pos_v_ref,
    blk_v_ref,
    feat_ref,
    bits_ref,
    words_ref,
    stage_k_ref,
    stage_g_ref,
    stage_w_ref,
    row_raw_ref,
    seg_ref,
    rec_ref,
    cand_ref,
    stage_ref,
    ring_ref,
    done_ref,
    alone_ref,
    alone_block_ref,
    alone_entry_ref,
    sems,
    *,
    layout: Glm53DsaPoolLayout,
    max_segments: int,
    pad: int,
    rowwise: bool,
    decode_tiles: int,
):
    del aux_in  # aliased to aux_ref
    tokens = k_ref.shape[0]
    num_seqs_cap = qsl_ref.shape[0] - 1
    bs = layout.block_size
    kp = layout.kpool
    rs = layout.ring_size
    ring0 = layout.ring_row0
    rows = ring0 + rs  # page rows moved per segment with records: records and ring
    records = layout.index_k_records
    halves = records // _LANES  # page rows per record field
    decode_rows = min(tokens, num_seqs_cap)  # rows of a one-row-per-request step
    sem_read, sem_write, sem_ring = sems.at[0], sems.at[1], sems.at[2]

    num_seqs = jnp.clip(nseq_ref[0], 0, num_seqs_cap)
    # Keys and gates arrive in VMEM (k_hbm is None) or are copied there.
    copies = [
        pltpu.make_async_copy(src, dst, sems.at[3 + i])
        for i, (src, dst) in enumerate(((k_hbm, k_ref), (gate_hbm, gate_ref)))
        if src is not None
    ]
    for copy in copies:
        copy.start()

    # 2. Keys and gates in f32: rows load at any offset from 32-bit scratch.
    def keys_to_f32():
        for copy in copies:
            copy.wait()

        def widen(start, size):
            kf_ref[pl.ds(pad + start, size)] = k_ref[pl.ds(start, size)].astype(
                jnp.float32
            )
            gf_ref[pl.ds(pad + start, size)] = gate_ref[pl.ds(start, size)].astype(
                jnp.float32
            )

        chunks, tail = divmod(tokens, _WIDEN_ROWS)

        def widen_chunk(i, carry):
            widen(pl.multiple_of(i * _WIDEN_ROWS, _WIDEN_ROWS), _WIDEN_ROWS)
            return carry

        jax.lax.fori_loop(0, chunks, widen_chunk, 0)
        if tail:
            widen(chunks * _WIDEN_ROWS, tail)

    # 3. Ring words, 8 rows at a time: of every row of a rowwise tile, else of
    #    the staged rows.
    def to_ring(src_k, src_g, start, dst):
        rows_ = pl.ds(start, _SUBLANES)
        stage_w_ref[pl.ds(dst, _SUBLANES)] = _rows_to_ring(
            jax.lax.bitcast_convert_type(src_k[rows_], jnp.uint32),
            jax.lax.bitcast_convert_type(src_g[rows_], jnp.uint32),
        )

    # 4. Records, one compute tile of up to 128 at a time.
    lane = jax.lax.broadcasted_iota(jnp.int32, (_FIELDS, _LANES), 1)

    def compute_words():
        ape = ape_ref[...]
        scores = [slot_g_ref[j] + ape[j : j + 1] for j in range(kp)]
        top = scores[0]
        for score in scores[1:]:
            top = jnp.maximum(top, score)
        acc = denom = None
        for j, score in enumerate(scores):
            prob = jnp.exp(score - top)
            term = slot_k_ref[j] * prob
            denom = prob if denom is None else denom + prob
            acc = term if acc is None else acc + term
        feat_ref[...] = (acc / denom).T
        tiles = [
            feat_ref[pl.ds(j + 64 * h, _SUBLANES, stride=_SUBLANES), :]
            for h in range(2)
            for j in range(_SUBLANES)
        ]
        for stride in (1, 2, 4):
            tiles = _butterfly(tiles, stride)
        for h in range(2):
            for j in range(_SUBLANES):
                feat_ref[pl.ds(j + 64 * h, _SUBLANES, stride=_SUBLANES), :] = tiles[
                    _SUBLANES * h + j
                ]
        t = [
            feat_ref[pl.ds(_SUBLANES * i, _SUBLANES), :]
            for i in range(kpool.INDEX_HEAD_DIM // _SUBLANES)
        ]
        for stride in (1, 2, 4, 8):
            t = _butterfly(t, stride)
        t = [v * jnp.float32(kpool.FWHT128_SCALE) for v in t]
        amax = jnp.abs(t[0])
        for v in t[1:]:
            amax = jnp.maximum(amax, jnp.abs(v))
        scale, inverse = kpool.ue8m0_scale(jnp.max(amax, axis=0, keepdims=True))
        fmax = kpool.FP8_E4M3_MAX
        values = jnp.concatenate([jnp.clip(v * inverse, -fmax, fmax) for v in t])
        q8 = values.astype(jnp.float8_e4m3fn)
        bits_ref[...] = jax.lax.bitcast_convert_type(q8, jnp.uint8).astype(jnp.uint32)
        words = bits_ref[pl.ds(0, 32, stride=4), :]
        for byte in range(1, 4):
            words = words | (bits_ref[pl.ds(byte, 32, stride=4), :] << (8 * byte))
        words_ref[pl.ds(0, 32), :] = words
        words_ref[pl.ds(32, _SUBLANES), :] = jnp.broadcast_to(
            jax.lax.bitcast_convert_type(scale, jnp.uint32), (_SUBLANES, _LANES)
        )
        return words_ref[...]

    def merge(s, half, words, mask):
        """Record lanes ``mask`` of ``words`` into page rows of ``half``."""
        rows_ = pl.ds(half, _FIELDS, stride=halves)
        pages_ref[s, rows_, :] = jnp.where(mask, words, pages_ref[s, rows_, :])

    # Decode: every request holds one row, request i in row i (a single-row
    # segment). Rows are read and written by row: no segment walk or staging,
    # and tile row t is batch row t, its other pool tokens from the ring.
    def decode_lists():
        """Whether this is a decode step; rows that complete a pool (done_ref)
        and rows that only write their ring entry (alone_ref, with its block
        and page row), in row order; per tile i, the completions of tiles <= i."""

        def chunk(i, carry):
            ok, n_done, n_alone = carry
            for u in range(_SUBLANES):
                t = i * _SUBLANES + u
                live = t < num_seqs
                row = jnp.minimum(t, decode_rows - 1)  # the chunk's tail is not live
                p = pos_ref[row]
                keep = live & (block_ref[row] >= 0) & (p >= 0)
                done = jax.lax.rem(p, kp) == kp - 1
                # Unconditional stores: a slot not counted is overwritten.
                done_ref[n_done] = t
                alone_ref[n_alone] = t
                alone_block_ref[n_alone] = block_ref[row]
                alone_entry_ref[n_alone] = ring0 + jax.lax.rem(p, rs)
                ok &= (qsl_ref[row] == t) | jnp.logical_not(live)
                n_done += (keep & done).astype(jnp.int32)
                n_alone += (keep & jnp.logical_not(done)).astype(jnp.int32)
            return ok, n_done, n_alone

        def walk():
            carry = (jnp.bool_(True), jnp.int32(0), jnp.int32(0))
            ends = []
            for i in range(decode_tiles):
                stop = jnp.minimum(num_seqs, (i + 1) * _TILE)
                per_tile = _TILE // _SUBLANES
                carry = jax.lax.fori_loop(
                    i * per_tile, pl.cdiv(stop, _SUBLANES), chunk, carry
                )
                ends.append(carry[1])
            return carry[0], *ends, carry[2]

        # A decode step has as many rows as requests; other steps skip the walk.
        rows_are_requests = (num_seqs <= tokens) & (qsl_ref[num_seqs] == num_seqs)
        decode, *ends, num_alone = jax.lax.cond(
            rows_are_requests,
            walk,
            lambda: (jnp.bool_(False), *[jnp.int32(0)] * (decode_tiles + 1)),
        )
        return decode, ends, num_alone

    def wait_all(count, buffer, sem, most):
        """Waits for ``count`` copies the size of ``buffer(1)``: semaphores count
        bytes, so one wait per set bit of ``count`` (``count <= most``)."""
        for bit in reversed(range(most.bit_length())):
            size = 1 << bit
            pl.when((count & size) != 0)(
                lambda: pltpu.make_async_copy(buffer(size), buffer(size), sem).wait()
            )

    def decode_step(ends, num_alone):
        num_done = ends[-1]

        # Row t's page is pages_ref[t].
        def row_page_copy(c, *, write: bool):
            t = done_ref[c]
            hbm = aux_ref.at[block_ref[t], pl.ds(0, rows)]
            vmem = pages_ref.at[t, pl.ds(0, rows)]
            src, dst = (vmem, hbm) if write else (hbm, vmem)
            return pltpu.make_async_copy(src, dst, sem_write if write else sem_read)

        def ring_copy(c):
            return pltpu.make_async_copy(
                stage_w_ref.at[pl.ds(alone_ref[c], 1)],
                aux_ref.at[alone_block_ref[c], pl.ds(alone_entry_ref[c], 1)],
                sem_ring,
            )

        def for_each(count, action):
            """``action(c)`` for c < count, unrolled: short loop steps cost more
            than their bodies."""

            def body(i, carry):
                for u in range(_DECODE_UNROLL):
                    c = i * _DECODE_UNROLL + u
                    pl.when(c < count)(lambda: action(c))
                return carry

            jax.lax.fori_loop(0, pl.cdiv(count, _DECODE_UNROLL), body, 0)

        # Rows that complete a pool read their block rows [0, rows) now.
        for_each(num_done, lambda c: row_page_copy(c, write=False).start())
        keys_to_f32()
        for i in range(pl.cdiv(decode_rows, _SUBLANES)):
            to_ring(kf_ref, gf_ref, pad + _SUBLANES * i, _SUBLANES * i)
        for_each(num_alone, lambda c: ring_copy(c).start())

        def page(size):
            return pages_ref.at[pl.ds(0, size), pl.ds(0, rows)]

        wait_all(num_done, page, sem_read, decode_rows)

        if rs == kp:
            # A completing row's earlier pool tokens are its ring entries
            # 0 .. kp - 2: slot j of a tile is one row of each row's page.
            def ring_slot(i, j):
                tile_rows = min(_TILE, decode_rows - i * _TILE)
                return pages_ref[pl.ds(i * _TILE, tile_rows), ring0 + j, :]
        else:

            def ring_rows(c):
                """Row t's earlier pool tokens, to rows ``kp * t + j``."""
                t = done_ref[c]
                first = ring0 + jax.lax.rem(pos_ref[t] - (kp - 1), rs)
                row_raw_ref[pl.ds(kp * t, kp - 1)] = pages_ref[t, pl.ds(first, kp - 1)]

            for_each(num_done, ring_rows)

            def ring_slot(i, j):
                return row_raw_ref[pl.ds(kp * i * _TILE + j, _TILE, stride=kp)]

        def merge_rows(lo, hi, base):
            """Records of completions [lo, hi) of the tile at row ``base``, a
            group at a time so that their lane moves overlap. A group's tail
            repeats completion hi - 1 (an idempotent merge); every page goes out
            once, after its group's merges."""
            words = words_ref[...]

            def group(g, carry):
                first = lo + g * _MERGE_GROUP
                done = [jnp.minimum(first + u, hi - 1) for u in range(_MERGE_GROUP)]
                ts = [done_ref[c] for c in done]
                ps = [pos_ref[t] for t in ts]
                recs = [jax.lax.rem(p // kp, records) for p in ps]
                moved = [
                    pltpu.roll(words, (r % _LANES - t + base) % _LANES, 1)
                    for r, t in zip(recs, ts)
                ]
                for t, p, r, m in zip(ts, ps, recs, moved):
                    merge(t, r // _LANES, m[:_FIELDS], lane == r % _LANES)
                    entry = ring0 + jax.lax.rem(p, rs)
                    pages_ref[t, pl.ds(entry, 1)] = stage_w_ref[pl.ds(t, 1)]
                for u, c in enumerate(done):
                    pl.when(first + u < hi)(
                        lambda: row_page_copy(c, write=True).start()
                    )
                return carry

            jax.lax.fori_loop(0, pl.cdiv(hi - lo, _MERGE_GROUP), group, 0)

        for i in range(decode_tiles):
            lo = ends[i - 1] if i else 0

            @pl.when(ends[i] > lo)
            def _():
                here = pl.ds(pad + i * _TILE, _TILE)
                slot_k_ref[kp - 1] = kf_ref[here]
                slot_g_ref[kp - 1] = gf_ref[here]
                for j in range(kp - 1):
                    raw = ring_slot(i, j)
                    ring_k, ring_g = _ring_to_rows(raw)
                    slot_k_ref[j, pl.ds(0, raw.shape[0])] = ring_k
                    slot_g_ref[j, pl.ds(0, raw.shape[0])] = ring_g
                compute_words()
                merge_rows(lo, ends[i], i * _TILE)

        wait_all(num_done, page, sem_write, decode_rows)
        wait_all(
            num_alone,
            lambda size: stage_w_ref.at[pl.ds(0, size)],
            sem_ring,
            decode_rows,
        )

    def general_step():
        # 1. Segments: the rows of one request inside one block. Per segment s:
        #    seg_ref[:, s] = (first row, rows, first position, block, completions,
        #    first completing position). Segments with completions are listed in
        #    rec_ref (their block rows [0, rows) are read now and written back at
        #    the end); the last ring_size rows of every segment are staged for the
        #    ring, and those of segments without completions listed in ring_ref.
        def page_copy(s, *, write: bool):
            hbm = aux_ref.at[seg_ref[3, s], pl.ds(0, rows)]
            vmem = pages_ref.at[s, pl.ds(0, rows)]
            src, dst = (vmem, hbm) if write else (hbm, vmem)
            return pltpu.make_async_copy(src, dst, sem_write if write else sem_read)

        def per_request(i, counts):
            start = jnp.clip(qsl_ref[i], 0, tokens)
            end = jnp.clip(qsl_ref[i + 1], start, tokens)

            def cond(c):
                return (c[0] < end) & (c[1] < max_segments)

            def body(c):
                t, n_seg, n_rec_seg, n_staged, n_ring = c
                p = pos_ref[t]
                b = block_ref[t]
                n = jnp.minimum(end - t, bs - jax.lax.rem(jnp.maximum(p, 0), bs))
                keep = (b >= 0) & (p >= 0)
                q0 = p + (kp - 1) - jax.lax.rem(p, kp)
                n_rec = jnp.where(keep & (q0 < p + n), (p + n - 1 - q0) // kp + 1, 0)
                last = jnp.where(keep, jnp.minimum(n, rs), 0)
                # A rowwise tile converts every row; otherwise rows are staged.
                first_key = t + n - last if rowwise else n_staged
                # Stores past this segment's entries (a dropped segment, staged rows
                # past `last`) are overwritten by the next segment or never read:
                # stores cost less than branches here.
                for i, v in enumerate((t, n, p, b, n_rec, q0, first_key)):
                    seg_ref[i, n_seg] = v

                @pl.when(n_rec > 0)
                def _():
                    rec_ref[n_rec_seg] = n_seg
                    page_copy(n_seg, write=False).start()

                spare = ring_ref.shape[0] - 1
                for i in range(rs):
                    key = first_key + i
                    stage_ref[0, key] = t + n - last + i
                    stage_ref[1, key] = n_seg
                    stage_ref[2, key] = jax.lax.rem(p + n - last + i, rs)
                    # Rows of segments with completions go out with the page.
                    ring_ref[jnp.where(n_rec > 0, spare, n_ring + i)] = key

                ring_only = jnp.where(n_rec > 0, 0, last)
                return (
                    t + n,
                    n_seg + keep.astype(jnp.int32),
                    n_rec_seg + (n_rec > 0).astype(jnp.int32),
                    n_staged + last,
                    n_ring + ring_only,
                )

            return jax.lax.while_loop(cond, body, (start, *counts))[1:]

        zero = jnp.int32(0)
        _, num_rec_segments, num_staged, num_ring = jax.lax.fori_loop(
            0, num_seqs, per_request, (zero, zero, zero, zero)
        )

        def for_record_segments(action):
            def body(i, carry):
                action(rec_ref[i])
                return carry

            jax.lax.fori_loop(0, num_rec_segments, body, 0)

        keys_to_f32()

        if rowwise:
            for i in range(pl.cdiv(tokens, _SUBLANES)):
                to_ring(kf_ref, gf_ref, pad + _SUBLANES * i, _SUBLANES * i)
        else:

            def gather_staged(i, carry):
                row = pad + stage_ref[0, i]
                stage_k_ref[pl.ds(i, 1)] = kf_ref[pl.ds(row, 1)]
                stage_g_ref[pl.ds(i, 1)] = gf_ref[pl.ds(row, 1)]
                return carry

            jax.lax.fori_loop(0, num_staged, gather_staged, 0)

            def convert_ring(i, carry):
                start = pl.multiple_of(i * _SUBLANES, _SUBLANES)
                to_ring(stage_k_ref, stage_g_ref, start, start)
                return carry

            jax.lax.fori_loop(0, pl.cdiv(num_staged, _SUBLANES), convert_ring, 0)

        def ring_copy(i):
            row = ring_ref[i]
            return pltpu.make_async_copy(
                stage_w_ref.at[pl.ds(row, 1)],
                aux_ref.at[
                    seg_ref[3, stage_ref[1, row]], pl.ds(ring0 + stage_ref[2, row], 1)
                ],
                sem_ring,
            )

        def for_ring_only_rows(action):
            def body(i, carry):
                action(i)
                return carry

            jax.lax.fori_loop(0, num_ring, body, 0)

        # Segments without a completion read nothing: their ring rows go out now.
        for_ring_only_rows(lambda i: ring_copy(i).start())

        def wait_pages():
            for_record_segments(lambda s: page_copy(s, write=False).wait())

        # Ring rows of segments with records go out with their page, after every
        # ring read of the page.
        def write_page(s):
            first = seg_ref[6, s]
            for i in range(rs):

                @pl.when(i < jnp.minimum(seg_ref[1, s], rs))
                def _():
                    row = first + i
                    entry = ring0 + stage_ref[2, row]
                    pages_ref[s, pl.ds(entry, 1)] = stage_w_ref[pl.ds(row, 1)]

            page_copy(s, write=True).start()

        def ring_slot(s, token, j, index):
            """Slot j of tile row ``index`` from segment s's ring entry of ``token``."""
            word = pages_ref[s, pl.ds(ring0 + jax.lax.rem(token, rs), 1), :]
            ring_k, ring_g = _ring_to_rows(jnp.broadcast_to(word, (_SUBLANES, _LANES)))
            slot_k_ref[j, pl.ds(index, 1)] = ring_k[:1]
            slot_g_ref[j, pl.ds(index, 1)] = ring_g[:1]

        if rowwise:
            # 4. Steps of at most 128 rows: tile row t is batch row t. Slot j of
            #    row t is row t - (kp - 1 - j) when that row holds the same block and
            #    the previous position, else its ring row, from the page read.
            def splat(t, carry):
                pos_v_ref[pl.ds(pad + t, 1)] = jnp.full(
                    (1, _LANES), pos_ref[t], jnp.int32
                )
                blk_v_ref[pl.ds(pad + t, 1)] = jnp.full(
                    (1, _LANES), block_ref[t], jnp.int32
                )
                return carry

            jax.lax.fori_loop(0, tokens, splat, 0)
            here = pl.ds(pad, _TILE)
            row = jax.lax.broadcasted_iota(jnp.int32, (_TILE, _LANES), 0)
            pos_v, blk_v = pos_v_ref[here], blk_v_ref[here]
            slot_k_ref[kp - 1] = kf_ref[here]
            slot_g_ref[kp - 1] = gf_ref[here]
            wait_pages()

            def ring_rows(s):
                """Segment s's ring rows of its first completion, to tile rows
                ``kp * row + j`` (slot j of tile row ``row``)."""
                t, p, q0 = seg_ref[0, s], seg_ref[2, s], seg_ref[5, s]

                @pl.when(q0 - (kp - 1) < p)
                def _():
                    first = ring0 + jax.lax.rem(q0 - (kp - 1), rs)
                    ring_raw_ref[pl.ds(kp * (t + q0 - p), kp - 1)] = pages_ref[
                        s, pl.ds(first, kp - 1)
                    ]

            for_record_segments(ring_rows)
            for j in range(kp - 1):
                back = kp - 1 - j
                prev = pl.ds(pad - back, _TILE)
                in_batch = (
                    (row >= back)
                    & (blk_v_ref[prev] == blk_v)
                    & (pos_v_ref[prev] == pos_v - back)
                )
                ring_k, ring_g = _ring_to_rows(ring_raw_ref[pl.ds(j, _TILE, stride=kp)])
                slot_k_ref[j] = jnp.where(in_batch, kf_ref[prev], ring_k)
                slot_g_ref[j] = jnp.where(in_batch, gf_ref[prev], ring_g)
            tile_words = compute_words()

            def merge_segment(s):
                t, p, n_rec, q0 = (seg_ref[i, s] for i in (0, 2, 4, 5))

                def merge_record(i, carry):
                    q = q0 + kp * i
                    c = t + q - p
                    r = jax.lax.rem(q // kp, records)
                    target = r % _LANES
                    moved = pltpu.roll(tile_words, (target - c) % _LANES, 1)[:_FIELDS]
                    merge(s, r // _LANES, moved, lane == target)
                    return carry

                jax.lax.fori_loop(0, n_rec, merge_record, 0)
                write_page(s)

            for_record_segments(merge_segment)
        else:
            wait_pages()  # sparse tiles read ring rows from the pages

            # 4a. Long segments: 128 consecutive records per tile, slot j of record
            #     lane l at row base_j + kp * l (strided loads), merged with one
            #     lane mask.
            def dense_segment(s):
                t, n, p, n_rec, q0 = (seg_ref[i, s] for i in (0, 1, 2, 4, 5))
                r0 = jax.lax.rem(q0, bs) // kp
                r1 = r0 + n_rec - 1
                for h in range(halves):

                    @pl.when(
                        (n_rec >= _DENSE_RECORDS)
                        & (r0 < (h + 1) * _LANES)
                        & (r1 >= h * _LANES)
                    )
                    def _():
                        base = pad + t - jax.lax.rem(p, bs) + kp * _LANES * h
                        for j in range(kp):
                            rows_ = pl.ds(base + j, _TILE, stride=kp)
                            slot_k_ref[j] = kf_ref[rows_]
                            slot_g_ref[j] = gf_ref[rows_]
                        first = r0 - h * _LANES

                        @pl.when((first >= 0) & (q0 - (kp - 1) < p))
                        def _():
                            for j in range(kp - 1):
                                token = q0 - (kp - 1) + j
                                pl.when(token < p)(
                                    lambda: ring_slot(s, token, j, first)
                                )

                        words = compute_words()[:_FIELDS]
                        mask = (lane >= first) & (lane <= r1 - h * _LANES)
                        merge(s, h, words, mask)

            for_record_segments(dense_segment)

            # 4b. Short segments (decode, verify windows): records gathered row by row
            #     into tile rows; ring tokens staged raw and converted per tile.
            def compute_sparse(count):
                def convert(i, carry):
                    rows_ = pl.ds(pl.multiple_of(i * _SUBLANES, _SUBLANES), _SUBLANES)
                    for j in range(kp - 1):
                        ring_k, ring_g = _ring_to_rows(ring_raw_ref[j, rows_])
                        ring_raw_ref[j, rows_] = jax.lax.bitcast_convert_type(
                            ring_k, jnp.uint32
                        )
                        ring_raw_ref[kp - 1 + j, rows_] = jax.lax.bitcast_convert_type(
                            ring_g, jnp.uint32
                        )
                    return carry

                jax.lax.fori_loop(0, pl.cdiv(count, _SUBLANES), convert, 0)

                def place(c, carry):
                    from_ring = cand_ref[2, c]
                    for j in range(kp - 1):

                        @pl.when((from_ring >> j) & 1 == 1)
                        def _():
                            slot_k_ref[j, pl.ds(c, 1)] = jax.lax.bitcast_convert_type(
                                ring_raw_ref[j, pl.ds(c, 1)], jnp.float32
                            )
                            slot_g_ref[j, pl.ds(c, 1)] = jax.lax.bitcast_convert_type(
                                ring_raw_ref[kp - 1 + j, pl.ds(c, 1)], jnp.float32
                            )

                    return carry

                jax.lax.fori_loop(0, count, place, 0)
                tile_words = compute_words()

                def merge_one(c, carry):
                    s, r = cand_ref[0, c], cand_ref[1, c]
                    target = r % _LANES
                    moved = pltpu.roll(tile_words, (target - c) % _LANES, 1)[:_FIELDS]
                    merge(s, r // _LANES, moved, lane == target)
                    return carry

                jax.lax.fori_loop(0, count, merge_one, 0)

            def sparse_segment(s, count):
                t, p, n_rec, q0 = (seg_ref[i, s] for i in (0, 2, 4, 5))
                n_rec = jnp.where(n_rec < _DENSE_RECORDS, n_rec, 0)

                def per_record(i, count):
                    q = q0 + kp * i
                    c = count
                    from_ring = jnp.int32(0)
                    for j in range(kp):
                        token = q - (kp - 1) + j
                        row = pad + t + token - p
                        in_batch = token >= p

                        @pl.when(in_batch)
                        def _():
                            slot_k_ref[j, pl.ds(c, 1)] = kf_ref[pl.ds(row, 1)]
                            slot_g_ref[j, pl.ds(c, 1)] = gf_ref[pl.ds(row, 1)]

                        if j < kp - 1:

                            @pl.when(jnp.logical_not(in_batch))
                            def _():
                                entry = ring0 + jax.lax.rem(token, rs)
                                word = pages_ref[s, pl.ds(entry, 1), :]
                                ring_raw_ref[j, pl.ds(c, 1)] = word

                            from_ring = from_ring | (
                                jnp.logical_not(in_batch).astype(jnp.int32) << j
                            )
                    cand_ref[0, c] = s
                    cand_ref[1, c] = jax.lax.rem(q // kp, records)
                    cand_ref[2, c] = from_ring
                    count = count + 1

                    def flush():
                        compute_sparse(_TILE)
                        return jnp.int32(0)

                    return jax.lax.cond(count == _TILE, flush, lambda: count)

                return jax.lax.fori_loop(0, n_rec, per_record, count)

            left = jax.lax.fori_loop(
                0, num_rec_segments, lambda i, c: sparse_segment(rec_ref[i], c), zero
            )
            pl.when(left > 0)(lambda: compute_sparse(left))

        if not rowwise:
            for_record_segments(write_page)
        for_record_segments(lambda s: page_copy(s, write=True).wait())
        for_ring_only_rows(lambda i: ring_copy(i).wait())

    if decode_tiles:
        decode, ends, num_alone = decode_lists()
        pl.when(decode)(lambda: decode_step(ends, num_alone))
        pl.when(jnp.logical_not(decode))(general_step)
    else:
        general_step()


def _with_keys_in_vmem(kernel):
    """``kernel`` taking its k and gate operands as its k and gate buffers."""

    def wrapped(pos, block, qsl, nseq, k, gate, ape, aux_in, aux, *scratch):
        return kernel(
            pos, block, qsl, nseq, None, None, ape, aux_in, aux, k, gate, *scratch
        )

    return wrapped


def max_segments(tokens: int, num_seqs: int, layout: Glm53DsaPoolLayout) -> int:
    """Most (request, block) segments a step of ``tokens`` rows can hold."""
    return min(tokens, tokens // layout.block_size + 2 * num_seqs)


class _Plan(NamedTuple):
    """Static shape of one call: tiling mode and scratch."""

    segments: int
    rowwise: bool
    pad: int
    decode_tiles: int
    keys_in_vmem: bool
    vmem: list[tuple[tuple[int, ...], jnp.dtype]]
    smem: list[tuple[int, ...]]

    @property
    def scratch(self) -> list[tuple[tuple[int, ...], jnp.dtype]]:
        """VMEM scratch: every buffer but k and gate when they are operands."""
        return self.vmem[2:] if self.keys_in_vmem else self.vmem

    @property
    def vmem_bytes(self) -> int:
        return sum(math.prod(shape) * jnp.dtype(dt).itemsize for shape, dt in self.vmem)

    def smem_bytes(self, tokens: int, num_seqs: int) -> int:
        # int32 scalars: pos and block per row, query_start_loc, num_seqs, scratch.
        return 4 * (2 * tokens + num_seqs + 2 + sum(math.prod(s) for s in self.smem))

    def fits(self, tokens: int, num_seqs: int) -> bool:
        return (
            self.vmem_bytes <= _VMEM_BUDGET
            and self.smem_bytes(tokens, num_seqs) <= _SMEM_BUDGET
        )


def _plan(
    layout: Glm53DsaPoolLayout, tokens: int, num_seqs: int, decode: bool
) -> _Plan:
    segments = max_segments(tokens, num_seqs, layout)
    kp = layout.kpool
    # Up to 128 rows are one tile, rows on sublanes; longer steps go by segment.
    rowwise = tokens <= _TILE
    # Rows read before and after the batch: a rowwise tile reads kp - 1 rows
    # back; dense tiles read up to 128 records' rows either side of a segment.
    pad = _SUBLANES if rowwise else _LANES * kp
    padded = 2 * pad + (_TILE if rowwise else -(-tokens // _SUBLANES) * _SUBLANES)
    ring_raw = (kp * _TILE, _LANES) if rowwise else (2 * (kp - 1), _TILE, _LANES)
    staged = (
        _TILE if rowwise else -(-segments * layout.ring_size // _SUBLANES) * _SUBLANES
    )
    stage_slots = staged + layout.ring_size  # room for the walk's spare stores
    page_rows = -(-(layout.ring_row0 + layout.ring_size) // _SUBLANES) * _SUBLANES
    flags = padded if rowwise else _SUBLANES
    # A decode step (one row per request) has at most num_seqs rows.
    decode_tiles = -(-min(tokens, num_seqs) // _TILE) if decode else 0
    decode_slots = max(decode_tiles * _TILE, _SUBLANES)
    # Ring rows gathered per completing row (decode, ring deeper than a pool).
    raw_rows = kp * decode_slots if layout.ring_size > kp else _SUBLANES
    # Steps no longer than the request cap (decode, short mixed steps) take k
    # and gate in VMEM; longer ones copy them in behind the segment walk.
    keys_in_vmem = tokens <= num_seqs
    f32, u32, i32 = jnp.float32, jnp.uint32, jnp.int32
    vmem = [
        ((tokens, _LANES), jnp.bfloat16),  # k (the operand when keys_in_vmem)
        ((tokens, _LANES), jnp.bfloat16),  # gate (likewise)
        ((padded, _LANES), f32),  # k in f32
        ((padded, _LANES), f32),  # gate in f32
        ((segments, page_rows, _LANES), u32),  # pages
        ((kp, _TILE, _LANES), f32),  # slot k
        ((kp, _TILE, _LANES), f32),  # slot gate
        (ring_raw, u32),
        ((flags, _LANES), i32),  # rowwise positions
        ((flags, _LANES), i32),  # rowwise blocks
        ((kpool.INDEX_HEAD_DIM, _LANES), f32),  # features x records
        ((kpool.INDEX_HEAD_DIM, _LANES), u32),  # fp8 bits
        ((_FIELD_ROWS, _LANES), u32),  # record words
        ((staged, _LANES), f32),  # staged k
        ((staged, _LANES), f32),  # staged gate
        ((staged, _LANES), u32),  # ring words
        ((raw_rows, _LANES), u32),  # decode ring rows
    ]
    smem = [
        (7, segments),
        (segments,),
        (3, _TILE),
        (3, stage_slots),
        (stage_slots + 1,),
        *[(decode_slots,)] * 4,  # decode lists: done; alone, its block and row
    ]
    return _Plan(segments, rowwise, pad, decode_tiles, keys_in_vmem, vmem, smem)


def supports(layout: Glm53DsaPoolLayout, tokens: int, num_seqs: int) -> bool:
    """Steps the kernel takes: whole 128-record page rows per field, and a
    ``tokens``-row step of ``num_seqs`` requests whose scratch fits VMEM and SMEM."""
    return _fitting_plan(layout, tokens, num_seqs) is not None


def _fitting_plan(
    layout: Glm53DsaPoolLayout, tokens: int, num_seqs: int
) -> _Plan | None:
    """The plan with the decode path when its scratch fits, else without."""
    if not (
        layout.index_k_records % _LANES == 0
        and layout.index_k_records * layout.kpool == layout.block_size
        and layout.kpool == kpool.INDEX_KPOOL
        and layout.ring_size % layout.kpool == 0  # a pool's ring rows are contiguous
    ):
        return None
    for decode in (True, False):
        plan = _plan(layout, tokens, num_seqs, decode)
        if plan.fits(tokens, num_seqs):
            return plan
    return None


def write_pool_keys(
    aux: jax.Array,
    k: jax.Array,
    gate: jax.Array,
    ape: jax.Array,
    pos: jax.Array,
    block: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array,
    *,
    layout: Glm53DsaPoolLayout,
    interpret: bool = False,
) -> jax.Array:
    """Write a step's completed pool records and ring entries into ``aux``.

    Args:
        aux: ``[num_blocks, aux_rows, 128]`` uint32 Index-K + ring owner.
        k, gate: ``[T, 128]`` bf16.
        ape: ``[kpool, 128]`` fp32 pool position bias.
        pos: ``[T]`` int32 row positions, -1 for padding.
        block: ``[T]`` int32 physical block of each row, -1 where invalid.
        query_start_loc: ``[S + 1]`` int32; rows of one request hold
            consecutive positions.
        num_seqs: ``[1]`` int32 valid requests.

    Returns:
        The updated ``aux``; equal, bit for bit, to the XLA write program on TPU.
    """
    tokens = k.shape[0]
    num_seqs_cap = query_start_loc.shape[0] - 1
    plan = _fitting_plan(layout, tokens, num_seqs_cap)
    if plan is None:
        raise ValueError(f"unsupported step: {tokens} rows, {layout}")
    kernel = functools.partial(
        _key_write_kernel,
        layout=layout,
        max_segments=plan.segments,
        pad=plan.pad,
        rowwise=plan.rowwise,
        decode_tiles=plan.decode_tiles,
    )
    keys = pl.BlockSpec(memory_space=pltpu.VMEM if plan.keys_in_vmem else pl.ANY)
    if plan.keys_in_vmem:
        kernel = _with_keys_in_vmem(kernel)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(aux.shape, aux.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(),
            in_specs=[
                keys,
                keys,
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                *(pltpu.VMEM(shape, dt) for shape, dt in plan.scratch),
                *(pltpu.SMEM(shape, jnp.int32) for shape in plan.smem),
                pltpu.SemaphoreType.DMA((5,)),
            ],
        ),
        input_output_aliases={7: 0},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="glm53_dsa_key_write",
    )(pos, block, query_start_loc, num_seqs, k, gate, ape.astype(jnp.float32), aux)
