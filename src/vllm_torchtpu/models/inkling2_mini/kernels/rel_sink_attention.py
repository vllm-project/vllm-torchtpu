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
"""Pallas paged attention with Inkling2's relative bias and per-token sink.

Same contract as ``ops.attention.rel_sink_paged_attention``. One kernel call
per layer:

1. writes this step's K/V rows into their pages, one DMA per touched page;
2. runs every decode request (one query row per head), then every q block of
   ``block_q`` tokens of the other requests. Each walks its KV in blocks of
   whole pages read straight from the cache (from the window's first page on
   local layers), double-buffered across blocks and requests, with an online
   softmax seeded by the sink (``m = sink``, ``l = 1``);
3. adds the relative bias on the key blocks within ``rel_extent`` of the
   block's first query: one matmul of the block's ``rel_states`` against a
   window of the reversed, zero-padded ``rel_proj``, aligned to the block by a
   lane roll of that small window, then a strided roll that moves row ``c``
   by ``c`` (the relative shift of Transformer-XL), all in VMEM.

Queries, relative states with sinks, and the output move as fp32 ``[T, 1, w]``
rows: a token is then a leading (untiled) dim, so its DMAs may start and end at
any token, and the ``(1, 128)`` tiles of a one-row minor dim pad nothing.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import merge_kv
from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import (
    align_to,
    cdiv,
    get_dtype_packing,
)

_NEG = float(jnp.finfo(jnp.float32).min)
_LANES = 128
# Counter slots in SMEM: work-list lengths, input / KV-consumed / output slot
# counters, rows pending per output slot, the KV prefetch cursor (item, block,
# count) and the rows in flight per KV slot.
_N_DEC, _N_PRE, _IN_CNT, _KV_CNT, _OUT_CNT, _OUT_PEND = 0, 1, 2, 3, 4, 5
_LA_ITEM, _LA_BLOCK, _KV_FETCH, _KV_ROWS = 7, 8, 9, 10


@dataclasses.dataclass(frozen=True)
class _Geometry:
    num_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rank: int  # d_rel
    rel_extent: int
    page_size: int
    pages_per_seq: int
    num_pages: int
    max_num_seqs: int
    kv_rows: int  # cache dim 2: packed K/V head rows per token
    kv_packing: int
    window: int | None
    block_q: int
    block_kv_prefill: int
    block_kv_decode: int
    kv_slots: int
    sm_scale: float
    compute_dtype: jnp.dtype
    bias_dtype: jnp.dtype

    @property
    def group(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @staticmethod
    def bias_width(block_q: int, block_kv: int) -> int:
        """Lanes of a block's ``rel_proj`` window: the ``block_kv + block_q -
        1`` columns it reads plus up to 127 of alignment."""
        return align_to(block_kv + block_q + _LANES - 2, _LANES)

    def phases(self) -> tuple[tuple[int, int], ...]:
        """``(block_q, block_kv)`` of the decode and the prefill phase."""
        return ((1, self.block_kv_decode), (self.block_q, self.block_kv_prefill))

    @property
    def anchor(self) -> int:
        """Column of distance 0 in the padded reversed ``rel_proj`` (column
        ``y`` holds distance ``anchor - y``). A near block starts less than
        ``rel_extent + block_kv - 1`` keys before its first query, so its
        window starts at a column ``>= 0``."""
        return max(self.rel_extent + bkv + bq - 3 for bq, bkv in self.phases())

    @property
    def padded_proj_width(self) -> int:
        width = max(self.bias_width(bq, bkv) for bq, bkv in self.phases())
        return align_to(self.anchor + width, _LANES)


def _padded_reversed_proj(rel_proj: jax.Array, geo: _Geometry) -> jax.Array:
    """``[R, W]``: column ``y`` is ``rel_proj[:, anchor - y]``, 0 outside."""
    left = geo.anchor - geo.rel_extent + 1
    right = geo.padded_proj_width - left - geo.rel_extent
    return jnp.pad(rel_proj[:, ::-1], ((0, 0), (left, right))).astype(geo.bias_dtype)


def _kernel(
    # Scalar prefetch.
    seq_lens_ref,  # [max_num_seqs]
    qsl_ref,  # [max_num_seqs + 1]
    block_tables_ref,  # [max_num_seqs * pages_per_seq]
    distribution_ref,  # [3]
    # Inputs.
    q_hbm,  # [T, 1, Hq * D] f32
    kv_new_hbm,  # [T, kv_rows, packing, D] cache dtype
    aux_hbm,  # [T, 1, Hq * R + Hq] f32: rel_states, then sinks
    proj_ref,  # [R, padded_proj_width] VMEM
    _cache_in,  # aliased with cache_hbm
    # Outputs.
    out_hbm,  # [T, 1, Hq * D] f32
    cache_hbm,  # [pages, page_size, kv_rows, packing, D]
    # Scratch.
    kv_buf,  # [kv_slots, block_kv_max, kv_rows, packing, D] cache dtype
    q_buf,  # [2, block_q, 1, Hq * D] f32
    aux_buf,  # [2, block_q, 1, Hq * R + Hq] f32
    out_buf,  # [2, block_q, 1, Hq * D] f32
    m_ref,  # [Hkv, rows_max, 128] f32
    l_ref,  # [Hkv, rows_max, 128] f32
    acc_ref,  # [Hkv, rows_max, D] f32
    lists_ref,  # SMEM [3, n]: decode requests; prefill (request, q block)
    counters_ref,  # SMEM [_KV_ROWS + kv_slots]
    kv_sems,  # DMA [kv_slots]
    in_sems,  # DMA [2, 2]
    out_sems,  # DMA [2]
    write_sem,  # DMA
    *,
    geo: _Geometry,
    interpret: bool,
):
    g = geo
    T, D, R = g.num_tokens, g.head_dim, g.rank
    ps, pps, group = g.page_size, g.pages_per_seq, g.group
    bits = 32 // g.kv_packing
    word_ty = jnp.dtype(f"uint{bits}")
    block_kv_max = kv_buf.shape[1]
    if interpret:
        # The interpreter has no ref bitcast: view the packed words by value.
        def kv_words_of(slot):
            raw = jnp.moveaxis(kv_buf[slot], -2, -1)
            return lax.bitcast_convert_type(raw, jnp.uint32).reshape(-1, D)
    else:
        kv_words = kv_buf.bitcast(jnp.uint32).reshape(
            g.kv_slots, block_kv_max * g.kv_rows, D
        )

        def kv_words_of(slot):
            return kv_words.at[slot]

    heads = [range(kh * group, (kh + 1) * group) for kh in range(g.num_kv_heads)]

    num_seqs = jnp.clip(distribution_ref[2], 0, g.max_num_seqs)
    total = jnp.minimum(qsl_ref[num_seqs], T)

    # Rows past a short DMA keep finite values (masked keys still meet V).
    kv_buf[...] = jnp.zeros(kv_buf.shape, kv_buf.dtype)
    for buf in (q_buf, aux_buf, out_buf):
        buf[...] = jnp.zeros(buf.shape, buf.dtype)
    for i in range(counters_ref.shape[0]):
        counters_ref[i] = 0

    def phys_page(seq, logical_page):
        logical_page = jnp.clip(logical_page, 0, pps - 1)
        page = block_tables_ref[seq * pps + logical_page]
        return jnp.clip(page, 0, g.num_pages - 1)

    # --- 1. K/V write and the work lists ------------------------------------
    def per_request(r, written):
        q_start = qsl_ref[r]
        q_len = jnp.maximum(qsl_ref[r + 1] - q_start, 0)
        context = seq_lens_ref[r] - q_len

        def write_page(lp, carry):
            start = jnp.maximum(context, lp * ps)
            size = jnp.minimum(context + q_len, (lp + 1) * ps) - start
            pltpu.make_async_copy(
                kv_new_hbm.at[pl.ds(q_start + start - context, size)],
                cache_hbm.at[phys_page(r, lp), pl.ds(start % ps, size)],
                write_sem,
            ).start()
            return carry

        first_page = context // ps
        last_page = jnp.where(q_len > 0, (context + q_len - 1) // ps, first_page - 1)
        lax.fori_loop(first_page, last_page + 1, write_page, 0)

        n_dec = counters_ref[_N_DEC]
        lists_ref[0, n_dec] = r
        counters_ref[_N_DEC] = n_dec + (q_len == 1).astype(jnp.int32)

        def add_q_block(qb, carry):
            n_pre = counters_ref[_N_PRE]
            lists_ref[1, n_pre] = r
            lists_ref[2, n_pre] = qb
            counters_ref[_N_PRE] = n_pre + 1
            return carry

        num_q_blocks = jnp.where(q_len > 1, cdiv(q_len, g.block_q), 0)
        lax.fori_loop(0, num_q_blocks, add_q_block, 0)
        return written + q_len

    written = lax.fori_loop(0, num_seqs, per_request, jnp.int32(0))

    # Padded tokens return zeros.
    num_pad = T - total
    chunk = out_buf.shape[1]

    def zero_chunk(i, carry):
        size = jnp.minimum(chunk, num_pad - i * chunk)
        pltpu.make_async_copy(
            out_buf.at[0, pl.ds(0, size)],
            out_hbm.at[pl.ds(total + i * chunk, size)],
            out_sems.at[0],
        ).start()
        return carry

    lax.fori_loop(0, cdiv(num_pad, chunk), zero_chunk, 0)

    @pl.when(written > 0)
    def _():
        rows = kv_new_hbm.at[pl.ds(0, written)]
        pltpu.make_async_copy(rows, rows, write_sem).wait()

    @pl.when(num_pad > 0)
    def _():
        rows = out_hbm.at[pl.ds(0, num_pad)]
        pltpu.make_async_copy(rows, rows, out_sems.at[0]).wait()

    # --- 2. Attention -------------------------------------------------------
    def first_key(pos0):
        if g.window is None:
            return jnp.int32(0)
        return jnp.maximum(pos0 - g.window + 1, 0) // ps * ps

    def decode_item(i):
        """``(request, first token, tokens, first query position)``."""
        r = lists_ref[0, i]
        return r, qsl_ref[r], jnp.int32(1), seq_lens_ref[r] - 1

    def prefill_item(i):
        r, qb = lists_ref[1, i], lists_ref[2, i]
        q_start = qsl_ref[r]
        q_len = qsl_ref[r + 1] - q_start
        context = seq_lens_ref[r] - q_len
        n = jnp.minimum(g.block_q, q_len - qb * g.block_q)
        return r, q_start + qb * g.block_q, n, context + qb * g.block_q

    def input_copies(token, n, slot):
        return [
            pltpu.make_async_copy(
                src.at[pl.ds(token, n)], dst.at[slot, pl.ds(0, n)], in_sems.at[slot, j]
            )
            for j, (src, dst) in enumerate(((q_hbm, q_buf), (aux_hbm, aux_buf)))
        ]

    def wait_out(slot, pending):
        pltpu.make_async_copy(
            out_buf.at[slot, pl.ds(0, pending)],
            out_hbm.at[pl.ds(0, pending)],
            out_sems.at[slot],
        ).wait()

    def kv_pages(k0, key_end, block_kv):
        return jnp.minimum(block_kv // ps, cdiv(key_end - k0, ps))

    def start_kv(seq, k0, key_end, slot, block_kv):
        num = kv_pages(k0, key_end, block_kv)

        def copy_page(i):
            pltpu.make_async_copy(
                cache_hbm.at[phys_page(seq, k0 // ps + i)],
                kv_buf.at[slot, pl.ds(i * ps, ps)],
                kv_sems.at[slot],
            ).start()

        for i in range(block_kv // ps):
            pl.when(i < num)(functools.partial(copy_page, i))

    def wait_kv(slot):
        rows = kv_buf.at[slot, pl.ds(0, counters_ref[_KV_ROWS + slot])]
        pltpu.make_async_copy(rows, rows, kv_sems.at[slot]).wait()

    def load_kv(slot, kv_head, block_kv):
        """K, V ``[block_kv, D]`` of one KV head (``merge_kv`` packing)."""
        row = 2 * kv_head
        words = kv_words_of(slot)
        if g.kv_rows == 1:
            words = words[pl.ds(0, block_kv)]
        elif interpret:
            words = words[row // g.kv_packing :: g.kv_rows][:block_kv]
        else:
            words = words[pl.ds(row // g.kv_packing, block_kv, stride=g.kv_rows)]
        k = words >> ((row % g.kv_packing) * bits)
        v = k >> bits
        k = pltpu.bitcast(k.astype(word_ty), cache_hbm.dtype)
        v = pltpu.bitcast(v.astype(word_ty), cache_hbm.dtype)
        return k.astype(g.compute_dtype), v.astype(g.compute_dtype)

    def run_phase(num_items, item, block_q, block_kv):
        rows_real = group * block_q
        rows = align_to(rows_real, 8)
        width = g.bias_width(block_q, block_kv)
        precision = lax.Precision.HIGHEST if g.bias_dtype == jnp.float32 else None

        def stack(parts):
            """Head-major rows, padded to a sublane multiple."""
            x = jnp.concatenate(parts, axis=0)
            if rows > rows_real:
                pad = jnp.zeros((rows - rows_real, x.shape[1]), x.dtype)
                x = jnp.concatenate([x, pad], axis=0)
            return x

        def item_kv(i):
            seq, _, n, pos0 = item(i)
            k_first = first_key(pos0)
            key_end = pos0 + n
            num_blocks = cdiv(key_end - k_first, block_kv)
            # Blocks whose every key is >= rel_extent before every query.
            num_far = jnp.maximum(pos0 - g.rel_extent + 1 - k_first, 0) // block_kv
            return seq, pos0, k_first, key_end, num_blocks, num_far

        def fetch_ahead():
            """Starts the next KV block of the phase (by item, then block)
            into the slot the previous block was computed from."""
            la_item = counters_ref[_LA_ITEM]

            @pl.when(la_item < num_items)
            def _():
                la_block = counters_ref[_LA_BLOCK]
                seq, _, k_first, key_end, num_blocks, _ = item_kv(la_item)
                k0 = k_first + la_block * block_kv
                slot = counters_ref[_KV_FETCH] % g.kv_slots
                start_kv(seq, k0, key_end, slot, block_kv)
                counters_ref[_KV_ROWS + slot] = kv_pages(k0, key_end, block_kv) * ps
                counters_ref[_KV_FETCH] += 1
                next_item = la_block + 1 >= num_blocks
                counters_ref[_LA_ITEM] = la_item + next_item.astype(jnp.int32)
                counters_ref[_LA_BLOCK] = jnp.where(next_item, 0, la_block + 1)

        @pl.when(num_items > 0)
        def _():
            _, token, n, _ = item(0)
            for c in input_copies(token, n, counters_ref[_IN_CNT] % 2):
                c.start()
            counters_ref[_LA_ITEM] = 0
            counters_ref[_LA_BLOCK] = 0
            for _ in range(g.kv_slots - 1):
                fetch_ahead()

            @pl.loop(0, num_items)
            def _(i):
                _, token, n, pos0 = item(i)
                in_slot = counters_ref[_IN_CNT] % 2
                counters_ref[_IN_CNT] += 1
                for c in input_copies(token, n, in_slot):
                    c.wait()

                @pl.when(i + 1 < num_items)
                def _():
                    _, token1, n1, _ = item(i + 1)
                    for c in input_copies(token1, n1, 1 - in_slot):
                        c.start()

                q_all = q_buf[in_slot, :block_q, 0, :]
                aux_all = aux_buf[in_slot, :block_q, 0, :]
                sink_col = g.num_q_heads * R
                _, _, k_first, _, num_blocks, num_far = item_kv(i)
                qs, rels = [], []
                for kh, hs in enumerate(heads):
                    qs.append(
                        stack([q_all[:, h * D : (h + 1) * D] for h in hs]).astype(
                            g.compute_dtype
                        )
                    )
                    rels.append(
                        [
                            aux_all[:, h * R : (h + 1) * R].astype(g.bias_dtype)
                            for h in hs
                        ]
                    )
                    sinks = stack(
                        [aux_all[:, sink_col + h : sink_col + h + 1] for h in hs]
                    )
                    m_ref[kh, :rows] = jnp.broadcast_to(sinks, (rows, _LANES))
                    l_ref[kh, :rows] = jnp.ones((rows, _LANES), jnp.float32)
                    acc_ref[kh, :rows] = jnp.zeros((rows, D), jnp.float32)
                row_pos = pos0 + stack(
                    [lax.broadcasted_iota(jnp.int32, (block_q, block_kv), 0)] * group
                )

                def bias(kh, k0):
                    # Row c, key j sit pos0 - k0 + c - j apart: column
                    # y0 + (j - c + block_q - 1) of the padded matrix.
                    y0 = g.anchor - (pos0 - k0) - (block_q - 1)
                    base = pl.multiple_of(y0 // _LANES * _LANES, _LANES)
                    # After this roll, row c reads column j - c (mod width).
                    shift = (width - (y0 - base) - (block_q - 1)) % width
                    window = proj_ref[:, pl.ds(base, width)].astype(jnp.float32)
                    window = pltpu.roll(window, shift, 1).astype(g.bias_dtype)

                    def times_window(lhs):
                        return jnp.dot(
                            lhs,
                            window,
                            precision=precision,
                            preferred_element_type=jnp.float32,
                        )

                    if block_q == 1:
                        return times_window(stack(rels[kh]))[:, :block_kv]
                    return stack(
                        [
                            pltpu.roll(
                                times_window(lhs), 0, 1, stride=1, stride_axis=0
                            )[:, :block_kv]
                            for lhs in rels[kh]
                        ]
                    )

                def kv_step(b, near):
                    kv_slot = counters_ref[_KV_CNT] % g.kv_slots
                    counters_ref[_KV_CNT] += 1
                    k0 = k_first + b * block_kv
                    fetch_ahead()
                    wait_kv(kv_slot)
                    key_pos = k0 + lax.broadcasted_iota(jnp.int32, (rows, block_kv), 1)
                    dist = row_pos - key_pos
                    mask = (dist >= 0) if near else None
                    if g.window is not None:
                        in_window = dist < g.window
                        mask = in_window if mask is None else mask & in_window
                    for kh in range(g.num_kv_heads):
                        k, v = load_kv(kv_slot, kh, block_kv)
                        s = lax.dot_general(
                            qs[kh],
                            k,
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        s = s * g.sm_scale
                        if near:
                            s = s + bias(kh, k0)
                        if mask is not None:
                            s = jnp.where(mask, s, _NEG)
                        m_prev = m_ref[kh, :rows]
                        m_cur = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                        p = jnp.exp(s - m_cur[:, :1])
                        alpha = jnp.exp(m_prev - m_cur)
                        l_ref[kh, :rows] = alpha * l_ref[kh, :rows] + jnp.sum(
                            p, axis=1, keepdims=True
                        )
                        m_ref[kh, :rows] = m_cur
                        pv = jnp.dot(
                            p.astype(v.dtype), v, preferred_element_type=jnp.float32
                        )
                        acc_ref[kh, :rows] = alpha[:, :1] * acc_ref[kh, :rows] + pv

                def far_step(b, carry):
                    kv_step(b, near=False)
                    return carry

                def near_step(b, carry):
                    kv_step(b, near=True)
                    return carry

                lax.fori_loop(0, num_far, far_step, 0)
                lax.fori_loop(num_far, num_blocks, near_step, 0)

                out_slot = counters_ref[_OUT_CNT] % 2
                counters_ref[_OUT_CNT] += 1
                pending = counters_ref[_OUT_PEND + out_slot]

                pl.when(pending > 0)(functools.partial(wait_out, out_slot, pending))

                for kh, hs in enumerate(heads):
                    out = acc_ref[kh, :rows] / l_ref[kh, :rows, :1]
                    for j, h in enumerate(hs):
                        out_buf[out_slot, :block_q, 0, h * D : (h + 1) * D] = out[
                            j * block_q : (j + 1) * block_q
                        ]
                pltpu.make_async_copy(
                    out_buf.at[out_slot, pl.ds(0, n)],
                    out_hbm.at[pl.ds(token, n)],
                    out_sems.at[out_slot],
                ).start()
                counters_ref[_OUT_PEND + out_slot] = n

    run_phase(counters_ref[_N_DEC], decode_item, 1, g.block_kv_decode)
    run_phase(counters_ref[_N_PRE], prefill_item, g.block_q, g.block_kv_prefill)

    for slot in range(2):
        pending = counters_ref[_OUT_PEND + slot]
        pl.when(pending > 0)(functools.partial(wait_out, slot, pending))


def default_block_sizes(
    num_tokens: int, page_size: int, pages_per_seq: int, sliding_window: int | None
) -> tuple[int, int, int, int]:
    """``(block_q, block_kv_prefill, block_kv_decode, kv_slots)`` from a tpu7x
    sweep of the Inkling-2-Small TP16 shard. Each KV block has a fixed cost,
    so blocks are large: a local layer's block covers its whole window (a
    decode row's keys; a 384-query block's), a global decode reads its
    context in one block. Local decodes, with small blocks, gain from a third
    KV slot; global ones lose more to zeroing it."""
    if sliding_window is None:
        block_q, block_kv_prefill, kv_slots = 512, align_to(1024, page_size), 2
        block_kv_decode = min(align_to(8192, page_size), pages_per_seq * page_size)
    else:
        block_q, kv_slots = 384, 3
        block_kv_prefill = align_to(sliding_window + block_q - 2, page_size) + page_size
        block_kv_decode = align_to(sliding_window - 1, page_size) + page_size
    block_q = min(block_q, align_to(num_tokens, 8))
    return block_q, block_kv_prefill, block_kv_decode, kv_slots


def rel_sink_paged_attention(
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
    block_q: int | None = None,
    block_kv_prefill: int | None = None,
    block_kv_decode: int | None = None,
    kv_slots: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(out [T, Hq, D] in q.dtype, updated kv_cache)``; arguments as
    ``ops.attention.rel_sink_paged_attention``.

    bf16 ``rel_states`` (as the model passes them) run the bias matmul in one
    bf16 pass with an fp32 accumulator; fp32 ones at HIGHEST precision.
    """
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    num_pages, page_size, kv_rows, kv_packing, padded_dim = kv_cache.shape
    max_num_seqs = seq_lens.shape[0]
    rank, rel_extent = rel_proj.shape
    if num_q_heads % num_kv_heads or k.shape != v.shape:
        raise ValueError(f"Bad GQA shapes q={q.shape} k={k.shape} v={v.shape}.")
    if kv_cache.dtype not in (k.dtype, jnp.float8_e4m3fn) or k.dtype != v.dtype:
        raise NotImplementedError(
            f"K/V dtype {k.dtype} / {v.dtype} with a {kv_cache.dtype} KV cache."
        )
    if head_dim != padded_dim or head_dim % _LANES:
        raise NotImplementedError(f"head_dim {head_dim} is not a multiple of 128.")
    if (
        page_size % _LANES
        or kv_packing < 2
        or kv_packing != get_dtype_packing(kv_cache.dtype)
    ):
        raise NotImplementedError(
            f"Page size {page_size} (a multiple of 128 is needed) or packing "
            f"{kv_packing} of a {kv_cache.dtype} cache."
        )
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}.")
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    defaults = default_block_sizes(num_tokens, page_size, pages_per_seq, sliding_window)
    block_q = defaults[0] if block_q is None else block_q
    block_kv_prefill = defaults[1] if block_kv_prefill is None else block_kv_prefill
    block_kv_decode = defaults[2] if block_kv_decode is None else block_kv_decode
    kv_slots = defaults[3] if kv_slots is None else kv_slots
    for size in (block_kv_prefill, block_kv_decode):
        if size % page_size:
            raise ValueError(f"KV block {size} is not a whole number of pages.")
    if kv_slots < 2:
        raise ValueError(f"kv_slots must be at least 2, got {kv_slots}.")

    geo = _Geometry(
        num_tokens=num_tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rank=rank,
        rel_extent=rel_extent,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        num_pages=num_pages,
        max_num_seqs=max_num_seqs,
        kv_rows=kv_rows,
        kv_packing=kv_packing,
        window=sliding_window,
        block_q=block_q,
        block_kv_prefill=block_kv_prefill,
        block_kv_decode=block_kv_decode,
        kv_slots=kv_slots,
        sm_scale=sm_scale,
        compute_dtype=k.dtype,
        bias_dtype=jnp.bfloat16 if rel_states.dtype == jnp.bfloat16 else jnp.float32,
    )
    rows_max = align_to(geo.group * block_q, 8)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    f32 = jnp.float32
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        grid=(1,),
        in_specs=[hbm, hbm, hbm, pl.BlockSpec(memory_space=pltpu.VMEM), hbm],
        out_specs=[hbm, hbm],
        scratch_shapes=[
            pltpu.VMEM(
                (kv_slots, max(block_kv_prefill, block_kv_decode), *kv_cache.shape[2:]),
                kv_cache.dtype,
            ),
            pltpu.VMEM((2, block_q, 1, num_q_heads * head_dim), f32),
            pltpu.VMEM((2, block_q, 1, num_q_heads * (rank + 1)), f32),
            pltpu.VMEM((2, block_q, 1, num_q_heads * head_dim), f32),
            pltpu.VMEM((num_kv_heads, rows_max, _LANES), f32),
            pltpu.VMEM((num_kv_heads, rows_max, _LANES), f32),
            pltpu.VMEM((num_kv_heads, rows_max, head_dim), f32),
            pltpu.SMEM((3, cdiv(num_tokens, block_q) + max_num_seqs), jnp.int32),
            pltpu.SMEM((_KV_ROWS + kv_slots,), jnp.int32),
            pltpu.SemaphoreType.DMA((kv_slots,)),
            pltpu.SemaphoreType.DMA((2, 2)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA,
        ],
    )
    out, kv_cache = pl.pallas_call(
        functools.partial(_kernel, geo=geo, interpret=bool(interpret)),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, 1, num_q_heads * head_dim), f32),
            jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
        ],
        # Operand 8 (after the 4 scalar-prefetch ones) is the cache.
        input_output_aliases={8: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 << 20
        ),
        interpret=interpret,
    )(
        seq_lens.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        block_tables.astype(jnp.int32),
        request_distribution.astype(jnp.int32),
        q.reshape(num_tokens, 1, -1).astype(f32),
        merge_kv(k.astype(kv_cache.dtype), v.astype(kv_cache.dtype)),
        jnp.concatenate(
            [rel_states.reshape(num_tokens, -1).astype(f32), sink.astype(f32)], axis=1
        )[:, None],
        _padded_reversed_proj(rel_proj, geo),
        kv_cache,
    )
    return out.reshape(q.shape).astype(q.dtype), kv_cache
