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
* sliding-window KV blocks start at the page holding the window's first key;
* decode sequences (one token) run in their own call with ``(head)`` rows;
* queries and outputs move as fp32: a bf16 HBM array cannot be sliced at an
  odd token on its tiled token dimension.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NEG = float(jnp.finfo(jnp.float32).min)
# Lanes of the per-token auxiliary rows: rel_states, then the sink.
_AUX_LANES = 128


def _cdiv(a, b):
    return (a + b - 1) // b


def _align(x: int, a: int) -> int:
    return _cdiv(x, a) * a


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """``bq``: query tokens per block (1 with ``decode``); ``bkv``: KV tokens
    per fetched block, a multiple of the page size; ``bkv_c``: KV tokens per
    compute tile, dividing ``bkv``."""

    bq: int
    bkv: int
    bkv_c: int
    decode: bool = False


def default_block_sizes(
    page_size: int, pages_per_seq: int, sliding_window: int | None, *, decode: bool
) -> BlockSizes:
    max_kv = pages_per_seq * page_size
    bq = 1 if decode else 128
    if sliding_window is not None:
        # Pages spanned by the keys of one query block.
        pages = _cdiv(sliding_window + bq - 1 + page_size - 1, page_size)
        bkv = min(pages * page_size, max_kv)
        bkv_c = bkv if decode else min(2 * page_size, bkv)
    else:
        bkv = min(16 * page_size, max_kv)
        bkv_c = min(4 * page_size, bkv) if decode else min(2 * page_size, bkv)
    while bkv % bkv_c:
        bkv_c -= page_size
    return BlockSizes(bq=bq, bkv=bkv, bkv_c=bkv_c, decode=decode)


def _bias_width(bs: BlockSizes) -> int:
    """Lanes of a tile's bias window: distances of ``bq`` rows x ``bkv_c``
    keys."""
    return _align(bs.bkv_c + bs.bq - 1, 128)


def rel_table(rel_proj: jax.Array, bs: BlockSizes) -> jax.Array:
    """``table[:, y] = rel_proj[:, E - 1 + w - y]``, zero outside ``[0, E)``,
    ``w`` the bias window width; at least ``w`` zero lanes on either side."""
    width = _bias_width(bs)
    rel_extent = rel_proj.shape[1]
    right = _align(rel_extent + 2 * width, 128) - rel_extent - width
    proj = rel_proj.astype(jnp.float32)[:, ::-1]
    return jnp.pad(proj, ((0, 0), (width, right)))


def _kernel(
    # Scalar prefetch.
    kv_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    seq_range_ref,  # [2]: this call's sequences
    sem_ids_ref,  # [3]: (bq, bkv, bo) buffer in use
    bo_ids_ref,  # [4]: (seq, block) of each bo buffer in flight
    upd_ids_ref,  # [8]: (seq, offset, size, buffer row) of each KV write
    # Inputs.
    q_hbm_ref,  # [Hkv, G, T, D] f32
    aux_hbm_ref,  # [Hkv, G, T, A] f32
    kv_hbm_ref,  # [T, Hkv, 2, D]
    kv_cache_hbm_ref,  # [pages, page_size, Hkv, 2, D]
    rel_ref,  # [R, >= E + 2 w] f32, ``rel_table``
    # Outputs.
    o_hbm_ref,  # [Hkv, G, T, D] f32
    out_cache_hbm_ref,  # aliases kv_cache_hbm_ref
    # Scratch.
    bkv_x2_ref,  # [2, bkv, Hkv, 2, D]
    bq_x2_ref,  # [2, Hkv, G, (bq,) D]
    baux_x2_ref,  # [2, Hkv, G, (bq,) A]
    bo_x2_ref,  # [2, Hkv, G, (bq,) D]
    sems,  # DMA [5, 2]: kv, q, o, kv write, aux
    l_ref,  # [Hkv, G * bq, 128] f32
    m_ref,  # [Hkv, G * bq, 128] f32
    acc_ref,  # [Hkv, G * bq, D] f32
    *,
    sm_scale: float,
    sliding_window: int | None,
    rel_extent: int,
    bs: BlockSizes,
    interpret: bool,
):
    num_kv_heads, group, _, head_dim = q_hbm_ref.shape
    _, page_size = kv_cache_hbm_ref.shape[:2]
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]
    pages_per_seq = num_page_indices // max_num_seqs
    num_rel, table_lanes = rel_ref.shape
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
        return 1 if bs.decode else _cdiv(q_len, bq)

    def kv_start(seq, bq_idx):
        """First (page-aligned) key position read by query block ``bq_idx``."""
        if sliding_window is None:
            return 0
        _, _, _, ctx = seq_info(seq)
        first = jnp.maximum(ctx + bq_idx * bq - sliding_window + 1, 0)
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
            vmem.at[pl.ds(n_cache, n_new)],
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

    def q_copies(seq, bq_idx, buf):
        q_start, q_len, _, _ = seq_info(seq)
        first = q_start + bq_idx * bq
        if bs.decode:
            pairs = (
                (q_hbm_ref.at[:, :, first], bq_x2_ref.at[buf]),
                (aux_hbm_ref.at[:, :, first], baux_x2_ref.at[buf]),
            )
        else:
            sz = jnp.minimum(bq, q_start + q_len - first)
            pairs = (
                (
                    q_hbm_ref.at[:, :, pl.ds(first, sz)],
                    bq_x2_ref.at[buf, :, :, pl.ds(0, sz)],
                ),
                (
                    aux_hbm_ref.at[:, :, pl.ds(first, sz)],
                    baux_x2_ref.at[buf, :, :, pl.ds(0, sz)],
                ),
            )
        return [
            pltpu.make_async_copy(src, dst, sems.at[s, buf])
            for (src, dst), s in zip(pairs, (1, 4))
        ]

    def o_copy(seq, bq_idx, buf):
        q_start, q_len, _, _ = seq_info(seq)
        first = q_start + bq_idx * bq
        if bs.decode:
            src, dst = bo_x2_ref.at[buf], o_hbm_ref.at[:, :, first]
        else:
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

    def load_kv(buf, kv_head, start):
        """K, V ``[bkv_c, D]`` of buffer rows ``[start, start + bkv_c)``."""
        if interpret:
            # The interpreter has no ref bitcast; same values.
            kv = bkv_x2_ref[buf, pl.ds(start, bkv_c), kv_head]
            return kv[:, 0], kv[:, 1]
        packed = (
            bkv_x2_ref.bitcast(jnp.uint32).at[buf].reshape(bkv * num_kv_heads, head_dim)
        )
        if num_kv_heads == 1:
            kv = packed[pl.ds(start, bkv_c)]
        else:
            kv = packed[pl.ds(start * num_kv_heads + kv_head, bkv_c, num_kv_heads)]
        k = pltpu.bitcast(kv.astype(jnp.uint16), kv_dtype)
        v = pltpu.bitcast((kv >> 16).astype(jnp.uint16), kv_dtype)
        return k, v

    def load_rows(ref, kv_head):
        x = ref[kv_head]
        return x if bs.decode else x.reshape(rows, x.shape[-1])

    def bias_tile(rel_states, q0, k0):
        """``rel_states[r] @ rel_proj[:, q0 + t(r) - k0 - j]`` as ``[rows,
        bkv_c]``, zero for distances outside ``[0, E)``."""
        top = rel_extent - 1 + width  # distance at table lane 0
        # Window lane u holds distance q0 - k0 + bq - 1 - u; windows that
        # would leave the table lie in its zero padding, so clamp.
        y0 = jnp.clip(top - (q0 - k0 + bq - 1), 0, table_lanes - width)
        window = pltpu.roll(rel_ref[...], (table_lanes - y0) % table_lanes, 1)
        g = jnp.dot(
            rel_states,
            window[:, :width],
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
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
                    for h in range(group)
                ],
                axis=0,
            )
        return g[:, :bkv_c]

    def attend_tile(q, aux, k, v, kv_head, *, q0, k0, kv_end):
        """Online-softmax update of one (query block, KV tile)."""
        s = lax.dot_general(
            q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        s = s * sm_scale
        rel_states = aux[:, :num_rel]
        if sliding_window is None:
            # Far tiles (every distance >= E) carry no bias.
            s = lax.cond(
                q0 - k0 - (bkv_c - 1) < rel_extent,
                lambda: s + bias_tile(rel_states, q0, k0),
                lambda: s,
            )
        else:
            s = s + bias_tile(rel_states, q0, k0)
        q_pos = q0 + lax.broadcasted_iota(jnp.int32, s.shape, 0) % bq
        k_pos = k0 + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        mask = (k_pos <= q_pos) & (k_pos < kv_end)
        if sliding_window is not None:
            mask &= k_pos > q_pos - sliding_window
        s = jnp.where(mask, s, _NEG)
        m_prev = m_ref[kv_head]
        m_curr = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        p = jnp.exp(s - m_curr[:, :1])
        alpha = jnp.exp(m_prev - m_curr)
        m_ref[kv_head] = m_curr
        l_ref[kv_head] = alpha * l_ref[kv_head] + jnp.sum(p, axis=1, keepdims=True)
        v_pos = k0 + lax.broadcasted_iota(jnp.int32, v.shape, 0)
        v = jnp.where(v_pos < kv_end, v, jnp.zeros_like(v))
        pv = jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)
        acc_ref[kv_head] = alpha[:, :1] * acc_ref[kv_head] + pv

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
                for c in q_copies(nxt_seq, nxt_bq, 1 - q_buf):
                    c.start()

            for c in q_copies(seq, bq_idx, q_buf):
                c.wait()

            q0 = ctx + bq_idx * bq
            kv_end = jnp.minimum(kv_len, q0 + bq)
            start0 = kv_start(seq, bq_idx)
            n_bkv = _cdiv(kv_end - start0, bkv)
            for h in range(num_kv_heads):
                aux = load_rows(baux_x2_ref.at[q_buf], h)
                sink = jnp.sum(
                    jnp.where(
                        lax.broadcasted_iota(jnp.int32, aux.shape, 1) == num_rel,
                        aux,
                        0.0,
                    ),
                    axis=1,
                    keepdims=True,
                )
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

                @pl.loop(0, n_tiles)
                def _(tile):
                    for h in range(num_kv_heads):
                        k, v = load_kv(kv_buf, h, tile * bkv_c)
                        attend_tile(
                            load_rows(bq_x2_ref.at[q_buf], h).astype(kv_dtype),
                            load_rows(baux_x2_ref.at[q_buf], h),
                            k,
                            v,
                            h,
                            q0=q0,
                            k0=start + tile * bkv_c,
                            kv_end=kv_end,
                        )

            o_buf = sem_ids_ref[2]
            sem_ids_ref[2] = 1 - o_buf
            wait_send_o(o_buf, seq)
            for h in range(num_kv_heads):
                out = acc_ref[h] / l_ref[h][:, :1]
                if bs.decode:
                    bo_x2_ref[o_buf, h] = out
                else:
                    bo_x2_ref[o_buf, h] = out.reshape(group, bq, head_dim)
            start_send_o(seq, bq_idx, o_buf)

    @pl.when(start_seq < end_seq)
    def _():
        for c in q_copies(start_seq, 0, 0):
            c.start()
        fetch_kv(start_seq, 0, 0, 0, wait=False)

        @pl.loop(start_seq, end_seq)
        def _(seq):
            process_seq(seq)

        for buf in range(2):
            wait_send_o(buf, end_seq - 1)
            wait_kv_write(buf)


def _call(
    q,
    aux,
    kv,
    kv_cache,
    rel,
    kv_lens,
    page_indices,
    cu_q_lens,
    seq_range,
    *,
    sm_scale,
    sliding_window,
    rel_extent,
    bs: BlockSizes,
    interpret=False,
):
    num_kv_heads, group, _, head_dim = q.shape
    token_dims = () if bs.decode else (bs.bq,)
    scratch = [
        pltpu.VMEM((2, bs.bkv, *kv_cache.shape[2:]), kv_cache.dtype),
        pltpu.VMEM((2, num_kv_heads, group, *token_dims, head_dim), q.dtype),
        pltpu.VMEM((2, num_kv_heads, group, *token_dims, aux.shape[-1]), aux.dtype),
        pltpu.VMEM((2, num_kv_heads, group, *token_dims, head_dim), q.dtype),
        pltpu.SemaphoreType.DMA((5, 2)),
        pltpu.VMEM((num_kv_heads, group * bs.bq, 128), jnp.float32),
        pltpu.VMEM((num_kv_heads, group * bs.bq, 128), jnp.float32),
        pltpu.VMEM((num_kv_heads, group * bs.bq, head_dim), jnp.float32),
    ]
    scalars = (
        kv_lens,
        page_indices,
        cu_q_lens,
        seq_range,
        jnp.zeros((3,), jnp.int32),
        jnp.full((4,), -1, jnp.int32),
        jnp.zeros((8,), jnp.int32),
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    name = f"inkling2_rel_sink_attn_{'d' if bs.decode else 'm'}_bkv{bs.bkv}"
    if sliding_window is not None:
        name += f"_sw{sliding_window}"
    kernel = pl.pallas_call(
        functools.partial(
            _kernel,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            rel_extent=rel_extent,
            bs=bs,
            interpret=bool(interpret),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            in_specs=[hbm, hbm, hbm, hbm, pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=[hbm, hbm],
            grid=(1,),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
        ),
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
        ],
        input_output_aliases={len(scalars): 0, len(scalars) + 3: 1},
        name=name,
        interpret=interpret,
    )
    return kernel(*scalars, q, aux, kv, kv_cache, rel)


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
    if num_rel >= _AUX_LANES or head_dim % 128:
        raise NotImplementedError(f"d_rel={num_rel}, head_dim={head_dim}")

    def heads_major(x):  # [T, Hq, X] -> [Hkv, G, T, X]
        return x.reshape(num_tokens, num_kv_heads, group, -1).transpose(1, 2, 0, 3)

    aux = jnp.concatenate(
        [rel_states.astype(jnp.float32), sink.astype(jnp.float32)[..., None]], -1
    )
    aux = jnp.pad(aux, ((0, 0), (0, 0), (0, _AUX_LANES - num_rel - 1)))
    aux = heads_major(aux)
    out = heads_major(q.astype(jnp.float32))
    kv = jnp.concatenate([k, v], axis=-1).reshape(num_tokens, num_kv_heads, 2, head_dim)
    seq_lens = seq_lens.astype(jnp.int32)
    page_indices = block_tables.astype(jnp.int32)
    cu_q_lens = query_start_loc.astype(jnp.int32)
    num_decode = request_distribution[0].astype(jnp.int32)
    num_seqs = request_distribution[2].astype(jnp.int32)
    calls = (
        (
            decode_block_sizes
            or default_block_sizes(
                page_size, pages_per_seq, sliding_window, decode=True
            ),
            jnp.stack([jnp.int32(0), num_decode]),
        ),
        (
            mixed_block_sizes
            or default_block_sizes(
                page_size, pages_per_seq, sliding_window, decode=False
            ),
            jnp.stack([num_decode, num_seqs]),
        ),
    )
    for bs, seq_range in calls:
        out, kv_cache = _call(
            out,
            aux,
            kv,
            kv_cache,
            rel_table(rel_proj, bs),
            seq_lens,
            page_indices,
            cu_q_lens,
            seq_range,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            rel_extent=rel_proj.shape[1],
            bs=bs,
            interpret=interpret,
        )
    out = out.transpose(2, 0, 1, 3).reshape(num_tokens, num_q_heads, head_dim)
    out = out.astype(q.dtype)
    total = cu_q_lens[num_seqs]
    live = jnp.arange(num_tokens, dtype=jnp.int32) < total
    return jnp.where(live[:, None, None], out, 0), kv_cache
