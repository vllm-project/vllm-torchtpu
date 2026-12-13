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
"""Schedule-free single-kernel per-row decode QSA attention.

``fused_row_decode_attention`` replaces the ``rpa_metadata_schedule`` +
``RPAd`` two-kernel call and ``jnp.argsort`` query/output relayout in
``qsa_rpa._rpa_attention_batch`` under ``VLLM_TPU_QSA_DRAFT_FUSED_DIRECT=1``.

On MTP draft QSA steps (3 calls per decode step), batched RPA previously:
1. Sorted live/dead rows via ``jnp.argsort`` and gathered ``q[order]``.
2. Launched ``rpa_metadata_schedule`` to allocate and flush 14 schedule tensors
   (~4.45 MB HBM per draft step, ~13.35 MB/core/step) just to schedule 1..64
   1-token decode rows.
3. Launched ``RPAd-snh-p4-b4-q1-k512-f`` reading that schedule back from HBM.

Here one ``grid=(1,)`` ``pallas_call`` scans ``kv_lens`` in SMEM, streams
``(row, tile)`` items across ``lanes`` batch lanes with double-buffered chunked
4-token virtual-page DMAs, and executes ``batched_rpa.kernel``'s exact
``strided_load_bkv``, ``get_scale_factors``, ``generate_mask``,
``flash_attention_qk_softmax``, ``flash_attention_pv`` (with ``fuse_accum``
lane-to-lane carry), ``_accum`` and ``_stage_lse`` expressions at 0-ULP bitwise
parity with ``RPAd``.
"""

from __future__ import annotations

import contextlib
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .batched_rpa import configs, flash_attention, utils
from .batched_rpa import kernel as rpa


def _kscope(name: str):
    del name
    return contextlib.nullcontext()


RATIO = 4  # tokens per virtual micro-page
LOOKAHEAD = 8  # rows whose page ids / queries are prefetched ahead
Q_RING = 12  # >= LOOKAHEAD + lanes and >= 2 * lanes
PT_RING = 12
OUT_RING = 8
PT_ALIGN = 128  # HBM -> SMEM copy offsets and sizes in 32-bit words (512 bytes)
FAST_GROUP_CHUNK = 16  # 4-token groups (64 tokens) per unrolled DMA burst

BOUNDS_CHECKS = False
# Set True in Pallas CPU interpret tests when monkeypatching pl.pallas_call
# without passing interpret=True directly to fused_row_decode_attention.
DMA_ROWS = False

# Compacted live-row list in SMEM (field-major, max(rows, 1) words per field).
L_ROW, L_NT, L_KV, L_PTB, L_PTN = range(5)
L_FIELDS = 5
# Per-slot step info in SMEM: [slot, lane, field].
I_VALID, I_J, I_K, I_LAST, I_TOK, I_FIRST, I_PTB = range(7)
I_FIELDS = 7
# Scalar state in SMEM.
S_CJ, S_CK, S_ISS, S_J, S_NZ, S_STEPS = range(6)
S_FIELDS = 6


def row_decode_applies(
    q: jax.Array,
    cache: jax.Array,
    *,
    ratio: int,
    bkv_size: int,
    batch_size: int,
    kv_slot: int | None,
    kv_head_offset: int,
    decode_only: bool,
    compact: bool,
    fast_fetch: bool,
) -> bool:
    """Whether ``fused_row_decode_attention`` covers an
    ``_rpa_attention_batch`` call."""
    return bool(
        decode_only
        and compact
        and fast_fetch
        and kv_slot is not None
        and kv_head_offset == 0
        and ratio == RATIO
        and bkv_size >= 128
        and bkv_size % 128 == 0
        and bkv_size % RATIO == 0
        and batch_size >= 1
        and q.ndim == 3
        and q.shape[0] >= 1
        and cache.ndim == 5
        and cache.shape[1] % RATIO == 0
        and cache.shape[2] == 1
        and q.shape[-1] <= cache.shape[-1]
        and cache.shape[-1] % 128 == 0
        and 0 <= kv_slot < cache.shape[3] // 2
        and utils.get_dtype_packing(cache.dtype) == cache.shape[3]
    )


def row_decode_rpa_configs(
    *,
    rows: int,
    heads: int,
    head_dim: int,
    sm_scale: float,
    kv_dtype,
    tile: int,
    lanes: int,
    k_scale: float,
    v_scale: float,
    kv_slot: int,
    pages_per_seq: int,
) -> configs.RpaConfigs:
    """``RpaConfigs`` matching ``_rpa_attention_batch``'s decode ``RPAd`` call."""
    out_dtype = jnp.dtype(jnp.float32)
    model = configs.ModelConfigs(
        num_q_heads=heads,
        num_kv_heads=1,
        head_dim=head_dim,
        sliding_window=None,
        sm_scale=sm_scale,
        soft_cap=None,
        mask_value=jnp.finfo(out_dtype).min,
    )
    serve = configs.ServingConfigs(
        num_seqs=rows,
        num_page_indices=rows * pages_per_seq,
        total_q_tokens=rows,
        dtype_q=out_dtype,
        dtype_kv=jnp.dtype(kv_dtype),
        dtype_out=out_dtype,
        page_size=RATIO,
        per_token_scale=False,
        per_token_scale_dtype=None,
        scale_q=None,
        scale_k=k_scale,
        scale_v=v_scale,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        decode_query_size=1,
        cp_group_size=None,
        attention_scope=configs.AttentionScope.FULL,
        return_lse=True,
        skip_kv_update=True,
        lean_kv_fetch=True,
        fast_kv_fetch=True,
        kv_slot=kv_slot,
        compact_kv_schedule=True,
        kv_skip_group=0,
        selection_mask=False,
        read_only_cache=True,
    )
    block = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=tile, batch_size=lanes)
    return configs.RpaConfigs(
        block=block,
        model=model,
        serve=serve,
        vmem_limit_bytes=int(pltpu.get_tpu_info().vmem_capacity_bytes),
        mode=configs.RpaCase.DECODE,
    )


def kernel_name(tile: int, lanes: int) -> str:
    return f"QSAFD-p{RATIO}-q1-t{tile}-l{lanes}"


def _zero_kv(kv_win):
    kv_win.bitcast(jnp.uint32)[...] = jnp.zeros(
        kv_win.bitcast(jnp.uint32).shape, jnp.uint32
    )


def _load_kv(kv_in, b_idx, start, *, cfgs):
    return rpa.strided_load_bkv(kv_in, b_idx, start, cfgs=cfgs)


def _annotate(ref):
    return pltpu.annotate(ref, no_hazard_no_deps=True)


class _Copy:
    """Async DMA wrapper supporting dynamic slice discharge in CPU interpret mode."""

    def __init__(self, src, s0, dst, d0, size, sem, *, dma_rows: bool = False):
        self.args = (src, s0, dst, d0, size, sem)
        self.dma_rows = dma_rows

    def _each(self, op):
        src, s0, dst, d0, size, sem = self.args
        if not (self.dma_rows or DMA_ROWS) or isinstance(size, int):
            op(
                pltpu.make_async_copy(
                    src.at[pl.ds(s0, size)], dst.at[pl.ds(d0, size)], sem
                )
            )
            return

        @pl.loop(0, size)
        def _(i):
            op(
                pltpu.make_async_copy(
                    src.at[pl.ds(s0 + i, 1)], dst.at[pl.ds(d0 + i, 1)], sem
                )
            )

    def start(self):
        self._each(lambda c: c.start())

    def wait(self):
        self._each(lambda c: c.wait())


class _LaneFlags:
    """``schedule_ref.is_last_k`` adapter for ``flash_attention_*``."""

    def __init__(self, flags):
        self.flags = flags

    def __getitem__(self, index):
        _, lane = index
        return self.flags[lane]


def _kernel(
    # Scalar prefetch.
    kv_lens_ref,
    # Inputs (HBM).
    q_hbm,
    pages_hbm,
    cache_hbm,
    # Outputs (HBM).
    out_hbm,
    lse_ref,
    # Scratch.
    kv_win,
    q_stage,
    q48,
    m_scr,
    l_scr,
    acc_scr,
    o_stage,
    zrow,
    lse_fin,
    pt_smem,
    lists,
    info,
    state,
    kv_sem,
    q_sem,
    pt_sem,
    o_sem,
    z_sem,
    *,
    cfgs: configs.RpaConfigs,
    rows: int,
    pages_per_seq: int,
    q_ring: int,
    pt_ring: int,
    out_ring: int,
    dma_rows: bool = False,
):
    lanes = cfgs.batch_size
    tile = cfgs.bkv_sz
    groups = tile // RATIO
    heads = cfgs.aligned_num_q_heads_per_kv_head
    pt_words = pt_smem.shape[0] // pt_ring
    pages_total = pages_hbm.shape[0]
    list_cap = max(rows, 1)

    def lst(field, j):
        return lists[field * list_cap + j]

    def lst_set(field, j, value):
        lists[field * list_cap + j] = value

    def inf(slot, b, field):
        return info[(slot * lanes + b) * I_FIELDS + field]

    def inf_set(slot, b, field, value):
        info[(slot * lanes + b) * I_FIELDS + field] = value

    # ---- copies --------------------------------------------------------------
    def kv_copy(slot, b, src_row, dst_row, size):
        return _Copy(
            cache_hbm,
            src_row,
            kv_win.at[slot, b],
            dst_row,
            size,
            kv_sem.at[slot],
            dma_rows=dma_rows,
        )

    def q_copy(j, row0):
        ring = lax.rem(j, q_ring)
        return _Copy(
            q_hbm, row0, q_stage.at[ring], 0, 1, q_sem.at[ring], dma_rows=dma_rows
        )

    def pt_copy(j, lo, size):
        ring = lax.rem(j, pt_ring)
        return _Copy(
            pages_hbm,
            lo,
            pt_smem,
            pl.multiple_of(ring * pt_words, PT_ALIGN),
            size,
            pt_sem.at[ring],
            dma_rows=dma_rows,
        )

    def out_copy(oslot, row0):
        return _Copy(
            o_stage.at[oslot], 0, out_hbm, row0, 1, o_sem.at[oslot], dma_rows=dma_rows
        )

    def zero_copy(r):
        return pltpu.make_async_copy(zrow, out_hbm.at[pl.ds(r, 1)], z_sem.at[0])

    # ---- prologue ------------------------------------------------------------
    with _kscope("qsa_row_decode.meta"):
        _zero_kv(kv_win)
        q_stage[...] = jnp.zeros(q_stage.shape, q_stage.dtype)
        m_scr[...] = jnp.full(m_scr.shape, -jnp.inf, m_scr.dtype)
        l_scr[...] = jnp.zeros(l_scr.shape, l_scr.dtype)
        acc_scr[...] = jnp.zeros(acc_scr.shape, acc_scr.dtype)
        zrow[...] = jnp.zeros(zrow.shape, zrow.dtype)
        lse_fin[...] = jnp.full(lse_fin.shape, -jnp.inf, lse_fin.dtype)
        for f in range(S_FIELDS):
            state[f] = 0

        def scan_row(r, carry):
            j, items = carry
            kv = jnp.maximum(kv_lens_ref[r], 0)
            nt = lax.div(kv + tile - 1, tile)

            @pl.when(nt > 0)
            def _():
                lst_set(L_ROW, j, r)
                lst_set(L_NT, j, nt)
                lst_set(L_KV, j, kv)

            @pl.when(nt == 0)
            def _():
                zero_copy(r).start()
                state[S_NZ] = state[S_NZ] + 1

            return j + (nt > 0).astype(jnp.int32), items + nt

        num_j, items = lax.fori_loop(0, rows, scan_row, (jnp.int32(0), jnp.int32(0)))
        state[S_J] = num_j
        state[S_STEPS] = lax.div(items + lanes - 1, lanes)

    def issue_row_prefetch(j):
        r = lst(L_ROW, j)
        kv = lst(L_KV, j)
        flat0 = r * pages_per_seq
        lo = lax.div(flat0, PT_ALIGN) * PT_ALIGN
        u = jnp.clip(lax.div(kv + RATIO - 1, RATIO), 1, pages_per_seq)
        hi = jnp.minimum(
            lax.div(flat0 + u + PT_ALIGN - 1, PT_ALIGN) * PT_ALIGN, pages_total
        )
        lo = pl.multiple_of(lo, PT_ALIGN)
        size = pl.multiple_of(hi - lo, PT_ALIGN)
        lst_set(L_PTB, j, lax.rem(j, pt_ring) * pt_words + (flat0 - lo))
        lst_set(L_PTN, j, size)
        pt_copy(j, lo, size).start()
        q_copy(j, r).start()

    def issue_prefetches(upto):
        lo = state[S_ISS]
        hi = jnp.maximum(jnp.minimum(state[S_J], upto), lo)

        @pl.loop(lo, hi)
        def _(j):
            issue_row_prefetch(j)

        state[S_ISS] = hi

    def fill_info(slot):
        j = state[S_CJ]
        k = state[S_CK]
        num_j = state[S_J]
        for b in range(lanes):
            valid = j < num_j
            jj = jnp.minimum(j, jnp.maximum(num_j - 1, 0))
            nt = lst(L_NT, jj)
            kv = lst(L_KV, jj)
            last = valid & (k == nt - 1)
            tokens = jnp.where(valid, jnp.minimum(tile, kv - tile * k), 0)
            inf_set(slot, b, I_VALID, valid.astype(jnp.int32))
            inf_set(slot, b, I_J, jj)
            inf_set(slot, b, I_K, k)
            inf_set(slot, b, I_LAST, last.astype(jnp.int32))
            inf_set(slot, b, I_TOK, tokens)
            inf_set(slot, b, I_FIRST, (valid & (k == 0)).astype(jnp.int32))
            j = jnp.where(last, j + 1, j)
            k = jnp.where(last, 0, jnp.where(valid, k + 1, k))
        state[S_CJ] = j
        state[S_CK] = k

    def prepare_step(slot):
        for b in range(lanes):

            @pl.when(inf(slot, b, I_FIRST) == 1)
            def _(b=b):
                j = inf(slot, b, I_J)
                ring = lax.rem(j, q_ring)
                pt_copy(j, 0, pl.multiple_of(lst(L_PTN, j), PT_ALIGN)).wait()
                q_copy(j, 0).wait()
                q48[ring] = q_stage[ring, 0].astype(jnp.float32)

            inf_set(
                slot,
                b,
                I_PTB,
                lst(L_PTB, inf(slot, b, I_J)) + groups * inf(slot, b, I_K),
            )

    # ---- fetch issue ---------------------------------------------------------
    def issue_lane_fast(slot, b):
        ptb = inf(slot, b, I_PTB)
        tokens = inf(slot, b, I_TOK)
        full_g = lax.div(tokens, RATIO)
        rem_tok = tokens - RATIO * full_g
        n_chunks = lax.div(full_g, FAST_GROUP_CHUNK)
        tail_g0 = n_chunks * FAST_GROUP_CHUNK
        rem_g = full_g - tail_g0

        @pl.loop(0, n_chunks)
        def _(c):
            g0 = c * FAST_GROUP_CHUNK
            for u in range(FAST_GROUP_CHUNK):
                gi = g0 + u
                kv_copy(slot, b, pt_smem[ptb + gi] * RATIO, RATIO * gi, RATIO).start()

        @pl.when(rem_g > 0)
        def _():
            for bit_len in (8, 4, 2, 1):
                prefix_mask = (FAST_GROUP_CHUNK - 1) ^ ((bit_len << 1) - 1)

                @pl.when((rem_g & bit_len) != 0)
                def _(bit_len=bit_len, prefix_mask=prefix_mask):
                    g0 = tail_g0 + (rem_g & prefix_mask)
                    for u in range(bit_len):
                        gi = g0 + u
                        kv_copy(
                            slot,
                            b,
                            pt_smem[ptb + gi] * RATIO,
                            RATIO * gi,
                            RATIO,
                        ).start()

        @pl.when(rem_tok > 0)
        def _():
            kv_copy(
                slot,
                b,
                pt_smem[ptb + full_g] * RATIO,
                RATIO * full_g,
                rem_tok,
            ).start()

    def issue_step(slot):
        with _kscope("qsa_row_decode.issue"):
            for b in range(lanes):

                @pl.when(inf(slot, b, I_VALID) == 1)
                def _(b=b):
                    issue_lane_fast(slot, b)

    def wait_step(slot):
        for b in range(lanes):

            @pl.when(inf(slot, b, I_VALID) == 1)
            def _(b=b):
                kv_copy(slot, b, 0, 0, inf(slot, b, I_TOK)).wait()

    # ---- compute -------------------------------------------------------------
    def finish(slot, b, acc, l_val, m_val):
        j = inf(slot, b, I_J)
        r = lst(L_ROW, j)
        oslot = lax.rem(j, out_ring)

        @pl.when(j >= out_ring)
        def _():
            out_copy(oslot, 0).wait()

        with _kscope("qsa_row_decode.out"):
            batch_l = utils.broadcast_minor(l_val, acc.shape)
            result = lax.div(acc, batch_l).astype(cfgs.serve.dtype_out)
            o_stage[oslot, 0] = result[0]
            out_copy(oslot, r).start()

            lse_val = m_val + jnp.log(jnp.maximum(l_val, 1e-9))
            lse_val = lse_val.astype(cfgs.serve.dtype_out)[0]  # [heads, 128]
            num_lanes = lse_val.shape[-1]
            qrow = lax.broadcasted_iota(jnp.int32, lse_val.shape, 0)
            lane = lax.broadcasted_iota(jnp.int32, lse_val.shape, 1)
            pick = (qrow == lane) & (lane < heads)
            y = jnp.max(jnp.where(pick, lse_val, -jnp.inf), axis=0, keepdims=True)

            base = pl.multiple_of(lax.div(r, 8) * 8, 8)
            cur = lse_fin[pl.ds(base, 8), :]
            rid = lax.broadcasted_iota(jnp.int32, (8, num_lanes), 0) + base
            lse_fin[pl.ds(base, 8), :] = jnp.where(rid == r, y, cur)

    def compute(slot):
        with _kscope("qsa_row_decode.compute"):
            kv_in = _annotate(kv_win.at[slot])
            q = jnp.stack(
                [q48[lax.rem(inf(slot, b, I_J), q_ring)] for b in range(lanes)],
                axis=0,
            )
            q = q.reshape(
                lanes, cfgs.model.num_kv_heads, heads, cfgs.aligned_q_head_dim
            )
            q = q[..., : cfgs.compute_kv_head_dim]

            k_b = []
            v_b = []
            for b_idx in range(lanes):
                heads_per_load = pl.cdiv(cfgs.serve.packing_kv, 2)
                ks = []
                vs = []
                for kv_head_start in range(0, cfgs.model.num_kv_heads, heads_per_load):
                    bkv_lst = _load_kv(kv_in, b_idx, kv_head_start * 2, cfgs=cfgs)
                    ks.append(jnp.stack([k for k, _ in bkv_lst], axis=0))
                    vs.append(jnp.stack([v for _, v in bkv_lst], axis=0))
                k, v = jnp.concat(ks, axis=0), jnp.concat(vs, axis=0)
                k = k.reshape(-1, cfgs.bkv_sz, cfgs.aligned_kv_head_dim)
                v = v.reshape(-1, cfgs.bkv_sz, cfgs.aligned_kv_head_dim)
                k_b.append(k[: cfgs.model.num_kv_heads])
                v_b.append(v[: cfgs.model.num_kv_heads])
            k = jnp.stack(k_b, axis=0)
            v = jnp.stack(v_b, axis=0)
            k, v, k_scale, v_scale = rpa.get_scale_factors(k, v, cfgs=cfgs)

            m_val = m_scr[...]
            l_val = l_scr[...]
            acc_val = acc_scr[...]
            flags = _LaneFlags([inf(slot, b, I_LAST) for b in range(lanes)])
            causal_offsets = [
                jnp.where(
                    inf(slot, b, I_VALID) == 1,
                    inf(slot, b, I_K) * tile - (lst(L_KV, inf(slot, b, I_J)) - 1),
                    jnp.int32(0),
                )
                for b in range(lanes)
            ]
            step_meta = rpa.ComputeMetadata(causal_offset=causal_offsets)
            q_slice = slice(0, heads)
            mask_shape = (lanes, cfgs.model.num_kv_heads, heads, cfgs.bkv_sz)
            custom_mask = rpa.generate_mask(
                mask_shape,
                bq_start=0,
                step_meta=step_meta,
                cfgs=cfgs,
            )
            p, alpha_list, m_next, l_next, m_carry, l_carry = (
                flash_attention.flash_attention_qk_softmax(
                    0,
                    q[:, :, q_slice],
                    k,
                    m_val[:, q_slice],
                    l_val[:, q_slice],
                    flags,
                    custom_mask=custom_mask,
                    cfgs=cfgs,
                    bq_start=0,
                    k_scale=k_scale,
                )
            )
            m_scr[:, q_slice] = m_carry
            l_scr[:, q_slice] = l_carry
            o_next, o_carry = flash_attention.flash_attention_pv(
                p,
                v,
                alpha_list,
                acc_val[:, q_slice],
                0,
                flags,
                cfgs=cfgs,
                v_scale=v_scale,
            )
            acc_scr[:, q_slice] = o_carry

        for b in range(lanes):

            @pl.when((inf(slot, b, I_VALID) == 1) & (inf(slot, b, I_LAST) == 1))
            def _(b=b):
                finish(slot, b, o_next[b], l_next[b], m_next[b])

    # ---- stream --------------------------------------------------------------
    steps = state[S_STEPS]

    @pl.when(steps > 0)
    def _():
        with _kscope("qsa_row_decode.meta"):
            fill_info(0)
            issue_prefetches(state[S_CJ] + LOOKAHEAD)
            prepare_step(0)
        issue_step(0)

        @pl.loop(0, steps)
        def _(s):
            slot = lax.rem(s, 2)
            nxt = 1 - slot
            has_next = s + 1 < steps
            wait_step(slot)

            @pl.when(has_next)
            def _():
                with _kscope("qsa_row_decode.meta"):
                    fill_info(nxt)
                    prepare_step(nxt)
                issue_step(nxt)

            compute(slot)

            @pl.when(has_next)
            def _():
                with _kscope("qsa_row_decode.meta"):
                    issue_prefetches(state[S_CJ] + LOOKAHEAD)

    # ---- drain ---------------------------------------------------------------
    num_j = state[S_J]

    @pl.loop(jnp.maximum(num_j - out_ring, 0), num_j)
    def _(j):
        out_copy(lax.rem(j, out_ring), 0).wait()

    @pl.loop(0, state[S_NZ])
    def _(t):
        zero_copy(0).wait()

    with _kscope("qsa_row_decode.out"):
        lse_ref[...] = lse_fin[...]


def fused_row_decode_attention(
    q: jax.Array,
    cache: jax.Array,
    pages: jax.Array,
    kv_lens: jax.Array,
    *,
    ratio: int,
    sm_scale: float,
    k_scale: float,
    v_scale: float,
    kv_slot: int,
    tile: int = 512,
    lanes: int = 4,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Schedule-free per-row decode QSA attention returning ``(out, lse)``.

    ``q`` is ``[rows, heads, q_head_dim]`` (bf16 or f32), ``cache`` is
    ``[num_pages, page_size, 1, packing, cache_head_dim]``, ``pages`` is
    ``int32[rows, pages_per_seq]`` virtual micro-page ids from
    ``qsa_rpa.virtual_page_metadata``, and ``kv_lens`` is ``int32[rows]``
    effective attended token counts (``0`` for inactive/unowned rows, which
    produce ``0.0`` and ``-inf``).
    """
    q_dim = q.shape[-1]
    cache_dim = cache.shape[-1]
    if q_dim < cache_dim:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, cache_dim - q_dim)))
    rows, heads, head_dim = q.shape
    pages_per_seq = pages.shape[1]
    if not (
        ratio == RATIO
        and tile >= 128
        and tile % 128 == 0
        and tile % RATIO == 0
        and lanes >= 1
        and cache.ndim == 5
        and cache.shape[1] % RATIO == 0
        and cache.shape[2] == 1
        and cache.shape[4] == head_dim
        and 0 <= kv_slot < cache.shape[3] // 2
        and pages.shape == (rows, pages_per_seq)
        and kv_lens.shape == (rows,)
    ):
        raise ValueError(
            "fused_row_decode_attention: unsupported shapes "
            f"q={q.shape} cache={cache.shape} pages={pages.shape} "
            f"kv_lens={kv_lens.shape} ratio={ratio} tile={tile} "
            f"lanes={lanes} kv_slot={kv_slot}"
        )
    cfgs = row_decode_rpa_configs(
        rows=rows,
        heads=heads,
        head_dim=head_dim,
        sm_scale=sm_scale,
        kv_dtype=cache.dtype,
        tile=tile,
        lanes=lanes,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_slot=kv_slot,
        pages_per_seq=pages_per_seq,
    )
    if cfgs.serve.packing_kv != cache.shape[3] or cfgs.kv_hbm_stride != 1:
        raise ValueError(
            f"fused_row_decode_attention: cache rows {cache.shape} are not "
            "one packed sublane"
        )
    q_ring = max(Q_RING, LOOKAHEAD + lanes, 2 * lanes)
    pt_ring = max(PT_RING, LOOKAHEAD + lanes, 2 * lanes)
    out_ring = max(OUT_RING, 2 * lanes)
    num_lanes = pltpu.get_tpu_info().num_lanes
    pt_words = -(-(pages_per_seq + 2 * PT_ALIGN) // PT_ALIGN) * PT_ALIGN
    lse_rows = -(-rows // 8) * 8
    pages_flat = pages.astype(jnp.int32).reshape(-1)
    pages_pad = (-pages_flat.shape[0]) % PT_ALIGN
    if pages_pad:
        pages_flat = jnp.pad(pages_flat, (0, pages_pad))

    body = functools.partial(
        _kernel,
        cfgs=cfgs,
        rows=rows,
        pages_per_seq=pages_per_seq,
        q_ring=q_ring,
        pt_ring=pt_ring,
        out_ring=out_ring,
        dma_rows=bool(interpret or DMA_ROWS),
    )
    scratch = [
        pltpu.VMEM((2, *cfgs.kv_vmem_shape), cache.dtype),  # kv_win
        pltpu.VMEM((q_ring, 1, heads, head_dim), q.dtype),  # q_stage
        pltpu.VMEM((q_ring, heads, head_dim), jnp.float32),  # q48
        pltpu.VMEM(cfgs.lm_scratch_shape, jnp.float32),  # m_scr
        pltpu.VMEM(cfgs.lm_scratch_shape, jnp.float32),  # l_scr
        pltpu.VMEM(cfgs.acc_scratch_shape, jnp.float32),  # acc_scr
        pltpu.VMEM((out_ring, 1, heads, head_dim), jnp.float32),  # o_stage
        pltpu.VMEM((1, heads, head_dim), jnp.float32),  # zrow
        pltpu.VMEM((lse_rows, num_lanes), jnp.float32),  # lse_fin
        pltpu.SMEM((pt_ring * pt_words,), jnp.int32),  # pt_smem
        pltpu.SMEM((L_FIELDS * max(rows, 1),), jnp.int32),  # lists
        pltpu.SMEM((2 * lanes * I_FIELDS,), jnp.int32),  # info
        pltpu.SMEM((S_FIELDS,), jnp.int32),  # state
        pltpu.SemaphoreType.DMA((2,)),  # kv_sem
        pltpu.SemaphoreType.DMA((q_ring,)),  # q_sem
        pltpu.SemaphoreType.DMA((pt_ring,)),  # pt_sem
        pltpu.SemaphoreType.DMA((out_ring,)),  # o_sem
        pltpu.SemaphoreType.DMA((1,)),  # z_sem
    ]
    out, lse = pl.pallas_call(
        body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((lse_rows, num_lanes), lambda *_: (0, 0)),
            ],
            scratch_shapes=scratch,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, heads, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((lse_rows, num_lanes), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=cfgs.vmem_limit_bytes,
            disable_bounds_checks=not BOUNDS_CHECKS,
            flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True},
        ),
        name=kernel_name(tile, lanes),
        interpret=interpret,
    )(
        kv_lens.astype(jnp.int32),
        q,
        pages_flat,
        cache.reshape(-1, *cache.shape[2:]),
    )
    return out[:, :, :q_dim], lse[:rows, :heads]
