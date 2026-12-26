# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Fused persistent TensorCore + SparseCore FP8 dense indexer on TPU v7x.

Runs a persistent TensorCore FP8 paged MQA scorer concurrently with a
persistent SparseCore block top-k & optional score/candidate publisher over a
bounded shared HBM ring (``<= 512 MiB``), preserving bit-exact selection parity.
Supports both 2D int32 KV banks (FP32 scales) and 4D SAL uint8 caches (UE8M0
scales) as well as ``return_scores=True`` for DCP2 decode merge.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from jax.experimental.xla_metadata import set_xla_metadata

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streaming_topk import (
    ORDERED_NEG_INF,
    _ordered_bits,
)
from vllm_torchtpu.kernels.scheduling_groups import reserve_scheduling_group_ids

from .fp8 import common, dense_logits_v2, tuned
from .fp8.cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout
from .fp8.common import _dma_rows
from .fp8.tuned import PACKED_FP8_MQA_CONFIG
from .publication import BLOCK_RADIX_BUCKETS, BLOCK_RADIX_TOP_BITS, Radix

# Limit the shared live score buffer to 512 MiB (128M FP32 elements).
FUSED_SCORE_ELEMENTS = 1 << 27
# Cap wrapped rings at 8 SparseCore waves so TC stays ahead of SC within the
# 512 MiB transient HBM budget.
_MAX_RING_WAVES = 8
# 2048 keys (256 blocks at bm=8) keeps 256-512 DMAs in flight per subcore
# while shrinking the ping-pong fetch buffer to 16 KiB.
_FETCH_BATCH_TARGET_KEYS = 2048
_ACK_DONE_SENTINEL = 0x3FFFFFFF
_POLL_DELAY_NS = 500
_POLL_MAX_REPS = 4

_VMEM, _SMEM, _DMA = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
_ds, _dma, _acopy = pl.ds, pltpu.make_async_copy, pltpu.async_copy
_i32, _f32 = jnp.int32, jnp.float32


def _sc_push_dma(src, dst, sem):
    """Create a SparseCore VMEM->HBM push-stream DMA tracked via source semaphore."""
    # SparseCore push streams ignore destination semaphores; tracking completion
    # via `src_sem` ensures `wait()` blocks until VMEM reads finish (wait_read)
    # and HBM writes land (wait_write) before VMEM reuse or kernel exit.
    return _dma(src, dst, None, src_sem=sem)


def _sc_push_acopy(src, dst, sem):
    """Start a SparseCore VMEM->HBM push-stream DMA tracked via source semaphore."""
    cp = _sc_push_dma(src, dst, sem)
    cp.start()
    return cp


class _ScPlan(NamedTuple):
    bw: int
    blocks: int
    flim: int
    fblk: int
    resident: bool
    buffers: int
    bkeys: int
    fetched_words: int
    saved_hist_words: int
    keys_words: int
    limit_words: int
    fixed_words: int


class _Plan(NamedTuple):
    info: pltpu.TpuInfo
    sc_cores: int
    sc_subcores: int
    sc_lanes: int
    sc_vmem_bytes: int
    tile: int
    key_tile: int
    plan: list[Any]
    capacity: int
    stride: int
    ring_rows: int
    wrap: bool
    given: bool
    sel_block: int
    max_block: int
    sp: _ScPlan


def _v(n: int, dt=_i32):
    return _VMEM((n,), dt)


def _s(n: int):
    return _SMEM((n,), _i32)


def _align(n: Any, a: int) -> Any:
    return pl.cdiv(n, a) * a


def _pad_1d(x: jax.Array, align: int, fill: int = 0) -> jax.Array:
    n = x.shape[0]
    padded = _align(max(n, 1), align)
    return x if padded == n else jnp.pad(x, (0, padded - n), constant_values=fill)


def _default_blocks(k: int, lanes: int) -> int:
    return _align(k + 1, lanes)


def _chunk_size(width: int) -> int:
    return math.gcd(width, 8192)


def _poll_until(read_fn, target, init_reps, *, strict: bool = False):
    """Read-first exponential backoff poll (1 -> 16 us) until condition holds."""
    cond = (lambda s: s[0] <= target) if strict else (lambda s: s[0] < target)

    def step(s):
        pl.loop(0, s[1])(lambda _: pl.delay(_POLL_DELAY_NS))
        return read_fn(), jnp.minimum(s[1] * 2, _POLL_MAX_REPS)

    return lax.while_loop(cond, step, (read_fn(), init_reps))[0]


def _sc_plan(
    info: pltpu.TpuInfo,
    rows: int,
    width: int,
    k: int,
    bsz: int,
    mblk: int | None,
    pub_fine: int,
    publish: int = 0,
    wrap: bool = False,
    return_scores: bool = False,
) -> _ScPlan | None:
    """Plan SparseCore VMEM layout for resident, given-maxima, or folded selection."""
    sc = info.sparse_core
    if sc is None or min(rows, bsz, k) < 1 or k >= width or min(publish, pub_fine) < 0:
        return None
    lanes, align = sc.num_lanes, info.num_lanes
    if lanes % bsz or width % align or k % align or publish % lanes or pub_fine % lanes:
        return None
    bw = _align(pl.cdiv(width, bsz), align)
    flim = _default_blocks(k, lanes)
    blocks, fblk, chunk = flim, bsz, _chunk_size(width)
    if mblk is not None:
        fold = bsz // mblk
        if bsz % mblk or fold & (fold - 1):
            return None
        if fold > 1:
            if fold * _chunk_size(bw) > 2 * chunk:
                return None
            if pub_fine:
                if fold > mblk:
                    return None
                blocks, fblk = max(pub_fine, flim), mblk
    if blocks * fblk >= width:
        return None
    cands, fine = flim * fblk, fblk != bsz
    unit = math.lcm(align, lanes * fblk)
    bkeys = min(_align(cands, unit), max(unit, _FETCH_BATCH_TARGET_KEYS // unit * unit))
    fetched = max(2 * bkeys, blocks * (bsz // fblk) if fine else 0)
    saved = BLOCK_RADIX_BUCKETS if publish else lanes
    pub_k = _align(blocks, align) + publish if fine and 0 < publish < flim else publish
    use_compact_res = not publish and not fine and bsz > 1
    cands_pad = cands + lanes if use_compact_res else cands
    kwords, lwords = max(blocks, cands_pad, pub_k), _align(rows, align)
    ctrl = 2 * align if wrap else align
    out_score_words = k if return_scores else lanes
    fixed = (
        BLOCK_RADIX_BUCKETS
        + saved
        + blocks
        + kwords
        + k
        + out_score_words
        + lwords
        + ctrl
    )
    for res in (True, False) if mblk is None else (False,):
        if not res and chunk % (lanes * bsz):
            continue
        res_fw = cands_pad if (res and use_compact_res) else lanes
        for bufs in (2, 1):
            swords = bufs * width + res_fw if res else 2 * chunk + fetched
            if 4 * (fixed + bufs * bw + swords) <= sc.vmem_capacity_bytes:
                fw = res_fw if res else fetched
                a = (bw, blocks, flim, fblk, res, bufs)
                return _ScPlan(*a, bkeys, fw, saved, kwords, lwords, fixed)
    return None


def _ring_geometry(
    tokens: int, capacity: int, sc_num_cores: int, sc_num_subcores: int
) -> tuple[int, int, bool]:
    """Return ``(stride, ring_rows, use_ring_wrap)`` bounded by 512 MiB."""
    stride = sc_num_cores * sc_num_subcores
    if tokens * capacity <= FUSED_SCORE_ELEMENTS:
        return stride, tokens, False
    max_rows = (FUSED_SCORE_ELEMENTS // capacity) // stride * stride
    if max_rows < 2 * stride:
        return 0, 0, False
    return stride, min(max_rows, _MAX_RING_WAVES * stride), True


def _selection_and_ring_plan(
    tokens: int,
    width: int,
    topk: int,
    maxima_block: int,
    publish: int,
    query_size: int,
    layout: PackedFP8Layout,
    *,
    return_scores: bool = False,
) -> _Plan | None:
    """Validate fused TC+SC support and compute shared ring & kernel geometry."""
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if info.generation != 7 or sc is None or min(tokens, width, maxima_block) < 1:
        return None
    if layout.page_size % PAGE_RECORDS or maxima_block & (maxima_block - 1):
        return None
    if PAGE_RECORDS % maxima_block:
        return None

    tile = tuned.paged_mqa_query_tile(query_size, 32)
    tile += int(tile > 1 and tile % 2)
    kt = tuned.paged_mqa_key_tile(
        width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    mxu, sub = info.mxu_column_size, info.num_sublanes
    slots, ok, inner = mxu // 32, (mxu, sub) == (256, 8), max(0, 2 * tile - mxu // 32)
    aligned = kt % (dense_logits_v2._GROUP * mxu) == 0
    plan: list[Any] = []
    if ok and aligned and (tile == 1 or tile % 2 == 0) and 2 * inner <= slots:
        pairs = zip(dense_logits_v2._OUTER, dense_logits_v2._INNER)
        plan = [(p, tile, slice(inner, tile)) for p in pairs]
        if inner:
            plan.append((dense_logits_v2._INNER, inner, slice(0, inner)))
    if not (plan or (ok and aligned and tile == slots)):
        return None

    cap = _align(width, kt)
    stride, ring, wrap = _ring_geometry(tokens, cap, sc.num_cores, sc.num_subcores)
    if ring == 0:
        return None

    def try_plan(bsz, mblk, pf):
        return _sc_plan(
            info,
            tokens,
            cap,
            topk,
            bsz,
            mblk,
            pf,
            publish,
            wrap,
            return_scores=return_scores,
        )

    res = try_plan(maxima_block, None, 0)
    if res is not None and res.resident:
        sp, sblk, given = res, maxima_block, False
    else:
        sp, sblk, given = None, 0, True
        for sz in (maxima_block, 2 * maxima_block):
            cand = try_plan(sz, maxima_block, publish)
            if cand is not None:
                sp, sblk = cand, sz
                break
        if sp is None or kt % (maxima_block * info.num_lanes) != 0:
            return None
    return _Plan(
        info=info,
        sc_cores=sc.num_cores,
        sc_subcores=sc.num_subcores,
        sc_lanes=sc.num_lanes,
        sc_vmem_bytes=sc.vmem_capacity_bytes,
        tile=tile,
        key_tile=kt,
        plan=plan,
        capacity=cap,
        stride=stride,
        ring_rows=ring,
        wrap=wrap,
        given=given,
        sel_block=sblk,
        max_block=maxima_block,
        sp=sp,
    )


def is_supported(
    tokens: int,
    width: int,
    topk: int,
    maxima_block: int,
    publish: int,
    query_size: int,
    layout: PackedFP8Layout,
    *,
    return_scores: bool = False,
) -> bool:
    """Return True when fused persistent TC+SC scoring and block top-k is supported."""
    return (
        _selection_and_ring_plan(
            tokens,
            width,
            topk,
            maxima_block,
            publish,
            query_size,
            layout,
            return_scores=return_scores,
        )
        is not None
    )


def can_skip_short_rows(topk: int, maxima_block: int, publish: int) -> bool:
    """Return True when short rows (length <= topk) fit within published blocks."""
    return not publish or pl.cdiv(topk, maxima_block) <= publish


# ---------------------------------------------------------------------------
# TensorCore persistent scorer (subclasses fp8/dense_logits_v2.py)
# ---------------------------------------------------------------------------


class _FusedDenseKernel(dense_logits_v2._DenseKernel):
    """Persistent packed FP8 scorer writing into a shared HBM ring for SparseCore."""

    def __init__(self, smem, inputs, refs, meta, ready, ack):
        (
            tiling,
            p,
            layout,
            block,
            row_shift,
            tokens,
            num_reqs,
            skip_short,
            ue8m0_scale,
        ) = meta
        bargs = (
            smem,
            inputs,
            refs,
            tiling,
            p.info,
            layout,
            (p.plan, True, ue8m0_scale),
            row_shift,
        )
        super().__init__(*bargs, block=block)
        self.num_reqs, self.ring_rows, self.stride = num_reqs, p.ring_rows, p.stride
        self.ring_waves, self.wrap = p.ring_rows // p.stride, p.wrap
        self.skip_short = skip_short
        self.rdy_h, self.rdy_s, self.rdy_sem = ready
        self.ack_h, self.ack_v, self.ack_sem = ack
        self.begin, self.end = _i32(0), _i32(tokens)
        self.query_bounds = smem[0], self.q_tile, self.end

    def row_length(self, row):
        raw = self.lengths[row]
        return jnp.where(raw <= self.skip_short, 0, raw) if self.skip_short > 0 else raw

    def next_query(self, query):
        offsets, tile_size, end = self.query_bounds
        start = query.start + query.count
        req = lax.while_loop(
            lambda r: (r < self.num_reqs - 1) & (start >= offsets[r + 1]),
            lambda r: r + 1,
            query.page_row,
        )
        cnt = jnp.minimum(tile_size, jnp.minimum(offsets[req + 1], end) - start)
        return common.QueryTile(start, cnt, req)

    def drain_q_slot(self, q_slot):
        for s in (2 * q_slot, 2 * q_slot + 1):
            self.wait_slot(s, self.counts[s])
            self.counts[s] = _i32(0)

    def publish_ready(self, ready_count, inflight, *, wait: bool = False):
        cp = _dma(self.rdy_s, self.rdy_h, self.rdy_sem)
        pl.when(inflight)(cp.wait)
        self.rdy_s[0] = ready_count
        cp.start()
        if wait:
            cp.wait()
        return jnp.bool_(not wait)

    def wait_ring_space(self, query, prev_q, ready_in, min_ack):
        if not self.wrap:
            return ready_in, min_ack
        assert (
            self.ack_h is not None
            and self.ack_v is not None
            and self.ack_sem is not None
        )
        need = ((query.start + query.count - 1) // self.stride) - self.ring_waves + 1

        def do_wait(state):
            inflight, _ = state

            def read_ack():
                _acopy(self.ack_h, self.ack_v, self.ack_sem).wait()
                return jnp.min(self.ack_v[:, 0])

            # Check ack before draining the previous query slot so non-wrapping
            # waves stay overlapped; if behind, flush ready first to avoid deadlock.
            first = read_ack()

            def drain_and_poll(cur):
                self.drain_q_slot(prev_q)
                cur = self.publish_ready(query.start, cur, wait=True)
                return cur, _poll_until(read_ack, need, _i32(1))

            return lax.cond(
                first >= need, lambda c: (c, first), drain_and_poll, inflight
            )

        return lax.cond(
            (query.count > 0) & (need > min_ack),
            do_wait,
            lambda s: s,
            (ready_in, min_ack),
        )

    def run(self):
        z = _i32(0)
        q0 = self.next_query(common.QueryTile(self.begin, z, z))
        q1 = self.next_query(q0)
        groups = (q0, q1, self.next_query(q1))
        for s in range(self.counts.shape[0]):
            self.counts[s] = z
        if self.sanitize_buf is not None:
            sb = self.sanitize_buf
            sb[0] = jnp.zeros(sb.shape[1:], sb.dtype)
        if self.tiles == 1:
            dargs = (
                self.query_bounds[0],
                self.lengths,
                self.begin,
                self.end,
                self.q_tile,
            )
            self.resident = dense_logits_v2._detect_resident(
                *dargs, num_reqs=self.num_reqs, min_active_len=self.skip_short
            )
        self.copy_queries(q0, 0)
        state = (*groups, tuple(map(self.limit, groups)), z, z, z, jnp.bool_(False), z)
        final = lax.while_loop(
            lambda s: s[0].start < self.end,
            lambda s: _FusedQueryBlock(self, s[:-2]).run_fused(s[-2], s[-1]),
            state,
        )
        pl.loop(0, 4)(lambda s: self.wait_slot(s, self.counts[s]))
        self.publish_ready(self.end, final[-2], wait=True)


class _FusedQueryBlock(dense_logits_v2._QueryBlock):
    """Add modulo ring publish and ready/ack handshakes on top of `_QueryBlock`."""

    @property
    def _fk(self) -> _FusedDenseKernel:
        return cast(_FusedDenseKernel, self.k)

    def publish(self, tile, _=None, *, padding=False, fragments=None):
        del padding
        k, slot = self._fk, self.output_slot(tile)
        if not k.wrap:
            super().publish(tile, fragments=fragments)
            return
        if fragments is not None:
            k.counts[4 + slot] = fragments
        srow, cnt = self.groups[0].start, self.groups[0].count
        s0, contig = srow % k.ring_rows, (srow % k.ring_rows) + cnt <= k.ring_rows
        for buf, out, writes in k.transfers:
            sem = writes.at[slot]
            sz = k.output_width(buf, fragments) if fragments is not None else None
            src, dst = buf.at[slot], out.at[:, _ds(tile * buf.shape[-1], buf.shape[-1])]
            cols = slice(None) if sz is None else _ds(0, sz)

            def cp_contig(src=src, dst=dst, sem=sem, sz=sz):
                _dma_rows(
                    src, dst, sem, cnt, dst_start=s0, size=sz, block_rows=k.sublanes
                )

            def cp_wrap(src=src, dst=dst, sem=sem, cols=cols):
                for loc in range(k.q_tile):

                    @pl.when(loc < cnt)
                    def _(loc=loc):
                        r = (srow + loc) % k.ring_rows
                        _dma(
                            src.at[_ds(loc, 1), cols], dst.at[_ds(r, 1), cols], sem
                        ).start()

            lax.cond(contig, cp_contig, cp_wrap)

    def run_fused(self, ready_in, min_ack):
        k, prev_q = self._fk, 1 - self.q_slot
        ready_in, min_ack = k.wait_ring_space(self.groups[0], prev_q, ready_in, min_ack)
        next_base = super().run()

        def pub_prev(cur):
            k.drain_q_slot(prev_q)
            return k.publish_ready(self.groups[0].start, cur, wait=False)

        return (
            *next_base,
            lax.cond(self.step > 0, pub_prev, lambda x: x, ready_in),
            min_ack,
        )


def _build_tc_kernel(
    p: _Plan,
    layout: PackedFP8Layout,
    shapes,
    skip_short: int,
    *,
    ue8m0_scale: bool = False,
    issue_depth: int | None = None,
) -> Callable[..., tuple[jax.Array]]:
    tokens, num_reqs, num_banks, page_cnt, q_dt, rshift, slens, w_rows = shapes
    info, tile, kt, lanes = p.info, p.tile, p.key_tile, p.info.num_lanes
    block, cfg = (p.max_block if p.given else 0), PACKED_FP8_MQA_CONFIG
    depth = issue_depth or cfg.issue_depth
    tiling = replace(cfg, key_tile=kt, query_tile=tile, issue_depth=depth)
    k_rows = (kt // layout.page_size) * layout.page_rows
    dbufs = [
        _VMEM((2 * tile, 32, 128), q_dt),
        _VMEM((cfg.key_buffers, k_rows, 128), _i32),
        _VMEM((4, tile, kt), _f32),
        _s(8),
        _s(4 * page_cnt),
    ]
    dsems = [(cfg.key_buffers,), (4,), (2,), (4,)]
    if block:
        dbufs.append(_VMEM((4, tile, _align(pl.cdiv(kt, block), lanes)), _f32))
        dsems.append((4,))
    if p.plan:
        p_rows = (PAGE_ROWS - 1) * (layout.page_size // PAGE_RECORDS)
        dbufs.append(_VMEM((2, p_rows, 128), _i32))
        dsems.append((1,))
    tc_bufs = (_VMEM((w_rows, 32), _f32), *map(_s, (*slens, lanes)))
    scratch: dict[str, Any] = {
        "dbufs": tuple(dbufs),
        "dsems": tuple(_DMA(s) for s in dsems),
        "sems": (_DMA, _DMA),
        "bufs": tc_bufs,
    }
    if p.wrap:
        scratch["ack"] = (_VMEM((p.stride, lanes), _i32), _DMA)
    meta = (
        tiling,
        p,
        layout,
        block,
        rshift,
        tokens,
        num_reqs,
        skip_short,
        ue8m0_scale,
    )

    def tc_body(q_ref, w_hbm, *rest, dbufs, dsems, bufs, sems, ack=None):
        w_v, off_s, len_s, val_s, rdy_s = bufs
        init_sem, rdy_sem = sems
        ack_v, ack_sem = ack if ack is not None else (None, None)
        banks, tail = rest[:num_banks], list(rest[num_banks:])
        tbl, off_h, len_h, val_h, s_ring = tail[:5]
        del tail[:5]
        m_ring = tail.pop(0) if block else None
        rdy_h = tail.pop(0)
        ack_h = tail.pop(0) if p.wrap else None
        dummy_out = tail.pop(0)
        pairs = ((off_h, off_s), (len_h, len_s), (val_h, val_s), (w_hbm, w_v))
        inits = [_dma(s, d, init_sem) for s, d in pairs]
        for c in inits:
            c.start()
        for c in inits:
            c.wait()
        refs = (s_ring, m_ring, (dbufs, dsems)) if block else (s_ring, (dbufs, dsems))
        smem, inp = (off_s, len_s, _i32(0), val_s), (q_ref, w_v, banks, tbl)
        rdy, ack_t = (rdy_h, rdy_s, rdy_sem), (ack_h, ack_v, ack_sem)
        _FusedDenseKernel(smem, inp, refs, meta, rdy, ack_t).run()
        # Write a deterministic zero so the caller can anchor this pure kernel via
        # data dependency instead of has_side_effects=True (rejected by SPMD when
        # exported without a device mesh).
        rdy_s[0] = _i32(0)
        _acopy(rdy_s, dummy_out, rdy_sem).wait()

    cp = pltpu.CompilerParams(
        has_side_effects=False,
        vmem_limit_bytes=info.vmem_capacity_bytes,
        disable_bounds_checks=True,
    )
    out_t = (jax.ShapeDtypeStruct((lanes,), _i32),)
    mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    name = "fp8_paged_mqa_logits_dense_v2_fused"
    return cast(
        Callable[..., tuple[jax.Array]],
        pl.kernel(
            tc_body,
            out_t,
            mesh=mesh,
            scratch_types=scratch,
            compiler_params=cp,
            name=name,
        ),
    )


# ---------------------------------------------------------------------------
# SparseCore persistent block top-k & optional score/candidate publisher
# ---------------------------------------------------------------------------


class _ScKernel:
    """Persistent SparseCore block top-k and optional score/candidate consumer."""

    def __init__(self, meta, s_ref, l_ref, refs, bufs, sems, dyn, ack):
        (
            p,
            rows,
            k,
            pub,
            skip,
            return_scores,
            cache,
            s_words,
            cap,
            fslots,
            fchunk,
            nsub,
        ) = meta
        sp = p.sp
        self.lanes, self.align = p.sc_lanes, p.info.num_lanes
        self.width = p.capacity
        self.given, self.bsz, self.mblk = p.given, p.sel_block, p.max_block
        self.bw, self.blocks, self.flim, self.fblk = sp.bw, sp.blocks, sp.flim, sp.fblk
        self.res, self.buffers, self.bkeys = sp.resident, sp.buffers, sp.bkeys
        self.bblks = sp.bkeys // sp.fblk
        self.stride, self.ring, self.wrap = p.stride, p.ring_rows, p.wrap
        self.fold, self.fine = self.bsz // self.mblk, self.fblk != self.bsz
        self.rows, self.k, self.pub, self.skip, self.cache = rows, k, pub, skip, cache
        self.return_scores = return_scores
        self.compact_res = self.res and not self.pub and not self.fine and self.bsz > 1
        self.cap, self.fslots, self.fchunk = cap, fslots, fchunk
        self.span, self.pf_max = self.lanes * self.bsz, self.given and self.fold == 1
        self.wstep = self.align // math.gcd(self.align, self.fblk)
        self.wunit = self.wstep * self.fblk

        tail = list(refs)
        self.s_ref, self.l_ref = s_ref, l_ref
        self.m_ref = tail.pop(0) if self.given else None
        self.rdy_ref = tail.pop(0)
        self.ack_ref = tail.pop(0) if self.wrap else None
        self.out_ref = tail.pop(0)
        self.pub_ref = tail.pop(0) if pub else None
        self.score_out_ref = tail.pop(0) if return_scores else None
        self.hist, self.saved, self.bids, self.keys = bufs[:4]
        self.out, self.out_scores, self.lims, self.rdy_v = bufs[4:]
        self.s_sems, self.m_sem, self.o_sem, self.o_score_sem, self.l_sem = sems[:5]
        self.p_sem, self.f_sems, self.r_sem = sems[5:]
        if cache:
            (ar,) = dyn
            self.arena, self.maxm = ar, ar.at[_ds(0, self.bw)]
            self.sbufs = ar.at[_ds(self.bw, s_words)]
            self.fetch = ar.at[_ds(self.bw + s_words, sp.fetched_words)]
        else:
            self.arena = None
            self.sbufs, self.maxm, self.fetch = dyn
        self.ack_v, self.ack_sem = ack if ack is not None else (None, None)
        self.radix = Radix(self.hist, self.lanes)
        self.first = lax.axis_index("core") * nsub + lax.axis_index("subcore")

    def rslot(self, r):
        return r % self.ring if self.wrap else r

    def scalar(self, ref, idx):
        return plsc.load_gather(ref, [jnp.full(self.lanes, idx, _i32)])[0]

    def block_max(self, win, size):
        offs = self.radix.lane_ids * size
        vals = plsc.load_gather(win, [offs])
        for j in range(1, size):
            vals = jnp.maximum(vals, plsc.load_gather(win, [offs + j]))
        return vals

    def read_ready(self):
        _acopy(self.rdy_ref, self.rdy_v, self.r_sem).wait()
        return self.rdy_v[_ds(0, self.lanes)][0]

    def wait_ready(self, target, seen, tokens):
        # Poll until TC has published past `target` (ready > target) so all
        # scores/maxima DMAs for row `target` are visible in HBM.
        reps = jnp.clip(tokens >> 16, 1, _POLL_MAX_REPS)
        return lax.cond(
            seen > target,
            lambda c: c,
            lambda _: _poll_until(self.read_ready, target, reps, strict=True),
            seen,
        )

    def send_ack(self, val, inflight, *, wait: bool = False):
        if not self.wrap:
            return jnp.bool_(False)
        assert (
            self.ack_v is not None
            and self.ack_ref is not None
            and self.ack_sem is not None
        )
        cp = _sc_push_dma(self.ack_v, self.ack_ref.at[self.first], self.ack_sem)
        pl.when(inflight)(cp.wait)
        for s in range(0, self.align, self.lanes):
            self.ack_v[_ds(s, self.lanes)] = jnp.full((self.lanes,), val, _i32)
        cp.start()
        if wait:
            cp.wait()
        return jnp.bool_(not wait)

    def copy_blk(self, rs, dst, dslot, blk, sem):
        fb = self.fblk
        return _dma(
            self.s_ref.at[rs, _ds(blk * fb, fb)], dst.at[_ds(dslot * fb, fb)], sem
        )

    def issue_batch(self, rs, dst, start, count, sem):
        ln, full = self.lanes, (count // self.lanes) * self.lanes

        @pl.loop(0, full, step=ln)
        def _(off):
            ids = self.bids[_ds(start + off, ln)]
            for j in range(ln):
                self.copy_blk(rs, dst, off + j, ids[j], sem).start()

        pl.loop(full, count)(
            lambda off: self.copy_blk(
                rs, dst, off, self.scalar(self.bids, start + off), sem
            ).start()
        )

    def wait_batch(self, rs, dst, count, sem):
        ag = count // self.wstep
        aligned, words = ag * self.wstep, ag * self.wunit
        pl.when(aligned > 0)(
            lambda: _dma(
                self.s_ref.at[rs, _ds(0, words)], dst.at[_ds(0, words)], sem
            ).wait()
        )
        pl.loop(aligned, count)(lambda _: self.copy_blk(rs, dst, 0, 0, sem).wait())

    def expand_ids(self, parents, size, i):
        sh = size.bit_length() - 1
        par = plsc.load_gather(
            parents, [i * (self.lanes >> sh) + (self.radix.lane_ids >> sh)]
        )
        return par, (par << sh) | (self.radix.lane_ids & (size - 1))

    def row_cp(self, rs, slot, tokens):
        # Active-length bounded DMA: copy only the aligned visible prefix.
        sz = _align(tokens, self.align)
        return _dma(
            self.s_ref.at[rs, _ds(0, sz)],
            self.sbufs.at[_ds(slot * self.width, sz)],
            self.s_sems.at[slot],
        )

    def max_cp(self, rs, tok):
        assert self.m_ref is not None
        sz = _align(pl.cdiv(tok, self.bsz), self.align)
        return _dma(self.m_ref.at[rs, _ds(0, sz)], self.maxm.at[_ds(0, sz)], self.m_sem)

    def _maybe_pf(self, enabled, nr, seen, need_fn, start_fn):
        if not enabled:
            return jnp.bool_(False)

        def do_pf():
            nt = self.scalar(self.lims, nr)
            need = need_fn(nt)
            pl.when(need)(lambda: start_fn(self.rslot(nr), nt))
            return need

        return lax.cond((nr < self.rows) & (seen > nr), do_pf, lambda: jnp.bool_(False))

    def pf_row(self, nr, slot, seen):
        need = (lambda nt: nt > self.k) if self.skip else (lambda nt: nt > 0)
        return self._maybe_pf(
            self.res, nr, seen, need, lambda rs, nt: self.row_cp(rs, slot, nt).start()
        )

    def pf_maxima(self, nr, seen):
        def need(nt):
            ok = nt > 0
            if self.skip:
                ok = ok & (nt > self.k)
            return ok & (nt > self.cap) if self.cache else ok

        return self._maybe_pf(
            self.pf_max, nr, seen, need, lambda rs, nt: self.max_cp(rs, nt).start()
        )

    def patch_last(self, ref, live, force_last):
        ln = self.lanes

        @pl.when(live > 0)
        def _():
            last = pl.cdiv(live, ln) - 1
            pos, win = self.radix.positions(last), _ds(last * ln, ln)
            vals = (
                jnp.where(pos == live - 1, jnp.inf, ref[win])
                if force_last
                else ref[win]
            )
            ref[win] = jnp.where(pos < live, vals, -jnp.inf)

    def stream_folded(self, rs, elements):
        assert self.m_ref is not None
        fc, ln, fold = self.fchunk, self.lanes, self.fold
        reads, span_l = pl.cdiv(elements, fc), ln * fold

        def rd(c, s):
            return _dma(
                self.m_ref.at[rs, _ds(c * fc, fc)],
                self.sbufs.at[_ds(s * fc, fc)],
                self.s_sems.at[s],
            )

        pl.when(reads > 0)(lambda: rd(0, 0).start())

        @pl.loop(0, reads)
        def _(c):
            s = c % 2
            rd(c, s).wait()
            pl.when(c + 1 < reads)(lambda: rd(c + 1, 1 - s).start())

            @plsc.parallel_loop(0, fc // span_l, unroll=8)
            def _(i):
                win = self.sbufs.at[_ds(s * fc + i * span_l, span_l)]
                self.maxm[_ds(c * (fc // fold) + i * ln, ln)] = self.block_max(
                    win, fold
                )

    def select_fine(self, row_id, rs, tokens, parents, count):
        assert self.m_ref is not None and self.pub_ref is not None
        ln, bw, flim, pub = self.lanes, self.bw, self.flim, self.pub
        live, c_chunks = pl.cdiv(tokens, self.mblk), pl.cdiv(count * self.fold, ln)

        def child_ids(i):
            return self.expand_ids(parents, self.fold, i)[1]

        @pl.loop(0, pl.cdiv(live, bw))
        def _(c):
            start = c * bw
            sz = _align(jnp.minimum(live - start, bw), self.align)
            _acopy(
                self.m_ref.at[rs, _ds(start, sz)], self.maxm.at[_ds(0, sz)], self.m_sem
            ).wait()

            @plsc.parallel_loop(0, c_chunks, unroll=4)
            def _(i):
                ids = child_ids(i)
                off = ids - start
                vals = plsc.load_gather(self.maxm, [jnp.clip(off, 0, sz - 1)])
                valid = (off >= 0) & (off < bw) & (ids < live)
                vals = jnp.where(ids == live - 1, jnp.inf, vals)
                win = _ds(i * ln, ln)
                self.fetch[win] = jnp.where(
                    valid, vals, jnp.where(c == 0, -jnp.inf, self.fetch[win])
                )

        self.radix.prepare(
            self.fetch, c_chunks, lambda i: self.fetch[_ds(i * ln, ln)], unroll=8
        )
        if pub < flim:
            pbuf = self.keys.at[_ds(_align(self.blocks, self.align), pub)]
            self.radix.select(
                self.fetch, c_chunks, pbuf, child_ids, saved_histogram=self.saved
            )
            pcp = _sc_push_acopy(pbuf, self.pub_ref.at[row_id], self.p_sem)
            count = self.radix.select(self.fetch, c_chunks, self.bids, child_ids)
            pcp.wait()
        else:
            sh = self.saved if flim < pub else None
            count = self.radix.select(
                self.fetch, c_chunks, self.bids, child_ids, saved_histogram=sh
            )
            _sc_push_acopy(self.bids, self.pub_ref.at[row_id], self.p_sem).wait()
            if flim < pub:

                @pl.when(count > flim)
                def _():
                    dst = self.bids.at[_ds(0, flim)]
                    self.radix.select(self.fetch, c_chunks, dst, child_ids)

        return jnp.minimum(count, flim)

    def publish_ids(self, values, chunks, row_id):
        assert self.pub_ref is not None
        pbuf = self.keys.at[_ds(0, self.pub)]
        self.radix.select(values, chunks, pbuf, saved_histogram=self.saved)
        return _sc_push_acopy(pbuf, self.pub_ref.at[row_id], self.p_sem)

    def fill_iota(self, dst, count, limit, dst_hbm, sem):
        ln = self.lanes

        @plsc.parallel_loop(0, count // ln, unroll=8)
        def _(i):
            ids = self.radix.positions(i)
            dst[_ds(i * ln, ln)] = jnp.where(ids < limit, ids, -1)

        return _sc_push_acopy(dst, dst_hbm, sem)

    def wait_prev_out(self, row_id):
        @pl.when(row_id > self.first)
        def _():
            prev = row_id - self.stride
            _sc_push_dma(self.out, self.out_ref.at[prev], self.o_sem).wait()
            if self.score_out_ref is not None:
                _sc_push_dma(
                    self.out_scores, self.score_out_ref.at[prev], self.o_score_sem
                ).wait()

    def shortlist_blocks(self, row_id, rs, tokens, base, pf, cur, next_pf):
        ln = self.lanes
        live_b = pl.cdiv(tokens, self.bsz)
        b_chunks = pl.cdiv(live_b, ln)
        if self.pf_max:

            @pl.when(tokens > 0)
            def _():
                pl.when(jnp.logical_not(pf))(lambda: self.max_cp(rs, tokens).start())
                self.max_cp(rs, tokens).wait()
        elif self.given:
            self.stream_folded(rs, pl.cdiv(tokens, self.mblk))

        if self.res:

            def b_vals(i):
                pos = self.radix.positions(i)
                v = self.block_max(
                    self.sbufs.at[_ds(base + i * self.span, self.span)], self.bsz
                )
                if self.pub:
                    v = jnp.where(pos == live_b - 1, jnp.inf, v)
                return jnp.where(pos < live_b, v, -jnp.inf)

            self.radix.prepare(self.maxm, b_chunks, b_vals, unroll=8)
        else:
            self.patch_last(self.maxm, live_b, bool(self.pub))
            self.radix.prepare(
                self.maxm, b_chunks, lambda i: self.maxm[_ds(i * ln, ln)], unroll=8
            )
        pcp = (
            self.publish_ids(self.maxm, b_chunks, row_id)
            if (self.pub and not self.fine)
            else None
        )
        dst = self.keys.at[_ds(0, self.blocks)] if self.fine else self.bids
        if self.compact_res:
            cutoff = self.radix.threshold(self.maxm, b_chunks, self.flim)
            self.radix.emit(self.maxm, b_chunks, self.flim, cutoff, dst)
            total, _, gate, _, _ = cutoff
            chosen = jnp.minimum(total, self.flim)
        else:
            chosen = self.radix.select(self.maxm, b_chunks, dst)
            gate = jnp.uint32(ORDERED_NEG_INF + 1)
        if self.fine:
            chosen = self.select_fine(row_id, rs, tokens, dst, chosen)
        pf_after = self.pf_maxima(row_id + self.stride, cur) if self.pf_max else next_pf
        if pcp is not None:
            pcp.wait()
        return chosen, pf_after, gate

    def shortlist_resident(self, row_id, rs, tokens, next_pf):
        assert self.m_ref is not None and self.arena is not None
        ln = self.lanes
        live_b = pl.cdiv(tokens, self.mblk)
        chunks = pl.cdiv(live_b, ln)
        s_sz, m_sz = _align(tokens, self.align), _align(live_b, self.align)
        rd = _dma(
            self.s_ref.at[rs, _ds(0, s_sz)],
            self.arena.at[_ds(self.fslots, s_sz)],
            self.s_sems.at[0],
        )

        @pl.when(tokens > 0)
        def _():
            rd.start()
            _acopy(
                self.m_ref.at[rs, _ds(0, m_sz)], self.arena.at[_ds(0, m_sz)], self.m_sem
            ).wait()

        smax = self.arena.at[_ds(0, self.fslots)]
        self.patch_last(smax, live_b, bool(self.pub))
        self.radix.prepare(smax, chunks, lambda i: smax[_ds(i * ln, ln)], unroll=8)
        pcp = self.publish_ids(smax, chunks, row_id) if self.pub else None
        chosen = self.radix.select(smax, chunks, self.bids.at[_ds(0, self.flim)])
        if pcp is not None:
            pcp.wait()
        pl.when(tokens > 0)(rd.wait)
        return chosen, next_pf, jnp.uint32(ORDERED_NEG_INF + 1)

    def fetch_and_prepare(self, rs, tokens, chosen):
        ln, fb, bkeys, bblks = self.lanes, self.fblk, self.bkeys, self.bblks
        self.radix.clear()
        batches = pl.cdiv(chosen, bblks)
        sh = fb.bit_length() - 1
        loff, lblk, sc = (
            self.radix.lane_ids & (fb - 1),
            self.radix.lane_ids >> sh,
            bkeys // ln,
        )

        def buf_for(s):
            return self.fetch.at[_ds(s * bkeys, bkeys)]

        def b_cnt(b):
            return jnp.minimum(bblks, chosen - b * bblks)

        @pl.when(batches > 0)
        def _():
            self.issue_batch(rs, buf_for(0), 0, b_cnt(0), self.f_sems.at[0])

            @pl.loop(0, batches)
            def _(b):
                s, start, cnt, nb = b % 2, b * bblks, b_cnt(b), b + 1
                pl.when(nb < batches)(
                    lambda: self.issue_batch(
                        rs, buf_for(1 - s), nb * bblks, b_cnt(nb), self.f_sems.at[1 - s]
                    )
                )
                buf = buf_for(s)
                self.wait_batch(rs, buf, cnt, self.f_sems.at[s])
                n_keys = cnt * fb
                n_chunks = pl.cdiv(n_keys, ln)

                # Only the final batch's last chunk can contain trailing padding.
                @pl.when(nb == batches)
                def _():
                    lc = n_chunks - 1
                    in_b = lc * ln + self.radix.lane_ids < n_keys
                    slot = jnp.where(in_b, start + lc * (ln >> sh) + lblk, 0)
                    owner = plsc.load_gather(self.bids, [slot])
                    win = _ds(lc * ln, ln)
                    valid = in_b & (owner >= 0) & (((owner << sh) | loff) < tokens)
                    buf[win] = jnp.where(valid, buf[win], -jnp.inf)

                rd = lambda i: buf[_ds(i * ln, ln)]  # noqa: E731
                self.radix.stage_chunks(self.keys, b * sc, n_chunks, rd, unroll=8)

    def gather_from(self, src, offset, tokens):
        def _vals(i):
            owner, ids = self.expand_ids(self.bids, self.fblk, i)
            valid = (owner >= 0) & (ids < tokens)
            val = plsc.load_gather(src, [offset + jnp.where(valid, ids, 0)])
            return jnp.where(valid, val, -jnp.inf)

        return _vals

    def _emit_short(self, row_id, nr, wave, seen, ack_in, tokens):
        if self.res and self.buffers == 1:
            next_pf = self.pf_row(nr, 0, seen)
        else:
            next_pf = self.pf_maxima(nr, seen)
        next_ack = self.send_ack(wave + 1, ack_in)
        pcp = None
        if self.pub:
            assert self.pub_ref is not None
            nb = pl.cdiv(tokens, self.fblk)
            pbuf, pr = self.keys.at[_ds(0, self.pub)], self.pub_ref.at[row_id]
            pcp = self.fill_iota(pbuf, self.pub, nb, pr, self.p_sem)
        self.wait_prev_out(row_id)
        self.fill_iota(self.out, self.k, tokens, self.out_ref.at[row_id], self.o_sem)
        if pcp is not None:
            pcp.wait()
        return seen, next_pf, next_ack

    def _select_long(self, row_id, nr, wave, seen, pf, ack_in, slot, rs, tokens):
        rdx, base = self.radix, slot * self.width
        cur = self.wait_ready(row_id, seen, tokens)
        if self.res:

            @pl.when(tokens > 0)
            def _():
                pl.when(jnp.logical_not(pf))(
                    lambda: self.row_cp(rs, slot, tokens).start()
                )
                self.row_cp(rs, slot, tokens).wait()

        if self.res and self.buffers == 2:
            npf = self.pf_row(nr, 1 - slot, cur)
        else:
            npf = jnp.bool_(False)
        fits = tokens <= self.cap
        if self.cache:
            chosen, npf, gate = lax.cond(
                fits,
                lambda: self.shortlist_resident(row_id, rs, tokens, npf),
                lambda: self.shortlist_blocks(row_id, rs, tokens, base, pf, cur, npf),
            )
        else:
            chosen, npf, gate = self.shortlist_blocks(
                row_id, rs, tokens, base, pf, cur, npf
            )
        kc = pl.cdiv(chosen * self.fblk, self.lanes)
        if self.cache:
            assert self.arena is not None

            def prep_res():
                g = self.gather_from(self.arena, self.fslots, tokens)
                rdx.prepare(self.keys, kc, g, unroll=4)
                return self.pf_maxima(nr, cur)

            def prep_fetch():
                self.fetch_and_prepare(rs, tokens, chosen)
                return npf

            npf = lax.cond(fits, prep_res, prep_fetch)
        elif self.compact_res:
            # Each retained block holds a key >= gate; compact candidates in
            # order so Stage 2 radix scans only ~k..2k surviving keys.
            rdx.clear(1 << BLOCK_RADIX_TOP_BITS)

            @plsc.parallel_loop(0, kc, carry=_i32(0), unroll=4)
            def compact_keys(i, offset):
                owner, ids = self.expand_ids(self.bids, self.fblk, i)
                valid = (owner >= 0) & (ids < tokens)
                val = plsc.load_gather(self.sbufs, [base + jnp.where(valid, ids, 0)])
                bits = _ordered_bits(val)
                match = valid & (bits >= gate)
                win = _ds(offset, self.lanes)
                plsc.store_compressed(self.keys.at[win], bits.view(_i32), mask=match)
                plsc.store_compressed(self.fetch.at[win], ids.view(_f32), mask=match)
                rdx.add(jnp.where(match, bits, jnp.uint32(ORDERED_NEG_INF)))
                return offset + plsc.all_reduce_population_count(match)[0]

            kc = pl.cdiv(compact_keys, self.lanes)

            @pl.when(compact_keys % self.lanes != 0)
            def _():
                start = (compact_keys // self.lanes) * self.lanes
                win = _ds(start, self.lanes)
                self.keys[win] = jnp.where(
                    start + rdx.lane_ids < compact_keys,
                    self.keys[win],
                    _i32(ORDERED_NEG_INF),
                )

        elif self.res:
            g = self.gather_from(self.sbufs, base, tokens)
            rdx.prepare(self.keys, kc, g, unroll=4)
        else:
            self.fetch_and_prepare(rs, tokens, chosen)

        # Acknowledge ring slot completion only after all score/maxima reads for
        # `row_id` have finished so TC can safely reuse the slot on wraparound.
        next_ack = self.send_ack(wave + 1, ack_in)
        if self.res and self.buffers == 1:
            need = (nr < self.rows) & (cur <= nr)
            cur = lax.cond(need, lambda _: self.read_ready(), lambda c: c, cur)
            npf = self.pf_row(nr, 0, cur)
        sel = rdx.threshold(self.keys, kc, self.k)
        self.wait_prev_out(row_id)
        if self.compact_res:
            emit_ids = lambda i: self.fetch[_ds(i * self.lanes, self.lanes)].view(_i32)  # noqa: E731
        else:
            emit_ids = lambda i: self.expand_ids(self.bids, self.fblk, i)[1]  # noqa: E731
        rdx.emit(
            self.keys,
            kc,
            self.k,
            sel,
            self.out,
            emit_ids,
            score_dst=self.out_scores if self.score_out_ref is not None else None,
        )
        _sc_push_acopy(self.out, self.out_ref.at[row_id], self.o_sem)
        if self.score_out_ref is not None:
            _sc_push_acopy(
                self.out_scores, self.score_out_ref.at[row_id], self.o_score_sem
            )
        return cur, npf, next_ack

    def step_row(self, state):
        row_id, wave, seen, pf, ack_in = state
        slot, rs = wave % self.buffers, self.rslot(row_id)
        tokens, nr = self.scalar(self.lims, row_id), row_id + self.stride
        long_args = (row_id, nr, wave, seen, pf, ack_in, slot, rs, tokens)
        if self.skip:
            short_args = (row_id, nr, wave, seen, ack_in, tokens)
            res = lax.cond(
                tokens <= self.k,
                lambda: self._emit_short(*short_args),
                lambda: self._select_long(*long_args),
            )
        else:
            res = self._select_long(*long_args)
        return nr, wave + 1, *res

    def run(self):
        _acopy(self.l_ref, self.lims, self.l_sem).wait()
        init = (self.first, _i32(0), _i32(0), jnp.bool_(False), jnp.bool_(False))
        _, _, _, _, ack_in = lax.while_loop(
            lambda s: s[0] < self.rows, self.step_row, init
        )
        last = self.first + ((self.rows - 1 - self.first) // self.stride) * self.stride

        @pl.when(self.first < self.rows)
        def _():
            _sc_push_dma(self.out, self.out_ref.at[last], self.o_sem).wait()
            if self.score_out_ref is not None:
                _sc_push_dma(
                    self.out_scores, self.score_out_ref.at[last], self.o_score_sem
                ).wait()

        if self.wrap:
            self.send_ack(_i32(_ACK_DONE_SENTINEL), ack_in, wait=True)


def _sc_scratch_layout(
    p: _Plan, k: int, publish: int
) -> tuple[bool, int, int, int, int, int, int]:
    """Return ``(cache, s_words, cap, fslots, fchunk, awords, total_words)``."""
    lanes, align, sp = p.sc_lanes, p.info.num_lanes, p.sp
    fold, fine = p.sel_block // p.max_block, sp.fblk != p.sel_block
    cache = fine or (p.given and fold == 1 and not publish)
    mchunk = _chunk_size(sp.bw)
    staged = fold * mchunk if fold > 1 else lanes
    s_words = sp.buffers * p.capacity if sp.resident else staged
    avail = p.sc_vmem_bytes // 4 - sp.fixed_words - align * lanes
    units = max(0, min(p.capacity // align, avail // (align + align // p.max_block)))
    cap = units * align if cache else 0
    fslots = _align(cap // p.max_block, align)
    awords = max(sp.bw + s_words + sp.fetched_words, cap + fslots) if cache else 0
    if fine and cap + fslots >= sp.bw + 2 * staged + sp.fetched_words:
        s_words = 2 * staged
    fchunk = max(align, min(staged, mchunk * (s_words // (2 * mchunk))))
    dyn_words = awords if cache else (s_words + sp.bw + sp.fetched_words)
    # fixed_words covers sc_bufs (including k, optional score_buf, and align) plus ack.
    total_words = sp.fixed_words + dyn_words
    return cache, s_words, cap, fslots, fchunk, awords, total_words


def _build_sc_kernel(
    p: _Plan,
    rows: int,
    k: int,
    publish: int,
    skip_short: bool,
    *,
    return_scores: bool = False,
) -> Callable[..., tuple[jax.Array, ...]]:
    align, sp = p.info.num_lanes, p.sp
    skip = skip_short and not return_scores and can_skip_short_rows(k, sp.fblk, publish)
    cache, s_words, cap, fslots, fchunk, awords, _ = _sc_scratch_layout(p, k, publish)

    lens = (BLOCK_RADIX_BUCKETS, sp.saved_hist_words, sp.blocks, sp.keys_words)
    out_score_len = k if return_scores else p.sc_lanes
    sc_bufs = (*map(_v, (*lens, k, out_score_len, sp.limit_words, align)),)
    if cache:
        sc_dyn: tuple[Any, ...] = (_v(awords, _f32),)
    else:
        sc_dyn = (_v(s_words, _f32), _v(sp.bw, _f32), _v(sp.fetched_words, _f32))
    sems = (_DMA((2,)), _DMA, _DMA, _DMA, _DMA, _DMA, _DMA((2,)), _DMA)
    scratch: dict[str, Any] = {"bufs": sc_bufs, "sems": sems, "dyn": sc_dyn}
    if p.wrap:
        scratch["ack"] = (_v(align), _DMA)
    sds = jax.ShapeDtypeStruct
    out_t: tuple[jax.ShapeDtypeStruct, ...] = (sds((rows, k), _i32),)
    if publish:
        out_t += (sds((rows, publish), _i32),)
    if return_scores:
        out_t += (sds((rows, k), _i32),)
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=p.sc_cores
    )
    m0 = (p, rows, k, publish, skip, return_scores, cache)
    meta = (*m0, s_words, cap, fslots, fchunk, mesh.num_subcores)

    def sc_body(s_ref, l_ref, *refs, bufs, sems, dyn, ack=None):
        _ScKernel(meta, s_ref, l_ref, refs, bufs, sems, dyn, ack).run()

    cp = pltpu.CompilerParams(has_side_effects=False, needs_layout_passes=False)
    return cast(
        Callable[..., tuple[jax.Array, ...]],
        pl.kernel(
            sc_body,
            out_t,
            mesh=mesh,
            scratch_types=scratch,
            compiler_params=cp,
            name="block_topk_fused",
        ),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Not jitted: an outer jit / shard_map preserves the shared scheduling-group
# metadata between the concurrent TensorCore and SparseCore kernels.
def fused_score_and_block_topk(
    q: jax.Array,
    kv_cache: jax.Array | tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    query_start_loc: jax.Array,
    *,
    layout: PackedFP8Layout | None = None,
    topk: int,
    width: int,
    query_size: int,
    maxima_block: int = 8,
    publish: int = 0,
    skip_short_rows: bool = False,
    ue8m0_scale: bool = False,
    return_scores: bool = False,
    issue_depth: int | None = None,
    scheduling_group_id: int | None = None,
) -> jax.Array | tuple[jax.Array, ...]:
    """Run persistent TensorCore scoring and SparseCore block top-k concurrently."""
    if q.ndim != 3 or q.shape[1:] != (32, 128):
        raise ValueError(f"Expected q shape [tokens, 32, 128], got {q.shape}")
    if q.dtype != jnp.float8_e4m3fn:
        raise ValueError(f"Expected FP8 E4M3 queries, got {q.dtype}")
    tokens = q.shape[0]
    if weights.shape != (tokens, 32):
        raise ValueError(f"Expected weights shape ({tokens}, 32), got {weights.shape}")
    if lengths.shape != (tokens,):
        raise ValueError(f"Expected lengths shape ({tokens},), got {lengths.shape}")
    if query_start_loc.shape != (page_table.shape[0] + 1,):
        raise ValueError(
            f"Expected query_start_loc shape ({page_table.shape[0] + 1},), "
            f"got {query_start_loc.shape}"
        )
    banks, resolved_layout = common._dense_cache(kv_cache, layout)
    p = _selection_and_ring_plan(
        tokens,
        width,
        topk,
        maxima_block,
        publish,
        query_size,
        resolved_layout,
        return_scores=return_scores,
    )
    if p is None:
        raise ValueError(
            "Unsupported fused_score_and_block_topk shapes: "
            f"tokens={tokens}, width={width}, topk={topk}, publish={publish}, "
            f"return_scores={return_scores}"
        )

    lanes, cap, wrap = p.info.num_lanes, p.capacity, p.wrap
    eff_skip = (
        skip_short_rows
        and not return_scores
        and can_skip_short_rows(topk, p.sp.fblk, publish)
    )
    bank_rows = common._bank_rows(banks, resolved_layout)
    row_shift = 4 if max(bank_rows) <= 1 << 27 else 2
    table, valid_pages = common._dense_page_table(
        page_table,
        resolved_layout,
        bank_rows[0],
        cap,
        p.key_tile,
        lanes,
        row_shift,
    )
    sc_lens = _pad_1d(jnp.clip(lengths.astype(_i32), 0, width), lanes)
    offsets = _pad_1d(
        jnp.minimum(query_start_loc.astype(_i32), tokens).at[-1].set(tokens),
        lanes,
        fill=tokens,
    )
    valid_pad = _pad_1d(valid_pages.astype(_i32), lanes)
    w_f32, w_rows = weights.astype(_f32), _align(tokens, p.info.num_sublanes)
    if w_rows > tokens:
        w_f32 = jnp.pad(w_f32, ((0, w_rows - tokens), (0, 0)))

    slens = (offsets.shape[0], sc_lens.shape[0], valid_pad.shape[0])
    s0 = (tokens, page_table.shape[0], len(banks), table.shape[-1])
    tc_call = _build_tc_kernel(
        p,
        resolved_layout,
        (*s0, q.dtype, row_shift, slens, w_rows),
        topk if eff_skip else 0,
        ue8m0_scale=ue8m0_scale,
        issue_depth=issue_depth,
    )
    sc_call = _build_sc_kernel(
        p, tokens, topk, publish, eff_skip, return_scores=return_scores
    )

    scores_ring = lax.empty((p.ring_rows, cap), _f32)
    mcols = 0
    if p.given:
        mcols = max(cap // maxima_block, (p.sel_block // maxima_block) * p.sp.bw)
    maxima_ring = lax.empty((p.ring_rows, mcols), _f32) if p.given else None
    sds = jax.ShapeDtypeStruct
    out_t: tuple[jax.ShapeDtypeStruct, ...] = (sds((tokens, topk), _i32),)
    if publish:
        out_t += (sds((tokens, publish), _i32),)
    if return_scores:
        out_t += (sds((tokens, topk), _i32),)

    gid = str(
        scheduling_group_id
        if scheduling_group_id is not None
        else reserve_scheduling_group_ids(1)
    )

    def launch(_):
        def pin(x):
            return pltpu.with_memory_space_constraint(x, pltpu.HBM)

        scores_h, lens_h = pin(scores_ring), pin(sc_lens)
        ready_h = pin(jnp.broadcast_to(_i32(0), (lanes,)))
        max_opt = (pin(maxima_ring),) if maxima_ring is not None else ()
        ack_opt = (pin(jnp.broadcast_to(_i32(0), (p.stride, lanes))),) if wrap else ()
        shared = (scores_h, *max_opt, ready_h, *ack_opt)
        tc_head = tuple(map(pin, (q, w_f32, *banks, table, offsets)))
        # Share one program-unique scheduling group so XLA co-schedules the
        # persistent TC producer and SC consumer concurrently on the same ring.
        with set_xla_metadata(_scheduling_group_id=gid):
            sc_out = sc_call(scores_h, lens_h, *max_opt, ready_h, *ack_opt)
            (tc_dummy,) = tc_call(*tc_head, lens_h, pin(valid_pad), *shared)
        # Bind tc_dummy[0] (always 0) into every output so XLA cannot DCE the
        # pure tc_call even if a caller discards one of the outputs.
        anchored = tuple(out.at[0, 0].add(tc_dummy[0]) for out in sc_out)
        return False, anchored

    # Run inside a single-iteration while_loop so XLA keeps per-call ready_h /
    # ack_h zero-initialization isolated across back-to-back calls and lax.scan
    # iterations and reuses the ring scratch instead of doubling temp HBM.
    init_out = tuple(lax.empty(s.shape, s.dtype) for s in out_t)
    _, sc_out = lax.while_loop(lambda s: s[0], launch, (jnp.bool_(True), init_out))
    return sc_out if len(sc_out) > 1 else sc_out[0]
