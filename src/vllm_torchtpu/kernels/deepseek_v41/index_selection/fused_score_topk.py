# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused persistent TensorCore + SparseCore FP8 dense indexer on TPU v7x.

Runs a single persistent TensorCore FP8 paged MQA scorer concurrently with a
persistent SparseCore block top-k & candidate publisher over a bounded shared
HBM ring (`<= 512 MiB`), eliminating multi-wave host/XLA dispatch overhead while
preserving bit-exact selection and candidate publication parity.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from jax.experimental.xla_metadata import set_xla_metadata

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    config as streamindex_config,
)

from .fp8 import common, dense_logits_v2, tuned
from .fp8.cache import PAGE_RECORDS, PAGE_ROWS, PackedFP8Layout
from .fp8.common import _dma_rows
from .fp8.tuned import PACKED_FP8_MQA_CONFIG
from .publication import BLOCK_RADIX_BUCKETS, Radix

# Same 512 MiB cap as selection._INDEX_UNTILED_SCORE_ELEMENTS.
_FUSED_SCORE_ELEMENTS = 1 << 27
# Sentinel written to ack[subcore] once a subcore has finished all its rows.
_ACK_DONE_SENTINEL = 0x3FFFFFFF
# Read-first exponential backoff (1 -> 16 us) on TC/SC polling misses so 32 SC
# subcores stay instant on 16K without saturating HBM3e on 1M contexts.
_POLL_DELAY_NS = 1000
_POLL_MAX_REPS = 16


def _pad_1d(x: jax.Array, align: int, fill: int = 0) -> jax.Array:
    n = x.shape[0]
    padded = pl.cdiv(max(n, 1), align) * align
    return x if padded == n else jnp.pad(x, (0, padded - n), constant_values=fill)


def _default_blocks(k: int, lanes: int) -> int:
    return pl.cdiv(k + 1, lanes) * lanes


def _length_words(rows: int) -> int:
    lanes = pltpu.get_tpu_info().num_lanes
    return pl.cdiv(rows, lanes) * lanes


def _chunk_size(width: int) -> int:
    return math.gcd(width, 8192)


def _fetch_batch_keys(
    candidates: int, fetch_block: int, alignment: int, lanes: int
) -> int:
    unit = math.lcm(alignment, lanes * fetch_block)
    target = max(unit, 2048 // unit * unit)
    return min(pl.cdiv(candidates, unit) * unit, target)


def _sc_selection_plan(
    rows: int,
    width: int,
    k: int,
    block_size: int,
    maxima_block: int | None,
    publish_fine: int,
    *,
    publish: int = 0,
    use_ring_wrap: bool = False,
):
    """Plan SparseCore VMEM layout for resident, given-maxima, or folded selection."""
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    alignment = info.num_lanes
    if (
        sc is None
        or rows < 1
        or block_size < 1
        or sc.num_lanes % block_size
        or width % alignment
        or k % alignment
        or not 0 < k < width
        or publish % sc.num_lanes
        or publish_fine % sc.num_lanes
    ):
        return None
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    fetch_limit = _default_blocks(k, sc.num_lanes)
    blocks, fetch_block = fetch_limit, block_size
    chunk = _chunk_size(width)
    if maxima_block is not None:
        fold = block_size // maxima_block
        if block_size % maxima_block or fold & (fold - 1):
            return None
        if fold > 1:
            if fold * _chunk_size(block_width) > 2 * chunk:
                return None
            if publish_fine:
                if fold > maxima_block:
                    return None
                blocks, fetch_block = max(publish_fine, fetch_limit), maxima_block
    if blocks * fetch_block >= width:
        return None
    candidates = fetch_limit * fetch_block
    fine = fetch_block != block_size
    batch_keys = _fetch_batch_keys(candidates, fetch_block, alignment, sc.num_lanes)
    fetched = max(2 * batch_keys, blocks * (block_size // fetch_block) if fine else 0)
    saved_hist = BLOCK_RADIX_BUCKETS if publish else sc.num_lanes
    keys_words = max(
        blocks,
        candidates,
        pl.cdiv(blocks, alignment) * alignment + publish
        if (fine and publish and publish < fetch_limit)
        else publish,
    )
    ctrl_words = 2 * alignment if use_ring_wrap else alignment
    fixed_words = (
        BLOCK_RADIX_BUCKETS
        + saved_hist
        + blocks
        + keys_words
        + k
        + _length_words(rows)
        + ctrl_words
    )
    for resident in (True, False) if maxima_block is None else (False,):
        if not resident and chunk % (sc.num_lanes * block_size):
            continue
        for buffers in (2, 1):
            score_words = (
                buffers * width + sc.num_lanes if resident else 2 * chunk + fetched
            )
            words = fixed_words + buffers * block_width + score_words
            if 4 * words <= sc.vmem_capacity_bytes:
                return block_width, blocks, fetch_limit, fetch_block, resident, buffers
    return None


def _ring_geometry(
    tokens: int, capacity: int, sc_num_cores: int, sc_num_subcores: int
) -> tuple[int, int, bool]:
    """Return ``(stride, ring_rows, use_ring_wrap)`` bounded by 512 MiB."""
    stride = sc_num_cores * sc_num_subcores
    if tokens * capacity <= _FUSED_SCORE_ELEMENTS:
        return stride, tokens, False
    max_rows = (_FUSED_SCORE_ELEMENTS // capacity) // stride * stride
    if max_rows < 2 * stride:
        return 0, 0, False
    return stride, min(max_rows, 4 * stride), True


def _selection_and_ring_plan(
    tokens: int,
    width: int,
    topk: int,
    maxima_block: int,
    publish: int,
    query_size: int,
    layout: PackedFP8Layout,
):
    """Validate fused TC+SC support and compute shared ring & kernel geometry."""
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if (
        info.generation != 7
        or sc is None
        or tokens < 1
        or width < 1
        or layout.page_size % PAGE_RECORDS
        or maxima_block < 1
        or maxima_block & (maxima_block - 1)
        or PAGE_RECORDS % maxima_block
    ):
        return None

    # Validate dense scorer geometry (matching fp8/dense_logits_v2.py).
    tile = tuned.paged_mqa_query_tile(query_size, 32)
    if tile > 1 and tile % 2:
        tile += 1
    key_tile = tuned.paged_mqa_key_tile(
        width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    slots = info.mxu_column_size // 32
    inner = max(0, 2 * tile - slots)
    packed_shape = (info.generation, info.mxu_column_size, info.num_sublanes) == (
        7,
        256,
        8,
    )
    group = dense_logits_v2._GROUP
    aligned = key_tile % (group * info.mxu_column_size) == 0
    plan = []
    if packed_shape and aligned and (tile == 1 or tile % 2 == 0) and 2 * inner <= slots:
        plan = [
            (p, tile, slice(inner, tile))
            for p in zip(dense_logits_v2._OUTER, dense_logits_v2._INNER)
        ]
        if inner:
            plan.append((dense_logits_v2._INNER, inner, slice(0, inner)))
    direct = packed_shape and aligned and not plan and tile == slots
    if not (plan or direct):
        return None

    capacity = pl.cdiv(width, key_tile) * key_tile
    stride, ring_rows, use_ring_wrap = _ring_geometry(
        tokens, capacity, sc.num_cores, sc.num_subcores
    )
    if ring_rows == 0:
        return None

    # Prefer resident scoring in SparseCore VMEM; otherwise have TC emit block maxima.
    res_plan = _sc_selection_plan(
        tokens,
        capacity,
        topk,
        maxima_block,
        None,
        0,
        publish=publish,
        use_ring_wrap=use_ring_wrap,
    )
    resident = res_plan is not None and res_plan[-2]
    sc_plan, selection_block = (res_plan, maxima_block) if resident else (None, None)
    if not resident:
        for size in (maxima_block, 2 * maxima_block):
            cand = _sc_selection_plan(
                tokens,
                capacity,
                topk,
                size,
                maxima_block,
                publish,
                publish=publish,
                use_ring_wrap=use_ring_wrap,
            )
            if cand is not None:
                selection_block, sc_plan = size, cand
                break
    if selection_block is None or sc_plan is None:
        return None

    given = not resident
    if given and key_tile % (maxima_block * info.num_lanes) != 0:
        return None

    return dict(
        info=info,
        sc=sc,
        tile=tile,
        key_tile=key_tile,
        plan=plan,
        capacity=capacity,
        sc_num_cores=sc.num_cores,
        stride=stride,
        ring_rows=ring_rows,
        use_ring_wrap=use_ring_wrap,
        resident=resident,
        given=given,
        selection_block=selection_block,
        maxima_block=maxima_block,
        sc_plan=sc_plan,
    )


def is_supported(
    tokens: int,
    width: int,
    topk: int,
    maxima_block: int,
    publish: int,
    query_size: int,
    layout: PackedFP8Layout,
) -> bool:
    """Return True when fused persistent TC+SC scoring and block top-k is supported."""
    return (
        _selection_and_ring_plan(
            tokens, width, topk, maxima_block, publish, query_size, layout
        )
        is not None
    )


# ---------------------------------------------------------------------------
# Block-maxima XLU reductions (DeepSeek-V4.1 fused TC scorer)
# ---------------------------------------------------------------------------


def _gather_lanes(values, indices):
    """Gather along axis 1 of a 2D [rows, lanes] vector, including rows == 1."""
    return lax.gather(
        values,
        indices[..., None],
        dimension_numbers=lax.GatherDimensionNumbers(
            offset_dims=(),
            collapsed_slice_dims=(1,),
            start_index_map=(1,),
            operand_batching_dims=(0,),
            start_indices_batching_dims=(0,),
        ),
        slice_sizes=(1, 1),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _merge_pair(a, b, lanes, half):
    even = (lanes & half) == 0
    other = _gather_lanes(jnp.where(even, b, a), lanes ^ half)
    return jnp.maximum(jnp.where(even, a, b), other)


def _store_maxima(k, slot, page, step):
    """Reduce score pages in pairs, encoding the source page in the low lane bits."""
    block = k.block
    lanes = jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS))

    def merge(p, size):
        if size == 1:
            return k.scores[slot, :, pl.ds(p * PAGE_RECORDS, PAGE_RECORDS)]
        half = size // 2
        return _merge_pair(merge(p, half), merge(p + half, half), lanes, half)

    values = merge(page, step)
    for bit in range(step.bit_length() - 1, block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    count = PAGE_RECORDS // block
    ends = lanes % count * block + block - step + lanes // count % step
    window = pl.ds(page // block * PAGE_RECORDS, PAGE_RECORDS)
    mask = lanes // (step * count) == page % block // step
    pltpu.store(k.maxima.at[slot, :, window], _gather_lanes(values, ends), mask=mask)


def _stage_merge_pairs(pairs, even, idx):
    stays = [jnp.where(even, a, b) for a, b in pairs]
    perms = [_gather_lanes(jnp.where(even, b, a), idx) for a, b in pairs]
    return [jnp.maximum(s, p) for s, p in zip(stays, perms, strict=True)]


def _reduce_maxima_block8(parts, lanes):
    """Reduce 8 score pages (1024 keys) in stage-batched 4->2->2 XLU order."""
    even1, idx1 = (lanes & 1) == 0, lanes ^ 1
    even2, idx2 = (lanes & 2) == 0, lanes ^ 2
    even4 = (lanes & 4) == 0
    count = PAGE_RECORDS // 8
    idx_x = (lanes % count) * 8 + (lanes // count)
    r1 = _stage_merge_pairs(
        [(parts[p], parts[p + 1]) for p in range(0, 8, 2)], even1, idx1
    )
    r2 = _stage_merge_pairs([(r1[0], r1[1]), (r1[2], r1[3])], even2, idx2)
    x, y = jnp.where(even4, r2[0], r2[1]), jnp.where(even4, r2[1], r2[0])
    return jnp.maximum(_gather_lanes(x, idx_x), _gather_lanes(y, idx_x ^ 4))


def _store_maxima_block8(k, slot, page):
    lanes = jnp.broadcast_to(jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS))
    parts = tuple(
        k.scores[slot, :, pl.ds((page + i) * PAGE_RECORDS, PAGE_RECORDS)]
        for i in range(8)
    )
    k.maxima[slot, :, pl.ds(page // 8 * PAGE_RECORDS, PAGE_RECORDS)] = (
        _reduce_maxima_block8(parts, lanes)
    )


# ---------------------------------------------------------------------------
# TensorCore persistent scorer (subclasses fp8/dense_logits_v2.py)
# ---------------------------------------------------------------------------


class _FusedDenseKernel(dense_logits_v2._DenseKernel):
    """Persistent packed FP8 scorer writing into a shared HBM ring for SparseCore."""

    def __init__(
        self,
        smem,
        inputs,
        refs,
        config,
        info,
        layout,
        block,
        plan,
        row_shift,
        *,
        tokens,
        num_reqs,
        ring_rows,
        stride,
        use_ring_wrap,
        ready_hbm,
        ready_smem,
        ready_sem,
        ack_hbm=None,
        ack_vmem=None,
        ack_sem=None,
        skip_short_threshold=0,
    ):
        super().__init__(
            smem,
            inputs,
            refs,
            config,
            info,
            layout,
            (plan, True),
            row_shift,
            block=block,
        )
        self.num_reqs = num_reqs
        self.ring_rows = ring_rows
        self.stride = stride
        self.ring_waves = ring_rows // stride
        self.use_ring_wrap = use_ring_wrap
        self.ready_hbm, self.ready_smem, self.ready_sem = (
            ready_hbm,
            ready_smem,
            ready_sem,
        )
        self.ack_hbm, self.ack_vmem, self.ack_sem = ack_hbm, ack_vmem, ack_sem
        self.skip_short_threshold = skip_short_threshold
        self.begin = jnp.int32(0)
        self.end = jnp.int32(tokens)
        self.query_bounds = smem[0], self.q_tile, self.end
        if block and len(self.transfers) == 1:
            self.transfers.append((self.maxima, self.maxima_out, self.maxima_sem))

    def output_width(self, buf, fragments):
        keys = fragments * self.mxu_size
        if buf is self.scores:
            return keys
        return pl.cdiv(keys, self.block * self.lanes) * self.lanes

    def row_length(self, row):
        raw = self.lengths[row]
        if self.skip_short_threshold > 0:
            return jnp.where(raw <= self.skip_short_threshold, 0, raw)
        return raw

    def next_query(self, query):
        offsets, tile_size, end = self.query_bounds
        start = query.start + query.count
        request = lax.while_loop(
            lambda r: (r < self.num_reqs - 1) & (start >= offsets[r + 1]),
            lambda r: r + 1,
            query.page_row,
        )
        return common.QueryTile(
            start,
            jnp.minimum(tile_size, jnp.minimum(offsets[request + 1], end) - start),
            request,
        )

    def drain_q_slot(self, q_slot):
        for s in (2 * q_slot, 2 * q_slot + 1):
            self.wait_slot(s, self.counts[s])
            self.counts[s] = jnp.int32(0)

    def publish_ready(self, ready_count, ready_inflight, *, wait=False):
        copy = pltpu.make_async_copy(self.ready_smem, self.ready_hbm, self.ready_sem)
        pl.when(ready_inflight)(copy.wait)
        self.ready_smem[0] = ready_count
        copy.start()
        if wait:
            copy.wait()
            return jnp.bool_(False)
        return jnp.bool_(True)

    def wait_ring_space(self, query, prev_q_slot, ready_inflight, min_ack_wave):
        """When ring wraps, wait until SparseCore frees slots overwritten by `query`."""
        if not self.use_ring_wrap:
            return ready_inflight, min_ack_wave
        assert (
            self.ack_hbm is not None
            and self.ack_vmem is not None
            and self.ack_sem is not None
        )
        need_wave = ((query.start + query.count - 1) // self.stride) - self.ring_waves
        need_wave = need_wave + 1
        must_wait = (query.count > 0) & (need_wave > min_ack_wave)

        def do_wait(state):
            inflight, _ = state

            def read_ack():
                pltpu.async_copy(self.ack_hbm, self.ack_vmem, self.ack_sem).wait()
                return jnp.min(self.ack_vmem[:, 0])

            first_ack = read_ack()

            def drain_and_poll(cur_inflight):
                # Flush prior rows and publish ready before blocking so SC cannot stall.
                self.drain_q_slot(prev_q_slot)
                cur_inflight = self.publish_ready(query.start, cur_inflight, wait=True)

                def poll_exp(loop_state):
                    _, reps = loop_state
                    pl.loop(0, reps)(lambda _: pl.delay(_POLL_DELAY_NS))
                    return read_ack(), jnp.minimum(reps * 2, _POLL_MAX_REPS)

                acked, _ = lax.while_loop(
                    lambda s: s[0] < need_wave, poll_exp, (read_ack(), jnp.int32(1))
                )
                return cur_inflight, acked

            return lax.cond(
                first_ack >= need_wave,
                lambda cur: (cur, first_ack),
                drain_and_poll,
                inflight,
            )

        return lax.cond(
            must_wait, do_wait, lambda state: state, (ready_inflight, min_ack_wave)
        )

    def run(self):
        zero = jnp.int32(0)
        query = self.next_query(common.QueryTile(self.begin, zero, zero))
        following = self.next_query(query)
        groups = (query, following, self.next_query(following))
        for slot in range(self.counts.shape[0]):
            self.counts[slot] = zero
        if self.sanitize_buf is not None:
            self.sanitize_buf[0] = jnp.zeros(
                self.sanitize_buf.shape[1:], self.sanitize_buf.dtype
            )
        if self.tiles == 1:
            self.resident = dense_logits_v2._detect_resident(
                self.query_bounds[0],
                self.lengths,
                self.begin,
                self.end,
                self.q_tile,
                num_reqs=self.num_reqs,
                min_active_len=self.skip_short_threshold,
            )
        self.copy_queries(query, 0)
        state = (
            *groups,
            tuple(map(self.limit, groups)),
            zero,
            zero,
            zero,
            jnp.bool_(False),
            zero,
        )
        final_state = lax.while_loop(
            lambda s: s[0].start < self.end,
            lambda s: _FusedQueryBlock(self, s[:-2]).run_fused(s[-2], s[-1]),
            state,
        )
        pl.loop(0, 4)(lambda slot: self.wait_slot(slot, self.counts[slot]))
        self.publish_ready(self.end, final_state[-2], wait=True)


class _FusedQueryBlock(dense_logits_v2._QueryBlock):
    """Add block-maxima emission, modulo ring publish, and ready/ack handshakes."""

    def _recompute_maxima_group(self, slot, first_part):
        k = cast(_FusedDenseKernel, self.k)
        if k.block == 8 and k.group_parts == 8:
            _store_maxima_block8(k, slot, first_part)
        else:
            step = min(k.block, k.group_parts, 4)
            for i in range(0, k.group_parts, step):
                _store_maxima(k, slot, first_part + i, step)

    def _on_store_complete(self, slot, first):
        k = cast(_FusedDenseKernel, self.k)
        first_part = (
            self.column // PAGE_RECORDS + first // k.group_parts * k.group_parts
        )
        self._recompute_maxima_group(slot, first_part)

    def _on_mask_invalid_page(self, output, base):
        k = cast(_FusedDenseKernel, self.k)
        if k.block:
            first_grp = (base // k.group_parts) * k.group_parts
            for off in range(0, max(k.parts, k.group_parts), k.group_parts):
                self._recompute_maxima_group(output, first_grp + off)

    def _on_mask_tail_group(self, output, g, base, masked):
        k = cast(_FusedDenseKernel, self.k)
        if k.block:
            if k.block == 8 and k.group_parts == 8:
                lanes = jnp.broadcast_to(
                    jnp.arange(PAGE_RECORDS), (k.q_tile, PAGE_RECORDS)
                )
                k.maxima[output, :, pl.ds(g * PAGE_RECORDS, PAGE_RECORDS)] = (
                    _reduce_maxima_block8(masked, lanes)
                )
            else:
                self._recompute_maxima_group(output, base)

    def publish(self, tile, _=None, *, padding=False, fragments=None):
        del padding
        k = cast(_FusedDenseKernel, self.k)
        slot = self.output_slot(tile)
        if fragments is not None:
            k.counts[4 + slot] = fragments
        start_row, count = self.groups[0].start, self.groups[0].count
        if not k.use_ring_wrap:
            super().publish(tile, fragments=fragments)
            return
        slot_start = start_row % k.ring_rows
        contiguous = slot_start + count <= k.ring_rows
        for buf, out, writes in k.transfers:
            sem = writes.at[slot]
            size = k.output_width(buf, fragments) if fragments is not None else None
            src = buf.at[slot]
            dst = out.at[:, pl.ds(tile * src.shape[-1], src.shape[-1])]
            cols = slice(None) if size is None else pl.ds(0, size)

            def copy_contiguous(src=src, dst=dst, sem=sem, size=size):
                _dma_rows(
                    src,
                    dst,
                    sem,
                    count,
                    dst_start=slot_start,
                    size=size,
                    block_rows=k.sublanes,
                )

            def copy_wrapped(src=src, dst=dst, sem=sem, cols=cols):
                for local in range(k.q_tile):

                    @pl.when(local < count)
                    def copy_one(local=local):
                        dst_row = (start_row + local) % k.ring_rows
                        pltpu.make_async_copy(
                            src.at[pl.ds(local, 1), cols],
                            dst.at[pl.ds(dst_row, 1), cols],
                            sem,
                        ).start()

            lax.cond(contiguous, copy_contiguous, copy_wrapped)

    def run_fused(self, ready_inflight, min_ack_wave):
        k = cast(_FusedDenseKernel, self.k)
        prev_q_slot = 1 - self.q_slot
        ready_inflight, min_ack_wave = k.wait_ring_space(
            self.groups[0], prev_q_slot, ready_inflight, min_ack_wave
        )
        next_base_state = super().run()

        def publish_prev(inflight):
            k.drain_q_slot(prev_q_slot)
            return k.publish_ready(self.groups[0].start, inflight, wait=False)

        ready_inflight = lax.cond(
            self.step > 0, publish_prev, lambda inflight: inflight, ready_inflight
        )
        return *next_base_state, ready_inflight, min_ack_wave


def _build_tc_kernel(
    *,
    plan_info: dict,
    layout: PackedFP8Layout,
    tokens: int,
    num_reqs: int,
    num_banks: int,
    table_shape: tuple[int, ...],
    q_dtype,
    row_shift: int,
    offsets_padded_len: int,
    lengths_padded_len: int,
    valid_pages_padded_len: int,
    weights_padded_rows: int,
    skip_short_threshold: int = 0,
):
    info: pltpu.TpuInfo = plan_info["info"]
    tile: int = plan_info["tile"]
    key_tile: int = plan_info["key_tile"]
    plan = plan_info["plan"]
    given: bool = plan_info["given"]
    block: int = plan_info["maxima_block"] if given else 0
    ring_rows: int = plan_info["ring_rows"]
    stride: int = plan_info["stride"]
    use_ring_wrap: bool = plan_info["use_ring_wrap"]

    lanes = info.num_lanes
    config = PACKED_FP8_MQA_CONFIG
    # Keep PACKED_FP8_MQA_CONFIG.issue_depth (10) rather than reading env vars here.
    tiling = replace(config, key_tile=key_tile, query_tile=tile)
    tile_pages = key_tile // layout.page_size
    page_count = table_shape[-1]
    maxima_tile = pl.cdiv(key_tile, block * lanes) * lanes if block else 0

    dense_bufs = [
        pltpu.VMEM((2 * tile, 32, 128), q_dtype),
        pltpu.VMEM((config.key_buffers, tile_pages * layout.page_rows, 128), jnp.int32),
        pltpu.VMEM((4, tile, key_tile), jnp.float32),
        pltpu.SMEM((8,), jnp.int32),
        pltpu.SMEM((4 * page_count,), jnp.int32),
    ]
    dense_sems = [(config.key_buffers,), (4,), (2,), (4,)]
    if block:
        dense_bufs.append(pltpu.VMEM((4, tile, maxima_tile), jnp.float32))
        dense_sems.append((4,))
    if plan:
        key_rows = (PAGE_ROWS - 1) * (layout.page_size // PAGE_RECORDS)
        dense_bufs.append(pltpu.VMEM((2, key_rows, 128), jnp.int32))
        dense_sems.append((1,))

    scratch_types = {
        "dense_bufs": tuple(dense_bufs),
        "dense_sems": tuple(map(pltpu.SemaphoreType.DMA, dense_sems)),
        "weights_vmem": pltpu.VMEM((weights_padded_rows, 32), jnp.float32),
        "offsets_smem": pltpu.SMEM((offsets_padded_len,), jnp.int32),
        "lengths_smem": pltpu.SMEM((lengths_padded_len,), jnp.int32),
        "valid_pages_smem": pltpu.SMEM((valid_pages_padded_len,), jnp.int32),
        "ready_smem": pltpu.SMEM((lanes,), jnp.int32),
        "init_sem": pltpu.SemaphoreType.DMA,
        "ready_sem": pltpu.SemaphoreType.DMA,
    }
    if use_ring_wrap:
        scratch_types["ack_vmem"] = pltpu.VMEM((stride, lanes), jnp.int32)
        scratch_types["ack_sem"] = pltpu.SemaphoreType.DMA

    def tc_body(
        q_ref,
        weights_hbm_ref,
        *rest,
        dense_bufs,
        dense_sems,
        weights_vmem,
        offsets_smem,
        lengths_smem,
        valid_pages_smem,
        ready_smem,
        init_sem,
        ready_sem,
        ack_vmem=None,
        ack_sem=None,
    ):
        idx = 0
        banks = rest[idx : idx + num_banks]
        idx += num_banks
        table_ref, offsets_hbm, lengths_hbm, valid_hbm, scores_ring = rest[
            idx : idx + 5
        ]
        idx += 5
        maxima_ring = rest[idx] if block else None
        if block:
            idx += 1
        ready_hbm = rest[idx]
        idx += 1
        ack_hbm = rest[idx] if use_ring_wrap else None
        if use_ring_wrap:
            idx += 1
        dummy_out = rest[idx]

        inits = [
            pltpu.make_async_copy(offsets_hbm, offsets_smem, init_sem),
            pltpu.make_async_copy(lengths_hbm, lengths_smem, init_sem),
            pltpu.make_async_copy(valid_hbm, valid_pages_smem, init_sem),
            pltpu.make_async_copy(weights_hbm_ref, weights_vmem, init_sem),
        ]
        for c in inits:
            c.start()
        for c in inits:
            c.wait()

        smem = (offsets_smem, lengths_smem, jnp.int32(0), valid_pages_smem)
        refs = (
            (scores_ring, maxima_ring, (dense_bufs, dense_sems))
            if block
            else (scores_ring, (dense_bufs, dense_sems))
        )
        _FusedDenseKernel(
            smem,
            (q_ref, weights_vmem, banks, table_ref),
            refs,
            tiling,
            info,
            layout,
            block,
            plan,
            row_shift,
            tokens=tokens,
            num_reqs=num_reqs,
            ring_rows=ring_rows,
            stride=stride,
            use_ring_wrap=use_ring_wrap,
            ready_hbm=ready_hbm,
            ready_smem=ready_smem,
            ready_sem=ready_sem,
            ack_hbm=ack_hbm,
            ack_vmem=ack_vmem,
            ack_sem=ack_sem,
            skip_short_threshold=skip_short_threshold,
        ).run()
        # Emit a deterministic zero into dummy_out so fused_score_and_block_topk
        # can keep tc_call live via a lossless data dependency instead of
        # has_side_effects=True (XLA's SPMD partitioner rejects unsharded
        # side-effecting custom-calls in 1-device-exported StableHLO).
        ready_smem[0] = jnp.int32(0)
        pltpu.async_copy(ready_smem, dummy_out, ready_sem).wait()

    return pl.kernel(
        tc_body,
        out_type=(jax.ShapeDtypeStruct((lanes,), jnp.int32),),
        mesh=pltpu.create_tensorcore_mesh("tc"),
        scratch_types=scratch_types,
        compiler_params=pltpu.CompilerParams(
            has_side_effects=False,
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        name="fp8_paged_mqa_logits_dense_v2_fused",
    )


# ---------------------------------------------------------------------------
# SparseCore persistent block top-k & candidate publication consumer
# ---------------------------------------------------------------------------


def _build_sc_kernel(
    *,
    plan_info: dict,
    rows: int,
    k: int,
    publish: int,
    skip_short_rows: bool,
):
    info: pltpu.TpuInfo = plan_info["info"]
    sc = plan_info["sc"]
    lanes = sc.num_lanes
    alignment = info.num_lanes
    width: int = plan_info["capacity"]
    given: bool = plan_info["given"]
    block_size: int = plan_info["selection_block"]
    maxima_block: int = plan_info["maxima_block"]
    block_width, blocks, fetch_limit, fetch_block, resident, buffers = plan_info[
        "sc_plan"
    ]
    stride: int = plan_info["stride"]
    ring_rows: int = plan_info["ring_rows"]
    use_ring_wrap: bool = plan_info["use_ring_wrap"]

    fold = block_size // maxima_block
    fine = fetch_block != block_size
    skip_short = skip_short_rows and (not publish or pl.cdiv(k, fetch_block) <= publish)
    cache_live_scores = fine or (given and fold == 1 and not publish)
    candidates = fetch_limit * fetch_block

    limit_words = _length_words(rows)
    maxima_chunk = _chunk_size(block_width)
    staged = fold * maxima_chunk if fold > 1 else lanes
    score_words = buffers * width if resident else staged
    batch_keys = _fetch_batch_keys(candidates, fetch_block, alignment, lanes)
    batch_blocks = batch_keys // fetch_block
    fetched_words = (
        lanes if resident else max(2 * batch_keys, blocks * fold if fine else 0)
    )
    saved_hist_words = BLOCK_RADIX_BUCKETS if publish else lanes
    keys_words = max(
        candidates,
        pl.cdiv(blocks, alignment) * alignment + publish
        if (fine and publish and publish < fetch_limit)
        else publish,
    )
    fixed = (
        BLOCK_RADIX_BUCKETS
        + saved_hist_words
        + blocks
        + keys_words
        + k
        + limit_words
        + (2 * alignment if use_ring_wrap else alignment)
    )
    available = sc.vmem_capacity_bytes // 4 - fixed - alignment * lanes
    units = min(
        width // alignment, available // (alignment + alignment // maxima_block)
    )
    capacity = units * alignment if cache_live_scores else 0
    fine_slots = pl.cdiv(capacity // maxima_block, alignment) * alignment
    arena_words = (
        max(block_width + score_words + fetched_words, capacity + fine_slots)
        if cache_live_scores
        else 0
    )
    if fine and capacity + fine_slots >= block_width + 2 * staged + fetched_words:
        score_words = 2 * staged
    fold_chunk = max(
        alignment, min(staged, maxima_chunk * (score_words // (2 * maxima_chunk)))
    )

    scratch_types: dict = {
        "histogram": pltpu.VMEM((BLOCK_RADIX_BUCKETS,), jnp.int32),
        "saved_hist": pltpu.VMEM((saved_hist_words,), jnp.int32),
        "block_ids": pltpu.VMEM((blocks,), jnp.int32),
        "keys": pltpu.VMEM((keys_words,), jnp.int32),
        "output": pltpu.VMEM((k,), jnp.int32),
        "limits": pltpu.VMEM((limit_words,), jnp.int32),
        "ready_vmem": pltpu.VMEM((alignment,), jnp.int32),
        "score_sems": pltpu.SemaphoreType.DMA((2,)),
        "maxima_sem": pltpu.SemaphoreType.DMA,
        "output_sem": pltpu.SemaphoreType.DMA,
        "length_sem": pltpu.SemaphoreType.DMA,
        "publish_sem": pltpu.SemaphoreType.DMA,
        "fetch_sems": pltpu.SemaphoreType.DMA((2,)),
        "ready_sem": pltpu.SemaphoreType.DMA,
    }
    if cache_live_scores:
        scratch_types["arena"] = pltpu.VMEM((arena_words,), jnp.float32)
    else:
        scratch_types["score_buffers"] = pltpu.VMEM((score_words,), jnp.float32)
        scratch_types["maxima"] = pltpu.VMEM((block_width,), jnp.float32)
        scratch_types["fetched"] = pltpu.VMEM((fetched_words,), jnp.float32)
    if use_ring_wrap:
        scratch_types["ack_vmem"] = pltpu.VMEM((alignment,), jnp.int32)
        scratch_types["ack_sem"] = pltpu.SemaphoreType.DMA

    out_types = [jax.ShapeDtypeStruct((rows, k), jnp.int32)]
    if publish:
        out_types.append(jax.ShapeDtypeStruct((rows, publish), jnp.int32))
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=plan_info["sc_num_cores"],
    )

    def sc_body(
        score_ref,
        length_ref,
        *refs,
        histogram,
        saved_hist,
        block_ids,
        keys,
        output,
        limits,
        ready_vmem,
        score_sems,
        maxima_sem,
        output_sem,
        length_sem,
        publish_sem,
        fetch_sems,
        ready_sem,
        arena=None,
        score_buffers=None,
        maxima=None,
        fetched=None,
        ack_vmem=None,
        ack_sem=None,
    ):
        idx = 0
        maxima_ref = refs[idx] if given else None
        idx += int(given)
        ready_ref = refs[idx]
        idx += 1
        ack_ref = refs[idx] if use_ring_wrap else None
        idx += int(use_ring_wrap)
        out_ref, publish_refs = refs[idx], refs[idx + 1 :]

        if cache_live_scores:
            assert arena is not None
            maxima = arena.at[pl.ds(0, block_width)]
            score_buffers = arena.at[pl.ds(block_width, score_words)]
            fetched = arena.at[pl.ds(block_width + score_words, fetched_words)]
        assert maxima is not None and score_buffers is not None and fetched is not None

        radix = Radix(histogram, lanes)
        first = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index(
            "subcore"
        )
        span = lanes * block_size
        prefetch_maxima = given and fold == 1
        wait_step = alignment // math.gcd(alignment, fetch_block)
        wait_words_unit = wait_step * fetch_block

        def ring_slot(row_id):
            return row_id % ring_rows if use_ring_wrap else row_id

        def block_max(window, size):
            offsets = radix.lane_ids * size
            vals = plsc.load_gather(window, [offsets])
            for j in range(1, size):
                vals = jnp.maximum(vals, plsc.load_gather(window, [offsets + j]))
            return vals

        def scalar(ref, index):
            return plsc.load_gather(ref, [jnp.full(lanes, index, jnp.int32)])[0]

        def read_ready():
            pltpu.async_copy(ready_ref, ready_vmem, ready_sem).wait()
            return ready_vmem[pl.ds(0, lanes)][0]

        def wait_row_ready(target_row, seen_ready, row_tokens):
            def do_poll(_):
                init_reps = jnp.clip(row_tokens >> 16, 1, _POLL_MAX_REPS)

                def poll_exp(loop_state):
                    _, reps = loop_state
                    pl.loop(0, reps)(lambda _: pl.delay(_POLL_DELAY_NS))
                    return read_ready(), jnp.minimum(reps * 2, _POLL_MAX_REPS)

                val, _ = lax.while_loop(
                    lambda s: s[0] <= target_row, poll_exp, (read_ready(), init_reps)
                )
                return val

            return lax.cond(
                seen_ready > target_row, lambda cur: cur, do_poll, seen_ready
            )

        def refresh_ready(next_row, seen_ready):
            need = (next_row < rows) & (seen_ready <= next_row)
            return lax.cond(need, lambda _: read_ready(), lambda cur: cur, seen_ready)

        def send_ack(val, ack_inflight, *, wait=False):
            if not use_ring_wrap:
                return jnp.bool_(False)
            assert ack_vmem is not None and ack_ref is not None and ack_sem is not None
            copy = pltpu.make_async_copy(ack_vmem, ack_ref.at[first], ack_sem)
            pl.when(ack_inflight)(copy.wait)
            for start in range(0, alignment, lanes):
                ack_vmem[pl.ds(start, lanes)] = jnp.full((lanes,), val, jnp.int32)
            copy.start()
            if wait:
                copy.wait()
                return jnp.bool_(False)
            return jnp.bool_(True)

        def copy_fetch_block(r_slot, dst, dst_slot, block, sem):
            return pltpu.make_async_copy(
                score_ref.at[r_slot, pl.ds(block * fetch_block, fetch_block)],
                dst.at[pl.ds(dst_slot * fetch_block, fetch_block)],
                sem,
            )

        def issue_fetch_batch(r_slot, dst, start, count, sem):
            full = (count // lanes) * lanes

            @pl.loop(0, full, step=lanes)
            def issue_vec(offset):
                ids_vec = block_ids[pl.ds(start + offset, lanes)]
                for j in range(lanes):
                    copy_fetch_block(r_slot, dst, offset + j, ids_vec[j], sem).start()

            @pl.loop(full, count)
            def issue_tail(offset):
                copy_fetch_block(
                    r_slot, dst, offset, scalar(block_ids, start + offset), sem
                ).start()

        def wait_fetch_batch(r_slot, dst, count, sem):
            aligned_groups = count // wait_step
            aligned = aligned_groups * wait_step
            words = aligned_groups * wait_words_unit
            pl.when(aligned > 0)(
                lambda: pltpu.make_async_copy(
                    score_ref.at[r_slot, pl.ds(0, words)],
                    dst.at[pl.ds(0, words)],
                    sem,
                ).wait()
            )
            pl.loop(aligned, count)(
                lambda _: copy_fetch_block(r_slot, dst, 0, 0, sem).wait()
            )

        def expand_block_ids(parents, size, i):
            shift = size.bit_length() - 1
            parent = plsc.load_gather(
                parents, [i * (lanes >> shift) + (radix.lane_ids >> shift)]
            )
            return parent, (parent << shift) | (radix.lane_ids & (size - 1))

        def row_copy(r_slot, buf_slot):
            return pltpu.make_async_copy(
                score_ref.at[r_slot],
                score_buffers.at[pl.ds(buf_slot * width, width)],
                score_sems.at[buf_slot],
            )

        def maybe_prefetch_row(next_row, buf_slot, seen_ready):
            if not resident:
                return jnp.bool_(False)

            def do_pf():
                next_tok = scalar(limits, next_row)
                do_copy = next_tok > k if skip_short else jnp.bool_(True)
                pl.when(do_copy)(
                    lambda: row_copy(ring_slot(next_row), buf_slot).start()
                )
                return do_copy

            return lax.cond(
                (next_row < rows) & (seen_ready > next_row),
                do_pf,
                lambda: jnp.bool_(False),
            )

        def maxima_copy(r_slot, tok):
            assert maxima_ref is not None
            size = pl.cdiv(pl.cdiv(tok, block_size), alignment) * alignment
            return pltpu.make_async_copy(
                maxima_ref.at[r_slot, pl.ds(0, size)],
                maxima.at[pl.ds(0, size)],
                maxima_sem,
            )

        def maybe_prefetch_maxima(next_row, seen_ready):
            if not prefetch_maxima:
                return jnp.bool_(False)

            def do_pf():
                next_tok = scalar(limits, next_row)
                need = next_tok > 0
                if skip_short:
                    need = need & (next_tok > k)
                if cache_live_scores:
                    need = need & (next_tok > capacity)
                pl.when(need)(
                    lambda: maxima_copy(ring_slot(next_row), next_tok).start()
                )
                return need

            return lax.cond(
                (next_row < rows) & (seen_ready > next_row),
                do_pf,
                lambda: jnp.bool_(False),
            )

        def patch_last_block_chunk(ref, live_blocks, force_last):
            @pl.when(live_blocks > 0)
            def patch():
                last = pl.cdiv(live_blocks, lanes) - 1
                pos = radix.positions(last)
                window = pl.ds(last * lanes, lanes)
                vals = ref[window]
                if force_last:
                    vals = jnp.where(pos == live_blocks - 1, jnp.inf, vals)
                ref[window] = jnp.where(pos < live_blocks, vals, -jnp.inf)

        def stream_folded_maxima(r_slot, elements):
            assert maxima_ref is not None
            reads = pl.cdiv(elements, fold_chunk)

            def read(c, s):
                return pltpu.make_async_copy(
                    maxima_ref.at[r_slot, pl.ds(c * fold_chunk, fold_chunk)],
                    score_buffers.at[pl.ds(s * fold_chunk, fold_chunk)],
                    score_sems.at[s],
                )

            pl.when(reads > 0)(lambda: read(0, 0).start())

            @pl.loop(0, reads)
            def reduce_chunk(c):
                s = c % 2
                read(c, s).wait()
                pl.when(c + 1 < reads)(lambda: read(c + 1, 1 - s).start())
                span_local = lanes * fold

                @plsc.parallel_loop(0, fold_chunk // span_local, unroll=8)
                def reduce_vec(i):
                    window = score_buffers.at[
                        pl.ds(s * fold_chunk + i * span_local, span_local)
                    ]
                    maxima[pl.ds(c * (fold_chunk // fold) + i * lanes, lanes)] = (
                        block_max(window, fold)
                    )

        def select_and_publish_fine(row_id, r_slot, tokens, parents, count):
            assert maxima_ref is not None
            live = pl.cdiv(tokens, maxima_block)
            child_chunks = pl.cdiv(count * fold, lanes)

            def child_ids(i):
                return expand_block_ids(parents, fold, i)[1]

            @pl.loop(0, pl.cdiv(live, block_width))
            def read_slice(c):
                start = c * block_width
                size = (
                    pl.cdiv(jnp.minimum(live - start, block_width), alignment)
                    * alignment
                )
                pltpu.async_copy(
                    maxima_ref.at[r_slot, pl.ds(start, size)],
                    maxima.at[pl.ds(0, size)],
                    maxima_sem,
                ).wait()

                @plsc.parallel_loop(0, child_chunks, unroll=4)
                def gather(i):
                    ids = child_ids(i)
                    offset = ids - start
                    values = plsc.load_gather(maxima, [jnp.clip(offset, 0, size - 1)])
                    valid = (offset >= 0) & (offset < block_width) & (ids < live)
                    values = jnp.where(ids == live - 1, jnp.inf, values)
                    window = pl.ds(i * lanes, lanes)
                    prev = jnp.where(c == 0, -jnp.inf, fetched[window])
                    fetched[window] = jnp.where(valid, values, prev)

            radix.prepare(
                fetched,
                child_chunks,
                lambda i: fetched[pl.ds(i * lanes, lanes)],
                unroll=8,
            )
            (publish_ref,) = publish_refs
            if publish < fetch_limit:
                published = keys.at[
                    pl.ds(pl.cdiv(blocks, alignment) * alignment, publish)
                ]
                radix.select(
                    fetched,
                    child_chunks,
                    published,
                    child_ids,
                    saved_histogram=saved_hist,
                )
                pub_copy = pltpu.async_copy(
                    published, publish_ref.at[row_id], publish_sem
                )
                count = radix.select(fetched, child_chunks, block_ids, child_ids)
                pub_copy.wait()
            else:
                count = radix.select(
                    fetched,
                    child_chunks,
                    block_ids,
                    child_ids,
                    saved_histogram=saved_hist if fetch_limit < publish else None,
                )
                pltpu.async_copy(block_ids, publish_ref.at[row_id], publish_sem).wait()
                if fetch_limit < publish:

                    @pl.when(count > fetch_limit)
                    def _trim_fine_blocks():
                        radix.select(
                            fetched,
                            child_chunks,
                            block_ids.at[pl.ds(0, fetch_limit)],
                            child_ids,
                        )

            return jnp.minimum(count, fetch_limit)

        def publish_ids(values, chunks, row_id):
            published = keys.at[pl.ds(0, publish)]
            radix.select(values, chunks, published, saved_histogram=saved_hist)
            return pltpu.async_copy(published, publish_refs[0].at[row_id], publish_sem)

        def wait_prev_out(row_id):
            pl.when(row_id > first)(
                lambda: pltpu.make_async_copy(
                    output, out_ref.at[row_id - stride], output_sem
                ).wait()
            )

        pltpu.async_copy(length_ref, limits, length_sem).wait()

        def step_row(state):
            row_id, wave, seen_ready, prefetched, ack_inflight = state
            slot = wave % buffers
            r_slot = ring_slot(row_id)
            tokens = scalar(limits, row_id)
            base = slot * width

            def emit_short_row():
                next_pf = (
                    maybe_prefetch_row(row_id + stride, 0, seen_ready)
                    if (resident and buffers == 1)
                    else maybe_prefetch_maxima(row_id + stride, seen_ready)
                )
                next_ack = send_ack(wave + 1, ack_inflight)
                publish_copy = None
                if publish:
                    live_blocks = pl.cdiv(tokens, fetch_block)
                    published = keys.at[pl.ds(0, publish)]

                    @plsc.parallel_loop(0, publish // lanes, unroll=8)
                    def fill_published(i):
                        ids = radix.positions(i)
                        published[pl.ds(i * lanes, lanes)] = jnp.where(
                            ids < live_blocks, ids, -1
                        )

                    publish_copy = pltpu.async_copy(
                        published, publish_refs[0].at[row_id], publish_sem
                    )
                wait_prev_out(row_id)

                @plsc.parallel_loop(0, k // lanes, unroll=8)
                def fill_output(i):
                    ids = radix.positions(i)
                    output[pl.ds(i * lanes, lanes)] = jnp.where(ids < tokens, ids, -1)

                pltpu.async_copy(output, out_ref.at[row_id], output_sem)
                if publish_copy is not None:
                    publish_copy.wait()
                return seen_ready, next_pf, next_ack

            def select_long_row():
                cur_ready = wait_row_ready(row_id, seen_ready, tokens)
                if resident:
                    pl.when(jnp.logical_not(prefetched))(
                        lambda: row_copy(r_slot, slot).start()
                    )
                    row_copy(r_slot, slot).wait()
                next_pf = (
                    maybe_prefetch_row(row_id + stride, 1 - slot, cur_ready)
                    if (resident and buffers == 2)
                    else jnp.bool_(False)
                )

                def shortlist_blocks():
                    live_blocks = pl.cdiv(tokens, block_size)
                    block_chunks = pl.cdiv(live_blocks, lanes)
                    if prefetch_maxima:

                        @pl.when(tokens > 0)
                        def ensure_maxima():
                            pl.when(jnp.logical_not(prefetched))(
                                lambda: maxima_copy(r_slot, tokens).start()
                            )
                            maxima_copy(r_slot, tokens).wait()

                    elif given:
                        stream_folded_maxima(r_slot, pl.cdiv(tokens, maxima_block))

                    if resident:

                        def block_values(i):
                            positions = radix.positions(i)
                            values = block_max(
                                score_buffers.at[pl.ds(base + i * span, span)],
                                block_size,
                            )
                            if publish:
                                values = jnp.where(
                                    positions == live_blocks - 1, jnp.inf, values
                                )
                            return jnp.where(positions < live_blocks, values, -jnp.inf)

                        radix.prepare(maxima, block_chunks, block_values, unroll=8)
                    else:
                        patch_last_block_chunk(maxima, live_blocks, bool(publish))
                        radix.prepare(
                            maxima,
                            block_chunks,
                            lambda i: maxima[pl.ds(i * lanes, lanes)],
                            unroll=8,
                        )
                    publish_copy = (
                        publish_ids(maxima, block_chunks, row_id)
                        if (publish and not fine)
                        else None
                    )
                    parents = keys.at[pl.ds(0, blocks)] if fine else block_ids
                    chosen = radix.select(maxima, block_chunks, parents)
                    if fine:
                        chosen = select_and_publish_fine(
                            row_id, r_slot, tokens, parents, chosen
                        )
                    pf_after = (
                        maybe_prefetch_maxima(row_id + stride, cur_ready)
                        if prefetch_maxima
                        else next_pf
                    )
                    if publish_copy is not None:
                        publish_copy.wait()
                    return chosen, pf_after

                def shortlist_resident():
                    assert maxima_ref is not None and arena is not None
                    live_blocks = pl.cdiv(tokens, maxima_block)
                    chunks = pl.cdiv(live_blocks, lanes)
                    scores_size = pl.cdiv(tokens, alignment) * alignment
                    maxima_size = pl.cdiv(live_blocks, alignment) * alignment
                    read = pltpu.make_async_copy(
                        score_ref.at[r_slot, pl.ds(0, scores_size)],
                        arena.at[pl.ds(fine_slots, scores_size)],
                        score_sems.at[0],
                    )

                    @pl.when(tokens > 0)
                    def preload():
                        read.start()
                        pltpu.async_copy(
                            maxima_ref.at[r_slot, pl.ds(0, maxima_size)],
                            arena.at[pl.ds(0, maxima_size)],
                            maxima_sem,
                        ).wait()

                    staged_max = arena.at[pl.ds(0, fine_slots)]
                    patch_last_block_chunk(staged_max, live_blocks, bool(publish))
                    radix.prepare(
                        staged_max,
                        chunks,
                        lambda i: staged_max[pl.ds(i * lanes, lanes)],
                        unroll=8,
                    )
                    publish_copy = (
                        publish_ids(staged_max, chunks, row_id) if publish else None
                    )
                    chosen = radix.select(
                        staged_max, chunks, block_ids.at[pl.ds(0, fetch_limit)]
                    )
                    if publish_copy is not None:
                        publish_copy.wait()
                    pl.when(tokens > 0)(read.wait)
                    return chosen, next_pf

                fits = tokens <= capacity
                chosen_blocks, next_pf = (
                    jax.lax.cond(fits, shortlist_resident, shortlist_blocks)
                    if cache_live_scores
                    else shortlist_blocks()
                )

                def owners(i):
                    return expand_block_ids(block_ids, fetch_block, i)

                key_chunks = pl.cdiv(chosen_blocks * fetch_block, lanes)

                def fetch_and_prepare():
                    radix.clear()
                    batches = pl.cdiv(chosen_blocks, batch_blocks)
                    shift = fetch_block.bit_length() - 1
                    lane_off = radix.lane_ids & (fetch_block - 1)
                    lane_blk = radix.lane_ids >> shift
                    batch_chunk_stride = batch_keys // lanes

                    def buf_for(s):
                        return fetched.at[pl.ds(s * batch_keys, batch_keys)]

                    def batch_count(b):
                        return jnp.minimum(
                            batch_blocks, chosen_blocks - b * batch_blocks
                        )

                    @pl.when(batches > 0)
                    def run():
                        issue_fetch_batch(
                            r_slot, buf_for(0), 0, batch_count(0), fetch_sems.at[0]
                        )

                        @pl.loop(0, batches)
                        def step(b):
                            s, start, count = b % 2, b * batch_blocks, batch_count(b)
                            next_b = b + 1
                            pl.when(next_b < batches)(
                                lambda: issue_fetch_batch(
                                    r_slot,
                                    buf_for(1 - s),
                                    next_b * batch_blocks,
                                    batch_count(next_b),
                                    fetch_sems.at[1 - s],
                                )
                            )
                            buf = buf_for(s)
                            wait_fetch_batch(r_slot, buf, count, fetch_sems.at[s])
                            n_keys = count * fetch_block
                            n_chunks = pl.cdiv(n_keys, lanes)

                            @pl.when(next_b == batches)
                            def mask_tail():
                                last_c = n_chunks - 1
                                local_pos = last_c * lanes + radix.lane_ids
                                in_batch = local_pos < n_keys
                                blk_slot = start + last_c * (lanes >> shift) + lane_blk
                                owner = plsc.load_gather(
                                    block_ids, [jnp.where(in_batch, blk_slot, 0)]
                                )
                                ids = (owner << shift) | lane_off
                                valid = in_batch & (owner >= 0) & (ids < tokens)
                                window = pl.ds(last_c * lanes, lanes)
                                buf[window] = jnp.where(valid, buf[window], -jnp.inf)

                            radix.stage_chunks(
                                keys,
                                b * batch_chunk_stride,
                                n_chunks,
                                lambda i: buf[pl.ds(i * lanes, lanes)],
                                unroll=8,
                            )

                def gather_from(src_buf, offset):
                    def _vals(i):
                        owner, ids = owners(i)
                        valid = (owner >= 0) & (ids < tokens)
                        vals = plsc.load_gather(
                            src_buf, [offset + jnp.where(valid, ids, 0)]
                        )
                        return jnp.where(valid, vals, -jnp.inf)

                    return _vals

                if cache_live_scores:
                    assert arena is not None
                    next_pf = jax.lax.cond(
                        fits,
                        lambda: (
                            radix.prepare(
                                keys,
                                key_chunks,
                                gather_from(arena, fine_slots),
                                unroll=4,
                            ),
                            maybe_prefetch_maxima(row_id + stride, cur_ready),
                        )[1],
                        lambda: (fetch_and_prepare(), next_pf)[1],
                    )
                elif resident:
                    radix.prepare(
                        keys, key_chunks, gather_from(score_buffers, base), unroll=4
                    )
                else:
                    fetch_and_prepare()

                next_ack = send_ack(wave + 1, ack_inflight)
                if resident and buffers == 1:
                    cur_ready = refresh_ready(row_id + stride, cur_ready)
                    next_pf = maybe_prefetch_row(row_id + stride, 0, cur_ready)

                selection = radix.threshold(keys, key_chunks, k)
                wait_prev_out(row_id)
                radix.emit(
                    keys, key_chunks, k, selection, output, lambda i: owners(i)[1]
                )
                pltpu.async_copy(output, out_ref.at[row_id], output_sem)
                return cur_ready, next_pf, next_ack

            res = (
                jax.lax.cond(tokens <= k, emit_short_row, select_long_row)
                if skip_short
                else select_long_row()
            )
            return row_id + stride, wave + 1, *res

        init_state = (
            first,
            jnp.int32(0),
            jnp.int32(0),
            jnp.bool_(False),
            jnp.bool_(False),
        )
        _, _, _, _, ack_inflight = lax.while_loop(
            lambda s: s[0] < rows, step_row, init_state
        )

        @pl.when(first < rows)
        def drain_output():
            last_row = first + ((rows - 1 - first) // stride) * stride
            pltpu.make_async_copy(output, out_ref.at[last_row], output_sem).wait()

        if use_ring_wrap:
            send_ack(jnp.int32(_ACK_DONE_SENTINEL), ack_inflight, wait=True)

    return pl.kernel(
        sc_body,
        out_type=tuple(out_types),
        mesh=mesh,
        scratch_types=scratch_types,
        compiler_params=pltpu.CompilerParams(
            has_side_effects=False, needs_layout_passes=False
        ),
        name="block_topk",
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Not jitted: an inner jit boundary would drop scheduling-group metadata.
def fused_score_and_block_topk(
    q: jax.Array,
    kv_cache: jax.Array | tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    query_start_loc: jax.Array,
    *,
    layout: PackedFP8Layout,
    topk: int,
    width: int,
    query_size: int,
    maxima_block: int = 8,
    publish: int = 0,
    skip_short_rows: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Run persistent TensorCore scoring and SparseCore block top-k concurrently."""
    tokens = q.shape[0]
    banks = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
    layout.validate(tuple(b.shape[0] for b in banks))
    plan_info = _selection_and_ring_plan(
        tokens, width, topk, maxima_block, publish, query_size, layout
    )
    if plan_info is None:
        raise ValueError(
            "Unsupported fused_score_and_block_topk shapes: "
            f"tokens={tokens}, width={width}, topk={topk}, publish={publish}"
        )

    info: pltpu.TpuInfo = plan_info["info"]
    lanes = info.num_lanes
    key_tile: int = plan_info["key_tile"]
    capacity: int = plan_info["capacity"]
    ring_rows: int = plan_info["ring_rows"]
    stride: int = plan_info["stride"]
    use_ring_wrap: bool = plan_info["use_ring_wrap"]
    given: bool = plan_info["given"]
    block_width, _, _, fetch_block, _, _ = plan_info["sc_plan"]
    fold = plan_info["selection_block"] // maxima_block
    effective_skip_short = skip_short_rows and (
        not publish or pl.cdiv(topk, fetch_block) <= publish
    )

    row_shift = 4 if max(b.shape[0] for b in banks) <= 1 << 27 else 2
    table, valid_pages = common._dense_page_table(
        page_table, layout, banks[0].shape[0], capacity, key_tile, lanes, row_shift
    )
    sc_lengths = jnp.clip(lengths.astype(jnp.int32), 0, capacity)
    sc_token_lengths = jnp.pad(sc_lengths, (0, _length_words(tokens) - tokens))
    offsets = jnp.minimum(query_start_loc.astype(jnp.int32), tokens).at[-1].set(tokens)
    offsets_padded = _pad_1d(offsets, lanes, fill=tokens)
    valid_pages_padded = _pad_1d(valid_pages.astype(jnp.int32), lanes, fill=0)

    weights_f32 = weights.astype(jnp.float32)
    weights_padded_rows = pl.cdiv(tokens, info.num_sublanes) * info.num_sublanes
    if weights_padded_rows > tokens:
        weights_f32 = jnp.pad(weights_f32, ((0, weights_padded_rows - tokens), (0, 0)))

    tc_call = _build_tc_kernel(
        plan_info=plan_info,
        layout=layout,
        tokens=tokens,
        num_reqs=page_table.shape[0],
        num_banks=len(banks),
        table_shape=table.shape,
        q_dtype=q.dtype,
        row_shift=row_shift,
        offsets_padded_len=offsets_padded.shape[0],
        lengths_padded_len=sc_token_lengths.shape[0],
        valid_pages_padded_len=valid_pages_padded.shape[0],
        weights_padded_rows=weights_padded_rows,
        skip_short_threshold=topk if effective_skip_short else 0,
    )
    sc_call = _build_sc_kernel(
        plan_info=plan_info,
        rows=tokens,
        k=topk,
        publish=publish,
        skip_short_rows=effective_skip_short,
    )

    scores_ring = lax.empty((ring_rows, capacity), jnp.float32)
    maxima_cols = max(capacity // maxima_block, fold * block_width) if given else 0
    maxima_ring = lax.empty((ring_rows, maxima_cols), jnp.float32) if given else None

    sc_out_shapes = (jax.ShapeDtypeStruct((tokens, topk), jnp.int32),)
    if publish:
        sc_out_shapes += (jax.ShapeDtypeStruct((tokens, publish), jnp.int32),)

    # Tie the single-iteration while_loop predicate to all inputs and the
    # pre-allocated ring buffers so XLA cannot fold the loop away (its body
    # isolates per-invocation ready_h/ack_h zeroing from LICM/CSE across layers
    # or lax.scan) or hoist either kernel ahead of input producers.
    barrier_inputs = (
        jnp.bool_(True),
        q,
        weights_f32,
        banks,
        table,
        offsets_padded,
        valid_pages_padded,
        sc_token_lengths,
        scores_ring,
        *((maxima_ring,) if maxima_ring is not None else ()),
    )
    start = lax.optimization_barrier(barrier_inputs)[0]

    def launch(loop_state):
        def pin(x):
            return pltpu.with_memory_space_constraint(x, pltpu.HBM)

        # Anchor zeroed handshake buffers inside the loop body so XLA cannot CSE
        # or LICM-hoist them across layers, lax.scan, or outer benchmark loops.
        zero_i32 = lax.optimization_barrier(
            (jnp.int32(0), loop_state[0], q, sc_token_lengths)
        )[0]
        scores_h = pin(scores_ring)
        lengths_h = pin(sc_token_lengths)
        ready_h = pin(jnp.broadcast_to(zero_i32, (lanes,)))
        maxima_h = pin(maxima_ring) if maxima_ring is not None else None
        ack_h = (
            pin(jnp.broadcast_to(zero_i32, (stride, lanes))) if use_ring_wrap else None
        )

        sc_args = [
            scores_h,
            lengths_h,
            *((maxima_h,) if maxima_h is not None else ()),
            ready_h,
            *((ack_h,) if ack_h is not None else ()),
        ]
        tc_args = [
            pin(q),
            pin(weights_f32),
            *(pin(b) for b in banks),
            pin(table),
            pin(offsets_padded),
            lengths_h,
            pin(valid_pages_padded),
            scores_h,
            *((maxima_h,) if maxima_h is not None else ()),
            ready_h,
            *((ack_h,) if ack_h is not None else ()),
        ]

        group_id = str(streamindex_config.reserve_scheduling_group_ids(1))
        with set_xla_metadata(_scheduling_group_id=group_id):
            sc_out = sc_call(*sc_args)
            (tc_dummy,) = tc_call(*tc_args)
        # Bind tc_dummy[0] (always 0) into sc_out[0] via an in-place update so
        # XLA cannot DCE the pure tc_call (optimization_barrier alone is
        # stripped before late HloDCE).
        sc_out = (sc_out[0].at[0, 0].add(tc_dummy[0]), *sc_out[1:])
        return False, sc_out

    init_sc_out = tuple(lax.empty(s.shape, s.dtype) for s in sc_out_shapes)
    _, sc_out = lax.while_loop(lambda state: state[0], launch, (start, init_sc_out))
    return sc_out if publish else sc_out[0]
