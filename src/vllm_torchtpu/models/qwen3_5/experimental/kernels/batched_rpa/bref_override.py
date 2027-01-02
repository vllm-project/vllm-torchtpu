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
# Copied from
# src/vllm_torchtpu/kernels/experimental/batched_rpa/bref_override.py
# at main f65982e8d; modified for Qwen3.8-2.4T decode
# (models/qwen3_5/README.md, "Experimental kernel copies").
# Changes from the source: page-run KV copies (`kv_run_pages`) and static
# full-block copies (`static_full_block_copies`).
import abc
import dataclasses
import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa import configs


def _mod_const(x, divisor: int, bound: int):
    """`x % divisor` for a traced 0 <= x < bound: multiply and shift, else `lax.rem`."""
    if divisor & (divisor - 1) == 0:
        return x & (divisor - 1)
    for shift in range(1, 31):
        mult = -(-(1 << shift) // divisor)
        err = mult * divisor - (1 << shift)
        # floor(x * mult / 2**shift) == x // divisor while x * err < 2**shift.
        if (bound - 1) * mult < 1 << 31 and (bound - 1) * err < 1 << shift:
            return x - ((x * mult) >> shift) * divisor
    return jax.lax.rem(x, divisor)


def _block_page_runs(rel_page, num_valid, cfgs):
    """(first page, pages) of each run in a block's first `num_valid` cache pages.

    `rel_page` is the block's first page within its sequence. Runs end where a
    run of `kv_run_pages` pages ends; a block crossing fewer run boundaries
    gets empty trailing runs.
    """
    run_pages = cfgs.serve.kv_run_pages
    num_pages = cfgs.bkv_p_cache
    first = run_pages - _mod_const(rel_page, run_pages, cfgs.serve.pages_per_seq)
    runs = []
    start = 0
    for j in range(pl.cdiv(num_pages - 1, run_pages) + 1):
        size = jnp.minimum(first if j == 0 else run_pages, num_valid - start)
        runs.append((start, size))
        start = start + size
    return runs


class _BaseBufferedRef(pltpu.BufferedRef):
    def __post_init__(self):
        # pallas doesn't allow you to set buffer_count > 2 for output refs, so
        # we override to bypass this check.
        pass


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class _BypassRef(_BaseBufferedRef):
    """`pltpu.BufferedRef` bound to explicit `(step, slot, total_steps)` DMAs."""

    src_ref: Any = dataclasses.field(metadata=dict(static=True))
    dst_ref: Any = dataclasses.field(metadata=dict(static=True))

    def bind(self, src_ref=None, dst_ref=None):
        return dataclasses.replace(self, src_ref=src_ref, dst_ref=dst_ref)

    @classmethod
    # pyrefly: ignore[bad-override]
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool = False,
        **kwargs,
    ):
        standard_ref = _BaseBufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=1,
            use_lookahead=use_lookahead,
        )
        return cls(
            src_ref=None,
            dst_ref=None,
            **kwargs,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    @abc.abstractmethod
    # pyrefly: ignore[bad-override]
    def copy_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ) -> None:
        pass

    @abc.abstractmethod
    # pyrefly: ignore[bad-override]
    def wait_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ) -> None:
        pass

    @abc.abstractmethod
    # pyrefly: ignore[bad-override]
    def copy_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ) -> None:
        pass

    @abc.abstractmethod
    # pyrefly: ignore[bad-override]
    def wait_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ) -> None:
        pass


def _step_guard(
    step: int | jax.Array, total_steps: int | jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Returns `(is_no_op, block_idx)` for a possibly out-of-range pipeline step.

    Out-of-range steps occur in the pipeline prologue/epilogue. They are clamped
    to block 0 (so indexing stays in bounds) and flagged so that all DMA sizes
    can be forced to zero.

    Args:
        step: The pipeline step, which may fall outside `[0, total_steps)`.
        total_steps: The number of in-range steps.

    Returns:
        A tuple of `is_no_op`, true when `step` is out of range, and `block_idx`,
        the step clamped into `[0, total_steps)`.
    """
    is_no_op = jnp.logical_or(step < 0, step >= total_steps)
    block_idx = jnp.where(is_no_op, 0, jnp.maximum(step, 0))
    return is_no_op, block_idx


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class KVBufferedRefSeqAlongLane(_BypassRef):
    """Handles fetching/updating KV cache using SEQ_ALONG_LANE memory layout."""

    cfgs: configs.RpaConfigs = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool = False,
        cfgs: configs.RpaConfigs | None = None,
        **kwargs,
    ):
        assert cfgs is not None
        assert buffer_type == pltpu.BufferType.INPUT_OUTPUT
        return super().create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            cfgs=cfgs,
            **kwargs,
        )

    def copy_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # src_ref: (kv_cache_hbm, new_kv_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        kv_cache_hbm, new_kv_hbm, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        sem = self.sem_recvs.at[slot]
        vmem_dst_lane = cast(jax.Ref, self.window_ref.at[slot])
        copy_pages = functools.partial(
            self._copy_pages,
            kv_cache_hbm,
            new_kv_hbm,
            schedule_ref,
            vmem_dst_lane,
            # jax types the semaphores as an Array; `.at[slot]` of the ref is a Ref.
            # pyrefly: ignore[bad-argument-type]
            sem,
            is_no_op,
            block_idx,
        )
        if (
            not self.cfgs.serve.static_full_block_copies
            or self.cfgs.mode != configs.RpaCase.DECODE
        ):
            copy_pages(full_blocks=False)
            return
        # When every lane fetches all bkv_p_cache pages and no new tokens, the
        # copies have static sizes and offsets: skip their per-page lookups.
        last = self.cfgs.bkv_p_cache - 1
        full = jnp.logical_not(is_no_op)
        for b in range(self.cfgs.batch_size):
            last_page_sz = schedule_ref.dma_kv_cache[block_idx, b, last, 2]
            no_new = schedule_ref.dma_kv_new[block_idx, b, 0].fetch_val == 0
            full &= (last_page_sz == self.cfgs.serve.page_size) & no_new
        jax.lax.cond(
            full,
            functools.partial(copy_pages, full_blocks=True),
            functools.partial(copy_pages, full_blocks=False),
        )

    def _copy_pages(
        self,
        kv_cache_hbm: jax.Ref,
        new_kv_hbm: jax.Ref,
        schedule_ref: Any,
        vmem_dst_lane: jax.Ref,
        sem: jax.Ref,
        is_no_op: jax.Array,
        block_idx: jax.Array,
        *,
        full_blocks: bool,
    ):
        page_size = self.cfgs.serve.page_size
        num_lanes = pltpu.get_tpu_info().num_lanes
        for b in range(self.cfgs.batch_size):
            if full_blocks:
                for i in range(self.cfgs.bkv_p_cache):
                    hbm_p_idx = schedule_ref.dma_kv_cache[block_idx, b, i, 0]
                    pltpu.make_async_copy(
                        kv_cache_hbm.at[hbm_p_idx],
                        vmem_dst_lane.at[b, :, :, :, pl.ds(i * page_size, page_size)],
                        sem,
                    ).start()
                continue
            for i in range(self.cfgs.bkv_p_cache):
                hbm_p_idx, dst_off, sz = schedule_ref.get_dma_kv_cache(block_idx, b, i)
                sz = jnp.where(is_no_op, 0, sz)
                dst_off = pl.multiple_of(dst_off, num_lanes)
                sz = pl.multiple_of(sz, num_lanes)
                # kv_cache_hbm: (num_pages, num_kv_heads * 2, kv_head_dim // packing,
                #     packing, page_size)
                # vmem_dst_lane: (batch_size, num_kv_heads * 2, kv_head_dim // packing,
                #     packing, page_size)
                pltpu.make_async_copy(
                    kv_cache_hbm.at[hbm_p_idx, :, :, :, pl.ds(0, sz)],
                    vmem_dst_lane.at[b, :, :, :, pl.ds(dst_off, sz)],
                    sem,
                ).start()

            # The new tokens are contiguous in both new_kv_hbm and VMEM, so entry 0
            # carries the single coalesced fetch for all of them.
            dma_entry = schedule_ref.dma_kv_new[block_idx, b, 0]
            src_new_off = pl.multiple_of(dma_entry.fetch_hbm[...], num_lanes)
            dst_vmem_off = pl.multiple_of(dma_entry.fetch_vmem[...], num_lanes)
            sz = pl.multiple_of(jnp.where(is_no_op, 0, dma_entry.fetch_val), num_lanes)
            # new_kv_hbm:
            # (num_kv_heads * 2, kv_head_dim // packing, packing, total_new_tokens)
            pltpu.make_async_copy(
                new_kv_hbm.at[:, :, :, pl.ds(src_new_off, sz)],
                vmem_dst_lane.at[b, :, :, :, pl.ds(dst_vmem_off, sz)],
                sem,
            ).start()

    def copy_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        kv_out_ref, _, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        assert self.window_ref is not None
        sem = self.sem_sends.at[slot]
        vmem_src_lane = cast(jax.Ref, self.window_ref.at[slot])
        num_lanes = pltpu.get_tpu_info().num_lanes
        for b in range(self.cfgs.batch_size):
            do_writeback = schedule_ref.do_writeback[block_idx, b] == 1
            for i in range(self.cfgs.bkv_p_new):
                dma_entry = schedule_ref.dma_kv_new[block_idx, b, i]
                encoded_dst_hbm_off = dma_entry.wb_hbm[...]
                hbm_p_idx = encoded_dst_hbm_off >> self.cfgs.serve.page_size_log2
                dst_off = pl.multiple_of(
                    encoded_dst_hbm_off & self.cfgs.serve.page_size_mask, num_lanes
                )
                src_vmem_off = pl.multiple_of(dma_entry.wb_vmem[...], num_lanes)
                skip = jnp.logical_or(is_no_op, jnp.logical_not(do_writeback))
                sz = pl.multiple_of(jnp.where(skip, 0, dma_entry.wb_val), num_lanes)
                pltpu.make_async_copy(
                    vmem_src_lane.at[b, :, :, :, pl.ds(src_vmem_off, sz)],
                    kv_out_ref.at[hbm_p_idx, :, :, :, pl.ds(dst_off, sz)],
                    sem,
                ).start()

    def wait_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        _, _, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        sem = self.sem_recvs.at[slot]
        wait_lanes = schedule_ref.total_wait_kv_in[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)

        assert self.window_ref is not None
        vmem_dst: Any = self.window_ref.at[slot]
        vmem_u32 = vmem_dst.bitcast(jnp.uint32)
        flat_dst = vmem_u32.reshape((-1, 128))
        # (batch_size, num_kv_heads * 2, kv_head_dim // packing, packing, page_size)
        pltpu.make_async_copy(
            flat_dst.at[pl.ds(0, wait_lanes), :],
            flat_dst.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()

    def wait_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        _, _, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        sem = self.sem_sends.at[slot]
        wait_lanes = schedule_ref.total_wait_kv_out[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)

        assert self.window_ref is not None
        vmem_src: Any = self.window_ref.at[slot]
        vmem_u32 = vmem_src.bitcast(jnp.uint32)
        flat_src = vmem_u32.reshape((-1, 128))
        pltpu.make_async_copy(
            flat_src.at[pl.ds(0, wait_lanes), :],
            flat_src.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class KVBufferedRefPageRuns(KVBufferedRefSeqAlongLane):
    """SEQ_ALONG_LANE decode KV in a page-major window ([b, page] holds one HBM
    page), so each contiguous run of a block's cache pages lands with one DMA.

    The pages land where the token-major window holds the same tokens, and
    the same bytes move per step, so the step waits are unchanged.
    """

    # Cached tokens per sequence, which bound each block's valid cache pages.
    kv_cache_lens_ref: Any = dataclasses.field(default=None, metadata=dict(static=True))

    def with_kv_cache_lens(self, kv_cache_lens_ref: jax.Ref):
        return dataclasses.replace(self, kv_cache_lens_ref=kv_cache_lens_ref)

    def copy_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # src_ref: (kv_cache_hbm, new_kv_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        kv_cache_hbm, new_kv_hbm, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        copy_runs = functools.partial(
            self._copy_runs,
            kv_cache_hbm,
            new_kv_hbm,
            schedule_ref,
            cast(jax.Ref, self.window_ref.at[slot]),
            # jax types the semaphores as an Array; `.at[slot]` of the ref is a Ref.
            # pyrefly: ignore[bad-argument-type]
            self.sem_recvs.at[slot],
            is_no_op,
            block_idx,
        )
        if not self.cfgs.serve.static_full_block_copies:
            copy_runs(full_blocks=False)
            return
        last = self.cfgs.bkv_p_cache - 1
        full = jnp.logical_not(is_no_op)
        for b in range(self.cfgs.batch_size):
            last_page_sz = schedule_ref.dma_kv_cache[block_idx, b, last, 2]
            no_new = schedule_ref.dma_kv_new[block_idx, b, 0].fetch_val == 0
            full &= (last_page_sz == self.cfgs.serve.page_size) & no_new
        jax.lax.cond(
            full,
            functools.partial(copy_runs, full_blocks=True),
            functools.partial(copy_runs, full_blocks=False),
        )

    def _copy_runs(
        self,
        kv_cache_hbm: jax.Ref,
        new_kv_hbm: jax.Ref,
        schedule_ref: Any,
        vmem_dst: jax.Ref,
        sem: jax.Ref,
        is_no_op: jax.Array,
        block_idx: jax.Array,
        *,
        full_blocks: bool,
    ):
        cfgs = self.cfgs
        page_size = cfgs.serve.page_size
        num_pages = cfgs.bkv_p_cache
        num_lanes = pltpu.get_tpu_info().num_lanes
        # The schedule copies a page's cached tokens rounded up to a lane tile:
        # the whole page, except the block's last valid page when pages are
        # wider than a tile. That page then gets its own copy of that size.
        split_last = page_size > num_lanes and not full_blocks
        for b in range(cfgs.batch_size):
            k_idx = schedule_ref.k_idx[block_idx, b]
            if full_blocks:
                num_valid = num_pages
            else:
                # The schedule's valid cache pages: those holding cached tokens.
                s_idx = schedule_ref.s_idx[block_idx, b]
                cache_len = self.kv_cache_lens_ref[jnp.maximum(s_idx, 0)]
                left = jnp.maximum(cache_len - k_idx * cfgs.bkv_sz, 0)
                num_valid = jnp.minimum(
                    (left + page_size - 1) >> cfgs.serve.page_size_log2, num_pages
                )
                live = (s_idx >= 0) & jnp.logical_not(is_no_op)
                num_valid = jnp.where(live, num_valid, 0)
            last = jnp.maximum(num_valid - 1, 0)
            num_whole = jnp.maximum(num_valid - 1, 0) if split_last else num_valid
            for start, size in _block_page_runs(k_idx * num_pages, num_whole, cfgs):
                # An empty run looks up a valid page: its copy moves nothing.
                hbm_p_idx = schedule_ref.dma_kv_cache[
                    block_idx, b, jnp.minimum(start, last), 0
                ]
                # kv_cache_hbm: (num_pages, num_kv_heads * 2,
                #     kv_head_dim // packing, packing, page_size)
                # vmem_dst: (batch_size, kv_vmem_pages, num_kv_heads * 2,
                #     kv_head_dim // packing, packing, page_size)
                pltpu.make_async_copy(
                    kv_cache_hbm.at[pl.ds(hbm_p_idx, size)],
                    vmem_dst.at[b, pl.ds(start, size)],
                    sem,
                ).start()
            if full_blocks:
                continue
            if split_last:
                hbm_p_idx, _, sz = schedule_ref.get_dma_kv_cache(block_idx, b, last)
                sz = pl.multiple_of(jnp.where(num_valid > 0, sz, 0), num_lanes)
                pltpu.make_async_copy(
                    kv_cache_hbm.at[hbm_p_idx, :, :, :, pl.ds(0, sz)],
                    vmem_dst.at[b, last, :, :, :, pl.ds(0, sz)],
                    sem,
                ).start()

            # Entry 0 carries the one fetch of all new tokens. It spans at most
            # two lane tiles, so it ends in its first page or the next one.
            dma_entry = schedule_ref.dma_kv_new[block_idx, b, 0]
            src_new_off = dma_entry.fetch_hbm[...]
            dst_vmem_off = dma_entry.fetch_vmem[...]
            sz = jnp.where(is_no_op, 0, dma_entry.fetch_val)
            dst_page = dst_vmem_off >> cfgs.serve.page_size_log2
            dst_off = dst_vmem_off & cfgs.serve.page_size_mask
            first_sz = jnp.minimum(sz, page_size - dst_off)
            next_page = jnp.minimum(dst_page + 1, cfgs.kv_vmem_pages - 1)
            pieces = (
                (src_new_off, dst_page, pl.multiple_of(dst_off, num_lanes), first_sz),
                (src_new_off + first_sz, next_page, 0, sz - first_sz),
            )
            for src_off, page, off, piece_sz in pieces:
                src_off = pl.multiple_of(src_off, num_lanes)
                piece_sz = pl.multiple_of(piece_sz, num_lanes)
                # new_kv_hbm: (num_kv_heads * 2, kv_head_dim // packing, packing,
                #     total_new_tokens)
                pltpu.make_async_copy(
                    new_kv_hbm.at[:, :, :, pl.ds(src_off, piece_sz)],
                    vmem_dst.at[b, page, :, :, :, pl.ds(off, piece_sz)],
                    sem,
                ).start()

    def copy_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        kv_out_ref, _, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        assert self.window_ref is not None
        sem = self.sem_sends.at[slot]
        vmem_src = cast(jax.Ref, self.window_ref.at[slot])
        num_lanes = pltpu.get_tpu_info().num_lanes
        page_size_log2 = self.cfgs.serve.page_size_log2
        page_size_mask = self.cfgs.serve.page_size_mask
        for b in range(self.cfgs.batch_size):
            do_writeback = schedule_ref.do_writeback[block_idx, b] == 1
            for i in range(self.cfgs.bkv_p_new):
                dma_entry = schedule_ref.dma_kv_new[block_idx, b, i]
                encoded_dst_hbm_off = dma_entry.wb_hbm[...]
                hbm_p_idx = encoded_dst_hbm_off >> page_size_log2
                dst_off = pl.multiple_of(
                    encoded_dst_hbm_off & page_size_mask, num_lanes
                )
                # A writeback stays inside one page, in HBM and in the window.
                src_vmem_off = dma_entry.wb_vmem[...]
                src_page = src_vmem_off >> page_size_log2
                src_off = pl.multiple_of(src_vmem_off & page_size_mask, num_lanes)
                skip = jnp.logical_or(is_no_op, jnp.logical_not(do_writeback))
                sz = pl.multiple_of(jnp.where(skip, 0, dma_entry.wb_val), num_lanes)
                pltpu.make_async_copy(
                    vmem_src.at[b, src_page, :, :, :, pl.ds(src_off, sz)],
                    kv_out_ref.at[hbm_p_idx, :, :, :, pl.ds(dst_off, sz)],
                    sem,
                ).start()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class KVBufferedRefHeadAlongSublane(_BypassRef):
    """Handles fetching and updating KV cache using HEAD_ALONG_SUBLANE memory layout."""

    cfgs: configs.RpaConfigs = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool = False,
        cfgs: configs.RpaConfigs | None = None,
        **kwargs,
    ):
        assert cfgs is not None
        assert buffer_type == pltpu.BufferType.INPUT_OUTPUT
        return super().create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            cfgs=cfgs,
            **kwargs,
        )

    def copy_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # src_ref: (kv_cache_hbm, new_kv_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        kv_cache_hbm, new_kv_hbm, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        sem = self.sem_recvs.at[slot]
        vmem_dst = cast(
            jax.Ref, self.window_ref.at[slot, :, :, : self.cfgs.kv_hbm_stride]
        )
        # kv_cache_hbm: (num_pages, num_kv_heads * 2, kv_head_dim // packing,
        #     packing, page_size)
        # kv_cache_hbm_flat: (num_pages * num_kv_heads * 2, kv_head_dim // packing,
        #     packing, page_size)
        kv_cache_hbm_flat = kv_cache_hbm.reshape(-1, *kv_cache_hbm.shape[2:])

        for b in range(self.cfgs.batch_size):
            for i in range(self.cfgs.bkv_p_cache):
                p_idx, dst_off, sz = schedule_ref.get_dma_kv_cache(block_idx, b, i)
                sz = jnp.where(is_no_op, 0, sz)
                src_off = p_idx * self.cfgs.serve.page_size
                pltpu.make_async_copy(
                    kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                    vmem_dst.at[b, pl.ds(dst_off, sz)],
                    sem,
                ).start()

            # Contiguous fetch for new KV
            dma_entry_0 = schedule_ref.dma_kv_new[block_idx, b, 0]
            src_new_off = dma_entry_0.fetch_hbm[...]
            dst_vmem_off = dma_entry_0.fetch_vmem[...]
            total_new_sz = 0
            for i in range(self.cfgs.bkv_p_new):
                dma_entry = schedule_ref.dma_kv_new[block_idx, b, i]
                total_new_sz += dma_entry.fetch_val
            total_new_sz = jnp.where(is_no_op, 0, total_new_sz)
            pltpu.make_async_copy(
                new_kv_hbm.at[pl.ds(src_new_off, total_new_sz)],
                vmem_dst.at[b, pl.ds(dst_vmem_off, total_new_sz)],
                sem,
            ).start()

    def copy_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        kv_out_ref, _, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        assert self.window_ref is not None
        sem = self.sem_sends.at[slot]
        kv_out_ref_flat = kv_out_ref.reshape(-1, *kv_out_ref.shape[2:])
        vmem_src = cast(
            jax.Ref, self.window_ref.at[slot, :, :, : self.cfgs.kv_hbm_stride]
        )

        for b in range(self.cfgs.batch_size):
            do_writeback = schedule_ref.do_writeback[block_idx, b] == 1
            for i in range(self.cfgs.bkv_p_new):
                dma_entry = schedule_ref.dma_kv_new[block_idx, b, i]
                dst_hbm_off = dma_entry.wb_hbm[...]
                src_vmem_off = dma_entry.wb_vmem[...]
                new_sz = dma_entry.wb_val
                sz = jnp.where(
                    jnp.logical_or(is_no_op, jnp.logical_not(do_writeback)), 0, new_sz
                )
                pltpu.make_async_copy(
                    vmem_src.at[b, pl.ds(src_vmem_off, sz)],
                    kv_out_ref_flat.at[pl.ds(dst_hbm_off, sz)],
                    sem,
                ).start()

    def wait_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        _, _, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        sem = self.sem_recvs.at[slot]
        wait_lanes = schedule_ref.total_wait_kv_in[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)

        assert self.window_ref is not None
        vmem_dst: Any = self.window_ref.at[slot]
        vmem_u32 = vmem_dst.bitcast(jnp.uint32)
        flat_dst = vmem_u32.reshape((-1, 128))
        pltpu.make_async_copy(
            flat_dst.at[pl.ds(0, wait_lanes), :],
            flat_dst.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()

    def wait_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        _, _, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        sem = self.sem_sends.at[slot]
        wait_lanes = schedule_ref.total_wait_kv_out[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)

        assert self.window_ref is not None
        vmem_src: Any = self.window_ref.at[slot]
        vmem_u32 = vmem_src.bitcast(jnp.uint32)
        flat_src = vmem_u32.reshape((-1, 128))
        pltpu.make_async_copy(
            flat_src.at[pl.ds(0, wait_lanes), :],
            flat_src.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BatchingORef(_BypassRef):
    """Handles normalizing and storing the final attention output."""

    cfgs: configs.RpaConfigs = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool = False,
        cfgs: configs.RpaConfigs | None = None,
        **kwargs,
    ):
        assert cfgs is not None
        assert buffer_type == pltpu.BufferType.OUTPUT
        return super().create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            cfgs=cfgs,
            **kwargs,
        )

    def copy_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # dst_ref: (o_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        o_hbm, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        assert self.window_ref is not None
        sem = self.sem_sends.at[slot]
        vmem_src = cast(jax.Ref, self.window_ref.at[slot])

        # is_last_k stride: batch size
        for b in range(self.cfgs.batch_size):
            is_last_k = schedule_ref.is_last_k[block_idx, b] == 1
            q_src, q_sz = schedule_ref.get_dma_q(block_idx, b)
            sz = jnp.where(
                jnp.logical_or(is_no_op, jnp.logical_not(is_last_k)), 0, q_sz
            )
            pltpu.make_async_copy(
                vmem_src.at[b, :, pl.ds(0, sz)],
                o_hbm.at[:, pl.ds(q_src, sz)],
                sem,
            ).start()

    def wait_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # dst_ref: (o_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        o_hbm, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        sem = self.sem_sends.at[slot]
        wait_lanes = schedule_ref.total_wait_o_out[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)

        ref_u32 = o_hbm.bitcast(jnp.uint32)
        flat_ref = ref_u32.reshape((-1, 128))
        pltpu.make_async_copy(
            flat_ref.at[pl.ds(0, wait_lanes), :],
            flat_ref.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BatchingLSERef(_BypassRef):
    """Handles writing LSE values to HBM, overlapped with compute via
    multiple buffering."""

    cfgs: configs.RpaConfigs = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool = False,
        cfgs: configs.RpaConfigs | None = None,
        **kwargs,
    ):
        assert cfgs is not None
        assert buffer_type == pltpu.BufferType.OUTPUT
        return super().create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            cfgs=cfgs,
            **kwargs,
        )

    def copy_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # dst_ref: (lse_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        lse_hbm, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        assert self.window_ref is not None
        sem = self.sem_sends.at[slot]
        vmem_src = cast(jax.Ref, self.window_ref.at[slot])

        for b in range(self.cfgs.batch_size):
            is_last_k = schedule_ref.is_last_k[block_idx, b] == 1
            q_src, q_sz = schedule_ref.get_dma_q(block_idx, b)
            q_sz = jnp.where(
                jnp.logical_or(is_no_op, jnp.logical_not(is_last_k)), 0, q_sz
            )
            pltpu.make_async_copy(
                vmem_src.at[b, :, pl.ds(0, q_sz)],
                lse_hbm.at[:, pl.ds(q_src, q_sz)],
                sem,
            ).start()

    def wait_out(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        lse_hbm, schedule_ref = self.dst_ref
        assert self.sem_sends is not None
        sem = self.sem_sends.at[slot]
        wait_lanes = schedule_ref.total_wait_lse_out[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)
        # wait_lanes = pl.multiple_of(wait_lanes, 8)

        ref_u32 = lse_hbm.bitcast(jnp.uint32)
        flat_ref = ref_u32.reshape((-1, 128))
        pltpu.make_async_copy(
            flat_ref.at[pl.ds(0, wait_lanes), :],
            flat_ref.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BatchingQRef(_BypassRef):
    """Handles fetching Q blocks using precomputed metadata."""

    cfgs: configs.RpaConfigs = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool = False,
        cfgs: configs.RpaConfigs | None = None,
        **kwargs,
    ):
        assert cfgs is not None
        assert buffer_type == pltpu.BufferType.INPUT
        return super().create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            cfgs=cfgs,
            **kwargs,
        )

    def copy_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        # src_ref: (q_hbm, schedule_ref)
        is_no_op, block_idx = _step_guard(step, total_steps)
        q_hbm, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        sem = self.sem_recvs.at[slot]
        vmem_dst = cast(jax.Ref, self.window_ref.at[slot])

        for b in range(self.cfgs.batch_size):
            q_src, q_sz = schedule_ref.get_dma_q(block_idx, b)
            sz = jnp.where(is_no_op, 0, q_sz)
            pltpu.make_async_copy(
                q_hbm.at[:, pl.ds(q_src, sz)],
                vmem_dst.at[b, :, pl.ds(0, sz)],
                sem,
            ).start()

    def wait_in(
        self,
        step: int | jax.Array,
        slot: int | jax.Array,
        total_steps: int | jax.Array,
    ):
        is_no_op, block_idx = _step_guard(step, total_steps)
        _, schedule_ref = self.src_ref
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]
        wait_lanes = schedule_ref.total_wait_q_in[block_idx]
        wait_lanes = jnp.where(is_no_op, 0, wait_lanes)

        vmem_u32 = vmem_dst.bitcast(jnp.uint32)
        flat_vmem = vmem_u32.reshape((-1, 128))
        pltpu.make_async_copy(
            flat_vmem.at[pl.ds(0, wait_lanes), :],
            flat_vmem.at[pl.ds(0, wait_lanes), :],
            sem,
        ).wait()
