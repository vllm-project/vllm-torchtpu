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
# Provenance: model-owned copy of
# src/vllm_torchtpu/kernels/experimental/batched_rpa/bref_override.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   473dda4acce94f0d133b73352ede6c9f9819a7f2).
#   Owned by models/qwen4_exp from this copy on.
import abc
import dataclasses
import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ...kernels.batched_rpa import configs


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
        # src_ref: (kv_cache_hbm, new_kv_hbm, schedule_ref[, page_indices_ref])
        is_no_op, block_idx = _step_guard(step, total_steps)
        if len(self.src_ref) == 4:
            kv_cache_hbm, new_kv_hbm, schedule_ref, page_indices_ref = self.src_ref
        else:
            kv_cache_hbm, new_kv_hbm, schedule_ref = self.src_ref
            page_indices_ref = None
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        sem = self.sem_recvs.at[slot]
        vmem_dst_lane = cast(jax.Ref, self.window_ref.at[slot])
        num_lanes = pltpu.get_tpu_info().num_lanes
        for b in range(self.cfgs.batch_size):
            for i in range(self.cfgs.bkv_p_cache):
                p_idx, dst_off, sz = schedule_ref.get_dma_kv_cache(block_idx, b, i)
                hbm_p_idx = (
                    page_indices_ref[p_idx] if page_indices_ref is not None else p_idx
                )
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
        if len(self.dst_ref) == 4:
            kv_out_ref, _, schedule_ref, page_indices_ref = self.dst_ref
        else:
            kv_out_ref, _, schedule_ref = self.dst_ref
            page_indices_ref = None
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
                raw_p_idx = encoded_dst_hbm_off >> self.cfgs.serve.page_size_log2
                hbm_p_idx = (
                    page_indices_ref[raw_p_idx]
                    if page_indices_ref is not None
                    else raw_p_idx
                )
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
        schedule_ref = self.src_ref[2]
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
        schedule_ref = self.dst_ref[2]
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
        # src_ref: (kv_cache_hbm, new_kv_hbm, schedule_ref[, page_indices_ref])
        is_no_op, block_idx = _step_guard(step, total_steps)
        if len(self.src_ref) == 4:
            kv_cache_hbm, new_kv_hbm, schedule_ref, page_indices_ref = self.src_ref
        else:
            kv_cache_hbm, new_kv_hbm, schedule_ref = self.src_ref
            page_indices_ref = None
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

        page_size = self.cfgs.serve.page_size
        last_index = self.cfgs.serve.num_page_indices - 1
        for b in range(self.cfgs.batch_size):
            if (
                self.cfgs.serve.compact_kv_schedule
                and self.cfgs.serve.kv_fetch_mode == "fast"
            ):
                # VLLM_TPU_QSA_DECODE_RPA_FETCH=fast: full tiles issue
                # page_size tokens per page without per-page clamps/clips;
                # partial tiles issue full pages, one tail DMA, and skip empty
                # pages. Empty tiles (and no-op steps) issue nothing.
                pages = self.cfgs.bkv_p_cache
                if page_indices_ref is not None:
                    p0 = schedule_ref.dma_kv_cache[block_idx, b, 0, 0]
                    tokens = schedule_ref.dma_kv_cache[block_idx, b, 0, 2]
                    tokens = jnp.where(is_no_op, 0, tokens)
                    full = tokens == pages * page_size

                    def _full_tile(b=b, p0=p0, pages=pages):
                        row = page_indices_ref.at[pl.ds(p0, pages)]
                        for i in range(pages):
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[
                                    pl.ds(row[i] * page_size, page_size)
                                ],
                                vmem_dst.at[b, pl.ds(i * page_size, page_size)],
                                sem,
                            ).start()

                    pl.when(full)(_full_tile)

                    n_full = tokens // page_size
                    rem = tokens - n_full * page_size
                    in_range = (p0 + (pages - 1)) <= last_index
                    partial = jnp.logical_not(full) & (tokens > 0) & in_range

                    @pl.when(partial)
                    def _partial_tile(
                        b=b, p0=p0, pages=pages, n_full=n_full, rem=rem
                    ):
                        row = page_indices_ref.at[pl.ds(p0, pages)]
                        for i in range(pages):

                            @pl.when(i < n_full)
                            def _issue_page(i=i):
                                pltpu.make_async_copy(
                                    kv_cache_hbm_flat.at[
                                        pl.ds(row[i] * page_size, page_size)
                                    ],
                                    vmem_dst.at[b, pl.ds(i * page_size, page_size)],
                                    sem,
                                ).start()

                        @pl.when(rem > 0)
                        def _tail(n_full=n_full, rem=rem):
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[
                                    pl.ds(row[n_full] * page_size, rem)
                                ],
                                vmem_dst.at[b, pl.ds(n_full * page_size, rem)],
                                sem,
                            ).start()

                    @pl.when(
                        jnp.logical_not(full) & (tokens > 0) & jnp.logical_not(in_range)
                    )
                    def _per_page(b=b, p0=p0, tokens=tokens, pages=pages):
                        for i in range(pages):
                            sz = jnp.clip(tokens - i * page_size, 0, page_size)
                            p_idx = jnp.minimum(p0 + i, last_index) if i else p0
                            src_off = page_indices_ref[p_idx] * page_size
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                                vmem_dst.at[b, pl.ds(i * page_size, sz)],
                                sem,
                            ).start()
                else:
                    tokens = schedule_ref.dma_kv_cache[
                        block_idx, b, self.cfgs.kv_schedule_entries - 1, 2
                    ]
                    tokens = jnp.where(is_no_op, 0, tokens)
                    full = tokens == pages * page_size

                    def _full_tile_resolved(b=b, pages=pages):
                        for i in range(pages):
                            p_idx = schedule_ref.dma_kv_cache[
                                block_idx, b, i // 3, i % 3
                            ]
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[
                                    pl.ds(p_idx * page_size, page_size)
                                ],
                                vmem_dst.at[b, pl.ds(i * page_size, page_size)],
                                sem,
                            ).start()

                    pl.when(full)(_full_tile_resolved)

                    n_full = tokens // page_size
                    rem = tokens - n_full * page_size
                    partial = jnp.logical_not(full) & (tokens > 0)

                    @pl.when(partial)
                    def _partial_tile_resolved(
                        b=b, pages=pages, n_full=n_full, rem=rem
                    ):
                        for i in range(pages):

                            @pl.when(i < n_full)
                            def _issue_page_resolved(i=i):
                                p_idx = schedule_ref.dma_kv_cache[
                                    block_idx, b, i // 3, i % 3
                                ]
                                pltpu.make_async_copy(
                                    kv_cache_hbm_flat.at[
                                        pl.ds(p_idx * page_size, page_size)
                                    ],
                                    vmem_dst.at[b, pl.ds(i * page_size, page_size)],
                                    sem,
                                ).start()

                        @pl.when(rem > 0)
                        def _tail_resolved(n_full=n_full, rem=rem):
                            p_idx = schedule_ref.dma_kv_cache[
                                block_idx, b, n_full // 3, n_full % 3
                            ]
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[pl.ds(p_idx * page_size, rem)],
                                vmem_dst.at[b, pl.ds(n_full * page_size, rem)],
                                sem,
                            ).start()
            elif self.cfgs.serve.compact_kv_schedule:
                # Compact schedule: resolved physical page IDs packed into
                # (i // 3, i % 3) and total tile tokens in the last slot; pages
                # are full except the last nonempty one.
                if page_indices_ref is not None:
                    p0 = schedule_ref.dma_kv_cache[block_idx, b, 0, 0]
                    tokens = schedule_ref.dma_kv_cache[block_idx, b, 0, 2]
                    tokens = jnp.where(is_no_op, 0, tokens)

                    def compact_pages(lo, hi, b=b, p0=p0, tokens=tokens):
                        for i in range(lo, hi):
                            sz = jnp.clip(tokens - i * page_size, 0, page_size)
                            p_idx = jnp.minimum(p0 + i, last_index) if i else p0
                            src_off = page_indices_ref[p_idx] * page_size
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                                vmem_dst.at[b, pl.ds(i * page_size, sz)],
                                sem,
                            ).start()
                else:
                    tokens = schedule_ref.dma_kv_cache[
                        block_idx, b, self.cfgs.kv_schedule_entries - 1, 2
                    ]
                    tokens = jnp.where(is_no_op, 0, tokens)

                    def compact_pages(lo, hi, b=b, tokens=tokens):
                        for i in range(lo, hi):
                            sz = jnp.clip(tokens - i * page_size, 0, page_size)
                            p_idx = schedule_ref.dma_kv_cache[
                                block_idx, b, i // 3, i % 3
                            ]
                            src_off = p_idx * page_size
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                                vmem_dst.at[b, pl.ds(i * page_size, sz)],
                                sem,
                            ).start()

                group = self.cfgs.serve.kv_skip_group
                pages = self.cfgs.bkv_p_cache
                if not group:
                    compact_pages(0, pages)
                else:
                    # A group past the tile's last token would only issue
                    # zero-size DMAs; the wait counts bytes, so skipping them
                    # changes nothing it waits for.
                    for lo in range(0, pages, group):
                        hi = min(lo + group, pages)
                        pl.when(tokens > lo * page_size)(
                            functools.partial(compact_pages, lo, hi)
                        )
            elif not self.cfgs.serve.lean_kv_fetch:
                for i in range(self.cfgs.bkv_p_cache):
                    p_idx, dst_off, sz = schedule_ref.get_dma_kv_cache(block_idx, b, i)
                    sz = jnp.where(is_no_op, 0, sz)
                    hbm_p_idx = (
                        page_indices_ref[p_idx]
                        if page_indices_ref is not None
                        else p_idx
                    )
                    src_off = hbm_p_idx * page_size
                    pltpu.make_async_copy(
                        kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                        vmem_dst.at[b, pl.ds(dst_off, sz)],
                        sem,
                    ).start()
            else:
                # Lean per-page fetch: pages land at i * page_size, so dst_off
                # does not need to be loaded from SMEM.
                p0 = None
                if page_indices_ref is not None:
                    p0 = schedule_ref.dma_kv_cache[block_idx, b, 0, 0]

                    def lean_fetch(b=b, p0=p0):
                        for i in range(self.cfgs.bkv_p_cache):
                            sz = schedule_ref.dma_kv_cache[block_idx, b, i, 2]
                            sz = jnp.where(is_no_op, 0, sz)
                            p_idx = jnp.minimum(p0 + i, last_index) if i else p0
                            src_off = page_indices_ref[p_idx] * page_size
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                                vmem_dst.at[b, pl.ds(i * page_size, sz)],
                                sem,
                            ).start()
                else:

                    def lean_fetch(b=b):
                        for i in range(self.cfgs.bkv_p_cache):
                            p_idx = schedule_ref.dma_kv_cache[block_idx, b, i, 0]
                            sz = schedule_ref.dma_kv_cache[block_idx, b, i, 2]
                            sz = jnp.where(is_no_op, 0, sz)
                            src_off = p_idx * page_size
                            pltpu.make_async_copy(
                                kv_cache_hbm_flat.at[pl.ds(src_off, sz)],
                                vmem_dst.at[b, pl.ds(i * page_size, sz)],
                                sem,
                            ).start()

                if not self.cfgs.serve.fast_kv_fetch:
                    lean_fetch()
                else:
                    # The fetch is bound by scalar work per DMA. A full tile
                    # (its last page is full, so every page is) moves page_size
                    # tokens per page: no size loads or selects. Other tiles
                    # take the lean path.
                    pages = self.cfgs.bkv_p_cache
                    last = schedule_ref.dma_kv_cache[block_idx, b, pages - 1, 2]
                    full = (last == page_size) & jnp.logical_not(is_no_op)

                    if page_indices_ref is not None:

                        @pl.when(full)
                        def _full_tile(b=b, p0=p0, pages=pages):
                            row = page_indices_ref.at[pl.ds(p0, pages)]
                            for i in range(pages):
                                pltpu.make_async_copy(
                                    kv_cache_hbm_flat.at[
                                        pl.ds(row[i] * page_size, page_size)
                                    ],
                                    vmem_dst.at[b, pl.ds(i * page_size, page_size)],
                                    sem,
                                ).start()
                    else:

                        @pl.when(full)
                        def _full_tile(b=b, pages=pages):
                            for i in range(pages):
                                p_idx = schedule_ref.dma_kv_cache[block_idx, b, i, 0]
                                pltpu.make_async_copy(
                                    kv_cache_hbm_flat.at[
                                        pl.ds(p_idx * page_size, page_size)
                                    ],
                                    vmem_dst.at[b, pl.ds(i * page_size, page_size)],
                                    sem,
                                ).start()

                    pl.when(jnp.logical_not(full))(lean_fetch)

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
        if self.cfgs.serve.read_only_cache:
            return
        is_no_op, block_idx = _step_guard(step, total_steps)
        if len(self.dst_ref) == 4:
            kv_out_ref, _, schedule_ref, page_indices_ref = self.dst_ref
        else:
            kv_out_ref, _, schedule_ref = self.dst_ref
            page_indices_ref = None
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
                encoded_dst_hbm_off = dma_entry.wb_hbm[...]
                src_vmem_off = dma_entry.wb_vmem[...]
                new_sz = dma_entry.wb_val
                if page_indices_ref is not None:
                    global_p_idx = encoded_dst_hbm_off >> self.cfgs.serve.page_size_log2
                    p_off = encoded_dst_hbm_off & self.cfgs.serve.page_size_mask
                    dst_hbm_off = (
                        page_indices_ref[global_p_idx] << self.cfgs.serve.page_size_log2
                    ) | p_off
                else:
                    dst_hbm_off = encoded_dst_hbm_off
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
        schedule_ref = self.src_ref[2]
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
        if self.cfgs.serve.read_only_cache:
            return
        is_no_op, block_idx = _step_guard(step, total_steps)
        schedule_ref = self.dst_ref[2]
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


@dataclasses.dataclass(frozen=True)
class SelectionFetch:
    """Fetches each lane-tile's selection words into a slot of VMEM.

    ``selection_hbm`` is [sequences * tiles_per_seq, bkv // 128, 128]: tile
    ``k`` of sequence ``s`` is row ``s * tiles_per_seq + k``. ``window`` is
    [NUM_INPUT_SLOTS, batch, bkv // 128, 128] and ``sems`` one DMA semaphore a
    slot. With selection_word_rows both carry a unit dim before the last
    ([..., bkv // 128, 1, 128]); the copies are the same. A lane with no task
    (s_idx -1) fetches nothing.
    """

    selection_hbm: jax.Ref
    schedule_ref: Any
    window: jax.Ref
    sems: jax.Ref
    tiles_per_seq: int
    cfgs: configs.RpaConfigs

    def _lane_rows(self, block_idx, b, is_no_op):
        s_idx = self.schedule_ref.s_idx[block_idx, b]
        rows = jnp.where(jnp.logical_or(is_no_op, s_idx < 0), 0, 1)
        tile = jnp.maximum(s_idx, 0) * self.tiles_per_seq
        return tile + self.schedule_ref.k_idx[block_idx, b], rows

    def copy_in(self, step, slot, total_steps):
        is_no_op, block_idx = _step_guard(step, total_steps)
        for b in range(self.cfgs.batch_size):
            tile, rows = self._lane_rows(block_idx, b, is_no_op)
            pltpu.make_async_copy(
                self.selection_hbm.at[pl.ds(tile, rows)],
                self.window.at[slot, pl.ds(b, rows)],
                self.sems.at[slot],
            ).start()

    def wait_in(self, step, slot, total_steps):
        # Every copy moves one [bkv // 128, 128] row, so one wait over the
        # lanes that issued covers them all.
        is_no_op, block_idx = _step_guard(step, total_steps)
        rows = 0
        for b in range(self.cfgs.batch_size):
            rows += self._lane_rows(block_idx, b, is_no_op)[1]
        pltpu.make_async_copy(
            self.window.at[slot, pl.ds(0, rows)],
            self.window.at[slot, pl.ds(0, rows)],
            self.sems.at[slot],
        ).wait()
