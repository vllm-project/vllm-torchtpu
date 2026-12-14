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
"""Custom BufferedRef overrides for StreamIndex Top-K kernel."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _step_offset(meta_ref: Any, chunk_idx: int):
    """Flat schedule row where chunk `chunk_idx`'s pipeline steps begin."""
    return sum(meta_ref.num_steps[m] for m in range(chunk_idx))


def _token_window(
    refs: tuple[Any, ...],
    p_id: int | jax.Array,
    chunk_tokens: int,
    *,
    bq_sz: int,
    seq_batch_size: int,
    chunk_idx: int = 0,
):
    """Flat-token rows one pipeline step covers, as (token_start, size)."""
    _, cu_q_lens_ref, meta_ref, start_end_seq_idx_ref = refs
    chunk_start = start_end_seq_idx_ref[2]
    p_id = p_id + _step_offset(meta_ref, chunk_idx)
    seq_idx = meta_ref.batch_tile_idx[p_id]
    lo = jnp.maximum(cu_q_lens_ref[seq_idx], chunk_start)

    if seq_batch_size > 1:
        return lo, seq_batch_size
    token_start = lo + meta_ref.bq_idx[p_id] * bq_sz
    if bq_sz == 1:
        return token_start, 1
    hi = jnp.minimum(cu_q_lens_ref[seq_idx + 1], chunk_start + chunk_tokens)
    return token_start, jnp.maximum(0, jnp.minimum(bq_sz, hi - token_start))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StreamIndexKVBufferedRef(pltpu.BufferedRef):
    """Handles fetching paged KV cache into VMEM buffers across sequence sublanes."""

    bkv_p: int = dataclasses.field(default=1, metadata=dict(static=True))
    page_size_per_kv_packing: int = dataclasses.field(
        default=64, metadata=dict(static=True)
    )
    kv_packing: int = dataclasses.field(default=4, metadata=dict(static=True))
    pages_per_seq: int = dataclasses.field(default=1, metadata=dict(static=True))
    seq_batch_size: int = dataclasses.field(default=1, metadata=dict(static=True))
    chunk_idx: int = dataclasses.field(default=0, metadata=dict(static=True))

    @classmethod
    def create(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        bkv_p: int,
        page_size_per_kv_packing: int,
        kv_packing: int,
        pages_per_seq: int,
        seq_batch_size: int,
        grid_rank: int = 1,
        chunk_idx: int = 0,
    ):
        assert buffer_type == pltpu.BufferType.INPUT
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=grid_rank,
            use_lookahead=use_lookahead,
        )
        return cls(
            bkv_p=bkv_p,
            page_size_per_kv_packing=page_size_per_kv_packing,
            kv_packing=kv_packing,
            pages_per_seq=pages_per_seq,
            seq_batch_size=seq_batch_size,
            chunk_idx=chunk_idx,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    @classmethod
    def input(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_count: int,
        use_lookahead: bool,
        bkv_p: int,
        page_size_per_kv_packing: int,
        kv_packing: int,
        pages_per_seq: int,
        seq_batch_size: int,
        grid_rank: int = 1,
        chunk_idx: int = 0,
        **kwargs: Any,
    ):
        return cls.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            bkv_p=bkv_p,
            page_size_per_kv_packing=page_size_per_kv_packing,
            kv_packing=kv_packing,
            pages_per_seq=pages_per_seq,
            seq_batch_size=seq_batch_size,
            grid_rank=grid_rank,
            chunk_idx=chunk_idx,
        )

    def copy_in(  # pytype: disable=attribute-error
        self,
        src_ref: tuple[jax.Ref, jax.Ref, Any],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        cache_kv_hbm, page_indices_ref, meta_ref = src_ref
        p_id = grid_indices[0] + _step_offset(meta_ref, self.chunk_idx)
        batch_tile_idx = meta_ref.batch_tile_idx[p_id]
        bkv_idx = meta_ref.bkv_idx[p_id]

        assert self.sem_recvs is not None
        assert self.window_ref is not None
        assert isinstance(cache_kv_hbm, jax.Ref)
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error

        reshaped_cache_hbm_ref: Any = (
            cache_kv_hbm.reshape(  # pytype: disable=attribute-error
                cache_kv_hbm.shape[0] * self.page_size_per_kv_packing,
                self.kv_packing,
                cache_kv_hbm.shape[-1],
            )
        )
        max_hbm_pages = reshaped_cache_hbm_ref.shape[0]
        num_page_indices = page_indices_ref.shape[0]
        effective_seq_idx = batch_tile_idx

        for batch_idx in range(self.seq_batch_size):
            kv_p_start = bkv_idx * self.bkv_p
            page_indices_offset = (
                effective_seq_idx + batch_idx
            ) * self.pages_per_seq + kv_p_start
            for i in range(self.bkv_p):
                page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
                safe_page_offset = jnp.minimum(
                    page_indices_ref[page_idx] * self.page_size_per_kv_packing,
                    jnp.maximum(0, max_hbm_pages - self.page_size_per_kv_packing),
                )
                pltpu.make_async_copy(
                    reshaped_cache_hbm_ref.at[
                        pl.ds(safe_page_offset, self.page_size_per_kv_packing)
                    ],
                    vmem_dst.at[  # pytype: disable=attribute-error
                        batch_idx,
                        pl.ds(
                            i * self.page_size_per_kv_packing,
                            self.page_size_per_kv_packing,
                        ),
                    ],
                    sem,
                ).start()

    def wait_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref, Any],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        assert self.is_input
        if not self.is_buffered:
            return
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error
        pltpu.make_async_copy(
            vmem_dst,
            vmem_dst,
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StreamIndexKVSeqAlongLaneBufferedRef(pltpu.BufferedRef):
    """Fetches paged KV cache into VMEM for the SEQ_ALONG_LANE layout.

    The HBM cache is `[total_pages, kv_sublane_groups, kv_packing, page_size]`,
    i.e. one page is a single contiguous block whose minor-most dimension is the
    token (lane) dimension. Gathering `bkv_p` pages into one block therefore
    means writing each page into a *lane* window of the VMEM buffer, instead of
    the sublane window used by the HEAD_ALONG_SUBLANE layout.
    """

    bkv_p: int = dataclasses.field(default=1, metadata=dict(static=True))
    page_size: int = dataclasses.field(default=128, metadata=dict(static=True))
    pages_per_seq: int = dataclasses.field(default=1, metadata=dict(static=True))
    seq_batch_size: int = dataclasses.field(default=1, metadata=dict(static=True))
    chunk_idx: int = dataclasses.field(default=0, metadata=dict(static=True))
    # > 0: page-major block [seq_batch, bkv_p * groups, packing, page_size];
    # page i fills sublane groups [i * groups, (i + 1) * groups), one
    # contiguous copy. 0: pages side by side on the lane axis.
    page_major_groups: int = dataclasses.field(default=0, metadata=dict(static=True))

    @classmethod
    def create(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        bkv_p: int,
        page_size: int,
        pages_per_seq: int,
        seq_batch_size: int,
        grid_rank: int = 1,
        chunk_idx: int = 0,
        page_major_groups: int = 0,
    ):
        assert buffer_type == pltpu.BufferType.INPUT
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=grid_rank,
            use_lookahead=use_lookahead,
        )
        return cls(
            page_major_groups=page_major_groups,
            bkv_p=bkv_p,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            seq_batch_size=seq_batch_size,
            chunk_idx=chunk_idx,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    @classmethod
    def input(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_count: int,
        use_lookahead: bool,
        bkv_p: int,
        page_size: int,
        pages_per_seq: int,
        seq_batch_size: int,
        grid_rank: int = 1,
        chunk_idx: int = 0,
        page_major_groups: int = 0,
        **kwargs: Any,
    ):
        return cls.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            bkv_p=bkv_p,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            seq_batch_size=seq_batch_size,
            grid_rank=grid_rank,
            chunk_idx=chunk_idx,
            page_major_groups=page_major_groups,
        )

    def copy_in(  # pytype: disable=attribute-error
        self,
        src_ref: tuple[jax.Ref, jax.Ref, Any],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        cache_kv_hbm, page_indices_ref, meta_ref = src_ref
        p_id = grid_indices[0] + _step_offset(meta_ref, self.chunk_idx)
        batch_tile_idx = meta_ref.batch_tile_idx[p_id]
        bkv_idx = meta_ref.bkv_idx[p_id]

        assert self.sem_recvs is not None
        assert self.window_ref is not None
        assert isinstance(cache_kv_hbm, jax.Ref)
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error

        max_hbm_pages = cache_kv_hbm.shape[0]
        num_page_indices = page_indices_ref.shape[0]
        effective_seq_idx = batch_tile_idx

        for batch_idx in range(self.seq_batch_size):
            kv_p_start = bkv_idx * self.bkv_p
            page_indices_offset = (
                effective_seq_idx + batch_idx
            ) * self.pages_per_seq + kv_p_start
            for i in range(self.bkv_p):
                page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
                safe_page = jnp.minimum(page_indices_ref[page_idx], max_hbm_pages - 1)
                # One page is contiguous in HBM; it lands in lanes
                # [i * page_size, (i + 1) * page_size) of the block. The offset is a
                # compile-time constant and page_size is a multiple of the lane count,
                # so the destination slice is always tile aligned.
                if self.page_major_groups:
                    g = self.page_major_groups
                    dst = vmem_dst.at[  # pytype: disable=attribute-error
                        batch_idx, pl.ds(i * g, g), :, :
                    ]
                else:
                    dst_lane_start = i * self.page_size
                    dst = vmem_dst.at[  # pytype: disable=attribute-error
                        batch_idx,
                        :,
                        :,
                        pl.ds(dst_lane_start, self.page_size),
                    ]
                pltpu.make_async_copy(cache_kv_hbm.at[safe_page], dst, sem).start()

    def wait_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref, Any],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        assert self.is_input
        if not self.is_buffered:
            return
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error
        pltpu.make_async_copy(
            vmem_dst,
            vmem_dst,
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StreamIndexQBufferedRef(pltpu.BufferedRef):
    """Handles fetching query slices into VMEM buffers."""

    bq_sz: int = dataclasses.field(default=16, metadata=dict(static=True))
    seq_batch_size: int = dataclasses.field(default=1, metadata=dict(static=True))
    chunk_tokens: int = dataclasses.field(default=0, metadata=dict(static=True))
    chunk_idx: int = dataclasses.field(default=0, metadata=dict(static=True))

    @classmethod
    def create(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        bq_sz: int,
        chunk_tokens: int,
        seq_batch_size: int = 1,
        grid_rank: int = 1,
        chunk_idx: int = 0,
    ):
        assert buffer_type == pltpu.BufferType.INPUT
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=grid_rank,
            use_lookahead=use_lookahead,
        )
        return cls(
            bq_sz=bq_sz,
            seq_batch_size=seq_batch_size,
            chunk_tokens=chunk_tokens,
            chunk_idx=chunk_idx,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    @classmethod
    def input(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_count: int,
        use_lookahead: bool,
        bq_sz: int,
        chunk_tokens: int,
        seq_batch_size: int = 1,
        grid_rank: int = 1,
        chunk_idx: int = 0,
        **kwargs: Any,
    ):
        return cls.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            bq_sz=bq_sz,
            seq_batch_size=seq_batch_size,
            chunk_tokens=chunk_tokens,
            grid_rank=grid_rank,
            chunk_idx=chunk_idx,
        )

    def copy_in(  # pytype: disable=attribute-error
        self,
        src_ref: tuple[Any, ...],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        q_hbm = src_ref[0]
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error

        q_len_start, total_sz = _token_window(
            src_ref,
            grid_indices[0],
            self.chunk_tokens,
            bq_sz=self.bq_sz,
            seq_batch_size=self.seq_batch_size,
            chunk_idx=self.chunk_idx,
        )

        pltpu.make_async_copy(
            q_hbm.at[pl.ds(q_len_start, total_sz)],
            vmem_dst.at[pl.ds(0, total_sz)],  # pytype: disable=attribute-error
            sem,
        ).start()

    def wait_in(
        self,
        src_ref: tuple[Any, ...],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        assert self.is_input
        if not self.is_buffered:
            return
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_dst: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error
        # Must match copy_in's size exactly or the semaphore never clears.
        _, total_sz = _token_window(
            src_ref,
            grid_indices[0],
            self.chunk_tokens,
            bq_sz=self.bq_sz,
            seq_batch_size=self.seq_batch_size,
            chunk_idx=self.chunk_idx,
        )

        pltpu.make_async_copy(
            vmem_dst.at[pl.ds(0, total_sz)],
            vmem_dst.at[pl.ds(0, total_sz)],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StreamIndexOBufferedRef(pltpu.BufferedRef):
    """Handles scattering computed Top-K scores back to HBM."""

    bq_sz: int = dataclasses.field(default=16, metadata=dict(static=True))
    num_sublanes: int = dataclasses.field(default=1, metadata=dict(static=True))
    seq_batch_size: int = dataclasses.field(default=1, metadata=dict(static=True))
    chunk_idx: int = dataclasses.field(default=0, metadata=dict(static=True))

    @classmethod
    def create(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        bq_sz: int,
        num_sublanes: int,
        seq_batch_size: int = 1,
        grid_rank: int = 1,
        chunk_idx: int = 0,
    ):
        assert buffer_type == pltpu.BufferType.OUTPUT
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=grid_rank,
            use_lookahead=use_lookahead,
        )
        return cls(
            bq_sz=bq_sz,
            num_sublanes=num_sublanes,
            seq_batch_size=seq_batch_size,
            chunk_idx=chunk_idx,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    @classmethod
    def output(  # pytype: disable=signature-mismatch
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: Any,
        buffer_count: int,
        use_lookahead: bool,
        bq_sz: int,
        num_sublanes: int,
        seq_batch_size: int = 1,
        grid_rank: int = 1,
        chunk_idx: int = 0,
        **kwargs: Any,
    ):
        return cls.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=pltpu.BufferType.OUTPUT,
            buffer_count=buffer_count,
            use_lookahead=use_lookahead,
            bq_sz=bq_sz,
            num_sublanes=num_sublanes,
            seq_batch_size=seq_batch_size,
            grid_rank=grid_rank,
            chunk_idx=chunk_idx,
        )

    def copy_out(  # pytype: disable=attribute-error
        self,
        dst_ref: tuple[Any, ...],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        scores_hbm, _, meta_ref, start_end_seq_idx_ref = dst_ref
        bkv_idx = meta_ref.bkv_idx[
            grid_indices[0] + _step_offset(meta_ref, self.chunk_idx)
        ]

        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_src: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error

        token_start, total_sz = _token_window(
            dst_ref,
            grid_indices[0],
            scores_hbm.shape[0],
            bq_sz=self.bq_sz,
            seq_batch_size=self.seq_batch_size,
            chunk_idx=self.chunk_idx,
        )
        # HBM scores hold one chunk, so rebase the write onto the chunk's start.
        dst_start = token_start - start_end_seq_idx_ref[2]
        sublane_start = bkv_idx * self.num_sublanes

        pltpu.make_async_copy(
            self._unpadded_slice(vmem_src, total_sz),
            scores_hbm.at[
                pl.ds(dst_start, total_sz),
                pl.ds(sublane_start, self.num_sublanes),
            ],
            sem,
        ).start()

    def wait_out(
        self,
        dst_ref: tuple[Any, ...],
        grid_indices: tuple[int | jax.Array, ...],
    ):
        assert self.is_output
        if not self.is_buffered:
            return
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_src: Any = self.window_ref.at[slot]  # pytype: disable=attribute-error

        # Must match copy_out's size exactly or the semaphore never clears.
        _, total_sz = _token_window(
            dst_ref,
            grid_indices[0],
            dst_ref[0].shape[0],
            bq_sz=self.bq_sz,
            seq_batch_size=self.seq_batch_size,
            chunk_idx=self.chunk_idx,
        )

        unpadded_src = self._unpadded_slice(vmem_src, total_sz)
        pltpu.make_async_copy(unpadded_src, unpadded_src, sem).wait()

    def _unpadded_slice(self, vmem_src: Any, total_sz: int | jax.Array):
        """Slices out valid tokens and unpadded sublanes (`num_sublanes`).

        The buffer may give each token more rows (`score_pitch`) than it copies out,
        so that the kernel's sublane-strided stores into it stay free of bank
        conflicts.

        Args:
          vmem_src: one [tokens, rows per token, 128] buffer slot.
          total_sz: number of tokens copied out.
        """
        return vmem_src.at[pl.ds(0, total_sz), pl.ds(0, self.num_sublanes)]


@dataclasses.dataclass(frozen=True)
class StreamIndexDecodeRing:
    """Copies of the packed decode pass's manual pipeline (TPU_STREAMIDX_DECODE_RING).

    The page-major KV blocks cycle through `kv_ring` and the score blocks through
    `scores_ring`. The kernel issues both kinds of copies without a branch, in the
    block that holds the MXU and head-sum work: a copy past the last step moves
    nothing, so the copies need no condition of their own.
    """

    kv_ring: Any  # VMEM [slots, 1, bkv_p * groups, kv_packing, page_size]
    kv_sems: Any  # DMA semaphores [slots]
    scores_ring: Any  # VMEM [score_slots, bq_sz, score_pitch, 128]
    scores_sems: Any  # DMA semaphores [score_slots]
    bkv_p: int
    groups: int
    pages_per_seq: int
    bq_sz: int
    num_sublanes: int
    chunk_idx: int
    # step -> whether it scores its whole block. A step that does not scores
    # only the block's first half (it holds every local key of the step's
    # request): only that half's pages are copied in, and its scores come from
    # `scores_half_ring`, [score_slots, bq_sz, num_sublanes / 2, 128]. None:
    # every step is whole.
    whole_block: Any = None
    scores_half_ring: Any = None

    def copy_kv_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref, Any],
        p_id: int | jax.Array,
        slot: int | jax.Array,
        enabled: jax.Array,
    ):
        """Starts the page copies of step `p_id` into `slot`; empty unless `enabled`."""
        cache_kv_hbm, page_indices_ref, meta_ref = src_ref
        num_steps = meta_ref.num_steps[self.chunk_idx]
        p_id = jnp.minimum(p_id, num_steps - 1)
        whole = True if self.whole_block is None else self.whole_block(p_id)
        p_id = p_id + _step_offset(meta_ref, self.chunk_idx)
        page_indices_offset = (
            meta_ref.batch_tile_idx[p_id] * self.pages_per_seq
            + meta_ref.bkv_idx[p_id] * self.bkv_p
        )
        max_hbm_pages = cache_kv_hbm.shape[0]
        num_page_indices = page_indices_ref.shape[0]
        cache_rows = cache_kv_hbm.reshape(
            max_hbm_pages * self.groups, *cache_kv_hbm.shape[2:]
        )
        sem = self.kv_sems.at[slot]
        for i in range(self.bkv_p):
            on = enabled
            if self.whole_block is not None and i >= self.bkv_p // 2:
                on = on & whole
            groups = jnp.where(on, self.groups, 0)
            page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
            safe_page = jnp.minimum(page_indices_ref[page_idx], max_hbm_pages - 1)
            pltpu.make_async_copy(
                cache_rows.at[pl.ds(safe_page * self.groups, groups)],
                self.kv_ring.at[slot, 0, pl.ds(i * self.groups, groups)],
                sem,
            ).start()

    def wait_kv_in(self, slot: int | jax.Array, p_id: jax.Array | None = None):
        """Waits for step `p_id`'s page copies into `slot`."""
        block = self.kv_ring.at[slot]
        sem = self.kv_sems.at[slot]
        if self.whole_block is None:
            pltpu.make_async_copy(block, block, sem).wait()
            return
        half = block.at[:, pl.ds(0, self.bkv_p // 2 * self.groups)]
        whole = self.whole_block(p_id)
        pl.when(whole)(lambda: pltpu.make_async_copy(block, block, sem).wait())
        pl.when(jnp.logical_not(whole))(
            lambda: pltpu.make_async_copy(half, half, sem).wait()
        )

    def _scores_block(
        self,
        dst_ref: tuple[Any, ...],
        p_id: jax.Array,
        slot: int | jax.Array,
        enabled: bool | jax.Array | None = None,
        half: bool = False,
    ):
        """(VMEM source, HBM destination) of step `p_id`'s scores: the whole
        block's, or with `half` its first half's from `scores_half_ring`.

        Both are empty when `enabled` is false.
        """
        scores_hbm, _, meta_ref, start_end_seq_idx_ref = dst_ref
        token_start, total_sz = _token_window(
            dst_ref,
            p_id,
            scores_hbm.shape[0],
            bq_sz=self.bq_sz,
            seq_batch_size=1,
            chunk_idx=self.chunk_idx,
        )
        if enabled is not None:
            total_sz = jnp.where(enabled, total_sz, 0)
        bkv_idx = meta_ref.bkv_idx[p_id + _step_offset(meta_ref, self.chunk_idx)]
        rows = self.num_sublanes // 2 if half else self.num_sublanes
        ring = self.scores_half_ring if half else self.scores_ring
        src = ring.at[slot, pl.ds(0, total_sz), pl.ds(0, rows)]
        dst = scores_hbm.at[
            pl.ds(token_start - start_end_seq_idx_ref[2], total_sz),
            pl.ds(bkv_idx * self.num_sublanes, rows),
        ]
        return src, dst

    def _by_width(self, p_id: jax.Array, fn):
        """Runs fn(half) for step `p_id`'s width (fn(False) when all are whole)."""
        if self.whole_block is None:
            fn(False)
            return
        whole = self.whole_block(p_id)
        pl.when(whole)(lambda: fn(False))
        pl.when(jnp.logical_not(whole))(lambda: fn(True))

    def copy_scores_out(
        self,
        dst_ref: tuple[Any, ...],
        p_id: jax.Array,
        slot: int | jax.Array,
        enabled: bool | jax.Array,
    ):
        """Starts the score copy of step `p_id` from `slot`; empty unless `enabled`."""
        p_id = jnp.maximum(p_id, 0)

        def start(half):
            src, dst = self._scores_block(dst_ref, p_id, slot, enabled, half)
            pltpu.make_async_copy(src, dst, self.scores_sems.at[slot]).start()

        self._by_width(p_id, start)

    def wait_scores_out(
        self, dst_ref: tuple[Any, ...], p_id: jax.Array, slot: int | jax.Array
    ):
        def wait(half):
            src, _ = self._scores_block(dst_ref, p_id, slot, half=half)
            pltpu.make_async_copy(src, src, self.scores_sems.at[slot]).wait()

        self._by_width(p_id, wait)
