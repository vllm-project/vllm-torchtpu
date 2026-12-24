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

import dataclasses
import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import config


def granule_view(
    ref: jax.Ref, leading_shape: tuple[int, ...], width: int | None = None
) -> jax.Ref:
    """View `ref` as uint32 granules of `width` words (default: one lane row).

    The state refs below pass `_granule_width`; the experimental GDN PCP
    kernel (`gdn_pcp_fused/pcp_wrapper.py`) uses the one-lane-row default.
    Mosaic reshapes a VMEM ref only while its minor tiled dimension stays
    put, so a state whose last axis is wider than one lane row (OLMo 3.5's
    d_v = 512) must keep that axis as the granule width.
    """
    if width is None:
        width = pltpu.get_tpu_info().num_lanes
    return ref.bitcast(jnp.uint32).reshape(*leading_shape, -1, 1, width)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ConvWeightsRef:
    weight: Any
    bias: Any | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GDNWeightsRef:
    a_log: Any
    dt_bias: Any
    # [1, v_head_dim] gated-norm weight (`GDNConfig.gated_norm`).
    norm: Any | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightRefs:
    conv: ConvWeightsRef
    gdn: GDNWeightsRef


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class OutProjRefs:
    """The FP8 output projection the single launch applies to its rows."""

    weight: Any  # [num_v_heads * v_head_dim, out_size] float8_e4m3fn
    scale: Any  # [1, out_size] float32: one quant block spans the contraction


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class InProjRefs:
    """The FP8 input projection the single launch computes its raw rows with."""

    lhs: Any  # [batch, k] bf16: the projection's input
    weight: Any  # [k, width] float8_e4m3fn
    scale: Any  # [1, k // 512, 1, width] float32: one quant block per 512 rows


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SmemWrapper:
    """Maps physical 1-D data into logical N-D representation."""

    data: Any
    shape: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))

    def _get_pos(self, indices):
        strides = pl.strides_from_shape(self.shape)
        assert len(strides) == len(indices)

        pos = 0
        for stride, idx in zip(strides, indices):
            pos += stride * idx
        return pos

    def __getitem__(self, indices):
        return self.data[self._get_pos(indices)]


@dataclasses.dataclass(frozen=True)
class PackedSmemView:
    """One metadata array inside a packed 1-D SMEM ref (pack_metadata)."""

    data: Any
    offset: int
    shape: tuple[int, ...]
    is_bool: bool

    def __getitem__(self, indices):
        if indices is Ellipsis:
            indices = ()
        elif not isinstance(indices, tuple):
            indices = (indices,)
        assert len(indices) == len(self.shape)
        pos = self.offset
        for stride, idx in zip(pl.strides_from_shape(self.shape), indices):
            pos += stride * idx
        value = self.data[pos]
        return value != 0 if self.is_bool else value


def pack_metadata(metas: Any) -> tuple[jax.Array, Callable[[jax.Ref], Any]]:
    """Packs every array of a pytree of MetadataRefs into one int32 array.

    A kernel copies each SMEM operand in with its own DMA at launch; one
    operand makes that one DMA. Returns the array and the function that
    rebuilds the pytree as views of the packed ref inside the kernel.
    """
    leaves, treedef = jax.tree.flatten(metas)
    layout, offset = [], 0
    for leaf in leaves:
        layout.append((offset, leaf.shape, leaf.dtype == jnp.bool_))
        offset += leaf.size
    packed = jnp.concatenate([jnp.ravel(leaf).astype(jnp.int32) for leaf in leaves])

    def unpack(ref: jax.Ref) -> Any:
        return jax.tree.unflatten(
            treedef,
            [
                PackedSmemView(ref, offset, shape, is_bool)
                for offset, shape, is_bool in layout
            ],
        )

    return packed, unpack


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    num_tiles: Any
    p_id_to_s_idx: SmemWrapper
    p_id_to_r_base: SmemWrapper
    p_id_to_r_size: SmemWrapper
    p_id_is_first_tile: SmemWrapper
    p_id_is_last_tile: SmemWrapper
    s_idx_has_initial_state: Any
    s_idx_to_state_indices: Any
    # Per-sequence state read offset for speculative decoding: the initial
    # state is read from `s_idx_to_state_indices[s] + s_idx_to_read_offset[s]`
    # (the checkpoint of the last accepted token). Zero everywhere without
    # speculative decoding.
    s_idx_to_read_offset: Any
    # Speculative decoding, pooled source only: `[max_seqs, window_size]`
    # source-block index per checkpoint, so checkpoint `t` of sequence `s`
    # lives at block `s_idx_to_ckpt_indices[s, t]`. Independent blocks mean
    # the group need not fit inside one manager block, which is what keeps
    # the pool's block size independent of `window_size`. None without
    # speculative decoding, where the only checkpoint is the slot's own
    # state block (`s_idx_to_state_indices`).
    s_idx_to_ckpt_indices: Any = None
    # Internal prefill checkpoint (PER_SEQ only): the state after batch row
    # s_idx_to_prefill_ckpt_row[s] - 1 (-1 if none) is also written to state
    # block s_idx_to_prefill_ckpt_index[s].
    s_idx_to_prefill_ckpt_row: Any = None
    s_idx_to_prefill_ckpt_index: Any = None

    @classmethod
    def create(
        cls,
        cfgs: config.GDNConfig,
        num_tiles: jax.Array,
        p_id_to_s_idx: jax.Array,
        p_id_to_r_base: jax.Array,
        p_id_to_r_size: jax.Array,
        p_id_is_first_tile: jax.Array,
        p_id_is_last_tile: jax.Array,
        s_idx_has_initial_state: jax.Array,
        s_idx_to_state_indices: jax.Array,
        s_idx_to_read_offset: jax.Array,
        s_idx_to_ckpt_indices: jax.Array | None = None,
        s_idx_to_prefill_ckpt_row: jax.Array | None = None,
        s_idx_to_prefill_ckpt_index: jax.Array | None = None,
    ):
        # NOTE: First dim does not matter when it comes to calculating stride.
        shape = (1, cfgs.seq_tile_size)
        return cls(
            num_tiles=num_tiles,
            p_id_to_s_idx=SmemWrapper(p_id_to_s_idx, shape),
            p_id_to_r_base=SmemWrapper(p_id_to_r_base, shape),
            p_id_to_r_size=SmemWrapper(p_id_to_r_size, shape),
            p_id_is_first_tile=SmemWrapper(p_id_is_first_tile, shape),
            p_id_is_last_tile=SmemWrapper(p_id_is_last_tile, shape),
            s_idx_has_initial_state=s_idx_has_initial_state,
            s_idx_to_state_indices=s_idx_to_state_indices,
            s_idx_to_read_offset=s_idx_to_read_offset,
            s_idx_to_ckpt_indices=s_idx_to_ckpt_indices,
            s_idx_to_prefill_ckpt_row=s_idx_to_prefill_ckpt_row,
            s_idx_to_prefill_ckpt_index=s_idx_to_prefill_ckpt_index,
        )

    def is_prefill_ckpt_tile(self, p_id, idx) -> jax.Array:
        """Returns whether tile (p_id, idx) ends at its prefill checkpoint row.

        The -1 sentinel never matches: tile_end >= 0.
        """
        assert self.s_idx_to_prefill_ckpt_row is not None
        s_idx = self.p_id_to_s_idx[p_id, idx]
        tile_end = self.p_id_to_r_base[p_id, idx] + self.p_id_to_r_size[p_id, idx]
        return tile_end == self.s_idx_to_prefill_ckpt_row[s_idx]

    def __len__(self) -> int:
        return len(jax.tree_util.tree_leaves(self))


@dataclasses.dataclass(frozen=True, kw_only=True)
class BaseBufferedRef(pltpu.BufferedRef):
    cfg: config.GDNConfig = dataclasses.field(metadata=dict(static=True))
    # NOTE: Despite being ref, metadata_ref should be set to static. This is
    # because the memory will be allocated outside of kernel and metadata_ref
    # merely points to the reference.
    metadata_ref: MetadataRef = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        cfg: config.GDNConfig,
        metadata_ref: MetadataRef,
        **fields,
    ):
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=1,
            use_lookahead=use_lookahead,
        )
        return cls(
            cfg=cfg,
            metadata_ref=metadata_ref,
            **fields,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class InBufferedRef(BaseBufferedRef):
    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            r_base = self.metadata_ref.p_id_to_r_base[p_id, idx]
            dma_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            pltpu.make_async_copy(
                src_ref.at[pl.ds(r_base, dma_size)],
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                sem,
            ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            dma_size += self.metadata_ref.p_id_to_r_size[p_id, idx]

        pltpu.make_async_copy(
            vmem_ref.at[0, pl.ds(0, dma_size)],
            vmem_ref.at[0, pl.ds(0, dma_size)],
            sem,
        ).wait()


def raw_block_start(
    metadata_ref: MetadataRef, p_id: jax.Array, rows: int, align: int, total: int
) -> jax.Array:
    """First row of the raw-input row block a tile reads.

    The tile's tokens are rows [r0, r0 + seq_tile_size * chunk_size) of the
    [total, width] input, r0 being its first sequence's base row. The block
    is `rows` rows from r0 rounded down to the HBM row tile (`align`), moved
    back to stay inside the array; `rows` is sized so it still covers the
    tile's tokens.
    """
    r0 = metadata_ref.p_id_to_r_base[p_id, 0]
    start = jnp.minimum((r0 // align) * align, total - rows)
    return pl.multiple_of(start, align)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class RowBlockInBufferedRef(BaseBufferedRef):
    """Raw 2D input: one tile-aligned block of rows and lane-aligned columns
    [column, column + width) of the projection output per tile; the kernel
    places each sequence's rows in VMEM (wrapper._load_raw_rows)."""

    rows: int = dataclasses.field(metadata=dict(static=True))
    align: int = dataclasses.field(metadata=dict(static=True))
    column: int = dataclasses.field(metadata=dict(static=True))
    width: int = dataclasses.field(metadata=dict(static=True))

    def _copy(self, src_ref: jax.Ref, grid_indices, slot):
        assert self.window_ref is not None
        start = raw_block_start(
            self.metadata_ref, grid_indices[0], self.rows, self.align, src_ref.shape[0]
        )
        return pltpu.make_async_copy(
            src_ref.at[pl.ds(start, self.rows), pl.ds(self.column, self.width)],
            cast(jax.Ref, self.window_ref.at[slot]),
            cast(Any, self.sem_recvs).at[slot],
        )

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        self._copy(src_ref, grid_indices, self.current_copy_in_slot).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        self._copy(src_ref, grid_indices, self.current_wait_in_slot).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class OutBufferedRef(BaseBufferedRef):
    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            r_base = self.metadata_ref.p_id_to_r_base[p_id, idx]
            dma_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            pltpu.make_async_copy(
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                dst_ref.at[pl.ds(r_base, dma_size)],
                sem,
            ).start()

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            dma_size += self.metadata_ref.p_id_to_r_size[p_id, idx]

        pltpu.make_async_copy(
            vmem_ref.at[0, pl.ds(0, dma_size)],
            vmem_ref.at[0, pl.ds(0, dma_size)],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class _GranuleStateRef(BaseBufferedRef):
    """Base class for copying per-sequence state between HBM and VMEM.

    Each state block is copied as a list of equal-size chunks ("granules")
    instead of in its real tensor shape (see `granule_view`).

    Two HBM storage modes:
      * Unified pool: conv and recurrent state share one row. `offset` (in
        granules) says where each region starts.
      * Dense: conv and recurrent state are separate tensors; `offset` is 0.
    """

    # Where this state's region starts in a unified-pool row, in granules.
    offset: int = dataclasses.field(default=0, metadata=dict(static=True))

    def _granule_width(self, ref: jax.Ref) -> int:
        """Number of 32-bit words per DMA granule (see `granule_view`).

        fp32 VMEM is tiled (8, 128), and Mosaic only reshapes a VMEM ref if
        its last (lane) axis stays intact. That gives three cases:

          * Unified pool: 128 words (one lane row). Region offsets are in lane
            rows, and `ref` is the KV pool, not the state. The wrapper requires
            d_v == 128 for the unified pool.
          * Dense, last axis of exactly 128 words: one row per granule.
          * Dense, last axis > 128 words: the whole row, since one row already
            spans several tiles. This covers an fp32 recurrent state with
            d_v > 128 (e.g. OLMo 3.5's 512) and the fp32 conv state of every
            dense model, whose last axis is the conv width (q + k + v channels).
            The wrapper rejects a bf16 recurrent state with d_v > 128.
        """
        num_lanes = pltpu.get_tpu_info().num_lanes
        if self.cfg.is_shared:
            return num_lanes
        if ref.shape[-1] > num_lanes:
            return ref.shape[-1]
        return num_lanes

    def _ckpt_state_idx(self, s_idx, ckpt):
        """Source block holding checkpoint `ckpt` of sequence `s_idx`.

        With speculative decoding every checkpoint is an independent
        source block, so the index is looked up rather than derived from a
        base. Without it there is only checkpoint 0, in the slot's own
        state block.
        """
        ckpt_indices = self.metadata_ref.s_idx_to_ckpt_indices
        if ckpt_indices is None:
            return self.metadata_ref.s_idx_to_state_indices[s_idx]
        return ckpt_indices[s_idx, ckpt]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class StateInBufferedRef(_GranuleStateRef):
    """Input buffered ref for the per-sequence initial state (conv / recurrent).

    The VMEM window holds one initial state per sequence in the tile,
    [seq_tile_size, 1, *state_shape], read from the checkpoint of the last
    accepted token (`read_offset`) into position 0 of row `idx`.

    Loads have their own double-buffered window, separate from the stores'
    (`StateOutBufferedRef`), so the load for tile p + 2, issued during step
    p + 1, cannot overwrite the slot that tile p's store is still reading.
    """

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        width = self._granule_width(src_ref)
        vmem_ref = granule_view(vmem_ref, vmem_ref.shape[:2], width)
        src_ref = granule_view(src_ref, src_ref.shape[:1], width)
        num_granules = vmem_ref.shape[2]

        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size = jnp.where(should_read, 1, 0)

            # Resume from the checkpoint of the last accepted token.
            read_ckpt = self.metadata_ref.s_idx_to_read_offset[s_idx]
            state_idx = self._ckpt_state_idx(s_idx, read_ckpt)

            pltpu.make_async_copy(
                src_ref.at[
                    pl.ds(state_idx, dma_size), pl.ds(self.offset, num_granules)
                ],
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                sem,
            ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size += jnp.where(should_read, 1, 0)

        # NOTE: With bounds checks disabled, the self-copy descriptor may
        # nominally exceed the window row; it is never executed, only used
        # to wait for the same number of bytes `copy_in` issued.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class StateOutBufferedRef(_GranuleStateRef):
    """Output buffered ref for the per-sequence state checkpoints.

    The VMEM window holds one state per window position,
    [seq_tile_size, window_size, *state_shape]. After compute the first
    `min(r_size, window_size)` checkpoints are written back, checkpoint `t`
    to its own source block. Without speculative decoding `window_size` is
    1 and this writes the single state back to `state_indices[s]`.

    A PER_SEQ tile that ends at a sequence's prefill checkpoint row also
    writes window position 0 to block `s_idx_to_prefill_ckpt_index[s]`.
    `inner_kernel` leaves every tile's final state in the window, so the
    copy is the same DMA as a last tile's, and `wait_out` counts it with
    the others.
    """

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        width = self._granule_width(dst_ref)
        vmem_ref = granule_view(vmem_ref, vmem_ref.shape[:2], width)
        dst_ref = granule_view(dst_ref, dst_ref.shape[:1], width)
        num_granules = vmem_ref.shape[2]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            # Write one checkpoint per valid window position, starting at the
            # group's base slot. `r_size` never exceeds `window_size` for
            # windowed sequences; the clamp is for PER_SEQ tiles, which hold
            # many tokens but keep only the final state.
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)

            for t in range(self.cfg.window_size):
                should_write = jnp.logical_and(is_last_tile, t < num_ckpts)
                dma_size = jnp.where(should_write, 1, 0)
                state_idx = self._ckpt_state_idx(s_idx, t)
                pltpu.make_async_copy(
                    vmem_ref.at[pl.ds(idx, dma_size), t],
                    dst_ref.at[
                        pl.ds(state_idx, dma_size), pl.ds(self.offset, num_granules)
                    ],
                    sem,
                ).start()

            if self.metadata_ref.s_idx_to_prefill_ckpt_row is not None:
                assert self.cfg.mode == config.GDNMode.PER_SEQ
                assert self.cfg.window_size == 1
                is_ckpt_tile = self.metadata_ref.is_prefill_ckpt_tile(p_id, idx)
                dma_size = jnp.where(is_ckpt_tile, 1, 0)
                # -1 marks a sequence without a checkpoint; clamp so the
                # zero-length DMA below never starts at a negative row.
                ckpt_idx = jnp.maximum(
                    self.metadata_ref.s_idx_to_prefill_ckpt_index[s_idx], 0
                )
                pltpu.make_async_copy(
                    vmem_ref.at[pl.ds(idx, dma_size), 0],
                    dst_ref.at[
                        pl.ds(ckpt_idx, dma_size), pl.ds(self.offset, num_granules)
                    ],
                    sem,
                ).start()

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)
            dma_size += jnp.where(is_last_tile, num_ckpts, 0)
            if self.metadata_ref.s_idx_to_prefill_ckpt_row is not None:
                is_ckpt_tile = self.metadata_ref.is_prefill_ckpt_tile(p_id, idx)
                dma_size += jnp.where(is_ckpt_tile, 1, 0)

        # Each checkpoint moved one window row's worth of bytes; see
        # StateInBufferedRef.wait_in for why this counts them on the typed tile.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


def create_allocs(
    metadata_ref: MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    out_ref: jax.Array,
    conv_state_ref: jax.Array,
    recurrent_state_ref: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[
    InBufferedRef | RowBlockInBufferedRef,
    InBufferedRef | RowBlockInBufferedRef,
    InBufferedRef | RowBlockInBufferedRef,
    StateInBufferedRef,
    StateInBufferedRef,
    OutBufferedRef,
    StateOutBufferedRef,
    StateOutBufferedRef,
]:
    """Allocate the pipeline's buffered refs.

    Returns `(qkv, b, a, conv_in, recurrent_in, out, conv_out, recurrent_out)`.
    Each state has separate input and output windows (one initial state per
    sequence in, one checkpoint per window position out).
    """
    del conv_state_ref, recurrent_state_ref

    qkv_shape = (cfg.seq_tile_size, cfg.chunk_size, 1, cfg.dim_size)
    b_shape = (cfg.seq_tile_size, cfg.chunk_size, 1, cfg.aligned_num_v_heads)
    # Same shape as b under GDN; under KDA the gate is per-channel, so it is
    # d_k times wider (see GDNConfig.gate_dim).
    a_shape = (cfg.seq_tile_size, cfg.chunk_size, 1, cfg.aligned_gate_dim)

    out_shape = (
        cfg.seq_tile_size,
        cfg.chunk_size,
        cfg.num_v_heads,
        cfg.v_head_dim,
    )

    pipeline_mode = pl.Buffered(buffer_count=cfg.num_buffers, use_lookahead=False)

    block_spec_partial = functools.partial(
        pl.BlockSpec,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pipeline_mode,
    )

    qkv_spec = block_spec_partial(block_shape=qkv_shape)
    b_spec = block_spec_partial(block_shape=b_shape)
    a_spec = block_spec_partial(block_shape=a_shape)
    in_buffered_partial = functools.partial(
        InBufferedRef.input,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    if cfg.raw:
        raw_partial = functools.partial(
            RowBlockInBufferedRef.input,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
            rows=cfg.raw_rows,
            align=cfg.raw_align,
        )
        qkv_alloc = raw_partial(
            spec=block_spec_partial(block_shape=(cfg.raw_rows, cfg.raw_width)),
            dtype_or_type=qkv_ref,
            column=0,
            width=cfg.raw_width,
        )
        # b and a share one lane tile of the source; each reads it.
        b_alloc, a_alloc = (
            raw_partial(
                spec=block_spec_partial(block_shape=(cfg.raw_rows, cfg.num_lanes)),
                dtype_or_type=ref,
                column=cfg.raw_ba_column,
                width=cfg.num_lanes,
            )
            for ref in (b_ref, a_ref)
        )
    else:
        qkv_alloc = in_buffered_partial(spec=qkv_spec, dtype_or_type=qkv_ref)
        b_alloc = in_buffered_partial(spec=b_spec, dtype_or_type=b_ref)
        a_alloc = in_buffered_partial(spec=a_spec, dtype_or_type=a_ref)

    out_alloc = OutBufferedRef.output(
        spec=block_spec_partial(block_shape=out_shape),
        dtype_or_type=out_ref,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )

    # Initial state needs only 1 slot per sequence; output holds one
    # checkpoint per window position (1 without speculative decoding).
    conv_shape = (cfg.prev_kernel_size, 1, cfg.dim_size)
    # The window stores the recurrent state as uint32 words; `packing`
    # state values share one word, so it has kq_head_dim // packing rows.
    packing = 4 // jnp.dtype(cfg.dtypes.recurrent_state).itemsize
    recurrent_shape = (
        cfg.num_v_heads,
        cfg.kq_head_dim // packing,
        cfg.v_head_dim,
    )
    state_in_partial = functools.partial(
        StateInBufferedRef.input,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    state_out_partial = functools.partial(
        StateOutBufferedRef.output,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    conv_in_alloc = state_in_partial(
        spec=block_spec_partial(block_shape=(cfg.seq_tile_size, 1, *conv_shape)),
        dtype_or_type=cfg.dtypes.conv_state,
        offset=cfg.conv_hbm_offset,
    )
    recurrent_in_alloc = state_in_partial(
        spec=block_spec_partial(block_shape=(cfg.seq_tile_size, 1, *recurrent_shape)),
        dtype_or_type=jnp.uint32,
        offset=cfg.recurrent_hbm_offset,
    )
    conv_out_alloc = state_out_partial(
        spec=block_spec_partial(
            block_shape=(cfg.seq_tile_size, cfg.window_size, *conv_shape)
        ),
        dtype_or_type=cfg.dtypes.conv_state,
        offset=cfg.conv_hbm_offset,
    )
    recurrent_out_alloc = state_out_partial(
        spec=block_spec_partial(
            block_shape=(cfg.seq_tile_size, cfg.window_size, *recurrent_shape)
        ),
        dtype_or_type=jnp.uint32,
        offset=cfg.recurrent_hbm_offset,
    )

    return (
        qkv_alloc,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    )
