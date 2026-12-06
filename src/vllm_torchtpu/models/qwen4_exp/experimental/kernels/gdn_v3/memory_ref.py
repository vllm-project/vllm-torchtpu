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
# Provenance: copied from src/vllm_torchtpu/kernels/gdn/v3/memory_ref.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import config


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


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightRefs:
    conv: ConvWeightsRef
    gdn: GDNWeightsRef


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


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SlotRows:
    """One layer's row of a per-sequence array stacked for every layer.

    `data` is the [layers * width] stack, `row` an int32 [1] naming the row,
    so every layer's call passes the same stack and indexes its own row.
    """

    data: Any
    row: Any
    width: int = dataclasses.field(metadata=dict(static=True))

    def __getitem__(self, idx):
        return self.data[self.row[0] * self.width + idx]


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
    # TPU_GDN_KERNEL_ZERO_OUT only: the call's query_start_loc and
    # distribution, from which the kernel finds the first output row no
    # kernel writes (see GDNConfig.zero_out_from). None otherwise.
    zero_out_query_start_loc: Any = None
    zero_out_distribution: Any = None
    # Internal prefill checkpoints (VLLM_TPU_MAMBA_TAIL_FOLD), PER_SEQ only:
    # per tile, the source block that receives the state after this tile
    # instead of the sequence's own checkpoint block (0: none). Such a tile
    # also has `p_id_is_last_tile` set, though its sequence goes on. None
    # without internal checkpoints.
    p_id_to_state_override: Any = None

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
        s_idx_to_state_indices: jax.Array | SlotRows,
        s_idx_to_read_offset: jax.Array | SlotRows,
        s_idx_to_ckpt_indices: jax.Array | None = None,
        p_id_to_state_override: jax.Array | None = None,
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
            p_id_to_state_override=(
                None
                if p_id_to_state_override is None
                else SmemWrapper(p_id_to_state_override, shape)
            ),
        )

    def state_override(self, p_id, idx, state_idx):
        """`state_idx`, or the tile's internal checkpoint block if it has one."""
        if self.p_id_to_state_override is None:
            return state_idx
        override = self.p_id_to_state_override[p_id, idx]
        return jnp.where(override > 0, override, state_idx)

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


def qkv_2d_rows(
    metadata_ref: MetadataRef, p_id: jax.Array, idx: int
) -> tuple[jax.Array, jax.Array]:
    """(first row, row count) of one sequence tile's aligned 2D bf16 DMA.

    The rows `[r_base, r_base + r_size)` are widened to whole
    `QKV_2D_ROW_ALIGN`-row tiles, so the tile's rows start `r_base % 16` rows
    into the window. The end, `cdiv(r_base + r_size, 16) * 16`, stays within a
    token count padded to a multiple of 16. Empty tiles move no rows.
    """
    align = config.QKV_2D_ROW_ALIGN
    r_base = metadata_ref.p_id_to_r_base[p_id, idx]
    r_size = metadata_ref.p_id_to_r_size[p_id, idx]
    r_base_aligned = pl.multiple_of((r_base // align) * align, align)
    r_prefix = r_base - r_base_aligned
    dma_rows = pl.multiple_of(
        jnp.where(r_size > 0, pl.cdiv(r_prefix + r_size, align) * align, 0), align
    )
    return r_base_aligned, dma_rows


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class InBufferedRef(BaseBufferedRef):
    # (first lane, lanes) of a [tokens, 1, cols] source this ref streams, for
    # two inputs packed into one array (GDNConfig.ba_packed); None: all.
    lanes: tuple[int, int] | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        if src_ref.ndim == 2:
            # 2D bf16 qkv rows (GDNConfig.qkv_2d): one aligned DMA per tile.
            # A wider source (QKVColumns: the whole qkvz projection) gives up
            # its first dim_size columns, a lane-tile aligned strided DMA.
            cols = (
                ()
                if src_ref.shape[-1] == self.cfg.dim_size
                else (pl.ds(0, self.cfg.dim_size),)
            )
            for idx in range(self.cfg.seq_tile_size):
                row0, dma_rows = qkv_2d_rows(self.metadata_ref, p_id, idx)
                pltpu.make_async_copy(
                    src_ref.at[(pl.ds(row0, dma_rows),) + cols],
                    vmem_ref.at[idx, pl.ds(0, dma_rows)],
                    sem,
                ).start()
            return

        lanes = () if self.lanes is None else (slice(None), pl.ds(*self.lanes))
        for idx in range(self.cfg.seq_tile_size):
            r_base = self.metadata_ref.p_id_to_r_base[p_id, idx]
            dma_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            pltpu.make_async_copy(
                src_ref.at[(pl.ds(r_base, dma_size),) + lanes],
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

        if src_ref.ndim == 2:
            for idx in range(self.cfg.seq_tile_size):
                _, dma_rows = qkv_2d_rows(self.metadata_ref, p_id, idx)
                wait_ref = vmem_ref.at[idx, pl.ds(0, dma_rows)]
                pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()
            return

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
    2D [total, width] input, r0 being its first sequence's base row. The
    block is `rows` rows starting at r0 rounded down to the HBM row tile
    (`align`), moved back so it stays inside the array; `rows` is sized so
    the block still covers the tile's tokens.
    """
    r0 = metadata_ref.p_id_to_r_base[p_id, 0]
    start = jnp.minimum((r0 // align) * align, total - rows)
    return pl.multiple_of(start, align)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class RowBlockInBufferedRef(BaseBufferedRef):
    """Raw 2D activation input: one tile-aligned row block per tile.

    The source is the projection output [tokens, width] in its own dtype
    and HBM tiling, whose rows can only be sliced at tile-aligned offsets.
    So each tile DMAs `rows` rows from `raw_block_start` and the kernel
    places each sequence's rows in VMEM (wrapper._load_raw_rows).
    """

    rows: int = dataclasses.field(metadata=dict(static=True))
    align: int = dataclasses.field(metadata=dict(static=True))

    def _copy(self, src_ref: jax.Ref, grid_indices, slot):
        assert self.window_ref is not None
        p_id = grid_indices[0]
        start = raw_block_start(
            self.metadata_ref, p_id, self.rows, self.align, src_ref.shape[0]
        )
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        cols = (
            ()
            if src_ref.shape[-1] == vmem_ref.shape[-1]
            else (pl.ds(0, vmem_ref.shape[-1]),)
        )
        return pltpu.make_async_copy(
            src_ref.at[(pl.ds(start, self.rows),) + cols],
            vmem_ref,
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
class StateInBufferedRef(BaseBufferedRef):
    """Input buffered ref for per-sequence initial state (conv / recurrent).

    The VMEM window holds one initial state per sequence in the tile,
    [seq_tile_size, 1, *state_shape], read from
    `state_indices[s] + read_offset[s]` into position 0 of row `idx`.
    """

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            state_idx = self.metadata_ref.s_idx_to_state_indices[s_idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size = jnp.where(should_read, 1, 0)

            # Resume from the checkpoint of the last accepted token.
            state_idx += self.metadata_ref.s_idx_to_read_offset[s_idx]

            pltpu.make_async_copy(
                src_ref.at[pl.ds(state_idx, dma_size)],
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
class StateOutBufferedRef(BaseBufferedRef):
    """Output buffered ref for per-sequence state checkpoints (conv / recurrent).

    The VMEM window holds one state per window position,
    [seq_tile_size, window_size, *state_shape]. After compute, the first
    `min(r_size, window_size)` checkpoints are written back to
    `state_indices[s] .. + that many slots`. Keeping loads in a separate
    window stops the load for tile p + 2, issued during step p + 1, from
    overwriting the slot that tile p's store is still reading.
    """

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            state_idx = self.metadata_ref.state_override(
                p_id, idx, self.metadata_ref.s_idx_to_state_indices[s_idx]
            )
            # Write one checkpoint per valid window position, starting at the
            # group's base slot. `r_size` never exceeds `window_size` for
            # windowed sequences; the clamp is for PER_SEQ tiles, which hold
            # many tokens but keep only the final state.
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.state_out_positions)
            dma_size = jnp.where(is_last_tile, num_ckpts, 0)

            pltpu.make_async_copy(
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                dst_ref.at[pl.ds(state_idx, dma_size)],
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
            num_ckpts = jnp.minimum(r_size, self.cfg.state_out_positions)
            dma_size += jnp.where(is_last_tile, num_ckpts, 0)

        # NOTE: With bounds checks disabled, the self-copy descriptor may
        # nominally exceed the window row; it is never executed, only used
        # to wait for the same number of bytes `copy_out` issued.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ExternalStateInBufferedRef(StateInBufferedRef):
    """Initial state tiles streamed from an indexed external state source.

    Unlike ``StateInBufferedRef``'s dense per-slot state tensor, the source
    stores each slot's state as raw bytes inside a window of ``stride``
    consecutive source blocks addressed by the slot's state index;
    ``region`` selects the block/row range of this state within that
    window. copy_in moves the whole region with one contiguous async copy
    per slot, gated by the same first-tile and has_initial_state metadata as
    the dense path, so padded or invalid slots move no bytes. vmem_ldst
    applies the region's typed view when the tile is loaded.

    The VMEM tile holds one region per slot,
    [seq_tile_size, 1, nblocks, nrows, *payload]: the initial state, the
    checkpoint selected by the sequence's read offset, is read into
    position 0.
    """

    region: config.StateRegion = dataclasses.field(metadata=dict(static=True))
    stride: int = dataclasses.field(metadata=dict(static=True))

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

    def _region_slice(self, src_ref: jax.Ref, state_idx, nblocks):
        assert self.cfg.state_plan is not None
        base = state_idx * self.stride + self.region.kb0
        if self.cfg.state_plan.whole_block_dma or (
            self.region.row0 == 0 and self.region.nrows == src_ref.shape[1]
        ):
            return src_ref.at[pl.ds(base, nblocks)]
        return src_ref.at[
            pl.ds(base, nblocks), pl.ds(self.region.row0, self.region.nrows)
        ]

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            nblocks = jnp.where(should_read, self.region.nblocks, 0)

            # Resume from the checkpoint of the last accepted token. In LOG
            # mode that is checkpoint 0 plus logged updates applied on load.
            if self.cfg.is_window_log:
                read_ckpt = 0
            else:
                read_ckpt = self.metadata_ref.s_idx_to_read_offset[s_idx]
            state_idx = self._ckpt_state_idx(s_idx, read_ckpt)

            pltpu.make_async_copy(
                self._region_slice(src_ref, state_idx, nblocks),
                vmem_ref.at[idx, 0, pl.ds(0, nblocks)],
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

        # Each slot's copy covers one full region tile (all nblocks), read
        # into position 0 of its row; wait per slot. NOTE: With bounds checks
        # disabled, the descriptor may nominally exceed the window row; it is
        # never executed, only used to wait for the same number of bytes
        # `copy_in` issued.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ExternalStateOutBufferedRef(StateOutBufferedRef):
    """Output state checkpoint tiles streamed to an indexed external state source.

    The source layout and ``region`` addressing match
    ``ExternalStateInBufferedRef``. copy_out writes each valid window
    position's region with its own async copy, gated by the last-tile
    metadata, so padded or invalid slots move no bytes. The kernel encodes
    each checkpoint through the region's typed view before the tile is
    stored.

    The VMEM tile holds one region per window position,
    [seq_tile_size, window_size, nblocks, nrows, *payload]; after compute
    the first `min(r_size, window_size)` checkpoints are written back to the
    slot's checkpoints `0..`. Without speculative decoding `window_size` is
    1, reducing to a single region per slot.
    """

    region: config.StateRegion = dataclasses.field(metadata=dict(static=True))
    stride: int = dataclasses.field(metadata=dict(static=True))
    # The PCP fused kernel writes one compact update per sequence and applies
    # those updates to the donated pool outside Pallas.  Keeping the compact
    # output ref here lets the regular buffered pipeline retain its state
    # copy-in schedule without exposing the whole pool as a Pallas output.
    # Other V3 callers leave this unset and continue to write directly to the
    # aliased external source.
    compact_output_ref: Any | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )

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

    def _region_slice(self, src_ref: jax.Ref, state_idx, nblocks):
        assert self.cfg.state_plan is not None
        base = state_idx * self.stride + self.region.kb0
        if self.cfg.state_plan.whole_block_dma or (
            self.region.row0 == 0 and self.region.nrows == src_ref.shape[1]
        ):
            return src_ref.at[pl.ds(base, nblocks)]
        return src_ref.at[
            pl.ds(base, nblocks), pl.ds(self.region.row0, self.region.nrows)
        ]

    def _unit(self) -> int:
        return self.region.nblocks

    def _copy_out_compact(self, grid_indices: tuple[int | jax.Array]):
        """PCP fused kernel: one compact update per sequence.

        The updates are applied to the donated pool outside Pallas, so the
        pool never has to be exposed as a Pallas output. This path predates
        per-checkpoint blocks and PCP rejects speculative decoding, so it
        writes the compact tile without checkpoint addressing.
        """
        assert self.sem_sends is not None
        assert self.window_ref is not None
        assert self.compact_output_ref is not None
        assert self.metadata_ref.p_id_to_state_override is None, (
            "compact state outputs have no internal prefill checkpoints"
        )
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)
            dma_size = jnp.where(is_last_tile, num_ckpts * self._unit(), 0)

            pltpu.make_async_copy(
                vmem_ref.at[idx, 0, pl.ds(0, dma_size)],
                self.compact_output_ref.at[s_idx, pl.ds(0, dma_size)],
                sem,
            ).start()

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        if self.compact_output_ref is not None:
            return self._copy_out_compact(grid_indices)
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            # One checkpoint per valid window position, starting at the
            # slot's checkpoint 0. `r_size` never exceeds `window_size` for
            # windowed sequences; the clamp is for PER_SEQ tiles, which
            # hold many tokens but keep only the final state.
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.state_out_positions)

            for t in range(self.cfg.state_out_positions):
                should_write = jnp.logical_and(is_last_tile, t < num_ckpts)
                nblocks = jnp.where(should_write, self.region.nblocks, 0)
                state_idx = self.metadata_ref.state_override(
                    p_id, idx, self._ckpt_state_idx(s_idx, t)
                )
                pltpu.make_async_copy(
                    vmem_ref.at[idx, t, pl.ds(0, nblocks)],
                    self._region_slice(dst_ref, state_idx, nblocks),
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
            num_ckpts = jnp.minimum(r_size, self.cfg.state_out_positions)
            dma_size += jnp.where(is_last_tile, num_ckpts, 0)

        # Each checkpoint's copy covers one full region tile; wait for that
        # many region tiles along the window dim of one sequence row (the
        # descriptor may nominally exceed it, see the NOTE in
        # ExternalStateInBufferedRef.wait_in).
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


def can_pack_kb3(plan: config.StateSourcePlan | None) -> bool:
    """Whether LOG-mode (conv, log, log_conv) occupy contiguous rows in one block."""
    if (
        plan is None
        or plan.whole_block_dma
        or plan.log is None
        or plan.log_conv is None
    ):
        return False
    c, lg, lc = plan.conv, plan.log, plan.log_conv
    return (
        c.nblocks == 1
        and lg.nblocks == 1
        and lc.nblocks == 1
        and c.kb0 == lg.kb0 == lc.kb0
        and lg.row0 == c.row0 + c.nrows
        and lc.row0 == lg.row0 + lg.nrows
    )


def packed_kb3_region(plan: config.StateSourcePlan) -> config.StateRegion:
    """Single contiguous StateRegion covering (conv, log, log_conv)."""
    assert plan.log is not None and plan.log_conv is not None
    c, lg, lc = plan.conv, plan.log, plan.log_conv
    total_rows = c.nrows + lg.nrows + lc.nrows
    return dataclasses.replace(c, nrows=total_rows, rows_used=total_rows)


def create_allocs(
    metadata_ref: MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array | None,
    out_ref: jax.Array,
    conv_state_ref: jax.Array,
    recurrent_state_ref: jax.Array,
    cfg: config.GDNConfig,
    conv_state_output_ref: jax.Array | None = None,
    recurrent_state_output_ref: jax.Array | None = None,
    *,
    pack_kb3: bool = False,
) -> tuple[
    pltpu.BufferedRef,
    pltpu.BufferedRef,
    pltpu.BufferedRef,
    pltpu.BufferedRef,
    pltpu.BufferedRef,
    pltpu.BufferedRef,
    pltpu.BufferedRef,
    pltpu.BufferedRef,
]:
    compact_state_output = conv_state_output_ref is not None
    if compact_state_output != (recurrent_state_output_ref is not None):
        raise ValueError(
            "Conv and recurrent compact state outputs must be set together."
        )
    if compact_state_output and cfg.state_plan is None:
        raise ValueError("Compact state outputs require an external state source plan.")
    if compact_state_output and cfg.window_size != 1:
        raise ValueError(
            "Compact external state outputs do not support checkpoint "
            f"windows, got window_size={cfg.window_size}."
        )

    if qkv_ref.ndim == 2 and not cfg.raw_qkv:
        # 2D bf16 rows: the chunk plus one row tile of slack for a sequence
        # tile that starts part-way into an aligned row tile.
        assert cfg.qkv_2d and qkv_ref.dtype == jnp.bfloat16
        qkv_rows = cfg.qkv_2d_aligned_chunk + config.QKV_2D_ROW_ALIGN
        qkv_shape = (cfg.seq_tile_size, qkv_rows, cfg.dim_size)
    else:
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
    raw_partial = functools.partial(
        RowBlockInBufferedRef.input,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    if cfg.raw_qkv:
        qkv_alloc = raw_partial(
            spec=block_spec_partial(block_shape=(cfg.raw_qkv_rows, cfg.dim_size)),
            dtype_or_type=qkv_ref,
            rows=cfg.raw_qkv_rows,
            align=cfg.raw_qkv_align,
        )
    else:
        qkv_alloc = in_buffered_partial(spec=qkv_spec, dtype_or_type=qkv_ref)
    if cfg.raw_ba:
        assert a_ref is not None
        b_alloc, a_alloc = (
            raw_partial(
                spec=block_spec_partial(block_shape=(cfg.raw_ba_rows, ref.shape[-1])),
                dtype_or_type=ref,
                rows=cfg.raw_ba_rows,
                align=cfg.raw_ba_align,
            )
            for ref in (b_ref, a_ref)
        )
    elif cfg.ba_packed:
        # One [tokens, 1, b lanes + a lanes] array carries both.
        assert a_ref is None and b_ref.shape[-1] == b_shape[-1] + a_shape[-1]
        b_alloc = in_buffered_partial(
            spec=b_spec, dtype_or_type=b_ref, lanes=(0, b_shape[-1])
        )
        a_alloc = in_buffered_partial(
            spec=a_spec, dtype_or_type=b_ref, lanes=(b_shape[-1], a_shape[-1])
        )
    else:
        assert a_ref is not None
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

    if cfg.state_plan is None:
        # Initial state needs only 1 slot per sequence; output holds one
        # checkpoint per window position (1 without speculative decoding).
        conv_in_shape = (
            cfg.seq_tile_size,
            1,
            cfg.prev_kernel_size,
            1,
            cfg.dim_size,
        )
        recurrent_in_shape = (
            cfg.seq_tile_size,
            1,
            cfg.num_v_heads,
            cfg.kq_head_dim,
            cfg.v_head_dim,
        )
        conv_out_shape = (
            cfg.seq_tile_size,
            cfg.state_out_positions,
            cfg.prev_kernel_size,
            1,
            cfg.dim_size,
        )
        recurrent_out_shape = (
            cfg.seq_tile_size,
            cfg.state_out_positions,
            cfg.num_v_heads,
            cfg.kq_head_dim,
            cfg.v_head_dim,
        )
        state_in_partial = functools.partial(
            StateInBufferedRef.input,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
        )
        conv_in_alloc = state_in_partial(
            spec=block_spec_partial(block_shape=conv_in_shape),
            dtype_or_type=conv_state_ref,
        )
        recurrent_in_alloc = state_in_partial(
            spec=block_spec_partial(block_shape=recurrent_in_shape),
            dtype_or_type=recurrent_state_ref,
        )
        state_out_partial = functools.partial(
            StateOutBufferedRef.output,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
        )
        conv_out_alloc = state_out_partial(
            spec=block_spec_partial(block_shape=conv_out_shape),
            dtype_or_type=conv_state_ref,
        )
        recurrent_out_alloc = state_out_partial(
            spec=block_spec_partial(block_shape=recurrent_out_shape),
            dtype_or_type=recurrent_state_ref,
        )
    else:
        # Both state regions stream from/to the one external source ref
        # (passed as both state refs); the tiles keep the source's raw
        # block layout and vmem_ldst applies the typed region view. Like
        # the dense path, the input tile holds one region per sequence and
        # the output tile one region per window position (a single one
        # without speculative decoding).
        plan = cfg.state_plan
        if plan.whole_block_dma:
            # Whole-block DMA transfers complete pages, retaining all inner dims.
            conv_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.conv.nblocks,
                *conv_state_ref.shape[1:],
            )
            recurrent_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.recurrent.nblocks,
                *recurrent_state_ref.shape[1:],
            )
            conv_out_shape = (
                cfg.seq_tile_size,
                cfg.state_out_positions,
                plan.conv.nblocks,
                *conv_state_ref.shape[1:],
            )
            recurrent_out_shape = (
                cfg.seq_tile_size,
                cfg.state_out_positions,
                plan.recurrent.nblocks,
                *recurrent_state_ref.shape[1:],
            )
        else:
            payload = conv_state_ref.shape[2:]
            conv_in_region = (
                packed_kb3_region(plan)
                if pack_kb3 and can_pack_kb3(plan)
                else plan.conv
            )
            conv_out_region = (
                packed_kb3_region(plan)
                if pack_kb3 and cfg.writes_window_log and can_pack_kb3(plan)
                else plan.conv
            )
            conv_in_shape = (
                cfg.seq_tile_size,
                1,
                conv_in_region.nblocks,
                conv_in_region.nrows,
                *payload,
            )
            recurrent_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.recurrent.nblocks,
                plan.recurrent.nrows,
                *payload,
            )
            conv_out_shape = (
                cfg.seq_tile_size,
                cfg.state_out_positions,
                conv_out_region.nblocks,
                conv_out_region.nrows,
                *payload,
            )
            recurrent_out_shape = (
                cfg.seq_tile_size,
                cfg.state_out_positions,
                plan.recurrent.nblocks,
                plan.recurrent.nrows,
                *payload,
            )
        ext_in_partial = functools.partial(
            ExternalStateInBufferedRef.input,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
            stride=plan.stride,
        )
        conv_in_alloc = ext_in_partial(
            spec=block_spec_partial(block_shape=conv_in_shape),
            dtype_or_type=conv_state_ref,
            region=conv_in_region if not plan.whole_block_dma else plan.conv,
        )
        recurrent_in_alloc = ext_in_partial(
            spec=block_spec_partial(block_shape=recurrent_in_shape),
            dtype_or_type=conv_state_ref,
            region=plan.recurrent,
        )
        ext_out_partial = functools.partial(
            ExternalStateOutBufferedRef.output,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
            stride=plan.stride,
        )
        conv_out_alloc = ext_out_partial(
            spec=block_spec_partial(block_shape=conv_out_shape),
            dtype_or_type=conv_state_ref,
            region=conv_out_region if not plan.whole_block_dma else plan.conv,
            compact_output_ref=conv_state_output_ref,
        )
        recurrent_out_alloc = ext_out_partial(
            spec=block_spec_partial(block_shape=recurrent_out_shape),
            dtype_or_type=conv_state_ref,
            region=plan.recurrent,
            compact_output_ref=recurrent_state_output_ref,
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


def create_log_allocs(
    metadata_ref: MetadataRef,
    state_source_ref: jax.Array,
    cfg: config.GDNConfig,
    *,
    with_outputs: bool,
) -> tuple[tuple[pltpu.BufferedRef, ...], tuple[pltpu.BufferedRef, ...]]:
    """Buffered refs streaming the draft log of checkpoint block 0 (LOG mode).

    Both log regions (`StateSourcePlan.log` and `.log_conv`) are read the
    way the state regions are: one tile per sequence from checkpoint block
    0, gated by first-tile and has_initial_state. With `with_outputs` (the
    BATCHED kernel, which writes the log) each is also written back to
    checkpoint block 0 once per valid sequence.

    Returns:
        (input allocs, output allocs), each ordered (log, log_conv).
    """
    plan = cfg.state_plan
    assert cfg.is_window_log and plan is not None
    assert plan.log is not None and plan.log_conv is not None
    assert not plan.whole_block_dma
    payload = state_source_ref.shape[2:]
    pipeline_mode = pl.Buffered(buffer_count=cfg.num_buffers, use_lookahead=False)
    partial = dict(
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
        stride=plan.stride,
        dtype_or_type=state_source_ref,
    )
    in_allocs, out_allocs = [], []
    for region in (plan.log, plan.log_conv):
        shape = (cfg.seq_tile_size, 1, region.nblocks, region.nrows, *payload)
        spec = pl.BlockSpec(
            block_shape=shape,
            memory_space=pltpu.VMEM,
            index_map=lambda i: (i,),
            pipeline_mode=pipeline_mode,
        )
        in_allocs.append(
            ExternalStateInBufferedRef.input(spec=spec, region=region, **partial)
        )
        if with_outputs:
            out_allocs.append(
                ExternalStateOutBufferedRef.output(spec=spec, region=region, **partial)
            )
    return tuple(in_allocs), tuple(out_allocs)
