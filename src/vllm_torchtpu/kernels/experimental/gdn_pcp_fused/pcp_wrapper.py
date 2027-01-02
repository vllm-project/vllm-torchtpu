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

# Forked from vllm_torchtpu/kernels/gdn/v3/pcp_wrapper.py.
# Upstream V3 changes ported by hand through #1422, plus #1927's split of
# the state windows into input and output buffers.
# This copy is owned by the PCP workstream and must not import from
# kernels/gdn/v3. Upstream V3 changes are not picked up automatically;
# see README.md in this directory.
"""PCP projection/communication fused with the GDN v3 compute pipeline.

The Qwen3.5 BF16/FP8 entry projects QKVZ in-kernel and interleaves all but the first
projection block with GDN tiles. BA exchange, gated normalization, and the
final output projection remain outside. GDN state is read from the unified KV
pool through the same granule-addressed state refs as the non-PCP V3 kernel,
written to compact per-sequence updates, and scattered back into the donated
pool outside Pallas. QKV is written directly into a
compact destination-major HBM layout, so each source rank pushes one contiguous
rank-local token chunk per destination without head-width padding.

For PCP size ``P`` and local communication chunk ``C``, one logical compute
stage contains ``P * C`` request-major tokens and one PCP-local head shard.
While the existing GDN v3 inner kernel consumes stage ``i``, remote DMA fills
the other VMEM slot with stage ``i + 1``. Once GDN completes, each source rank
pushes the ``C`` output rows belonging to every destination into that rank's
packed token rows and the source rank's value-head columns.
"""

import dataclasses
import functools
import math
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
    TPU_TILE_ROWS,
    config,
    fused_qkvz_pcp_dma_row_alignment,
    kernel,
    memory_ref,
    norm_quant,
    pcp_metadata,
)
from vllm_torchtpu.kernels.experimental.gdn_pcp_fused.projection_scale import (
    normalize_projection_scale,
)
from vllm_torchtpu.kernels.gdn.head_geometry import derive_gdn_head_geometry
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True)
class _ProjectionConfig:
    """Static geometry for the in-kernel QKVZ projection schedule."""

    token_block_size: int
    out_block_size: int
    qkv_dim: int
    full_key_dim: int
    kq_replication_factor: int
    # Hidden rows staged in VMEM per DMA for the projection input. The FP8
    # quantize is row-wise, so staging a step in pieces gives the same values
    # in less VMEM.
    x_stage_rows: int = 0
    # Weight ring: 0 keeps one VMEM buffer as wide as the widest output block,
    # filled by the block's DMAs and waited whole before its matmul. A value
    # of two or more streams each block through that many slots of
    # weight_piece_rows output rows: weight_slots - 1 pieces are fetched
    # while the GDN tile runs, the last slot is filled when the block's
    # matmuls start, each piece's matmul starts once its own DMA lands, and
    # a slot is refilled as soon as its piece has been read.
    weight_slots: int = 0
    weight_piece_rows: int = 0

    @property
    def x_stage_rows_or_block(self) -> int:
        return self.x_stage_rows or self.token_block_size


_TPU_TILE_ROWS = TPU_TILE_ROWS
_TPU_TILE_COLUMNS = 128
# Upper bound on one weight ring slot (TPU_GDN_PCP_PROJECTION_WEIGHT_SLOTS):
# large enough that each piece is one long DMA and a full-width MXU pass,
# small enough that a few slots cost far less VMEM than a whole block. The
# ring was measured faster than the one buffer with the 512-row pieces this
# gives Qwen3.8's FP8 weights and BF16 weights at hidden 4096, and slower with
# pieces forced to 256 or 128 rows (_projection_weight_slots).
_PROJECTION_WEIGHT_PIECE_BYTES = 4 * 1024 * 1024


def _projection_weight_piece_rows(
    qkv_block_rows: int,
    z_block_rows: int,
    hidden_size: int,
    itemsize: int,
) -> int:
    """Output rows of one weight ring slot.

    The largest multiple of 128 rows that divides both output block widths
    (the QKV block and the Z block) and keeps one [rows, hidden] weight piece
    within _PROJECTION_WEIGHT_PIECE_BYTES; 128 when no larger one does. The
    piece size decides whether the ring pays: see _projection_weight_slots.
    """
    common = math.gcd(qkv_block_rows, z_block_rows)
    rows = _TPU_TILE_COLUMNS
    for candidate in range(_TPU_TILE_COLUMNS, common + 1, _TPU_TILE_COLUMNS):
        if (
            common % candidate == 0
            and candidate * hidden_size * itemsize <= _PROJECTION_WEIGHT_PIECE_BYTES
        ):
            rows = candidate
    return rows


def _projection_weight_slots(
    requested: int, weight_scale_shape: tuple[int, ...] | None
) -> int:
    """The weight ring slots the kernel uses for a requested count.

    weight_scale_shape is the normalized FP8 weight scale's (None for BF16
    weights). With BF16 weights or a per-tensor or per-channel FP8 scale
    (normalized to [N]) the ring runs each piece as one full-K MXU pass and
    one scale multiply per output column. That the ring then wins is
    measured, at the piece size _projection_weight_piece_rows picks, not
    implied by the equal work: on one PCP8 GDN layer (two 8K-token requests,
    256-row projection steps, three slots), its 512-row pieces took the
    kernel to x0.887 of the block-wide buffer's time with Qwen3.8's
    per-channel FP8 weights and to x0.882 with BF16 weights at hidden 4096.
    Pieces forced smaller on the same shapes lost: 256 / 128 rows x1.13 /
    x2.75 with the FP8 weights (128 rows x1.31 at 128-row steps), 128 rows
    x1.68 with the BF16 ones. Shapes whose pieces come out smaller need
    their own measurement, unless the block-wide buffer does not fit VMEM:
    with BF16 weights at hidden 8192 (256-row pieces) the kernel with its
    40 MiB buffer needed 76.0 / 72.9 MiB of 63.9 MiB at 256- / 128-row
    steps and did not compile, while the ring ran.
    K-blocked FP8 scales ([K blocks, N]) split every piece's matmul into one
    pass and one scale multiply per K block; there the ring measured 1.7x
    slower than the block-wide buffer at 256-row projection steps (Qwen3.8
    shapes), so those weights keep the block-wide buffer (0).
    """
    if requested and weight_scale_shape is not None and len(weight_scale_shape) == 2:
        logger.info_once(
            "GDN PCP projection weight ring: %d slots requested, off for "
            "K-blocked FP8 weight scales (%s): one block-wide weight buffer",
            requested,
            "x".join(map(str, weight_scale_shape)),
        )
        return 0
    return requested


def _qkv_receive_group_stride(
    comm_chunk_size: int,
    tile_size: int,
) -> int:
    """Return the tile-group capacity reserved for one source rank.

    A ragged source row may begin up to seven rows into its first physical
    tile. Both the communication copy and the final compute tile therefore
    need one possible leading partial group. Aligned rows use the smaller
    runtime copy/load shapes and do not pay for this worst-case capacity.
    """
    max_valid_groups = pl.cdiv(
        comm_chunk_size + _TPU_TILE_ROWS - 1,
        _TPU_TILE_ROWS,
    )
    max_compute_groups = pl.cdiv(
        tile_size + _TPU_TILE_ROWS - 1,
        _TPU_TILE_ROWS,
    )
    max_tile_start = (comm_chunk_size - 1) // tile_size * tile_size
    return max(
        max_valid_groups,
        max_tile_start // _TPU_TILE_ROWS + max_compute_groups,
    )


def _mesh_device_id(
    mesh_axis_names: tuple[str, ...],
    pcp_axis_name: str,
    pcp_rank: int | jax.Array,
) -> tuple[int | jax.Array, ...]:
    """Build the destination's full logical mesh coordinate.

    Keep remote-copy addressing identical to the PCP streaming attention
    kernels: only the PCP coordinate changes, while every other mesh coordinate
    remains the caller's runtime axis index.
    """
    return tuple(
        pcp_rank if axis_name == pcp_axis_name else lax.axis_index(axis_name)
        for axis_name in mesh_axis_names
    )


def _all_rank_barrier(
    barrier_sem: jax.Ref,
    rank: jax.Array,
    pcp_size: int,
    *,
    mesh_axis_names: tuple[str, ...],
    pcp_axis_name: str,
) -> None:
    """Barrier every PCP rank using a remotely addressable regular semaphore."""
    for peer_offset in range(1, pcp_size):
        peer = lax.rem(rank + peer_offset, pcp_size)
        pl.semaphore_signal(
            barrier_sem,
            inc=1,
            device_id=_mesh_device_id(
                mesh_axis_names,
                pcp_axis_name,
                peer,
            ),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier_sem, pcp_size - 1)


def _compute_gdn_tile(
    b_slot_ref: jax.Ref,
    a_slot_ref: jax.Ref,
    conv_state_in_slot_ref: jax.Ref,
    recurrent_in_slot_ref: jax.Ref,
    out_slot_ref: jax.Ref,
    conv_state_out_slot_ref: jax.Ref,
    recurrent_out_slot_ref: jax.Ref,
    metadata_ref: memory_ref.MetadataRef,
    stage_metadata_ref: pcp_metadata.PcpStageMetadata,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    received_qkv_ref: jax.Array,
    compute_qkv_ref: jax.Ref,
    *,
    cfg: config.GDNConfig,
    comm_chunk_size: int,
) -> None:
    """Convert one received BF16 tile and run the existing GDN inner kernel."""
    p_id = pl.program_id(0)
    stage = stage_metadata_ref.tile_stage[p_id]
    recv_slot = lax.rem(stage, 2)
    token_start = pl.multiple_of(
        stage_metadata_ref.tile_row_in_stage[p_id],
        16,
    )
    source_rank = token_start // comm_chunk_size
    source_offset = lax.rem(token_start, comm_chunk_size)
    source_row = stage_metadata_ref.rank_row_start[stage, source_rank]
    source_prefix = lax.rem(source_row, _TPU_TILE_ROWS)
    receive_group_stride = _qkv_receive_group_stride(
        comm_chunk_size,
        cfg.tile_size,
    )
    receive_group_start = (
        source_rank * receive_group_stride + source_offset // _TPU_TILE_ROWS
    )
    tile_prefix = lax.rem(
        source_prefix + source_offset,
        _TPU_TILE_ROWS,
    )

    def _load_qkv(prefix: int) -> None:
        @pl.when(tile_prefix == prefix)
        def _load() -> None:
            compute_groups = pl.cdiv(prefix + cfg.tile_size, _TPU_TILE_ROWS)
            packed_qkv = received_qkv_ref[
                recv_slot,
                pl.ds(receive_group_start, compute_groups),
                :,
                :,
                :,
            ]
            dense_qkv = pltpu.einshape(
                "acbd->(ab)(cd)",
                packed_qkv,
                assert_is_tile_preserving=True,
            )
            compute_qkv_ref[
                0,
                :,
                0,
                :,
            ] = dense_qkv[prefix : prefix + cfg.tile_size, :].astype(jnp.float32)

    for prefix in range(_TPU_TILE_ROWS):
        _load_qkv(prefix)

    kernel.inner_kernel(
        compute_qkv_ref,
        b_slot_ref,
        a_slot_ref,
        conv_state_in_slot_ref,
        recurrent_in_slot_ref,
        out_slot_ref,
        conv_state_out_slot_ref,
        recurrent_out_slot_ref,
        metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        cfg=cfg,
        p_id=p_id,
    )


def _copy_prefill_ckpt_carry(
    dst_conv_ref: jax.Ref,
    dst_recurrent_ref: jax.Ref,
    src_conv_ref: jax.Ref,
    src_recurrent_ref: jax.Ref,
    sem: jax.Ref,
) -> None:
    """Copies the fp32 inter-tile carry between VMEM and its HBM backup."""
    copies = (
        pltpu.make_async_copy(src_conv_ref, dst_conv_ref, sem),
        pltpu.make_async_copy(src_recurrent_ref, dst_recurrent_ref, sem),
    )
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


def _export_prefill_ckpt(
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    conv_state_out_slot_ref: jax.Ref,
    recurrent_out_slot_ref: jax.Ref,
    ckpt_updates_ref: jax.Ref,
    sem: jax.Ref,
    *,
    cfg: config.GDNConfig,
) -> None:
    """Copies the state after tile p_id into its compact checkpoint update.

    The tile's output slots hold its final state in the encoding that
    `StateOutBufferedRef` writes into ``state_updates_ref`` on a sequence's
    last tile, so ``ckpt_updates_ref[s]`` gets the same granules at the same
    offsets. The DMAs are waited inline. Reading the output slots inside the
    pipeline body is race-free: any prior step's copy-out completed before the
    body, and the current step's pipeline copy-out runs after the body and
    only fires on a sequence's last tile, which a checkpoint tile never is.
    """
    s_idx = metadata_ref.p_id_to_s_idx[p_id, 0]
    dst = memory_ref.granule_view(ckpt_updates_ref, ckpt_updates_ref.shape[:1])
    copies = []
    for slot_ref, offset in (
        (conv_state_out_slot_ref, cfg.conv_hbm_offset),
        (recurrent_out_slot_ref, cfg.recurrent_hbm_offset),
    ):
        src = memory_ref.granule_view(slot_ref, slot_ref.shape[:2])
        num_granules = src.shape[2]
        copy = pltpu.make_async_copy(
            src.at[pl.ds(0, 1), 0],
            dst.at[pl.ds(s_idx, 1), pl.ds(offset, num_granules)],
            sem,
        )
        copy.start()
        copies.append(copy)
    for copy in copies:
        copy.wait()


def _pcp_qkvz_projection_gdn_outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
    stage_metadata_ref: pcp_metadata.PcpStageMetadata,
    hidden_ref: jax.Array,
    projection_weight_ref: jax.Array,
    projection_weight_scale_ref: jax.Array | None,
    b_ref: jax.Array,
    a_ref: jax.Array,
    state_source_ref: jax.Array,
    state_pad_src_ref: jax.Array,
    ckpt_pad_src_ref: jax.Array | None,
    zero_gdn_ref: jax.Array,
    packed_out_hbm_ref: jax.Array,
    weights_ref: memory_ref.WeightRefs,
    # Outputs.
    gdn_out_ref: jax.Array,
    packed_out_ref: jax.Array,
    state_updates_ref: jax.Array,
    projected_qkv_ref: jax.Array,
    z_ref: jax.Array,
    active_rows_out_ref: jax.Array,
    ckpt_updates_ref: jax.Ref | None,
    conv_carry_backup_ref: jax.Ref | None,
    recurrent_carry_backup_ref: jax.Ref | None,
    # Scratches.
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    qkv_send_sems: jax.Array,
    qkv_recv_sems: jax.Array,
    output_send_sems: jax.Array,
    output_recv_sems: jax.Array,
    barrier_sems: jax.Ref,
    received_qkv_ref: jax.Array,
    compute_qkv_ref: jax.Array,
    output_stage_ref: jax.Array,
    projection_x_sem: jax.Array,
    projection_weight_sem: jax.Array,
    projection_scale_sem: jax.Array | None,
    projection_out_sem: jax.Array,
    projection_x_ref: jax.Array,
    projection_x_prepared_ref: jax.Array,
    projection_x_scale_ref: jax.Array | None,
    projection_weight_vmem_ref: jax.Array,
    projection_weight_scale_vmem_ref: jax.Array | None,
    projection_out_ref: jax.Array,
    projection_z_out_ref: jax.Array,
    projection_pending_out_ref: jax.Array,
    active_rows_smem_ref: jax.Array,
    active_rows_dma_sem: jax.Array,
    state_pad_sem: jax.Array,
    ckpt_sem: jax.Ref | None,
    *,
    cfg: config.GDNConfig,
    pcp_size: int,
    comm_chunk_size: int,
    projection_cfg: _ProjectionConfig,
    mesh_axis_names: tuple[str, ...],
    pcp_axis_name: str,
    state_pad_start: int,
    token_major_z: bool = False,
) -> None:
    """Schedule QKVZ projection, QKV remote DMA, and per-sequence GDN.

    The pool (``state_source_ref``) is read-only here. Final states go to
    ``state_updates_ref[s]``, which mirrors the first ``k`` slices of sequence
    ``s``'s logical pool block; the wrapper scatters it back into the pool.
    Granules from ``state_pad_start`` to the end of each compact block are not
    state, so they are copied from the pool unchanged (``state_pad_src_ref[s]``
    is the source block, or -1 for sequences that are not written back).

    With internal prefill checkpoints, ``ckpt_updates_ref[s]`` holds the state
    at sequence ``s``'s checkpoint row in the same compact layout, padded from
    pool block ``ckpt_pad_src_ref[s]``, and the carry backups are HBM scratch
    for the shadow tiles (see ``pcp_metadata.PREFILL_CKPT_SHADOW``).

    With ``token_major_z``, ``z_ref`` is [local tokens, pcp * shard value
    dim] and each projected Z block lands in its own column range as the
    matmul produced it, instead of as [tokens, pcp, heads, head_dim] tiles.
    """
    del packed_out_hbm_ref
    is_fp8_projection = projection_weight_ref.dtype == jnp.float8_e4m3fn
    projection_pending_out_ref[0] = -1

    rank = lax.axis_index(pcp_axis_name)
    active_rows_smem_ref[0] = stage_metadata_ref.rank_active_row_end[rank]
    active_rows_store = pltpu.make_async_copy(
        src_ref=active_rows_smem_ref.at[:],
        dst_ref=active_rows_out_ref.at[:],
        sem=active_rows_dma_sem,
    )
    active_rows_store.start()
    active_rows_store.wait()

    shard_key_dim = cfg.kq_dim_size
    shard_value_dim = cfg.v_dim_size

    def _start_output_stage(
        stage,
        output_stage_ref,
        packed_out_ref,
        output_send_sems,
        output_recv_sems,
    ) -> None:
        """Send one row-contiguous output segment to each destination."""
        slot = lax.rem(stage, 2)

        for destination in range(pcp_size):
            valid_rows = stage_metadata_ref.rank_valid_rows[stage, destination]
            is_local = rank == destination
            local_rows = lax.select(is_local, valid_rows, 0)
            remote_rows = lax.select(is_local, 0, valid_rows)
            src_row = stage_metadata_ref.rank_recv_start[stage, destination]
            dst_row = stage_metadata_ref.rank_row_start[stage, destination]

            pltpu.make_async_copy(
                src_ref=output_stage_ref.at[
                    slot,
                    pl.ds(src_row, local_rows),
                    :,
                    :,
                ],
                dst_ref=packed_out_ref.at[
                    pl.ds(dst_row, local_rows),
                    rank,
                    :,
                    :,
                ],
                sem=output_recv_sems.at[slot],
            ).start()
            pltpu.make_async_remote_copy(
                src_ref=output_stage_ref.at[
                    slot,
                    pl.ds(src_row, remote_rows),
                    :,
                    :,
                ],
                dst_ref=packed_out_ref.at[
                    pl.ds(dst_row, remote_rows),
                    rank,
                    :,
                    :,
                ],
                send_sem=output_send_sems.at[slot],
                recv_sem=output_recv_sems.at[slot],
                device_id=_mesh_device_id(
                    mesh_axis_names,
                    pcp_axis_name,
                    destination,
                ),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

    def _wait_output_stage(
        stage,
        active_stages,
        output_stage_ref,
        packed_out_ref,
        output_send_sems,
        output_recv_sems,
    ) -> None:
        is_valid = jnp.logical_and(stage >= 0, stage < active_stages)
        safe_stage = jnp.maximum(stage, 0)
        rank_rows = stage_metadata_ref.rank_valid_rows[safe_stage, rank]
        receive_rows = lax.select(
            is_valid,
            rank_rows,
            0,
        )
        send_rows = lax.select(
            is_valid,
            stage_metadata_ref.num_tokens[safe_stage] - rank_rows,
            0,
        )
        slot = lax.rem(safe_stage, 2)

        recv_wait_ref = packed_out_ref.at[
            pl.ds(0, receive_rows),
            :,
            :,
            :,
        ]
        pltpu.make_async_copy(
            src_ref=recv_wait_ref,
            dst_ref=recv_wait_ref,
            sem=output_recv_sems.at[slot],
        ).wait()

        send_wait_ref = output_stage_ref.at[
            slot,
            pl.ds(0, send_rows),
            :,
            :,
        ]
        pltpu.make_async_copy(
            src_ref=send_wait_ref,
            dst_ref=send_wait_ref,
            sem=output_send_sems.at[slot],
        ).wait()

    projection_token_block_size = projection_cfg.token_block_size
    x_stage_rows = projection_cfg.x_stage_rows_or_block
    num_x_stages = projection_token_block_size // x_stage_rows

    def _prepare_projection_x_in_stages(token_block) -> None:
        """Quantize one projection step's hidden rows, x_stage_rows at a time.

        Only the first piece's DMA overlaps the GDN tile; each later piece is
        copied once the previous piece is quantized, into the same staging
        buffer. Row-wise scales make the values those of one whole-step pass.
        """
        token_row = token_block * projection_token_block_size
        for piece in range(num_x_stages):
            pltpu.make_async_copy(
                src_ref=projection_x_ref,
                dst_ref=projection_x_ref,
                sem=projection_x_sem,
            ).wait()
            x = projection_x_ref[...]
            rows = pl.ds(piece * x_stage_rows, x_stage_rows)
            if is_fp8_projection:
                dtype_info = jnp.finfo(projection_weight_ref.dtype)
                x_abs_max = jnp.max(jnp.abs(x), axis=1)
                x_scale = x_abs_max.astype(jnp.float32) / float(dtype_info.max)
                x_scale = jnp.where(x_scale == 0, 1.0, x_scale)
                projection_x_prepared_ref[rows, :] = jnp.clip(
                    x.astype(jnp.float32) / x_scale[:, None],
                    float(dtype_info.min),
                    float(dtype_info.max),
                ).astype(projection_weight_ref.dtype)
                assert projection_x_scale_ref is not None
                projection_x_scale_ref[rows] = x_scale
            else:
                projection_x_prepared_ref[rows, :] = x
            if piece + 1 < num_x_stages:
                pltpu.make_async_copy(
                    src_ref=hidden_ref.at[
                        pl.ds(token_row + (piece + 1) * x_stage_rows, x_stage_rows),
                        :,
                    ],
                    dst_ref=projection_x_ref,
                    sem=projection_x_sem,
                ).start()

    qkv_width = 2 * shard_key_dim + shard_value_dim
    receive_group_stride = _qkv_receive_group_stride(
        comm_chunk_size,
        cfg.tile_size,
    )
    num_qkv_out_blocks = pcp_size
    num_z_out_blocks = pcp_size
    num_projection_out_blocks = num_qkv_out_blocks + num_z_out_blocks
    full_key_dim = projection_cfg.full_key_dim

    def _projection_job(out_block):
        is_qkv = out_block < num_qkv_out_blocks
        destination = out_block
        z_group = out_block - num_qkv_out_blocks
        return is_qkv, destination, z_group

    weight_slots = projection_cfg.weight_slots
    weight_piece_rows = projection_cfg.weight_piece_rows

    def _qkv_weight_segments(destination):
        """(row in the block, source weight row, rows) of Q, K and V."""
        kq_destination = destination // projection_cfg.kq_replication_factor
        return (
            (0, kq_destination * shard_key_dim, shard_key_dim),
            (
                shard_key_dim,
                full_key_dim + kq_destination * shard_key_dim,
                shard_key_dim,
            ),
            (
                2 * shard_key_dim,
                2 * full_key_dim + destination * shard_value_dim,
                shard_value_dim,
            ),
        )

    def _z_weight_segments(z_group):
        return (
            (
                0,
                projection_cfg.qkv_dim + z_group * shard_value_dim,
                shard_value_dim,
            ),
        )

    def _start_weight_scales(segments) -> None:
        """Start the block's weight scale DMAs (one wait covers the block).

        The ring's FP8 scales are full-K ([N]): _projection_weight_slots keeps
        K-blocked ones on the block-wide buffer.
        """
        if not is_fp8_projection:
            return
        assert projection_weight_scale_ref is not None
        assert projection_weight_scale_vmem_ref is not None
        assert projection_weight_scale_ref.ndim == 1
        for block_row, source_row, width in segments:
            pltpu.make_async_copy(
                src_ref=projection_weight_scale_ref.at[pl.ds(source_row, width)],
                dst_ref=projection_weight_scale_vmem_ref.at[pl.ds(block_row, width)],
                sem=projection_scale_sem,
            ).start()

    def _start_weight_ring_piece(segments, piece: int) -> None:
        """Start the DMAs that fill ring slot piece % weight_slots with the
        block's output rows [piece, piece + 1) * weight_piece_rows."""
        slot = piece % weight_slots
        piece_start = piece * weight_piece_rows
        piece_end = piece_start + weight_piece_rows
        for block_row, source_row, width in segments:
            low = max(piece_start, block_row)
            high = min(piece_end, block_row + width)
            if low >= high:
                continue
            pltpu.make_async_copy(
                src_ref=projection_weight_ref.at[
                    pl.ds(source_row + (low - block_row), high - low),
                    :,
                ],
                dst_ref=projection_weight_vmem_ref.at[
                    slot,
                    pl.ds(low - piece_start, high - low),
                    :,
                ],
                sem=projection_weight_sem.at[slot],
            ).start()

    def _start_weight_ring(segments, width: int) -> None:
        _start_weight_scales(segments)
        for piece in range(min(weight_slots - 1, width // weight_piece_rows)):
            _start_weight_ring_piece(segments, piece)

    def _weight_ring_piece_matmul(slot: int, column: int) -> jax.Array:
        """The block's output columns [column, column + weight_piece_rows),
        projected with the weight piece in ring slot ``slot``: one full-K MXU
        pass, then on FP8 weights the row and output-column scales."""
        weight_ref = projection_weight_vmem_ref.at[slot]
        acc = jax.lax.dot_general(
            projection_x_prepared_ref[...],
            weight_ref[...],
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if is_fp8_projection:
            assert projection_weight_scale_vmem_ref is not None
            assert projection_x_scale_ref is not None
            acc *= projection_x_scale_ref[...][:, None]
            acc *= projection_weight_scale_vmem_ref[pl.ds(column, weight_piece_rows)][
                None, :
            ]
        return acc.astype(hidden_ref.dtype)

    def _finish_weight_ring(segments, width: int, store_piece) -> None:
        """Project one block piece by piece through the weight ring.

        Before each piece, the DMAs of every later piece whose slot has been
        read start, so the block's remaining weight streams in under the
        matmuls before it; each piece waits only for its own slot.
        """
        num_pieces = width // weight_piece_rows
        issued = min(weight_slots - 1, num_pieces)
        if is_fp8_projection:
            assert projection_weight_scale_vmem_ref is not None
            scale_ref = projection_weight_scale_vmem_ref.at[pl.ds(0, width)]
            pltpu.make_async_copy(
                src_ref=scale_ref,
                dst_ref=scale_ref,
                sem=projection_scale_sem,
            ).wait()
        for piece in range(num_pieces):
            while issued < min(piece + weight_slots, num_pieces):
                _start_weight_ring_piece(segments, issued)
                issued += 1
            slot = piece % weight_slots
            slot_ref = projection_weight_vmem_ref.at[slot]
            pltpu.make_async_copy(
                src_ref=slot_ref,
                dst_ref=slot_ref,
                sem=projection_weight_sem.at[slot],
            ).wait()
            store_piece(
                piece,
                _weight_ring_piece_matmul(slot, piece * weight_piece_rows),
            )

    def _start_packed_qkv_copy(
        stage,
        slot,
        destination: int,
    ) -> None:
        is_local = rank == destination
        valid_rows = stage_metadata_ref.rank_valid_rows[stage, rank]
        src_row = stage_metadata_ref.rank_row_start[stage, rank]
        src_prefix = lax.rem(src_row, _TPU_TILE_ROWS)
        valid_groups = lax.select(
            valid_rows > 0,
            pl.cdiv(src_prefix + valid_rows, _TPU_TILE_ROWS),
            0,
        )
        local_groups = lax.select(is_local, valid_groups, 0)
        remote_groups = lax.select(is_local, 0, valid_groups)
        src_group = src_row // _TPU_TILE_ROWS
        dst_group = rank * receive_group_stride

        pltpu.make_async_copy(
            src_ref=projected_qkv_ref.at[
                destination,
                pl.ds(src_group, local_groups),
                :,
                :,
                :,
            ],
            dst_ref=received_qkv_ref.at[
                slot,
                pl.ds(dst_group, local_groups),
                :,
                :,
                :,
            ],
            sem=qkv_recv_sems.at[slot],
        ).start()
        pltpu.make_async_remote_copy(
            src_ref=projected_qkv_ref.at[
                destination,
                pl.ds(src_group, remote_groups),
                :,
                :,
                :,
            ],
            dst_ref=received_qkv_ref.at[
                slot,
                pl.ds(dst_group, remote_groups),
                :,
                :,
                :,
            ],
            send_sem=qkv_send_sems.at[slot],
            recv_sem=qkv_recv_sems.at[slot],
            device_id=_mesh_device_id(
                mesh_axis_names,
                pcp_axis_name,
                destination,
            ),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()

    def _start_qkv_stage(stage) -> None:
        # The last overlapped projection can still be writing HBM even when
        # no catch-up work remains. Publish it before remote DMA reads QKV.
        _wait_projection_output()
        slot = lax.rem(stage, 2)
        for destination in range(pcp_size):
            _start_packed_qkv_copy(stage, slot, destination)

    def _wait_qkv_recv(stage) -> None:
        slot = lax.rem(stage, 2)
        receive_groups = jnp.asarray(0, dtype=jnp.int32)
        for source in range(pcp_size):
            valid_rows = stage_metadata_ref.rank_valid_rows[stage, source]
            src_row = stage_metadata_ref.rank_row_start[stage, source]
            src_prefix = lax.rem(src_row, _TPU_TILE_ROWS)
            receive_groups += lax.select(
                valid_rows > 0,
                pl.cdiv(src_prefix + valid_rows, _TPU_TILE_ROWS),
                0,
            )
        wait_ref = received_qkv_ref.at[
            slot,
            pl.ds(0, receive_groups),
            :,
            :,
            :,
        ]
        pltpu.make_async_copy(
            src_ref=wait_ref,
            dst_ref=wait_ref,
            sem=qkv_recv_sems.at[slot],
        ).wait()

    def _wait_qkv_send(stage, active_stages) -> None:
        is_valid = jnp.logical_and(stage >= 0, stage < active_stages)
        safe_stage = jnp.maximum(stage, 0)
        slot = lax.rem(safe_stage, 2)
        valid_rows = stage_metadata_ref.rank_valid_rows[safe_stage, rank]
        src_row = stage_metadata_ref.rank_row_start[safe_stage, rank]
        src_prefix = lax.rem(src_row, _TPU_TILE_ROWS)
        valid_groups = lax.select(
            valid_rows > 0,
            pl.cdiv(src_prefix + valid_rows, _TPU_TILE_ROWS),
            0,
        )
        remote_groups = lax.select(
            is_valid,
            (pcp_size - 1) * valid_groups,
            0,
        )
        wait_ref = received_qkv_ref.at[
            slot,
            pl.ds(0, remote_groups),
            :,
            :,
            :,
        ]
        pltpu.make_async_copy(
            src_ref=wait_ref,
            dst_ref=wait_ref,
            sem=qkv_send_sems.at[slot],
        ).wait()

    def _start_projection_tile(token_block, out_block) -> None:
        token_row = token_block * projection_token_block_size
        is_qkv, destination, z_group = _projection_job(out_block)

        @pl.when(out_block == 0)
        def _start_projection_x() -> None:
            pltpu.make_async_copy(
                src_ref=hidden_ref.at[
                    pl.ds(token_row, x_stage_rows),
                    :,
                ],
                dst_ref=projection_x_ref,
                sem=projection_x_sem,
            ).start()

        if weight_slots:

            @pl.when(is_qkv)
            def _start_qkv_weight_ring() -> None:
                _start_weight_ring(_qkv_weight_segments(destination), qkv_width)

            @pl.when(jnp.logical_not(is_qkv))
            def _start_z_weight_ring() -> None:
                _start_weight_ring(_z_weight_segments(z_group), shard_value_dim)

            return

        def _start_weight_piece(
            source_row,
            destination_row: int,
            width: int,
        ) -> None:
            pltpu.make_async_copy(
                src_ref=projection_weight_ref.at[
                    pl.ds(source_row, width),
                    :,
                ],
                dst_ref=projection_weight_vmem_ref.at[
                    pl.ds(destination_row, width),
                    :,
                ],
                sem=projection_weight_sem,
            ).start()
            if is_fp8_projection:
                assert projection_weight_scale_ref is not None
                assert projection_weight_scale_vmem_ref is not None
                source = (pl.ds(source_row, width),)
                target = (pl.ds(destination_row, width),)
                if projection_weight_scale_ref.ndim == 2:
                    source = (slice(None),) + source
                    target = (slice(None),) + target
                pltpu.make_async_copy(
                    src_ref=projection_weight_scale_ref.at[source],
                    dst_ref=projection_weight_scale_vmem_ref.at[target],
                    sem=projection_scale_sem,
                ).start()

        @pl.when(is_qkv)
        def _start_qkv() -> None:
            kq_destination = destination // projection_cfg.kq_replication_factor
            q_col = kq_destination * shard_key_dim
            k_col = full_key_dim + kq_destination * shard_key_dim
            v_col = 2 * full_key_dim + destination * shard_value_dim
            _start_weight_piece(q_col, 0, shard_key_dim)
            _start_weight_piece(k_col, shard_key_dim, shard_key_dim)
            _start_weight_piece(
                v_col,
                2 * shard_key_dim,
                shard_value_dim,
            )

        @pl.when(jnp.logical_not(is_qkv))
        def _start_z_group() -> None:
            z_col = projection_cfg.qkv_dim + z_group * shard_value_dim
            _start_weight_piece(z_col, 0, shard_value_dim)

    def _wait_projection_output() -> None:
        pending = projection_pending_out_ref[0]
        is_qkv, _, _ = _projection_job(pending)

        @pl.when(jnp.logical_and(pending >= 0, is_qkv))
        def _wait_qkv() -> None:
            pltpu.make_async_copy(
                src_ref=projection_out_ref,
                dst_ref=projection_out_ref,
                sem=projection_out_sem,
            ).wait()

        @pl.when(jnp.logical_and(pending >= 0, jnp.logical_not(is_qkv)))
        def _wait_z() -> None:
            pltpu.make_async_copy(
                src_ref=projection_z_out_ref,
                dst_ref=projection_z_out_ref,
                sem=projection_out_sem,
            ).wait()

        projection_pending_out_ref[0] = -1

    def _finish_projection_tile(
        token_block,
        out_block,
        *,
        wait_previous,
        wait_final,
    ) -> None:
        @pl.when(wait_previous)
        def _wait_previous_projection_output() -> None:
            _wait_projection_output()

        @pl.when(out_block == 0)
        def _prepare_projection_x() -> None:
            if num_x_stages > 1:
                _prepare_projection_x_in_stages(token_block)
                return
            pltpu.make_async_copy(
                src_ref=projection_x_ref,
                dst_ref=projection_x_ref,
                sem=projection_x_sem,
            ).wait()
            x = projection_x_ref[...]
            if is_fp8_projection:
                dtype_info = jnp.finfo(projection_weight_ref.dtype)
                x_abs_max = jnp.max(jnp.abs(x), axis=1)
                x_scale = x_abs_max.astype(jnp.float32) / float(dtype_info.max)
                x_scale = jnp.where(x_scale == 0, 1.0, x_scale)
                projection_x_prepared_ref[...] = jnp.clip(
                    x.astype(jnp.float32) / x_scale[:, None],
                    float(dtype_info.min),
                    float(dtype_info.max),
                ).astype(projection_weight_ref.dtype)
                assert projection_x_scale_ref is not None
                projection_x_scale_ref[...] = x_scale
            else:
                # Keep the operand reused across the interleaved GDN pipeline
                # separate from the short-lived DMA destination, just as the
                # FP8 path does after quantizing its staging tile.
                projection_x_prepared_ref[...] = x

        is_qkv, destination, z_group = _projection_job(out_block)

        def _finish_matmul(width: int):
            weight_ref = projection_weight_vmem_ref.at[
                pl.ds(0, width),
                :,
            ]
            pltpu.make_async_copy(
                src_ref=weight_ref,
                dst_ref=weight_ref,
                sem=projection_weight_sem,
            ).wait()
            blocked = (
                is_fp8_projection
                and cast(jax.Array, projection_weight_scale_vmem_ref).ndim == 2
            )
            if is_fp8_projection:
                assert projection_weight_scale_vmem_ref is not None
                scale_slice = (pl.ds(0, width),)
                if blocked:
                    scale_slice = (slice(None),) + scale_slice
                scale_ref = projection_weight_scale_vmem_ref.at[scale_slice]
                pltpu.make_async_copy(
                    src_ref=scale_ref,
                    dst_ref=scale_ref,
                    sem=projection_scale_sem,
                ).wait()
            if blocked:
                assert projection_weight_scale_vmem_ref is not None
                assert projection_x_scale_ref is not None
                num_blocks = projection_weight_scale_vmem_ref.shape[0]
                block_k = projection_weight_vmem_ref.shape[1] // num_blocks
                acc = jnp.zeros((projection_token_block_size, width), jnp.float32)
                for block in range(num_blocks):
                    k_slice = pl.ds(block * block_k, block_k)
                    part = jax.lax.dot_general(
                        projection_x_prepared_ref[:, k_slice],
                        projection_weight_vmem_ref[pl.ds(0, width), k_slice],
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    acc += (
                        part
                        * projection_weight_scale_vmem_ref[
                            pl.ds(block, 1), pl.ds(0, width)
                        ]
                    )
                acc *= projection_x_scale_ref[...][:, None]
            else:
                acc = jax.lax.dot_general(
                    projection_x_prepared_ref[...],
                    projection_weight_vmem_ref[pl.ds(0, width), :],
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                if is_fp8_projection:
                    assert projection_weight_scale_vmem_ref is not None
                    assert projection_x_scale_ref is not None
                    acc *= projection_x_scale_ref[...][:, None]
                    acc *= projection_weight_scale_vmem_ref[pl.ds(0, width)][None, :]
            return acc.astype(hidden_ref.dtype)

        def _finish_qkv_weight_ring() -> None:
            def _store_qkv_piece(piece: int, values: jax.Array) -> None:
                tiles = weight_piece_rows // _TPU_TILE_COLUMNS
                projection_out_ref[:, pl.ds(piece * tiles, tiles), :, :] = (
                    pltpu.einshape(
                        "(ab)(cd)->acbd",
                        values,
                        b=_TPU_TILE_ROWS,
                        d=_TPU_TILE_COLUMNS,
                        assert_is_tile_preserving=True,
                    )
                )

            _finish_weight_ring(
                _qkv_weight_segments(destination), qkv_width, _store_qkv_piece
            )

        def _finish_z_weight_ring() -> None:
            segments = _z_weight_segments(z_group)
            if token_major_z:

                def _store_z_piece(piece: int, values: jax.Array) -> None:
                    projection_z_out_ref[
                        :, pl.ds(piece * weight_piece_rows, weight_piece_rows)
                    ] = values

                _finish_weight_ring(segments, shard_value_dim, _store_z_piece)
                return
            pieces: list[jax.Array] = []
            _finish_weight_ring(
                segments,
                shard_value_dim,
                lambda _piece, values: pieces.append(values),
            )
            lanes = shard_value_dim // _TPU_TILE_COLUMNS
            values = jnp.concatenate(pieces, axis=1).reshape(
                projection_token_block_size,
                lanes,
                _TPU_TILE_COLUMNS,
            )
            projection_z_out_ref[...] = jnp.pad(
                values,
                (
                    (0, 0),
                    (0, projection_z_out_ref.shape[-2] - lanes),
                    (0, 0),
                ),
            )

        @pl.when(is_qkv)
        def _finish_qkv() -> None:
            if weight_slots:
                _finish_qkv_weight_ring()
                return
            projection_out_ref[...] = pltpu.einshape(
                "(ab)(cd)->acbd",
                _finish_matmul(qkv_width),
                b=_TPU_TILE_ROWS,
                d=_TPU_TILE_COLUMNS,
                assert_is_tile_preserving=True,
            )

        @pl.when(jnp.logical_not(is_qkv))
        def _finish_z() -> None:
            if weight_slots:
                _finish_z_weight_ring()
                return
            if token_major_z:
                projection_z_out_ref[...] = _finish_matmul(shard_value_dim)
                return
            lanes = shard_value_dim // _TPU_TILE_COLUMNS
            values = _finish_matmul(shard_value_dim).reshape(
                projection_token_block_size,
                lanes,
                _TPU_TILE_COLUMNS,
            )
            projection_z_out_ref[...] = jnp.pad(
                values,
                (
                    (0, 0),
                    (0, projection_z_out_ref.shape[-2] - lanes),
                    (0, 0),
                ),
            )

        token_row = token_block * projection_token_block_size

        @pl.when(is_qkv)
        def _write_qkv_projection() -> None:
            group_start = token_row // _TPU_TILE_ROWS
            num_groups = projection_token_block_size // _TPU_TILE_ROWS
            pltpu.make_async_copy(
                src_ref=projection_out_ref,
                dst_ref=projected_qkv_ref.at[
                    destination,
                    pl.ds(group_start, num_groups),
                    :,
                    :,
                    :,
                ],
                sem=projection_out_sem,
            ).start()

        @pl.when(out_block >= num_qkv_out_blocks)
        def _write_z_projection() -> None:
            if token_major_z:
                # Each block covers whole tiles of z, whether XLA tiles it
                # (8, 128) or (16, 128): token_row is a multiple of the
                # projection token block (a multiple of the communication
                # chunk, and fused_qkvz_projection_pcp_gdn requires the chunk
                # to be a multiple of the 16-row BF16 DMA row tile), and the
                # column range starts on a multiple of 128 lanes.
                z_dst = z_ref.at[
                    pl.ds(
                        pl.multiple_of(token_row, _TPU_TILE_ROWS),
                        projection_token_block_size,
                    ),
                    pl.ds(
                        pl.multiple_of(z_group * shard_value_dim, _TPU_TILE_COLUMNS),
                        shard_value_dim,
                    ),
                ]
            else:
                z_dst = z_ref.at[
                    pl.ds(token_row, projection_token_block_size),
                    z_group,
                    :,
                    :,
                ]
            pltpu.make_async_copy(
                src_ref=projection_z_out_ref,
                dst_ref=z_dst,
                sem=projection_out_sem,
            ).start()

        projection_pending_out_ref[0] = out_block

        @pl.when(wait_final)
        def _wait_final_projection_output() -> None:
            _wait_projection_output()

    def _project_first_token_block() -> None:
        def _project_out_block(out_block, _) -> None:
            _start_projection_tile(0, out_block)
            _finish_projection_tile(
                0,
                out_block,
                wait_previous=out_block > 0,
                wait_final=out_block == num_qkv_out_blocks - 1,
            )

        lax.fori_loop(
            0,
            num_qkv_out_blocks,
            _project_out_block,
            None,
            unroll=False,
        )

    (
        _,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    ) = memory_ref.create_allocs(
        metadata_ref=metadata_ref,
        qkv_ref=compute_qkv_ref,
        b_ref=b_ref,
        a_ref=a_ref,
        out_ref=gdn_out_ref,
        conv_state_ref=state_source_ref,
        recurrent_state_ref=state_source_ref,
        cfg=cfg,
        state_output_ref=state_updates_ref,
    )

    num_state_seqs = state_updates_ref.shape[0]
    pool_granules = memory_ref.granule_view(
        state_source_ref, state_source_ref.shape[:1]
    )
    update_granules = memory_ref.granule_view(
        state_updates_ref, state_updates_ref.shape[:1]
    )
    num_pad_granules = update_granules.shape[1] - state_pad_start
    pad_targets = [(state_pad_src_ref, update_granules)]
    if ckpt_updates_ref is not None:
        assert ckpt_pad_src_ref is not None
        pad_targets.append(
            (
                ckpt_pad_src_ref,
                memory_ref.granule_view(ckpt_updates_ref, ckpt_updates_ref.shape[:1]),
            )
        )

    def _state_pad_copy(seq, src_ref, dst_granules):
        """HBM-to-HBM copy of one sequence's non-state granules.

        It touches only granules past ``state_pad_start``, disjoint from the
        state granules the pipeline writes, so it needs no ordering with them.
        """
        src_block = src_ref[seq]
        size = jnp.where(src_block >= 0, 1, 0)
        return pltpu.make_async_copy(
            pool_granules.at[
                pl.ds(jnp.maximum(src_block, 0), size),
                pl.ds(state_pad_start, num_pad_granules),
            ],
            dst_granules.at[pl.ds(seq, size), pl.ds(state_pad_start, num_pad_granules)],
            state_pad_sem,
        )

    def _start_state_pad_copies() -> None:
        if num_pad_granules == 0:
            return

        def _start(seq, _) -> None:
            for src_ref, dst_granules in pad_targets:
                _state_pad_copy(seq, src_ref, dst_granules).start()

        lax.fori_loop(0, num_state_seqs, _start, None, unroll=False)

    def _wait_state_pad_copies() -> None:
        if num_pad_granules == 0:
            return

        def _wait(seq, _) -> None:
            for src_ref, dst_granules in pad_targets:
                _state_pad_copy(seq, src_ref, dst_granules).wait()

        lax.fori_loop(0, num_state_seqs, _wait, None, unroll=False)

    num_tiles = metadata_ref.num_tiles[...]
    active_stages = stage_metadata_ref.num_stages[...]
    # Static HBM shapes follow the compile bucket, while this live per-rank row
    # end follows only the real requests.  At most one projection token block
    # of tail padding is therefore computed for a short invocation.
    active_projection_token_blocks = pl.cdiv(
        stage_metadata_ref.rank_active_row_end[rank],
        projection_token_block_size,
    )
    num_z_out_blocks = num_projection_out_blocks - num_qkv_out_blocks
    # QKV for token block zero is the only unconditional prologue work.  The
    # remaining queue keeps the original block-major order so the prepared X
    # tile is reused: block-zero Z, then every later block's QKV followed by Z.
    num_projection_work_tiles = lax.select(
        active_projection_token_blocks > 0,
        num_z_out_blocks
        + jnp.maximum(
            active_projection_token_blocks - 1,
            0,
        )
        * num_projection_out_blocks,
        0,
    )

    def _projection_tile_for_work_id(work_id):
        is_first_block_z = work_id < num_z_out_blocks
        later_projection_id = work_id - num_z_out_blocks
        token_block = lax.select(
            is_first_block_z,
            0,
            1 + later_projection_id // num_projection_out_blocks,
        )
        out_block = lax.select(
            is_first_block_z,
            num_qkv_out_blocks + work_id,
            lax.rem(later_projection_id, num_projection_out_blocks),
        )
        return token_block, out_block

    def _run_projection_catchup(stage) -> None:
        catchup_count = stage_metadata_ref.projection_catchup_count[stage, rank]
        work_start = stage_metadata_ref.projection_catchup_start[stage, rank]
        previous_stage = jnp.maximum(stage - 1, 0)
        launch_tile = lax.select(
            stage == 0,
            0,
            stage_metadata_ref.first_tile[previous_stage],
        )

        def _project_missing_tile(index, _) -> None:
            work_id = work_start + index
            token_block, out_block = _projection_tile_for_work_id(work_id)
            _start_projection_tile(token_block, out_block)
            _finish_projection_tile(
                token_block,
                out_block,
                # A preceding overlapped tile leaves its output DMA in flight.
                # Stage zero and stage one's catch-ups both precede pipeline
                # tile zero; when one follows the other, the earlier loop has
                # already drained its final DMA.
                wait_previous=jnp.logical_or(index > 0, launch_tile > 0),
                # QKV DMA may read the just-produced HBM block immediately
                # after this loop, so the final catch-up write must be visible.
                wait_final=index == catchup_count - 1,
            )

        lax.fori_loop(
            0,
            catchup_count,
            _project_missing_tile,
            None,
            unroll=False,
        )

    def _stage_prologue() -> None:
        p_id = pl.program_id(0)
        stage = stage_metadata_ref.tile_stage[p_id]
        is_stage_start = p_id == stage_metadata_ref.first_tile[stage]

        @pl.when(is_stage_start)
        def _start_stage() -> None:
            _wait_qkv_recv(stage)
            next_stage = stage + 1

            @pl.when(next_stage < active_stages)
            def _prefetch_next_stage() -> None:
                # Usually the preceding GDN tiles keep projection ahead.  A
                # highly imbalanced ragged batch can expose too few tiles; in
                # that case project only the live rank's exact missing prefix
                # before its QKV communication reads the HBM blocks.
                _run_projection_catchup(next_stage)

                @pl.when(stage > 0)
                def _reuse_slot() -> None:
                    _wait_qkv_send(stage - 1, active_stages)
                    barrier_slot = lax.rem(stage, 2)
                    _all_rank_barrier(
                        barrier_sems.at[barrier_slot],
                        rank,
                        pcp_size,
                        mesh_axis_names=mesh_axis_names,
                        pcp_axis_name=pcp_axis_name,
                    )

                _start_qkv_stage(next_stage)

    def _compute_gdn_tile_and_exchange_output(
        b_slot_ref,
        a_slot_ref,
        conv_state_in_slot_ref,
        recurrent_in_slot_ref,
        out_slot_ref,
        conv_state_out_slot_ref,
        recurrent_out_slot_ref,
        metadata_ref,
        stage_metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        received_qkv_ref,
        compute_qkv_ref,
        output_stage_ref,
        packed_out_ref,
        output_send_sems,
        output_recv_sems,
    ) -> None:
        # JAX 0.12 removed emit_pipeline's body_prologue hook; running the stage
        # prologue here stays inside scheduler.grid_env() right after copy_in /
        # wait_in and before any tile work.
        _stage_prologue()
        p_id = pl.program_id(0)
        stage = stage_metadata_ref.tile_stage[p_id]
        stage_first_tile = stage_metadata_ref.first_tile[stage]
        is_stage_first_tile = p_id == stage_first_tile

        work_id = p_id + stage_metadata_ref.projection_work_offset[stage, rank]
        projection_is_active = work_id < num_projection_work_tiles
        projection_token_block, projection_out_block = _projection_tile_for_work_id(
            work_id
        )
        safe_next_stage = jnp.minimum(stage + 1, active_stages - 1)
        next_stage_catchup = lax.select(
            stage + 1 < active_stages,
            stage_metadata_ref.projection_catchup_count[safe_next_stage, rank],
            0,
        )
        projection_dma_was_drained = jnp.logical_or(
            jnp.logical_and(
                stage == 0,
                stage_metadata_ref.projection_catchup_count[0, rank] > 0,
            ),
            next_stage_catchup > 0,
        )

        @pl.when(projection_is_active)
        def _prefetch_projection_tile() -> None:
            _start_projection_tile(
                projection_token_block,
                projection_out_block,
            )

        @pl.when(jnp.logical_and(is_stage_first_tile, stage >= 2))
        def _reuse_output_stage_slot() -> None:
            # A slot is reused only after every send sourced from it and every
            # receive targeting its paired semaphore have completed.
            _wait_output_stage(
                stage - 2,
                active_stages,
                output_stage_ref,
                packed_out_ref,
                output_send_sems,
                output_recv_sems,
            )

        compute_tile = functools.partial(
            _compute_gdn_tile,
            b_slot_ref,
            a_slot_ref,
            conv_state_in_slot_ref,
            recurrent_in_slot_ref,
            out_slot_ref,
            conv_state_out_slot_ref,
            recurrent_out_slot_ref,
            metadata_ref,
            stage_metadata_ref,
            weights_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
            received_qkv_ref,
            compute_qkv_ref,
            cfg=cfg,
            comm_chunk_size=comm_chunk_size,
        )
        tile_ckpt_mode = stage_metadata_ref.tile_ckpt_mode
        if tile_ckpt_mode is None:
            compute_tile()
        else:
            assert carry_conv_scratch_ref is not None
            assert carry_recurrent_scratch_ref is not None
            assert conv_carry_backup_ref is not None
            assert recurrent_carry_backup_ref is not None
            assert ckpt_updates_ref is not None
            assert ckpt_sem is not None
            ckpt_mode = tile_ckpt_mode[p_id]
            is_shadow_tile = ckpt_mode == pcp_metadata.PREFILL_CKPT_SHADOW

            # Back up the carry to HBM before the shadow tile to avoid adding
            # VMEM pressure.
            pl.when(is_shadow_tile)(
                functools.partial(
                    _copy_prefill_ckpt_carry,
                    conv_carry_backup_ref,
                    recurrent_carry_backup_ref,
                    carry_conv_scratch_ref,
                    carry_recurrent_scratch_ref,
                    ckpt_sem,
                )
            )
            compute_tile()
            pl.when(ckpt_mode != pcp_metadata.PREFILL_CKPT_NONE)(
                functools.partial(
                    _export_prefill_ckpt,
                    metadata_ref,
                    p_id,
                    conv_state_out_slot_ref,
                    recurrent_out_slot_ref,
                    ckpt_updates_ref,
                    ckpt_sem,
                    cfg=cfg,
                )
            )
            # Restore the pre-shadow carry; the real tile that follows
            # overwrites the shadow's output rows.
            pl.when(is_shadow_tile)(
                functools.partial(
                    _copy_prefill_ckpt_carry,
                    carry_conv_scratch_ref,
                    carry_recurrent_scratch_ref,
                    conv_carry_backup_ref,
                    recurrent_carry_backup_ref,
                    ckpt_sem,
                )
            )

        @pl.when(projection_is_active)
        def _compute_projection_tile() -> None:
            _finish_projection_tile(
                projection_token_block,
                projection_out_block,
                wait_previous=jnp.logical_and(
                    work_id > 0,
                    jnp.logical_not(
                        jnp.logical_and(
                            is_stage_first_tile,
                            projection_dma_was_drained,
                        )
                    ),
                ),
                wait_final=(work_id == num_projection_work_tiles - 1),
            )

        output_slot = lax.rem(stage, 2)
        output_stage_ref[
            output_slot,
            pl.ds(stage_metadata_ref.tile_row_in_stage[p_id], cfg.tile_size),
            :,
            :,
        ] = out_slot_ref[0].reshape(
            cfg.tile_size,
            cfg.num_v_heads,
            cfg.v_head_dim,
        )

        is_stage_last_tile = (
            p_id == stage_first_tile + stage_metadata_ref.num_tiles[stage] - 1
        )

        @pl.when(is_stage_last_tile)
        def _finish_output_stage() -> None:
            _start_output_stage(
                stage,
                output_stage_ref,
                packed_out_ref,
                output_send_sems,
                output_recv_sems,
            )

    pipeline_func = pltpu.emit_pipeline(
        body=_compute_gdn_tile_and_exchange_output,
        grid=(num_tiles,),
        in_specs=(
            b_alloc.spec,
            a_alloc.spec,
            conv_in_alloc.spec,
            recurrent_in_alloc.spec,
        ),
        out_specs=(
            out_alloc.spec,
            conv_out_alloc.spec,
            recurrent_out_alloc.spec,
        ),
    )

    @pl.with_scoped(
        allocations=(
            b_alloc,
            a_alloc,
            conv_in_alloc,
            recurrent_in_alloc,
            out_alloc,
            conv_out_alloc,
            recurrent_out_alloc,
        ),
    )
    def _run(
        gdn_out_ref,
        packed_out_hbm_ref,
        output_send_sems,
        output_recv_sems,
        barrier_sems,
        allocations,
    ) -> None:
        # Non-state granules of each compact update are independent of all
        # compute; overlap their copy with the whole schedule.
        _start_state_pad_copies()

        # Only QKV from the first live projection block is unconditional
        # critical-path work. Subsequent QKVZ blocks are overlapped below and
        # dynamically caught up only when a ragged stage reaches them early.
        @pl.when(active_projection_token_blocks > 0)
        def _project_first_live_token_block() -> None:
            _project_first_token_block()

        @pl.when(active_stages > 0)
        def _start_first_qkv_stage() -> None:
            _run_projection_catchup(0)
            _start_qkv_stage(0)

        pipeline_func(
            b_ref,
            a_ref,
            state_source_ref,
            state_source_ref,
            gdn_out_ref,
            # The state outputs write to the compact updates
            # (`state_output_ref` above); the pool stays a read-only input.
            state_source_ref,
            state_source_ref,
            scratches=(
                metadata_ref,
                stage_metadata_ref,
                weights_ref,
                carry_conv_scratch_ref,
                carry_recurrent_scratch_ref,
                received_qkv_ref,
                compute_qkv_ref,
                output_stage_ref,
                packed_out_hbm_ref,
                output_send_sems,
                output_recv_sems,
            ),
            allocations=allocations,
        )

        # If the live batch did not expose enough GDN tiles to hide all of its
        # Z projection, finish only that real queue suffix here.  The loop bound
        # is runtime data and is independent of the compile bucket capacity.
        projection_work_end = (
            num_tiles + stage_metadata_ref.projection_work_offset_end[rank]
        )
        remaining_projection_tiles = jnp.maximum(
            num_projection_work_tiles - projection_work_end,
            0,
        )

        def _finish_projection_tail(index, _) -> None:
            work_id = projection_work_end + index
            token_block, out_block = _projection_tile_for_work_id(work_id)
            _start_projection_tile(token_block, out_block)
            _finish_projection_tile(
                token_block,
                out_block,
                wait_previous=work_id > 0,
                wait_final=index == remaining_projection_tiles - 1,
            )

        lax.fori_loop(
            0,
            remaining_projection_tiles,
            _finish_projection_tail,
            None,
            unroll=False,
        )

        # All earlier send semaphores were drained before their slot was
        # reused. Only the final two stages can still be outstanding.
        _wait_qkv_send(active_stages - 2, active_stages)
        _wait_qkv_send(active_stages - 1, active_stages)
        _wait_output_stage(
            active_stages - 2,
            active_stages,
            output_stage_ref,
            packed_out_hbm_ref,
            output_send_sems,
            output_recv_sems,
        )
        _wait_output_stage(
            active_stages - 1,
            active_stages,
            output_stage_ref,
            packed_out_hbm_ref,
            output_send_sems,
            output_recv_sems,
        )

        _wait_state_pad_copies()

        # A two-phase final barrier prevents a fast rank from entering the next
        # invocation and reusing this remote-copy schedule while a peer is still
        # leaving the current one.
        _all_rank_barrier(
            barrier_sems.at[0],
            rank,
            pcp_size,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
        )
        _all_rank_barrier(
            barrier_sems.at[1],
            rank,
            pcp_size,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
        )

    _run(
        gdn_out_ref,
        packed_out_ref,
        output_send_sems,
        output_recv_sems,
        barrier_sems,
    )


def _projection_token_block_size(
    shard_value_dim: int,
    comm_chunk_size: int,
    requested_rows: int = 0,
    local_num_tokens: int | None = None,
) -> int:
    """Token rows each projection step covers for a PCP-local Z shard width.

    Z shards that fit one physical tile project two communication chunks per
    step. Wider shards grow the live projection output and GDN state, so they
    project one chunk per step.

    A nonzero ``requested_rows`` (a multiple of the communication chunk)
    overrides that rule. Every step streams each FP8 weight block from HBM,
    so larger steps read the weights once per that many rows. The step is
    the largest common divisor of the request and the rank's rows, so every
    compile size keeps whole steps.
    """
    if requested_rows:
        if requested_rows < 0 or requested_rows % comm_chunk_size != 0:
            raise ValueError(
                "The QKVZ projection step must be a positive multiple of the "
                f"PCP communication chunk: {requested_rows=} {comm_chunk_size=}."
            )
        if local_num_tokens is None:
            return requested_rows
        return math.gcd(requested_rows, local_num_tokens)
    if shard_value_dim > _TPU_TILE_ROWS * _TPU_TILE_COLUMNS:
        return comm_chunk_size
    return 2 * comm_chunk_size


def _scatter_state_updates(
    pool: jax.Array,
    state_updates: jax.Array,
    state_dst: jax.Array,
    num_seqs: jax.Array,
) -> jax.Array:
    """Write each compact update to the first slices of its pool block.

    ``state_updates[s]`` replaces ``pool[state_dst[s], :k]``; sequences with
    ``state_dst[s] < 0`` are skipped. Native dynamic slices keep the mutation
    visible to XLA, so the donated pool is updated without a copy.
    """
    start_tail = (0,) * (pool.ndim - 1)

    def _apply_one(seq, pool):
        dst = state_dst[seq]

        def _write(pool):
            update = lax.dynamic_index_in_dim(state_updates, seq, keepdims=True)
            return lax.dynamic_update_slice(pool, update, (dst, *start_tail))

        return lax.cond(dst >= 0, _write, lambda pool: pool, pool)

    # A runtime loop scales with the live request count rather than the
    # compile bucket's maximum sequence capacity.
    return lax.fori_loop(0, num_seqs, _apply_one, pool)


@functools.partial(
    jax.jit,
    donate_argnames=("state_source",),
    static_argnames=(
        "n_kq",
        "n_v",
        "d_k",
        "d_v",
        "kernel_size",
        "pcp_size",
        "comm_chunk_size",
        "mixed_tile_size",
        "compute_precision",
        "mesh_axis_names",
        "pcp_axis_name",
        "recurrent_state_dtype",
        "vectorized_metadata",
        "token_major_output",
        "projection_token_rows",
        "projection_weight_slots",
        "norm_eps",
    ),
)
def fused_qkvz_projection_pcp_gdn(
    hidden_states: jax.Array,
    qkvz_weight: jax.Array,
    qkvz_weight_scale: jax.Array | None,
    b: jax.Array,
    a: jax.Array,
    state_source: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pcp_size: int,
    comm_chunk_size: int,
    mesh_axis_names: tuple[str, ...],
    pcp_axis_name: str,
    recurrent_state_dtype: jnp.dtype = jnp.float32.dtype,
    mixed_tile_size: int = 64,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    prefill_ckpt_offsets: jax.Array | None = None,
    prefill_ckpt_indices: jax.Array | None = None,
    vectorized_metadata: bool = False,
    token_major_output: bool = False,
    projection_token_rows: int = 0,
    norm_weight: jax.Array | None = None,
    norm_eps: float | None = None,
    projection_weight_slots: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run ragged PCP prefill with fused QKVZ projection and communication.

    hidden_states is the rank-local token shard. b and a have already been
    exchanged and restored to global request-major order for the PCP-local
    value-head shard. state_source is this rank's unified KV pool, reshaped
    so dim 0 indexes logical state blocks and its two minor dims are the
    compact (packing, lanes) layout; the recurrent region (in
    recurrent_state_dtype) and the fp32 conv region are addressed exactly as
    in the non-PCP V3 kernel. The kernel only reads the pool; final states
    come back as compact per-sequence updates that are scattered into the
    donated pool. Runtime stage metadata
    handles mixed request lengths and arbitrary absolute query offsets without
    expanding active work to the compile bucket.

    prefill_ckpt_offsets and prefill_ckpt_indices ([max_num_seqs] int32, passed
    together or both None) request internal prefill checkpoints: for each
    sequence with 0 < offset < query_len and index >= 0, the state after its
    first offset global logical query tokens is written, encoded like the
    final state, to block index of this rank's pool shard.

    vectorized_metadata builds the stage metadata without while loops; the
    arrays are the same.

    The GDN output and z come back as [local tokens, n_v, d_v], or, with
    token_major_output, as [local tokens, n_v * d_v]: token-major like
    attention's o_proj input, which the gated norm and the FP8 quantize after
    this op read without a transpose.

    projection_token_rows, when nonzero, sets the rank-local rows each
    in-kernel QKVZ projection step covers (``_projection_token_block_size``);
    0 keeps one or two communication chunks. The values are the same.

    projection_weight_slots, when nonzero (two or more), streams each QKVZ
    output block's weight through that many VMEM slots of
    ``_projection_weight_piece_rows`` output rows instead of one buffer as
    wide as the block, so each piece's matmul overlaps the DMAs of the pieces
    after it and the buffer shrinks. Each output element is the same K
    reduction and scale multiplies, so the values are the same. It was
    measured faster than the one buffer with 512-row pieces and slower with
    pieces forced to 256 or 128 rows. K-blocked FP8 weight scales keep the
    block-wide buffer (``_projection_weight_slots``).

    With norm_weight ([d_v], needs token_major_output) and norm_eps, the gated
    RMSNorm and out_proj's per-token FP8 quantize run here as one Pallas
    kernel (norm_quant.gated_norm_fp8_quantize), which masks z's unwritten rows
    itself, and the op returns (pool, FP8 [local tokens, n_v * d_v], float32
    [local tokens, 1] row scales) in place of the output and z.
    """
    if (norm_weight is None) != (norm_eps is None):
        raise ValueError("norm_weight and norm_eps come together or not at all.")
    if norm_weight is not None and not token_major_output:
        raise ValueError(
            "The fused gated norm + FP8 quantize needs token_major_output."
        )
    if pcp_size <= 1:
        raise ValueError("The PCP fused GDN kernel requires pcp_size > 1.")
    if projection_weight_slots < 0 or projection_weight_slots == 1:
        raise ValueError(
            "projection_weight_slots must be 0 (one block-wide weight buffer) "
            f"or at least 2, got {projection_weight_slots}."
        )
    if pcp_axis_name not in mesh_axis_names:
        raise ValueError(
            f"PCP axis {pcp_axis_name!r} is absent from mesh axes {mesh_axis_names!r}."
        )
    if mesh_axis_names.count(pcp_axis_name) != 1:
        raise ValueError(
            f"PCP axis {pcp_axis_name!r} must occur exactly once in mesh axes "
            f"{mesh_axis_names!r}."
        )
    if comm_chunk_size <= 0:
        raise ValueError("comm_chunk_size must be positive.")
    dma_row_alignment = fused_qkvz_pcp_dma_row_alignment(hidden_states.dtype.itemsize)
    if comm_chunk_size % dma_row_alignment != 0:
        raise ValueError(
            "comm_chunk_size must align to the TPU VMEM row tile: "
            f"{comm_chunk_size=} {dma_row_alignment=}."
        )
    geometry = derive_gdn_head_geometry(n_kq, n_v, pcp_size)
    if b.shape != a.shape:
        raise ValueError(f"b and a shapes must match, got {b.shape} and {a.shape}.")
    if jnp.dtype(recurrent_state_dtype) not in (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.bfloat16),
    ):
        raise NotImplementedError(
            "GDN v3 needs an fp32 or bf16 recurrent state; got "
            f"{recurrent_state_dtype}."
        )
    has_prefill_ckpt = prefill_ckpt_offsets is not None
    if has_prefill_ckpt != (prefill_ckpt_indices is not None):
        raise ValueError(
            "prefill_ckpt_offsets and prefill_ckpt_indices must be passed together."
        )
    if (
        prefill_ckpt_offsets is not None
        and prefill_ckpt_indices is not None
        and (
            prefill_ckpt_offsets.shape != state_indices.shape
            or prefill_ckpt_indices.shape != state_indices.shape
        )
    ):
        raise ValueError(
            "Prefill checkpoint offsets and indices must match state_indices: "
            f"{prefill_ckpt_offsets.shape=} {prefill_ckpt_indices.shape=} "
            f"{state_indices.shape=}."
        )

    global_batch_size = b.shape[0]
    local_num_tokens = hidden_states.shape[0]
    if global_batch_size != local_num_tokens * pcp_size:
        raise ValueError(
            "Global BA rows must equal PCP size times local hidden-state rows: "
            f"{global_batch_size=} local_rows={local_num_tokens} "
            f"{pcp_size=}."
        )
    if local_num_tokens % comm_chunk_size != 0:
        raise ValueError(
            "Rank-local hidden-state rows must be divisible by comm_chunk_size: "
            f"local_rows={local_num_tokens} {comm_chunk_size=}."
        )

    full_key_dim = n_kq * d_k
    full_value_dim = n_v * d_v
    local_n_kq = geometry.local_num_kq_heads
    local_n_v = geometry.local_num_v_heads
    shard_key_dim = local_n_kq * d_k
    shard_value_dim = local_n_v * d_v
    local_dim = 2 * shard_key_dim + shard_value_dim
    expected_local_qkv_dim = 2 * full_key_dim + full_value_dim
    projection_token_block_size = _projection_token_block_size(
        shard_value_dim,
        comm_chunk_size,
        projection_token_rows,
        local_num_tokens,
    )
    projection_out_block_size = local_dim
    expected_qkvz_dim = expected_local_qkv_dim + full_value_dim
    if hidden_states.ndim != 2 or qkvz_weight.ndim != 2:
        raise ValueError(
            "Projection fusion requires rank-2 hidden states and QKVZ weight."
        )
    if hidden_states.dtype != jnp.bfloat16:
        raise ValueError(
            f"Projection fusion requires BF16 hidden states, got {hidden_states.dtype}."
        )
    is_fp8_projection = qkvz_weight.dtype == jnp.float8_e4m3fn
    if is_fp8_projection:
        if qkvz_weight_scale is None or qkvz_weight_scale.dtype != jnp.float32:
            raise ValueError("FP8 projection requires an FP32 weight scale.")
        qkvz_weight_scale = normalize_projection_scale(
            qkvz_weight.shape, qkvz_weight_scale
        )
    elif qkvz_weight.dtype == jnp.bfloat16:
        if qkvz_weight_scale is not None:
            raise ValueError("BF16 projection weights must not have a scale.")
    else:
        raise ValueError(
            "Projection fusion requires BF16 or float8_e4m3fn "
            f"weights, got {qkvz_weight.dtype}."
        )
    if hidden_states.shape[1] != qkvz_weight.shape[1]:
        raise ValueError(
            "Projection input and weight K dimensions differ: "
            f"{hidden_states.shape[1]} and "
            f"{qkvz_weight.shape[1]}."
        )
    if qkvz_weight.shape[0] != expected_qkvz_dim:
        raise ValueError(
            "Unexpected QKVZ projection width: "
            f"expected={expected_qkvz_dim}, "
            f"got={qkvz_weight.shape[0]}."
        )
    if local_num_tokens % projection_token_block_size != 0:
        raise ValueError(
            "Rank-local tokens must be divisible by the "
            "projection token block: "
            f"{local_num_tokens=} "
            f"{projection_token_block_size=}."
        )
    if comm_chunk_size % _TPU_TILE_ROWS != 0:
        raise ValueError(
            "The PCP communication chunk must be divisible by the TPU tile "
            f"height ({_TPU_TILE_ROWS}), got {comm_chunk_size=}."
        )
    if hidden_states.shape[1] % 256 != 0:
        raise ValueError(
            "Projection K dimension must be MXU aligned to 256, "
            f"got {hidden_states.shape[1]}."
        )
    if (
        shard_key_dim % _TPU_TILE_COLUMNS != 0
        or shard_value_dim % _TPU_TILE_COLUMNS != 0
    ):
        raise ValueError(
            "QKVZ projection requires tile-aligned PCP-local shards: "
            f"{shard_key_dim=} {shard_value_dim=} "
            f"{projection_out_block_size=}."
        )
    weight_slots = _projection_weight_slots(
        projection_weight_slots,
        None if qkvz_weight_scale is None else qkvz_weight_scale.shape,
    )
    projection_cfg = _ProjectionConfig(
        token_block_size=projection_token_block_size,
        out_block_size=projection_out_block_size,
        qkv_dim=expected_local_qkv_dim,
        full_key_dim=full_key_dim,
        kq_replication_factor=geometry.kq_replication_factor,
        # A requested step stages its hidden rows one communication chunk at
        # a time, so the larger step adds only its FP8 copy to VMEM.
        x_stage_rows=comm_chunk_size if projection_token_rows else 0,
        weight_slots=weight_slots,
        weight_piece_rows=(
            _projection_weight_piece_rows(
                local_dim,
                shard_value_dim,
                hidden_states.shape[1],
                qkvz_weight.dtype.itemsize,
            )
            if weight_slots
            else 0
        ),
    )

    if b.shape[1] != local_n_v:
        raise ValueError(f"Expected {local_n_v} PCP-local BA heads, got {b.shape[1]}.")
    if state_source.ndim < 3:
        raise ValueError(
            "The unified state source must have at least three "
            f"dimensions, got {state_source.shape}."
        )
    state_packing = 4 // state_source.dtype.itemsize
    # Ensure compact layout is used.
    assert state_source.shape[-2] == state_packing

    global_stage_tokens = pcp_size * comm_chunk_size
    tile_size = min(mixed_tile_size, global_stage_tokens, global_batch_size)
    if global_stage_tokens % tile_size != 0:
        raise ValueError(
            "The global PCP communication stage must be divisible by the GDN "
            f"compute tile: {global_stage_tokens=} {tile_size=}."
        )
    num_qkv_out_blocks = pcp_size
    num_z_out_blocks = pcp_size
    num_projection_out_blocks = num_qkv_out_blocks + num_z_out_blocks

    act_out_dtype = hidden_states.dtype

    b = b.astype(jnp.float32)
    a = a.astype(jnp.float32)
    conv_weight = conv_weight.swapaxes(0, 2).astype(jnp.float32)
    conv_bias = None if conv_bias is None else conv_bias.astype(jnp.float32)

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    mxu_column_size = int(tpu_info.mxu_column_size)
    aligned_num_v_heads = pl.cdiv(local_n_v, num_lanes) * num_lanes
    num_v_padding = aligned_num_v_heads - local_n_v
    b = jnp.pad(b, ((0, 0), (0, num_v_padding))).reshape(
        global_batch_size, 1, aligned_num_v_heads
    )
    a = jnp.pad(a, ((0, 0), (0, num_v_padding))).reshape(
        global_batch_size, 1, aligned_num_v_heads
    )

    cfg = config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=jnp.float32.dtype,
            act_out=act_out_dtype,
            compute=compute_precision,
            recurrent_state=jnp.dtype(recurrent_state_dtype),
            conv_state=jnp.float32.dtype,
        ),
        batch_size=global_batch_size,
        dim_size=local_dim,
        kernel_size=kernel_size,
        tile_size=tile_size,
        num_kq_heads=local_n_kq,
        num_v_heads=local_n_v,
        kq_head_dim=d_k,
        v_head_dim=d_v,
        is_shared=True,
        num_lanes=num_lanes,
        mxu_column_size=mxu_column_size,
    )
    receive_group_stride = _qkv_receive_group_stride(comm_chunk_size, tile_size)

    # Compact state updates: the first ``state_slices`` dim-1 slices of each
    # logical pool block, which is enough to hold every state granule.
    # Trimming only leading dims keeps the physical granule order, so a
    # granule index means the same bytes in the pool and in the update.
    granule_bytes = 4 * pltpu.get_tpu_info().num_lanes
    slice_bytes = math.prod(state_source.shape[2:]) * state_source.dtype.itemsize
    if slice_bytes % granule_bytes != 0:
        raise ValueError(
            f"Pool block slices of {slice_bytes} bytes are not a whole number "
            f"of {granule_bytes}-byte granules: {state_source.shape}."
        )
    conv_state_bytes = (
        cfg.prev_kernel_size * cfg.dim_size * jnp.dtype(cfg.dtypes.conv_state).itemsize
    )
    state_granules = cfg.conv_hbm_offset + pl.cdiv(conv_state_bytes, granule_bytes)
    state_slices = pl.cdiv(state_granules * granule_bytes, slice_bytes)
    if state_slices > state_source.shape[1]:
        raise ValueError(
            f"GDN state of {state_granules} granules does not fit a pool block "
            f"{state_source.shape[1:]}."
        )
    num_state_seqs = state_indices.shape[0]
    state_updates_shape = jax.ShapeDtypeStruct(
        (num_state_seqs, state_slices, *state_source.shape[2:]),
        state_source.dtype,
    )
    # A sequence is written back iff the kernel produced its final state:
    # it lies in [0, distribution[-1]), has tokens, and has a real block.
    seq_ids = jnp.arange(num_state_seqs, dtype=jnp.int32)
    seq_starts = query_start_loc[:num_state_seqs]
    seq_ends = query_start_loc[1 : num_state_seqs + 1]
    has_tokens = seq_ends > seq_starts
    write_back = (
        (seq_ids < distribution[-1])
        & has_tokens
        & (state_indices >= 0)
        & (state_indices < state_source.shape[0])
    )
    state_dst = jnp.where(write_back, state_indices, -1).astype(jnp.int32)
    ckpt_dst = None
    if prefill_ckpt_offsets is not None and prefill_ckpt_indices is not None:
        # Normalize invalid, unreserved or out-of-range entries to (0, -1) so
        # no tile exports them and _scatter_state_updates skips them.
        prefill_ckpt_offsets, prefill_ckpt_indices = (
            pcp_metadata.mask_prefill_ckpt_requests(
                prefill_ckpt_offsets.astype(jnp.int32),
                prefill_ckpt_indices.astype(jnp.int32),
                seq_ends - seq_starts,
            )
        )
        ckpt_write_back = (
            (seq_ids < distribution[-1])
            & (prefill_ckpt_indices >= 0)
            & (prefill_ckpt_indices < state_source.shape[0])
        )
        ckpt_dst = jnp.where(ckpt_write_back, prefill_ckpt_indices, -1)
        prefill_ckpt_offsets = jnp.where(ckpt_write_back, prefill_ckpt_offsets, 0)

    metadata_obj, stage_metadata_obj = pcp_metadata.compute_pcp_stage_metadata(
        cfg=cfg,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        # The non-PCP V3 wrapper sends the leading decode segment to a
        # separate batched kernel.  This fused PCP op has no such sibling:
        # it must cover that segment with the correctness-first PER_SEQ
        # path as well.  Skipping ``distribution[0]`` requests makes a
        # decode-only batch produce zero active tiles.
        start_seq=jnp.zeros_like(distribution[0]),
        end_seq=distribution[-1],
        pcp_size=pcp_size,
        comm_chunk_size=comm_chunk_size,
        projection_token_block_size=projection_cfg.token_block_size,
        num_qkv_out_blocks=num_qkv_out_blocks,
        num_projection_out_blocks=num_projection_out_blocks,
        prefill_ckpt_offsets=prefill_ckpt_offsets,
        vectorized=vectorized_metadata,
    )
    metadata_spec = jax.tree.map(
        lambda _: pl.BlockSpec(memory_space=pltpu.SMEM),
        metadata_obj,
    )
    stage_metadata_spec = jax.tree.map(
        lambda _: pl.BlockSpec(memory_space=pltpu.SMEM),
        stage_metadata_obj,
    )

    conv_weights = memory_ref.ConvWeightsRef(
        weight=conv_weight,
        bias=conv_bias,
    )
    gdn_weights = memory_ref.GDNWeightsRef(
        a_log=a_log,
        dt_bias=dt_bias,
    )
    weights = memory_ref.WeightRefs(
        conv=conv_weights,
        gdn=gdn_weights,
    )
    weights_spec = jax.tree.map(
        lambda _: pl.BlockSpec(memory_space=pltpu.VMEM),
        weights,
    )

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    gdn_out_shape = cfg.get_out_shape()
    zero_gdn_out = jnp.zeros(gdn_out_shape.shape, gdn_out_shape.dtype)
    packed_out_shape = (
        local_num_tokens,
        pcp_size,
        local_n_v,
        d_v,
    )
    zero_packed_out = jnp.zeros(packed_out_shape, act_out_dtype)
    projected_qkv_shape = jax.ShapeDtypeStruct(
        (
            pcp_size,
            local_num_tokens // _TPU_TILE_ROWS,
            local_dim // _TPU_TILE_COLUMNS,
            _TPU_TILE_ROWS,
            _TPU_TILE_COLUMNS,
        ),
        act_out_dtype,
    )
    # The value shard may span several physical tiles (e.g. 2048 channels
    # with PCP8). Keep the same layout and round the sublane extent up to a
    # whole tile instead of requiring the entire shard to fit one tile.
    z_tile_rows = (
        pl.cdiv(shard_value_dim, _TPU_TILE_ROWS * _TPU_TILE_COLUMNS) * _TPU_TILE_ROWS
    )
    z_shape = jax.ShapeDtypeStruct(
        (
            (local_num_tokens, num_z_out_blocks * shard_value_dim)
            if token_major_output
            else (
                local_num_tokens,
                num_z_out_blocks,
                z_tile_rows,
                _TPU_TILE_COLUMNS,
            )
        ),
        act_out_dtype,
    )
    projection_scratch_shapes = (
        pltpu.SemaphoreType.DMA,
        (
            pltpu.SemaphoreType.DMA((projection_cfg.weight_slots,))
            if projection_cfg.weight_slots
            else pltpu.SemaphoreType.DMA
        ),
        pltpu.SemaphoreType.DMA if is_fp8_projection else None,
        pltpu.SemaphoreType.DMA,
        pltpu.VMEM(
            (projection_cfg.x_stage_rows_or_block, hidden_states.shape[1]),
            hidden_states.dtype,
        ),
        pltpu.VMEM(
            (projection_cfg.token_block_size, hidden_states.shape[1]),
            qkvz_weight.dtype,
        ),
        pltpu.VMEM(
            (projection_cfg.token_block_size,),
            jnp.float32,
        )
        if is_fp8_projection
        else None,
        pltpu.VMEM(
            (
                (
                    projection_cfg.weight_slots,
                    projection_cfg.weight_piece_rows,
                    hidden_states.shape[1],
                )
                if projection_cfg.weight_slots
                else (projection_cfg.out_block_size, hidden_states.shape[1])
            ),
            qkvz_weight.dtype,
        ),
        pltpu.VMEM(
            (
                (qkvz_weight_scale.shape[0], projection_cfg.out_block_size)
                if qkvz_weight_scale.ndim == 2
                else (projection_cfg.out_block_size,)
            ),
            qkvz_weight_scale.dtype,
        )
        if is_fp8_projection
        else None,
        pltpu.VMEM(
            (
                projection_cfg.token_block_size // _TPU_TILE_ROWS,
                projection_cfg.out_block_size // _TPU_TILE_COLUMNS,
                _TPU_TILE_ROWS,
                _TPU_TILE_COLUMNS,
            ),
            act_out_dtype,
        ),
        pltpu.VMEM(
            (
                (projection_cfg.token_block_size, shard_value_dim)
                if token_major_output
                else (
                    projection_cfg.token_block_size,
                    z_tile_rows,
                    _TPU_TILE_COLUMNS,
                )
            ),
            act_out_dtype,
        ),
        pltpu.SMEM((1,), jnp.int32),
    )
    carry_shapes = cfg.get_scratch_shape_dict()
    if has_prefill_ckpt:
        # Append checkpoint outputs and HBM carry backups at the end to preserve
        # existing input_output_aliases indices.
        ckpt_out_shapes = (
            state_updates_shape,
            *(
                jax.ShapeDtypeStruct(carry_shapes[name].shape, jnp.float32)
                for name in ("carry_conv_scratch_ref", "carry_recurrent_scratch_ref")
            ),
        )
        ckpt_out_specs = (hbm_spec,) * 3
        ckpt_pad_src_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
        ckpt_sem_shape = pltpu.SemaphoreType.DMA
    else:
        ckpt_out_shapes = ckpt_out_specs = (None,) * 3
        ckpt_pad_src_spec = ckpt_sem_shape = None
    # Pallas aliases index flattened array leaves; a missing BF16 scale has
    # no leaf. Derive the output-buffer positions from the actual prefix.
    output_input_offset = len(
        jax.tree_util.tree_leaves(
            (
                metadata_obj,
                stage_metadata_obj,
                hidden_states,
                qkvz_weight,
                qkvz_weight_scale,
                b,
                a,
                state_source,
                state_dst,
                ckpt_dst,
            )
        )
    )
    # The pool is deliberately NOT aliased to an output. XLA keeps a whole
    # copy of any buffer aliased through this communicating kernel (measured:
    # two pool-sized copies per call), so the kernel only reads the pool and
    # emits compact per-sequence updates that are scattered back below.
    input_output_aliases = {
        output_input_offset: 0,
        output_input_offset + 1: 1,
    }
    kernel_name = (
        "fused_pcp_qkvz_projection_gdn_per_seq_compact_qkv"
        f"_c{comm_chunk_size}_p{pcp_size}_pooled"
        f"{'_ztm' if token_major_output else ''}"
        f"{f'_pb{projection_token_block_size}' if projection_token_rows else ''}"
        + (
            f"_wr{projection_cfg.weight_slots}x{projection_cfg.weight_piece_rows}"
            if projection_cfg.weight_slots
            else ""
        )
    )
    # The compiler may retain more transient tiles as this limit rises. Use
    # the same 90% hardware budget as the production GMM kernels.
    vmem_limit_bytes = int(0.90 * pltpu.get_tpu_info().vmem_capacity_bytes)
    if projection_token_rows:
        # A larger projection step keeps more FP8 hidden rows and output
        # tiles in VMEM: 256 rows with Qwen3.8's 2560-wide QKV block scope
        # 58.0 MiB, past the 90% budget (57.6 MiB); 512 rows scope 62.3 MiB.
        vmem_limit_bytes = int(0.95 * pltpu.get_tpu_info().vmem_capacity_bytes)

    (
        gdn_out,
        packed_out,
        state_updates,
        _projected_qkv,
        z,
        active_rows,
        ckpt_updates,
        _conv_carry_backup,
        _recurrent_carry_backup,
    ) = pl.pallas_call(
        functools.partial(
            _pcp_qkvz_projection_gdn_outer_kernel,
            cfg=cfg,
            pcp_size=pcp_size,
            comm_chunk_size=comm_chunk_size,
            projection_cfg=projection_cfg,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            state_pad_start=state_granules,
            token_major_z=token_major_output,
        ),
        out_shape=(
            zero_gdn_out,
            zero_packed_out,
            state_updates_shape,
            projected_qkv_shape,
            z_shape,
            jax.ShapeDtypeStruct((1,), jnp.int32),
            *ckpt_out_shapes,
        ),
        in_specs=(
            metadata_spec,
            stage_metadata_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec if qkvz_weight_scale is not None else None,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            pl.BlockSpec(memory_space=pltpu.SMEM),
            ckpt_pad_src_spec,
            hbm_spec,
            hbm_spec,
            weights_spec,
        ),
        out_specs=(
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            *ckpt_out_specs,
        ),
        scratch_shapes=(
            carry_shapes["carry_conv_scratch_ref"],
            carry_shapes["carry_recurrent_scratch_ref"],
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.REGULAR((2,)),
            pltpu.VMEM(
                (
                    2,
                    pcp_size * receive_group_stride,
                    local_dim // _TPU_TILE_COLUMNS,
                    _TPU_TILE_ROWS,
                    _TPU_TILE_COLUMNS,
                ),
                act_out_dtype,
            ),
            pltpu.VMEM(
                (1, tile_size, 1, local_dim),
                jnp.float32,
            ),
            pltpu.VMEM(
                (2, global_stage_tokens, local_n_v, d_v),
                act_out_dtype,
            ),
            *projection_scratch_shapes,
            pltpu.SMEM((1,), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            ckpt_sem_shape,
        ),
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=kernel_name,
        metadata=cfg.get_metadata(),
    )(
        metadata_obj,
        stage_metadata_obj,
        hidden_states,
        qkvz_weight,
        qkvz_weight_scale,
        b,
        a,
        state_source,
        state_dst,
        ckpt_dst,
        zero_gdn_out,
        zero_packed_out,
        weights,
    )

    num_written_seqs = jnp.minimum(distribution[-1], num_state_seqs)
    if ckpt_dst is not None:
        # Scatter checkpoints before final states so final states win if both
        # map to the same block ID.
        state_source = _scatter_state_updates(
            state_source, ckpt_updates, ckpt_dst, num_written_seqs
        )
    state_source = _scatter_state_updates(
        state_source,
        state_updates,
        state_dst,
        num_written_seqs,
    )

    if token_major_output and norm_weight is not None and norm_eps is not None:
        # The relayout of the token-major branch below, then the gated norm
        # and out_proj's FP8 quantize in one kernel. z's rows at or past
        # active_rows are unwritten; the kernel reads them as 0, as the masked
        # z below.
        packed_out = lax.optimization_barrier(
            packed_out.reshape(local_num_tokens, n_v * d_v)
        )
        x_q, x_scale = norm_quant.gated_norm_fp8_quantize(
            packed_out,
            z,
            norm_weight.astype(jnp.float32),
            active_rows,
            eps=norm_eps,
        )
        return state_source, x_q, x_scale
    if token_major_output:
        # As in the per-token layout below, z's rows past the live projection
        # blocks are unwritten; zero them.
        live_row = jnp.arange(local_num_tokens, dtype=jnp.int32) < active_rows[0]
        # The output exchange writes each stage's rows at ragged offsets, so
        # the kernel keeps one [pcp, heads, head_dim] tile per token for it.
        # Relayout that once here; the barrier keeps the relayout a standalone
        # copy (which XLA may run on SparseCore) rather than a transpose
        # fused into each consumer of the output.
        packed_out = lax.optimization_barrier(
            packed_out.reshape(local_num_tokens, n_v * d_v)
        )
        z = jnp.where(live_row[:, None], z, jnp.zeros((), dtype=z.dtype))
        return state_source, packed_out, z
    packed_out = packed_out.reshape(local_num_tokens, n_v, d_v)
    value_tile_rows = shard_value_dim // _TPU_TILE_COLUMNS
    z = z[:, :, :value_tile_rows, :].reshape(local_num_tokens, n_v, d_v)
    # ``z`` is intentionally written only for live projection blocks so a
    # short invocation does not acquire the static compile bucket's matmul
    # work. Its unwritten HBM suffix is unspecified; do not expose that suffix
    # to normalization or later compiled layers.
    live_row = jnp.arange(local_num_tokens, dtype=jnp.int32) < active_rows[0]
    z = jnp.where(live_row[:, None, None], z, jnp.zeros((), dtype=z.dtype))
    return state_source, packed_out, z
