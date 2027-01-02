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
"""PCP streaming prefill RPA kernels.

This module currently contains the first production-shaped MVP kernels for the
RingAttention-style PCP path. They intentionally support only page-grouped
schedules. The packed KV-cache production path has a multi-head Pallas kernel
so one ring transfer is consumed by all local query heads instead of repeating
the same schedule and communication once per head pair.
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.kernels.experimental.batched_rpa.utils import (
    broadcast_minor,
    convert_to_target_bitwidth,
    get_dtype_packing,
    strided_load,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.schedule import (
    RuntimeScheduleField,
    TilePlanField,
    build_pcp_streaming_schedule_inputs_from_metadata_jax,
    query_row_positions,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

AXIS = "pcp"
ONLINE_STATE_INIT_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)
PCP_STREAMING_RPA_LOCAL_COMPILE_TOKEN_MULTIPLE = 512
TPU_HBM_ROW_TILE = 16
ONLINE_STATE_PADDED_LANES = 128
# KV pages each attention pass keeps in VMEM; the ring rotates through them.
KV_RING_SLOTS = 3
# Q rows per slab of a lane-dense online-softmax state: row r sits in lane
# r % 128 of slab r // 128, so one vreg holds 128 rows x 8 heads instead of
# one row's 8 heads replicated over the lanes.
DENSE_STATE_ROWS = 128
TPU_KV_DMA_ALIGNMENT = 128
KVLayout = batched_rpa_configs.KVLayout


def _copy_hnd_token_slice(
    src_ref,
    dst_ref,
    source_start,
    destination_start,
    length,
    sem,
    *,
    source_hbm,
    destination_hbm,
):
    """Copy HND tokens using aligned DMA and bit-preserving VMEM stitching.

    Both refs have [2*heads, packed_dim, packing, tokens] layout. Partial
    destination tiles are read-modify-written sequentially: other segments
    may share a tile, and bytes outside this slice must survive unchanged.
    Only three 128-token scratch tiles are needed, independent of cache size.
    """
    alignment = TPU_KV_DMA_ALIGNMENT
    aligned = (
        (source_start % alignment == 0)
        & (destination_start % alignment == 0)
        & (length % alignment == 0)
    )

    @pl.when(aligned & (length > 0))
    def _aligned_copy():
        src = pl.multiple_of(source_start, alignment)
        dst = pl.multiple_of(destination_start, alignment)
        size = pl.multiple_of(length, alignment)
        op = pltpu.make_async_copy(
            src_ref.at[:, :, :, pl.ds(src, size)],
            dst_ref.at[:, :, :, pl.ds(dst, size)],
            sem,
        )
        op.start()
        op.wait()

    @pl.when(~aligned & (length > 0))
    def _partial_copy():
        shape = (*src_ref.shape[:-1], alignment)

        def _stitch(src0, src1, dest):
            first = (destination_start // alignment) * alignment
            count = pl.cdiv(destination_start % alignment + length, alignment)

            @pl.loop(0, count)
            def _tile(i):
                dst = pl.multiple_of(first + i * alignment, alignment)
                begin = jnp.maximum(destination_start, dst)
                end = jnp.minimum(destination_start + length, dst + alignment)
                source = source_start + begin - destination_start
                src = pl.multiple_of((source // alignment) * alignment, alignment)
                next_src = pl.multiple_of(
                    jnp.minimum(src + alignment, src_ref.shape[-1] - alignment),
                    alignment,
                )

                def _read(ref, offset, scratch, hbm):
                    if hbm:
                        op = pltpu.make_async_copy(
                            ref.at[:, :, :, pl.ds(offset, alignment)], scratch, sem
                        )
                        op.start()
                        op.wait()
                    else:
                        scratch[...] = ref[:, :, :, pl.ds(offset, alignment)]

                _read(src_ref, src, src0, source_hbm)
                _read(src_ref, next_src, src1, source_hbm)
                _read(dst_ref, dst, dest, destination_hbm)
                # Operate on packed bits, without any FP8 conversion or
                # arithmetic on possibly uninitialized neighbouring tokens.
                a = src0.bitcast(jnp.uint32).reshape(-1, alignment)[...]
                b = src1.bitcast(jnp.uint32).reshape(-1, alignment)[...]
                old = dest.bitcast(jnp.uint32).reshape(-1, alignment)
                lane = lax.broadcasted_iota(jnp.int32, a.shape, 1)
                relative = source - src - (begin - dst)
                a = pltpu.roll(a, -relative, axis=1)
                b = pltpu.roll(b, -relative, axis=1)
                incoming = jnp.where(lane + relative < alignment, a, b)
                valid = (lane >= begin - dst) & (lane < end - dst)
                old[...] = jnp.where(valid, incoming, old[...])
                if destination_hbm:
                    op = pltpu.make_async_copy(
                        dest, dst_ref.at[:, :, :, pl.ds(dst, alignment)], sem
                    )
                    op.start()
                    op.wait()
                else:
                    dst_ref[:, :, :, pl.ds(dst, alignment)] = dest[...]

        pl.run_scoped(
            _stitch,
            pltpu.VMEM(shape, src_ref.dtype),
            pltpu.VMEM(shape, src_ref.dtype),
            pltpu.VMEM(shape, src_ref.dtype),
        )


def _pcp_write_captured_kv_kernel(
    num_segments_ref,
    segment_descriptors_ref,
    captured_kv_ref,
    kv_cache_in_ref,
    kv_cache_out_ref,
    dma_sem,
):
    """Scatter owner-local captured rows into a donated flat cache."""
    del kv_cache_in_ref
    num_segments = jnp.clip(num_segments_ref[0], 0, segment_descriptors_ref.shape[1])

    @pl.loop(0, num_segments)
    def _start_segment(segment_idx):
        source_start = segment_descriptors_ref[0, segment_idx]
        destination_start = segment_descriptors_ref[1, segment_idx]
        segment_len = segment_descriptors_ref[2, segment_idx]
        copy_op = pltpu.make_async_copy(
            src_ref=captured_kv_ref.at[pl.ds(source_start, segment_len)],
            dst_ref=kv_cache_out_ref.at[pl.ds(destination_start, segment_len)],
            sem=dma_sem,
        )
        copy_op.start()

    @pl.loop(0, num_segments)
    def _wait_segment(segment_idx):
        source_start = segment_descriptors_ref[0, segment_idx]
        destination_start = segment_descriptors_ref[1, segment_idx]
        segment_len = segment_descriptors_ref[2, segment_idx]
        copy_op = pltpu.make_async_copy(
            src_ref=captured_kv_ref.at[pl.ds(source_start, segment_len)],
            dst_ref=kv_cache_out_ref.at[pl.ds(destination_start, segment_len)],
            sem=dma_sem,
        )
        copy_op.wait()


def _pcp_write_captured_kv_seq_along_lane_kernel(
    num_segments_ref,
    segment_descriptors_ref,
    captured_kv_ref,
    kv_cache_in_ref,
    kv_cache_out_ref,
    dma_sem,
):
    """Scatter HND segments, preserving partial tiles and earlier segments."""
    del kv_cache_in_ref
    num_segments = jnp.clip(num_segments_ref[0], 0, segment_descriptors_ref.shape[1])
    page_size = kv_cache_out_ref.shape[-1]

    @pl.loop(0, num_segments)
    def _write_segment(segment_idx):
        source_start = segment_descriptors_ref[0, segment_idx]
        destination_start = segment_descriptors_ref[1, segment_idx]
        segment_len = segment_descriptors_ref[2, segment_idx]
        page = destination_start // page_size
        offset = destination_start % page_size
        _copy_hnd_token_slice(
            captured_kv_ref,
            kv_cache_out_ref.at[page],
            source_start,
            offset,
            segment_len,
            dma_sem,
            source_hbm=True,
            destination_hbm=True,
        )


def write_captured_kv_to_local_cache(
    kv_cache: jax.Array,
    captured_kv: jax.Array,
    segment_descriptors: jax.Array,
    num_segments: jax.Array,
    *,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
) -> jax.Array:
    """Write ring-captured KV with one single-output donated Pallas call."""
    if kv_cache.ndim < 2:
        raise ValueError(f"KV cache must have at least two dims: {kv_cache.shape}.")
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        if captured_kv.shape[:-1] != kv_cache.shape[1:-1]:
            raise ValueError(
                "SEQ_ALONG_LANE captured KV prefix must match the paged cache "
                f"head layout: {captured_kv.shape[:-1]} vs "
                f"{kv_cache.shape[1:-1]}."
            )
    elif captured_kv.shape[1:] != kv_cache.shape[2:]:
        raise ValueError(
            "Captured KV tail must match the paged cache tail: "
            f"{captured_kv.shape[1:]} vs {kv_cache.shape[2:]}."
        )
    if segment_descriptors.ndim != 2 or segment_descriptors.shape[0] != 3:
        raise ValueError(
            "KV writeback segment descriptors must have shape [3, segments], "
            f"got {segment_descriptors.shape}."
        )

    num_segments = jnp.asarray(num_segments, dtype=jnp.int32).reshape((1,))
    segment_descriptors = jnp.asarray(segment_descriptors, dtype=jnp.int32)
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        write_kernel = _pcp_write_captured_kv_seq_along_lane_kernel
        writeback_cache = kv_cache
    else:
        write_kernel = _pcp_write_captured_kv_kernel
        writeback_cache = kv_cache.reshape((-1, *kv_cache.shape[2:]))
    updated_cache = pl.pallas_call(
        write_kernel,
        out_shape=jax.ShapeDtypeStruct(writeback_cache.shape, writeback_cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ),
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            scratch_shapes=(pltpu.SemaphoreType.DMA,),
            grid=(1,),
        ),
        input_output_aliases={3: 0},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes
        ),
        name="pcp_write_captured_kv_to_local_cache",
    )(num_segments, segment_descriptors, captured_kv, writeback_cache)
    return updated_cache.reshape(kv_cache.shape)


def _validate_packed_kv_layout(
    q_local,
    kv_cache_local,
    *,
    kv_layout: KVLayout = (KVLayout.HEAD_ALONG_SUBLANE),
    k_scale: float | None = None,
    v_scale: float | None = None,
):
    """Validate PCP's physical packed KV layout against logical Q heads."""
    if q_local.ndim != 4:
        raise ValueError(
            "PCP q_local must have shape "
            "[tokens, kv_heads, q_per_kv, head_dim], got "
            f"{q_local.shape}."
        )
    if kv_cache_local.ndim != 5:
        raise ValueError(f"PCP kv_cache_local must be 5D, got {kv_cache_local.shape}.")

    kv_heads = q_local.shape[1]
    q_per_kv = q_local.shape[2]
    head_dim = q_local.shape[-1]
    kv_packing = kv_cache_local.shape[3]
    dtype_packing = get_dtype_packing(kv_cache_local.dtype)
    if kv_heads <= 0 or q_per_kv <= 0:
        raise ValueError(
            f"PCP requires positive kv_heads and q_per_kv, got {kv_heads=} {q_per_kv=}."
        )
    if kv_packing not in (2, 4):
        raise NotImplementedError(
            "PCP streaming RPA supports only BF16/FP8 packed KV cache "
            f"layouts with packing 2 or 4, got {kv_packing}."
        )
    if kv_packing != dtype_packing:
        raise ValueError(
            "PCP KV cache packing does not match dtype: "
            f"shape_packing={kv_packing}, "
            f"dtype_packing={dtype_packing}, "
            f"dtype={kv_cache_local.dtype}."
        )
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        kv_layout_groups = kv_cache_local.shape[1]
        if kv_layout_groups != 2 * kv_heads:
            raise ValueError(
                "PCP SEQ_ALONG_LANE cache must contain one K and V plane per "
                f"KV head: planes={kv_layout_groups}, expected={2 * kv_heads}."
            )
        if kv_cache_local.shape[2] * kv_packing != head_dim:
            raise ValueError(
                "PCP SEQ_ALONG_LANE cache head_dim must match Q head_dim: "
                f"{kv_cache_local.shape[2]} * {kv_packing} vs {head_dim}."
            )
        if kv_packing != 4:
            raise NotImplementedError(
                "PCP SEQ_ALONG_LANE currently supports only FP8 KV cache, "
                f"got packing={kv_packing}."
            )
    else:
        kv_layout_groups = kv_cache_local.shape[2]
        expected_packed_kv_groups = math.ceil((2 * kv_heads) / kv_packing)
        if kv_layout_groups != expected_packed_kv_groups:
            raise ValueError(
                "PCP KV cache packed layout does not match logical KV heads: "
                f"packed_kv_groups={kv_layout_groups}, "
                f"expected={expected_packed_kv_groups}, {kv_heads=}, "
                f"{kv_packing=}."
            )
        if kv_cache_local.shape[-1] != head_dim:
            raise ValueError(
                "PCP KV cache head_dim must match Q head_dim: "
                f"{kv_cache_local.shape[-1]} vs {head_dim}."
            )
    if (k_scale is None) != (v_scale is None):
        raise ValueError(
            "PCP FP8 KV cache requires k_scale and v_scale to "
            "be both None or both non-None."
        )
    if kv_packing == 4:
        if k_scale is None or v_scale is None:
            raise ValueError(
                "PCP FP8 KV cache requires positive finite k_scale and v_scale."
            )
        if (
            not math.isfinite(float(k_scale))
            or float(k_scale) <= 0
            or not math.isfinite(float(v_scale))
            or float(v_scale) <= 0
        ):
            raise ValueError(
                "PCP FP8 KV cache requires positive finite k_scale and v_scale."
            )
    return kv_heads, kv_layout_groups, kv_packing


def _strided_load_packed_kv_group(kv_vmem_ref, slot, packed_group_idx):
    page_size = kv_vmem_ref.shape[2]
    kv_block_tokens = kv_vmem_ref.shape[1] * page_size
    packed_kv_groups = kv_vmem_ref.shape[3]
    head_dim = kv_vmem_ref.shape[-1]
    kv_ref = kv_vmem_ref.bitcast(jnp.uint32).at[slot]
    kv_flat_ref = kv_ref.reshape(kv_block_tokens * packed_kv_groups, head_dim)
    kv_group_loaded = strided_load(
        kv_flat_ref,
        packed_group_idx,
        kv_block_tokens * packed_kv_groups,
        packed_kv_groups,
    )
    bitwidth = jax.dtypes.itemsize_bits(kv_vmem_ref.dtype)
    pairs = convert_to_target_bitwidth(
        kv_group_loaded,
        target_bitwidth=bitwidth,
        kv_dtype=kv_vmem_ref.dtype,
    )
    return [
        (k.reshape(kv_block_tokens, head_dim), v.reshape(kv_block_tokens, head_dim))
        for k, v in pairs
    ]


def _consume_scheduled_kv_page_multi_head(
    q_vmem_ref,
    kv_vmem_ref,
    sched_vmem_ref,
    slot,
    consumer_rank,
    lane,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    *,
    sm_scale,
    pcp_size,
    interleave_size,
    q_compute_size,
    k_scale,
    v_scale,
    causal,
    kv_layout,
    q_prescaled=False,
    fp8_k=False,
    fp8_v=False,
    lean_masks=False,
    kv_valid_tokens=None,
    unroll_q_steps=True,
    causal_sub_blocks=1,
    causal_unmasked=False,
    causal_full_block=False,
    dense_l=False,
    kv_tokens=None,
    kv_token_offset=0,
):
    """Fold one scheduled KV block into the online softmax state of all heads.

    q_prescaled: the Q tile in VMEM already carries sm_scale.
    fp8_k / fp8_v: K / V go to the MXU in the cache dtype (no dequantization).
    lean_masks: the causal pass masks only scores and V (Q rows past the tile
        are zero in VMEM; masked scores ignore K).
    kv_valid_tokens: number of leading valid tokens in a non-causal block; the
        remaining scores are masked. None means the whole block is valid.
    unroll_q_steps: True unrolls every Q compute step; an int unrolls that
        many steps per loop iteration. Steps unrolled together keep their own
        score temporaries in VMEM and overlap; loop iterations do not.
    causal_sub_blocks: causal pass only; the block holds this many scheduled
        groups side by side along the token axis (SEQ_ALONG_LANE), each with
        its own schedule row (schedule lane = sub-block) and masks.
    causal_unmasked: causal pass only; the caller checked that every Q row of
        the tile sees every token of the block, so no mask is needed. The
        arithmetic is the masked path's, so results are bit-identical.
    causal_full_block: causal pass only; the caller checked that the Q tile
        is full and every token slot of the block holds valid KV, so only the
        causal position mask remains (bit-identical to the full masks).
    dense_l: l_scratch_ref holds the running sum lane-dense (see
        _pack_rows_to_lanes): the same values and arithmetic, 1/128 of the
        padded state's loads and stores.
    kv_tokens: SEQ_ALONG_LANE non-causal blocks only; fold just kv_tokens
        token slots of the block from slot kv_token_offset (a multiple of
        kv_tokens, may be traced), so a tail block with few valid pages costs
        narrower updates. None: the whole block.
    """
    masked_causal = causal and not causal_unmasked
    # The causal position mask alone: validity masks select everything.
    position_mask_only = masked_causal and causal_full_block
    if causal_sub_blocks > 1 and masked_causal:
        # One schedule row per sub-block; consumer fields are shared.
        q_global_start = sched_vmem_ref[
            consumer_rank, 0, RuntimeScheduleField.Q_GLOBAL_START
        ]
        q_hbm_offset = sched_vmem_ref[
            consumer_rank, 0, RuntimeScheduleField.Q_HBM_OFFSET
        ]
        q_tile_size = sched_vmem_ref[consumer_rank, 0, RuntimeScheduleField.Q_TILE_SIZE]
        sub_kv_global_starts = [
            sched_vmem_ref[consumer_rank, sub, RuntimeScheduleField.KV_GLOBAL_START]
            for sub in range(causal_sub_blocks)
        ]
        sub_entry_valid = [
            sched_vmem_ref[consumer_rank, sub, RuntimeScheduleField.REQ_ID] != -1
            for sub in range(causal_sub_blocks)
        ]
        # Valid token count of each group, 0 for an empty group (scalars, so
        # the vector masks below select integers, never booleans).
        sub_kv_valid_lens = [
            jnp.where(
                sub_entry_valid[sub],
                sched_vmem_ref[consumer_rank, sub, RuntimeScheduleField.KV_VALID_LEN],
                0,
            )
            for sub in range(causal_sub_blocks)
        ]
    elif masked_causal:
        q_global_start = sched_vmem_ref[
            consumer_rank, lane, RuntimeScheduleField.Q_GLOBAL_START
        ]
        q_hbm_offset = sched_vmem_ref[
            consumer_rank, lane, RuntimeScheduleField.Q_HBM_OFFSET
        ]
        kv_global_start = sched_vmem_ref[
            consumer_rank, lane, RuntimeScheduleField.KV_GLOBAL_START
        ]
        q_tile_size = sched_vmem_ref[
            consumer_rank, lane, RuntimeScheduleField.Q_TILE_SIZE
        ]
        req_id = sched_vmem_ref[consumer_rank, lane, RuntimeScheduleField.REQ_ID]
        kv_valid_len = sched_vmem_ref[
            consumer_rank, lane, RuntimeScheduleField.KV_VALID_LEN
        ]
    q_per_kv = q_vmem_ref.shape[2]
    if kv_tokens is not None and (causal or kv_layout != KVLayout.SEQ_ALONG_LANE):
        raise ValueError("kv_tokens applies to SEQ_ALONG_LANE history blocks only.")
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        kv_block_tokens = kv_vmem_ref.shape[-1] if kv_tokens is None else kv_tokens
    else:
        page_size = kv_vmem_ref.shape[2]
        kv_block_tokens = kv_vmem_ref.shape[1] * page_size
    num_q_compute_blocks = q_vmem_ref.shape[0] // q_compute_size
    compute_dtype = q_vmem_ref.dtype
    sub_block_tokens = kv_block_tokens // causal_sub_blocks

    def _in_later_sub_block(kv_pos_in_block):
        return kv_pos_in_block >= sub_block_tokens

    def _sub_block_token_valid(kv_pos_in_block):
        """Token slots of a multi-group block that hold their group's KV."""
        later = _in_later_sub_block(kv_pos_in_block)
        offset = jnp.where(later, kv_pos_in_block - sub_block_tokens, kv_pos_in_block)
        valid_len = jnp.where(later, sub_kv_valid_lens[1], sub_kv_valid_lens[0])
        return offset < valid_len

    def _consume_kv_head(k, v, kv_head_idx):
        if k_scale is not None and not fp8_k:
            k = (k.astype(jnp.float32) * k_scale).astype(compute_dtype)
        if v_scale is not None and not fp8_v:
            v = (v.astype(jnp.float32) * v_scale).astype(compute_dtype)
        if not causal and not q_prescaled:
            k = k * sm_scale
        v_masked = None
        if masked_causal and lean_masks and not position_mask_only:
            kv_sequence_axis = 1 if kv_layout == KVLayout.SEQ_ALONG_LANE else 0
            kv_input_pos = lax.broadcasted_iota(jnp.int32, v.shape, kv_sequence_axis)
            if causal_sub_blocks > 1:
                v_masked = jnp.where(_sub_block_token_valid(kv_input_pos), v, 0.0)
            else:
                v_masked = jnp.where(kv_input_pos < kv_valid_len, v, 0.0)

        def _q_compute_loop(q_compute_idx, carry):
            del carry
            k_compute = k
            v_compute = v
            q_start = pl.multiple_of(q_compute_idx * q_compute_size, q_compute_size)
            q_slice = q_vmem_ref.at[
                pl.ds(q_start, q_compute_size),
                kv_head_idx,
                :,
                :,
            ][...]
            m_head = m_scratch_ref.at[
                kv_head_idx,
                pl.ds(q_start, q_compute_size),
                :,
                :,
            ][...]
            dense_start = None
            if dense_l:
                dense_start = pl.multiple_of(
                    q_compute_idx * (q_compute_size // DENSE_STATE_ROWS),
                    q_compute_size // DENSE_STATE_ROWS,
                )
                l_head = l_scratch_ref.at[
                    kv_head_idx,
                    pl.ds(dense_start, q_compute_size // DENSE_STATE_ROWS),
                    :,
                    :,
                ][...]
            else:
                l_head = l_scratch_ref.at[
                    kv_head_idx,
                    pl.ds(q_start, q_compute_size),
                    :,
                    :,
                ][...]
            acc_head = acc_scratch_ref.at[
                kv_head_idx,
                pl.ds(q_start, q_compute_size),
                :,
                :,
            ][...]

            if position_mask_only:
                q_row = q_start + lax.broadcasted_iota(
                    jnp.int32, (q_compute_size, q_per_kv, 1), 0
                )
            elif masked_causal:
                q_row = q_start + lax.broadcasted_iota(
                    jnp.int32, (q_compute_size, q_per_kv, 1), 0
                )
                kv_local_pos = lax.broadcasted_iota(
                    jnp.int32, (1, 1, kv_block_tokens), 2
                )
                q_valid = q_row < q_tile_size
                if causal_sub_blocks > 1:
                    kv_valid = _sub_block_token_valid(kv_local_pos)
                else:
                    kv_valid = kv_local_pos < kv_valid_len
                if lean_masks:
                    v_compute = v_masked
                else:
                    q_slice = jnp.where(q_valid, q_slice, 0.0)
                    kv_sequence_axis = 1 if kv_layout == KVLayout.SEQ_ALONG_LANE else 0
                    kv_input_pos = lax.broadcasted_iota(
                        jnp.int32, k.shape, kv_sequence_axis
                    )
                    k_compute = jnp.where(kv_input_pos < kv_valid_len, k, 0.0)
                    v_compute = jnp.where(kv_input_pos < kv_valid_len, v, 0.0)

            if kv_layout == KVLayout.SEQ_ALONG_LANE:
                qk_dimensions = (((2,), (0,)), ((), ()))
            else:
                qk_dimensions = (((2,), (1,)), ((), ()))
            scores = lax.dot_general(
                q_slice,
                k_compute,
                qk_dimensions,
                preferred_element_type=jnp.float32,
            )

            if not causal and kv_valid_tokens is not None:
                kv_token = lax.broadcasted_iota(jnp.int32, (1, 1, kv_block_tokens), 2)
                scores = jnp.where(kv_token < kv_valid_tokens, scores, -jnp.inf)

            if masked_causal:
                if not q_prescaled:
                    scores = scores * sm_scale
                q_interleave = interleave_size
                q_pos = query_row_positions(
                    q_global_start,
                    q_hbm_offset,
                    q_row,
                    pcp_size=pcp_size,
                    interleave_size=q_interleave,
                )
                if causal_sub_blocks > 1:
                    kv_block_pos = lax.broadcasted_iota(
                        jnp.int32, (1, 1, kv_block_tokens), 2
                    )
                    later = _in_later_sub_block(kv_block_pos)
                    kv_offset = jnp.where(
                        later, kv_block_pos - sub_block_tokens, kv_block_pos
                    )
                    kv_pos = (
                        jnp.where(
                            later, sub_kv_global_starts[1], sub_kv_global_starts[0]
                        )
                        + lax.div(kv_offset, q_interleave) * pcp_size * q_interleave
                        + lax.rem(kv_offset, q_interleave)
                    )
                    entry_valid = jnp.logical_or(sub_entry_valid[0], sub_entry_valid[1])
                elif position_mask_only:
                    kv_block_pos = lax.broadcasted_iota(
                        jnp.int32, (1, 1, kv_block_tokens), 2
                    )
                    kv_pos = (
                        kv_global_start
                        + lax.div(kv_block_pos, q_interleave) * pcp_size * q_interleave
                        + lax.rem(kv_block_pos, q_interleave)
                    )
                else:
                    kv_chunk_idx = lax.div(kv_local_pos, q_interleave)
                    kv_chunk_offset = lax.rem(kv_local_pos, q_interleave)
                    kv_pos = (
                        kv_global_start
                        + kv_chunk_idx * pcp_size * q_interleave
                        + kv_chunk_offset
                    )
                    entry_valid = req_id != -1
                if position_mask_only:
                    scores = jnp.where(q_pos >= kv_pos, scores, -jnp.inf)
                else:
                    # Every branch above that reaches here sets entry_valid.
                    # pyrefly: ignore[unbound-name]
                    row_active = jnp.logical_and(entry_valid, q_valid)
                    mask = jnp.logical_and(
                        jnp.logical_and(q_pos >= kv_pos, kv_valid), q_valid
                    )
                    scores = jnp.where(mask, scores, -jnp.inf)
                    scores = jnp.where(row_active, scores, 0.0)
            elif causal and not q_prescaled:
                scores = scores * sm_scale

            m_curr = jnp.max(scores, axis=2, keepdims=True)
            if masked_causal and not position_mask_only:
                m_next = jnp.where(row_active, jnp.maximum(m_head, m_curr), m_head)
            else:
                m_next = jnp.maximum(m_head, m_curr)
            m_next_broadcast = broadcast_minor(m_next, scores.shape)
            p = jnp.exp(scores - m_next_broadcast)
            alpha = jnp.exp(m_head - m_next)
            if masked_causal and not position_mask_only:
                p = jnp.where(row_active, p, 0.0)
                alpha = jnp.where(row_active, alpha, 1.0)
            if dense_l:
                # Same per-row arithmetic (alpha * l + sum) on the packed rows.
                l_next = _pack_rows_to_lanes(alpha) * l_head + _pack_rows_to_lanes(
                    jnp.sum(p, axis=2, keepdims=True)
                )
            else:
                l_next = alpha * l_head + jnp.sum(p, axis=2, keepdims=True)
            if kv_layout == KVLayout.SEQ_ALONG_LANE:
                pv_dimensions = (((2,), (1,)), ((), ()))
            else:
                pv_dimensions = (((2,), (0,)), ((), ()))
            pv = lax.dot_general(
                p.astype(compute_dtype),
                v_compute,
                pv_dimensions,
                preferred_element_type=jnp.float32,
            )
            alpha_broadcast = broadcast_minor(alpha, acc_head.shape)
            acc_next = alpha_broadcast * acc_head + pv

            m_scratch_ref.at[
                kv_head_idx,
                pl.ds(q_start, q_compute_size),
                :,
                :,
            ][...] = m_next
            if dense_l:
                l_scratch_ref.at[
                    kv_head_idx,
                    pl.ds(dense_start, q_compute_size // DENSE_STATE_ROWS),
                    :,
                    :,
                ][...] = l_next
            else:
                l_scratch_ref.at[
                    kv_head_idx,
                    pl.ds(q_start, q_compute_size),
                    :,
                    :,
                ][...] = l_next
            acc_scratch_ref.at[
                kv_head_idx,
                pl.ds(q_start, q_compute_size),
                :,
                :,
            ][...] = acc_next
            return jnp.array(0, dtype=jnp.int32)

        lax.fori_loop(
            0,
            num_q_compute_blocks,
            _q_compute_loop,
            jnp.array(0, dtype=jnp.int32),
            unroll=unroll_q_steps,
        )

    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        head_dim = kv_vmem_ref.shape[3] * kv_vmem_ref.shape[4]
        for kv_head_idx in range(q_vmem_ref.shape[1]):
            if kv_tokens is None:
                k = kv_vmem_ref[slot, 0, 2 * kv_head_idx, :, :, :].reshape(
                    head_dim, kv_block_tokens
                )
                v = kv_vmem_ref[slot, 0, 2 * kv_head_idx + 1, :, :, :].reshape(
                    head_dim, kv_block_tokens
                )
            else:
                tokens = pl.ds(pl.multiple_of(kv_token_offset, kv_tokens), kv_tokens)
                k = kv_vmem_ref[slot, 0, 2 * kv_head_idx, :, :, tokens].reshape(
                    head_dim, kv_block_tokens
                )
                v = kv_vmem_ref[slot, 0, 2 * kv_head_idx + 1, :, :, tokens].reshape(
                    head_dim, kv_block_tokens
                )
            _consume_kv_head(k, v, kv_head_idx)
    else:
        heads_per_group = kv_vmem_ref.shape[4] // 2
        for packed_group_idx in range(kv_vmem_ref.shape[3]):
            kv_pairs = _strided_load_packed_kv_group(
                kv_vmem_ref, slot, packed_group_idx
            )
            for pair_idx, (k, v) in enumerate(kv_pairs):
                kv_head_idx = packed_group_idx * heads_per_group + pair_idx
                if kv_head_idx >= q_vmem_ref.shape[1]:
                    continue
                _consume_kv_head(k, v, kv_head_idx)


def _pack_rows_to_lanes(values):
    """Lane-replicated per-row values -> the lane-dense state layout.

    values: [rows, q_per_kv, lanes] with every lane of a row equal (lanes 1 or
    128, as an online-softmax reduction or the padded state gives them), rows
    a multiple of DENSE_STATE_ROWS. Returns [rows // DENSE_STATE_ROWS,
    q_per_kv, DENSE_STATE_ROWS] holding row r in lane r % DENSE_STATE_ROWS of
    slab r // DENSE_STATE_ROWS. One select per row vreg; values unchanged.
    """
    rows, q_per_kv = values.shape[0], values.shape[1]
    lane = lax.broadcasted_iota(jnp.int32, (q_per_kv, DENSE_STATE_ROWS), 1)
    slabs = []
    for slab in range(rows // DENSE_STATE_ROWS):
        base = slab * DENSE_STATE_ROWS
        packed = jnp.broadcast_to(values[base], (q_per_kv, DENSE_STATE_ROWS))
        for row in range(1, DENSE_STATE_ROWS):
            packed = jnp.where(lane == row, values[base + row], packed)
        slabs.append(packed)
    return jnp.stack(slabs)


def _reset_multi_head_online_state(m_scratch_ref, l_scratch_ref, acc_scratch_ref):
    # Keep the hot online-softmax loop identical to origin/main while making
    # an all-masked first ring page well-defined: max(finite_min, -inf) stays
    # finite, so both the probability update and the previous-state scale are
    # exact (0 and 1 respectively) without an extra per-page validity mask.
    m_scratch_ref[...] = jnp.full(
        m_scratch_ref.shape, ONLINE_STATE_INIT_VALUE, dtype=jnp.float32
    )
    l_scratch_ref[...] = jnp.zeros(l_scratch_ref.shape, dtype=jnp.float32)
    acc_scratch_ref[...] = jnp.zeros(acc_scratch_ref.shape, dtype=jnp.float32)


def _write_multi_head_output_from_dense_state(
    o_vmem_ref, l_scratch_ref, acc_scratch_ref
):
    """_write_multi_head_output_from_state for a lane-dense l scratch: each
    row's l broadcast from its lane, the same division per element."""
    kv_heads, slabs, q_per_kv, _ = l_scratch_ref.shape
    head_dim = acc_scratch_ref.shape[-1]

    def _write_slab(idx, carry):
        kv_head_idx = idx // slabs
        slab = idx % slabs
        l_slab = l_scratch_ref[kv_head_idx, slab]
        for row in range(DENSE_STATE_ROWS):
            q_row = slab * DENSE_STATE_ROWS + row
            l_row = jnp.broadcast_to(l_slab[:, row : row + 1], (q_per_kv, head_dim))
            acc_row = acc_scratch_ref[kv_head_idx, q_row]
            o_vmem_ref[q_row, kv_head_idx] = jnp.where(
                l_row > 0, acc_row / l_row, 0.0
            ).astype(o_vmem_ref.dtype)
        return carry

    lax.fori_loop(0, kv_heads * slabs, _write_slab, jnp.array(0, dtype=jnp.int32))


def _pack_state_rows_into(dense_ref, padded_ref):
    """Pack padded per-row state (lane-replicated, the first
    ONLINE_STATE_PADDED_LANES lanes of padded_ref [kv_heads, rows, q_per_kv,
    >= 128]) into the lane-dense dense_ref [kv_heads, rows // 128, q_per_kv,
    128]."""
    kv_heads, slabs = dense_ref.shape[0], dense_ref.shape[1]

    def _pack_slab(idx, carry):
        kv_head_idx = idx // slabs
        slab = idx % slabs
        rows = padded_ref.at[
            kv_head_idx,
            pl.ds(
                pl.multiple_of(slab * DENSE_STATE_ROWS, DENSE_STATE_ROWS),
                DENSE_STATE_ROWS,
            ),
            :,
            pl.ds(0, ONLINE_STATE_PADDED_LANES),
        ][...]
        dense_ref[kv_head_idx, slab] = _pack_rows_to_lanes(rows)[0]
        return carry

    lax.fori_loop(0, kv_heads * slabs, _pack_slab, jnp.array(0, dtype=jnp.int32))


def _write_multi_head_output_from_state(
    o_vmem_ref, l_scratch_ref, acc_scratch_ref, dense_l=False
):
    if dense_l:
        _write_multi_head_output_from_dense_state(
            o_vmem_ref, l_scratch_ref, acc_scratch_ref
        )
        return
    l_state = l_scratch_ref.at[:, :, :, 0][...]
    l_values = jnp.transpose(l_state, (1, 0, 2))[..., None]
    acc = jnp.transpose(acc_scratch_ref[...], (1, 0, 2, 3))
    l_broadcast = jnp.broadcast_to(l_values, acc.shape)
    o_vmem_ref[...] = jnp.where(l_broadcast > 0, acc / l_broadcast, 0.0).astype(
        o_vmem_ref.dtype
    )


def _store_multi_head_online_state_tile(
    m_ref,
    l_ref,
    acc_ref,
    local_dma_sem,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    q_hbm_offset,
    q_tile_size,
):
    @pl.when(q_tile_size > 0)
    def _store_state_tile():
        m_store = pltpu.make_async_copy(
            src_ref=m_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                :,
            ],
            dst_ref=m_ref.at[
                :,
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        m_store.start()
        m_store.wait()
        l_store = pltpu.make_async_copy(
            src_ref=l_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                :,
            ],
            dst_ref=l_ref.at[
                :,
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        l_store.start()
        l_store.wait()
        acc_store = pltpu.make_async_copy(
            src_ref=acc_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                :,
            ],
            dst_ref=acc_ref.at[
                :,
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        acc_store.start()
        acc_store.wait()


def _load_multi_head_online_state_tile(
    m_ref,
    l_ref,
    acc_ref,
    local_dma_sem,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    q_hbm_offset,
    q_tile_size,
    dense_l=False,
):
    """Reset the state scratch, then load the tile's rows from HBM.

    dense_l: l_scratch_ref is lane-dense. The padded l rows are staged in the
    acc scratch's first lanes (zero past the tile after the reset), packed,
    and then overwritten by the acc load.
    """
    _reset_multi_head_online_state(m_scratch_ref, l_scratch_ref, acc_scratch_ref)

    @pl.when(q_tile_size > 0)
    def _load_state_tile():
        m_load = pltpu.make_async_copy(
            src_ref=m_ref.at[
                :,
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
            ],
            dst_ref=m_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        m_load.start()
        m_load.wait()
        if dense_l:
            l_dst = acc_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                pl.ds(0, ONLINE_STATE_PADDED_LANES),
            ]
        else:
            l_dst = l_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                :,
            ]
        l_load = pltpu.make_async_copy(
            src_ref=l_ref.at[
                :,
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
            ],
            dst_ref=l_dst,
            sem=local_dma_sem,
        )
        l_load.start()
        l_load.wait()
        if dense_l:
            _pack_state_rows_into(l_scratch_ref, acc_scratch_ref)
        acc_load = pltpu.make_async_copy(
            src_ref=acc_ref.at[
                :,
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
            ],
            dst_ref=acc_scratch_ref.at[
                :,
                pl.ds(0, q_tile_size),
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        acc_load.start()
        acc_load.wait()


def _load_hbm_row(src_ref, dst_ref, sem, row):
    load_op = pltpu.make_async_copy(
        src_ref=src_ref.at[row],
        dst_ref=dst_ref.at[:],
        sem=sem,
    )
    load_op.start()
    load_op.wait()


def _vector_lookup(values, index):
    values = jnp.reshape(values, (-1,))
    positions = jnp.arange(values.shape[0], dtype=jnp.int32)
    return jnp.sum(jnp.where(positions == index, values, 0), dtype=jnp.int32)


def _tile_plan_value(plan_values, consumer_rank, field):
    return _vector_lookup(
        plan_values,
        consumer_rank * TilePlanField.NUM_FIELDS + field,
    )


def _tile_plan_value_static(plan_values, consumer_rank, field):
    return plan_values[0, consumer_rank * TilePlanField.NUM_FIELDS + field]


def _group_tile_position(group_starts, active_tiles, group_idx):
    starts = jnp.reshape(group_starts, (-1,))
    positions = jnp.arange(starts.shape[0], dtype=jnp.int32)
    before_or_at_group = jnp.logical_and(positions < active_tiles, starts <= group_idx)
    return jnp.maximum(
        jnp.sum(before_or_at_group.astype(jnp.int32), dtype=jnp.int32) - 1,
        0,
    )


def _local_page_valid_len_from_tile_plan(
    kv_len, local_page_idx, src_rank, *, page_size, pcp_size, interleave_size
):
    cycle = pcp_size * interleave_size
    base = local_page_idx * page_size * pcp_size + src_rank * interleave_size
    delta = kv_len - base
    chunks_per_page = page_size // interleave_size
    full_chunks = jnp.minimum(chunks_per_page, jnp.maximum(delta, 0) // cycle)
    partial = jnp.minimum(
        interleave_size,
        jnp.maximum(delta - full_chunks * cycle, 0),
    )
    valid_len = full_chunks * interleave_size + jnp.where(
        full_chunks < chunks_per_page, partial, 0
    )
    return jnp.where(kv_len > base, valid_len, 0)


def _rank_token_count_before(position, rank, *, pcp_size, interleave_size):
    cycle = pcp_size * interleave_size
    full_cycles = position // cycle
    cycle_offset = position - full_cycles * cycle
    rank_start = rank * interleave_size
    partial = jnp.clip(cycle_offset - rank_start, 0, interleave_size)
    return full_cycles * interleave_size + partial


def _stage_current_schedule_step_from_tile_plan(
    plan_values,
    block_table_values,
    sched_vmem_ref,
    group_in_tile,
    source_rank,
    *,
    pcp_size,
    page_size,
    interleave_size,
    lane,
):
    req_id = _tile_plan_value_static(plan_values, 0, TilePlanField.REQ_ID)
    token_owner_start = _tile_plan_value_static(
        plan_values, 0, TilePlanField.TOKEN_OWNER_START
    )
    request_absolute_start = _tile_plan_value_static(
        plan_values, 0, TilePlanField.REQUEST_ABSOLUTE_QUERY_START
    )
    current_effective_len = _tile_plan_value_static(
        plan_values, 0, TilePlanField.CURRENT_EFFECTIVE_LEN
    )
    capture_current_kv = _tile_plan_value_static(
        plan_values, 0, TilePlanField.CAPTURE_CURRENT_KV
    )

    cycle = pcp_size * interleave_size
    virtual_page_size = page_size * pcp_size
    history_boundary_present = request_absolute_start % virtual_page_size != 0
    is_history_boundary = jnp.logical_and(history_boundary_present, group_in_tile == 0)
    fresh_group_in_tile = jnp.maximum(
        group_in_tile - history_boundary_present.astype(jnp.int32), 0
    )

    cycle_start = token_owner_start // cycle * cycle + fresh_group_in_tile * cycle
    source_chunk_start = cycle_start + source_rank * interleave_size
    token_owner_end = token_owner_start + current_effective_len
    overlap_start = jnp.maximum(source_chunk_start, token_owner_start)
    overlap_end = jnp.minimum(source_chunk_start + interleave_size, token_owner_end)
    fresh_kv_valid_len = jnp.maximum(overlap_end - overlap_start, 0)
    valid_fresh_chunk = fresh_kv_valid_len > 0

    request_local_hbm_start = _tile_plan_value(
        plan_values, source_rank, TilePlanField.CURRENT_KV_HBM_START
    )
    source_rows_before_overlap = _rank_token_count_before(
        overlap_start,
        source_rank,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    ) - _rank_token_count_before(
        token_owner_start,
        source_rank,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    fresh_kv_hbm_offset = request_local_hbm_start + source_rows_before_overlap
    fresh_kv_global_start = request_absolute_start + overlap_start - token_owner_start

    boundary_local_page_idx = request_absolute_start // virtual_page_size
    safe_boundary_local_page_idx = jnp.clip(
        boundary_local_page_idx, 0, block_table_values.size - 1
    )
    boundary_page_idx = _vector_lookup(block_table_values, safe_boundary_local_page_idx)
    boundary_kv_global_start = (
        boundary_local_page_idx * virtual_page_size + source_rank * interleave_size
    )
    boundary_kv_valid_len = _local_page_valid_len_from_tile_plan(
        request_absolute_start,
        boundary_local_page_idx,
        source_rank,
        page_size=page_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    valid_boundary_page = boundary_kv_valid_len > 0

    valid_scheduled_kv = jnp.where(
        is_history_boundary, valid_boundary_page, valid_fresh_chunk
    )
    kv_page_idx = jnp.where(is_history_boundary, boundary_page_idx, 0)
    kv_global_start = jnp.where(
        is_history_boundary, boundary_kv_global_start, fresh_kv_global_start
    )
    kv_valid_len = jnp.where(
        is_history_boundary, boundary_kv_valid_len, fresh_kv_valid_len
    )
    # Negative KV_HBM_OFFSET is the single internal source tag: the current
    # causal pass loads this group from the old paged cache. Fresh groups use
    # their compact current-KV HBM row offset.
    kv_hbm_offset = jnp.where(is_history_boundary, -1, fresh_kv_hbm_offset)

    safe_global_start = jnp.where(valid_fresh_chunk, fresh_kv_global_start, 0)
    capture_owner_0 = (safe_global_start // interleave_size) % pcp_size
    next_owner_boundary = (safe_global_start // interleave_size + 1) * interleave_size
    capture_len_0 = jnp.minimum(
        fresh_kv_valid_len,
        jnp.maximum(next_owner_boundary - safe_global_start, 0),
    )
    capture_len_0 = jnp.where(capture_current_kv != 0, capture_len_0, 0)
    capture_len_1 = jnp.where(
        capture_current_kv != 0, fresh_kv_valid_len - capture_len_0, 0
    )
    capture_len_0 = jnp.where(is_history_boundary, 0, capture_len_0)
    capture_len_1 = jnp.where(is_history_boundary, 0, capture_len_1)
    capture_global_start_1 = safe_global_start + capture_len_0
    capture_owner_1 = (capture_global_start_1 // interleave_size) % pcp_size

    capture_prefix_0 = _tile_plan_value(
        plan_values, capture_owner_0, TilePlanField.WRITEBACK_HBM_PREFIX
    )
    capture_prefix_1 = _tile_plan_value(
        plan_values, capture_owner_1, TilePlanField.WRITEBACK_HBM_PREFIX
    )
    capture_offset_0 = capture_prefix_0 + (
        _rank_token_count_before(
            safe_global_start,
            capture_owner_0,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
        )
        - _rank_token_count_before(
            request_absolute_start,
            capture_owner_0,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
        )
    )
    capture_offset_1 = capture_prefix_1 + (
        _rank_token_count_before(
            capture_global_start_1,
            capture_owner_1,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
        )
        - _rank_token_count_before(
            request_absolute_start,
            capture_owner_1,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
        )
    )

    for consumer_rank in range(pcp_size):
        q_global_start = _tile_plan_value_static(
            plan_values, consumer_rank, TilePlanField.Q_GLOBAL_START
        )
        q_hbm_offset = _tile_plan_value_static(
            plan_values, consumer_rank, TilePlanField.Q_HBM_OFFSET
        )
        q_tile_size = _tile_plan_value_static(
            plan_values, consumer_rank, TilePlanField.Q_TILE_SIZE
        )
        owns_capture_0 = jnp.logical_and(
            capture_len_0 > 0, capture_owner_0 == consumer_rank
        )
        owns_capture_1 = jnp.logical_and(
            capture_len_1 > 0, capture_owner_1 == consumer_rank
        )
        capture_src_offset = jnp.where(
            owns_capture_0, 0, jnp.where(owns_capture_1, capture_len_0, 0)
        )
        capture_dst_offset = jnp.where(
            owns_capture_0,
            capture_offset_0,
            jnp.where(owns_capture_1, capture_offset_1, 0),
        )
        capture_len = jnp.where(
            owns_capture_0,
            capture_len_0 + jnp.where(owns_capture_1, capture_len_1, 0),
            jnp.where(owns_capture_1, capture_len_1, 0),
        )
        logical_fields = jnp.stack(
            (
                jnp.where(valid_scheduled_kv, req_id, -1),
                jnp.where(valid_scheduled_kv, kv_page_idx, 0),
                q_global_start,
                kv_global_start,
                kv_valid_len,
                q_hbm_offset,
                q_tile_size,
                kv_hbm_offset,
                capture_src_offset,
                capture_dst_offset,
                capture_len,
            )
        )
        packed_row = jnp.concatenate(
            (
                logical_fields,
                jnp.zeros(
                    (
                        RuntimeScheduleField.PACKED_NUM_FIELDS
                        - RuntimeScheduleField.NUM_FIELDS,
                    ),
                    dtype=jnp.int32,
                ),
            )
        )
        sched_vmem_ref[consumer_rank, lane, :] = packed_row


def _stage_history_schedule_step_from_tile_plan(
    plan_values,
    block_table_values,
    sched_vmem_ref,
    group_in_tile,
    source_rank,
    *,
    pcp_size,
    page_size,
    interleave_size,
    lane,
):
    req_id = _tile_plan_value_static(plan_values, 0, TilePlanField.REQ_ID)
    history_token_count = _tile_plan_value_static(
        plan_values, 0, TilePlanField.REQUEST_ABSOLUTE_QUERY_START
    )
    local_page_idx = group_in_tile
    safe_local_page_idx = jnp.clip(local_page_idx, 0, block_table_values.size - 1)
    page_idx = _vector_lookup(block_table_values, safe_local_page_idx)
    kv_global_start = (
        local_page_idx * page_size * pcp_size + source_rank * interleave_size
    )
    kv_valid_len = _local_page_valid_len_from_tile_plan(
        history_token_count,
        local_page_idx,
        source_rank,
        page_size=page_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    valid_page = kv_valid_len > 0

    for consumer_rank in range(pcp_size):
        q_global_start = _tile_plan_value_static(
            plan_values, consumer_rank, TilePlanField.Q_GLOBAL_START
        )
        q_hbm_offset = _tile_plan_value_static(
            plan_values, consumer_rank, TilePlanField.Q_HBM_OFFSET
        )
        q_tile_size = _tile_plan_value_static(
            plan_values, consumer_rank, TilePlanField.Q_TILE_SIZE
        )
        logical_fields = jnp.stack(
            (
                jnp.where(valid_page, req_id, -1),
                jnp.where(valid_page, page_idx, 0),
                q_global_start,
                kv_global_start,
                kv_valid_len,
                q_hbm_offset,
                q_tile_size,
                jnp.array(0, dtype=jnp.int32),
                jnp.array(0, dtype=jnp.int32),
                jnp.array(0, dtype=jnp.int32),
                jnp.array(0, dtype=jnp.int32),
            )
        )
        packed_row = jnp.concatenate(
            (
                logical_fields,
                jnp.zeros(
                    (
                        RuntimeScheduleField.PACKED_NUM_FIELDS
                        - RuntimeScheduleField.NUM_FIELDS,
                    ),
                    dtype=jnp.int32,
                ),
            )
        )
        sched_vmem_ref[consumer_rank, lane, :] = packed_row


def _stage_schedule_step_from_tile_plan(
    plan_values,
    block_table_values,
    sched_vmem_ref,
    group_in_tile,
    source_rank,
    *,
    state_mode,
    pcp_size,
    page_size,
    interleave_size,
    lane,
):
    if state_mode == "current":
        _stage_current_schedule_step_from_tile_plan(
            plan_values,
            block_table_values,
            sched_vmem_ref,
            group_in_tile,
            source_rank,
            pcp_size=pcp_size,
            page_size=page_size,
            interleave_size=interleave_size,
            lane=lane,
        )
    elif state_mode == "history":
        _stage_history_schedule_step_from_tile_plan(
            plan_values,
            block_table_values,
            sched_vmem_ref,
            group_in_tile,
            source_rank,
            pcp_size=pcp_size,
            page_size=page_size,
            interleave_size=interleave_size,
            lane=lane,
        )
    else:
        raise ValueError(f"Unsupported PCP state mode: {state_mode}")


def _normalize_q_compute_size(q_block_size: int, q_compute_size: int | None) -> int:
    if q_compute_size is None:
        q_compute_size = q_block_size
    q_compute_size = int(q_compute_size)
    if q_compute_size <= 0:
        raise ValueError("q_compute_size must be positive.")
    if q_compute_size > q_block_size:
        raise ValueError("q_compute_size must be <= q_block_size.")
    if q_block_size % q_compute_size != 0:
        raise NotImplementedError(
            "PCP streaming RPA requires q_block_size to be divisible by q_compute_size."
        )
    if q_compute_size % TPU_HBM_ROW_TILE != 0:
        raise NotImplementedError(
            "PCP streaming RPA requires q_compute_size to be a multiple of "
            f"{TPU_HBM_ROW_TILE}."
        )
    return q_compute_size


def _load_compact_q_tile_multi_head(
    q_ref, q_vmem_ref, local_dma_sem, q_hbm_offset, q_tile_size
):
    q_vmem_ref[...] = jnp.zeros_like(q_vmem_ref)

    @pl.when(q_tile_size > 0)
    def _load_q_tile():
        q_load = pltpu.make_async_copy(
            src_ref=q_ref.at[
                pl.ds(q_hbm_offset, q_tile_size),
                :,
                :,
                :,
            ],
            dst_ref=q_vmem_ref.at[
                pl.ds(0, q_tile_size),
                :,
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        q_load.start()
        q_load.wait()


def _store_compact_output_tile_multi_head(
    o_ref, o_vmem_ref, local_dma_sem, o_hbm_offset, q_tile_size
):
    @pl.when(q_tile_size > 0)
    def _store_output_tile():
        store = pltpu.make_async_copy(
            src_ref=o_vmem_ref.at[
                pl.ds(0, q_tile_size),
                :,
                :,
                :,
            ],
            dst_ref=o_ref.at[
                pl.ds(o_hbm_offset, q_tile_size),
                :,
                :,
                :,
            ],
            sem=local_dma_sem,
        )
        store.start()
        store.wait()


def _load_local_kv_page_all_heads_packed(
    kv_cache_ref, kv_vmem_ref, sem, sched_vmem_ref, lane, *, packed_kv_groups, kv_layout
):
    local_page_idx = sched_vmem_ref[0, lane, RuntimeScheduleField.KV_PAGE_IDX]
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        load = pltpu.make_async_copy(
            src_ref=kv_cache_ref.at[0, local_page_idx, :, :, :, :],
            dst_ref=kv_vmem_ref.at[0, 0, :, :, :, :],
            sem=sem,
        )
        load.start()
        load.wait()
        return
    load = pltpu.make_async_copy(
        src_ref=kv_cache_ref.at[
            0,
            local_page_idx,
            :,
            pl.ds(0, packed_kv_groups),
            :,
            :,
        ],
        dst_ref=kv_vmem_ref.at[0, 0],
        sem=sem,
    )
    load.start()
    load.wait()


def _load_local_current_or_boundary_kv_all_heads_packed(
    current_kv_ref,
    kv_cache_ref,
    kv_vmem_ref,
    sem,
    sched_vmem_ref,
    lane,
    *,
    packed_kv_groups,
    kv_layout,
):
    kv_hbm_offset = sched_vmem_ref[0, lane, RuntimeScheduleField.KV_HBM_OFFSET]
    kv_valid_len = sched_vmem_ref[0, lane, RuntimeScheduleField.KV_VALID_LEN]
    load_history_boundary = kv_hbm_offset < 0
    local_page_idx = sched_vmem_ref[0, lane, RuntimeScheduleField.KV_PAGE_IDX]

    @pl.when(load_history_boundary)
    def _load_history_boundary_page():
        if kv_layout == KVLayout.SEQ_ALONG_LANE:
            load = pltpu.make_async_copy(
                src_ref=kv_cache_ref.at[0, local_page_idx, :, :, :, :],
                dst_ref=kv_vmem_ref.at[0, 0, :, :, :, :],
                sem=sem,
            )
            load.start()
            load.wait()
            return
        load = pltpu.make_async_copy(
            src_ref=kv_cache_ref.at[
                0,
                local_page_idx,
                :,
                pl.ds(0, packed_kv_groups),
                :,
                :,
            ],
            dst_ref=kv_vmem_ref.at[0, 0],
            sem=sem,
        )
        load.start()
        load.wait()

    @pl.when(jnp.logical_and(~load_history_boundary, kv_valid_len > 0))
    def _load_current_kv():
        if kv_layout == KVLayout.SEQ_ALONG_LANE:
            _copy_hnd_token_slice(
                current_kv_ref,
                kv_vmem_ref.at[0, 0],
                kv_hbm_offset,
                0,
                kv_valid_len,
                sem,
                source_hbm=True,
                destination_hbm=False,
            )
            return
        load = pltpu.make_async_copy(
            src_ref=current_kv_ref.at[
                pl.ds(kv_hbm_offset, kv_valid_len),
                pl.ds(0, packed_kv_groups),
                :,
                :,
            ],
            dst_ref=kv_vmem_ref.at[
                0,
                0,
                pl.ds(0, kv_valid_len),
                pl.ds(0, packed_kv_groups),
                :,
                :,
            ],
            sem=sem,
        )
        load.start()
        load.wait()


def _load_local_causal_sub_block_seq_along_lane(
    current_kv_ref,
    kv_cache_ref,
    kv_vmem_ref,
    sem,
    sched_vmem_ref,
    sub_block,
    *,
    page_size,
):
    """Load one group of a multi-group causal block into ring slot 0.

    The group's schedule row is schedule lane `sub_block`; its tokens land at
    [sub_block * page_size, +page_size) of the slot's token (lane) axis.
    Same sources as _load_local_current_or_boundary_kv_all_heads_packed: the
    old paged cache for a history-boundary group, else the fresh KV rows.
    """
    kv_hbm_offset = sched_vmem_ref[0, sub_block, RuntimeScheduleField.KV_HBM_OFFSET]
    kv_valid_len = sched_vmem_ref[0, sub_block, RuntimeScheduleField.KV_VALID_LEN]
    load_history_boundary = kv_hbm_offset < 0
    local_page_idx = sched_vmem_ref[0, sub_block, RuntimeScheduleField.KV_PAGE_IDX]
    token_offset = sub_block * page_size

    @pl.when(load_history_boundary)
    def _load_history_boundary_page():
        load = pltpu.make_async_copy(
            src_ref=kv_cache_ref.at[0, local_page_idx, :, :, :, :],
            dst_ref=kv_vmem_ref.at[0, 0, :, :, :, pl.ds(token_offset, page_size)],
            sem=sem,
        )
        load.start()
        load.wait()

    @pl.when(jnp.logical_and(~load_history_boundary, kv_valid_len > 0))
    def _load_current_kv():
        _copy_hnd_token_slice(
            current_kv_ref,
            kv_vmem_ref.at[0, 0],
            kv_hbm_offset,
            token_offset,
            kv_valid_len,
            sem,
            source_hbm=True,
            destination_hbm=False,
        )


def _causal_block_mask_state(
    sched_vmem_ref,
    consumer_rank,
    *,
    sub_blocks,
    q_block_size,
    page_size,
    pcp_size,
    interleave_size,
):
    """(full, visible) scalars for the causal block of this round.

    full: the Q tile is full and every group of the block holds a full page
    of valid tokens, so the row and token validity masks select everything
    and only the causal position mask is left. visible: also the block's last
    token precedes the tile's first Q position (Q positions grow with the
    row), so every mask selects everything. Either way the reduced update
    gives the same bits as the fully masked one.
    """
    q_global_start = sched_vmem_ref[
        consumer_rank, 0, RuntimeScheduleField.Q_GLOBAL_START
    ]
    q_tile_size = sched_vmem_ref[consumer_rank, 0, RuntimeScheduleField.Q_TILE_SIZE]
    last = page_size - 1
    last_token_offset = (
        last // interleave_size
    ) * pcp_size * interleave_size + last % interleave_size
    full = q_tile_size == q_block_size
    visible = full
    for sub in range(sub_blocks):
        req_id = sched_vmem_ref[consumer_rank, sub, RuntimeScheduleField.REQ_ID]
        kv_global_start = sched_vmem_ref[
            consumer_rank, sub, RuntimeScheduleField.KV_GLOBAL_START
        ]
        kv_valid_len = sched_vmem_ref[
            consumer_rank, sub, RuntimeScheduleField.KV_VALID_LEN
        ]
        group_full = jnp.logical_and(req_id != -1, kv_valid_len == page_size)
        full = jnp.logical_and(full, group_full)
        visible = jnp.logical_and(
            visible,
            jnp.logical_and(
                group_full, kv_global_start + last_token_offset <= q_global_start
            ),
        )
    return full, visible


def _load_local_history_kv_block_packed(
    kv_cache_ref,
    kv_vmem_ref,
    sem,
    page_indices,
    *,
    packed_kv_groups,
    page_size,
    kv_layout,
):
    """DMA this rank's history pages of one block into ring slot 0.

    SEQ_ALONG_LANE pages sit side by side along the token (lane) axis of the
    slot; HEAD_ALONG_SUBLANE pages fill the slot's page axis.
    """
    copies = []
    for block_page, local_page_idx in enumerate(page_indices):
        if kv_layout == KVLayout.SEQ_ALONG_LANE:
            src_ref = kv_cache_ref.at[0, local_page_idx, :, :, :, :]
            dst_ref = kv_vmem_ref.at[
                0, 0, :, :, :, pl.ds(block_page * page_size, page_size)
            ]
        else:
            src_ref = kv_cache_ref.at[
                0,
                local_page_idx,
                :,
                pl.ds(0, packed_kv_groups),
                :,
                :,
            ]
            dst_ref = kv_vmem_ref.at[0, block_page]
        copies.append(pltpu.make_async_copy(src_ref=src_ref, dst_ref=dst_ref, sem=sem))
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


class _EitherRemoteCopy:
    """One of two remote copies on the same semaphores, picked by a traced
    flag that is equal on both ends of each copy."""

    def __init__(self, use_first, first, second):
        self._use_first = use_first
        self._first = first
        self._second = second

    def _either(self, method):
        @pl.when(self._use_first)
        def _first():
            getattr(self._first, method)()

        @pl.when(jnp.logical_not(self._use_first))
        def _second():
            getattr(self._second, method)()

    def start(self):
        self._either("start")

    def wait_send(self):
        self._either("wait_send")

    def wait_recv(self):
        self._either("wait_recv")


def _mesh_device_id(mesh_axis_names, pcp_axis_name, pcp_rank):
    return tuple(
        pcp_rank if axis_name == pcp_axis_name else lax.axis_index(axis_name)
        for axis_name in mesh_axis_names
    )


def _run_pcp_page_groups_multi_head(
    active_tiles,
    active_page_groups,
    q_ref,
    current_kv_ref,
    kv_cache_ref,
    captured_kv_ref,
    tile_plan_ref,
    block_tables_ref,
    tile_ids_ref,
    group_starts_ref,
    sched_dma_sem,
    local_dma_sem,
    capture_dma_sem,
    remote_send_sems,
    remote_recv_sems,
    remote_sync_sems,
    group_slot_free_sems,
    plan_vmem_ref,
    block_table_vmem_ref,
    tile_ids_vmem_ref,
    group_starts_vmem_ref,
    sched_vmem_ref,
    q_vmem_ref,
    kv_vmem_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    state_m_ref,
    state_l_ref,
    state_acc_ref,
    o_ref,
    *,
    pcp_size,
    interleave_size,
    lane,
    q_compute_size,
    sm_scale,
    packed_kv_groups,
    page_size,
    kv_layout,
    k_scale,
    v_scale,
    mesh_axis_names,
    pcp_axis_name,
    state_mode,
    kv_pages_per_block=1,
    q_unroll=None,
    q_prescale=None,
    fp8_k=False,
    fp8_v=False,
    lean=False,
    causal_kv_groups=1,
    causal_fast_blocks=False,
    dense_l=False,
):
    """Run every active page group of one pass.

    kv_pages_per_block > 1 (history pass only) streams that many local pages
    per ring round, so each online-softmax update covers
    kv_pages_per_block * page_size tokens per source rank.
    q_unroll Q compute steps are unrolled together (None: all of them).
    q_prescale multiplies each loaded Q tile by this power of two (sm_scale).
    lean skips the history pass's unused per-round schedule staging and uses
    the reduced causal masks.
    causal_kv_groups (causal pass, 1 or 2): consecutive groups of a tile's
    causal schedule that one ring round carries side by side and one
    online-softmax update consumes (SEQ_ALONG_LANE with lean only). The page
    group loop then runs over blocks of that many groups.
    causal_fast_blocks (causal pass): update blocks that every Q row of the
    tile fully sees without masks, and blocks of a full Q tile whose token
    slots are all valid with the causal position mask only (bit-identical).
    dense_l (history pass): the running sum l lives lane-dense in
    l_scratch_ref (same values; see _pack_rows_to_lanes), and blocks of an
    even 4+ pages fold a tail block's valid pages in half-block updates.
    """
    if state_mode not in ("current", "history"):
        raise ValueError(f"Unsupported PCP state mode: {state_mode}")
    causal = state_mode == "current"
    if causal and kv_pages_per_block != 1:
        raise NotImplementedError(
            "The causal PCP pass consumes one page per ring round."
        )
    if causal_kv_groups not in (1, 2):
        raise NotImplementedError(
            f"causal_kv_groups must be 1 or 2, got {causal_kv_groups}."
        )
    if causal_kv_groups > 1 and not (
        causal and lean and kv_layout == KVLayout.SEQ_ALONG_LANE and lane == 0
    ):
        raise NotImplementedError(
            "Multi-group causal blocks need the causal pass, lean masks, a "
            "SEQ_ALONG_LANE cache and one schedule lane."
        )
    if causal_fast_blocks and not causal:
        raise ValueError("causal_fast_blocks applies to the causal pass only.")
    if dense_l and causal:
        raise ValueError("dense_l applies to the history pass only.")
    causal_groups = causal_kv_groups if causal else 1
    history_blocks = state_mode == "history" and (kv_pages_per_block > 1 or lean)
    # With the lane-dense sum, blocks of an even 4+ pages fold a tail block
    # in half-block updates (SEQ_ALONG_LANE).
    half_tail_blocks = (
        dense_l
        and kv_pages_per_block >= 4
        and kv_pages_per_block % 2 == 0
        and kv_layout == KVLayout.SEQ_ALONG_LANE
    )
    q_steps = q_vmem_ref.shape[0] // q_compute_size
    unroll_q_steps = True if q_unroll is None or q_unroll >= q_steps else q_unroll
    my_id = lax.axis_index(pcp_axis_name)
    next_rank = lax.rem(my_id + 1, pcp_size)
    prev_rank = lax.rem(my_id + pcp_size - 1, pcp_size)
    next_device_id = _mesh_device_id(mesh_axis_names, pcp_axis_name, next_rank)
    prev_device_id = _mesh_device_id(mesh_axis_names, pcp_axis_name, prev_rank)

    ids_load = pltpu.make_async_copy(
        src_ref=tile_ids_ref.at[:, :],
        dst_ref=tile_ids_vmem_ref.at[:, :],
        sem=sched_dma_sem,
    )
    # TODO: Overlap these independent metadata DMAs by starting both copies
    # before waiting when schedule staging becomes a material kernel cost.
    ids_load.start()
    ids_load.wait()
    starts_load = pltpu.make_async_copy(
        src_ref=group_starts_ref.at[:, :],
        dst_ref=group_starts_vmem_ref.at[:, :],
        sem=sched_dma_sem,
    )
    starts_load.start()
    starts_load.wait()
    tile_ids = tile_ids_vmem_ref[...]
    group_starts = group_starts_vmem_ref[...]

    def _run_page_group(group_idx, kv_group_ref):
        tile_pos = _group_tile_position(group_starts, active_tiles, group_idx)
        tile_id = _vector_lookup(tile_ids, tile_pos)
        tile_group_start = _vector_lookup(group_starts, tile_pos)
        group_in_tile = group_idx - tile_group_start

        @pl.when(group_in_tile == 0)
        def _load_tile_metadata():
            _load_hbm_row(tile_plan_ref, plan_vmem_ref, sched_dma_sem, tile_id)
            req_id = _tile_plan_value_static(
                plan_vmem_ref[...], 0, TilePlanField.REQ_ID
            )
            _load_hbm_row(block_tables_ref, block_table_vmem_ref, sched_dma_sem, req_id)

        plan_values = plan_vmem_ref[...]
        block_table_values = block_table_vmem_ref[...]

        def _stage_causal_groups(source_rank):
            # Group (block index * groups + sub-block) goes to schedule lane
            # sub-block. Consumer fields do not depend on the source rank.
            for sub in range(causal_groups):
                _stage_schedule_step_from_tile_plan(
                    plan_values,
                    block_table_values,
                    sched_vmem_ref,
                    group_in_tile * causal_groups + sub,
                    source_rank,
                    state_mode=state_mode,
                    pcp_size=pcp_size,
                    page_size=page_size,
                    interleave_size=interleave_size,
                    lane=sub,
                )

        if causal_groups > 1:
            _stage_causal_groups(my_id)
        else:
            _stage_schedule_step_from_tile_plan(
                plan_values,
                block_table_values,
                sched_vmem_ref,
                group_in_tile,
                jnp.array(0, dtype=jnp.int32),
                state_mode=state_mode,
                pcp_size=pcp_size,
                page_size=page_size,
                interleave_size=interleave_size,
                lane=lane,
            )
        q_hbm_offset = sched_vmem_ref[my_id, lane, RuntimeScheduleField.Q_HBM_OFFSET]
        group_o_hbm_offset = q_hbm_offset
        group_q_tile_size = sched_vmem_ref[
            my_id, lane, RuntimeScheduleField.Q_TILE_SIZE
        ]
        group_load_q = group_in_tile == 0
        q_tile_size = jnp.where(group_load_q, group_q_tile_size, 0)

        if state_mode == "current":

            @pl.when(group_load_q)
            def _reset_current_state_tile():
                _reset_multi_head_online_state(
                    m_scratch_ref, l_scratch_ref, acc_scratch_ref
                )

        else:

            @pl.when(group_load_q)
            def _load_history_state_tile():
                _load_multi_head_online_state_tile(
                    state_m_ref,
                    state_l_ref,
                    state_acc_ref,
                    local_dma_sem,
                    m_scratch_ref,
                    l_scratch_ref,
                    acc_scratch_ref,
                    q_hbm_offset,
                    q_tile_size,
                    dense_l=dense_l,
                )

        @pl.when(group_load_q)
        def _load_q_tile():
            _load_compact_q_tile_multi_head(
                q_ref,
                q_vmem_ref,
                local_dma_sem,
                q_hbm_offset,
                q_tile_size,
            )
            if q_prescale is not None:
                q_vmem_ref[...] = q_vmem_ref[...] * jnp.asarray(
                    q_prescale, dtype=q_vmem_ref.dtype
                )

        history_valid_pages = None
        if history_blocks:
            # History groups hold only full virtual pages: the tile's last
            # group may cover fewer than kv_pages_per_block of them. Its
            # missing pages repeat the last valid page and are masked.
            history_token_count = _tile_plan_value_static(
                plan_values, 0, TilePlanField.REQUEST_ABSOLUTE_QUERY_START
            )
            full_history_pages = history_token_count // (page_size * pcp_size)
            first_local_page = group_in_tile * kv_pages_per_block
            history_valid_pages = jnp.clip(
                full_history_pages - first_local_page, 0, kv_pages_per_block
            )
            last_local_page = jnp.maximum(full_history_pages - 1, 0)
            page_indices = [
                _vector_lookup(
                    block_table_values,
                    jnp.clip(
                        jnp.minimum(first_local_page + block_page, last_local_page),
                        0,
                        block_table_values.size - 1,
                    ),
                )
                for block_page in range(kv_pages_per_block)
            ]
            _load_local_history_kv_block_packed(
                kv_cache_ref,
                kv_group_ref,
                local_dma_sem,
                page_indices,
                packed_kv_groups=packed_kv_groups,
                page_size=page_size,
                kv_layout=kv_layout,
            )
        elif causal_groups > 1:
            # The groups were staged with this rank as the source above.
            for sub in range(causal_groups):
                _load_local_causal_sub_block_seq_along_lane(
                    current_kv_ref,
                    kv_cache_ref,
                    kv_group_ref,
                    local_dma_sem,
                    sched_vmem_ref,
                    sub,
                    page_size=page_size,
                )
        else:
            _stage_schedule_step_from_tile_plan(
                plan_values,
                block_table_values,
                sched_vmem_ref,
                group_in_tile,
                my_id,
                state_mode=state_mode,
                pcp_size=pcp_size,
                page_size=page_size,
                interleave_size=interleave_size,
                lane=lane,
            )
            if state_mode == "current":
                _load_local_current_or_boundary_kv_all_heads_packed(
                    current_kv_ref,
                    kv_cache_ref,
                    kv_group_ref,
                    local_dma_sem,
                    sched_vmem_ref,
                    lane,
                    packed_kv_groups=packed_kv_groups,
                    kv_layout=kv_layout,
                )
            else:
                _load_local_kv_page_all_heads_packed(
                    kv_cache_ref,
                    kv_group_ref,
                    local_dma_sem,
                    sched_vmem_ref,
                    lane,
                    packed_kv_groups=packed_kv_groups,
                    kv_layout=kv_layout,
                )

        @pl.when(group_idx > 0)
        def _wait_previous_group_slot_free():
            pl.semaphore_wait(group_slot_free_sems.at[lane], 1)

        def _round_loop(round_idx, carry):
            del carry
            curr_slot = lax.rem(round_idx, KV_RING_SLOTS)
            src_rank = lax.rem(my_id + pcp_size - round_idx, pcp_size)

            if causal_groups > 1:

                @pl.when(round_idx > 0)
                def _load_round_causal_schedules():
                    _stage_causal_groups(src_rank)

            elif not history_blocks:

                @pl.when(round_idx > 0)
                def _load_round_schedule():
                    _stage_schedule_step_from_tile_plan(
                        plan_values,
                        block_table_values,
                        sched_vmem_ref,
                        group_in_tile,
                        src_rank,
                        state_mode=state_mode,
                        pcp_size=pcp_size,
                        page_size=page_size,
                        interleave_size=interleave_size,
                        lane=lane,
                    )

            next_slot = lax.rem(round_idx + 1, KV_RING_SLOTS)
            safe_round_idx = jnp.minimum(round_idx, pcp_size - 2)
            safe_slot_free_round_idx = jnp.clip(round_idx - 2, 0, pcp_size - 2)

            @pl.when(jnp.logical_and(round_idx >= 2, round_idx < pcp_size - 1))
            def _wait_remote_sync():
                pl.semaphore_wait(
                    remote_sync_sems.at[lane, safe_slot_free_round_idx], 1
                )

            remote_op = pltpu.make_async_remote_copy(
                src_ref=kv_group_ref.at[curr_slot],
                dst_ref=kv_group_ref.at[next_slot],
                send_sem=remote_send_sems.at[lane, safe_round_idx],
                recv_sem=remote_recv_sems.at[lane, safe_round_idx],
                device_id=next_device_id,
                device_id_type=pl.DeviceIdType.MESH,
            )
            ring_op = remote_op
            if half_tail_blocks:
                # A tail block with at most half its pages valid (the same
                # group, so the same count, on every rank) passes only that
                # half of the slot on: the half-block updates read no more.
                assert history_valid_pages is not None
                ring_tokens = pl.ds(0, (kv_pages_per_block // 2) * page_size)
                ring_op = _EitherRemoteCopy(
                    history_valid_pages <= kv_pages_per_block // 2,
                    pltpu.make_async_remote_copy(
                        src_ref=kv_group_ref.at[curr_slot, :, :, :, :, ring_tokens],
                        dst_ref=kv_group_ref.at[next_slot, :, :, :, :, ring_tokens],
                        send_sem=remote_send_sems.at[lane, safe_round_idx],
                        recv_sem=remote_recv_sems.at[lane, safe_round_idx],
                        device_id=next_device_id,
                        device_id_type=pl.DeviceIdType.MESH,
                    ),
                    remote_op,
                )

            @pl.when(round_idx < pcp_size - 1)
            def _start_remote_copy():
                ring_op.start()

            if causal_groups > 1:
                # Each group captures its own rows from its token range of
                # the slot (SEQ_ALONG_LANE only).
                for sub in range(causal_groups):
                    sub_capture_len = sched_vmem_ref[
                        my_id, sub, RuntimeScheduleField.CAPTURE_LEN
                    ]
                    sub_capture_src_offset = jnp.maximum(
                        sched_vmem_ref[
                            my_id, sub, RuntimeScheduleField.CAPTURE_SRC_OFFSET
                        ],
                        0,
                    )
                    sub_capture_dst_offset = jnp.maximum(
                        sched_vmem_ref[
                            my_id, sub, RuntimeScheduleField.CAPTURE_DST_OFFSET
                        ],
                        0,
                    )

                    @pl.when(sub_capture_len > 0)
                    def _capture_group_hnd(
                        sub=sub,
                        sub_capture_len=sub_capture_len,
                        sub_capture_src_offset=sub_capture_src_offset,
                        sub_capture_dst_offset=sub_capture_dst_offset,
                    ):
                        _copy_hnd_token_slice(
                            kv_group_ref.at[curr_slot, 0],
                            captured_kv_ref,
                            sub_capture_src_offset + sub * page_size,
                            sub_capture_dst_offset,
                            sub_capture_len,
                            capture_dma_sem,
                            source_hbm=False,
                            destination_hbm=True,
                        )

            elif state_mode == "current":
                capture_src_offset = sched_vmem_ref[
                    my_id, lane, RuntimeScheduleField.CAPTURE_SRC_OFFSET
                ]
                capture_dst_offset = sched_vmem_ref[
                    my_id, lane, RuntimeScheduleField.CAPTURE_DST_OFFSET
                ]
                capture_len = sched_vmem_ref[
                    my_id, lane, RuntimeScheduleField.CAPTURE_LEN
                ]
                capture_active = capture_len > 0
                safe_capture_src_offset = jnp.maximum(capture_src_offset, 0)
                safe_capture_dst_offset = jnp.maximum(capture_dst_offset, 0)
                if kv_layout == KVLayout.SEQ_ALONG_LANE:

                    @pl.when(capture_active)
                    def _capture_hnd():
                        _copy_hnd_token_slice(
                            kv_group_ref.at[curr_slot, 0],
                            captured_kv_ref,
                            safe_capture_src_offset,
                            safe_capture_dst_offset,
                            capture_len,
                            capture_dma_sem,
                            source_hbm=False,
                            destination_hbm=True,
                        )
                else:
                    capture_op = pltpu.make_async_copy(
                        src_ref=kv_group_ref.at[
                            curr_slot,
                            0,
                            pl.ds(safe_capture_src_offset, capture_len),
                            :,
                            :,
                            :,
                        ],
                        dst_ref=captured_kv_ref.at[
                            pl.ds(safe_capture_dst_offset, capture_len),
                            :,
                            :,
                            :,
                        ],
                        sem=capture_dma_sem,
                    )

                    @pl.when(capture_active)
                    def _start_capture():
                        capture_op.start()

            consume = functools.partial(
                _consume_scheduled_kv_page_multi_head,
                q_vmem_ref,
                kv_group_ref,
                sched_vmem_ref,
                curr_slot,
                my_id,
                lane,
                m_scratch_ref,
                l_scratch_ref,
                acc_scratch_ref,
                sm_scale=sm_scale,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
                q_compute_size=q_compute_size,
                k_scale=k_scale,
                v_scale=v_scale,
                causal=causal,
                kv_layout=kv_layout,
                q_prescaled=q_prescale is not None,
                fp8_k=fp8_k,
                fp8_v=fp8_v,
                lean_masks=lean and causal,
                unroll_q_steps=unroll_q_steps,
            )
            if dense_l:
                consume = functools.partial(consume, dense_l=True)
            if causal_groups > 1:
                consume = functools.partial(consume, causal_sub_blocks=causal_groups)
            if causal_fast_blocks:
                full_block, visible_block = _causal_block_mask_state(
                    sched_vmem_ref,
                    my_id,
                    sub_blocks=causal_groups,
                    q_block_size=q_vmem_ref.shape[0],
                    page_size=page_size,
                    pcp_size=pcp_size,
                    interleave_size=interleave_size,
                )

                @pl.when(visible_block)
                def _consume_visible_block():
                    consume(causal_unmasked=True)

                @pl.when(jnp.logical_and(full_block, jnp.logical_not(visible_block)))
                def _consume_full_block():
                    consume(causal_full_block=True)

                @pl.when(jnp.logical_not(full_block))
                def _consume_masked_block():
                    consume()

            elif history_blocks and kv_pages_per_block > 1 and half_tail_blocks:
                # A tail block folds its valid pages in half-block updates (a
                # rolled loop: one more copy of the update code, not two), so
                # it costs about what the half-size block's updates cost. Each
                # half masks its missing pages, even a half with none missing
                # (the half-size block's full block runs unmasked): an unmasked
                # copy of the update for such halves adds program size that
                # costs every call more than the mask costs the halves.
                assert history_valid_pages is not None
                half_pages = kv_pages_per_block // 2
                full_block = history_valid_pages == kv_pages_per_block

                @pl.when(full_block)
                def _consume_full_block():
                    consume()

                @pl.when(jnp.logical_not(full_block))
                def _consume_tail_block():
                    def _consume_half(half, carry):
                        half_valid_pages = jnp.clip(
                            history_valid_pages - half * half_pages, 0, half_pages
                        )
                        consume(
                            kv_valid_tokens=half_valid_pages * page_size,
                            kv_tokens=half_pages * page_size,
                            kv_token_offset=half * (half_pages * page_size),
                        )
                        return carry

                    lax.fori_loop(
                        0,
                        (history_valid_pages + half_pages - 1) // half_pages,
                        _consume_half,
                        jnp.array(0, dtype=jnp.int32),
                    )

            elif history_blocks and kv_pages_per_block > 1:
                full_block = history_valid_pages == kv_pages_per_block

                @pl.when(full_block)
                def _consume_full_block():
                    consume()

                @pl.when(jnp.logical_not(full_block))
                def _consume_partial_block():
                    consume(kv_valid_tokens=history_valid_pages * page_size)

            else:
                consume()

            if state_mode == "current" and kv_layout != KVLayout.SEQ_ALONG_LANE:

                @pl.when(capture_active)
                def _finish_capture():
                    capture_op.wait()

            @pl.when(round_idx < pcp_size - 1)
            def _finish_remote_copy():
                ring_op.wait_send()

                @pl.when(round_idx < pcp_size - 3)
                def _signal_prev_device():
                    pl.semaphore_signal(
                        remote_sync_sems.at[lane, safe_round_idx],
                        1,
                        device_id=prev_device_id,
                        device_id_type=pl.DeviceIdType.MESH,
                    )

                ring_op.wait_recv()

            return jnp.array(0, dtype=jnp.int32)

        lax.fori_loop(
            0,
            pcp_size,
            _round_loop,
            jnp.array(0, dtype=jnp.int32),
            unroll=False,
        )

        @pl.when(group_idx < active_page_groups - 1)
        def _signal_next_group_slot_free():
            pl.semaphore_signal(
                group_slot_free_sems.at[lane],
                1,
                device_id=prev_device_id,
                device_id_type=pl.DeviceIdType.MESH,
            )

        if state_mode == "current":
            num_groups_field = TilePlanField.CURRENT_NUM_GROUPS
        else:
            num_groups_field = TilePlanField.HISTORY_NUM_GROUPS
        tile_num_groups = _tile_plan_value_static(plan_values, 0, num_groups_field)
        if causal_groups > 1:
            # The loop runs over blocks of causal_groups groups.
            tile_num_groups = (tile_num_groups + causal_groups - 1) // causal_groups
        store_q_tile_size = jnp.where(
            group_in_tile == tile_num_groups - 1,
            group_q_tile_size,
            0,
        )
        if state_mode == "current":
            _store_multi_head_online_state_tile(
                state_m_ref,
                state_l_ref,
                state_acc_ref,
                local_dma_sem,
                m_scratch_ref,
                l_scratch_ref,
                acc_scratch_ref,
                q_hbm_offset,
                store_q_tile_size,
            )
        else:

            @pl.when(store_q_tile_size > 0)
            def _write_and_store_history_output():
                _write_multi_head_output_from_state(
                    q_vmem_ref, l_scratch_ref, acc_scratch_ref, dense_l=dense_l
                )
                _store_compact_output_tile_multi_head(
                    o_ref,
                    q_vmem_ref,
                    local_dma_sem,
                    group_o_hbm_offset,
                    store_q_tile_size,
                )

        return jnp.array(0, dtype=jnp.int32)

    def _page_group_loop(group_idx, carry):
        del carry
        return _run_page_group(group_idx, kv_vmem_ref)

    lax.fori_loop(
        0,
        active_page_groups,
        _page_group_loop,
        jnp.array(0, dtype=jnp.int32),
        unroll=False,
    )


def _pcp_streaming_attention_current_state_page_groups_multi_head_kernel(
    pass_meta_ref,
    q_ref,
    current_kv_ref,
    kv_cache_ref,
    tile_plan_ref,
    block_tables_ref,
    tile_ids_ref,
    group_starts_ref,
    m_out_ref,
    l_out_ref,
    acc_out_ref,
    captured_kv_out_ref,
    sched_dma_sem,
    local_dma_sem,
    capture_dma_sem,
    remote_send_sems,
    remote_recv_sems,
    remote_sync_sems,
    group_slot_free_sems,
    plan_vmem_ref,
    block_table_vmem_ref,
    tile_ids_vmem_ref,
    group_starts_vmem_ref,
    sched_vmem_ref,
    q_vmem_ref,
    kv_vmem_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    *,
    pcp_size,
    interleave_size,
    num_lanes,
    q_compute_size,
    num_tiles,
    max_page_groups,
    sm_scale,
    packed_kv_groups,
    page_size,
    kv_layout,
    k_scale,
    v_scale,
    mesh_axis_names,
    pcp_axis_name,
    q_prescale=None,
    lean=False,
    causal_kv_groups=1,
    causal_fast_blocks=False,
):
    """Current-chunk causal PCP body that only materializes online state."""
    for lane in range(num_lanes):
        active_tiles = jnp.minimum(pass_meta_ref[0], num_tiles)
        active_page_groups = jnp.minimum(pass_meta_ref[1], max_page_groups)
        _run_pcp_page_groups_multi_head(
            active_tiles,
            active_page_groups,
            q_ref,
            current_kv_ref,
            kv_cache_ref,
            captured_kv_out_ref,
            tile_plan_ref,
            block_tables_ref,
            tile_ids_ref,
            group_starts_ref,
            sched_dma_sem,
            local_dma_sem,
            capture_dma_sem,
            remote_send_sems,
            remote_recv_sems,
            remote_sync_sems,
            group_slot_free_sems,
            plan_vmem_ref,
            block_table_vmem_ref,
            tile_ids_vmem_ref,
            group_starts_vmem_ref,
            sched_vmem_ref,
            q_vmem_ref,
            kv_vmem_ref,
            m_scratch_ref,
            l_scratch_ref,
            acc_scratch_ref,
            m_out_ref,
            l_out_ref,
            acc_out_ref,
            None,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            lane=lane,
            q_compute_size=q_compute_size,
            sm_scale=sm_scale,
            packed_kv_groups=packed_kv_groups,
            page_size=page_size,
            kv_layout=kv_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            state_mode="current",
            q_prescale=q_prescale,
            lean=lean,
            causal_kv_groups=causal_kv_groups,
            causal_fast_blocks=causal_fast_blocks,
        )


def _pcp_streaming_attention_history_output_page_groups_multi_head_kernel(
    pass_meta_ref,
    q_ref,
    kv_cache_ref,
    tile_plan_ref,
    block_tables_ref,
    tile_ids_ref,
    group_starts_ref,
    m_in_ref,
    l_in_ref,
    acc_in_ref,
    o_ref,
    sched_dma_sem,
    local_dma_sem,
    remote_send_sems,
    remote_recv_sems,
    remote_sync_sems,
    group_slot_free_sems,
    plan_vmem_ref,
    block_table_vmem_ref,
    tile_ids_vmem_ref,
    group_starts_vmem_ref,
    sched_vmem_ref,
    q_vmem_ref,
    kv_vmem_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    *,
    pcp_size,
    interleave_size,
    num_lanes,
    q_compute_size,
    num_tiles,
    max_page_groups,
    sm_scale,
    packed_kv_groups,
    page_size,
    kv_layout,
    k_scale,
    v_scale,
    mesh_axis_names,
    pcp_axis_name,
    kv_pages_per_block=1,
    q_unroll=None,
    q_prescale=None,
    fp8_k=False,
    fp8_v=False,
    lean=False,
    dense_l=False,
):
    """History no-causal PCP body initialized from current state.

    The output has the same shape as Q and is aliased to the Q input by the
    split-path Pallas call. This body only stores O after all history KV has
    been consumed, so the aliased HBM buffer is not overwritten while Q is
    still needed for QK.
    """
    for lane in range(num_lanes):
        active_tiles = jnp.minimum(pass_meta_ref[0], num_tiles)
        active_page_groups = jnp.minimum(pass_meta_ref[1], max_page_groups)
        _run_pcp_page_groups_multi_head(
            active_tiles,
            active_page_groups,
            q_ref,
            None,
            kv_cache_ref,
            None,
            tile_plan_ref,
            block_tables_ref,
            tile_ids_ref,
            group_starts_ref,
            sched_dma_sem,
            local_dma_sem,
            None,
            remote_send_sems,
            remote_recv_sems,
            remote_sync_sems,
            group_slot_free_sems,
            plan_vmem_ref,
            block_table_vmem_ref,
            tile_ids_vmem_ref,
            group_starts_vmem_ref,
            sched_vmem_ref,
            q_vmem_ref,
            kv_vmem_ref,
            m_scratch_ref,
            l_scratch_ref,
            acc_scratch_ref,
            m_in_ref,
            l_in_ref,
            acc_in_ref,
            o_ref,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            lane=lane,
            q_compute_size=q_compute_size,
            sm_scale=sm_scale,
            packed_kv_groups=packed_kv_groups,
            page_size=page_size,
            kv_layout=kv_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            state_mode="history",
            kv_pages_per_block=kv_pages_per_block,
            q_unroll=q_unroll,
            q_prescale=q_prescale,
            fp8_k=fp8_k,
            fp8_v=fp8_v,
            lean=lean,
            dense_l=dense_l,
        )


def _pcp_streaming_attention_zero_history_output_multi_head_kernel(
    pass_meta_ref,
    o_in_ref,
    tile_plan_ref,
    tile_ids_ref,
    group_starts_ref,
    m_in_ref,
    l_in_ref,
    acc_in_ref,
    o_ref,
    sched_dma_sem,
    local_dma_sem,
    plan_vmem_ref,
    tile_ids_vmem_ref,
    group_starts_vmem_ref,
    o_vmem_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    *,
    num_tiles,
    pcp_axis_name,
):
    """Write outputs for tiles whose current pass already covered all KV."""
    del o_in_ref
    my_id = lax.axis_index(pcp_axis_name)
    active_tiles = jnp.minimum(pass_meta_ref[0], num_tiles)
    active_page_groups = pass_meta_ref[1]
    ids_load = pltpu.make_async_copy(
        src_ref=tile_ids_ref.at[:, :],
        dst_ref=tile_ids_vmem_ref.at[:, :],
        sem=sched_dma_sem,
    )
    # TODO: Overlap these independent metadata DMAs by starting both copies
    # before waiting when schedule staging becomes a material kernel cost.
    ids_load.start()
    ids_load.wait()
    starts_load = pltpu.make_async_copy(
        src_ref=group_starts_ref.at[:, :],
        dst_ref=group_starts_vmem_ref.at[:, :],
        sem=sched_dma_sem,
    )
    starts_load.start()
    starts_load.wait()
    tile_ids = tile_ids_vmem_ref[...]
    group_starts = group_starts_vmem_ref[...]

    def _page_group_loop(group_idx, carry):
        del carry
        tile_pos = _group_tile_position(group_starts, active_tiles, group_idx)
        tile_id = _vector_lookup(tile_ids, tile_pos)
        tile_group_start = _vector_lookup(group_starts, tile_pos)
        group_in_tile = group_idx - tile_group_start

        @pl.when(group_in_tile == 0)
        def _load_tile_metadata():
            _load_hbm_row(tile_plan_ref, plan_vmem_ref, sched_dma_sem, tile_id)

        plan_values = plan_vmem_ref[...]
        history_num_groups = _tile_plan_value(
            plan_values, my_id, TilePlanField.HISTORY_NUM_GROUPS
        )
        current_num_groups = _tile_plan_value(
            plan_values, my_id, TilePlanField.CURRENT_NUM_GROUPS
        )
        group_q_hbm_offset = _tile_plan_value(
            plan_values, my_id, TilePlanField.Q_HBM_OFFSET
        )
        group_o_hbm_offset = group_q_hbm_offset
        group_q_tile_size = _tile_plan_value(
            plan_values, my_id, TilePlanField.Q_TILE_SIZE
        )
        write_zero_history = jnp.logical_and(
            group_in_tile == 0,
            jnp.logical_and(current_num_groups > 0, history_num_groups == 0),
        )
        store_q_tile_size = jnp.where(write_zero_history, group_q_tile_size, 0)

        @pl.when(store_q_tile_size > 0)
        def _write_zero_history_output():
            _load_multi_head_online_state_tile(
                m_in_ref,
                l_in_ref,
                acc_in_ref,
                local_dma_sem,
                m_scratch_ref,
                l_scratch_ref,
                acc_scratch_ref,
                group_q_hbm_offset,
                store_q_tile_size,
            )
            _write_multi_head_output_from_state(
                o_vmem_ref, l_scratch_ref, acc_scratch_ref
            )
            _store_compact_output_tile_multi_head(
                o_ref,
                o_vmem_ref,
                local_dma_sem,
                group_o_hbm_offset,
                store_q_tile_size,
            )

        return jnp.array(0, dtype=jnp.int32)

    lax.fori_loop(
        0,
        active_page_groups,
        _page_group_loop,
        jnp.array(0, dtype=jnp.int32),
        unroll=False,
    )


def _pcp_streaming_attention_current_state_page_groups_multi_head_pallas_call(
    q_multi_head,
    current_kv_local,
    kv_cache_local,
    tile_plan,
    block_tables,
    tile_ids,
    group_starts,
    pass_meta,
    *,
    pcp_size: int,
    q_block_size: int,
    sm_scale: float,
    interleave_size: int,
    kv_layout: KVLayout,
    q_compute_size: int | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    mesh_axis_names: tuple[str, ...] = (AXIS,),
    pcp_axis_name: str = AXIS,
    q_prescale: float | None = None,
    lean: bool = False,
    causal_kv_groups: int = 1,
    causal_fast_blocks: bool = False,
):
    local_tokens = q_multi_head.shape[0]
    kv_heads = q_multi_head.shape[1]
    q_per_kv = q_multi_head.shape[2]
    head_dim = q_multi_head.shape[-1]
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        packed_kv_groups = current_kv_local.shape[0]
        page_size = kv_cache_local.shape[-1]
        kv_vmem_shape = (KV_RING_SLOTS, 1, *kv_cache_local.shape[2:])
        if causal_kv_groups > 1:
            # One ring slot holds the block's groups side by side.
            kv_vmem_shape = (
                KV_RING_SLOTS,
                1,
                *kv_cache_local.shape[2:-1],
                causal_kv_groups * page_size,
            )
        captured_kv_hbm_shape = (
            *current_kv_local.shape[:-1],
            local_tokens * pcp_size,
        )
    else:
        packed_kv_groups = current_kv_local.shape[1]
        kv_packing = current_kv_local.shape[2]
        page_size = kv_cache_local.shape[2]
        kv_vmem_shape = (
            KV_RING_SLOTS,
            1,
            page_size,
            packed_kv_groups,
            kv_packing,
            head_dim,
        )
        captured_kv_hbm_shape = (
            local_tokens * pcp_size,
            *current_kv_local.shape[1:],
        )
    num_tiles = tile_plan.shape[0]
    # One tile can need an owner-phase partial fresh group plus one old-cache
    # history-boundary group in addition to its full fresh groups.
    max_page_groups = num_tiles * (math.ceil(local_tokens / interleave_size) + 2)
    num_lanes = 1
    q_compute_size = _normalize_q_compute_size(q_block_size, q_compute_size)
    pass_meta = jnp.asarray(pass_meta, dtype=jnp.int32)

    state_lm_hbm_shape = (
        kv_heads,
        local_tokens,
        q_per_kv,
        ONLINE_STATE_PADDED_LANES,
    )
    state_acc_hbm_shape = (kv_heads, local_tokens, q_per_kv, head_dim)
    state_lm_scratch_shape = (
        kv_heads,
        q_block_size,
        q_per_kv,
        ONLINE_STATE_PADDED_LANES,
    )
    state_acc_scratch_shape = (kv_heads, q_block_size, q_per_kv, head_dim)
    return pl.pallas_call(
        functools.partial(
            _pcp_streaming_attention_current_state_page_groups_multi_head_kernel,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            num_lanes=num_lanes,
            q_compute_size=q_compute_size,
            num_tiles=num_tiles,
            max_page_groups=max_page_groups,
            sm_scale=sm_scale,
            packed_kv_groups=packed_kv_groups,
            page_size=page_size,
            kv_layout=kv_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            q_prescale=q_prescale,
            lean=lean,
            causal_kv_groups=causal_kv_groups,
            causal_fast_blocks=causal_fast_blocks,
        ),
        out_shape=(
            jax.ShapeDtypeStruct(state_lm_hbm_shape, jnp.float32),
            jax.ShapeDtypeStruct(state_lm_hbm_shape, jnp.float32),
            jax.ShapeDtypeStruct(state_acc_hbm_shape, jnp.float32),
            jax.ShapeDtypeStruct(captured_kv_hbm_shape, current_kv_local.dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((num_lanes, pcp_size - 1)),
                pltpu.SemaphoreType.DMA((num_lanes, pcp_size - 1)),
                pltpu.SemaphoreType.REGULAR((num_lanes, pcp_size - 1)),
                pltpu.SemaphoreType.REGULAR((num_lanes,)),
                pltpu.VMEM(tile_plan.shape[1:], tile_plan.dtype),
                pltpu.VMEM(block_tables.shape[1:], block_tables.dtype),
                pltpu.VMEM(tile_ids.shape, tile_ids.dtype),
                pltpu.VMEM(group_starts.shape, group_starts.dtype),
                pltpu.VMEM(
                    (
                        pcp_size,
                        max(num_lanes, causal_kv_groups),
                        RuntimeScheduleField.PACKED_NUM_FIELDS,
                    ),
                    tile_plan.dtype,
                ),
                pltpu.VMEM(
                    (q_block_size, kv_heads, q_per_kv, head_dim), q_multi_head.dtype
                ),
                pltpu.VMEM(kv_vmem_shape, current_kv_local.dtype),
                pltpu.VMEM(state_lm_scratch_shape, jnp.float32),
                pltpu.VMEM(state_lm_scratch_shape, jnp.float32),
                pltpu.VMEM(state_acc_scratch_shape, jnp.float32),
            ),
            grid=(1,),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes
        ),
        name=current_kernel_name(causal_kv_groups, causal_fast_blocks, lean),
    )(
        pass_meta,
        q_multi_head,
        current_kv_local,
        kv_cache_local,
        tile_plan,
        block_tables,
        tile_ids,
        group_starts,
    )


def current_kernel_name(causal_kv_groups: int, fast_blocks: bool, lean: bool) -> str:
    """Name of the causal pass's Pallas kernel: groups per causal block,
    unmasked fully visible blocks and lean show as the suffixes ``_g{N}``
    (N > 1), ``_fb`` and ``_lean``."""
    return (
        "pcp_streaming_attention_current_state_page_groups_multi_head"
        + (f"_g{causal_kv_groups}" if causal_kv_groups > 1 else "")
        + ("_fb" if fast_blocks else "")
        + ("_lean" if lean else "")
    )


def history_kernel_name(
    kv_pages_per_block: int, lean: bool, dense_l: bool = False
) -> str:
    """Name of the history pass's Pallas kernel: its KV pages per block,
    lean and a lane-dense running sum show as the suffixes ``_kv{N}``
    (N > 1), ``_lean`` and ``_dl``."""
    return (
        "pcp_streaming_attention_history_output_page_groups_multi_head"
        + (f"_kv{kv_pages_per_block}" if kv_pages_per_block > 1 else "")
        + ("_lean" if lean else "")
        + ("_dl" if dense_l else "")
    )


def _pcp_streaming_attention_history_output_page_groups_multi_head_pallas_call(
    q_multi_head,
    kv_cache_local,
    tile_plan,
    block_tables,
    tile_ids,
    group_starts,
    m_state,
    l_state,
    acc_state,
    pass_meta,
    *,
    pcp_size: int,
    q_block_size: int,
    sm_scale: float,
    interleave_size: int,
    kv_layout: KVLayout,
    q_compute_size: int | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    mesh_axis_names: tuple[str, ...] = (AXIS,),
    pcp_axis_name: str = AXIS,
    kv_pages_per_block: int = 1,
    q_unroll: int | None = None,
    q_prescale: float | None = None,
    fp8_k: bool = False,
    fp8_v: bool = False,
    lean: bool = False,
    dense_l: bool = False,
):
    kv_heads = q_multi_head.shape[1]
    q_per_kv = q_multi_head.shape[2]
    head_dim = q_multi_head.shape[-1]
    if kv_pages_per_block < 1:
        raise ValueError(f"kv_pages_per_block must be positive: {kv_pages_per_block}")
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        page_size = kv_cache_local.shape[-1]
        packed_kv_groups = kv_cache_local.shape[2]
        kv_vmem_shape = (
            KV_RING_SLOTS,
            1,
            *kv_cache_local.shape[2:-1],
            kv_pages_per_block * page_size,
        )
    else:
        page_size = kv_cache_local.shape[2]
        packed_kv_groups = kv_cache_local.shape[3]
        kv_packing = kv_cache_local.shape[4]
        kv_vmem_shape = (
            KV_RING_SLOTS,
            kv_pages_per_block,
            page_size,
            packed_kv_groups,
            kv_packing,
            head_dim,
        )
    num_tiles = tile_plan.shape[0]
    max_page_groups = num_tiles * pl.cdiv(block_tables.shape[1], kv_pages_per_block)
    num_lanes = 1
    q_compute_size = _normalize_q_compute_size(q_block_size, q_compute_size)
    pass_meta = jnp.asarray(pass_meta, dtype=jnp.int32)

    state_lm_scratch_shape = (
        kv_heads,
        q_block_size,
        q_per_kv,
        ONLINE_STATE_PADDED_LANES,
    )
    if dense_l and (
        q_block_size % DENSE_STATE_ROWS
        or q_compute_size % DENSE_STATE_ROWS
        or head_dim < ONLINE_STATE_PADDED_LANES
    ):
        raise ValueError(
            "A lane-dense history state needs Q tiles and steps of whole "
            f"{DENSE_STATE_ROWS}-row slabs and head_dim >= "
            f"{ONLINE_STATE_PADDED_LANES}: {q_block_size=} {q_compute_size=} "
            f"{head_dim=}."
        )
    state_l_scratch_shape = (
        (kv_heads, q_block_size // DENSE_STATE_ROWS, q_per_kv, DENSE_STATE_ROWS)
        if dense_l
        else state_lm_scratch_shape
    )
    state_acc_scratch_shape = (kv_heads, q_block_size, q_per_kv, head_dim)
    return pl.pallas_call(
        functools.partial(
            _pcp_streaming_attention_history_output_page_groups_multi_head_kernel,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            num_lanes=num_lanes,
            q_compute_size=q_compute_size,
            num_tiles=num_tiles,
            max_page_groups=max_page_groups,
            sm_scale=sm_scale,
            packed_kv_groups=packed_kv_groups,
            page_size=page_size,
            kv_layout=kv_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            kv_pages_per_block=kv_pages_per_block,
            q_unroll=q_unroll,
            q_prescale=q_prescale,
            fp8_k=fp8_k,
            fp8_v=fp8_v,
            lean=lean,
            dense_l=dense_l,
        ),
        out_shape=jax.ShapeDtypeStruct(q_multi_head.shape, q_multi_head.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((num_lanes, pcp_size - 1)),
                pltpu.SemaphoreType.DMA((num_lanes, pcp_size - 1)),
                pltpu.SemaphoreType.REGULAR((num_lanes, pcp_size - 1)),
                pltpu.SemaphoreType.REGULAR((num_lanes,)),
                pltpu.VMEM(tile_plan.shape[1:], tile_plan.dtype),
                pltpu.VMEM(block_tables.shape[1:], block_tables.dtype),
                pltpu.VMEM(tile_ids.shape, tile_ids.dtype),
                pltpu.VMEM(group_starts.shape, group_starts.dtype),
                pltpu.VMEM(
                    (pcp_size, num_lanes, RuntimeScheduleField.PACKED_NUM_FIELDS),
                    tile_plan.dtype,
                ),
                pltpu.VMEM(
                    (q_block_size, kv_heads, q_per_kv, head_dim), q_multi_head.dtype
                ),
                pltpu.VMEM(kv_vmem_shape, kv_cache_local.dtype),
                pltpu.VMEM(state_lm_scratch_shape, jnp.float32),
                pltpu.VMEM(state_l_scratch_shape, jnp.float32),
                pltpu.VMEM(state_acc_scratch_shape, jnp.float32),
            ),
            grid=(1,),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes
        ),
        input_output_aliases={1: 0},
        name=history_kernel_name(kv_pages_per_block, lean, dense_l),
    )(
        pass_meta,
        q_multi_head,
        kv_cache_local,
        tile_plan,
        block_tables,
        tile_ids,
        group_starts,
        m_state,
        l_state,
        acc_state,
    )


def _pcp_streaming_attention_zero_history_output_multi_head_pallas_call(
    o_multi_head,
    tile_plan,
    tile_ids,
    group_starts,
    m_state,
    l_state,
    acc_state,
    pass_meta,
    *,
    q_block_size: int,
    pcp_axis_name: str = AXIS,
):
    kv_heads = o_multi_head.shape[1]
    q_per_kv = o_multi_head.shape[2]
    head_dim = o_multi_head.shape[-1]
    num_tiles = tile_plan.shape[0]
    pass_meta = jnp.asarray(pass_meta, dtype=jnp.int32)

    state_lm_scratch_shape = (
        kv_heads,
        q_block_size,
        q_per_kv,
        ONLINE_STATE_PADDED_LANES,
    )
    state_acc_scratch_shape = (kv_heads, q_block_size, q_per_kv, head_dim)
    return pl.pallas_call(
        functools.partial(
            _pcp_streaming_attention_zero_history_output_multi_head_kernel,
            num_tiles=num_tiles,
            pcp_axis_name=pcp_axis_name,
        ),
        out_shape=jax.ShapeDtypeStruct(o_multi_head.shape, o_multi_head.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM(tile_plan.shape[1:], tile_plan.dtype),
                pltpu.VMEM(tile_ids.shape, tile_ids.dtype),
                pltpu.VMEM(group_starts.shape, group_starts.dtype),
                pltpu.VMEM(
                    (q_block_size, kv_heads, q_per_kv, head_dim), o_multi_head.dtype
                ),
                pltpu.VMEM(state_lm_scratch_shape, jnp.float32),
                pltpu.VMEM(state_lm_scratch_shape, jnp.float32),
                pltpu.VMEM(state_acc_scratch_shape, jnp.float32),
            ),
            grid=(1,),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        ),
        input_output_aliases={1: 0},
        name="pcp_streaming_attention_zero_history_output_multi_head",
    )(
        pass_meta,
        o_multi_head,
        tile_plan,
        tile_ids,
        group_starts,
        m_state,
        l_state,
        acc_state,
    )


# "auto" folds this many history KV pages into each update when they fit VMEM
# with the whole Q tile as one compute step, else one page. On v7, at 122,880
# cached and 8,192 new tokens per request, two pages over the whole Q tile were
# the fastest block for PCP16xTP2 (512-row Q tile) and PP4xPCP8 (256-row Q
# tile) ranks, where larger blocks fit only with smaller steps. Larger blocks
# take an explicit page count.
PCP_HISTORY_AUTO_KV_PAGES = 2
# "auto" takes more than one page only within the measured range: TPU v7x, and
# blocks of at most this many tokens from a SEQ_ALONG_LANE cache (128-token
# pages on v7).
PCP_HISTORY_AUTO_MAX_BLOCK_TOKENS = 256
# Register-allocator spill slots of the Q steps unrolled together, in bytes
# per score and KV head with the block's tokens rounded up to a power of two.
# v7 compile reports: about 3 for steps of up to 256 rows (and two-page
# blocks over 512 rows), 4-5.1 for 512-row steps over three or more pages.
_HISTORY_SPILL_BYTES_PER_SCORE = 3.0
_HISTORY_VMEM_MARGIN_BYTES = 1 << 20


class HistoryKvBlock(NamedTuple):
    """History-pass block: KV pages per update, Q rows per step, unroll."""

    kv_pages: int
    q_compute_size: int
    q_unroll: int


def _is_power_of_two(x: float) -> bool:
    return x > 0 and math.frexp(x)[0] == 0.5


def history_auto_kv_pages(
    kv_layout: KVLayout, page_size: int, chip_version: pltpu.ChipVersion
) -> int:
    """KV pages per block "auto" may take for this cache and chip: two within
    the measured range (TPU v7x, PCP_HISTORY_AUTO_MAX_BLOCK_TOKENS,
    SEQ_ALONG_LANE), else one."""
    if (
        chip_version == pltpu.ChipVersion.TPU_7X
        and kv_layout == KVLayout.SEQ_ALONG_LANE
        and PCP_HISTORY_AUTO_KV_PAGES * page_size <= PCP_HISTORY_AUTO_MAX_BLOCK_TOKENS
    ):
        return PCP_HISTORY_AUTO_KV_PAGES
    return 1


def history_kv_block_vmem_bytes(
    *,
    kv_pages: int,
    unrolled_q_rows: int,
    q_block_size: int,
    kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    page_size: int,
    kv_page_bytes: int,
    q_itemsize: int,
    dense_l: bool = False,
) -> int:
    """Estimated VMEM of the history pass: scratch plus score spills.

    unrolled_q_rows is the Q rows of the steps unrolled together (q_unroll x
    q_compute_size); their score tiles spill to VMEM at the same time.
    dense_l: the running sum is lane-dense (one f32 per row and head).
    """
    q_tile = q_block_size * kv_heads * q_per_kv * head_dim * q_itemsize
    l_lanes = 1 if dense_l else ONLINE_STATE_PADDED_LANES
    state = (
        kv_heads
        * q_block_size
        * q_per_kv
        * (ONLINE_STATE_PADDED_LANES + l_lanes + head_dim)
        * 4
    )
    kv_slots = KV_RING_SLOTS * kv_pages * kv_page_bytes
    block_tokens = 1 << (kv_pages * page_size - 1).bit_length()
    scores = unrolled_q_rows * q_per_kv * block_tokens * kv_heads
    spills = int(scores * _HISTORY_SPILL_BYTES_PER_SCORE)
    return q_tile + state + kv_slots + spills


def select_history_kv_block(
    *,
    kv_pages: int | str,
    q_compute_size: int | None,
    q_unroll: int | None,
    q_block_size: int,
    kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    page_size: int,
    kv_page_bytes: int,
    q_itemsize: int,
    vmem_capacity_bytes: int,
    one_page_q_compute_size: int | None = None,
    auto_kv_pages: int = PCP_HISTORY_AUTO_KV_PAGES,
    dense_l: bool = False,
) -> HistoryKvBlock:
    """Pick the history-pass block.

    kv_pages is a positive int or "auto": auto_kv_pages pages (see
    history_auto_kv_pages) if they fit the VMEM estimate, else one page.
    "auto" keeps a given q_compute_size / q_unroll (Q rows per step, steps
    unrolled together); without them its steps are the whole Q tile. A
    one-page block keeps q_compute_size (default one_page_q_compute_size, then
    the Q tile) and unrolls every step, as before. A larger block without
    q_compute_size / q_unroll takes the most Q rows per step that fit the
    budget, one step per loop iteration.
    """
    budget = vmem_capacity_bytes - _HISTORY_VMEM_MARGIN_BYTES

    def _fits(pages, rows):
        return (
            history_kv_block_vmem_bytes(
                kv_pages=pages,
                unrolled_q_rows=rows,
                q_block_size=q_block_size,
                kv_heads=kv_heads,
                q_per_kv=q_per_kv,
                head_dim=head_dim,
                page_size=page_size,
                kv_page_bytes=kv_page_bytes,
                q_itemsize=q_itemsize,
                dense_l=dense_l,
            )
            <= budget
        )

    def _one_page():
        rows = q_compute_size or one_page_q_compute_size or q_block_size
        return HistoryKvBlock(1, rows, q_unroll or q_block_size // rows)

    if kv_pages == "auto":
        step = q_compute_size or q_block_size // (q_unroll or 1)
        unroll = q_unroll or q_block_size // step
        if auto_kv_pages > 1 and _fits(auto_kv_pages, step * unroll):
            return HistoryKvBlock(auto_kv_pages, step, unroll)
        return _one_page()
    pages = int(kv_pages)
    if pages < 1:
        raise ValueError(f"PCP history KV pages must be positive, got {kv_pages}.")
    if pages == 1:
        return _one_page()
    if q_compute_size is not None and q_unroll is not None:
        return HistoryKvBlock(pages, q_compute_size, q_unroll)
    step = q_compute_size
    rows = q_block_size
    while rows > TPU_HBM_ROW_TILE and (
        not _fits(pages, rows) or (step is not None and rows % step)
    ):
        rows //= 2
    if step is None:
        step = q_unroll and rows // q_unroll or rows
    return HistoryKvBlock(pages, step, max(rows // step, 1))


def pcp_streaming_attention_page_groups_packed_local_from_metadata(
    q_local,
    current_kv_local,
    kv_cache_local,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    writeback_segment_descriptors,
    writeback_num_segments,
    *,
    pcp_size: int,
    interleave_size: int,
    q_block_size: int = PCP_STREAMING_RPA_LOCAL_COMPILE_TOKEN_MULTIPLE,
    sm_scale: float,
    q_compute_size: int | None = None,
    num_lanes: int = 1,
    k_scale: float | None = None,
    v_scale: float | None = None,
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
    mesh_axis_names: tuple[str, ...] = (AXIS,),
    pcp_axis_name: str = AXIS,
    history_kv_pages: int | str = 1,
    history_q_compute_size: int | None = None,
    history_q_unroll: int | None = None,
    lean: bool = False,
    causal_kv_groups: int = 1,
    causal_fast_blocks: bool = False,
    dense_state: bool = False,
):
    """Generate the narrow metadata schedule and run split PCP RPA.

    The current causal pass consumes freshly packed local KV directly and
    captures passing rows on their request-absolute cache owner. The captured
    KV is written to the local cache immediately after the current pass, ending
    the capture buffer lifetime before the history/output pass.
    The history no-causal pass reads only tokens before the current request
    chunk, so it is unaffected by the newly written current rows.

    Args:
        q_local: [local_tokens, kv_heads, q_per_kv, head_dim] compact Q rows
            for the current PCP rank.
        current_kv_local: Freshly computed packed KV rows. Legacy layout is
            [local_tokens, packed_kv_heads_x2, kv_packing, head_dim];
            SEQ_ALONG_LANE is
            [2 * kv_heads, head_dim / kv_packing, kv_packing, local_tokens].
        kv_cache_local: Local packed KV-cache shard. Legacy layout is
            [pages, page_size, packed_kv_heads_x2, kv_packing, head_dim];
            SEQ_ALONG_LANE is
            [pages, 2 * kv_heads, head_dim / kv_packing, kv_packing,
            page_size].
        kv_lens: [max_num_seqs]. Total KV length for each request, including
            the query tokens in the current prefill chunk.
        page_indices: Flattened or 2D vLLM block table. Entries are reduced
            modulo the local KV-cache block count before local page loads.
        cu_q_lens: [max_num_seqs + 1]. Cumulative query-token offsets for the
            current batch.
        distribution: [3] vLLM request distribution metadata. The third entry
            is the number of active requests considered by the schedule.
        writeback_segment_descriptors: [3, max_segments] dense-source to
            flat-cache copy descriptors for this cache rank.
        writeback_num_segments: Number of active writeback descriptors.
        pcp_size: Number of ranks in the PCP ring.
        interleave_size: Number of consecutive global tokens assigned to one
            rank before rotating to the next PCP rank. Must divide the KV page
            size.
        q_block_size: Static local Q tile size used by the Pallas kernel.
        q_compute_size: Static Q rows consumed per multi-head softmax compute
            step. Defaults to `q_block_size`.
        sm_scale: Softmax scale applied to QK scores.
        num_lanes: Number of independent schedule lanes. The metadata path
            currently supports one lane.
        k_scale: Optional dequantization scale for K.
        v_scale: Optional dequantization scale for V.
        mesh_axis_names: Names of the active JAX mesh axes.
        pcp_axis_name: Mesh axis used as the PCP ring axis.
        history_kv_pages: KV pages per source rank folded into each
            online-softmax update of the history pass (one ring round), or
            "auto" to size it from the chip's VMEM (select_history_kv_block).
        history_q_compute_size: Q rows per history compute step.
        history_q_unroll: History compute steps unrolled together; the rest
            of the Q tile runs as a loop over such groups. Unset values follow
            select_history_kv_block.
        lean: Drop per-page vector work that does not change results:
            multiply each Q tile by a power-of-two sm_scale once instead of
            every K page (history) or score tile (current pass); feed an FP8
            SEQ_ALONG_LANE cache with unit scales to the history matmuls
            without dequantizing; skip the history pass's unused per-round
            schedule staging; and in the current pass mask only scores and V.
        causal_kv_groups: consecutive groups of each tile's causal schedule
            (one page-sized block of each source rank's fresh or boundary KV)
            folded into one online-softmax update of the current pass, 1 or
            2. Two need lean and a SEQ_ALONG_LANE cache (else one is used);
            they halve the ring rounds and state updates, and change rounding
            like a two-page history block.
        causal_fast_blocks: in the current pass, update blocks that every Q
            row of the tile fully sees without causal masks, and fully valid
            blocks of a full Q tile with the position mask only.
            Bit-identical.
        dense_state: keep the history pass's running softmax sum lane-dense
            (128 Q rows across the lanes instead of one row replicated over
            128 lanes): the same values and arithmetic, so bit-identical
            outputs for the same history block, with 1/128 of the padded
            sum's VMEM, loads and stores. The freed VMEM admits larger
            history blocks as full Q steps (history_kv_pages=4 at the PP4xPCP8
            stage's 256-row tile); blocks of an even 4+ pages then fold a
            request's last, partial block in half-block updates and pass
            only the valid half of it around the ring. Needs Q tiles and
            history steps of whole 128-row slabs and head_dim >= 128, else
            the padded state is used. 4 pages are meant for long-context
            prefill, large steps over long histories ("auto" stays at 2
            pages): on a PCP8 Qwen3.8 layer with 8192-token requests they
            took the history pass to x0.90 of the 2-page kernel's at 122880
            cached tokens and x0.92-0.96 at 4096-10240, but at small steps
            with short histories they cost more. At 2 requests x 2048 new
            tokens: x1.06 / 1.06 / 1.14 / 1.05 / 1.00 at 1024 / 1920 /
            2048 / 3072 / 6144 cached tokens (up to 25.5 us per call),
            x0.98 only at 4096-5000; the lane-dense sum alone (2 pages) ran
            x0.97-1.005 there.

    Returns:
        A pair of local attention output and updated local KV cache.
    """
    _validate_packed_kv_layout(
        q_local, kv_cache_local, kv_layout=kv_layout, k_scale=k_scale, v_scale=v_scale
    )
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        if (
            current_kv_local.shape[:-1] != kv_cache_local.shape[1:-1]
            or current_kv_local.shape[-1] < q_local.shape[0]
        ):
            raise ValueError(
                "SEQ_ALONG_LANE fresh KV must match the cache head layout and "
                "cover all local Q rows: "
                f"{current_kv_local.shape=} {q_local.shape[0]=} "
                f"cache_head_layout={kv_cache_local.shape[1:-1]}."
            )
        page_size = kv_cache_local.shape[-1]
    else:
        if current_kv_local.shape != (q_local.shape[0], *kv_cache_local.shape[2:]):
            raise ValueError(
                "Fresh packed KV layout must match local Q rows and cache "
                f"tail: {current_kv_local.shape=} {q_local.shape[0]=} "
                f"cache_tail={kv_cache_local.shape[2:]}."
            )
        page_size = kv_cache_local.shape[1]
    q_compute_size = _normalize_q_compute_size(q_block_size, q_compute_size)
    kv_page_bytes = math.prod(kv_cache_local.shape[1:]) * kv_cache_local.dtype.itemsize
    history_block_request = history_kv_pages
    tpu_info = pltpu.get_tpu_info()

    def _history_block(dense_l):
        return select_history_kv_block(
            kv_pages=history_kv_pages,
            q_compute_size=history_q_compute_size,
            q_unroll=history_q_unroll,
            q_block_size=q_block_size,
            kv_heads=q_local.shape[1],
            q_per_kv=q_local.shape[2],
            head_dim=q_local.shape[3],
            page_size=page_size,
            kv_page_bytes=kv_page_bytes,
            q_itemsize=q_local.dtype.itemsize,
            vmem_capacity_bytes=tpu_info.vmem_capacity_bytes,
            one_page_q_compute_size=q_compute_size,
            auto_kv_pages=history_auto_kv_pages(
                kv_layout, page_size, tpu_info.chip_version
            ),
            dense_l=dense_l,
        )

    # A lane-dense sum packs whole 128-row slabs of the Q tile and its steps.
    dense_l = (
        bool(dense_state)
        and q_block_size % DENSE_STATE_ROWS == 0
        and q_local.shape[3] >= ONLINE_STATE_PADDED_LANES
    )
    history_block = _history_block(dense_l)
    if dense_l and (
        _normalize_q_compute_size(q_block_size, history_block.q_compute_size)
        % DENSE_STATE_ROWS
    ):
        dense_l = False
        history_block = _history_block(False)
    history_kv_pages = history_block.kv_pages
    history_q_compute_size = _normalize_q_compute_size(
        q_block_size, history_block.q_compute_size
    )
    history_q_steps = q_block_size // history_q_compute_size
    if history_block.q_unroll < 1 or history_q_steps % history_block.q_unroll:
        raise ValueError(
            "PCP history Q unroll must divide the Q steps per tile: "
            f"{history_block.q_unroll=} {history_q_steps=}."
        )
    q_prescale = sm_scale if lean and _is_power_of_two(sm_scale) else None
    fp8_cache = jnp.issubdtype(kv_cache_local.dtype, jnp.floating) and (
        kv_cache_local.dtype.itemsize == 1
    )
    fp8_operands = lean and fp8_cache and kv_layout == KVLayout.SEQ_ALONG_LANE
    fp8_k = fp8_operands and q_prescale is not None and k_scale in (None, 1.0)
    fp8_v = fp8_operands and v_scale in (None, 1.0)
    causal_kv_groups = int(causal_kv_groups)
    if causal_kv_groups not in (1, 2):
        raise ValueError(
            f"PCP causal KV groups per update must be 1 or 2, got {causal_kv_groups}."
        )
    causal_block_request = causal_kv_groups
    if causal_kv_groups > 1 and not (lean and kv_layout == KVLayout.SEQ_ALONG_LANE):
        causal_kv_groups = 1
    causal_fast_blocks = bool(causal_fast_blocks)
    if causal_block_request != 1 or causal_fast_blocks:
        logger.info_once(
            "PCP streaming attention causal block: %d groups of %d tokens per "
            "update (requested %d), fully visible blocks unmasked %s, kernel %s",
            causal_kv_groups,
            page_size,
            causal_block_request,
            "on" if causal_fast_blocks else "off",
            current_kernel_name(causal_kv_groups, causal_fast_blocks, lean),
        )
    if dense_state:
        logger.info_once(
            "PCP streaming attention history state: lane-dense running sum %s "
            "(requested on)",
            "on"
            if dense_l
            else "off (Q tile or steps not whole 128-row slabs, or head_dim < 128)",
        )
    # Once per block this process traces: what the history pass runs with.
    logger.info_once(
        "PCP streaming attention history block: %d KV pages of %d tokens "
        "(requested %s), %d-row Q steps x %d unrolled of a %d-row Q tile, "
        "lean %s, Q prescale %s, FP8 K/V operands %s/%s, kernel %s",
        history_kv_pages,
        page_size,
        history_block_request,
        history_q_compute_size,
        history_block.q_unroll,
        q_block_size,
        "on" if lean else "off",
        "on" if q_prescale is not None else "off",
        "on" if fp8_k else "off",
        "on" if fp8_v else "off",
        history_kernel_name(history_kv_pages, lean, dense_l),
    )
    (
        tile_plan,
        block_tables,
        current_tile_ids,
        current_group_starts,
        current_meta,
        history_tile_ids,
        history_group_starts,
        history_meta,
    ) = build_pcp_streaming_schedule_inputs_from_metadata_jax(
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        global_bucket_tokens=q_local.shape[0] * pcp_size,
        local_kv_cache_num_blocks=kv_cache_local.shape[0],
        page_size=page_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
        q_block_size=q_block_size,
        num_lanes=num_lanes,
        history_pages_per_group=history_kv_pages,
        current_groups_per_block=causal_kv_groups,
    )

    m_state, l_state, acc_state, captured_kv_local = (
        _pcp_streaming_attention_current_state_page_groups_multi_head_pallas_call(
            q_local,
            current_kv_local,
            kv_cache_local[None, ...],
            tile_plan,
            block_tables,
            current_tile_ids,
            current_group_starts,
            current_meta,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            q_block_size=q_block_size,
            q_compute_size=q_compute_size,
            sm_scale=sm_scale,
            kv_layout=kv_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            q_prescale=q_prescale,
            lean=lean,
            causal_kv_groups=causal_kv_groups,
            causal_fast_blocks=causal_fast_blocks,
        )
    )
    kv_cache_local = write_captured_kv_to_local_cache(
        kv_cache_local,
        captured_kv_local,
        writeback_segment_descriptors,
        writeback_num_segments,
        kv_layout=kv_layout,
    )
    history_output = (
        _pcp_streaming_attention_history_output_page_groups_multi_head_pallas_call(
            q_local,
            kv_cache_local[None, ...],
            tile_plan,
            block_tables,
            history_tile_ids,
            history_group_starts,
            m_state,
            l_state,
            acc_state,
            history_meta,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            q_block_size=q_block_size,
            q_compute_size=history_q_compute_size,
            sm_scale=sm_scale,
            kv_layout=kv_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            mesh_axis_names=mesh_axis_names,
            pcp_axis_name=pcp_axis_name,
            kv_pages_per_block=history_kv_pages,
            q_unroll=history_block.q_unroll,
            q_prescale=q_prescale,
            fp8_k=fp8_k,
            fp8_v=fp8_v,
            lean=lean,
            dense_l=dense_l,
        )
    )
    output = _pcp_streaming_attention_zero_history_output_multi_head_pallas_call(
        history_output,
        tile_plan,
        current_tile_ids,
        current_group_starts,
        m_state,
        l_state,
        acc_state,
        current_meta,
        q_block_size=q_block_size,
        pcp_axis_name=pcp_axis_name,
    )
    return output, kv_cache_local
