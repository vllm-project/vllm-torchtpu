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
"""Experimental destination-major SparseCore gather-reduce.

The v2 kernel streams valid routes and scatters FP32 partial rows.  This
prototype instead assigns each core a contiguous block of destination tokens.
Valid routes are compacted across each block, gathered exactly once, scattered
into FP32 VMEM with SparseCore vector scatter-add, and emitted as full 16-row
BF16 tiles.
"""

import functools
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

_TOKEN_SUBCHUNK = 16
_NUM_TOKEN_SUBCHUNKS = 4
_TOKEN_BLOCK = _TOKEN_SUBCHUNK * _NUM_TOKEN_SUBCHUNKS
_ROUTE_INDEX_BITS = 20
_ROUTE_INDEX_MASK = (1 << _ROUTE_INDEX_BITS) - 1


def _ergo_rgr_v3_pipe_enabled() -> bool:
    """Opt-in (default OFF) cross-block pipelined SparseCore RGR V3 path.

    Eliminates all three structural SparseCore pipeline bubbles in stock V3:
      1. Cross-block double-buffered indirect gather (prefetches block ``b+1``
         chunk 0 ``x`` + ``source_scales`` BEFORE packing block ``b`` and
         zeroing ``accum``, eliminating 100x cold ``emit_pipeline(grid=2..3)``
         restarts).
      2. Cross-block ping-pong output store DMAs (carries ``out_tile[0..1]``
         HBM pushes across block boundaries so block ``b``'s tail stores
         overlap 100% with ``zero_column`` and block ``b+1`` chunk-0 compute;
         drains once in epilogue).
      3. Hoisted scalar per-lane metadata + contiguous ``plsc.addupdate``
         (``tpu.store {add = true}``, zero ``tpu.vector_store_idx``) with
         complete tail-lane skipping.
    """
    return os.environ.get("ERGO_RGR_V3_PIPE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _pipe_vmem_bytes(col_size: int, topk: int, has_scales: bool) -> int:
    """Exact SC VMEM scratch bytes for cross-block pipelined RGR V3."""
    mbs = topk * _TOKEN_BLOCK
    return (
        _TOKEN_BLOCK * col_size * 4
        + 2 * (_TOKEN_SUBCHUNK // 2) * col_size * 4
        + 2 * _TOKEN_SUBCHUNK * col_size * 4
        + 2 * mbs * 8
        + 2 * _TOKEN_SUBCHUNK * 8
        + (2 * _TOKEN_SUBCHUNK * 8 if has_scales else 0)
    )


def _align_to(value: int, alignment: int) -> int:
    return pl.cdiv(value, alignment) * alignment


def _fallback_implementation(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
    source_scales: jax.Array | None = None,
    *,
    col_offset: int = 0,
    col_width: int | None = None,
) -> jax.Array:
    if col_width is not None or col_offset != 0:
        end = x.shape[-1] if col_width is None else col_offset + col_width
        x = x[:, col_offset:end]
    weights = topk_weights.astype(jnp.float32)
    if source_scales is not None:
        weights = weights * source_scales[indices].astype(jnp.float32)
    out = x[indices] * weights[:, None]
    out = jnp.where(valid_rows_mask[:, None], out, 0)
    out = out.reshape(-1, reduce_group_size, out.shape[-1])
    return jnp.sum(out, axis=1).astype(x.dtype)


def _fallback_from_precomputed_routes(
    x: jax.Array,
    route_metadata: jax.Array,
    route_weights: jax.Array,
    route_counts: jax.Array,
    reduce_group_size: int,
    num_tokens: int,
    source_scales: jax.Array | None = None,
    *,
    col_offset: int = 0,
    col_width: int | None = None,
) -> jax.Array:
    """Reference CPU/fallback combine directly from compacted v3 route metadata."""
    if col_width is not None or col_offset != 0:
        end = x.shape[-1] if col_width is None else col_offset + col_width
        x = x[:, col_offset:end]
    num_blocks = route_counts.shape[0] // _TOKEN_SUBCHUNK
    block_size = _TOKEN_BLOCK * reduce_group_size
    rm = route_metadata.reshape(num_blocks, block_size)
    rw = route_weights.astype(jnp.float32).reshape(num_blocks, block_size)
    rc = route_counts.reshape(num_blocks, _TOKEN_SUBCHUNK)[:, 0]
    slot = jnp.arange(block_size, dtype=jnp.int32)[None, :]
    valid = slot < rc[:, None]
    src_idx = jnp.bitwise_and(rm, _ROUTE_INDEX_MASK)
    dst_in_blk = jnp.bitwise_right_shift(rm, _ROUTE_INDEX_BITS)
    dst_tok = (
        jnp.arange(num_blocks, dtype=jnp.int32)[:, None] * _TOKEN_BLOCK + dst_in_blk
    )
    w = jnp.where(valid, rw, jnp.float32(0.0))
    if source_scales is not None:
        w = w * source_scales[src_idx].astype(jnp.float32)
    vals = jnp.where(
        valid[:, :, None],
        x[src_idx].astype(jnp.float32) * w[:, :, None],
        jnp.float32(0.0),
    )
    padded_tokens = num_blocks * _TOKEN_BLOCK
    out = jnp.zeros((padded_tokens, x.shape[-1]), dtype=jnp.float32)
    out = out.at[dst_tok.reshape(-1)].add(vals.reshape(-1, x.shape[-1]))
    return out[:num_tokens].astype(x.dtype)


def _calculate_num_column_partitions(
    hidden_size: int, num_cores: int, num_lanes: int
) -> int:
    preferred_num_stages = 4
    num_column_partitions = 1
    while (
        num_cores % (num_column_partitions * 2) == 0
        and hidden_size % (num_lanes * num_column_partitions * 2) == 0
        and hidden_size // (num_column_partitions * 2 * num_lanes)
        >= preferred_num_stages
    ):
        num_column_partitions *= 2
    # Destination-major accumulation keeps a dense FP32 token block in VMEM.
    # For columns up to 1024, using one fewer column partition amortizes the
    # per-block metadata, clear, and output-DMA overhead while still leaving
    # enough room for the double-buffered indirect gather.  Wider columns stay
    # with the conservative partitioning selected above.
    if num_column_partitions >= 2 and hidden_size <= 1024 * (
        num_column_partitions // 2
    ):
        num_column_partitions //= 2
    return num_column_partitions


def partition_counts(hidden_size: int, tpu_info) -> tuple[int, int]:
    """Column and row partition counts of the SparseCore subcores for a width."""
    sc_info = tpu_info.sparse_core
    num_cores = sc_info.num_cores * sc_info.num_subcores
    num_column_partitions = _calculate_num_column_partitions(
        hidden_size, num_cores, tpu_info.num_lanes
    )
    return num_column_partitions, num_cores // num_column_partitions


def token_block_alignment(hidden_size: int, tpu_info) -> int:
    """Destination-token granularity: one 64-token block per row partition."""
    return partition_counts(hidden_size, tpu_info)[1] * _TOKEN_BLOCK


def _main_kernel_impl(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    source_scales_hbm_ref: jax.Ref | None,
    core_axis_name: str,
    subcore_axis_name: str,
    num_row_partitions: int,
    num_column_partitions: int,
    blocks_per_row_partition: int,
    topk: int,
    col_block_offset: int = 0,
):
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    assert num_simd_lanes == _TOKEN_SUBCHUNK

    core_id = jax.lax.axis_index((core_axis_name, subcore_axis_name))
    row_partition_id = core_id // num_column_partitions
    col_partition_id = core_id % num_column_partitions
    col_size = accum_vmem_ref.shape[-1]
    col_start = col_partition_id * col_size
    metadata_block_size = topk * _TOKEN_BLOCK
    x_32b_hbm_ref = x_hbm_ref.bitcast(jnp.int32)
    out_32b_hbm_ref = out_hbm_ref.bitcast(jnp.uint32)

    def metadata_block_index(block_id):
        return (row_partition_id * blocks_per_row_partition + block_id,)

    @functools.partial(
        pltpu.emit_pipeline,
        grid=(blocks_per_row_partition,),
        in_specs=(
            pl.BlockSpec((metadata_block_size,), metadata_block_index),
            pl.BlockSpec((metadata_block_size,), metadata_block_index),
            pl.BlockSpec((_TOKEN_SUBCHUNK,), metadata_block_index),
        ),
        out_specs=(),
    )
    def token_block_pipeline(
        route_metadata_ref, route_weights_ref, route_counts_ref, output_sem_ref
    ):
        block_id = pl.program_id(0)
        global_block_id = row_partition_id * blocks_per_row_partition + block_id
        valid_route_count = route_counts_ref[...][0]
        fixed_two_routes = valid_route_count == 2 * _TOKEN_BLOCK
        num_route_chunks = pl.cdiv(valid_route_count, _TOKEN_SUBCHUNK)

        # Scatter-add below reads the previous accumulator value, so initialize
        # the complete dense destination block first.  This also supplies zeros
        # for tokens with no local route.
        def zero_column(col_offset):
            col_slice = pl.ds(col_offset, _TOKEN_SUBCHUNK)
            zero = jnp.zeros((_TOKEN_SUBCHUNK,), jnp.float32)
            for token_row in range(_TOKEN_BLOCK):
                accum_vmem_ref[token_row, col_slice] = zero

        plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(zero_column)

        def route_indices_slice(route_chunk):
            start = route_chunk * _TOKEN_SUBCHUNK
            metadata = route_metadata_ref[pl.ds(start, _TOKEN_SUBCHUNK)]
            return jnp.bitwise_and(metadata, _ROUTE_INDEX_MASK)

        x_gather_spec = pl.BlockSpec(
            (pl.Indirect(_TOKEN_SUBCHUNK), col_size),
            lambda route_chunk: (
                jnp.bitwise_right_shift(
                    route_indices_slice(route_chunk),
                    1,
                ),
                col_block_offset + col_partition_id,
            ),
        )
        if source_scales_hbm_ref is not None:
            route_in_specs = (
                x_gather_spec,
                pl.BlockSpec(
                    (pl.Indirect(_TOKEN_SUBCHUNK),),
                    lambda route_chunk: (route_indices_slice(route_chunk),),
                ),
            )
        else:
            route_in_specs = x_gather_spec

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(num_route_chunks,),
            in_specs=route_in_specs,
            out_specs=(),
        )
        def route_pipeline(*gather_refs):
            if source_scales_hbm_ref is not None:
                gather_ref, scale_gather_ref = gather_refs
            else:
                (gather_ref,) = gather_refs
                scale_gather_ref = None
            route_chunk = pl.program_id(0)
            metadata_start = route_chunk * _TOKEN_SUBCHUNK
            metadata_slice = pl.ds(metadata_start, _TOKEN_SUBCHUNK)
            route_metadata = route_metadata_ref[metadata_slice]
            source_indices = jnp.bitwise_and(route_metadata, _ROUTE_INDEX_MASK)
            route_destinations = jnp.bitwise_right_shift(
                route_metadata, _ROUTE_INDEX_BITS
            )
            route_weights = route_weights_ref[metadata_slice]
            if scale_gather_ref is not None:
                route_weights = route_weights * scale_gather_ref[...]

            def fixed_two_route_column_loop(col_offset):
                col_slice = pl.ds(col_offset, _TOKEN_SUBCHUNK)
                feature_indices = col_offset + jnp.arange(
                    _TOKEN_SUBCHUNK, dtype=jnp.int32
                )
                route_batch_size = 16
                for route_batch_start in range(0, _TOKEN_SUBCHUNK, route_batch_size):
                    weighted_values = []
                    for route_lane in range(
                        route_batch_start, route_batch_start + route_batch_size
                    ):
                        value_i32 = gather_ref[route_lane, col_slice]
                        shift = jnp.where(
                            jnp.bitwise_and(source_indices[route_lane], 1) == 0,
                            16,
                            0,
                        )
                        shifted = jnp.bitwise_and(
                            jnp.left_shift(value_i32, shift),
                            jnp.int32(-65536),
                        )
                        value_f32 = plsc.bitcast(shifted, jnp.float32)
                        value_f32 *= route_weights[route_lane]
                        weighted_values.append(value_f32)

                    for pair_start in range(0, route_batch_size, 2):
                        route_lane = route_batch_start + pair_start
                        destination_indices = jnp.full_like(
                            feature_indices, route_destinations[route_lane]
                        )
                        plsc.addupdate_scatter(
                            accum_vmem_ref,
                            (destination_indices, feature_indices),
                            weighted_values[pair_start]
                            + weighted_values[pair_start + 1],
                        )

            def generic_column_loop(col_offset):
                col_slice = pl.ds(col_offset, _TOKEN_SUBCHUNK)
                feature_indices = col_offset + jnp.arange(
                    _TOKEN_SUBCHUNK, dtype=jnp.int32
                )
                route_batch_size = 4
                for route_batch_start in range(0, _TOKEN_SUBCHUNK, route_batch_size):
                    weighted_values = []
                    for route_lane in range(
                        route_batch_start, route_batch_start + route_batch_size
                    ):
                        value_i32 = gather_ref[route_lane, col_slice]
                        shift = jnp.where(
                            jnp.bitwise_and(source_indices[route_lane], 1) == 0,
                            16,
                            0,
                        )
                        shifted = jnp.bitwise_and(
                            jnp.left_shift(value_i32, shift),
                            jnp.int32(-65536),
                        )
                        value_f32 = plsc.bitcast(shifted, jnp.float32)
                        value_f32 *= route_weights[route_lane]
                        weighted_values.append(value_f32)

                    for route_batch_lane in range(route_batch_size):
                        route_lane = route_batch_start + route_batch_lane
                        destination_indices = jnp.full_like(
                            feature_indices, route_destinations[route_lane]
                        )
                        route_valid = metadata_start + route_lane < valid_route_count
                        scatter_mask = jnp.broadcast_to(route_valid, (_TOKEN_SUBCHUNK,))
                        plsc.addupdate_scatter(
                            accum_vmem_ref,
                            (destination_indices, feature_indices),
                            weighted_values[route_batch_lane],
                            mask=scatter_mask,
                        )

            @pl.when(fixed_two_routes)
            def run_fixed_two_route_path():
                plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(
                    fixed_two_route_column_loop
                )

            @pl.when(jnp.logical_not(fixed_two_routes))
            def run_generic_path():
                plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(
                    generic_column_loop
                )

        @pl.when(num_route_chunks > 0)
        def _run_route_pipeline():
            if source_scales_hbm_ref is not None:
                route_pipeline(x_32b_hbm_ref, source_scales_hbm_ref)
            else:
                route_pipeline(x_32b_hbm_ref)

        # Convert pairs of FP32 destination rows to row-packed BF16 and write
        # four complete, tile-aligned 16-row output tiles.
        for token_subchunk_pair in range(_NUM_TOKEN_SUBCHUNKS // 2):
            copies = []
            for output_buffer in range(2):
                token_subchunk = token_subchunk_pair * 2 + output_buffer
                accum_row_start = token_subchunk * _TOKEN_SUBCHUNK

                def cast_column(col_offset):
                    col_slice = pl.ds(col_offset, _TOKEN_SUBCHUNK)
                    for token_lane in range(0, _TOKEN_SUBCHUNK, 2):
                        accum_row = accum_row_start + token_lane
                        packed_bf16 = plsc.pack(
                            accum_vmem_ref[accum_row, col_slice],
                            accum_vmem_ref[accum_row + 1, col_slice],
                            format=plsc.PackFormat.INTERLEAVED,
                        )
                        out_tile_vmem_ref[output_buffer, token_lane // 2, col_slice] = (
                            plsc.bitcast(packed_bf16, jnp.uint32)
                        )

                plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(cast_column)

                output_row = (
                    global_block_id * _TOKEN_BLOCK + token_subchunk * _TOKEN_SUBCHUNK
                )
                output_row_packed = pl.multiple_of(
                    output_row // 2, _TOKEN_SUBCHUNK // 2
                )
                copy = pltpu.make_async_copy(
                    out_tile_vmem_ref.at[output_buffer],
                    out_32b_hbm_ref.at[
                        pl.ds(output_row_packed, _TOKEN_SUBCHUNK // 2),
                        pl.ds(col_start, col_size),
                    ],
                    output_sem_ref.at[output_buffer],
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()

    token_block_pipeline(
        route_metadata_hbm_ref,
        route_weights_hbm_ref,
        route_counts_hbm_ref,
        scratches=(sem_ref,),
    )


def _main_kernel(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    **kwargs,
):
    _main_kernel_impl(
        x_hbm_ref,
        route_metadata_hbm_ref,
        route_weights_hbm_ref,
        route_counts_hbm_ref,
        out_hbm_ref,
        accum_vmem_ref,
        out_tile_vmem_ref,
        sem_ref,
        source_scales_hbm_ref=None,
        **kwargs,
    )


def _main_kernel_scaled(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    source_scales_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    **kwargs,
):
    _main_kernel_impl(
        x_hbm_ref,
        route_metadata_hbm_ref,
        route_weights_hbm_ref,
        route_counts_hbm_ref,
        out_hbm_ref,
        accum_vmem_ref,
        out_tile_vmem_ref,
        sem_ref,
        source_scales_hbm_ref=source_scales_hbm_ref,
        **kwargs,
    )


def _main_kernel_pipe_impl(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    gather_vmem_ref: jax.Ref,
    meta_vmem_ref: jax.Ref,
    wt_vmem_ref: jax.Ref,
    cnt_vmem_ref: jax.Ref,
    idx_x_vmem_ref: jax.Ref,
    out_sem_ref: jax.Ref,
    gather_sem_ref: jax.Ref,
    meta_sem_ref: jax.Ref,
    *,
    source_scales_hbm_ref: jax.Ref | None,
    scale_vmem_ref: jax.Ref | None,
    idx_s_vmem_ref: jax.Ref | None,
    core_axis_name: str,
    subcore_axis_name: str,
    num_row_partitions: int,
    num_column_partitions: int,
    blocks_per_row_partition: int,
    topk: int,
    col_block_offset: int = 0,
):
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    assert sc_info.num_lanes == _TOKEN_SUBCHUNK

    core_id = jax.lax.axis_index((core_axis_name, subcore_axis_name))
    row_partition_id = core_id // num_column_partitions
    col_partition_id = core_id % num_column_partitions
    col_size = accum_vmem_ref.shape[-1]
    col_start = col_partition_id * col_size
    x_col_start = (col_block_offset + col_partition_id) * col_size
    metadata_block_size = topk * _TOKEN_BLOCK
    x_32b_hbm_ref = x_hbm_ref.bitcast(jnp.int32)
    out_32b_hbm_ref = out_hbm_ref.bitcast(jnp.uint32)
    base_block = row_partition_id * blocks_per_row_partition
    base_out_row_packed = base_block * (_TOKEN_BLOCK // 2)
    has_scales = source_scales_hbm_ref is not None

    def _zero_accum():
        def zero_col(col_offset):
            col_slice = pl.ds(col_offset, _TOKEN_SUBCHUNK)
            zero = jnp.zeros((_TOKEN_SUBCHUNK,), jnp.float32)
            for token_row in range(_TOKEN_BLOCK):
                accum_vmem_ref[token_row, col_slice] = zero

        plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(zero_col)

    def _meta_copies(b_idx, m_slot):
        gb = base_block + b_idx
        ms = pl.ds(gb * metadata_block_size, metadata_block_size)
        cs = pl.ds(gb * _TOKEN_SUBCHUNK, _TOKEN_SUBCHUNK)
        return (
            pltpu.make_async_copy(
                route_metadata_hbm_ref.at[ms],
                meta_vmem_ref.at[m_slot],
                meta_sem_ref.at[m_slot, 0],
            ),
            pltpu.make_async_copy(
                route_weights_hbm_ref.at[ms],
                wt_vmem_ref.at[m_slot],
                meta_sem_ref.at[m_slot, 1],
            ),
            pltpu.make_async_copy(
                route_counts_hbm_ref.at[cs],
                cnt_vmem_ref.at[m_slot],
                meta_sem_ref.at[m_slot, 2],
            ),
        )

    def _start_meta(b_idx, m_slot):
        for cp in _meta_copies(b_idx, m_slot):
            cp.start()

    def _wait_meta(b_idx, m_slot):
        for cp in _meta_copies(b_idx, m_slot):
            cp.wait()

    def _start_gather(m_slot, chunk_idx, g_slot):
        start = chunk_idx * _TOKEN_SUBCHUNK
        md = meta_vmem_ref[m_slot, pl.ds(start, _TOKEN_SUBCHUNK)]
        src = jnp.bitwise_and(md, jnp.int32(_ROUTE_INDEX_MASK))
        idx_x_vmem_ref[g_slot] = jnp.bitwise_right_shift(src, 1)
        pltpu.make_async_copy(
            x_32b_hbm_ref.at[
                plsc.Indices(idx_x_vmem_ref.at[g_slot]),
                pl.ds(x_col_start, col_size),
            ],
            gather_vmem_ref.at[g_slot],
            gather_sem_ref.at[g_slot, 0],
        ).start()
        if has_scales:
            assert source_scales_hbm_ref is not None
            assert scale_vmem_ref is not None and idx_s_vmem_ref is not None
            idx_s_vmem_ref[g_slot] = src
            pltpu.make_async_copy(
                source_scales_hbm_ref.at[plsc.Indices(idx_s_vmem_ref.at[g_slot])],
                scale_vmem_ref.at[g_slot],
                gather_sem_ref.at[g_slot, 1],
            ).start()

    def _wait_gather(g_slot):
        pltpu.make_async_copy(
            x_32b_hbm_ref.at[
                plsc.Indices(idx_x_vmem_ref.at[g_slot]),
                pl.ds(x_col_start, col_size),
            ],
            gather_vmem_ref.at[g_slot],
            gather_sem_ref.at[g_slot, 0],
        ).wait()
        if has_scales:
            assert source_scales_hbm_ref is not None
            assert scale_vmem_ref is not None and idx_s_vmem_ref is not None
            pltpu.make_async_copy(
                source_scales_hbm_ref.at[plsc.Indices(idx_s_vmem_ref.at[g_slot])],
                scale_vmem_ref.at[g_slot],
                gather_sem_ref.at[g_slot, 1],
            ).wait()

    def _compute_chunk(m_slot, chunk_idx, g_slot, valid_cnt):
        m_start = chunk_idx * _TOKEN_SUBCHUNK
        m_sl = pl.ds(m_start, _TOKEN_SUBCHUNK)
        md = meta_vmem_ref[m_slot, m_sl]
        src = jnp.bitwise_and(md, jnp.int32(_ROUTE_INDEX_MASK))
        dsts = jnp.bitwise_right_shift(md, _ROUTE_INDEX_BITS)
        wts = wt_vmem_ref[m_slot, m_sl]
        if has_scales:
            assert scale_vmem_ref is not None
            wts = wts * scale_vmem_ref[g_slot, ...]
        shifts = jnp.where(
            jnp.bitwise_and(src, 1) == 0, jnp.int32(16), jnp.int32(0)
        )
        dst_s = [dsts[l] for l in range(_TOKEN_SUBCHUNK)]
        sh_s = [shifts[l] for l in range(_TOKEN_SUBCHUNK)]
        wt_s = [wts[l] for l in range(_TOKEN_SUBCHUNK)]
        full_chunk = (m_start + _TOKEN_SUBCHUNK) <= valid_cnt

        def _full_col(col_offset):
            col_sl = pl.ds(col_offset, _TOKEN_SUBCHUNK)
            for rb in range(0, _TOKEN_SUBCHUNK, 4):
                vals = []
                for rl in range(rb, rb + 4):
                    v_i32 = gather_vmem_ref[g_slot, rl, col_sl]
                    sh_v = jnp.bitwise_and(
                        jnp.left_shift(v_i32, sh_s[rl]), jnp.int32(-65536)
                    )
                    vals.append(
                        pltpu.bitcast(sh_v, jnp.float32, dim=-1) * wt_s[rl]
                    )
                for rbl in range(4):
                    rl = rb + rbl
                    plsc.addupdate(
                        accum_vmem_ref.at[dst_s[rl], col_sl], vals[rbl]
                    )

        @pl.when(full_chunk)
        def _do_full():
            plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(_full_col)

        @pl.when(jnp.logical_not(full_chunk))
        def _do_tail():
            for rl in range(_TOKEN_SUBCHUNK):
                is_v = (m_start + rl) < valid_cnt

                @pl.when(is_v)
                def _do_lane(_rl=rl):
                    def _lane_col(col_offset):
                        col_sl = pl.ds(col_offset, _TOKEN_SUBCHUNK)
                        v_i32 = gather_vmem_ref[g_slot, _rl, col_sl]
                        sh_v = jnp.bitwise_and(
                            jnp.left_shift(v_i32, sh_s[_rl]), jnp.int32(-65536)
                        )
                        val = (
                            pltpu.bitcast(sh_v, jnp.float32, dim=-1) * wt_s[_rl]
                        )
                        plsc.addupdate(
                            accum_vmem_ref.at[dst_s[_rl], col_sl], val
                        )

                    plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(
                        _lane_col
                    )

    def _out_copy(k_idx, ob):
        row_packed = pl.multiple_of(
            base_out_row_packed + k_idx * (_TOKEN_SUBCHUNK // 2),
            _TOKEN_SUBCHUNK // 2,
        )
        return pltpu.make_async_copy(
            out_tile_vmem_ref.at[ob],
            out_32b_hbm_ref.at[
                pl.ds(row_packed, _TOKEN_SUBCHUNK // 2),
                pl.ds(col_start, col_size),
            ],
            out_sem_ref.at[ob],
        )

    # Prologue (once per subcore): fetch block 0 metadata, start block 1 metadata
    # + block 0 chunk 0 gather, and overlap _zero_accum() with those HBM DMAs.
    _start_meta(jnp.int32(0), jnp.int32(0))
    _wait_meta(jnp.int32(0), jnp.int32(0))
    if blocks_per_row_partition > 1:
        _start_meta(jnp.int32(1), jnp.int32(1))
    cnt0 = cnt_vmem_ref[0, ...][0]

    @pl.when(cnt0 > 0)
    def _pref0():
        _start_gather(jnp.int32(0), jnp.int32(0), jnp.int32(0))

    _zero_accum()

    def _block_step(b_idx, cur_g_slot):
        m_slot = b_idx & 1
        next_m_slot = m_slot ^ 1
        valid_cnt = cnt_vmem_ref[m_slot, ...][0]
        n_chunks = pl.cdiv(valid_cnt, _TOKEN_SUBCHUNK)

        def _chunk_step(c_idx, g_s):
            next_g_s = g_s ^ 1

            @pl.when(c_idx + 1 < n_chunks)
            def _pref_c():
                _start_gather(m_slot, c_idx + 1, next_g_s)

            _wait_gather(g_s)
            _compute_chunk(m_slot, c_idx, g_s, valid_cnt)
            return next_g_s

        after_g_slot = jax.lax.fori_loop(0, n_chunks, _chunk_step, cur_g_slot)

        # Prefetch next block's chunk-0 gather BEFORE packing & zeroing!
        @pl.when(b_idx + 1 < blocks_per_row_partition)
        def _pref_next_block():
            _wait_meta(b_idx + 1, next_m_slot)

            @pl.when(b_idx + 2 < blocks_per_row_partition)
            def _pref_meta2():
                _start_meta(b_idx + 2, m_slot)

            next_cnt = cnt_vmem_ref[next_m_slot, ...][0]

            @pl.when(next_cnt > 0)
            def _pref_g0():
                _start_gather(next_m_slot, jnp.int32(0), after_g_slot)

        # Pack & async-store 4 subchunks (overlapped with next block's gather).
        for s in range(_NUM_TOKEN_SUBCHUNKS):
            ob = s & 1
            k_idx = b_idx * _NUM_TOKEN_SUBCHUNKS + s

            @pl.when(k_idx >= 2)
            def _wait_prev_out(_k=k_idx, _ob=ob):
                _out_copy(jnp.maximum(_k - 2, jnp.int32(0)), _ob).wait()

            accum_row_start = s * _TOKEN_SUBCHUNK

            def _pack_col(col_offset, _ars=accum_row_start, _ob=ob):
                col_sl = pl.ds(col_offset, _TOKEN_SUBCHUNK)
                for tl in range(0, _TOKEN_SUBCHUNK, 2):
                    packed = plsc.pack(
                        accum_vmem_ref[_ars + tl, col_sl],
                        accum_vmem_ref[_ars + tl + 1, col_sl],
                        format=plsc.PackFormat.INTERLEAVED,
                    )
                    out_tile_vmem_ref[_ob, tl // 2, col_sl] = pltpu.bitcast(
                        packed, jnp.uint32, dim=-1
                    )

            plsc.parallel_loop(0, col_size, step=_TOKEN_SUBCHUNK)(_pack_col)
            _out_copy(k_idx, ob).start()

        # Zero accum for next block (overlapped with tail out DMAs + next gather).
        @pl.when(b_idx + 1 < blocks_per_row_partition)
        def _zero_next():
            _zero_accum()

        return after_g_slot

    jax.lax.fori_loop(0, blocks_per_row_partition, _block_step, jnp.int32(0))

    # Epilogue (once per subcore): drain final two output DMAs.
    total_outs = blocks_per_row_partition * _NUM_TOKEN_SUBCHUNKS
    _out_copy(jnp.int32(total_outs - 2), 0).wait()
    _out_copy(jnp.int32(total_outs - 1), 1).wait()


def _main_kernel_pipe(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    gather_vmem_ref: jax.Ref,
    meta_vmem_ref: jax.Ref,
    wt_vmem_ref: jax.Ref,
    cnt_vmem_ref: jax.Ref,
    idx_x_vmem_ref: jax.Ref,
    out_sem_ref: jax.Ref,
    gather_sem_ref: jax.Ref,
    meta_sem_ref: jax.Ref,
    **kwargs,
):
    _main_kernel_pipe_impl(
        x_hbm_ref,
        route_metadata_hbm_ref,
        route_weights_hbm_ref,
        route_counts_hbm_ref,
        out_hbm_ref,
        accum_vmem_ref,
        out_tile_vmem_ref,
        gather_vmem_ref,
        meta_vmem_ref,
        wt_vmem_ref,
        cnt_vmem_ref,
        idx_x_vmem_ref,
        out_sem_ref,
        gather_sem_ref,
        meta_sem_ref,
        source_scales_hbm_ref=None,
        scale_vmem_ref=None,
        idx_s_vmem_ref=None,
        **kwargs,
    )


def _main_kernel_pipe_scaled(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    source_scales_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    gather_vmem_ref: jax.Ref,
    meta_vmem_ref: jax.Ref,
    wt_vmem_ref: jax.Ref,
    cnt_vmem_ref: jax.Ref,
    idx_x_vmem_ref: jax.Ref,
    out_sem_ref: jax.Ref,
    gather_sem_ref: jax.Ref,
    meta_sem_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    idx_s_vmem_ref: jax.Ref,
    **kwargs,
):
    _main_kernel_pipe_impl(
        x_hbm_ref,
        route_metadata_hbm_ref,
        route_weights_hbm_ref,
        route_counts_hbm_ref,
        out_hbm_ref,
        accum_vmem_ref,
        out_tile_vmem_ref,
        gather_vmem_ref,
        meta_vmem_ref,
        wt_vmem_ref,
        cnt_vmem_ref,
        idx_x_vmem_ref,
        out_sem_ref,
        gather_sem_ref,
        meta_sem_ref,
        source_scales_hbm_ref=source_scales_hbm_ref,
        scale_vmem_ref=scale_vmem_ref,
        idx_s_vmem_ref=idx_s_vmem_ref,
        **kwargs,
    )


def _prepare_route_metadata(
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
    num_row_partitions: int,
) -> tuple[jax.Array, jax.Array, jax.Array, int, int, int]:
    """Compact valid routes per 64-token destination block once across halves."""
    input_size = indices.size
    if input_size % reduce_group_size != 0:
        raise ValueError(f"{input_size=} must be divisible by {reduce_group_size=}")
    num_tokens = input_size // reduce_group_size
    token_alignment = num_row_partitions * _TOKEN_BLOCK
    padded_num_tokens = _align_to(num_tokens, token_alignment)
    token_padding = padded_num_tokens - num_tokens

    indices_2d = indices.reshape(num_tokens, reduce_group_size)
    weights_2d = topk_weights.reshape(num_tokens, reduce_group_size)
    valid_2d = valid_rows_mask.reshape(num_tokens, reduce_group_size)
    if token_padding:
        indices_2d = jnp.pad(indices_2d, ((0, token_padding), (0, 0)))
        weights_2d = jnp.pad(weights_2d, ((0, token_padding), (0, 0)))
        valid_2d = jnp.pad(valid_2d, ((0, token_padding), (0, 0)))

    num_blocks = padded_num_tokens // _TOKEN_BLOCK
    metadata_block_size = _TOKEN_BLOCK * reduce_group_size
    indices_blocks = indices_2d.reshape(num_blocks, metadata_block_size)
    valid_blocks = valid_2d.reshape(num_blocks, metadata_block_size)
    destination_template = jnp.repeat(
        jnp.arange(_TOKEN_BLOCK, dtype=jnp.int32), reduce_group_size
    )
    destination_blocks = jnp.broadcast_to(destination_template, indices_blocks.shape)

    # A stable boolean partition keeps routes for each destination adjacent
    # while placing the exact valid prefix first in every destination block.
    route_order = jnp.argsort(~valid_blocks, axis=1, stable=True)
    compact_valid = jnp.take_along_axis(valid_blocks, route_order, axis=1)
    route_indices = jnp.take_along_axis(indices_blocks, route_order, axis=1)
    route_destinations = jnp.take_along_axis(destination_blocks, route_order, axis=1)
    weights_blocks = weights_2d.reshape(num_blocks, metadata_block_size)
    route_weights = jnp.take_along_axis(weights_blocks, route_order, axis=1)
    route_indices = jnp.where(compact_valid, route_indices, 0).astype(jnp.int32)
    route_destinations = jnp.where(compact_valid, route_destinations, 0).astype(
        jnp.int32
    )
    route_metadata = jnp.bitwise_or(
        route_indices,
        jnp.left_shift(route_destinations, _ROUTE_INDEX_BITS),
    ).reshape(-1)
    route_weights = jnp.where(compact_valid, route_weights, 0).reshape(-1)
    route_weights = route_weights.astype(jnp.float32)
    route_counts = jnp.sum(valid_blocks, axis=1, dtype=jnp.int32)
    if reduce_group_size >= 2:
        paired_destinations = route_destinations[:, : 2 * _TOKEN_BLOCK].reshape(
            num_blocks, _TOKEN_BLOCK, 2
        )
        fixed_two_route_blocks = jnp.logical_and(
            route_counts == 2 * _TOKEN_BLOCK,
            jnp.all(
                paired_destinations[:, :, 0] == paired_destinations[:, :, 1],
                axis=1,
            ),
        )
        # Count 128 selects the adjacent-pair fast path in the SC kernel. If a full
        # two-route block does not actually have adjacent equal destinations,
        # expose one already-zero compacted slot as a harmless sentinel so the block
        # takes the generic path instead.
        needs_zero_weight_sentinel = jnp.logical_and(
            route_counts == 2 * _TOKEN_BLOCK,
            jnp.logical_not(fixed_two_route_blocks),
        )
        route_counts += needs_zero_weight_sentinel.astype(jnp.int32)
    route_counts = jnp.broadcast_to(
        route_counts[:, None], (num_blocks, _TOKEN_SUBCHUNK)
    ).reshape(-1)
    return (
        route_metadata,
        route_weights,
        route_counts,
        num_tokens,
        padded_num_tokens,
        num_blocks,
    )


def _pad_source_scales(
    source_scales: jax.Array, orig_x_rows: int, padded_x_rows: int
) -> jax.Array:
    source_scales_f32 = source_scales.astype(jnp.float32)
    scale_padded_len = max(padded_x_rows, _align_to(orig_x_rows, _TOKEN_SUBCHUNK))
    if scale_padded_len > source_scales_f32.shape[0]:
        source_scales_f32 = jnp.pad(
            source_scales_f32,
            (0, scale_padded_len - source_scales_f32.shape[0]),
            constant_values=1.0,
        )
    return source_scales_f32


def _launch_sc_kernel(
    x: jax.Array,
    route_metadata: jax.Array,
    route_weights: jax.Array,
    route_counts: jax.Array,
    source_scales_f32: jax.Array | None,
    *,
    padded_num_tokens: int,
    out_hidden_size: int,
    num_row_partitions: int,
    num_column_partitions: int,
    blocks_per_row_partition: int,
    reduce_group_size: int,
    sc_info,
    col_block_offset: int = 0,
    name_suffix: str = "",
    pipe_v3: bool = False,
) -> jax.Array:
    col_size = out_hidden_size // num_column_partitions
    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    compiler_params = pltpu.CompilerParams(
        use_tc_tiling_on_sc=True,
        disable_bounds_checks=True,
        needs_layout_passes=False,
    )
    out_type = jax.ShapeDtypeStruct((padded_num_tokens, out_hidden_size), jnp.bfloat16)
    use_pipe = bool(
        pipe_v3
        and blocks_per_row_partition >= 1
        and _pipe_vmem_bytes(col_size, reduce_group_size, source_scales_f32 is not None)
        <= int(sc_info.vmem_capacity_bytes * 0.94)
    )
    if use_pipe:
        mbs = reduce_group_size * _TOKEN_BLOCK
        pipe_kwargs = dict(
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_row_partitions=num_row_partitions,
            num_column_partitions=num_column_partitions,
            blocks_per_row_partition=blocks_per_row_partition,
            topk=reduce_group_size,
            col_block_offset=col_block_offset,
        )
        base_pipe_scratch = (
            pltpu.VMEM((_TOKEN_BLOCK, col_size), jnp.float32),
            pltpu.VMEM((2, _TOKEN_SUBCHUNK // 2, col_size), jnp.uint32),
            pltpu.VMEM((2, _TOKEN_SUBCHUNK, col_size), jnp.int32),
            pltpu.VMEM((2, mbs), jnp.int32),
            pltpu.VMEM((2, mbs), jnp.float32),
            pltpu.VMEM((2, _TOKEN_SUBCHUNK), jnp.int32),
            pltpu.VMEM((2, _TOKEN_SUBCHUNK), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2, 2)),
            pltpu.SemaphoreType.DMA((2, 3)),
        )
        if source_scales_f32 is not None:
            return core_map_helper.kernel(
                functools.partial(_main_kernel_pipe_scaled, **pipe_kwargs),
                out_type=out_type,
                compiler_params=compiler_params,
                scratch_types=base_pipe_scratch
                + (
                    pltpu.VMEM((2, _TOKEN_SUBCHUNK), jnp.float32),
                    pltpu.VMEM((2, _TOKEN_SUBCHUNK), jnp.int32),
                ),
                mesh=vector_mesh,
                name=f"sc_ragged_gather_reduce_v3_pipe_scaled{name_suffix}",
            )(x, route_metadata, route_weights, route_counts, source_scales_f32)
        return core_map_helper.kernel(
            functools.partial(_main_kernel_pipe, **pipe_kwargs),
            out_type=out_type,
            compiler_params=compiler_params,
            scratch_types=base_pipe_scratch,
            mesh=vector_mesh,
            name=f"sc_ragged_gather_reduce_v3_pipe{name_suffix}",
        )(x, route_metadata, route_weights, route_counts)

    kernel_kwargs = dict(
        core_axis_name=vector_mesh.core_axis_name,
        subcore_axis_name=vector_mesh.subcore_axis_name,
        num_row_partitions=num_row_partitions,
        num_column_partitions=num_column_partitions,
        blocks_per_row_partition=blocks_per_row_partition,
        topk=reduce_group_size,
        col_block_offset=col_block_offset,
    )
    scratch_types = (
        pltpu.VMEM((_TOKEN_BLOCK, col_size), jnp.float32),
        pltpu.VMEM((2, _TOKEN_SUBCHUNK // 2, col_size), jnp.uint32),
        pltpu.SemaphoreType.DMA((2,)),
    )
    if source_scales_f32 is not None:
        return core_map_helper.kernel(
            functools.partial(_main_kernel_scaled, **kernel_kwargs),
            out_type=out_type,
            compiler_params=compiler_params,
            scratch_types=scratch_types,
            mesh=vector_mesh,
            name=f"sc_ragged_gather_reduce_v3_scaled{name_suffix}",
        )(x, route_metadata, route_weights, route_counts, source_scales_f32)
    return core_map_helper.kernel(
        functools.partial(_main_kernel, **kernel_kwargs),
        out_type=out_type,
        compiler_params=compiler_params,
        scratch_types=scratch_types,
        mesh=vector_mesh,
        name=f"sc_ragged_gather_reduce_v3{name_suffix}",
    )(x, route_metadata, route_weights, route_counts)


@functools.partial(
    jax.jit,
    static_argnames=(
        "reduce_group_size",
        "col_offset",
        "col_width",
        "precomputed_num_tokens",
        "pipe_v3",
    ),
)
def _ragged_gather_reduce_jit(
    x: jax.Array,
    indices: jax.Array | None,
    topk_weights: jax.Array | None,
    valid_rows_mask: jax.Array | None,
    reduce_group_size: int,
    source_scales: jax.Array | None = None,
    *,
    col_offset: int = 0,
    col_width: int | None = None,
    precomputed_routes: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    precomputed_num_tokens: int | None = None,
    pipe_v3: bool = False,
) -> jax.Array:
    """Destination-major prototype for MoE output combine.

    Optional ``source_scales`` (1-D ``[x.shape[0]]`` float32) multiplies each
    gathered source row by ``source_scales[src_idx]`` inside the SparseCore
    indirect gather pipeline, avoiding a slow 1-D TensorCore ``gather_fusion``
    when folding per-row RMSNorm ``rstd`` into MoE combine.

    Optional ``col_offset`` / ``col_width`` select a zero-copy column slice
    ``[col_offset : col_offset + col_width]`` directly from ``x`` in HBM via
    the SC indirect gather block index, avoiding a full-tensor HBM slice copy.
    """
    orig_x_rows = x.shape[0]
    full_hidden_size = x.shape[-1]
    out_hidden_size = full_hidden_size if col_width is None else int(col_width)
    if col_offset < 0 or out_hidden_size <= 0 or col_offset + out_hidden_size > full_hidden_size:
        raise ValueError(
            f"Invalid column slice [{col_offset}:{col_offset + out_hidden_size}] "
            f"for hidden_size={full_hidden_size}"
        )
    if source_scales is not None and (
        source_scales.ndim != 1 or source_scales.shape[0] != orig_x_rows
    ):
        raise ValueError(
            f"source_scales must be 1-D with length {orig_x_rows}, "
            f"got {source_scales.shape}"
        )
    def _run_fallback(x_arr: jax.Array) -> jax.Array:
        if precomputed_routes is not None:
            rm, rw, rc = precomputed_routes
            nt = (
                int(precomputed_num_tokens)
                if precomputed_num_tokens is not None
                else (orig_x_rows // reduce_group_size)
            )
            return _fallback_from_precomputed_routes(
                x_arr,
                rm,
                rw,
                rc,
                reduce_group_size,
                nt,
                source_scales=source_scales,
                col_offset=col_offset,
                col_width=out_hidden_size,
            )
        assert indices is not None and topk_weights is not None and valid_rows_mask is not None
        return _fallback_implementation(
            x_arr,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size,
            source_scales=source_scales,
            col_offset=col_offset,
            col_width=out_hidden_size,
        )

    sc_info = get_sparse_core_info()
    if (
        sc_info is None
        or x.dtype != jnp.bfloat16
        or out_hidden_size % pltpu.get_tpu_info().num_lanes != 0
    ):
        return _run_fallback(x)
    dtype_bytes = jax.dtypes.itemsize_bits(x.dtype) // 8
    if jnp.size(x) * dtype_bytes * 2 < pltpu.get_tpu_info().vmem_capacity_bytes * 0.6:
        return _run_fallback(x)

    # SparseCore row-packing views BF16 as pairs of rows.
    if x.shape[0] % 2:
        x = jnp.pad(x, ((0, 1), (0, 0)))
    if x.shape[0] > 1 << _ROUTE_INDEX_BITS:
        raise ValueError(
            f"destination-major prototype supports at most "
            f"{1 << _ROUTE_INDEX_BITS} source rows, got {x.shape[0]}"
        )
    num_column_partitions, num_row_partitions = partition_counts(
        out_hidden_size, pltpu.get_tpu_info()
    )
    col_size = out_hidden_size // num_column_partitions
    if (
        out_hidden_size % num_column_partitions != 0
        or full_hidden_size % col_size != 0
        or col_offset % col_size != 0
    ):
        return _run_fallback(x[:orig_x_rows])
    col_block_offset = col_offset // col_size

    if precomputed_routes is not None:
        route_metadata, route_weights, route_counts = precomputed_routes
        num_blocks = route_counts.shape[0] // _TOKEN_SUBCHUNK
        padded_num_tokens = num_blocks * _TOKEN_BLOCK
        num_tokens = (
            int(precomputed_num_tokens)
            if precomputed_num_tokens is not None
            else (orig_x_rows // reduce_group_size)
        )
        if num_blocks % num_row_partitions != 0:
            raise ValueError(
                f"precomputed_routes num_blocks={num_blocks} not divisible by "
                f"num_row_partitions={num_row_partitions}"
            )
    else:
        assert indices is not None and topk_weights is not None and valid_rows_mask is not None
        (
            route_metadata,
            route_weights,
            route_counts,
            num_tokens,
            padded_num_tokens,
            num_blocks,
        ) = _prepare_route_metadata(
            indices, topk_weights, valid_rows_mask, reduce_group_size, num_row_partitions
        )
    blocks_per_row_partition = num_blocks // num_row_partitions
    source_scales_f32 = (
        _pad_source_scales(source_scales, orig_x_rows, x.shape[0])
        if source_scales is not None
        else None
    )
    out = _launch_sc_kernel(
        x,
        route_metadata,
        route_weights,
        route_counts,
        source_scales_f32,
        padded_num_tokens=padded_num_tokens,
        out_hidden_size=out_hidden_size,
        num_row_partitions=num_row_partitions,
        num_column_partitions=num_column_partitions,
        blocks_per_row_partition=blocks_per_row_partition,
        reduce_group_size=reduce_group_size,
        sc_info=sc_info,
        col_block_offset=col_block_offset,
        pipe_v3=pipe_v3,
    )
    return out[:num_tokens]


def ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array | None,
    topk_weights: jax.Array | None,
    valid_rows_mask: jax.Array | None,
    reduce_group_size: int,
    source_scales: jax.Array | None = None,
    *,
    col_offset: int = 0,
    col_width: int | None = None,
    precomputed_routes: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    precomputed_num_tokens: int | None = None,
    pipe_v3: bool | None = None,
) -> jax.Array:
    """Destination-major SparseCore MoE combine (with opt-in pipe path)."""
    eff_pipe = _ergo_rgr_v3_pipe_enabled() if pipe_v3 is None else bool(pipe_v3)
    return _ragged_gather_reduce_jit(
        x,
        indices,
        topk_weights,
        valid_rows_mask,
        reduce_group_size,
        source_scales=source_scales,
        col_offset=col_offset,
        col_width=col_width,
        precomputed_routes=precomputed_routes,
        precomputed_num_tokens=precomputed_num_tokens,
        pipe_v3=eff_pipe,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "reduce_group_size",
        "precomputed_num_tokens",
        "pipe_v3",
    ),
)
def _ragged_gather_reduce_halves_jit(
    x: jax.Array,
    indices: jax.Array | None,
    topk_weights: jax.Array | None,
    valid_rows_mask: jax.Array | None,
    reduce_group_size: int,
    source_scales: jax.Array | None = None,
    *,
    precomputed_routes: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    precomputed_num_tokens: int | None = None,
    pipe_v3: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Zero-copy 2-half SparseCore combine returning ``(out[:, :H/2], out[:, H/2:])``.

    Computes compacted route metadata once and launches two zero-copy SC kernels
    indexed directly into ``x`` (``col_block_offset=0`` and ``num_column_partitions``).
    An ``optimization_barrier`` on ``(route_counts, out0)`` enforces deterministic
    ``H0 -> H1`` execution order on SparseCore while releasing ``out0`` immediately
    so downstream TensorCore ``hierrs_tc(H0)`` overlaps 100% with ``SC(H1)``.
    """
    orig_x_rows = x.shape[0]
    full_hidden_size = x.shape[-1]
    if full_hidden_size % 2 != 0:
        raise ValueError(
            f"ragged_gather_reduce_halves requires even hidden_size, got {full_hidden_size}"
        )
    half_hidden_size = full_hidden_size // 2
    if source_scales is not None and (
        source_scales.ndim != 1 or source_scales.shape[0] != orig_x_rows
    ):
        raise ValueError(
            f"source_scales must be 1-D with length {orig_x_rows}, "
            f"got {source_scales.shape}"
        )
    def _run_fallback_halves(x_arr: jax.Array) -> tuple[jax.Array, jax.Array]:
        if precomputed_routes is not None:
            rm, rw, rc = precomputed_routes
            nt = (
                int(precomputed_num_tokens)
                if precomputed_num_tokens is not None
                else (orig_x_rows // reduce_group_size)
            )
            full = _fallback_from_precomputed_routes(
                x_arr,
                rm,
                rw,
                rc,
                reduce_group_size,
                nt,
                source_scales=source_scales,
            )
            return full[:, :half_hidden_size], full[:, half_hidden_size:]
        assert indices is not None and topk_weights is not None and valid_rows_mask is not None
        full = _fallback_implementation(
            x_arr,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size,
            source_scales=source_scales,
        )
        return full[:, :half_hidden_size], full[:, half_hidden_size:]

    sc_info = get_sparse_core_info()
    if (
        sc_info is None
        or x.dtype != jnp.bfloat16
        or half_hidden_size % pltpu.get_tpu_info().num_lanes != 0
    ):
        return _run_fallback_halves(x)
    dtype_bytes = jax.dtypes.itemsize_bits(x.dtype) // 8
    if jnp.size(x) * dtype_bytes * 2 < pltpu.get_tpu_info().vmem_capacity_bytes * 0.6:
        return _run_fallback_halves(x)

    if x.shape[0] % 2:
        x = jnp.pad(x, ((0, 1), (0, 0)))
    if x.shape[0] > 1 << _ROUTE_INDEX_BITS:
        raise ValueError(
            f"destination-major prototype supports at most "
            f"{1 << _ROUTE_INDEX_BITS} source rows, got {x.shape[0]}"
        )
    num_column_partitions, num_row_partitions = partition_counts(
        half_hidden_size, pltpu.get_tpu_info()
    )
    col_size = half_hidden_size // num_column_partitions
    if (
        half_hidden_size % num_column_partitions != 0
        or full_hidden_size % col_size != 0
    ):
        return _run_fallback_halves(x[:orig_x_rows])

    if precomputed_routes is not None:
        route_metadata, route_weights, route_counts = precomputed_routes
        num_blocks = route_counts.shape[0] // _TOKEN_SUBCHUNK
        padded_num_tokens = num_blocks * _TOKEN_BLOCK
        num_tokens = (
            int(precomputed_num_tokens)
            if precomputed_num_tokens is not None
            else (orig_x_rows // reduce_group_size)
        )
        if num_blocks % num_row_partitions != 0:
            raise ValueError(
                f"precomputed_routes num_blocks={num_blocks} not divisible by "
                f"num_row_partitions={num_row_partitions}"
            )
    else:
        assert indices is not None and topk_weights is not None and valid_rows_mask is not None
        (
            route_metadata,
            route_weights,
            route_counts,
            num_tokens,
            padded_num_tokens,
            num_blocks,
        ) = _prepare_route_metadata(
            indices, topk_weights, valid_rows_mask, reduce_group_size, num_row_partitions
        )
    blocks_per_row_partition = num_blocks // num_row_partitions
    source_scales_f32 = (
        _pad_source_scales(source_scales, orig_x_rows, x.shape[0])
        if source_scales is not None
        else None
    )
    out0 = _launch_sc_kernel(
        x,
        route_metadata,
        route_weights,
        route_counts,
        source_scales_f32,
        padded_num_tokens=padded_num_tokens,
        out_hidden_size=half_hidden_size,
        num_row_partitions=num_row_partitions,
        num_column_partitions=num_column_partitions,
        blocks_per_row_partition=blocks_per_row_partition,
        reduce_group_size=reduce_group_size,
        sc_info=sc_info,
        col_block_offset=0,
        name_suffix="_h0",
        pipe_v3=pipe_v3,
    )
    # Enforce deterministic H0 -> H1 SparseCore scheduling via the tiny 3.2 KB
    # route_counts buffer while releasing out0 immediately for TensorCore RS(H0).
    route_counts_h1, out0 = jax.lax.optimization_barrier((route_counts, out0))
    out1 = _launch_sc_kernel(
        x,
        route_metadata,
        route_weights,
        route_counts_h1,
        source_scales_f32,
        padded_num_tokens=padded_num_tokens,
        out_hidden_size=half_hidden_size,
        num_row_partitions=num_row_partitions,
        num_column_partitions=num_column_partitions,
        blocks_per_row_partition=blocks_per_row_partition,
        reduce_group_size=reduce_group_size,
        sc_info=sc_info,
        col_block_offset=num_column_partitions,
        name_suffix="_h1",
        pipe_v3=pipe_v3,
    )
    return out0[:num_tokens], out1[:num_tokens]


def ragged_gather_reduce_halves(
    x: jax.Array,
    indices: jax.Array | None,
    topk_weights: jax.Array | None,
    valid_rows_mask: jax.Array | None,
    reduce_group_size: int,
    source_scales: jax.Array | None = None,
    *,
    precomputed_routes: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    precomputed_num_tokens: int | None = None,
    pipe_v3: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-copy 2-half SparseCore combine (with opt-in pipe path)."""
    eff_pipe = _ergo_rgr_v3_pipe_enabled() if pipe_v3 is None else bool(pipe_v3)
    return _ragged_gather_reduce_halves_jit(
        x,
        indices,
        topk_weights,
        valid_rows_mask,
        reduce_group_size,
        source_scales=source_scales,
        precomputed_routes=precomputed_routes,
        precomputed_num_tokens=precomputed_num_tokens,
        pipe_v3=eff_pipe,
    )


def ergo_sc_col_split_h0(
    full_hidden_size: int,
    *,
    pipe_v3: bool | None = None,
) -> int:
    """Resolve symmetric ``H0`` column width for decoupled 2-half SparseCore RGR V3."""
    del pipe_v3
    return int(full_hidden_size) // 2


@functools.partial(
    jax.jit,
    static_argnames=(
        "half_idx",
        "reduce_group_size",
        "pipe_v3",
    ),
)
def _ragged_gather_reduce_single_half_jit(
    x: jax.Array,
    source_scales: jax.Array,
    route_metadata: jax.Array,
    route_weights: jax.Array,
    route_counts: jax.Array,
    gate: jax.Array,
    *,
    half_idx: int,
    reduce_group_size: int = 8,
    pipe_v3: bool = False,
) -> jax.Array:
    """Emit a single half (``H0`` or ``H1``) of destination-major SparseCore RGR V3.

    ``gate`` is a 1-element zero ``int32`` tensor passed out of an upstream
    ``lax.optimization_barrier`` (e.g. Barrier 2.5 post-``Wqkv AG`` for ``H0``,
    or Barrier 3 post-``Shared RS`` for ``H1``). XORing ``route_counts`` with
    ``gate`` is bit-exact (``0``-cost) while establishing a hard data dependency
    so XLA's Latency-Hiding Scheduler CANNOT pre-enqueue ``RGR_H0`` ahead of
    ``Wqkv AG`` on SparseCore 0 nor drain ``RGR_H0.call-done`` ahead of
    ``Shared RS`` to launch ``RGR_H1``.
    """
    if half_idx not in (0, 1):
        raise ValueError(f"half_idx must be 0 or 1, got {half_idx}")
    orig_x_rows, full_hidden_size = x.shape
    if full_hidden_size % 2 != 0:
        raise ValueError(f"full_hidden_size must be even, got {full_hidden_size}")
    if orig_x_rows % reduce_group_size != 0:
        raise ValueError(
            f"x.shape[0]={orig_x_rows} must be divisible by reduce_group_size={reduce_group_size}"
        )
    if source_scales is not None and (
        source_scales.ndim != 1 or source_scales.shape[0] != orig_x_rows
    ):
        raise ValueError(
            f"source_scales must be 1D with length {orig_x_rows}, got {source_scales.shape}"
        )
    half_hidden_size = full_hidden_size // 2
    num_tokens = orig_x_rows // reduce_group_size

    sc_info = get_sparse_core_info()
    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    if (
        sc_info is None
        or x.dtype != jnp.bfloat16
        or half_hidden_size % num_lanes != 0
    ):
        raise ValueError(
            "ragged_gather_reduce_single_half requires TPU SparseCore + BF16 "
            f"inputs with half_hidden_size % num_lanes == 0; got sc_info={sc_info}, "
            f"dtype={x.dtype}, half_hidden_size={half_hidden_size}"
        )
    if x.shape[0] % 2:
        x = jnp.pad(x, ((0, 1), (0, 0)))
    if x.shape[0] > 1 << _ROUTE_INDEX_BITS:
        raise ValueError(
            f"destination-major prototype supports at most "
            f"{1 << _ROUTE_INDEX_BITS} source rows, got {x.shape[0]}"
        )
    num_column_partitions, num_row_partitions = partition_counts(
        half_hidden_size, tpu_info
    )
    col_size = half_hidden_size // num_column_partitions
    if (
        half_hidden_size % num_column_partitions != 0
        or col_size % num_lanes != 0
        or full_hidden_size % col_size != 0
    ):
        raise ValueError(
            f"Unsupported half_hidden_size={half_hidden_size} for SC partitions "
            f"({num_column_partitions}, {num_row_partitions}), num_lanes={num_lanes}"
        )
    num_blocks = route_counts.shape[0] // _TOKEN_SUBCHUNK
    padded_num_tokens = num_blocks * _TOKEN_BLOCK
    if num_blocks % num_row_partitions != 0:
        raise ValueError(
            f"route_counts num_blocks={num_blocks} not divisible by "
            f"num_row_partitions={num_row_partitions}"
        )
    blocks_per_row_partition = num_blocks // num_row_partitions
    source_scales_f32 = _pad_source_scales(source_scales, orig_x_rows, x.shape[0])
    # Bit-exact 0-cost XOR tie (gate is always 0) so XLA cannot hoist SC0
    # call-start/call-update ahead of the upstream optimization_barrier.
    route_counts_gated = jnp.bitwise_xor(
        route_counts,
        gate.astype(jnp.int32).reshape((1,)),
    )
    out = _launch_sc_kernel(
        x,
        route_metadata,
        route_weights,
        route_counts_gated,
        source_scales_f32,
        padded_num_tokens=padded_num_tokens,
        out_hidden_size=half_hidden_size,
        num_row_partitions=num_row_partitions,
        num_column_partitions=num_column_partitions,
        blocks_per_row_partition=blocks_per_row_partition,
        reduce_group_size=reduce_group_size,
        sc_info=sc_info,
        col_block_offset=half_idx * num_column_partitions,
        name_suffix=f"_h{half_idx}",
        pipe_v3=pipe_v3,
    )
    return out[:num_tokens]


def ragged_gather_reduce_single_half(
    x: jax.Array,
    source_scales: jax.Array,
    route_metadata: jax.Array,
    route_weights: jax.Array,
    route_counts: jax.Array,
    gate: jax.Array,
    *,
    half_idx: int,
    reduce_group_size: int = 8,
    pipe_v3: bool | None = None,
) -> jax.Array:
    """Decoupled single-half (``H0`` or ``H1``) SparseCore RGR V3 with hard gate."""
    eff_pipe = _ergo_rgr_v3_pipe_enabled() if pipe_v3 is None else bool(pipe_v3)
    return _ragged_gather_reduce_single_half_jit(
        x,
        source_scales,
        route_metadata,
        route_weights,
        route_counts,
        gate,
        half_idx=half_idx,
        reduce_group_size=reduce_group_size,
        pipe_v3=eff_pipe,
    )
