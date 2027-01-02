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

# Forked from vllm_torchtpu/kernels/gdn/v3/pcp_metadata.py.
# Upstream V3 changes ported by hand through #1422.
# This copy is owned by the PCP workstream and must not import from
# kernels/gdn/v3. Upstream V3 changes are not picked up automatically;
# see README.md in this directory.
"""Runtime metadata for ragged PCP GDN communication stages.

The arrays returned here have compile-time capacities, but their active
prefixes are built with cumulative counts and scatters over the whole capacity
(or, with ``vectorized=False``, with runtime-bounded loops).  In particular,
``num_stages`` and ``metadata.num_tiles`` depend only on the live request
metadata.  A short request compiled in a large token/request bucket therefore
does not acquire the bucket's padded communication or compute work.
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import config, memory_ref

# Per-tile internal prefill checkpoint action (tile_ckpt_mode).
PREFILL_CKPT_NONE = 0
# Tile ends at the checkpoint row: export the carry after computing the tile.
PREFILL_CKPT_EXPORT = 1
# Truncated prefix of the next tile ending at the checkpoint row: backup carry,
# compute, export checkpoint, then restore carry for the real tile.
PREFILL_CKPT_SHADOW = 2


def prefill_ckpt_offset_is_valid(
    offsets: jax.Array, query_lens: jax.Array
) -> jax.Array:
    """Returns whether offsets lies strictly within (0, query_lens)."""
    return jnp.logical_and(offsets > 0, offsets < query_lens)


def mask_prefill_ckpt_requests(
    offsets: jax.Array, indices: jax.Array, query_lens: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Normalizes invalid or unreserved prefill checkpoint entries to (0, -1)."""
    has_ckpt = jnp.logical_and(
        prefill_ckpt_offset_is_valid(offsets, query_lens), indices >= 0
    )
    return jnp.where(has_ckpt, offsets, 0), jnp.where(has_ckpt, indices, -1)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PcpStageMetadata:
    """Replicated schedule consumed by the PCP Pallas kernel.

    Stage arrays use the active prefix ``[:num_stages]``.  Each stage is one
    request's intersection with one token-owner PCP interleave round.  The valid
    rows owned by rank ``r`` are contiguous in that rank's packed HBM shard and
    land in the aligned slot beginning at
    ``rank_recv_start[stage, r]`` in the receive window.  Tiles visit only the
    valid prefix of each slot, in logical token order.

    Tile arrays use the active prefix ``[:metadata.num_tiles]`` and map GDN
    compute tiles back to their communication stage.

    When internal prefill checkpoints are requested, tile_ckpt_mode holds one
    PREFILL_CKPT_* action per tile; otherwise it is None. A shadow tile
    repeats the start of the tile that follows it (same stage, slot row and
    query row) but ends at the checkpoint row; it is never a stage's last
    tile, so the stage's output ships only after the real tile overwrote the
    shadow's rows.
    """

    num_stages: jax.Array
    rank_active_row_end: jax.Array
    request_id: jax.Array
    query_row_start: jax.Array
    num_tokens: jax.Array
    rank_row_start: jax.Array
    rank_valid_rows: jax.Array
    rank_recv_start: jax.Array
    first_tile: jax.Array
    num_tiles: jax.Array
    tile_stage: jax.Array
    tile_row_in_stage: jax.Array
    projection_catchup_start: jax.Array
    projection_catchup_count: jax.Array
    projection_work_offset: jax.Array
    projection_work_offset_end: jax.Array
    tile_ckpt_mode: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _BuilderState:
    request_index: jax.Array
    active_stages: jax.Array
    active_tiles: jax.Array
    rank_row_offsets: jax.Array
    rank_active_row_end: jax.Array
    request_id: jax.Array
    query_row_start: jax.Array
    num_tokens: jax.Array
    rank_row_start: jax.Array
    rank_valid_rows: jax.Array
    rank_recv_start: jax.Array
    first_tile: jax.Array
    stage_num_tiles: jax.Array
    tile_stage: jax.Array
    tile_row_in_stage: jax.Array
    tile_request_id: jax.Array
    tile_query_row_start: jax.Array
    tile_num_tokens: jax.Array
    tile_is_first: jax.Array
    tile_is_last: jax.Array
    tile_ckpt_mode: jax.Array | None = None


def _rank_token_count_before(
    position: jax.Array,
    ranks: jax.Array,
    *,
    pcp_size: int,
    comm_chunk_size: int,
) -> jax.Array:
    round_size = pcp_size * comm_chunk_size
    full_rounds = position // round_size
    round_offset = position - full_rounds * round_size
    rank_start = ranks * comm_chunk_size
    rows_in_round = jnp.clip(round_offset - rank_start, min=0, max=comm_chunk_size)
    return full_rounds * comm_chunk_size + rows_in_round


def _schedule_capacities(
    cfg: config.GDNConfig,
    *,
    max_num_seqs: int,
    pcp_size: int,
    comm_chunk_size: int,
    prefill_checkpoints: bool = False,
) -> tuple[int, int]:
    """Return safe static storage capacities for stages and split tiles."""
    stage_size = pcp_size * comm_chunk_size
    # Splitting a request at token-owner PCP-round boundaries adds at most one
    # extra stage per request beyond the stages implied by its token count.
    max_stages = pl.cdiv(cfg.batch_size, stage_size) + max_num_seqs
    # GDN tiles are also split at rank-slot boundaries so every VMEM token
    # offset stays aligned for DMA.  The conservative rank factor keeps this
    # valid even in small test geometries where one communication chunk is
    # smaller than one GDN tile.
    max_tiles = pl.cdiv(cfg.batch_size, cfg.tile_size) + pcp_size * max_stages
    if prefill_checkpoints:
        max_tiles += max_num_seqs
    return max_stages, max_tiles


def compute_pcp_stage_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    start_seq: jax.Array,
    end_seq: jax.Array,
    *,
    pcp_size: int,
    comm_chunk_size: int,
    projection_token_block_size: int,
    num_qkv_out_blocks: int,
    num_projection_out_blocks: int,
    prefill_ckpt_offsets: jax.Array | None = None,
    vectorized: bool = True,
) -> tuple[memory_ref.MetadataRef, PcpStageMetadata]:
    """Build PCP metadata from the current public request metadata.

    Query ownership follows the batch-flat request-major coordinate from
    ``query_start_loc[:-1]``. Request state and convolution semantics remain
    independent and use absolute starts reconstructed from ``seq_lens``.

    prefill_ckpt_offsets ([max_num_seqs], 0 for none) specifies per-request
    query offsets for internal prefill checkpoints and populates
    PcpStageMetadata.tile_ckpt_mode.

    The arrays are built without while loops (``_build_vectorized_metadata``);
    vectorized=False builds the same arrays with the loop builder, which stays
    as the tests' reference.
    """
    if seq_lens.size != state_indices.size:
        raise ValueError("state_indices and seq_lens must have equal size.")
    if query_start_loc.size != seq_lens.size + 1:
        raise ValueError("query_start_loc must contain max_num_seqs + 1 entries.")
    q_lens = query_start_loc[1:] - query_start_loc[:-1]
    request_absolute_starts = seq_lens.astype(jnp.int32) - q_lens.astype(jnp.int32)
    token_owner_starts = query_start_loc[:-1].astype(jnp.int32)
    return _compute_pcp_stage_metadata_from_coordinates(
        cfg,
        query_start_loc,
        state_indices,
        start_seq,
        end_seq,
        token_owner_starts=token_owner_starts,
        request_absolute_starts=request_absolute_starts,
        pcp_size=pcp_size,
        comm_chunk_size=comm_chunk_size,
        projection_token_block_size=projection_token_block_size,
        num_qkv_out_blocks=num_qkv_out_blocks,
        num_projection_out_blocks=num_projection_out_blocks,
        prefill_ckpt_offsets=prefill_ckpt_offsets,
        vectorized=vectorized,
    )


def _compute_pcp_stage_metadata_from_coordinates(
    cfg: config.GDNConfig,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    start_seq: jax.Array,
    end_seq: jax.Array,
    *,
    token_owner_starts: jax.Array,
    request_absolute_starts: jax.Array,
    pcp_size: int,
    comm_chunk_size: int,
    projection_token_block_size: int,
    num_qkv_out_blocks: int,
    num_projection_out_blocks: int,
    prefill_ckpt_offsets: jax.Array | None = None,
    vectorized: bool = True,
) -> tuple[memory_ref.MetadataRef, PcpStageMetadata]:
    """Build live PCP stages and GDN tiles from independent coordinates.

    ``query_start_loc`` describes request-major query rows.
    ``token_owner_starts`` selects each row's PCP rank and determines the
    rank-major source/destination HBM offsets. ``request_absolute_starts`` is
    independent: it controls only request state/conv semantics such as whether
    the first current tile has an initial state.

    The output shapes depend only on the compile bucket.  Both builders stop at
    ``end_seq`` and at each request's real final token; the active stage and
    tile counts therefore never include padded request slots or padded tokens.

    Stage storage (``_schedule_capacities``) assumes batch-flat owner starts,
    as ``compute_pcp_stage_metadata`` passes them: n live requests of T rows
    in all then overlap at most cdiv(T, pcp_size * comm_chunk_size) + n owner
    rounds. Owner starts that overlap more rounds overflow it, and neither
    builder then returns a usable plan.

    Because tiles step from each rank slot's start rather than the request
    start, a checkpoint row R can fall mid-tile. When R falls strictly inside a
    tile, a shadow tile covering [tile_start, R) is inserted immediately before
    that tile, shifting subsequent tile indices by 1.
    """
    if pcp_size <= 1:
        raise ValueError("PCP stage metadata requires pcp_size > 1.")
    if comm_chunk_size <= 0:
        raise ValueError("comm_chunk_size must be positive.")
    if projection_token_block_size <= 0:
        raise ValueError("projection_token_block_size must be positive.")
    if num_qkv_out_blocks <= 0:
        raise ValueError("num_qkv_out_blocks must be positive.")
    if num_projection_out_blocks < num_qkv_out_blocks:
        raise ValueError("num_projection_out_blocks must cover QKV blocks.")

    max_num_seqs = state_indices.size
    if query_start_loc.size != max_num_seqs + 1:
        raise ValueError("query_start_loc must contain max_num_seqs + 1 entries.")
    if token_owner_starts.size != max_num_seqs:
        raise ValueError("token_owner_starts and state_indices must have equal size.")
    if request_absolute_starts.size != max_num_seqs:
        raise ValueError(
            "request_absolute_starts and state_indices must have equal size."
        )
    has_prefill_ckpt = prefill_ckpt_offsets is not None
    if prefill_ckpt_offsets is not None and prefill_ckpt_offsets.size != max_num_seqs:
        raise ValueError("prefill_ckpt_offsets and state_indices must have equal size.")

    max_stages, max_tiles = _schedule_capacities(
        cfg,
        max_num_seqs=max_num_seqs,
        pcp_size=pcp_size,
        comm_chunk_size=comm_chunk_size,
        prefill_checkpoints=has_prefill_ckpt,
    )
    int_dtype = jnp.int32
    ranks = jnp.arange(pcp_size, dtype=int_dtype)
    query_start_loc = query_start_loc.astype(int_dtype)
    token_owner_starts = token_owner_starts.astype(int_dtype)
    request_absolute_starts = request_absolute_starts.astype(int_dtype)
    state_indices = state_indices.astype(int_dtype)
    start_seq = start_seq.astype(int_dtype)
    end_seq = end_seq.astype(int_dtype)
    if prefill_ckpt_offsets is not None:
        prefill_ckpt_offsets = prefill_ckpt_offsets.astype(int_dtype)
    if vectorized:
        return _build_vectorized_metadata(
            cfg,
            query_start_loc,
            state_indices,
            start_seq,
            end_seq,
            token_owner_starts=token_owner_starts,
            request_absolute_starts=request_absolute_starts,
            pcp_size=pcp_size,
            comm_chunk_size=comm_chunk_size,
            projection_token_block_size=projection_token_block_size,
            num_qkv_out_blocks=num_qkv_out_blocks,
            num_projection_out_blocks=num_projection_out_blocks,
            prefill_ckpt_offsets=prefill_ckpt_offsets,
            max_stages=max_stages,
            max_tiles=max_tiles,
        )
    round_size = pcp_size * comm_chunk_size

    initial = _BuilderState(
        request_index=jnp.asarray(0, dtype=int_dtype),
        active_stages=jnp.asarray(0, dtype=int_dtype),
        active_tiles=jnp.asarray(0, dtype=int_dtype),
        rank_row_offsets=jnp.zeros((pcp_size,), dtype=int_dtype),
        rank_active_row_end=jnp.zeros((pcp_size,), dtype=int_dtype),
        request_id=jnp.zeros((max_stages,), dtype=int_dtype),
        query_row_start=jnp.zeros((max_stages,), dtype=int_dtype),
        num_tokens=jnp.zeros((max_stages,), dtype=int_dtype),
        rank_row_start=jnp.zeros((max_stages, pcp_size), dtype=int_dtype),
        rank_valid_rows=jnp.zeros((max_stages, pcp_size), dtype=int_dtype),
        rank_recv_start=jnp.zeros((max_stages, pcp_size), dtype=int_dtype),
        first_tile=jnp.zeros((max_stages,), dtype=int_dtype),
        stage_num_tiles=jnp.zeros((max_stages,), dtype=int_dtype),
        tile_stage=jnp.zeros((max_tiles,), dtype=int_dtype),
        tile_row_in_stage=jnp.zeros((max_tiles,), dtype=int_dtype),
        tile_request_id=jnp.zeros((max_tiles,), dtype=int_dtype),
        tile_query_row_start=jnp.zeros((max_tiles,), dtype=int_dtype),
        tile_num_tokens=jnp.zeros((max_tiles,), dtype=int_dtype),
        tile_is_first=jnp.zeros((max_tiles,), dtype=jnp.bool_),
        tile_is_last=jnp.zeros((max_tiles,), dtype=jnp.bool_),
        tile_ckpt_mode=(
            jnp.full((max_tiles,), PREFILL_CKPT_NONE, dtype=int_dtype)
            if has_prefill_ckpt
            else None
        ),
    )

    def _requests_pending(state: _BuilderState) -> jax.Array:
        return state.request_index < end_seq

    def _emit_request(state: _BuilderState) -> _BuilderState:
        req = state.request_index
        query_begin = query_start_loc[req]
        query_end = query_start_loc[req + 1]
        query_len = query_end - query_begin
        token_owner_begin = token_owner_starts[req]
        token_owner_end = token_owner_begin + query_len
        # Batch-flat checkpoint row R (-1 if none).
        ckpt_row = -1
        if prefill_ckpt_offsets is not None:
            ckpt_offset = prefill_ckpt_offsets[req]
            ckpt_row = jnp.where(
                prefill_ckpt_offset_is_valid(ckpt_offset, query_len),
                query_begin + ckpt_offset,
                -1,
            )

        rank_counts = _rank_token_count_before(
            token_owner_end,
            ranks,
            pcp_size=pcp_size,
            comm_chunk_size=comm_chunk_size,
        ) - _rank_token_count_before(
            token_owner_begin,
            ranks,
            pcp_size=pcp_size,
            comm_chunk_size=comm_chunk_size,
        )
        request_rank_starts = state.rank_row_offsets
        next_rank_offsets = request_rank_starts + rank_counts

        should_emit = jnp.logical_and(req >= start_seq, query_len > 0)
        first_window = (token_owner_begin // round_size) * round_size
        initial_window = jnp.where(should_emit, first_window, token_owner_end)
        initial_consumed = jnp.zeros((pcp_size,), dtype=int_dtype)

        def _windows_pending(carry) -> jax.Array:
            window, _, _ = carry
            return window < token_owner_end

        def _emit_window(carry):
            window, consumed, inner_state = carry
            rank_chunk_begin = window + ranks * comm_chunk_size
            rank_chunk_end = rank_chunk_begin + comm_chunk_size
            overlap_begin = jnp.maximum(rank_chunk_begin, token_owner_begin)
            overlap_end = jnp.minimum(rank_chunk_end, token_owner_end)
            valid_rows = jnp.maximum(overlap_end - overlap_begin, 0)
            dense_starts = jnp.cumsum(valid_rows, dtype=int_dtype) - valid_rows
            recv_starts = ranks * comm_chunk_size
            stage_tokens = jnp.sum(valid_rows, dtype=int_dtype)
            stage_query_begin = (
                query_begin + jnp.maximum(window, token_owner_begin) - token_owner_begin
            )
            stage = inner_state.active_stages
            tile_begin = inner_state.active_tiles

            request_id = inner_state.request_id.at[stage].set(req)
            query_rows = inner_state.query_row_start.at[stage].set(stage_query_begin)
            num_tokens = inner_state.num_tokens.at[stage].set(stage_tokens)
            rank_rows = inner_state.rank_row_start.at[stage].set(
                request_rank_starts + consumed
            )
            rank_valid = inner_state.rank_valid_rows.at[stage].set(valid_rows)
            rank_recv = inner_state.rank_recv_start.at[stage].set(recv_starts)
            first_tile = inner_state.first_tile.at[stage].set(tile_begin)

            def _set_tile(
                tile_arrays,
                tile,
                source_physical_row,
                source_offset,
                query_row,
                real_size,
                mode=None,
            ):
                (
                    tile_stage,
                    tile_row,
                    tile_req,
                    tile_query,
                    tile_size,
                    tile_first,
                    tile_last,
                ) = tile_arrays
                return (
                    tile_stage.at[tile].set(stage, mode=mode),
                    tile_row.at[tile].set(
                        source_physical_row + source_offset, mode=mode
                    ),
                    tile_req.at[tile].set(req, mode=mode),
                    tile_query.at[tile].set(query_row, mode=mode),
                    tile_size.at[tile].set(real_size, mode=mode),
                    tile_first.at[tile].set(query_row == query_begin, mode=mode),
                    tile_last.at[tile].set(
                        query_row + real_size == query_end, mode=mode
                    ),
                )

            def _emit_rank_tiles(source_rank, rank_state):
                tile_cursor, tile_arrays, tile_ckpt_mode = rank_state
                source_rows = valid_rows[source_rank]
                source_num_tiles = pl.cdiv(source_rows, cfg.tile_size)
                source_physical_row = source_rank * comm_chunk_size
                source_query_row = stage_query_begin + dense_starts[source_rank]

                ckpt_tile_in_rank = shadow_shift = 0
                if tile_ckpt_mode is not None:
                    slot_holds_ckpt = jnp.logical_and(
                        source_query_row < ckpt_row,
                        ckpt_row <= source_query_row + source_rows,
                    )
                    ckpt_tile_in_rank = (
                        ckpt_row - 1 - source_query_row
                    ) // cfg.tile_size
                    ckpt_source_offset = ckpt_tile_in_rank * cfg.tile_size
                    ckpt_query_row = source_query_row + ckpt_source_offset
                    ckpt_tile_end = source_query_row + jnp.minimum(
                        ckpt_source_offset + cfg.tile_size, source_rows
                    )
                    ends_at_ckpt = ckpt_tile_end == ckpt_row
                    needs_shadow = jnp.logical_and(
                        slot_holds_ckpt, jnp.logical_not(ends_at_ckpt)
                    )
                    needs_export = jnp.logical_and(slot_holds_ckpt, ends_at_ckpt)
                    shadow_shift = needs_shadow.astype(int_dtype)
                    # Insert the shadow tile at ckpt_tile; _emit_tile shifts
                    # subsequent tiles by +1 so the real tile follows right
                    # after. Out-of-range max_tiles indices are dropped by
                    # mode="drop" when no shadow or export is needed.
                    ckpt_tile = tile_cursor + ckpt_tile_in_rank
                    shadow_tile = jnp.where(needs_shadow, ckpt_tile, max_tiles)
                    export_tile = jnp.where(needs_export, ckpt_tile, max_tiles)
                    tile_arrays = _set_tile(
                        tile_arrays,
                        shadow_tile,
                        source_physical_row,
                        ckpt_source_offset,
                        ckpt_query_row,
                        ckpt_row - ckpt_query_row,
                        mode="drop",
                    )
                    tile_ckpt_mode = (
                        tile_ckpt_mode.at[shadow_tile]
                        .set(PREFILL_CKPT_SHADOW, mode="drop")
                        .at[export_tile]
                        .set(PREFILL_CKPT_EXPORT, mode="drop")
                    )

                def _emit_tile(tile_in_rank, tile_arrays):
                    tile = tile_cursor + tile_in_rank
                    if has_prefill_ckpt:
                        tile += jnp.where(
                            tile_in_rank >= ckpt_tile_in_rank, shadow_shift, 0
                        )
                    source_offset = tile_in_rank * cfg.tile_size
                    real_size = jnp.minimum(source_rows - source_offset, cfg.tile_size)
                    query_row = source_query_row + source_offset
                    return _set_tile(
                        tile_arrays,
                        tile,
                        source_physical_row,
                        source_offset,
                        query_row,
                        real_size,
                    )

                tile_arrays = jax.lax.fori_loop(
                    0,
                    source_num_tiles,
                    _emit_tile,
                    tile_arrays,
                )
                next_tile_cursor = tile_cursor + source_num_tiles
                if has_prefill_ckpt:
                    next_tile_cursor += shadow_shift
                return next_tile_cursor, tile_arrays, tile_ckpt_mode

            (
                tile_end,
                (
                    tile_stage,
                    tile_row,
                    tile_req,
                    tile_query,
                    tile_size,
                    tile_first,
                    tile_last,
                ),
                tile_ckpt_mode,
            ) = jax.lax.fori_loop(
                0,
                pcp_size,
                _emit_rank_tiles,
                (
                    tile_begin,
                    (
                        inner_state.tile_stage,
                        inner_state.tile_row_in_stage,
                        inner_state.tile_request_id,
                        inner_state.tile_query_row_start,
                        inner_state.tile_num_tokens,
                        inner_state.tile_is_first,
                        inner_state.tile_is_last,
                    ),
                    inner_state.tile_ckpt_mode,
                ),
            )
            num_stage_tiles = tile_end - tile_begin
            stage_num_tiles = inner_state.stage_num_tiles.at[stage].set(num_stage_tiles)

            stage_row_ends = request_rank_starts + consumed + valid_rows
            next_state = dataclasses.replace(
                inner_state,
                active_stages=stage + 1,
                active_tiles=tile_end,
                rank_active_row_end=jnp.maximum(
                    inner_state.rank_active_row_end,
                    stage_row_ends,
                ),
                request_id=request_id,
                query_row_start=query_rows,
                num_tokens=num_tokens,
                rank_row_start=rank_rows,
                rank_valid_rows=rank_valid,
                rank_recv_start=rank_recv,
                first_tile=first_tile,
                stage_num_tiles=stage_num_tiles,
                tile_stage=tile_stage,
                tile_row_in_stage=tile_row,
                tile_request_id=tile_req,
                tile_query_row_start=tile_query,
                tile_num_tokens=tile_size,
                tile_is_first=tile_first,
                tile_is_last=tile_last,
                tile_ckpt_mode=tile_ckpt_mode,
            )
            return window + round_size, consumed + valid_rows, next_state

        _, _, state = jax.lax.while_loop(
            _windows_pending,
            _emit_window,
            (initial_window, initial_consumed, state),
        )
        return dataclasses.replace(
            state,
            request_index=req + 1,
            rank_row_offsets=next_rank_offsets,
        )

    result = jax.lax.while_loop(_requests_pending, _emit_request, initial)
    has_initial_state = request_absolute_starts > 0

    num_z_out_blocks = num_projection_out_blocks - num_qkv_out_blocks
    projection_catchup_count = jnp.zeros(
        (max_stages, pcp_size),
        dtype=int_dtype,
    )
    projection_catchup_start = jnp.zeros(
        (max_stages, pcp_size),
        dtype=int_dtype,
    )
    projection_work_offset = jnp.zeros(
        (max_stages, pcp_size),
        dtype=int_dtype,
    )

    def _plan_projection_catchup(stage, carry):
        (cumulative_catchup, catchup_starts, catchup_counts, cumulative_after_stage) = (
            carry
        )
        stage_row_end = result.rank_row_start[stage] + result.rank_valid_rows[stage]
        required_token_blocks = pl.cdiv(
            stage_row_end,
            projection_token_block_size,
        )
        # Token block zero's QKV is projected in the kernel prologue.  The
        # overlapped queue then contains Z for block zero followed by all QKVZ
        # output blocks for each later token block.  The stage may launch its
        # QKV communication only after that queue reaches the final QKV block
        # covering its live source rows.
        required_work = jnp.where(
            required_token_blocks <= 1,
            0,
            num_z_out_blocks
            + (required_token_blocks - 2) * num_projection_out_blocks
            + num_qkv_out_blocks,
        )
        # Stage zero launches before the pipeline.  Every later stage launches
        # from the preceding stage's first-tile prologue so its communication
        # can overlap that entire GDN stage.
        previous_stage = jnp.maximum(stage - 1, 0)
        launch_tile = jnp.where(
            stage == 0,
            0,
            result.first_tile[previous_stage],
        )
        work_before_stage = launch_tile + cumulative_catchup
        catchup = jnp.maximum(required_work - work_before_stage, 0)
        cumulative_catchup += catchup
        catchup_starts = catchup_starts.at[stage].set(work_before_stage)
        catchup_counts = catchup_counts.at[stage].set(catchup)
        cumulative_after_stage = cumulative_after_stage.at[stage].set(
            cumulative_catchup
        )
        return (
            cumulative_catchup,
            catchup_starts,
            catchup_counts,
            cumulative_after_stage,
        )

    (
        projection_work_offset_end,
        projection_catchup_start,
        projection_catchup_count,
        cumulative_after_stage,
    ) = jax.lax.fori_loop(
        0,
        result.active_stages,
        _plan_projection_catchup,
        (
            jnp.zeros((pcp_size,), dtype=int_dtype),
            projection_catchup_start,
            projection_catchup_count,
            projection_work_offset,
        ),
    )

    def _set_body_projection_offset(stage, work_offsets):
        # Before stage ``s`` computes its first tile, catch-up for stage
        # ``s + 1`` has already run in the body prologue.  Stage zero also
        # includes the pre-pipeline catch-up for itself.
        latest_launched_stage = jnp.minimum(
            stage + 1,
            result.active_stages - 1,
        )
        return work_offsets.at[stage].set(cumulative_after_stage[latest_launched_stage])

    projection_work_offset = jax.lax.fori_loop(
        0,
        result.active_stages,
        _set_body_projection_offset,
        projection_work_offset,
    )

    gdn_metadata = memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=result.active_tiles,
        p_id_to_s_idx=result.tile_request_id,
        p_id_to_r_base=result.tile_query_row_start,
        p_id_to_r_size=result.tile_num_tokens,
        p_id_is_first_tile=result.tile_is_first,
        p_id_is_last_tile=result.tile_is_last,
        s_idx_has_initial_state=has_initial_state,
        s_idx_to_state_indices=state_indices,
        s_idx_to_read_offset=jnp.zeros_like(state_indices),
    )
    stage_metadata = PcpStageMetadata(
        num_stages=result.active_stages,
        rank_active_row_end=result.rank_active_row_end,
        request_id=result.request_id,
        query_row_start=result.query_row_start,
        num_tokens=result.num_tokens,
        rank_row_start=result.rank_row_start,
        rank_valid_rows=result.rank_valid_rows,
        rank_recv_start=result.rank_recv_start,
        first_tile=result.first_tile,
        num_tiles=result.stage_num_tiles,
        tile_stage=result.tile_stage,
        tile_row_in_stage=result.tile_row_in_stage,
        projection_catchup_start=projection_catchup_start,
        projection_catchup_count=projection_catchup_count,
        projection_work_offset=projection_work_offset,
        projection_work_offset_end=projection_work_offset_end,
        tile_ckpt_mode=result.tile_ckpt_mode,
    )
    return gdn_metadata, stage_metadata


def _build_vectorized_metadata(
    cfg: config.GDNConfig,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    start_seq: jax.Array,
    end_seq: jax.Array,
    *,
    token_owner_starts: jax.Array,
    request_absolute_starts: jax.Array,
    pcp_size: int,
    comm_chunk_size: int,
    projection_token_block_size: int,
    num_qkv_out_blocks: int,
    num_projection_out_blocks: int,
    prefill_ckpt_offsets: jax.Array | None,
    max_stages: int,
    max_tiles: int,
) -> tuple[memory_ref.MetadataRef, PcpStageMetadata]:
    """Build the loop builder's arrays with no while loops.

    Stage ``s`` belongs to the first request whose running window count
    exceeds ``s``. A compare-all search finds it: the default scan search
    lowers to a while loop. Rank rows are differences of
    ``_rank_token_count_before``. A rank slot holds at most
    ``cdiv(comm_chunk_size, tile_size)`` tiles plus one checkpoint shadow, so
    one drop-mode scatter writes every tile: a tile goes to its slot's first
    tile plus its index in the slot, shifted past the shadow; candidates past
    the slot's tiles target ``max_tiles`` and are dropped. The projection
    catch-up carry is a running maximum of each stage's deficit. Entries past
    the active prefixes stay zero, as in the loop builder.
    """
    int_dtype = jnp.int32
    max_num_seqs = state_indices.size
    round_size = pcp_size * comm_chunk_size
    tile_size = cfg.tile_size
    ranks = jnp.arange(pcp_size, dtype=int_dtype)

    def rank_rows_before(position: jax.Array) -> jax.Array:
        return _rank_token_count_before(
            position[..., None],
            ranks,
            pcp_size=pcp_size,
            comm_chunk_size=comm_chunk_size,
        )

    # Requests [0, end_seq) own rank rows in order; the live ones from
    # start_seq on own one stage per owner round they overlap.
    seq = jnp.arange(max_num_seqs, dtype=int_dtype)
    query_begin = query_start_loc[:-1]
    query_end = query_start_loc[1:]
    query_len = query_end - query_begin
    owner_end = token_owner_starts + query_len
    emits = (seq >= start_seq) & (seq < end_seq) & (query_len > 0)
    rank_counts = rank_rows_before(owner_end) - rank_rows_before(token_owner_starts)
    request_rank_starts = jnp.cumsum(rank_counts, axis=0, dtype=int_dtype) - rank_counts
    first_round = token_owner_starts // round_size
    num_windows = jnp.where(emits, pl.cdiv(owner_end, round_size) - first_round, 0)
    windows_through = jnp.cumsum(num_windows, dtype=int_dtype)
    num_stages = windows_through[-1]

    stage_ids = jnp.arange(max_stages, dtype=int_dtype)
    stage_valid = stage_ids < num_stages
    live = stage_valid[:, None]
    req = jnp.minimum(
        jnp.searchsorted(
            windows_through, stage_ids, side="right", method="compare_all"
        ),
        max_num_seqs - 1,
    ).astype(int_dtype)
    # Each stage's request fields, read with one row gather.
    request_fields = [
        query_begin,
        query_end,
        token_owner_starts,
        owner_end,
        first_round + num_windows - windows_through,
    ]
    if prefill_ckpt_offsets is not None:
        request_fields.append(prefill_ckpt_offsets)
    num_fields = len(request_fields)
    stage_fields = jnp.concatenate(
        [jnp.stack(request_fields, axis=1), request_rank_starts], axis=1
    )[req]
    req_query_begin, req_query_end, req_owner_begin, req_owner_end = (
        stage_fields[:, field] for field in range(4)
    )
    window = (stage_fields[:, 4] + stage_ids) * round_size
    segment_begin = jnp.maximum(window, req_owner_begin)
    segment_end = jnp.minimum(window + round_size, req_owner_end)
    rows_before_segment = rank_rows_before(segment_begin)
    valid_rows = jnp.where(live, rank_rows_before(segment_end) - rows_before_segment, 0)
    rank_row_start = jnp.where(
        live,
        stage_fields[:, num_fields:]
        + rows_before_segment
        - rank_rows_before(req_owner_begin),
        0,
    )
    stage_query_begin = jnp.where(
        stage_valid, req_query_begin + segment_begin - req_owner_begin, 0
    )
    slot_query_row = (
        stage_query_begin[:, None]
        + jnp.cumsum(valid_rows, axis=1, dtype=int_dtype)
        - valid_rows
    )
    num_real_tiles = pl.cdiv(valid_rows, tile_size)

    ckpt = None
    shadow_shift = jnp.zeros_like(valid_rows)
    if prefill_ckpt_offsets is not None:
        ckpt = _slot_checkpoints(
            stage_fields[:, num_fields - 1],
            req_query_begin,
            req_query_end,
            slot_query_row,
            valid_rows,
            tile_size=tile_size,
        )
        shadow_shift = ckpt.needs_shadow.astype(int_dtype)

    slot_tiles = (num_real_tiles + shadow_shift).reshape(-1)
    slot_first_tile = (jnp.cumsum(slot_tiles, dtype=int_dtype) - slot_tiles).reshape(
        max_stages, pcp_size
    )
    stage_num_tiles = jnp.sum(
        slot_tiles.reshape(max_stages, pcp_size), axis=1, dtype=int_dtype
    )
    first_tile = jnp.where(stage_valid, slot_first_tile[:, 0], 0)

    # One row per tile: stage, row in stage, request, query row, tokens,
    # first, last and, with checkpoints, the checkpoint action.
    tile_in_rank = jnp.arange(pl.cdiv(comm_chunk_size, tile_size), dtype=int_dtype)
    source_offset = tile_in_rank * tile_size
    real_tile = slot_first_tile[..., None] + tile_in_rank
    real_query_row = slot_query_row[..., None] + source_offset
    real_num_tokens = jnp.minimum(valid_rows[..., None] - source_offset, tile_size)
    real_columns = [
        stage_ids[:, None, None],
        (ranks * comm_chunk_size)[:, None] + source_offset,
        req[:, None, None],
        real_query_row,
        real_num_tokens,
        real_query_row == req_query_begin[:, None, None],
        real_query_row + real_num_tokens == req_query_end[:, None, None],
    ]
    if ckpt is not None:
        ckpt_tile = ckpt.tile_in_rank[..., None]
        real_tile += jnp.where(tile_in_rank >= ckpt_tile, shadow_shift[..., None], 0)
        exports = jnp.logical_and(
            ckpt.needs_export[..., None], tile_in_rank == ckpt_tile
        )
        real_columns.append(jnp.where(exports, PREFILL_CKPT_EXPORT, PREFILL_CKPT_NONE))
    real_tile = jnp.where(
        tile_in_rank < num_real_tiles[..., None], real_tile, max_tiles
    )
    tile_ids = [real_tile.reshape(-1)]
    tile_rows = [_stack_columns(real_columns, real_tile.shape)]
    if ckpt is not None:
        shadow_tile = jnp.where(
            ckpt.needs_shadow, slot_first_tile + ckpt.tile_in_rank, max_tiles
        )
        shadow_num_tokens = ckpt.row - ckpt.query_row
        shadow_columns = [
            stage_ids[:, None],
            ranks * comm_chunk_size + ckpt.tile_in_rank * tile_size,
            req[:, None],
            ckpt.query_row,
            shadow_num_tokens,
            ckpt.query_row == req_query_begin[:, None],
            ckpt.query_row + shadow_num_tokens == req_query_end[:, None],
            PREFILL_CKPT_SHADOW,
        ]
        tile_ids.append(shadow_tile.reshape(-1))
        tile_rows.append(_stack_columns(shadow_columns, shadow_tile.shape))
    tile_table = (
        jnp.zeros((max_tiles, tile_rows[0].shape[1]), dtype=int_dtype)
        .at[jnp.concatenate(tile_ids)]
        .set(jnp.concatenate(tile_rows), mode="drop")
    )

    # Catch-up carry: C_s = max(C_{s-1}, required_s - launch_s), C_{-1} = 0.
    stage_row_end = rank_row_start + valid_rows
    required_token_blocks = pl.cdiv(stage_row_end, projection_token_block_size)
    num_z_out_blocks = num_projection_out_blocks - num_qkv_out_blocks
    required_work = jnp.where(
        required_token_blocks <= 1,
        0,
        num_z_out_blocks
        + (required_token_blocks - 2) * num_projection_out_blocks
        + num_qkv_out_blocks,
    )
    launch_tile = jnp.concatenate([jnp.zeros((1,), int_dtype), first_tile[:-1]])
    catchup_through = jnp.where(
        live,
        jnp.maximum(jax.lax.cummax(required_work - launch_tile[:, None], axis=0), 0),
        0,
    )
    catchup_before = jnp.concatenate(
        [jnp.zeros((1, pcp_size), int_dtype), catchup_through[:-1]], axis=0
    )
    latest_launched = jnp.where(
        (stage_ids + 1 < num_stages)[:, None],
        jnp.concatenate([catchup_through[1:], catchup_through[-1:]], axis=0),
        catchup_through,
    )

    gdn_metadata = memory_ref.MetadataRef.create(
        cfgs=cfg,
        num_tiles=jnp.sum(stage_num_tiles, dtype=int_dtype),
        p_id_to_s_idx=tile_table[:, 2],
        p_id_to_r_base=tile_table[:, 3],
        p_id_to_r_size=tile_table[:, 4],
        p_id_is_first_tile=tile_table[:, 5].astype(jnp.bool_),
        p_id_is_last_tile=tile_table[:, 6].astype(jnp.bool_),
        s_idx_has_initial_state=request_absolute_starts > 0,
        s_idx_to_state_indices=state_indices,
        s_idx_to_read_offset=jnp.zeros_like(state_indices),
    )
    stage_metadata = PcpStageMetadata(
        num_stages=num_stages,
        rank_active_row_end=jnp.max(stage_row_end, axis=0, initial=0),
        request_id=jnp.where(stage_valid, req, 0),
        query_row_start=stage_query_begin,
        num_tokens=jnp.sum(valid_rows, axis=1, dtype=int_dtype),
        rank_row_start=rank_row_start,
        rank_valid_rows=valid_rows,
        rank_recv_start=jnp.where(live, ranks * comm_chunk_size, 0),
        first_tile=first_tile,
        num_tiles=stage_num_tiles,
        tile_stage=tile_table[:, 0],
        tile_row_in_stage=tile_table[:, 1],
        projection_catchup_start=jnp.where(
            live, launch_tile[:, None] + catchup_before, 0
        ),
        projection_catchup_count=jnp.where(live, catchup_through - catchup_before, 0),
        projection_work_offset=jnp.where(live, latest_launched, 0),
        projection_work_offset_end=jnp.max(catchup_through, axis=0),
        tile_ckpt_mode=None if ckpt is None else tile_table[:, 7],
    )
    return gdn_metadata, stage_metadata


class _SlotCheckpoints(NamedTuple):
    """Where each stage's checkpoint row falls in its [stage, rank] slots."""

    row: jax.Array
    tile_in_rank: jax.Array
    query_row: jax.Array
    needs_shadow: jax.Array
    needs_export: jax.Array


def _slot_checkpoints(
    offsets: jax.Array,
    query_begin: jax.Array,
    query_end: jax.Array,
    slot_query_row: jax.Array,
    valid_rows: jax.Array,
    *,
    tile_size: int,
) -> _SlotCheckpoints:
    """The loop builder's per-slot checkpoint tests, for all slots at once.

    A slot holds checkpoint row R when R - 1 is one of its rows. R splits
    the tile holding R - 1 with a shadow unless that tile ends at R, in
    which case the tile exports the checkpoint.
    """
    row = jnp.where(
        prefill_ckpt_offset_is_valid(offsets, query_end - query_begin),
        query_begin + offsets,
        -1,
    )[:, None]
    holds = jnp.logical_and(slot_query_row < row, row <= slot_query_row + valid_rows)
    tile_in_rank = (row - 1 - slot_query_row) // tile_size
    source_offset = tile_in_rank * tile_size
    ends_at_row = (
        slot_query_row + jnp.minimum(source_offset + tile_size, valid_rows) == row
    )
    return _SlotCheckpoints(
        row=row,
        tile_in_rank=tile_in_rank,
        query_row=slot_query_row + source_offset,
        needs_shadow=jnp.logical_and(holds, jnp.logical_not(ends_at_row)),
        needs_export=jnp.logical_and(holds, ends_at_row),
    )


def _stack_columns(columns: list, shape: tuple[int, ...]) -> jax.Array:
    """Broadcast each column to ``shape`` and stack them as int32 rows."""
    return jnp.stack(
        [jnp.broadcast_to(column, shape).astype(jnp.int32) for column in columns],
        axis=-1,
    ).reshape(-1, len(columns))
