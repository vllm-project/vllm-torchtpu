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
"""Stage-entry metadata and coordinate mapping helpers for PCP streaming RPA."""

import typing

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.schedule import (
    _reshape_metadata_page_indices_jax,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.wrapper import (
    PCP_AXIS_NAME,
    KVLayout,
    _build_writeback_segment_descriptors,
    _compute_cache_owner_and_slot_ids_for_rows,
    _compute_pcp_kv_writeback_mapping,
    _compute_pcp_local_query_row_mapping,
    _compute_pcp_rank_major_query_row_mapping_from_metadata,
    _PCPQueryRowMapping,
    _select_replicated_shard_for_pcp_rank,
)

# Distinct negative segment sentinels ensure padded query rows (-1) never match
# active request IDs (>= 0) or inactive/unwritten KV slots (-2) during Splash
# segment equality checks (q_seg == kv_seg).
_PADDED_QUERY_SEGMENT_ID = -1
_INACTIVE_KV_SEGMENT_ID = -2

# Streaming group size in virtual pages (128 vpages = 256K tokens at
# page_size=256, pcp_size=8), chosen from TPU v7x bring-up measurements to
# balance gathered HBM scratch volume against online-LSE merge overhead.
PCP_STREAMING_RPA_VPAGE_GROUP_SIZE = 128

# Static single-group virtual-page capacities ("rungs") dispatched without LSE
# residuals (save_residuals=False) when num_active_vpages fits a rung. Rung 96
# avoids stepping straight from 64 to 128 on ~192K chunks; contexts above 512
# active vpages stream 128-vpage groups with online LSE merges.
PCP_STREAMING_RPA_SINGLE_GROUP_RUNGS = (32, 64, 96, 128, 256, 512)


def _supports_single_group_rung_ladder(vpage_group_size: int) -> bool:
    """Return whether vpage_group_size supports the single-group rung ladder."""
    max_rung = max(PCP_STREAMING_RPA_SINGLE_GROUP_RUNGS)
    return (
        vpage_group_size == PCP_STREAMING_RPA_VPAGE_GROUP_SIZE
        and max_rung % vpage_group_size == 0
    )


def _get_pcp_rank_without_axis_index(pcp_axis_name: str, pcp_size: int) -> jax.Array:
    """Select this PCP rank scalar from arange(pcp_size) without axis_index."""
    ranks = jnp.arange(pcp_size, dtype=jnp.int32)
    return _select_replicated_shard_for_pcp_rank(
        ranks, pcp_axis_name, pcp_size, axis=0
    )[0]


class PCPStageConfig(typing.NamedTuple):
    """Static per-stage PCP geometry and layout parameters."""

    local_tokens: int
    local_kv_cache_num_blocks: int
    page_size: int
    pcp_size: int
    interleave_size: int
    vpage_group_size: int = PCP_STREAMING_RPA_VPAGE_GROUP_SIZE
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE
    pcp_axis_name: str = PCP_AXIS_NAME


class PCPStageMetadata(typing.NamedTuple):
    """Replicated batch metadata tensors consumed by stage-plan construction."""

    kv_lens: jax.Array
    page_indices: jax.Array
    cu_q_lens: jax.Array
    distribution: jax.Array


class _MisalignedWritebackWindow(typing.NamedTuple):
    """Routing source rows and local cache slots for one KV writeback window."""

    source_rows: jax.Array
    valid_rows: jax.Array
    slot_ids: jax.Array
    writeback_count: jax.Array
    max_writeback_count: jax.Array


class PCPStagePlan(typing.NamedTuple):
    """Per-PCP-rank stage plan built per attention call inside shard_map.

    The ``sorted_*`` arrays hold one entry per block-table slot, active
    virtual pages first, padded with inactive entries to a whole number of
    virtual-page groups. ``pcp_rank`` and window-0 routing rows are computed
    once and reused by writeback and overflow helpers.
    """

    segment_descriptors: jax.Array
    num_segments: jax.Array
    sorted_block_ids: jax.Array
    sorted_seg_ids: jax.Array
    sorted_vpage_valid_tokens: jax.Array
    num_active_vpages: jax.Array
    q_seg_ids: jax.Array
    q_sequence: jax.Array
    needs_reroute: jax.Array
    window0_source_rows: jax.Array
    window0_valid_rows: jax.Array
    max_writeback_count: jax.Array
    block_tables: jax.Array
    pcp_rank: jax.Array


def _compute_misaligned_writeback_window(
    metadata: PCPStageMetadata,
    block_tables: jax.Array,
    cache_rank: int | jax.Array,
    config: PCPStageConfig,
    window_offset: int | jax.Array = 0,
) -> _MisalignedWritebackWindow:
    """Compute source rows and cache slots for one misaligned writeback window."""
    local_tokens = config.local_tokens
    pcp_size = config.pcp_size
    rank_major_query_rows = _compute_pcp_rank_major_query_row_mapping_from_metadata(
        metadata.kv_lens,
        metadata.cu_q_lens,
        metadata.distribution,
        local_padded_tokens=local_tokens,
        pcp_size=pcp_size,
        interleave_size=config.interleave_size,
    )
    writeback_mapping = _compute_pcp_kv_writeback_mapping(
        rank_major_query_rows,
        block_tables,
        local_kv_cache_num_blocks=config.local_kv_cache_num_blocks,
        page_size=config.page_size,
        pcp_size=pcp_size,
        interleave_size=config.interleave_size,
    )
    cache_rank_i32 = jnp.asarray(cache_rank, dtype=jnp.int32)
    window_offset_i32 = jnp.asarray(window_offset, dtype=jnp.int32)
    rel_offsets = writeback_mapping.capture_offsets - window_offset_i32
    in_window = jnp.logical_and(
        writeback_mapping.cache_owner_ranks == cache_rank_i32,
        jnp.logical_and(rel_offsets >= 0, rel_offsets < local_tokens),
    )
    offsets = jnp.where(in_window, rel_offsets, local_tokens)

    num_rows = pcp_size * local_tokens
    rows = jnp.where(in_window, jnp.arange(num_rows, dtype=jnp.int32), -1)
    source_rows = jnp.full((local_tokens,), -1, dtype=jnp.int32)
    source_rows = source_rows.at[offsets].set(rows, mode="drop")

    slots = jnp.where(in_window, writeback_mapping.cache_local_slot_ids, -1)
    slot_ids = jnp.full((local_tokens,), -1, dtype=jnp.int32)
    slot_ids = slot_ids.at[offsets].set(slots, mode="drop")

    writeback_count = jnp.clip(
        writeback_mapping.writeback_counts[cache_rank_i32] - window_offset_i32,
        0,
        local_tokens,
    )
    max_writeback_count = jnp.max(writeback_mapping.writeback_counts)
    return _MisalignedWritebackWindow(
        source_rows=jnp.clip(source_rows, 0, num_rows - 1),
        valid_rows=source_rows >= 0,
        slot_ids=slot_ids,
        writeback_count=writeback_count,
        max_writeback_count=max_writeback_count,
    )


def _compute_aligned_writeback_window(
    local_query_rows: _PCPQueryRowMapping,
    block_tables: jax.Array,
    config: PCPStageConfig,
) -> _MisalignedWritebackWindow:
    """Compute cache slots and counts when query ownership aligns with cache rank."""
    _, slot_ids = _compute_cache_owner_and_slot_ids_for_rows(
        local_query_rows.absolute_positions,
        local_query_rows.request_indices,
        local_query_rows.is_valid,
        block_tables,
        local_kv_cache_num_blocks=config.local_kv_cache_num_blocks,
        page_size=config.page_size,
        pcp_size=config.pcp_size,
        interleave_size=config.interleave_size,
    )
    writeback_count = jnp.sum(
        local_query_rows.is_valid.astype(jnp.int32), dtype=jnp.int32
    )
    return _MisalignedWritebackWindow(
        source_rows=jnp.arange(config.local_tokens, dtype=jnp.int32),
        valid_rows=local_query_rows.is_valid,
        slot_ids=slot_ids,
        writeback_count=writeback_count,
        max_writeback_count=writeback_count,
    )


def _validate_stage_config(config: PCPStageConfig) -> None:
    """Validate positive dimensions and page/interleave alignment on PCPStageConfig."""
    for name, value in (
        ("local_tokens", config.local_tokens),
        ("local_kv_cache_num_blocks", config.local_kv_cache_num_blocks),
        ("page_size", config.page_size),
        ("pcp_size", config.pcp_size),
        ("interleave_size", config.interleave_size),
        ("vpage_group_size", config.vpage_group_size),
    ):
        if value <= 0:
            msg = f"{name} must be positive."
            raise ValueError(msg)
    if config.interleave_size > config.page_size or (
        config.page_size % config.interleave_size != 0
    ):
        msg = (
            "PCP slot id reconstruction requires page_size to be divisible "
            f"by interleave_size: {config.page_size=} {config.interleave_size=}."
        )
        raise NotImplementedError(msg)


def _sort_and_pad_active_vpages(
    block_tables: jax.Array,
    req_active: jax.Array,
    req_vpages: jax.Array,
    total_kv_lens: jax.Array,
    config: PCPStageConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort active virtual pages ahead of inactive entries and pad to whole groups."""
    max_num_seqs, max_vpages_per_req = block_tables.shape
    virtual_page_size = config.page_size * config.pcp_size
    req_ids = lax.broadcasted_iota(jnp.int32, (max_num_seqs,), 0)
    vpage_iota = lax.broadcasted_iota(jnp.int32, (max_num_seqs, max_vpages_per_req), 1)
    vpage_valid = jnp.logical_and(req_active[:, None], vpage_iota < req_vpages[:, None])
    vpage_seg = jnp.where(
        vpage_valid,
        jnp.broadcast_to(req_ids[:, None], (max_num_seqs, max_vpages_per_req)),
        _INACTIVE_KV_SEGMENT_ID,
    )
    flat_active = vpage_valid.reshape(-1)
    _, sorted_block_ids, sorted_seg_ids, sorted_vpage_iota = lax.sort(
        (
            (~flat_active).astype(jnp.int32),
            block_tables.reshape(-1),
            vpage_seg.reshape(-1),
            vpage_iota.reshape(-1),
        ),
        num_keys=1,
        is_stable=True,
    )
    sorted_block_ids = jnp.where(sorted_seg_ids >= 0, sorted_block_ids, 0)
    sorted_kv_lens = total_kv_lens[jnp.clip(sorted_seg_ids, 0, max_num_seqs - 1)]
    sorted_vpage_valid_tokens = jnp.where(
        sorted_seg_ids >= 0,
        jnp.clip(
            sorted_kv_lens - sorted_vpage_iota * virtual_page_size,
            0,
            virtual_page_size,
        ),
        0,
    )
    pad_unit = (
        max(config.vpage_group_size, *PCP_STREAMING_RPA_SINGLE_GROUP_RUNGS)
        if _supports_single_group_rung_ladder(config.vpage_group_size)
        else config.vpage_group_size
    )
    group_pad = (0, (-flat_active.shape[0]) % pad_unit)
    return (
        jnp.pad(sorted_block_ids, group_pad),
        jnp.pad(sorted_seg_ids, group_pad, constant_values=_INACTIVE_KV_SEGMENT_ID),
        jnp.pad(sorted_vpage_valid_tokens, group_pad),
        jnp.sum(flat_active, dtype=jnp.int32),
    )


def build_pcp_local_stage_plan(
    metadata: PCPStageMetadata,
    *,
    config: PCPStageConfig,
) -> PCPStagePlan:
    """Build the local PCP rank's stage plan inside shard_map."""
    _validate_stage_config(config)

    meta_i32 = PCPStageMetadata(
        kv_lens=jnp.asarray(metadata.kv_lens, dtype=jnp.int32),
        page_indices=jnp.asarray(metadata.page_indices, dtype=jnp.int32),
        cu_q_lens=jnp.asarray(metadata.cu_q_lens, dtype=jnp.int32),
        distribution=jnp.asarray(metadata.distribution, dtype=jnp.int32),
    )
    max_num_seqs = int(meta_i32.kv_lens.shape[0])
    block_tables = jnp.mod(
        _reshape_metadata_page_indices_jax(meta_i32.page_indices, max_num_seqs),
        jnp.asarray(config.local_kv_cache_num_blocks, dtype=jnp.int32),
    )
    virtual_page_size = config.page_size * config.pcp_size

    active_reqs = jnp.clip(meta_i32.distribution[2], 0, max_num_seqs)
    req_ids = lax.broadcasted_iota(jnp.int32, (max_num_seqs,), 0)
    q_starts = meta_i32.cu_q_lens[:max_num_seqs]
    q_len_raw = meta_i32.cu_q_lens[1 : max_num_seqs + 1] - q_starts
    req_active = jnp.logical_and(req_ids < active_reqs, q_len_raw > 0)
    q_lens = jnp.where(req_active, q_len_raw, 0)
    total_kv_lens = jnp.where(req_active, meta_i32.kv_lens[:max_num_seqs], 0)
    hist_tokens = jnp.maximum(total_kv_lens - q_lens, 0)

    cycle = config.pcp_size * config.interleave_size
    needs_reroute = jnp.any(
        jnp.logical_and(req_active, jnp.mod(hist_tokens - q_starts, cycle) != 0)
    )
    pcp_rank = _get_pcp_rank_without_axis_index(config.pcp_axis_name, config.pcp_size)
    local_query_rows = _compute_pcp_local_query_row_mapping(
        q_lens,
        jnp.where(req_active, q_starts, 0),
        hist_tokens,
        local_padded_tokens=config.local_tokens,
        pcp_size=config.pcp_size,
        pcp_rank=pcp_rank,
        interleave_size=config.interleave_size,
    )
    window0 = lax.cond(
        needs_reroute,
        lambda _: _compute_misaligned_writeback_window(
            meta_i32, block_tables, pcp_rank, config, window_offset=0
        ),
        lambda _: _compute_aligned_writeback_window(
            local_query_rows, block_tables, config
        ),
        operand=None,
    )
    # Within one rank's local_tokens window, each contiguous interleave chunk
    # starts at most one writeback segment, and each request can split at its
    # leading and trailing chunk boundaries (+2 per request).
    segment_cap = min(
        config.local_tokens,
        (config.local_tokens + config.interleave_size - 1) // config.interleave_size
        + 2 * max_num_seqs,
    )
    segment_descriptors, num_segments = _build_writeback_segment_descriptors(
        window0.slot_ids,
        window0.writeback_count,
        max_segments=segment_cap,
        kv_layout=config.kv_layout,
        page_size=config.page_size,
    )

    req_vpages = jnp.where(
        req_active,
        (total_kv_lens + virtual_page_size - 1) // virtual_page_size,
        0,
    )
    req_vpage_starts = jnp.cumsum(req_vpages, axis=0) - req_vpages
    safe_q_req = jnp.clip(local_query_rows.request_indices, 0, max_num_seqs - 1)
    q_sequence = jnp.where(
        local_query_rows.is_valid,
        req_vpage_starts[safe_q_req] * virtual_page_size
        + local_query_rows.absolute_positions,
        -1,
    )
    q_seg_ids = jnp.where(
        local_query_rows.is_valid,
        local_query_rows.request_indices,
        _PADDED_QUERY_SEGMENT_ID,
    )
    (
        sorted_block_ids,
        sorted_seg_ids,
        sorted_vpage_valid_tokens,
        num_active_vpages,
    ) = _sort_and_pad_active_vpages(
        block_tables, req_active, req_vpages, total_kv_lens, config
    )
    return PCPStagePlan(
        segment_descriptors=segment_descriptors,
        num_segments=num_segments,
        sorted_block_ids=sorted_block_ids,
        sorted_seg_ids=sorted_seg_ids,
        sorted_vpage_valid_tokens=sorted_vpage_valid_tokens,
        num_active_vpages=num_active_vpages,
        q_seg_ids=q_seg_ids,
        q_sequence=q_sequence,
        needs_reroute=needs_reroute,
        window0_source_rows=window0.source_rows,
        window0_valid_rows=window0.valid_rows,
        max_writeback_count=window0.max_writeback_count,
        block_tables=block_tables,
        pcp_rank=pcp_rank,
    )
