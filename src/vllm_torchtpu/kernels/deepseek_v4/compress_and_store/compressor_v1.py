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
"""DeepSeek V4 Compressor Layer forward pass implementation."""

import jax
import jax.numpy as jnp

import vllm_torchtpu.kernels.deepseek_v4.compress_and_store.config as config
import vllm_torchtpu.kernels.deepseek_v4.compress_and_store.kernel as compress_kernel
import vllm_torchtpu.kernels.deepseek_v4.compress_and_store.proj_and_save_state as proj_kernel  # noqa: E501


def block_table_row_stride(block_table: jax.Array, num_reqs: int) -> int:
    """Per-request row stride of a flattened [num_reqs * max_blocks] table."""
    assert block_table.ndim == 1
    assert block_table.shape[0] % num_reqs == 0
    return block_table.shape[0] // num_reqs


def derive_metadata(
    positions: jax.Array,
    block_table: jax.Array,
    query_start_loc: jax.Array,
    kv_block_table: jax.Array,
    cache: jax.Array,
    compress_ratio: int,
    state_block_size: int,
    head_dim: int,
    overlap: bool,
    cos_sin: jax.Array | None,
    state_cache: jax.Array | None = None,
    seq_along_lane: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Derives token_to_req_indices, slot_mapping_slots, and kv_slot_mapping.

    The page geometry is taken from ``config.Configs`` keyed on
    ``cache.shape[1]`` (compressed KV) and ``state_cache.shape[1]`` (state),
    which is the same derivation ``compress_norm_rope_store`` and
    ``proj_and_save_state`` use. It must not be recomputed from a separate model
    here: the three only agree for CSA, and diverge by 2x (HCA) and 4x (indexer)
    otherwise, which silently scatters state and compressed-KV writes across the
    wrong pages.

    Args:
      positions: [num_tokens]. Logical position of each token in its request.
      block_table: [num_reqs * max_blocks]. Flattened row-major page table for the
        state cache.
      query_start_loc: [num_reqs + 1]. Cumulative sum of query lengths.
      kv_block_table: [num_reqs * max_kv_blocks]. Flattened row-major page table
        for the compressed KV cache.
      cache: [num_pages, physical_page_size, 4, lanes] uint8, or CSA's
        [num_pages, physical_page_size, 128] int32 NoPE array. The
        compressed-KV buffer; only its shape is read here.
      compress_ratio: Compression ratio (e.g. 4 for CSA, 128 for HCA).
      state_block_size: Block size vLLM used to build ``block_table``. One page
        must be able to hold that many token states; it may hold more with the
        tail rows unused.
      head_dim: Dimensionality of attention heads.
      overlap: Whether to use overlap (CSA path).
      cos_sin: [num_tokens, rope_head_dim] or None. Per-token RoPE cos/sin.
      state_cache: [num_pages, state_page_size, 4, lanes] uint8, or None when the
        state shares ``cache``'s buffer. Only its shape is read here.
      seq_along_lane: ``cache`` is the SEQ_ALONG_LANE indexer array.
    Returns:
      token_to_req_indices: [num_tokens]. Request index for each token.
      slot_mapping_slots: [num_tokens]. Physical row index in the state cache.
      kv_slot_mapping: [num_tokens]. Sub-slot index in the compressed KV cache
        (``// tokens_in_second_minor`` gives the physical row; under
        SEQ_ALONG_LANE it is ``page * SAL_PAGE_SIZE + lane``).
    """
    num_tokens = positions.shape[0]
    rope_head_dim = cos_sin.shape[1] if cos_sin is not None else 0
    state_source = cache if state_cache is None else state_cache

    cfgs = config.Configs.make(
        config.select_mode(head_dim, overlap),
        size_n=num_tokens,
        physical_page_size=cache.shape[1],
        state_physical_page_size=state_source.shape[1],
        state_block_size=state_block_size,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        seq_along_lane=seq_along_lane,
    )
    # Rows per page, rows per token's state, and the KV sub-slot packing.
    page_size = cfgs.state_physical_page_size
    state_rows_per_token = cfgs.state_rows_per_token
    kv_block_size = cfgs.kv_block_size
    kv_stride = cfgs.kv_stride
    kv_page_stride = kv_block_size * kv_stride

    # The block tables are paged at vLLM's state-cache block size, and the
    # kernel indexes a page with `position % state_block_size`, so a page must
    # physically hold that many token states. Fewer is a bug; more is the
    # deliberate slack left when a mode is floored to its peer's page size.
    assert state_block_size <= cfgs.state_page_capacity, (
        f"state cache block_size {state_block_size} overruns the "
        f"{cfgs.dims.mode.value} state cache geometry {state_source.shape}, "
        f"which holds {cfgs.state_page_capacity} token states per page "
    )

    # 2. Map tokens to request indices (Handles Ragged Batch)
    query_lens = jnp.diff(query_start_loc)
    batch_size = query_start_loc.shape[0] - 1
    token_to_req_indices = jnp.repeat(
        jnp.arange(batch_size), query_lens, total_repeat_length=num_tokens
    )
    req = token_to_req_indices

    block_table_stride = block_table_row_stride(block_table, batch_size)
    kv_block_table_stride = block_table_row_stride(kv_block_table, batch_size)

    # 3. State Cache Slot Mapping (Virtual -> Physical)
    state_page_idx = positions // state_block_size
    state_page_offset = positions % state_block_size
    state_page_numbers = block_table[req * block_table_stride + state_page_idx]
    slot_mapping_slots = (
        state_page_numbers * page_size + state_page_offset * state_rows_per_token
    )

    # 4. Compressed KV Cache Slot Mapping (Virtual -> Physical)
    kv_idx = positions // compress_ratio
    kv_page_idx = kv_idx // kv_block_size
    kv_page_offset = kv_idx % kv_block_size

    kv_page_number = kv_block_table[req * kv_block_table_stride + kv_page_idx]

    kv_slot_mapping = kv_page_number * kv_page_stride + kv_page_offset * kv_stride

    is_boundary = ((positions + 1) % compress_ratio) == 0
    kv_slot_mapping = jnp.where(is_boundary, kv_slot_mapping, -1)

    return token_to_req_indices, slot_mapping_slots, kv_slot_mapping


def _get_packing_indices(keep, size):
    order = jnp.nonzero(keep, size=size, fill_value=-1)[0]
    valid = order >= 0
    safe = jnp.where(valid, order, 0)
    return safe, valid


def _pack_array(x, safe, valid, default_value):
    return jnp.where(valid, x[safe], default_value)


def prepare_boundary_batch(
    positions: jax.Array,
    token_to_req_indices: jax.Array,
    kv_slot_mapping: jax.Array,
    is_boundary: jax.Array,
    is_decode_token: jax.Array,
    compress_ratio: int,
    num_reqs: int,
    rope_pack: int = 4,
    cos_sin: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Generates a combined batch of boundary tokens in a single scatter.

    Layout: [ decode_packed (0..K-1) | pad (K..K_aligned-1) |
    prefill_row_tiled (K_aligned..) | pad ]

    Returns:
      Tuple ``(positions, req_indices, kv_slot_mapping, boundary_cos_sin)``.
      ``boundary_cos_sin`` is ``None`` when ``cos_sin`` is ``None``; otherwise
      its pad rows are zero.
    """
    num_tokens = positions.shape[0]
    max_prefill_boundary = num_tokens // compress_ratio + 1 + num_reqs
    packed_size = num_tokens + max_prefill_boundary

    # 1. Get packing indices for all boundary tokens
    safe, valid = _get_packing_indices(is_boundary, packed_size)

    # 2. Pack inputs and the decode mask
    pos = _pack_array(positions, safe, valid, 0)
    req = _pack_array(token_to_req_indices, safe, valid, 0)
    kv = _pack_array(kv_slot_mapping, safe, valid, -1)
    is_decode = _pack_array(is_decode_token, safe, valid, False)

    valid_token = kv >= 0
    is_prefill = valid_token & ~is_decode

    # 3. Calculate row-tiling ONLY for prefill tokens
    row = jnp.where(is_prefill, kv // rope_pack, -1)
    row_shifted = jnp.roll(row, 1)
    starts_row = (row != row_shifted) & is_prefill
    starts_row = starts_row.at[0].set(is_prefill[0])

    tile_index = jnp.cumsum(starts_row.astype(jnp.int32)) - 1

    index = jnp.arange(packed_size)
    run_start = jax.lax.cummax(jnp.where(starts_row, index, 0))
    pos_within_tile = index - run_start

    # 4. Calculate alignment offset for prefill block
    K = jnp.sum(is_decode)
    K_aligned = ((K + 3) // 4) * 4

    # 5. Combine destination indices
    prefill_size = rope_pack * max_prefill_boundary
    output_size = num_tokens + prefill_size

    dest_prefill = K_aligned + tile_index * rope_pack + pos_within_tile
    dest = jnp.where(is_decode, index, dest_prefill)
    dest = jnp.where(valid_token, dest, output_size)

    # 6. Scatter to output once (1D int32 only). Scattering a 2D float32
    # cos_sin buffer with mode="drop" triggers a TPU v7x SparseCore UserFatal
    # halt inside the full DeepSeek-V4 graph at num_tokens=512; scatter the 1D
    # source token indices instead and gather cos_sin once.
    def scatter(default_val, src):
        return (
            jnp.full((output_size,), default_val, dtype=src.dtype)
            .at[dest]
            .set(src, mode="drop")
        )

    boundary_kv = scatter(-1, kv)
    if cos_sin is not None:
        boundary_tok_idx = scatter(0, safe)
        boundary_cos_sin = jnp.where(
            (boundary_kv >= 0)[:, None], cos_sin[boundary_tok_idx], 0.0
        )
    else:
        boundary_cos_sin = None

    return (
        scatter(0, pos),
        scatter(0, req),
        boundary_kv,
        boundary_cos_sin,
    )


def compressor_forward(
    hidden_states: jax.Array,  # [num_tokens, hidden_size] fp32
    wkv_wgate: jax.Array,  # [2*coff*head_dim, hidden_size] fp32
    ape: jax.Array,  # [compress_ratio, coff*head_dim] fp32
    norm_weight: jax.Array,  # [head_dim] fp32
    cos_sin: jax.Array | None,  # [num_tokens, rope_head_dim] fp32
    positions: jax.Array,  # [num_tokens] int
    block_table: jax.Array,  # [num_reqs * max_blocks] int
    query_start_loc: jax.Array,  # [num_reqs + 1] int
    kv_block_table: jax.Array,  # [num_reqs * max_kv_blocks] int
    cache: jax.Array,  # [num_pages, page_size, 4, 128] u8 / CSA [..., 128] i32
    rope_cache: jax.Array | None,  # CSA [num_pages, page_size // 4, 128] int32
    distribution: jax.Array,  # i32[3]
    state_block_size: int,
    head_dim: int,
    compress_ratio: int,
    overlap: bool,
    rms_eps: float,
    quant_block: int,
    state_cache: jax.Array | None = None,  # [num_pages, state_page_size, 4, 128] uint8
    seq_along_lane: bool = False,  # indexer only: `cache` is SEQ_ALONG_LANE
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """Projects, saves state, then compresses and stores the boundary records.

    When ``cos_sin`` is provided, row ``t`` must hold the FP32 cos/sin values
    for the block-start position ``(positions[t] // compress_ratio) *
    compress_ratio`` (not raw ``positions[t]``), matching the compressed-block
    RoPE position the kernel applies.
    """
    num_tokens = positions.shape[0]
    num_reqs = query_start_loc.shape[0] - 1
    shares_buffer = state_cache is None

    token_to_req_indices, slot_mapping_slots, kv_slot_mapping = derive_metadata(
        positions=positions,
        block_table=block_table,
        query_start_loc=query_start_loc,
        kv_block_table=kv_block_table,
        cache=cache,
        compress_ratio=compress_ratio,
        state_block_size=state_block_size,
        head_dim=head_dim,
        overlap=overlap,
        cos_sin=cos_sin,
        state_cache=state_cache,
        seq_along_lane=seq_along_lane,
    )

    token_index = jnp.arange(num_tokens)
    is_real_token = token_index < query_start_loc[distribution[2]]
    slot_mapping_slots = jnp.where(is_real_token, slot_mapping_slots, -1)

    updated_state = proj_kernel.proj_and_save_state(
        hidden_states=hidden_states,
        wkv_wgate=wkv_wgate,
        ape=ape,
        positions=positions,
        slot_mapping=slot_mapping_slots,
        cache=cache if shares_buffer else state_cache,
        compress_ratio=compress_ratio,
    )
    if shares_buffer:
        cache = updated_state
    else:
        state_cache = updated_state

    is_decode_token = token_index < query_start_loc[distribution[0]]
    is_boundary = (kv_slot_mapping >= 0) & is_real_token

    (
        boundary_positions,
        boundary_req,
        boundary_kv_slot,
        boundary_cos_sin,
    ) = prepare_boundary_batch(
        positions=positions,
        token_to_req_indices=token_to_req_indices,
        kv_slot_mapping=kv_slot_mapping,
        is_boundary=is_boundary,
        is_decode_token=is_decode_token,
        compress_ratio=compress_ratio,
        num_reqs=num_reqs,
        cos_sin=cos_sin,
    )

    cache, rope_cache = compress_kernel.compress_norm_rope_store(
        cache,
        boundary_positions,
        block_table,
        boundary_req,
        boundary_kv_slot,
        norm_weight,
        block_table_stride=block_table_row_stride(block_table, num_reqs),
        state_block_size=state_block_size,
        state_cache=state_cache,
        rope_cache=rope_cache,
        cos_sin=boundary_cos_sin,
        compress_ratio=compress_ratio,
        overlap=overlap,
        quant_block=quant_block,
        rms_eps=rms_eps,
        seq_along_lane=seq_along_lane,
    )

    if shares_buffer:
        return cache, rope_cache, cache

    # `compress_norm_rope_store` READS `state_cache` (its read-only state
    # operand) but emits no new version of it, so the value published here is
    # the pre-read one straight off `proj_and_save_state`. The DSv4 KV-cache
    # overlay hosts another layer's SWA cache on this same physical array, and
    # that kernel takes whole-buffer ownership via `input_output_aliases`.
    # Nothing orders the read against that write, so XLA's copy-insertion
    # AddCopiesToResolveInterference cannot prove the read completes first and
    # insert the cache copy. Publishing a version that is downstream of
    # the read supplies the missing ordering edge.
    state_cache, cache = jax.lax.optimization_barrier((state_cache, cache))
    return cache, rope_cache, state_cache
