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
"""
Bridge the torch gdn_attention_core op for gated deltanet attention TPU impl

"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P
from vllm import envs

from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
    pcp_wrapper as gdn_pcp_fused_wrapper,
)
from vllm_torchtpu.kernels.gdn.head_geometry import (
    GdnHeadGeometry,
    derive_gdn_head_geometry,
)
from vllm_torchtpu.kernels.gdn.v3 import compute_gdn as gdn_v3_compute
from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_v3_wrapper
from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.utils import get_mesh_shape_product

_GDN_TP_AXIS_NAME = "tp"
# TPU vector lanes; the fused projection's width is padded to a multiple.
_LANE_TILE = 128
# Widest q/k/v the block op hands the GDN kernel raw: each tile then stages
# its row block as compact float32 rows of that width in VMEM, which the
# kernel's tile budgets do not count (a 64-row PER_SEQ tile at 2048 columns
# stages ~9 MiB; the 2.4T TP32 rank has 768).
_RAW_MAX_QKV = 2048
# Token buckets up to which the block op runs the GDN kernel's two segments as
# one launch: the decode and verify buckets, where PER_SEQ is mostly empty (a
# short prefill in them runs in the same launch).
_SINGLE_LAUNCH_MAX_TOKENS = 128
# Widest per-rank GDN output the single launch takes: it gathers the output in
# a VMEM accumulator of one row per sublane tile, 8 x (tokens + PER_SEQ tile)
# x width float32 (6 MiB at 1024 columns with the static 64-row tile, 8 MiB
# with a 128-row dynamic one). This bounds that buffer; the tile budgets do
# not count it.
_SINGLE_LAUNCH_MAX_OUT_WIDTH = 1024


def _gdn_tp_axis_name(mesh: jax.sharding.Mesh) -> str | None:
    """Return the optional TP axis used by an op-local PCP mesh."""
    return _GDN_TP_AXIS_NAME if _GDN_TP_AXIS_NAME in tuple(mesh.axis_names) else None


def _gdn_pcp_tp_state_axis(pcp_axis: str, tp_axis: str | None) -> str | tuple[str, str]:
    """Map TP-local, then PCP-local state slices to global shard order."""
    if tp_axis is None:
        return pcp_axis
    return (tp_axis, pcp_axis)


def run_jax_gdn_attention(
    j_mixed_qkv: jnp.ndarray,
    j_b: jnp.ndarray,
    j_a: jnp.ndarray,
    conv_state: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    j_conv_weight: jnp.ndarray,
    j_conv_bias: jnp.ndarray | None,
    j_A_log: jnp.ndarray,
    j_dt_bias: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    slot_read_offsets: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    mesh: jax.sharding.Mesh,
    num_spec_tokens: int = 0,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Runs the Jax GDN attention mechanism.

    Args:
        j_mixed_qkv: Input tensor of shape `(num_tokens, dim)`.
        j_b: Input tensor of shape `(num_tokens, n_v)`.
        j_a: Input tensor of shape `(num_tokens, n_v)`.
        conv_state: Convolutional state tensor of shape `(num_blocks, kernel_size
          - 1, dim)`. `num_blocks` is always equal or larger than `max_seqs +
          1`. The first block is a null_block and only used for padded / invalid
          tokens.
        recurrent_state: Recurrent state tensor of shape `(num_blocks, n_v, d_k,
          d_v)`.
        j_conv_weight: Convolutional weight tensor of shape `(dim, 1,
          kernel_size)`.
        j_conv_bias: Optional convolutional bias tensor of shape `(dim,)`.
        j_A_log: Log of A parameter tensor of shape `(n_v,)`.
        j_dt_bias: Delta T bias tensor of shape `(n_v,)`.
        state_indices: Tensor of shape `(max_reqs,)` mapping request index to
          state index.
        query_start_loc: Tensor of shape `(num_seqs + 1,)` with start locations of
          each sequence.
        distribution: Tensor of shape `(3,)` int32 — `(decode_end, prefill_end,
          mixed_end)`.
        seq_lens: Tensor of shape `(max_reqs,)` with the total sequence length
          per request (computed + scheduled). Used inside the local function
          to derive ``has_initial_state``.
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Dimension of key.
        d_v: Dimension of value.
        kernel_size: Convolution kernel size.
        mesh: The device mesh for distributed computation.

    Returns:
        A tuple containing:
        - A tuple of (new_conv_state, new_recurrent_state).
          - new_conv_state: `(num_blocks, kernel_size - 1, dim)`
          - new_recurrent_state: `(num_blocks, n_v, d_k, d_v)`
        - The output tensor of shape `(num_tokens, n_v * d_v)`.
    """
    in_specs = (
        P(None, "model"),  # j_mixed_qkv
        P(None, "model"),  # j_b
        P(None, "model"),  # j_a
        (
            P(None, None, "model"),  # states: conv
            P(None, "model", None, None),  # states: recurrent
        ),
        P("model", None, None),  # j_conv_weight
        P("model") if j_conv_bias is not None else None,  # j_conv_bias
        P("model"),  # j_A_log
        P("model"),  # j_dt_bias
        P(None),  # query_start_loc
        P(None),  # state_indices
        P(None),  # distribution
        P(None),  # seq_lens
    )
    if slot_read_offsets is not None:
        # Per-sequence read offsets (see below), replicated like the other
        # per-sequence inputs (query_start_loc / state_indices / seq_lens).
        in_specs = in_specs + (P(None),)

    out_specs = (
        (
            P(None, None, "model"),  # new_conv_state
            P(None, "model", None, None),  # new_recurrent_state
        ),
        P(None, "model"),  # output
    )

    tp_size = get_mesh_shape_product(mesh, "model")

    p_run_jax_gdn_attention_local = functools.partial(
        gdn_v3_wrapper.fused_conv1d_gdn,
        n_kq=n_kq // tp_size,
        n_v=n_v // tp_size,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        num_spec_tokens=num_spec_tokens,
    )

    mapped_fn = jax.shard_map(
        p_run_jax_gdn_attention_local,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    # `slot_read_offsets` is the per-slot offset buffer (shape (num_blocks,)):
    # `slot_read_offsets[base_slot]` holds `num_accepted - 1` for the request
    # whose checkpoint group starts at `base_slot`. Index it by `state_indices`
    # (each sequence's base slot) to get the per-sequence read offsets the
    # kernel expects (shape (num_seqs,)); it then reads each request's initial
    # state from `state_indices[s] + read_offsets[s]`. Both operands are
    # replicated, so gather here, outside the shard_map. (This indexing was
    # dropped when #115 inlined run_jax_gdn_attention_local into the shard_map
    # body, leaving the full buffer to reach the kernel and trip its
    # `read_offsets.shape == (num_seqs,)` assertion.)
    if slot_read_offsets is not None:
        extra_args = (slot_read_offsets[state_indices],)
    else:
        extra_args = ()
    (new_conv_state, new_recurrent_state), output = mapped_fn(
        j_mixed_qkv,
        j_b,
        j_a,
        (conv_state, recurrent_state),
        j_conv_weight,
        j_conv_bias,
        j_A_log,
        j_dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        *extra_args,
    )

    return (new_conv_state, new_recurrent_state), output


def _exchange_pcp_token_shards_for_head_shards(
    tensor: jnp.ndarray,
    pcp_axis: str,
    pcp_size: int,
    *,
    head_axis: int = -1,
) -> jnp.ndarray:
    """Exchange PCP token shards for PCP head shards.

    Native vllm-torchtpu PCP feeds rank-local token shards into this op. The
    op-local PCP mesh then treats PCP as extra head parallelism for the GDN
    recurrent scan: each PCP rank receives all tokens for only its local head
    slice.
    """
    if head_axis < 0:
        head_axis += tensor.ndim
    assert tensor.shape[head_axis] % pcp_size == 0
    return jax.lax.all_to_all(
        tensor, axis_name=pcp_axis, split_axis=head_axis, concat_axis=0, tiled=True
    )


def _select_replicated_shard_for_pcp_rank(
    tensor: jnp.ndarray,
    pcp_axis: str,
    pcp_size: int,
    *,
    axis: int,
) -> jnp.ndarray:
    """Select this PCP rank shard without emitting axis_index/partitionId."""
    if axis < 0:
        axis += tensor.ndim
    assert tensor.shape[axis] % pcp_size == 0
    shard_size = tensor.shape[axis] // pcp_size
    # Every PCP rank starts with the same replicated full tensor. all_to_all
    # routes split ``rank`` to PCP rank ``rank``; because all inputs are equal,
    # each rank receives pcp_size copies of its own shard. Taking the first
    # shard with a constant slice avoids emitting a partitionId/axis_index op.
    exchanged = jax.lax.all_to_all(
        tensor, axis_name=pcp_axis, split_axis=axis, concat_axis=axis, tiled=True
    )
    return jax.lax.dynamic_slice_in_dim(exchanged, 0, shard_size, axis=axis)


def _reorder_gdn_qkv_for_pcp(
    tensor: jnp.ndarray,
    geometry: GdnHeadGeometry,
    *,
    d_k: int,
    d_v: int,
    axis: int,
) -> jnp.ndarray:
    """Pack Q/K/V as one rank-major shard per PCP rank.

    Q/K shards repeat when their head count is smaller than the PCP size; V
    shards remain unique. The packed axis therefore grows when Q/K is
    replicated and can still be split evenly by the existing PCP exchange.
    """
    if axis < 0:
        axis += tensor.ndim
    key_dim = geometry.num_kq_heads * d_k
    value_dim = geometry.num_v_heads * d_v
    expected_dim = 2 * key_dim + value_dim
    if tensor.shape[axis] != expected_dim:
        raise ValueError(
            f"Expected concatenated QKV width {expected_dim} on axis {axis}, "
            f"got shape={tensor.shape}."
        )

    q, k, v = jnp.split(tensor, (key_dim, 2 * key_dim), axis=axis)
    q_shards = jnp.split(q, geometry.num_unique_kq_shards, axis=axis)
    k_shards = jnp.split(k, geometry.num_unique_kq_shards, axis=axis)
    v_shards = jnp.split(v, geometry.parallel_size, axis=axis)
    rank_major = []
    for rank in range(geometry.parallel_size):
        kq_shard = geometry.kq_shard_index(rank)
        rank_major.extend((q_shards[kq_shard], k_shards[kq_shard], v_shards[rank]))
    return jnp.concatenate(rank_major, axis=axis)


def _pcp_rank_token_count_before(
    x: jnp.ndarray, ranks: jnp.ndarray, *, pcp_size: int, interleave_size: int
) -> jnp.ndarray:
    cycle = pcp_size * interleave_size
    full_cycles = x // cycle
    cycle_offsets = x - full_cycles * cycle
    rank_starts = ranks * interleave_size
    in_cycle = jnp.clip(cycle_offsets - rank_starts, min=0, max=interleave_size)
    return full_cycles * interleave_size + in_cycle


def _derive_pcp_rank_major_reorder_indices(
    query_start_loc: jnp.ndarray,
    token_owner_starts: jnp.ndarray,
    *,
    pcp_size: int,
    interleave_size: int,
    local_padded_num_tokens: int,
) -> jnp.ndarray:
    """Rebuild packed-rank-major -> request-major token indices.

    ``token_owner_starts`` is the coordinate used only to assign query rows to
    PCP ranks.  It is deliberately independent from each request's absolute
    sequence position, which remains an input to the GDN state/conv path.
    """
    query_start_loc = jnp.asarray(query_start_loc, dtype=jnp.int32)
    if query_start_loc.ndim != 1:
        raise ValueError("query_start_loc must be one-dimensional.")
    q_lens = query_start_loc[1:] - query_start_loc[:-1]
    token_owner_starts = jnp.asarray(token_owner_starts, dtype=jnp.int32)
    if q_lens.shape != token_owner_starts.shape:
        raise ValueError("q_lens and token_owner_starts must have equal shape.")
    req_count = q_lens.shape[0]
    token_owner_ends = token_owner_starts + q_lens

    rank_ids = jnp.arange(pcp_size, dtype=jnp.int32).reshape(pcp_size, 1)
    rank_counts = _pcp_rank_token_count_before(
        token_owner_ends.reshape(1, req_count),
        rank_ids,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    ) - _pcp_rank_token_count_before(
        token_owner_starts.reshape(1, req_count),
        rank_ids,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    rank_req_ends = jnp.cumsum(rank_counts, axis=1)
    rank_req_starts = rank_req_ends - rank_counts

    full_padded_num_tokens = local_padded_num_tokens * pcp_size
    original_indices = jnp.arange(full_padded_num_tokens, dtype=jnp.int32)
    total_valid_tokens = query_start_loc[-1].astype(jnp.int32)
    original_valid = original_indices < total_valid_tokens
    request_ids = jnp.sum(
        original_indices[:, None] >= query_start_loc[1:].astype(jnp.int32)[None, :],
        axis=1,
    ).astype(jnp.int32)
    max_request_id = req_count - 1
    safe_request_ids = jnp.minimum(request_ids, max_request_id)
    original_offsets = original_indices - query_start_loc[safe_request_ids].astype(
        jnp.int32
    )
    original_owner_positions = token_owner_starts[safe_request_ids] + original_offsets

    cycle = pcp_size * interleave_size
    cycle_offsets = (
        original_owner_positions - (original_owner_positions // cycle) * cycle
    )
    original_ranks = (cycle_offsets // interleave_size).astype(jnp.int32)
    in_req_rank_offsets = _pcp_rank_token_count_before(
        original_owner_positions,
        original_ranks,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    ) - _pcp_rank_token_count_before(
        token_owner_starts[safe_request_ids],
        original_ranks,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
    )
    rank_offsets = rank_req_starts[original_ranks, safe_request_ids]
    packed_destinations = (
        original_ranks * local_padded_num_tokens + rank_offsets + in_req_rank_offsets
    )

    sentinel = jnp.full_like(packed_destinations, full_padded_num_tokens)
    packed_destinations = jnp.where(original_valid, packed_destinations, sentinel)
    reorder_with_sentinel = jnp.zeros((full_padded_num_tokens + 1,), dtype=jnp.int32)
    reorder_values = jnp.where(
        original_valid, original_indices, jnp.zeros_like(original_indices)
    )
    reorder_with_sentinel = reorder_with_sentinel.at[packed_destinations].set(
        reorder_values
    )
    valid_with_sentinel = jnp.zeros((full_padded_num_tokens + 1,), dtype=jnp.bool_)
    valid_with_sentinel = valid_with_sentinel.at[packed_destinations].set(
        original_valid
    )
    reorder_indices = reorder_with_sentinel[:-1]
    valid_mask = valid_with_sentinel[:-1]
    return jnp.where(valid_mask, reorder_indices, -1).astype(jnp.int32)


def _derive_pcp_ragged_exchange_descriptors(
    reorder_indices: jnp.ndarray,
    *,
    pcp_size: int,
    interleave_size: int,
    local_padded_num_tokens: int,
    max_num_requests: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compress rank-major token mappings into contiguous exchange runs."""
    rank_major = reorder_indices.reshape(pcp_size, local_padded_num_tokens)
    valid = rank_major >= 0
    previous = jnp.concatenate(
        (jnp.zeros((pcp_size, 1), dtype=jnp.int32), rank_major[:, :-1]),
        axis=1,
    )
    previous_valid = jnp.concatenate(
        (jnp.zeros((pcp_size, 1), dtype=jnp.bool_), valid[:, :-1]),
        axis=1,
    )
    run_starts = jnp.logical_and(
        valid,
        jnp.logical_or(jnp.logical_not(previous_valid), rank_major != previous + 1),
    )
    run_ids = jnp.cumsum(run_starts.astype(jnp.int32), axis=1) - 1

    # For one request and rank, every run is an interleave chunk. All chunks
    # except the first and last have I tokens, so their count is at most
    # ceil(local_tokens / I) + 1. Summing that per-request bound and using
    # sum(ceil(n_r / I)) <= ceil(sum(n_r) / I) + R - 1 gives the looser static
    # bound ceil(local_padded_tokens / I) + 2R used below.
    max_runs = (
        local_padded_num_tokens + interleave_size - 1
    ) // interleave_size + 2 * max_num_requests
    local_positions = jnp.arange(local_padded_num_tokens, dtype=jnp.int32)
    drop_index = jnp.asarray(max_runs, dtype=jnp.int32)

    def _summarize_rank(reorder_row, valid_row, run_start_row, run_id_row):
        start_slots = jnp.where(run_start_row, run_id_row, drop_index)
        token_slots = jnp.where(valid_row, run_id_row, drop_index)
        input_starts = (
            jnp.zeros((max_runs,), dtype=jnp.int32)
            .at[start_slots]
            .set(local_positions, mode="drop")
        )
        output_starts = (
            jnp.zeros((max_runs,), dtype=jnp.int32)
            .at[start_slots]
            .set(reorder_row, mode="drop")
        )
        sizes = (
            jnp.zeros((max_runs,), dtype=jnp.int32)
            .at[token_slots]
            .add(valid_row.astype(jnp.int32), mode="drop")
        )
        return input_starts, sizes, output_starts

    return jax.vmap(_summarize_rank)(rank_major, valid, run_starts, run_ids)


# Chips with compile and numerical coverage for the explicit ragged-exchange
# layout below, which pins (8, 128) tiles. Gate on the chip rather than the
# generation, so an unvalidated chip of a validated generation (TPU 8t) stays
# rejected.
_VALIDATED_PCP_RAGGED_EXCHANGE_CHIPS = frozenset(
    {
        pltpu.ChipVersion.TPU_7,
        pltpu.ChipVersion.TPU_7X,
        pltpu.ChipVersion.TPU_8I,
    }
)


def _validate_pcp_ragged_exchange_layout_support() -> None:
    chip_version = pltpu.get_tpu_info().chip_version
    # TODO: Validate this explicit tiled layout on other TPU chips and extend
    # the allowlist once compile and numerical coverage exists for them.
    if chip_version not in _VALIDATED_PCP_RAGGED_EXCHANGE_CHIPS:
        raise NotImplementedError(
            "GDN PCP ragged exchange layout is only validated on TPU 7, 7x, "
            f"and 8i, got TPU {chip_version}."
        )


def _ragged_exchange_pcp_token_shards_for_head_shards(
    tensor: jnp.ndarray,
    pcp_axis: str,
    pcp_size: int,
    local_descriptors: jnp.ndarray,
    send_sizes_by_rank: jnp.ndarray,
) -> jnp.ndarray:
    """Exchange contiguous token runs directly into request-major order."""
    _validate_pcp_ragged_exchange_layout_support()
    if tensor.ndim != 2:
        raise ValueError("PCP ragged exchange expects a rank-2 tensor.")
    if tensor.shape[1] % pcp_size != 0:
        raise ValueError("PCP ragged exchange requires a sharded last dim.")

    local_padded_num_tokens = tensor.shape[0]
    shard_width = tensor.shape[1] // pcp_size
    if shard_width % 2 != 0:
        raise ValueError("PCP ragged exchange requires an even shard width.")
    max_runs = local_descriptors.shape[0]

    # Match the TPU ragged A2A payload tile before transposing destinations;
    # otherwise XLA materializes a costly [P, L, W] -> [P * L, 2, W / 2] repack.
    tiled_shard_shape = (2, shard_width // 2)
    tensor_by_destination = tensor.reshape(
        local_padded_num_tokens, pcp_size, *tiled_shard_shape
    )
    operand = jnp.transpose(tensor_by_destination, (1, 0, 2, 3)).reshape(
        pcp_size * local_padded_num_tokens, *tiled_shard_shape
    )

    local_input_starts = local_descriptors[:, 0]
    local_send_sizes = local_descriptors[:, 1]
    local_output_starts = local_descriptors[:, 2]
    destination_bases = jnp.arange(pcp_size, dtype=jnp.int32) * local_padded_num_tokens
    input_offsets = (destination_bases[:, None] + local_input_starts[None, :]).reshape(
        pcp_size * max_runs
    )
    send_sizes = jnp.broadcast_to(
        local_send_sizes[None, :], (pcp_size, max_runs)
    ).reshape(-1)
    output_offsets = jnp.broadcast_to(
        local_output_starts[None, :], (pcp_size, max_runs)
    ).reshape(-1)
    recv_sizes = send_sizes_by_rank.reshape(-1)
    output = jnp.zeros(
        (pcp_size * local_padded_num_tokens, *tiled_shard_shape), dtype=tensor.dtype
    )
    exchanged = jax.lax.ragged_all_to_all(
        operand,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        axis_name=pcp_axis,
    )
    exchanged = exchanged.reshape(pcp_size * local_padded_num_tokens, shard_width)
    # Keep the BF16 result in the layout expected by the GDN FP32 conversion.
    return with_layout_constraint(
        exchanged,
        Layout((0, 1), tiling=((8, 128), (2, 1))),
    )


def run_jax_gdn_attention_pcp_tp_prefill(
    j_mixed_qkv: jnp.ndarray,
    j_b: jnp.ndarray,
    j_a: jnp.ndarray,
    conv_state: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    j_conv_weight: jnp.ndarray,
    j_conv_bias: jnp.ndarray | None,
    j_A_log: jnp.ndarray,
    j_dt_bias: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pcp_size: int,
    interleave_size: int,
    mesh: jax.sharding.Mesh,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """GDN PCP prefill using an op-local PCP mesh.

    The enclosing vLLM worker is already TP-local. This function only adds PCP
    as extra head parallelism inside the custom op, without reintroducing a
    global JAX ``pcp`` axis.

    The packed-rank-major token order is reconstructed from replicated metadata
    inside this op so callers do not need to pass a GDN-specific reorder tensor.
    The cache state is PCP-local at the torch boundary. The PCP custom-op
    adapter represents that as a logical full-width JAX array sharded over this
    op-local mesh, so the shard_map body receives only the rank-local state.
    """
    pcp_axis = "pcp"
    if pcp_axis not in mesh.axis_names:
        raise NotImplementedError("GDN PCP prefill requires a pcp mesh axis.")
    if mesh.shape[pcp_axis] != pcp_size:
        raise ValueError(
            f"pcp_size={pcp_size} does not match mesh axis size {mesh.shape[pcp_axis]}."
        )
    geometry = derive_gdn_head_geometry(n_kq, n_v, pcp_size)
    local_n_kq = geometry.local_num_kq_heads
    local_n_v = geometry.local_num_v_heads
    local_conv_state_dim = geometry.local_conv_dim(d_k, d_v)

    tp_axis = _gdn_tp_axis_name(mesh)
    pcp_tp_state_axis = _gdn_pcp_tp_state_axis(pcp_axis, tp_axis)
    token_spec = P(pcp_axis, tp_axis)
    replicated_spec = P()
    tp_parameter_spec = P(tp_axis) if tp_axis is not None else replicated_spec
    conv_state_spec = P(None, None, pcp_tp_state_axis)
    recurrent_state_spec = P(None, pcp_tp_state_axis, None, None)
    in_specs = (
        token_spec,  # j_mixed_qkv
        token_spec,  # j_b
        token_spec,  # j_a
        conv_state_spec,  # conv_state
        recurrent_state_spec,  # recurrent_state
        tp_parameter_spec,  # j_conv_weight
        tp_parameter_spec if j_conv_bias is not None else None,  # j_conv_bias
        tp_parameter_spec,  # j_A_log
        tp_parameter_spec,  # j_dt_bias
        replicated_spec,  # query_start_loc
        replicated_spec,  # state_indices
        replicated_spec,  # distribution
        replicated_spec,  # seq_lens
    )
    output_spec = P(pcp_axis, tp_axis, None)
    out_specs = ((conv_state_spec, recurrent_state_spec), output_spec)

    def _pcp_prefill_fn(
        local_qkv,
        local_b,
        local_a,
        conv_state_,
        recurrent_state_,
        conv_weight_,
        conv_bias_,
        A_log_,
        dt_bias_,
        query_start_loc_,
        state_indices_,
        distribution_,
        seq_lens_,
    ):
        interleaved_qkv = _reorder_gdn_qkv_for_pcp(
            local_qkv,
            geometry,
            d_k=d_k,
            d_v=d_v,
            axis=-1,
        )
        local_ba = jnp.stack((local_b, local_a), axis=-1).reshape(local_b.shape[0], -1)
        packed_ba_shard = _exchange_pcp_token_shards_for_head_shards(
            local_ba, pcp_axis, pcp_size
        )

        # PCP ownership follows the batch-flat request-major coordinate.
        # State/conv semantics remain request-absolute through ``seq_lens_``.
        token_owner_starts = query_start_loc_[:-1]
        full_reorder = _derive_pcp_rank_major_reorder_indices(
            query_start_loc_,
            token_owner_starts,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            local_padded_num_tokens=local_qkv.shape[0],
        )
        valid_mask = full_reorder >= 0
        scatter_indices = jnp.where(valid_mask, full_reorder, full_reorder.size)
        gather_indices = jnp.where(valid_mask, full_reorder, full_reorder.size)

        (input_starts_by_rank, send_sizes_by_rank, output_starts_by_rank) = (
            _derive_pcp_ragged_exchange_descriptors(
                full_reorder,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
                local_padded_num_tokens=local_qkv.shape[0],
                max_num_requests=query_start_loc_.shape[0] - 1,
            )
        )
        descriptors_by_rank = jnp.stack(
            (input_starts_by_rank, send_sizes_by_rank, output_starts_by_rank),
            axis=-1,
        )
        local_descriptors = _select_replicated_shard_for_pcp_rank(
            descriptors_by_rank, pcp_axis, pcp_size, axis=0
        )[0]

        qkv_shard = _ragged_exchange_pcp_token_shards_for_head_shards(
            interleaved_qkv,
            pcp_axis,
            pcp_size,
            local_descriptors,
            send_sizes_by_rank,
        )
        ba_shard = (
            jnp.zeros_like(packed_ba_shard)
            .at[scatter_indices]
            .set(packed_ba_shard, mode="drop")
        )
        ba_shard = ba_shard.reshape(ba_shard.shape[0], local_n_v, 2)
        b_shard = ba_shard[:, :, 0]
        a_shard = ba_shard[:, :, 1]

        conv_weight_interleaved = _reorder_gdn_qkv_for_pcp(
            conv_weight_,
            geometry,
            d_k=d_k,
            d_v=d_v,
            axis=0,
        )
        weight_shard = _select_replicated_shard_for_pcp_rank(
            conv_weight_interleaved, pcp_axis, pcp_size, axis=0
        )
        if conv_bias_ is None:
            bias_shard = None
        else:
            conv_bias_interleaved = _reorder_gdn_qkv_for_pcp(
                conv_bias_,
                geometry,
                d_k=d_k,
                d_v=d_v,
                axis=0,
            )
            bias_shard = _select_replicated_shard_for_pcp_rank(
                conv_bias_interleaved, pcp_axis, pcp_size, axis=0
            )
        A_shard = _select_replicated_shard_for_pcp_rank(
            A_log_, pcp_axis, pcp_size, axis=0
        )
        dt_shard = _select_replicated_shard_for_pcp_rank(
            dt_bias_, pcp_axis, pcp_size, axis=0
        )

        if conv_state_.shape[-1] != local_conv_state_dim:
            raise ValueError(
                "GDN PCP conv_state must be PCP-local: "
                f"expected last dim {local_conv_state_dim}, "
                f"got {conv_state_.shape[-1]}."
            )
        if recurrent_state_.shape[1] != local_n_v:
            raise ValueError(
                "GDN PCP recurrent_state must be PCP-local: "
                f"expected head dim {local_n_v}, "
                f"got {recurrent_state_.shape[1]}."
            )

        (new_conv_shard, new_rec_shard), seq_output_shard = (
            gdn_v3_wrapper.fused_conv1d_gdn(
                qkv_shard,
                b_shard,
                a_shard,
                (conv_state_, recurrent_state_),
                weight_shard,
                bias_shard,
                A_shard,
                dt_shard,
                query_start_loc_,
                state_indices_,
                distribution_,
                seq_lens_,
                n_kq=local_n_kq,
                n_v=local_n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
            )
        )

        seq_output_shard = seq_output_shard.reshape(
            seq_output_shard.shape[0], local_n_v, d_v
        )
        seq_output_shard = jnp.concatenate(
            (
                seq_output_shard,
                jnp.zeros((1, local_n_v, d_v), dtype=seq_output_shard.dtype),
            ),
            axis=0,
        )
        packed_output_shard = seq_output_shard[gather_indices]
        packed_output = jax.lax.all_to_all(
            packed_output_shard,
            axis_name=pcp_axis,
            split_axis=0,
            concat_axis=1,
            tiled=True,
        )
        return (new_conv_shard, new_rec_shard), packed_output

    mapped_fn = jax.shard_map(
        _pcp_prefill_fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    (new_conv_state, new_recurrent_state), output = mapped_fn(
        j_mixed_qkv,
        j_b,
        j_a,
        conv_state,
        recurrent_state,
        j_conv_weight,
        j_conv_bias,
        j_A_log,
        j_dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
    )
    return (new_conv_state, new_recurrent_state), output


# ---------------------------------------------------------------
# Unified block pool variants: the mamba state crosses the op boundary
# once as the attention-shaped pool (ssm | conv slot | pad token-ranges
# inside each block); the state is gathered/scattered through the pool
# adapters around stock kernels. The split-state functions above serve
# the non-pooled (disagg / kv-transfer) layout.
# ---------------------------------------------------------------


def _is_seq_along_lane_pool() -> bool:
    """True if pool uses the SEQ_ON_LANE
    (nb, heads2, packed_d, pack, page_size) layout."""
    return envs.VLLM_KV_CACHE_LAYOUT == "HND"


def _as_logical_block_pool(
    recurrent_state: jnp.ndarray, pool_block_tokens: int
) -> jnp.ndarray:
    """Reshape the attention-shaped pool so dim 0 is `num_logical_blocks`.

    `*pool_shape[-2:]` is kept untouched so the reshape is a free 0-copy one;
    the V3 kernel addresses each logical block through granule views.
    """
    pool_shape = recurrent_state.shape
    if _is_seq_along_lane_pool():
        # HND shape is (num_blocks, Kx2, D // P, P, kernel_block_size) with
        # `kernel_block_size` at dim -1; fold `split` into dim 1 since the
        # kernel only requires `dim 0 == num_logical_blocks`.
        split = pool_block_tokens // pool_shape[-1]
        return recurrent_state.reshape(
            pool_shape[0] // split,
            pool_shape[1] * split,
            *pool_shape[2:],
        )
    return recurrent_state.reshape(-1, pool_block_tokens, *pool_shape[2:])


def run_jax_gdn_attention_pooled_local(
    mixed_qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    A_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    read_offsets: jnp.ndarray | None = None,
    ckpt_indices: jnp.ndarray | None = None,
    prefill_ckpt_offsets: jnp.ndarray | None = None,
    prefill_ckpt_indices: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    recurrent_state_dtype: jax.typing.DTypeLike = jnp.float32,
    num_spec_tokens: int = 0,
    conv_weight_transposed: bool = False,
    raw_ba_column: int | None = None,
    single_launch: bool = False,
    norm_weight: jnp.ndarray | None = None,
    norm_eps: float | None = None,
    out_proj_weight: jnp.ndarray | None = None,
    out_proj_scale: jnp.ndarray | None = None,
    in_proj_weight: jnp.ndarray | None = None,
    in_proj_scale: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """GDN attention over the unified block pool.

    ``recurrent_state`` is the attention-shaped pool holding the SSM region
    in ``recurrent_state_dtype`` at token offset 0 and the fixed-BF16 Conv
    region in the following tokens. All pool knowledge lives here: this
    function builds the copy-plan that maps those two regions onto the V3
    kernel's state operands, so the kernel itself never sees the pool layout.
    """

    pool_shape = recurrent_state.shape
    pool = _as_logical_block_pool(recurrent_state, pool_block_tokens)

    pool, output = gdn_v3_wrapper.fused_conv1d_gdn(
        mixed_qkv,
        b,
        a,
        pool,
        conv_weight,
        conv_bias,
        A_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        read_offsets,
        ckpt_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        recurrent_dtype=jnp.dtype(recurrent_state_dtype),
        conv_dtype=jnp.dtype(jnp.float32),
        num_spec_tokens=num_spec_tokens,
        prefill_ckpt_offsets=prefill_ckpt_offsets,
        prefill_ckpt_indices=prefill_ckpt_indices,
        conv_weight_transposed=conv_weight_transposed,
        raw_ba_column=raw_ba_column,
        single_launch=single_launch,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        out_proj_weight=out_proj_weight,
        out_proj_scale=out_proj_scale,
        in_proj_weight=in_proj_weight,
        in_proj_scale=in_proj_scale,
    )
    return pool.reshape(pool_shape), output


def _pooled_sequence_operands(
    state_indices: jnp.ndarray,
    slot_read_offsets: jnp.ndarray | None,
    ckpt_indices: jnp.ndarray | None,
    prefill_ckpt_offsets: jnp.ndarray | None,
    prefill_ckpt_indices: jnp.ndarray | None,
) -> tuple[tuple, tuple]:
    """The optional per-sequence operands of the pooled GDN call and their
    (replicated) specs; they follow seq_lens positionally."""
    extra_args: tuple = ()
    in_specs: tuple = ()
    if slot_read_offsets is not None:
        # `slot_read_offsets` is the per-slot offset buffer indexed by manager
        # block id: `slot_read_offsets[block]` holds `num_accepted - 1` for
        # the request whose state block is `block`. Index it by
        # `state_indices` (each sequence's state block) to get the
        # per-sequence read offsets the kernel expects (shape (num_seqs,));
        # it then reads each request's initial state from checkpoint
        # `read_offsets[s]` of block `state_indices[s]`. Both operands are
        # replicated, so gather here, outside the shard_map (mirrors
        # run_jax_gdn_attention).
        extra_args = extra_args + (slot_read_offsets[state_indices],)
        in_specs = in_specs + (P(None),)
    if ckpt_indices is not None:
        # `(num_seqs, num_spec_tokens + 1)` block id per checkpoint. Already
        # per-sequence (row s names sequence s's checkpoint blocks), so it
        # needs no gather by state_indices.
        assert slot_read_offsets is not None, (
            "ckpt_indices selects a checkpoint per sequence, which needs "
            "slot_read_offsets to say which one"
        )
        extra_args = extra_args + (ckpt_indices,)
        in_specs = in_specs + (P(None, None),)
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        # Pad absent spec-decode operands with None to preserve positional order
        # in run_jax_gdn_attention_pooled_local.
        while len(extra_args) < 2:
            extra_args = extra_args + (None,)
            in_specs = in_specs + (None,)
        extra_args = extra_args + (prefill_ckpt_offsets, prefill_ckpt_indices)
        in_specs = in_specs + (P(None), P(None))

    return extra_args, in_specs


def run_jax_gdn_attention_pooled(
    j_mixed_qkv: jnp.ndarray,
    j_b: jnp.ndarray,
    j_a: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    j_conv_weight: jnp.ndarray,
    j_conv_bias: jnp.ndarray | None,
    j_A_log: jnp.ndarray,
    j_dt_bias: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    slot_read_offsets: jnp.ndarray | None = None,
    ckpt_indices: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    mesh: jax.sharding.Mesh,
    recurrent_state_dtype: jax.typing.DTypeLike = jnp.float32,
    num_spec_tokens: int = 0,
    prefill_ckpt_offsets: jnp.ndarray | None = None,
    prefill_ckpt_indices: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Runs GDN attention over the unified block pool, sharded on the mesh.

    Args:
        j_mixed_qkv: Input tensor of shape `(num_tokens, dim)`.
        j_b: Input tensor of shape `(num_tokens, n_v)`.
        j_a: Input tensor of shape `(num_tokens, n_v)`.
        recurrent_state: The attention-shaped pool
          `(num_blocks, block_size, num_kv_heads * 2, head_size)` in the KV
          dtype, carrying the SSM region in ``recurrent_state_dtype`` and the
          fixed-BF16 Conv region as token-ranges of each state block. Block 0
          is the null block, only used for padded / invalid tokens.
        j_conv_weight: Convolutional weight tensor of shape `(dim, 1,
          kernel_size)`.
        j_conv_bias: Optional convolutional bias tensor of shape `(dim,)`.
        j_A_log: Log of A parameter tensor of shape `(n_v,)`.
        j_dt_bias: Delta T bias tensor of shape `(n_v,)`.
        state_indices: Tensor of shape `(max_reqs,)` mapping request index to
          state block index.
        query_start_loc: Tensor of shape `(num_seqs + 1,)` with start locations of
          each sequence.
        distribution: Tensor of shape `(3,)` int32 — `(decode_end, prefill_end,
          mixed_end)`.
        seq_lens: Tensor of shape `(max_reqs,)` with the total sequence length
          per request (computed + scheduled). Used inside the local function
          to derive ``has_initial_state``.
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Dimension of key.
        d_v: Dimension of value.
        kernel_size: Convolution kernel size.
        mesh: The device mesh for distributed computation.
        prefill_ckpt_offsets: Optional (max_reqs,) int32 internal prefill
          checkpoint query offsets (0 for none).
        prefill_ckpt_indices: Optional (max_reqs,) int32 destination block IDs
          for prefill checkpoints (-1 for none).

    Returns:
        A tuple containing:
        - The updated pool (the in-place written state regions).
        - The output tensor of shape `(num_tokens, n_v * d_v)`.
    """
    pool_spec = P(*([None] * recurrent_state.ndim))  # attention-shaped pool
    in_specs = (
        P(None, "model"),  # j_mixed_qkv
        P(None, "model"),  # j_b
        P(None, "model"),  # j_a
        pool_spec,  # recurrent_state (attention-shaped pool)
        P("model", None, None),  # j_conv_weight
        P("model") if j_conv_bias is not None else None,  # j_conv_bias
        P("model"),  # j_A_log
        P("model"),  # j_dt_bias
        P(None),  # query_start_loc
        P(None),  # state_indices
        P(None),  # distribution
        P(None),  # seq_lens
    )
    extra_args, extra_specs = _pooled_sequence_operands(
        state_indices,
        slot_read_offsets,
        ckpt_indices,
        prefill_ckpt_offsets,
        prefill_ckpt_indices,
    )
    in_specs = in_specs + extra_specs
    out_specs = (
        pool_spec,  # new_recurrent_state (attention-shaped pool)
        P(None, "model"),  # output
    )

    tp_size = get_mesh_shape_product(mesh, "model")

    p_run_jax_gdn_attention_pooled_local = functools.partial(
        run_jax_gdn_attention_pooled_local,
        n_kq=n_kq // tp_size,
        n_v=n_v // tp_size,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        num_spec_tokens=num_spec_tokens,
        recurrent_state_dtype=recurrent_state_dtype,
    )
    mapped_fn = jax.shard_map(
        p_run_jax_gdn_attention_pooled_local,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    outputs = mapped_fn(
        j_mixed_qkv,
        j_b,
        j_a,
        recurrent_state,
        j_conv_weight,
        j_conv_bias,
        j_A_log,
        j_dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        *extra_args,
    )

    return outputs


def gated_rms_norm_silu(
    x: jnp.ndarray, z: jnp.ndarray, weight: jnp.ndarray, eps: float
) -> jnp.ndarray:
    """vLLM's RMSNormGated (norm_before_gate, silu gate) over the last axis,
    with the op sequence torch_tpu lowers its forward_static to, so the result
    matches it bit for bit."""
    out = gdn_v3_compute.gated_rms_norm_silu(
        x.astype(jnp.float32),
        z.astype(jnp.float32),
        weight.astype(jnp.float32),
        eps,
    )
    return out.astype(x.dtype)


@dataclasses.dataclass(frozen=True)
class GdnBlockLaunch:
    """How run_jax_gdn_block_pooled_local launches the GDN kernel."""

    # q/k/v and the b|a lane tile are read straight from the projection output.
    raw: bool
    # Both segments run as one launch.
    single_launch: bool
    # The kernel applies the gated norm (z read raw).
    fused_norm: bool

    @property
    def fuses_out_proj(self) -> bool:
        """Whether the kernel can also apply out_proj to its normed rows."""
        return self.single_launch and self.fused_norm


def gdn_block_launch(
    num_tokens: int,
    width: int,
    dtype: jax.typing.DTypeLike,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
) -> GdnBlockLaunch:
    """The launch of one rank's GDN block on a `[num_tokens, width]`
    projection output of `dtype`."""
    qkv_size = 2 * n_kq * d_k + n_v * d_v
    z_end = qkv_size + n_v * d_v
    # The kernels read q/k/v and the b|a lane tile straight from the
    # projection output when its rows and columns fall on HBM tiles.
    raw = (
        num_tokens % (8 * (4 // jnp.dtype(dtype).itemsize)) == 0
        and qkv_size <= _RAW_MAX_QKV
        and qkv_size % _LANE_TILE == 0
        and z_end % _LANE_TILE == 0
        and width >= z_end + _LANE_TILE
        and 2 * n_v <= _LANE_TILE
    )
    return GdnBlockLaunch(
        raw=raw,
        # The single launch writes each value head at a lane-tile offset.
        single_launch=(
            raw
            and num_tokens <= _SINGLE_LAUNCH_MAX_TOKENS
            and d_v % _LANE_TILE == 0
            and n_v * d_v <= _SINGLE_LAUNCH_MAX_OUT_WIDTH
        ),
        # The kernel stages z one lane-aligned value head at a time.
        fused_norm=raw and d_v % _LANE_TILE == 0,
    )


def run_jax_gdn_block_pooled_local(
    mixed_qkvzba: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    conv_weight_t: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    A_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    norm_weight: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    read_offsets: jnp.ndarray | None = None,
    ckpt_indices: jnp.ndarray | None = None,
    prefill_ckpt_offsets: jnp.ndarray | None = None,
    prefill_ckpt_indices: jnp.ndarray | None = None,
    out_proj_weight: jnp.ndarray | None = None,
    out_proj_scale: jnp.ndarray | None = None,
    in_proj_weight: jnp.ndarray | None = None,
    in_proj_scale: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    norm_eps: float,
    recurrent_state_dtype: jax.typing.DTypeLike = jnp.float32,
    num_spec_tokens: int = 0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The GDN block from the fused input projection to the out_proj operand.

    ``mixed_qkvzba`` is one rank's ``[q | k | v | z | b | a | pad]`` output
    of the fused in_proj_qkvz + in_proj_ba matmul and ``conv_weight_t`` the
    conv weight in the kernel's ``[kernel_size, 1, dim]`` layout. Splitting,
    the kernel's operand prep and the gated norm all live in this one jax
    region, so XLA reads every operand straight from the projection output
    and writes the normed ``[num_tokens, n_v * d_v]`` operand out_proj takes.
    With raw inputs (and lane-aligned value heads) the kernel also reads z
    and applies the gated norm.

    With ``out_proj_weight`` / ``out_proj_scale`` (the rank's FP8 out_proj
    in gmm_v2's per-block layout, one block over the contraction) this
    returns the rank's unreduced ``[num_tokens, out_size]`` out_proj product
    instead: the kernel applies out_proj where
    ``gdn_block_launch(...).fuses_out_proj`` and the kernel supports the
    weight (``out_proj_epilogue_supported``), and gmm_v2 does after the block
    elsewhere. Both are gmm_v2's arithmetic, so the result does not depend on
    which one ran.

    With ``in_proj_weight`` / ``in_proj_scale`` (the fused in_proj in the
    same layout) ``mixed_qkvzba`` is the projection's input instead, and the
    projection runs in the kernel where it can
    (``in_proj_prologue_supported``), else as gmm_v2 before the block: the
    same arithmetic either way. An int8 input is bf16 rows quantized and
    packed for that gmm_v2 (``linear_common.PACKED_BLOCK_FP8``), which it
    reads in place.
    """
    num_tokens = mixed_qkvzba.shape[0]
    qkv_size = 2 * n_kq * d_k + n_v * d_v
    z_end = qkv_size + n_v * d_v
    width = mixed_qkvzba.shape[1] if in_proj_weight is None else in_proj_weight.shape[1]
    packed_input = in_proj_weight is not None and mixed_qkvzba.dtype == jnp.int8
    act_dtype = jnp.bfloat16 if packed_input else mixed_qkvzba.dtype
    launch = gdn_block_launch(
        num_tokens,
        width,
        act_dtype,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    fused_out_proj = (
        out_proj_weight is not None
        and launch.fuses_out_proj
        and gdn_v3_wrapper.out_proj_epilogue_supported(
            num_tokens, *out_proj_weight.shape
        )
    )
    fused_in_proj = (
        in_proj_weight is not None
        and not packed_input
        and launch.single_launch
        and gdn_v3_wrapper.in_proj_prologue_supported(
            num_tokens, *in_proj_weight.shape, mixed_qkvzba.dtype
        )
    )
    if in_proj_weight is not None and not fused_in_proj:
        mixed_qkvzba = _block_fp8_matmul(mixed_qkvzba, in_proj_weight, in_proj_scale)
    if launch.raw:
        qkv = b = a = mixed_qkvzba
    else:
        qkv = mixed_qkvzba[:, :qkv_size]
        b = mixed_qkvzba[:, z_end : z_end + n_v]
        a = mixed_qkvzba[:, z_end + n_v : z_end + 2 * n_v]
    pool, core = run_jax_gdn_attention_pooled_local(
        qkv,
        b,
        a,
        recurrent_state,
        conv_weight_t,
        conv_bias,
        A_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        read_offsets,
        ckpt_indices,
        prefill_ckpt_offsets,
        prefill_ckpt_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        recurrent_state_dtype=recurrent_state_dtype,
        num_spec_tokens=num_spec_tokens,
        conv_weight_transposed=True,
        raw_ba_column=z_end if launch.raw else None,
        single_launch=launch.single_launch,
        norm_weight=norm_weight if launch.fused_norm else None,
        norm_eps=norm_eps if launch.fused_norm else None,
        out_proj_weight=out_proj_weight if fused_out_proj else None,
        out_proj_scale=out_proj_scale if fused_out_proj else None,
        in_proj_weight=in_proj_weight if fused_in_proj else None,
        in_proj_scale=in_proj_scale if fused_in_proj else None,
    )
    if fused_out_proj:
        return pool, core
    if launch.fused_norm:
        normed = core.reshape(num_tokens, n_v * d_v)
    else:
        z = mixed_qkvzba[:, qkv_size:z_end]
        normed = gated_rms_norm_silu(
            core.reshape(num_tokens, n_v, d_v),
            z.reshape(num_tokens, n_v, d_v),
            norm_weight,
            norm_eps,
        ).reshape(num_tokens, n_v * d_v)
    if out_proj_weight is None:
        return pool, normed
    return pool, _block_fp8_matmul(normed, out_proj_weight, out_proj_scale)


def _block_fp8_matmul(x: jnp.ndarray, weight: jnp.ndarray, scale: jnp.ndarray):
    """quantized_matmul's blockwise path (linear_common._quantized_matmul_jax),
    or its packed-rows path for an int8 x (_packed_block_fp8_matmul_jax)."""
    packed = x.dtype == jnp.int8
    return gmm_v2(
        lhs=x,
        rhs=weight[None],
        group_sizes=jnp.array([x.shape[0]], dtype=jnp.int32),
        rhs_scale=scale,
        group_offset=jnp.array([0], dtype=jnp.int32),
        preferred_element_type=jnp.bfloat16 if packed else x.dtype,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        lhs_packed_dtype=jnp.bfloat16 if packed else None,
    )


def run_jax_gdn_block_pooled(
    j_mixed_qkvzba: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    j_conv_weight_t: jnp.ndarray,
    j_conv_bias: jnp.ndarray | None,
    j_A_log: jnp.ndarray,
    j_dt_bias: jnp.ndarray,
    j_norm_weight: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    slot_read_offsets: jnp.ndarray | None = None,
    ckpt_indices: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    mesh: jax.sharding.Mesh,
    norm_eps: float,
    recurrent_state_dtype: jax.typing.DTypeLike = jnp.float32,
    num_spec_tokens: int = 0,
    prefill_ckpt_offsets: jnp.ndarray | None = None,
    prefill_ckpt_indices: jnp.ndarray | None = None,
    out_proj_weight: jnp.ndarray | None = None,
    out_proj_scale: jnp.ndarray | None = None,
    in_proj_weight: jnp.ndarray | None = None,
    in_proj_scale: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """run_jax_gdn_block_pooled_local sharded on the mesh's "model" axis.

    Operands are as for run_jax_gdn_attention_pooled, except that the
    projection output arrives unsplit (`(num_tokens, tp * per-rank fused
    width)`), the conv weight as `(kernel_size, 1, dim)` and the gated norm's
    `(d_v,)` weight is replicated. Returns the updated pool and the normed
    `(num_tokens, n_v * d_v)` out_proj operand, or with `out_proj_weight` /
    `out_proj_scale` (run_jax_gdn_block_pooled_local's) the out_proj product,
    which is unreduced: it needs a single-device "model" axis, the caller
    reducing it across ranks. With `in_proj_weight` / `in_proj_scale` too,
    the first operand is in_proj's (replicated) input.
    """
    pool_spec = P(*([None] * recurrent_state.ndim))  # attention-shaped pool
    in_specs = (
        P(None, "model"),  # j_mixed_qkvzba
        pool_spec,  # recurrent_state (attention-shaped pool)
        P(None, None, "model"),  # j_conv_weight_t
        P("model") if j_conv_bias is not None else None,  # j_conv_bias
        P("model"),  # j_A_log
        P("model"),  # j_dt_bias
        P(None),  # j_norm_weight
        P(None),  # query_start_loc
        P(None),  # state_indices
        P(None),  # distribution
        P(None),  # seq_lens
    )
    extra_args, extra_specs = _pooled_sequence_operands(
        state_indices,
        slot_read_offsets,
        ckpt_indices,
        prefill_ckpt_offsets,
        prefill_ckpt_indices,
    )
    tp_size = get_mesh_shape_product(mesh, "model")
    out_spec = P(None, "model")
    if in_proj_weight is not None and out_proj_weight is None:
        raise ValueError("A fused in_proj needs the fused out_proj")
    if out_proj_weight is not None:
        if tp_size != 1:
            raise ValueError(
                f"A fused out_proj returns an unreduced product; tp_size={tp_size}"
            )
        # Positional after the four optional per-sequence operands.
        extra_args = extra_args + (None,) * (4 - len(extra_args))
        extra_specs = extra_specs + (None,) * (4 - len(extra_specs))
        extra_args = extra_args + (out_proj_weight, out_proj_scale)
        extra_specs = extra_specs + (P("model", None), P(None, None, None, None))
        out_spec = P(None, None)
    if in_proj_weight is not None:
        extra_args = extra_args + (in_proj_weight, in_proj_scale)
        extra_specs = extra_specs + (P(None, "model"), P(None, None, None, "model"))
        in_specs = (P(None, None),) + in_specs[1:]  # in_proj's input
    mapped_fn = jax.shard_map(
        functools.partial(
            run_jax_gdn_block_pooled_local,
            n_kq=n_kq // tp_size,
            n_v=n_v // tp_size,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
            norm_eps=norm_eps,
            recurrent_state_dtype=recurrent_state_dtype,
            num_spec_tokens=num_spec_tokens,
        ),
        mesh=mesh,
        in_specs=in_specs + extra_specs,
        out_specs=(pool_spec, out_spec),
        check_vma=False,
    )
    return mapped_fn(
        j_mixed_qkvzba,
        recurrent_state,
        j_conv_weight_t,
        j_conv_bias,
        j_A_log,
        j_dt_bias,
        j_norm_weight,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        *extra_args,
    )


def run_jax_gdn_attention_pooled_pcp_prefill_projection(
    j_hidden_states: jnp.ndarray,
    j_qkvz_weight: jnp.ndarray,
    j_qkvz_weight_scale: jnp.ndarray | None,
    j_b: jnp.ndarray,
    j_a: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    j_conv_weight: jnp.ndarray,
    j_conv_bias: jnp.ndarray | None,
    j_A_log: jnp.ndarray,
    j_dt_bias: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    pcp_size: int,
    interleave_size: int,
    mesh: jax.sharding.Mesh,
    recurrent_state_dtype: jax.typing.DTypeLike = jnp.float32,
    prefill_ckpt_offsets: jnp.ndarray | None = None,
    prefill_ckpt_indices: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused QKVZ projection, PCP exchange, and GDN over the unified pool.

    prefill_ckpt_offsets (global logical query tokens) and prefill_ckpt_indices
    come together or not at all; every PCP rank writes its head shard of the
    checkpoint into its own pool.
    """
    assert (prefill_ckpt_offsets is None) == (prefill_ckpt_indices is None)
    pcp_axis = "pcp"
    if pcp_axis not in mesh.axis_names:
        raise NotImplementedError("GDN pooled PCP prefill requires a pcp mesh axis.")
    if mesh.shape[pcp_axis] != pcp_size:
        raise ValueError(
            f"pcp_size={pcp_size} does not match mesh axis size {mesh.shape[pcp_axis]}."
        )
    # The fused projection path (gdn_pcp_fused) pins the same (8, 128) tiles
    # as the ragged exchange, but does not go through that exchange.
    _validate_pcp_ragged_exchange_layout_support()
    geometry = derive_gdn_head_geometry(n_kq, n_v, pcp_size)
    local_n_v = geometry.local_num_v_heads
    local_conv_dim = geometry.local_conv_dim(d_k, d_v)

    tp_axis = _gdn_tp_axis_name(mesh)
    pcp_tp_state_axis = _gdn_pcp_tp_state_axis(pcp_axis, tp_axis)
    token_spec = P(pcp_axis, None)
    token_head_spec = P(pcp_axis, tp_axis)
    replicated_spec = P()
    tp_parameter_spec = P(tp_axis) if tp_axis is not None else replicated_spec
    pool_spec = P(pcp_tp_state_axis)
    prefill_ckpt_spec = replicated_spec if prefill_ckpt_offsets is not None else None
    in_specs = (
        token_spec,  # hidden states
        tp_parameter_spec,  # QKVZ weight
        tp_parameter_spec if j_qkvz_weight_scale is not None else None,
        token_head_spec,  # b
        token_head_spec,  # a
        pool_spec,  # rank-local unified pool
        tp_parameter_spec,  # conv weight
        tp_parameter_spec if j_conv_bias is not None else None,
        tp_parameter_spec,  # A_log
        tp_parameter_spec,  # dt_bias
        replicated_spec,  # query_start_loc
        replicated_spec,  # state_indices
        replicated_spec,  # distribution
        replicated_spec,  # seq_lens
        prefill_ckpt_spec,  # prefill checkpoint offsets
        prefill_ckpt_spec,  # prefill checkpoint block ids
    )
    output_spec = P(pcp_axis, tp_axis, None)
    out_specs = (pool_spec, output_spec, output_spec)

    def _pooled_pcp_prefill_fn(
        local_hidden_states,
        qkvz_weight_,
        qkvz_weight_scale_,
        local_b,
        local_a,
        pool_,
        conv_weight_,
        conv_bias_,
        A_log_,
        dt_bias_,
        query_start_loc_,
        state_indices_,
        distribution_,
        seq_lens_,
        prefill_ckpt_offsets_,
        prefill_ckpt_indices_,
    ):
        # BA is small enough to exchange outside the fused kernel. Restore it
        # to request-major order before the GDN schedule consumes it.
        local_ba = jnp.stack((local_b, local_a), axis=-1).reshape(local_b.shape[0], -1)
        packed_ba_shard = _exchange_pcp_token_shards_for_head_shards(
            local_ba, pcp_axis, pcp_size
        )
        # PCP ownership follows the batch-flat request-major coordinate.
        # State semantics remain request-absolute through ``seq_lens_`` below.
        token_owner_starts = query_start_loc_[:-1]
        full_reorder = _derive_pcp_rank_major_reorder_indices(
            query_start_loc_,
            token_owner_starts,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            local_padded_num_tokens=local_hidden_states.shape[0],
        )
        valid_mask = full_reorder >= 0
        scatter_indices = jnp.where(valid_mask, full_reorder, full_reorder.size)
        ba_shard = (
            jnp.zeros_like(packed_ba_shard)
            .at[scatter_indices]
            .set(packed_ba_shard, mode="drop")
        )
        ba_shard = ba_shard.reshape(ba_shard.shape[0], local_n_v, 2)
        b_shard = ba_shard[:, :, 0]
        a_shard = ba_shard[:, :, 1]

        conv_weight_interleaved = _reorder_gdn_qkv_for_pcp(
            conv_weight_,
            geometry,
            d_k=d_k,
            d_v=d_v,
            axis=0,
        )
        weight_shard = _select_replicated_shard_for_pcp_rank(
            conv_weight_interleaved, pcp_axis, pcp_size, axis=0
        )
        if conv_bias_ is None:
            bias_shard = None
        else:
            conv_bias_interleaved = _reorder_gdn_qkv_for_pcp(
                conv_bias_,
                geometry,
                d_k=d_k,
                d_v=d_v,
                axis=0,
            )
            bias_shard = _select_replicated_shard_for_pcp_rank(
                conv_bias_interleaved, pcp_axis, pcp_size, axis=0
            )
        A_shard = _select_replicated_shard_for_pcp_rank(
            A_log_, pcp_axis, pcp_size, axis=0
        )
        dt_shard = _select_replicated_shard_for_pcp_rank(
            dt_bias_, pcp_axis, pcp_size, axis=0
        )

        if weight_shard.shape[0] != local_conv_dim:
            raise ValueError(
                "GDN PCP conv weights must be PCP-local after "
                f"selection: expected {local_conv_dim}, got "
                f"{weight_shard.shape[0]}."
            )
        pool_shape = pool_.shape
        pool = _as_logical_block_pool(pool_, pool_block_tokens)

        pool, output, z = gdn_pcp_fused_wrapper.fused_qkvz_projection_pcp_gdn(
            local_hidden_states,
            qkvz_weight_,
            qkvz_weight_scale_,
            b_shard,
            a_shard,
            pool,
            weight_shard,
            bias_shard,
            A_shard,
            dt_shard,
            query_start_loc_,
            state_indices_,
            distribution_,
            seq_lens_,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pcp_size=pcp_size,
            comm_chunk_size=interleave_size,
            mesh_axis_names=tuple(mesh.axis_names),
            pcp_axis_name=pcp_axis,
            recurrent_state_dtype=jnp.dtype(recurrent_state_dtype),
            prefill_ckpt_offsets=prefill_ckpt_offsets_,
            prefill_ckpt_indices=prefill_ckpt_indices_,
        )
        return pool.reshape(pool_shape), output, z

    mapped_fn = jax.shard_map(
        _pooled_pcp_prefill_fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )
    return mapped_fn(
        j_hidden_states,
        j_qkvz_weight,
        j_qkvz_weight_scale,
        j_b,
        j_a,
        recurrent_state,
        j_conv_weight,
        j_conv_bias,
        j_A_log,
        j_dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        prefill_ckpt_offsets,
        prefill_ckpt_indices,
    )


def run_jax_gdn_attention_pooled_pcp_prefill(
    j_mixed_qkv: jnp.ndarray,
    j_b: jnp.ndarray,
    j_a: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    j_conv_weight: jnp.ndarray,
    j_conv_bias: jnp.ndarray | None,
    j_A_log: jnp.ndarray,
    j_dt_bias: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    pcp_size: int,
    interleave_size: int,
    mesh: jax.sharding.Mesh,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """GDN PCP prefill over the unified block pool.

    Pooled counterpart of ``run_jax_gdn_attention_pcp_tp_prefill``: the same
    token-shard -> head-shard exchange, but the state lives in the
    rank-local attention-shaped pool instead of dense state tensors.
    """
    pcp_axis = "pcp"
    if pcp_axis not in mesh.axis_names:
        raise NotImplementedError("GDN pooled PCP prefill requires a pcp mesh axis.")
    if mesh.shape[pcp_axis] != pcp_size:
        raise ValueError(
            f"pcp_size={pcp_size} does not match mesh axis size {mesh.shape[pcp_axis]}."
        )
    geometry = derive_gdn_head_geometry(n_kq, n_v, pcp_size)
    local_n_kq = geometry.local_num_kq_heads
    local_n_v = geometry.local_num_v_heads

    tp_axis = _gdn_tp_axis_name(mesh)
    pcp_tp_state_axis = _gdn_pcp_tp_state_axis(pcp_axis, tp_axis)
    token_spec = P(pcp_axis, tp_axis)
    replicated_spec = P()
    tp_parameter_spec = P(tp_axis) if tp_axis is not None else replicated_spec
    # Rank-local pool: the op adapter presents the per-rank pools as one
    # logical array stacked on axis 0, so the shard_map body receives
    # exactly this rank's pool.
    pool_spec = P(pcp_tp_state_axis)
    in_specs = (
        token_spec,  # j_mixed_qkv
        token_spec,  # j_b
        token_spec,  # j_a
        pool_spec,  # recurrent_state (attention-shaped pool)
        tp_parameter_spec,  # j_conv_weight
        tp_parameter_spec if j_conv_bias is not None else None,  # j_conv_bias
        tp_parameter_spec,  # j_A_log
        tp_parameter_spec,  # j_dt_bias
        replicated_spec,  # query_start_loc
        replicated_spec,  # state_indices
        replicated_spec,  # distribution
        replicated_spec,  # seq_lens
    )
    output_spec = P(pcp_axis, tp_axis, None)
    out_specs = (pool_spec, output_spec)

    def _pooled_pcp_prefill_fn(
        local_qkv,
        local_b,
        local_a,
        pool_,
        conv_weight_,
        conv_bias_,
        A_log_,
        dt_bias_,
        query_start_loc_,
        state_indices_,
        distribution_,
        seq_lens_,
    ):
        interleaved_qkv = _reorder_gdn_qkv_for_pcp(
            local_qkv,
            geometry,
            d_k=d_k,
            d_v=d_v,
            axis=-1,
        )
        local_ba = jnp.stack((local_b, local_a), axis=-1).reshape(local_b.shape[0], -1)
        packed_ba_shard = _exchange_pcp_token_shards_for_head_shards(
            local_ba, pcp_axis, pcp_size
        )

        # PCP ownership follows the batch-flat request-major coordinate.
        # State semantics remain request-absolute through ``seq_lens_`` below.
        token_owner_starts = query_start_loc_[:-1]
        full_reorder = _derive_pcp_rank_major_reorder_indices(
            query_start_loc_,
            token_owner_starts,
            pcp_size=pcp_size,
            interleave_size=interleave_size,
            local_padded_num_tokens=local_qkv.shape[0],
        )
        valid_mask = full_reorder >= 0
        scatter_indices = jnp.where(valid_mask, full_reorder, full_reorder.size)
        gather_indices = jnp.where(valid_mask, full_reorder, full_reorder.size)

        (input_starts_by_rank, send_sizes_by_rank, output_starts_by_rank) = (
            _derive_pcp_ragged_exchange_descriptors(
                full_reorder,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
                local_padded_num_tokens=local_qkv.shape[0],
                max_num_requests=query_start_loc_.shape[0] - 1,
            )
        )
        descriptors_by_rank = jnp.stack(
            (input_starts_by_rank, send_sizes_by_rank, output_starts_by_rank),
            axis=-1,
        )
        local_descriptors = _select_replicated_shard_for_pcp_rank(
            descriptors_by_rank, pcp_axis, pcp_size, axis=0
        )[0]

        qkv_shard = _ragged_exchange_pcp_token_shards_for_head_shards(
            interleaved_qkv,
            pcp_axis,
            pcp_size,
            local_descriptors,
            send_sizes_by_rank,
        )
        ba_shard = (
            jnp.zeros_like(packed_ba_shard)
            .at[scatter_indices]
            .set(packed_ba_shard, mode="drop")
        )
        ba_shard = ba_shard.reshape(ba_shard.shape[0], local_n_v, 2)
        b_shard = ba_shard[:, :, 0]
        a_shard = ba_shard[:, :, 1]

        conv_weight_interleaved = _reorder_gdn_qkv_for_pcp(
            conv_weight_,
            geometry,
            d_k=d_k,
            d_v=d_v,
            axis=0,
        )
        weight_shard = _select_replicated_shard_for_pcp_rank(
            conv_weight_interleaved, pcp_axis, pcp_size, axis=0
        )
        if conv_bias_ is None:
            bias_shard = None
        else:
            conv_bias_interleaved = _reorder_gdn_qkv_for_pcp(
                conv_bias_,
                geometry,
                d_k=d_k,
                d_v=d_v,
                axis=0,
            )
            bias_shard = _select_replicated_shard_for_pcp_rank(
                conv_bias_interleaved, pcp_axis, pcp_size, axis=0
            )
        A_shard = _select_replicated_shard_for_pcp_rank(
            A_log_, pcp_axis, pcp_size, axis=0
        )
        dt_shard = _select_replicated_shard_for_pcp_rank(
            dt_bias_, pcp_axis, pcp_size, axis=0
        )

        new_pool, seq_output_shard = run_jax_gdn_attention_pooled_local(
            qkv_shard,
            b_shard,
            a_shard,
            pool_,
            weight_shard,
            bias_shard,
            A_shard,
            dt_shard,
            query_start_loc_,
            state_indices_,
            distribution_,
            seq_lens_,
            n_kq=local_n_kq,
            n_v=local_n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
        )

        seq_output_shard = seq_output_shard.reshape(
            seq_output_shard.shape[0], local_n_v, d_v
        )
        seq_output_shard = jnp.concatenate(
            (
                seq_output_shard,
                jnp.zeros((1, local_n_v, d_v), dtype=seq_output_shard.dtype),
            ),
            axis=0,
        )
        packed_output_shard = seq_output_shard[gather_indices]
        packed_output = jax.lax.all_to_all(
            packed_output_shard,
            axis_name=pcp_axis,
            split_axis=0,
            concat_axis=1,
            tiled=True,
        )
        return new_pool, packed_output

    mapped_fn = jax.shard_map(
        _pooled_pcp_prefill_fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    return mapped_fn(
        j_mixed_qkv,
        j_b,
        j_a,
        recurrent_state,
        j_conv_weight,
        j_conv_bias,
        j_A_log,
        j_dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
    )
