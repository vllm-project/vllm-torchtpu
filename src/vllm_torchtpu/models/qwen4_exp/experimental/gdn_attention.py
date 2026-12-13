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
# Provenance: model-owned copy of src/vllm_torchtpu/layers/core/gdn_attention.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   54a9ec7bb08f1f9673dba6ba4fa06a480a87e232).
#   Owned by models/qwen4_exp from this copy on.
"""
Bridge the torch gdn_attention_core op for gated deltanet attention TPU impl

"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.gdn_pool_layout import (
    derive_pooled_gdn_state_layout,
    pooled_gdn_ssm_state_bytes,
)
from vllm_torchtpu.kernels import pool_adapters
from vllm_torchtpu.kernels.gdn.head_geometry import (
    GdnHeadGeometry,
    derive_gdn_head_geometry,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import get_mesh_shape_product

from . import envs as tpu_envs
from . import gdn_batched_only
from .kernels.gdn_v3 import (
    metadata as gdn_v3_metadata,
)
from .kernels.gdn_v3 import (
    pcp_wrapper as gdn_v3_pcp_wrapper,
)
from .kernels.gdn_v3 import (
    pool_state_source as gdn_v3_pool_state_source,
)
from .kernels.gdn_v3 import (
    wrapper as gdn_v3_wrapper,
)
from .kernels.gdn_v3.input_layout import (
    Conv1DInput,
    QKVColumns,
)
from .mamba_tail_fold import fold_unit

logger = init_logger(__name__)

_GDN_TP_AXIS_NAME = "tp"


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
        P(None, None, "model"),  # conv_state
        P(None, "model", None, None),  # recurrent_state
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


def _validate_pcp_ragged_exchange_layout_support() -> None:
    generation = pltpu.get_tpu_info().generation
    # TODO: Validate this explicit tiled layout on TPU v4/v5e/v6 and relax
    # this guard once compile and numerical coverage exists for those targets.
    if generation != 7:
        raise NotImplementedError(
            "GDN PCP ragged exchange layout is only validated on TPU "
            f"generation 7, got generation {generation}."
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
                conv_state_,
                recurrent_state_,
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
# the non-pooled layout.
# ---------------------------------------------------------------


def _build_v3_pool_state_plan(
    pool: jnp.ndarray,
    *,
    conv_dim: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    qk_pair_layout: bool,
    recurrent_state_dtype: jnp.dtype = jnp.float32,
    conv_state_dtype: jnp.dtype = jnp.bfloat16,
    log_positions: int = 0,
    n_kq: int = 0,
):
    """Describe this rank's GDN state regions in the unified pool."""
    block_size, _, _ = pool_adapters._pool_geometry(pool)
    if pool_block_tokens % block_size != 0:
        raise ValueError(
            "Manager block size must be divisible by the unified "
            f"pool kernel block size: {pool_block_tokens} and "
            f"{block_size}."
        )
    split = pool_block_tokens // block_size
    tok_bytes = gdn_v3_pool_state_source.pool_token_bytes(pool)
    state_layout = derive_pooled_gdn_state_layout(
        ssm_bytes=pooled_gdn_ssm_state_bytes(
            num_v_heads=n_v,
            head_k_dim=d_k,
            head_v_dim=d_v,
            dtype=jnp.dtype(recurrent_state_dtype),
        ),
        conv_bytes=gdn_v3_pool_state_source.pooled_conv_state_bytes(
            kernel_size=kernel_size,
            conv_dim=conv_dim,
            dtype=jnp.dtype(conv_state_dtype),
        ),
        token_bytes=tok_bytes,
    )
    if state_layout.required_tokens > pool_block_tokens:
        raise ValueError(
            "GDN state does not fit in the unified pool manager "
            f"block: {state_layout.required_tokens} > "
            f"{pool_block_tokens}."
        )
    return gdn_v3_pool_state_source.v3_state_source(
        pool,
        split=split,
        ssm_ntok=state_layout.ssm_tokens,
        conv_tok0=state_layout.ssm_tokens,
        conv_ntok=state_layout.conv_tokens,
        conv_dim=conv_dim,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        qk_pair_layout=qk_pair_layout,
        recurrent_state_dtype=recurrent_state_dtype,
        conv_state_dtype=conv_state_dtype,
        log_positions=log_positions,
        n_kq=n_kq,
    )


def pooled_gdn_zero_initialize_out(
    num_rows: int, num_seqs: int, num_spec_tokens: int
) -> bool:
    """Whether the pooled GDN zero-fills its [T, n_v, d_v] output.

    VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT skips the fill on prefill-sized buckets
    (more rows than request windows, ``prepare_gdn_input``'s shape policy):
    the decode and prefill kernels write every row a request owns, and the
    decoder layer masks the bucket-padding rows before the MoE. Decode buckets
    keep the fill.
    """
    return not (
        tpu_envs.VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT
        and num_rows > num_seqs * (num_spec_tokens + 1)
    )


# Row counts traced under VLLM_TPU_GDN_DECODE_BATCHED_ONLY (logged once each).
_BATCHED_ONLY_TRACED: set[int] = set()


def run_jax_gdn_attention_pooled_local(
    mixed_qkv: jnp.ndarray | Conv1DInput | QKVColumns,
    b: jnp.ndarray,
    a: jnp.ndarray | None,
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
    per_seq_inputs: tuple[jnp.ndarray, ...] | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    recurrent_state_dtype: jnp.dtype = jnp.float32,
    conv_state_dtype: jnp.dtype = jnp.bfloat16,
    num_spec_tokens: int = 0,
    conv_weight_kmajor: bool = False,
    prefill_ckpt: tuple[jnp.ndarray, ...] | None = None,
    packed_metadata: jnp.ndarray | None = None,
    metadata_only: bool = False,
    packed_size: int = 0,
    window_log: bool = False,
    window_factored: bool = False,
    slot_rows: gdn_v3_metadata.GdnSlotRows | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray] | jnp.ndarray:
    """GDN attention over the unified block pool.

    ``packed_metadata`` / ``metadata_only``: see ``fused_conv1d_gdn``
    (VLLM_TPU_GDN_STEP_KERNEL_METADATA); with ``metadata_only`` the result is
    the packed kernel metadata alone.

    ``recurrent_state`` is the attention-shaped pool holding the SSM region
    in ``recurrent_state_dtype`` at token offset 0 and the configured Conv
    region in the following tokens. All pool knowledge lives here: this
    function builds the copy-plan that maps those two regions onto the V3
    kernel's state operands, so the kernel itself never sees the pool layout.
    With ``window_log`` (VLLM_TPU_GDN_WINDOW_LOG) the kernel runs in
    window-log mode; ``window_factored`` (VLLM_TPU_GDN_WINDOW_FACTORED) runs
    its BATCHED window in factored form.
    """

    conv_dim = conv_weight.shape[-1 if conv_weight_kmajor else 0]
    num_rows = (
        mixed_qkv.values.shape[0]
        if isinstance(mixed_qkv, Conv1DInput | QKVColumns)
        else mixed_qkv.shape[0]
    )
    zero_initialize_out = pooled_gdn_zero_initialize_out(
        num_rows, seq_lens.shape[0], num_spec_tokens
    )
    batched_only = gdn_batched_only.enabled()
    if batched_only:
        if packed_metadata is not None or metadata_only:
            raise ValueError(
                f"{gdn_batched_only.ENV} does not combine with "
                "VLLM_TPU_GDN_STEP_KERNEL_METADATA: the packed kernel metadata "
                "covers calls running both segments"
            )
        if num_rows not in _BATCHED_ONLY_TRACED:
            _BATCHED_ONLY_TRACED.add(num_rows)
            logger.info("GDN BATCHED_ONLY traced: rows %d (no PER_SEQ call)", num_rows)
    # Fused conv+GDN kernel: both state regions stream directly
    # between the pool and the kernel's double-buffered pipeline (one
    # contiguous DMA per slot per region) — no external gather/scatter
    # round trip. The kernel masks fresh slots via has_initial_state,
    # so a newly-allocated block's bytes are never read, and padded
    # slots move no bytes in either direction.
    plan = _build_v3_pool_state_plan(
        recurrent_state,
        conv_dim=conv_dim,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        qk_pair_layout=False,
        recurrent_state_dtype=recurrent_state_dtype,
        conv_state_dtype=conv_state_dtype,
        log_positions=num_spec_tokens if window_log else 0,
        n_kq=n_kq if window_log else 0,
    )
    if metadata_only:
        # The metadata reads only the pool's geometry (already in `plan`).
        # Hand the donating kernel wrapper a one-block copy so the caller's
        # pool is never donated by a call that does not write it.
        recurrent_state = jax.lax.slice_in_dim(recurrent_state, 0, 1)
    result = gdn_v3_wrapper.fused_conv1d_gdn(
        mixed_qkv,
        b,
        a,
        None,
        None,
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
        state_source=recurrent_state,
        state_plan=plan,
        num_spec_tokens=num_spec_tokens,
        conv_weight_kmajor=conv_weight_kmajor,
        zero_initialize_out=zero_initialize_out,
        per_seq_inputs=per_seq_inputs,
        prefill_ckpt=prefill_ckpt,
        # Checkpoint offsets are whole fold units, by default whole manager
        # blocks (mamba_tail_fold.py).
        prefill_ckpt_alignment=(
            fold_unit(pool_block_tokens) if prefill_ckpt is not None else 0
        ),
        packed_metadata=packed_metadata,
        metadata_only=metadata_only,
        packed_size=packed_size,
        factored_window=window_factored,
        slot_rows=slot_rows,
        batched_only=batched_only,
    )
    if metadata_only:
        return result
    recurrent_state, output = result
    return recurrent_state, output


def gdn_step_metadata(
    slot_read_offsets: jnp.ndarray,
    state_indices: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    seq_lens: jnp.ndarray,
    distribution: jnp.ndarray,
    ckpt_indices: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """The per-step GDN index metadata every pooled layer of a step shares.

    `run_jax_gdn_attention_pooled` otherwise derives these inside each layer
    (the read-offset gather, the int32 casts and the PER_SEQ roll of
    `fused_conv1d_gdn`); the per-layer ops are separate programs, so XLA
    repeats them once per GDN layer. The values are the same integers.

    Returns `(read_offsets, ckpt_indices, *per_seq_inputs)`: the
    `(num_seqs,)` read offsets, the `(num_seqs, num_spec + 1)` checkpoint
    ids, and the five rolled per-sequence arrays of
    `metadata.roll_per_seq_inputs`.
    """
    read_offsets = slot_read_offsets[state_indices].astype(jnp.int32)
    ckpt_indices = ckpt_indices.astype(jnp.int32)
    per_seq_inputs = gdn_v3_metadata.roll_per_seq_inputs(
        query_start_loc,
        seq_lens,
        state_indices,
        read_offsets,
        distribution[0],
        ckpt_indices,
    )
    # pyrefly: ignore[bad-return]
    return (read_offsets, ckpt_indices, *per_seq_inputs)


def run_jax_gdn_attention_pooled(
    j_mixed_qkv: jnp.ndarray | Conv1DInput | QKVColumns,
    j_b: jnp.ndarray,
    j_a: jnp.ndarray | None,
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
    stacked_state_indices: jnp.ndarray | None = None,
    layer_row: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    pool_block_tokens: int,
    mesh: jax.sharding.Mesh,
    recurrent_state_dtype: jnp.dtype = jnp.float32,
    conv_state_dtype: jnp.dtype = jnp.bfloat16,
    num_spec_tokens: int = 0,
    conv_weight_kmajor: bool = False,
    step_metadata: tuple[jnp.ndarray, ...] | None = None,
    prefill_ckpt: tuple[jnp.ndarray, ...] | None = None,
    packed_metadata: jnp.ndarray | None = None,
    metadata_only: bool = False,
    packed_size: int = 0,
    window_log: bool = False,
    window_factored: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray] | jnp.ndarray:
    """Runs GDN attention over the unified block pool, sharded on the mesh.

    Args:
        j_mixed_qkv: Input tensor of shape `(num_tokens, dim)`.
        j_b: Input tensor of shape `(num_tokens, n_v)`.
        j_a: Input tensor of shape `(num_tokens, n_v)`.
        recurrent_state: The attention-shaped pool
          `(num_blocks, block_size, num_kv_heads * 2, head_size)` in the KV
          dtype, carrying the SSM region in ``recurrent_state_dtype`` and the
          configured Conv region as token-ranges of each state block. Block 0
          is the null block, only used for padded / invalid tokens.
        j_conv_weight: Convolutional weight tensor of shape `(dim, 1,
          kernel_size)`, or float32 `(kernel_size, 1, dim)` with
          ``conv_weight_kmajor``.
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
        stacked_state_indices: With `layer_row`: every GDN layer's
          `state_indices` of the step, [layers, max_reqs], the same stack in
          every layer's call; the read-offset gather and the kernels' state
          addressing then use row `layer_row[0]` of it, one computation a
          step for all layers instead of one a layer.
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Dimension of key.
        d_v: Dimension of value.
        kernel_size: Convolution kernel size.
        mesh: The device mesh for distributed computation.
        step_metadata: Optional `gdn_step_metadata(...)` output computed once
          for the step; replaces `slot_read_offsets` and `ckpt_indices`
          (pass both as None) and the per-layer index math they feed.
        prefill_ckpt: Optional `(offsets, blocks)`, int32 `(num_seqs,)` each:
          internal prefill checkpoints (VLLM_TPU_MAMBA_TAIL_FOLD). Sequence
          `s` also writes its state after `offsets[s]` query tokens to pool
          block `blocks[s]`; 0 means none. An optional third array holds
          per-sequence state rows (`fused_conv1d_gdn`).

    Returns:
        A tuple containing:
        - The updated pool (the in-place written state regions).
        - The output tensor of shape `(num_tokens, n_v * d_v)`.
    """
    pool_spec = P(*([None] * recurrent_state.ndim))  # attention-shaped pool
    in_specs = (
        (
            jax.tree.map(lambda _: P(None, None, "model"), j_mixed_qkv)
            if isinstance(j_mixed_qkv, Conv1DInput)
            # QKVColumns: the whole qkvz projection, only taken at TP1.
            else jax.tree.map(lambda _: P(None, "model"), j_mixed_qkv)
            if isinstance(j_mixed_qkv, QKVColumns)
            else P(None, "model")
        ),  # j_mixed_qkv
        P(None, "model"),  # j_b
        P(None, "model") if j_a is not None else None,  # j_a
        pool_spec,  # recurrent_state (attention-shaped pool)
        (
            P(None, None, "model") if conv_weight_kmajor else P("model", None, None)
        ),  # j_conv_weight
        P("model") if j_conv_bias is not None else None,  # j_conv_bias
        P("model"),  # j_A_log
        P("model"),  # j_dt_bias
        P(None),  # query_start_loc
        P(None),  # state_indices
        P(None),  # distribution
        P(None),  # seq_lens
    )
    stacked = stacked_state_indices is not None
    if stacked:
        assert layer_row is not None and slot_read_offsets is not None
        assert (
            step_metadata is None
            and prefill_ckpt is None
            and packed_metadata is None
            and not metadata_only
        )
    if step_metadata is not None:
        assert slot_read_offsets is None and ckpt_indices is None, (
            "step_metadata replaces slot_read_offsets and ckpt_indices"
        )
        # Read offsets, checkpoint ids and the rolled per-sequence inputs,
        # all replicated like the other per-sequence inputs.
        in_specs = in_specs + (
            P(None),
            P(None, None),
            (P(None), P(None), P(None), P(None), P(None, None)),
        )
    if stacked:
        # Read offsets come from the stacks; the per-layer slot is unused.
        in_specs = in_specs + (None,)
    elif slot_read_offsets is not None:
        # Per-sequence read offsets (see below), replicated like the other
        # per-sequence inputs.
        in_specs = in_specs + (P(None),)
    if ckpt_indices is not None:
        # `(num_seqs, num_spec_tokens + 1)` block id per checkpoint,
        # replicated like the other per-sequence inputs.
        assert slot_read_offsets is not None, (
            "ckpt_indices selects a checkpoint per sequence, which needs "
            "slot_read_offsets to say which one"
        )
        in_specs = in_specs + (P(None, None),)
    elif stacked:
        in_specs = in_specs + (None,)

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
        conv_state_dtype=conv_state_dtype,
        conv_weight_kmajor=conv_weight_kmajor,
        window_log=window_log,
        window_factored=window_factored,
    )
    if packed_metadata is not None or metadata_only:
        # VLLM_TPU_GDN_STEP_KERNEL_METADATA: one replicated packed vector,
        # the same on every rank (it is built from replicated step inputs).
        assert prefill_ckpt is None and step_metadata is None
        p_run_jax_gdn_attention_pooled_local = functools.partial(
            p_run_jax_gdn_attention_pooled_local,
            metadata_only=metadata_only,
            packed_size=packed_size,
        )
        if metadata_only:
            out_specs = P(None)
    local_fn = p_run_jax_gdn_attention_pooled_local
    if packed_metadata is not None:
        in_specs = in_specs + (P(None),)
        inner_fn = local_fn

        def local_fn(*args):
            *rest, packed = args
            return inner_fn(*rest, packed_metadata=packed)

    if prefill_ckpt is not None:
        # Two (three with state rows) more replicated per-sequence inputs,
        # appended after whichever optional inputs precede them.
        num_ckpt = len(prefill_ckpt)
        in_specs = in_specs + (P(None),) * num_ckpt

        def local_fn(*args):
            rest, ckpt = args[:-num_ckpt], args[-num_ckpt:]
            return p_run_jax_gdn_attention_pooled_local(*rest, prefill_ckpt=tuple(ckpt))

    if stacked:
        in_specs = in_specs + (P(None, None), P(None, None), P(None))
        inner_stacked_fn = local_fn

        def local_fn(*args):
            *head, si, ro, row = args
            return inner_stacked_fn(
                *head, slot_rows=gdn_v3_metadata.GdnSlotRows(si, ro, row)
            )

    mapped_fn = jax.shard_map(
        local_fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    # `slot_read_offsets` is the per-slot offset buffer indexed by manager
    # block id: `slot_read_offsets[block]` holds `num_accepted - 1` for the
    # request whose state block is `block`. Index it by `state_indices`
    # (each sequence's state block) to get the per-sequence read offsets
    # the kernel expects (shape (num_seqs,)); it then reads each request's
    # initial state from checkpoint `read_offsets[s]` of block
    # `state_indices[s]`. Both operands are replicated, so gather here,
    # outside the shard_map (mirrors run_jax_gdn_attention).
    if step_metadata is not None:
        read_offsets, step_ckpt_indices, *per_seq_inputs = step_metadata
        extra_args: tuple = (read_offsets, step_ckpt_indices, tuple(per_seq_inputs))
    elif stacked:
        extra_args = (None,)
    elif slot_read_offsets is not None:
        extra_args = (slot_read_offsets[state_indices],)
    else:
        extra_args = ()
    if ckpt_indices is not None:
        # Already per-sequence (row s names sequence s's checkpoint blocks),
        # so it needs no gather by state_indices.
        extra_args = extra_args + (ckpt_indices,)
    elif stacked:
        extra_args = extra_args + (None,)
    if prefill_ckpt is not None:
        extra_args = extra_args + tuple(prefill_ckpt)
    if packed_metadata is not None:
        extra_args = extra_args + (packed_metadata,)
    if stacked:
        # One gather for every layer: each layer's call builds the same
        # stacks, which XLA merges into one computation.
        assert slot_read_offsets is not None
        extra_args = extra_args + (
            stacked_state_indices,
            slot_read_offsets[stacked_state_indices],
            layer_row,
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
        # pyrefly: ignore[bad-argument-type]
        *extra_args,
    )

    return outputs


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
    recurrent_state_dtype: jnp.dtype = jnp.float32,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused QKVZ projection, PCP exchange, and GDN over the unified pool."""
    pcp_axis = "pcp"
    if pcp_axis not in mesh.axis_names:
        raise NotImplementedError("GDN pooled PCP prefill requires a pcp mesh axis.")
    if mesh.shape[pcp_axis] != pcp_size:
        raise ValueError(
            f"pcp_size={pcp_size} does not match mesh axis size {mesh.shape[pcp_axis]}."
        )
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
        state_plan = _build_v3_pool_state_plan(
            pool_,
            conv_dim=local_conv_dim,
            n_v=local_n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
            qk_pair_layout=False,
            recurrent_state_dtype=recurrent_state_dtype,
        )

        return gdn_v3_pcp_wrapper.fused_qkvz_projection_pcp_gdn(
            local_hidden_states,
            qkvz_weight_,
            qkvz_weight_scale_,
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
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pcp_size=pcp_size,
            comm_chunk_size=interleave_size,
            mesh_axis_names=tuple(mesh.axis_names),
            pcp_axis_name=pcp_axis,
            state_plan=state_plan,
        )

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
