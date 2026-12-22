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
"""JAX batch-metadata, state-pool, RMSNorm, and chunk-packing helpers for Mamba-2/3."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc

# Shared TPU Pallas SSD kernel block length (`block_len = chunk_size * mimo_rank`).
TPU_SSD_BLOCK_LEN = 64


class MambaBatchMetadata(NamedTuple):
    """Normalized device-side ragged batch metadata for Mamba layers."""

    num_valid_seqs: jax.Array
    num_nonempty_seqs: jax.Array
    effective_query_start_loc: jax.Array
    query_lens: jax.Array
    has_initial_state: jax.Array
    active_seq_mask: jax.Array
    active_nonempty_seq: jax.Array
    is_decode_seq: jax.Array
    is_prefill_seq: jax.Array
    is_pure_decode: jax.Array
    safe_state_indices: jax.Array
    valid_state_slot: jax.Array
    compact_seq_ids: jax.Array
    compact_valid: jax.Array


def broadcast_groups_to_heads(x: jax.Array, n_heads: int) -> jax.Array:
    """Broadcast group dimension (axis 1) to ``n_heads``."""
    n_groups = x.shape[1]
    if n_groups == n_heads:
        return x
    return jnp.repeat(x, n_heads // n_groups, axis=1)


def jax_gated_rms_norm(
    x: jax.Array,
    gate: jax.Array | None,
    weight: jax.Array | None,
    eps: float,
    n_groups: int = 1,
) -> jax.Array:
    """Apply optional SiLU gating (``norm_before_gate=False``) and grouped RMSNorm."""
    input_dtype = x.dtype
    x_val = x.astype(jnp.float32)
    if gate is not None:
        x_val = x_val * jax.nn.silu(gate.astype(jnp.float32))
    if weight is None:
        return x_val.astype(input_dtype)

    orig_shape = x_val.shape
    if n_groups > 1:
        x_val = x_val.reshape(*orig_shape[:-1], n_groups, orig_shape[-1] // n_groups)
    variance = jnp.mean(jnp.square(x_val), axis=-1, keepdims=True)
    x_norm = (x_val * jax.lax.rsqrt(variance + eps)).reshape(orig_shape)
    return (weight.astype(jnp.float32) * x_norm).astype(input_dtype)


def prepare_mamba_batch_metadata(
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    distribution: jax.Array,
    state_indices: jax.Array,
    *,
    num_tokens: int,
    num_slots: int,
) -> MambaBatchMetadata:
    """Build clipped per-request masks, query lengths, and compacted active IDs."""
    max_reqs = seq_lens.shape[0]
    num_valid_seqs, effective_query_start_loc, query_lens = clip_query_start_loc(
        query_start_loc[: max_reqs + 1], distribution
    )

    has_initial_state = (seq_lens - query_lens) > 0
    active_seq_mask = jnp.arange(max_reqs, dtype=jnp.int32) < num_valid_seqs
    active_nonempty_seq = active_seq_mask & (query_lens > 0)
    is_decode_seq = active_nonempty_seq & (query_lens == 1)
    is_prefill_seq = active_nonempty_seq & (query_lens > 1)
    is_pure_decode = (
        (distribution[0] == distribution[2])
        & (num_valid_seqs <= num_tokens)
        & jnp.all(jnp.where(active_seq_mask, query_lens == 1, True))
    )

    safe_state_indices = jnp.clip(state_indices, 0, jnp.maximum(num_slots - 1, 0))
    valid_state_slot = (
        active_nonempty_seq & (state_indices >= 0) & (state_indices < num_slots)
    )

    # At most `min(max_reqs, num_tokens)` sequences can have `query_lens > 0`.
    k_cap = max(1, min(max_reqs, num_tokens))
    num_nonempty_seqs = jnp.minimum(
        jnp.sum(active_nonempty_seq.astype(jnp.int32)), k_cap
    )
    compact_seq_ids = jnp.nonzero(active_nonempty_seq, size=k_cap, fill_value=0)[
        0
    ].astype(jnp.int32)
    compact_valid = jnp.arange(k_cap, dtype=jnp.int32) < num_nonempty_seqs

    return MambaBatchMetadata(
        num_valid_seqs=num_valid_seqs,
        num_nonempty_seqs=num_nonempty_seqs,
        effective_query_start_loc=effective_query_start_loc,
        query_lens=query_lens,
        has_initial_state=has_initial_state,
        active_seq_mask=active_seq_mask,
        active_nonempty_seq=active_nonempty_seq,
        is_decode_seq=is_decode_seq,
        is_prefill_seq=is_prefill_seq,
        is_pure_decode=is_pure_decode,
        safe_state_indices=safe_state_indices,
        valid_state_slot=valid_state_slot,
        compact_seq_ids=compact_seq_ids,
        compact_valid=compact_valid,
    )


def gather_active_mamba_states(
    cache: jax.Array,
    safe_slots: jax.Array,
    should_read: jax.Array,
    *,
    num_active: jax.Array,
) -> jax.Array:
    """Gather float32 state rows for the first ``num_active`` sequences needing carry.

    Rows past ``num_active`` or with ``should_read`` False are zero. One
    vectorized gather reads all ``k_cap`` rows (``k_cap`` state slots of HBM
    traffic, even for a mostly empty batch): a per-row loop costs a fixed
    loop-iteration overhead per active request that is far larger than the
    row copy itself.
    """
    k_cap = safe_slots.shape[0]
    read = should_read & (jnp.arange(k_cap, dtype=jnp.int32) < num_active)
    read = read.reshape((k_cap,) + (1,) * (cache.ndim - 1))
    return jnp.where(read, cache[safe_slots].astype(jnp.float32), 0.0)


def pack_active_chunk_initial_states(
    init_states_compact: jax.Array,
    active_chunk_compact: jax.Array,
    has_nonzero_init: jax.Array,
    *,
    num_active: jax.Array,
    max_chunk_seqs: int,
) -> jax.Array:
    """Compact initial states for chunked sequences in sequence-start order."""
    k_cap = init_states_compact.shape[0]
    out_rows = max(1, max_chunk_seqs)
    take = (
        active_chunk_compact
        & has_nonzero_init
        & (jnp.arange(k_cap, dtype=jnp.int32) < num_active)
    )
    # Taken rows get distinct destinations in [0, k_cap); the rest a distinct
    # row past both that and `out_rows`, which `mode="drop"` discards.
    dst = jnp.where(
        take,
        jnp.cumsum(take.astype(jnp.int32)) - 1,
        out_rows + k_cap + jnp.arange(k_cap, dtype=jnp.int32),
    )
    return (
        jnp.zeros((out_rows, *init_states_compact.shape[1:]), dtype=jnp.float32)
        .at[dst]
        .set(
            init_states_compact.astype(jnp.float32),
            mode="drop",
            unique_indices=True,
        )
    )


def scatter_mamba_states(
    cache: jax.Array,
    state_indices: jax.Array,
    valid_mask: jax.Array,
    updates: jax.Array,
    *,
    num_active: jax.Array | None = None,
) -> jax.Array:
    """Scatter per-request state updates into ``cache``, dropping invalid slots.

    When ``num_active`` is provided, only rows ``[0, num_active)`` are written.
    Kept rows target distinct slots (each request owns its state slot; only
    the runner's null slot may be shared, and its contents are never read
    back as a request's state); every dropped row gets a distinct
    out-of-bounds index, so the scatter is declared ``unique_indices`` and
    writes the kept rows in place in one op.
    """
    num_slots = cache.shape[0]
    num_rows = updates.shape[0]
    row_ids = jnp.arange(num_rows, dtype=jnp.int32)
    keep = valid_mask & (state_indices >= 0) & (state_indices < num_slots)
    if num_active is not None:
        keep = keep & (row_ids < num_active)
    scatter_slots = jnp.where(keep, state_indices, num_slots + row_ids)
    return cache.at[scatter_slots].set(
        updates.astype(cache.dtype), mode="drop", unique_indices=True
    )


def _sequence_values(starts: jax.Array, values: jax.Array, num_rows: int) -> jax.Array:
    """``values[s]`` of the sequence ``s`` owning each of ``num_rows`` rows.

    ``starts`` must be non-decreasing (as ``clip_query_start_loc`` returns
    them). Row ``i`` belongs to the last sequence whose start is ``<= i``, as in
    ``token_sequence_ids`` (a zero-length sequence ties with its successor and
    yields to it). Summing the value steps of the starts at or below each row
    is one compare-and-reduce over ``(num_seqs, num_rows)``; gathering from
    per-sequence tables with computed sequence ids lowers to slower
    per-element select chains on TPU.
    """
    rows = jnp.arange(num_rows, dtype=jnp.int32)
    steps = values[1:] - values[:-1]
    reached = rows[None, :] >= starts[1:, None]
    return values[0] + jnp.sum(jnp.where(reached, steps[:, None], 0), axis=0)


def pack_ragged_ssm_chunks(
    X: jax.Array,
    B: jax.Array,
    C: jax.Array,
    decay: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    chunk_size: int,
    *,
    compute_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    skip_single_token_seqs: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Pad ragged sequences to ``chunk_size`` multiples and pack into 4D chunks.

    Supports both SISO (``X``: ``(T, H, P)``, ``B/C``: ``(T, G, N)``) and MIMO
    (``X``: ``(T, H, R, P)``, ``B/C``: ``(T, G, R, N)``, flattening rank ``R``
    into ``block_len = chunk_size * R``) into the chunk-major
    ``(num_chunks_total, n_heads/n_groups, block_len, ...)`` layout.

    Each token is scattered as one contiguous row of all its features into a
    token-major padded buffer, which is then transposed to chunk-major.
    Scattering straight into the chunk-major layout writes ``P``-wide pieces
    per token instead, which XLA on TPU lowers to a much slower generic
    per-token scatter.
    """
    num_tokens = X.shape[0]
    num_seqs = query_start_loc.shape[0] - 1

    num_valid_seqs, effective_query_start_loc, seq_lengths = clip_query_start_loc(
        query_start_loc, distribution
    )
    last_valid_loc = effective_query_start_loc[-1]
    effective_seq_lengths = (
        jnp.where(seq_lengths > 1, seq_lengths, 0)
        if skip_single_token_seqs
        else seq_lengths
    )

    num_chunks = (effective_seq_lengths + chunk_size - 1) // chunk_size
    padded_lengths = num_chunks * chunk_size
    new_query_start_loc = jnp.cumsum(
        jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), padded_lengths])
    )

    # At most `min(num_seqs, num_tokens)` sequences (`num_tokens // 2` when
    # skipping 1-token decodes) can be non-empty, each adding <= chunk_size - 1
    # tail padding tokens: sum ceil(L_i / C) <= floor((T + k * (C - 1)) / C).
    max_active_seqs = min(
        num_seqs, num_tokens // 2 if skip_single_token_seqs else num_tokens
    )
    max_packed_tokens = (
        max(1, (num_tokens + max_active_seqs * (chunk_size - 1)) // chunk_size)
        * chunk_size
    )
    num_chunks_total = max_packed_tokens // chunk_size

    token_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_starts = effective_query_start_loc[:num_seqs]
    token_shift = _sequence_values(
        seq_starts, new_query_start_loc[:num_seqs] - seq_starts, num_tokens
    )
    token_seq_len = _sequence_values(seq_starts, effective_seq_lengths, num_tokens)
    valid_token_mask = (token_indices < last_valid_loc) & (token_seq_len > 0)
    padded_indices_valid = jnp.clip(
        token_indices + token_shift, 0, max_packed_tokens - 1
    )
    # Valid tokens land on distinct rows; every dropped token gets its own
    # out-of-bounds row, so the scatters are `unique_indices`.
    scatter_rows = jnp.where(
        valid_token_mask, padded_indices_valid, max_packed_tokens + token_indices
    )

    def to_chunks(x: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
        rows = (
            jnp.zeros((max_packed_tokens, math.prod(x.shape[1:])), dtype=dtype)
            .at[scatter_rows]
            .set(
                x.astype(dtype).reshape(num_tokens, -1),
                mode="drop",
                unique_indices=True,
            )
        )
        chunks = rows.reshape(num_chunks_total, chunk_size, *x.shape[1:])
        chunks = jnp.moveaxis(chunks, 1, 2)
        if x.ndim == 4:  # MIMO: flatten rank R into the chunk position.
            chunks = chunks.reshape(
                num_chunks_total, x.shape[1], chunk_size * x.shape[2], x.shape[3]
            )
        return chunks

    X_c, B_c, C_c = (to_chunks(t, compute_dtype) for t in (X, B, C))
    decay_c = to_chunks(decay, jnp.float32)

    active_chunk_seq = (jnp.arange(num_seqs, dtype=jnp.int32) < num_valid_seqs) & (
        effective_seq_lengths > 0
    )
    start_chunk_indices = jnp.where(
        active_chunk_seq,
        new_query_start_loc[:-1] // chunk_size,
        num_chunks_total,
    )
    reset_mask = (
        jnp.zeros((num_chunks_total,), dtype=bool)
        .at[start_chunk_indices]
        .set(True, mode="drop")
    )
    last_chunk_indices = jnp.clip(
        (new_query_start_loc[1:] // chunk_size) - 1, 0, num_chunks_total - 1
    )

    return (
        X_c,
        B_c,
        C_c,
        decay_c,
        reset_mask,
        last_chunk_indices,
        active_chunk_seq,
        padded_indices_valid,
    )


def unpack_ragged_ssm_chunks(
    Y_c: jax.Array,
    padded_indices: jax.Array,
    chunk_size: int,
) -> jax.Array:
    """Read token rows back out of a chunk-major scan output.

    Inverse of the ``X`` layout of :func:`pack_ragged_ssm_chunks`: from
    ``Y_c`` ``(num_chunks, n_heads, chunk_size * R, d_head)`` and
    ``padded_indices`` (its ``padded_indices_valid``), returns each token's
    ``n_heads * R * d_head`` features as one ``(T, n_heads * R * d_head)`` row,
    head-major as in the packed input. The transpose to token-major rows lets
    the gather read one contiguous row per token.
    """
    num_chunks, n_heads, block_len, d_head = Y_c.shape
    rows = jnp.moveaxis(
        Y_c.reshape(
            num_chunks, n_heads, chunk_size, (block_len // chunk_size) * d_head
        ),
        1,
        2,
    ).reshape(num_chunks * chunk_size, n_heads * block_len // chunk_size * d_head)
    return rows[padded_indices]


def run_replicated_shard_map(
    local_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    mesh: jax.sharding.Mesh,
    *args: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run ``local_fn`` via ``jax.shard_map`` with replicated ``P()`` specs.

    Each TPU worker process owns a single-device ``Mesh`` while tensor
    parallelism runs across processes in PyTorch, so all per-rank operands and
    outputs are local/replicated on ``mesh``.
    """
    if mesh.size != 1:
        raise ValueError(
            f"run_replicated_shard_map requires a single-device worker mesh "
            f"(mesh.size == 1), got mesh.size={mesh.size} (shape={mesh.shape})."
        )
    in_specs = tuple(None if arg is None else P() for arg in args)
    out_specs = (P(), P(), P())
    mapped = jax.shard_map(
        local_fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )
    return mapped(*args)
