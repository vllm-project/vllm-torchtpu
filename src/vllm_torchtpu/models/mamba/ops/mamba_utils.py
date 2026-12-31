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

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.mamba_utils import (
    clip_query_start_loc,
    token_sequence_ids,
)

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
    """Gather float32 state rows for active sequences needing carry.

    Uses a single vectorized gather when ``bound >= max(2, k_cap // 8)`` to
    avoid serial ``fori_loop`` HBM latency at moderate/high concurrency, while
    keeping a bounded ``fori_loop`` for sparse batches (e.g. 1 active request
    in a padded bucket or ``bound == 0`` fresh prefills).
    """
    k_cap = safe_slots.shape[0]
    bound = jnp.where(
        jnp.any(should_read), jnp.clip(num_active, 0, k_cap), jnp.int32(0)
    )
    vec_threshold = max(2, k_cap // 8)

    def _vectorized(_: None) -> jax.Array:
        active_mask = should_read & (jnp.arange(k_cap, dtype=jnp.int32) < bound)
        gathered = cache[safe_slots].astype(jnp.float32)
        mask_nd = active_mask.reshape((k_cap,) + (1,) * (cache.ndim - 1))
        return jnp.where(mask_nd, gathered, jnp.zeros((), dtype=jnp.float32))

    def _loop(_: None) -> jax.Array:
        out_zeros = jnp.zeros((k_cap, *cache.shape[1:]), dtype=jnp.float32)

        def _body(idx: jax.Array, buf: jax.Array) -> jax.Array:
            return jax.lax.cond(
                should_read[idx],
                lambda b: b.at[idx].set(cache[safe_slots[idx]].astype(jnp.float32)),
                lambda b: b,
                buf,
            )

        return jax.lax.fori_loop(jnp.int32(0), bound, _body, out_zeros)

    return jax.lax.cond(bound >= vec_threshold, _vectorized, _loop, operand=None)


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
    out_zeros = jnp.zeros(
        (max(1, max_chunk_seqs), *init_states_compact.shape[1:]),
        dtype=jnp.float32,
    )
    bound = jnp.where(has_nonzero_init, jnp.clip(num_active, 0, k_cap), jnp.int32(0))

    def _body(
        idx: jax.Array, carry: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        ord_idx, buf = carry
        return jax.lax.cond(
            active_chunk_compact[idx],
            lambda c: (
                c[0] + jnp.int32(1),
                c[1].at[c[0]].set(init_states_compact[idx]),
            ),
            lambda c: c,
            (ord_idx, buf),
        )

    _, packed = jax.lax.fori_loop(jnp.int32(0), bound, _body, (jnp.int32(0), out_zeros))
    return packed


def scatter_mamba_states(
    cache: jax.Array,
    state_indices: jax.Array,
    valid_mask: jax.Array,
    updates: jax.Array,
    *,
    num_active: jax.Array | None = None,
) -> jax.Array:
    """Scatter per-request state updates into ``cache``, dropping invalid slots.

    Uses a single vectorized scatter when ``num_active`` is ``None`` or
    ``bound >= max(2, k_cap // 8)`` to avoid serial ``fori_loop`` HBM stalls at
    moderate/high concurrency, while keeping a bounded ``fori_loop`` for sparse
    batches (e.g. 1 active request or ``bound == 0``).
    """
    num_slots = cache.shape[0]
    keep = valid_mask & (state_indices >= 0) & (state_indices < num_slots)
    if num_active is None:
        scatter_slots = jnp.where(keep, state_indices, num_slots)
        return cache.at[scatter_slots].set(updates.astype(cache.dtype), mode="drop")

    k_cap = updates.shape[0]
    bound = jnp.clip(num_active, 0, k_cap)
    vec_threshold = max(2, k_cap // 8)
    updates_cast = updates.astype(cache.dtype)

    def _vectorized(cur_cache: jax.Array) -> jax.Array:
        active_keep = keep & (jnp.arange(k_cap, dtype=jnp.int32) < bound)
        scatter_slots = jnp.where(active_keep, state_indices, num_slots)
        return cur_cache.at[scatter_slots].set(updates_cast, mode="drop")

    def _loop(cur_cache: jax.Array) -> jax.Array:
        def _body(idx: jax.Array, c_buf: jax.Array) -> jax.Array:
            return jax.lax.cond(
                keep[idx],
                lambda c: c.at[state_indices[idx]].set(updates_cast[idx]),
                lambda c: c,
                c_buf,
            )

        return jax.lax.fori_loop(jnp.int32(0), bound, _body, cur_cache)

    return jax.lax.cond(bound >= vec_threshold, _vectorized, _loop, operand=cache)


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
    into ``block_len = chunk_size * R``). Scatters tokens directly into the
    chunk-major ``(num_chunks_total, n_heads/n_groups, ...)`` layout without an
    intermediate token-major packed buffer or transpose copy.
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

    token_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_id = token_sequence_ids(effective_query_start_loc, num_tokens, num_seqs)
    valid_token_mask = (token_indices < last_valid_loc) & (
        effective_seq_lengths[seq_id] > 0
    )
    original_start = effective_query_start_loc[seq_id]
    new_start = new_query_start_loc[seq_id]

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

    padded_indices_valid = jnp.clip(
        new_start + (token_indices - original_start), 0, max_packed_tokens - 1
    )
    chunk_idx = jnp.where(
        valid_token_mask, padded_indices_valid // chunk_size, num_chunks_total
    )
    intra_pos = padded_indices_valid % chunk_size

    n_heads = X.shape[1]
    n_groups = B.shape[1]
    is_mimo = X.ndim == 4
    mimo_rank = X.shape[2] if is_mimo else 1
    d_head = X.shape[-1]
    d_state = B.shape[-1]
    block_len = chunk_size * mimo_rank

    if is_mimo:
        X_c = (
            jnp.zeros(
                (num_chunks_total, n_heads, chunk_size, mimo_rank, d_head),
                dtype=compute_dtype,
            )
            .at[chunk_idx, :, intra_pos]
            .set(X.astype(compute_dtype), mode="drop")
            .reshape(num_chunks_total, n_heads, block_len, d_head)
        )
        B_c = (
            jnp.zeros(
                (num_chunks_total, n_groups, chunk_size, mimo_rank, d_state),
                dtype=compute_dtype,
            )
            .at[chunk_idx, :, intra_pos]
            .set(B.astype(compute_dtype), mode="drop")
            .reshape(num_chunks_total, n_groups, block_len, d_state)
        )
        C_c = (
            jnp.zeros(
                (num_chunks_total, n_groups, chunk_size, mimo_rank, d_state),
                dtype=compute_dtype,
            )
            .at[chunk_idx, :, intra_pos]
            .set(C.astype(compute_dtype), mode="drop")
            .reshape(num_chunks_total, n_groups, block_len, d_state)
        )
    else:
        X_c = (
            jnp.zeros(
                (num_chunks_total, n_heads, chunk_size, d_head), dtype=compute_dtype
            )
            .at[chunk_idx, :, intra_pos]
            .set(X.astype(compute_dtype), mode="drop")
        )
        B_c = (
            jnp.zeros(
                (num_chunks_total, n_groups, chunk_size, d_state), dtype=compute_dtype
            )
            .at[chunk_idx, :, intra_pos]
            .set(B.astype(compute_dtype), mode="drop")
        )
        C_c = (
            jnp.zeros(
                (num_chunks_total, n_groups, chunk_size, d_state), dtype=compute_dtype
            )
            .at[chunk_idx, :, intra_pos]
            .set(C.astype(compute_dtype), mode="drop")
        )

    decay_c = (
        jnp.zeros((num_chunks_total, n_heads, chunk_size), dtype=jnp.float32)
        .at[chunk_idx, :, intra_pos]
        .set(decay.astype(jnp.float32), mode="drop")
    )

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
