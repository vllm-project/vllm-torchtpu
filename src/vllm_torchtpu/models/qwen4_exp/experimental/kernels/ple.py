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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/ple.py
#   at 5f174122e1fcfe4e45d5578b4b89dfb34f3e29d3.
#   Owned by models/qwen4_exp from this copy on.
"""Compact embedding lookup and request-owned dilated convolution."""

import math

import jax
import jax.numpy as jnp

from .. import envs
from .history_rows import gather_history_rows, history_row_kernel_enabled
from .ple_dma_lookup import (
    ple_dma_lookup_raw,
    ple_dma_lookup_supported,
    ple_fast_dma_prefetch_enabled,
)
from .ple_prefill import conv_tiles, prefill_conv_enabled, short_conv_pre


def compact_rows(table, ids, *, head_dim: int):
    """Gather rows from 128-element storage segments without row padding.

    The segment width is a TPU vector layout choice. The number of rows per
    complete storage group follows from the configured head dimension. Form
    segment indices by groups to avoid overflowing int32 in ``id*head_dim``.
    """
    segment_width = table.shape[-1]
    alignment = math.gcd(head_dim, segment_width)
    rows_per_group = segment_width // alignment
    segments_per_group = head_dim // alignment
    ids = ids.astype(jnp.int32)
    in_group = ids % rows_per_group
    element_offset = in_group * head_dim
    segment = (
        ids // rows_per_group
    ) * segments_per_group + element_offset // segment_width
    segment_count = math.ceil((head_dim + segment_width - alignment) / segment_width)
    parts = table[segment[..., None] + jnp.arange(segment_count)].reshape(
        ids.shape + (segment_count * segment_width,)
    )
    offset = element_offset % segment_width
    rows = parts[..., :head_dim]
    for start in range(alignment, segment_width, alignment):
        rows = jnp.where(
            (offset == start)[..., None], parts[..., start : start + head_dim], rows
        )
    return rows


def _bf16(x):
    # Keep source BF16 rounding boundaries even when XLA can fuse neighbors.
    return jax.lax.optimization_barrier(x.astype(jnp.bfloat16))


def resident_lookup_raw(
    table,
    ids,
    vocab_start,
    *,
    local_rows: int,
    head_dim: int,
    chunk_tokens: int = 8,
    owned_pct: int = 0,
    skip_empty: bool = False,
):
    """Owner-masked integer bits [T,heads*head_dim]: INT8/FP8 or INT16/BF16.

    Gather ``chunk_tokens`` tokens at a time (a multiple of 8; steps shorter
    than a chunk use one chunk of their own size): unbounded full-table
    gathers failed in the original FP8 lowering probes. Pad/crop only the
    queries, keeping the persistent table unchanged.

    ``vocab_start`` (an int or an int32 array of one element) is this shard's
    first row. As an array it is an operand rather than a constant, so every
    TP rank compiles the same program and can replay another rank's.

    ``owned_pct`` (VLLM_TPU_PLE_OWNED_GATHER_PCT, 0 = off): gather only the ids
    this shard owns. A chunk's owned ids are compacted to the front of a buffer
    of ``owned_pct`` percent of its ids (rounded up to 8), gathered, and
    scattered back; a chunk owning more than that takes the full masked gather.
    The vocab split gives each of the TP shards about 1/TP of the ids, and the
    SparseCore gather costs per index, so the masked gather spends most of its
    time fetching row 0 for ids another shard owns. Bit-identical either way.
    """
    token_count, heads = ids.shape
    embedding_dim = heads * head_dim
    carrier = jnp.int16 if table.dtype == jnp.int16 else jnp.int8
    if token_count == 0:
        return jnp.zeros((0, embedding_dim), carrier)
    if ple_fast_dma_prefetch_enabled() and ple_dma_lookup_supported(
        table, ids, head_dim=head_dim
    ):
        return ple_dma_lookup_raw(
            table,
            ids,
            vocab_start,
            local_rows=local_rows,
            head_dim=head_dim,
        )
    assert chunk_tokens % 8 == 0, chunk_tokens
    chunk = min(chunk_tokens, -(-token_count // 8) * 8)
    padded = jnp.pad(
        ids.astype(jnp.int32), ((0, (-token_count) % chunk), (0, 0)), constant_values=-1
    )
    start = jnp.asarray(vocab_start, jnp.int32).reshape(())

    def _gather_rows(local):
        if skip_empty and head_dim == table.shape[-1]:
            return table[local.astype(jnp.int32)]
        return compact_rows(table, local, head_dim=head_dim)

    def gather(chunk):
        owned = (chunk >= start) & (chunk < start + local_rows)

        def _do_gather(_):
            local = jnp.where(owned, chunk - start, 0)
            bits = _gather_rows(local)
            bits = jnp.where(owned[..., None], bits, jnp.zeros((), table.dtype))
            return jax.lax.bitcast_convert_type(bits, carrier)

        if not skip_empty:
            return _do_gather(None)
        return jax.lax.cond(
            jnp.any(owned),
            _do_gather,
            lambda _: jnp.zeros(chunk.shape + (head_dim,), carrier),
            None,
        )

    def gather_owned(chunk):
        flat = chunk.reshape(-1)
        rows = flat.shape[0]
        want = -(-rows * owned_pct // 100)
        cap = min(rows, -(-want // 8) * 8)
        owned = (flat >= start) & (flat < start + local_rows)
        pos = jnp.cumsum(owned.astype(jnp.int32)) - 1
        count = pos[-1] + 1

        def owned_only():
            lanes = jnp.arange(rows, dtype=jnp.int32)
            keep = owned & (pos < cap)
            dest = jnp.where(keep, pos, cap + lanes)
            comp_ids = (
                jnp.zeros((cap + rows,), jnp.int32)
                .at[dest]
                .set(flat - start, unique_indices=True)[:cap]
            )
            bits = compact_rows(table, comp_ids, head_dim=head_dim)
            safe_pos = jnp.where(keep, pos, 0)
            return jnp.where(
                owned[:, None], bits[safe_pos], jnp.zeros((), table.dtype)
            )

        def masked():
            local = jnp.where(owned, flat - start, 0)
            bits = compact_rows(table, local, head_dim=head_dim)
            return jnp.where(owned[:, None], bits, jnp.zeros((), table.dtype))

        bits = jax.lax.cond(count <= cap, owned_only, masked)
        bits = bits.reshape(chunk.shape + (head_dim,))
        return jax.lax.bitcast_convert_type(bits, carrier)

    body = gather_owned if owned_pct else gather
    result = jax.lax.map(body, padded.reshape(-1, chunk, heads))
    return result.reshape(-1, embedding_dim)[:token_count]


def decode_embeddings(raw_embeddings, scale):
    if raw_embeddings.dtype == jnp.int16:
        return jax.lax.bitcast_convert_type(raw_embeddings, jnp.bfloat16)
    values = jax.lax.bitcast_convert_type(raw_embeddings, jnp.float8_e4m3fn)
    # FP8 E4M3 values are exactly representable in BF16, so the widening
    # needs no rounding barrier of its own (bit-identical).
    return _bf16(values.astype(jnp.bfloat16) * scale.astype(jnp.bfloat16))


def resident_lookup(
    table, ids, scale, *, vocab_start: int, local_rows: int, head_dim: int
):
    """Local numerical entry sharing exactly the production raw lookup."""
    return decode_embeddings(
        resident_lookup_raw(
            table,
            ids,
            vocab_start,
            local_rows=local_rows,
            head_dim=head_dim,
        ),
        scale,
    )


# Per-token reads of per-request tables are one-hot selects up to this many
# [tokens, requests] pairs (decode and verify steps) and gathers above it.
SELECT_MAX_PAIRS = 4096
# The torch-side reads (models/vllm/qwen4_exp/ple.py) are traced once for all the
# buckets of a program, so they choose by the table size only: selects up to this many
# requests.
SELECT_MAX_REQUESTS = 16


def request_rows(table, req, column=None):
    """``table[req]`` (``table[req, column]`` with ``column``) for in-range
    per-token indices ``req``.

    At decode sizes, compare-selects over the requests (and columns), which
    XLA fuses into their consumers, where a gather from a small table is an op
    of its own. Exactly one entry is picked either way, so values are equal.
    """
    requests = table.shape[0]
    if req.size * requests > SELECT_MAX_PAIRS:
        return table[req] if column is None else table[req, column]
    hit = req[:, None] == jnp.arange(requests, dtype=req.dtype)
    rows = _pick(hit.reshape(hit.shape + (1,) * (table.ndim - 1)), table[None])
    if column is None:
        return rows
    return _pick(column[:, None] == jnp.arange(rows.shape[1], dtype=column.dtype), rows)


def _pick(hit, values):
    """The one entry of ``values`` per row that ``hit`` marks along axis 1."""
    if values.dtype == jnp.bool_:
        return (hit & values).any(axis=1)
    return jnp.where(hit, values, 0).sum(axis=1, dtype=values.dtype)


def short_conv(
    x,
    weight,
    history,
    query_start_loc,
    state_indices,
    has_initial_states,
    *,
    dilation: int,
    request_owned_history: bool = False,
    past_matmul: bool = False,
):
    """Configured dilated convolution with BF16 history [slots,state_len,C].

    Starts and slot indices are int32. The step metadata builder owns
    monotone starts in [0,T] and unique in-range slots; -1 denotes padded
    requests. Empty requests leave their slots untouched. Scratch is
    O(T*C + R*state_len*C), never R times the largest request length. History stores
    normalized gated values, not convolution results.

    Request-owned history uses identity slots for active requests. Its caller
    masks idle writes, so updated rows can be returned without a slot scatter.

    ``past_matmul`` (request-owned history only) reads the history taps as a
    one-hot ``[T, slots*state_len] x [slots*state_len, C]`` matmul instead of a
    ``[T, C]`` gather per tap (``VLLM_TPU_PLE_CONV_ONEHOT``).
    """
    token_count, channels = x.shape
    requests = state_indices.shape[0]
    if token_count == 0 or requests == 0:
        return jnp.zeros_like(x), history
    starts = query_start_loc.astype(jnp.int32)
    slots = state_indices.astype(jnp.int32)
    t = jnp.arange(token_count, dtype=jnp.int32)
    req = jnp.minimum(jnp.sum(t[:, None] >= starts[None, 1:], axis=1), requests - 1)
    first = request_rows(starts[:-1], req)
    relative = t - first
    valid = (t < starts[-1]) & (request_rows(slots, req) >= 0)
    safe_slots = jnp.clip(slots, 0, history.shape[0] - 1)
    state_len = history.shape[1]
    # VLLM_TPU_PLE_CONV_HISTORY_FAST: request-owned history starts at packed
    # position zero, so taps read history only for each request's first rows.
    fast_history = request_owned_history and envs.VLLM_TPU_PLE_CONV_HISTORY_FAST
    row_kernel = history_row_kernel_enabled()

    def history_at(slot, pos):
        # history[slot, pos] for in-range slot and pos, broadcast together.
        if row_kernel:
            return gather_history_rows(history, slot * state_len + pos)
        return history[slot, pos]

    tiles = (
        conv_tiles(token_count, channels, state_len)
        if state_len and prefill_conv_enabled()
        else None
    )
    if tiles is not None:
        # VLLM_TPU_PLE_PREFILL_CONV: static-shift taps, history rows patched in.
        pre = short_conv_pre(
            x,
            weight,
            history_at,
            starts,
            safe_slots,
            has_initial_states,
            dilation=dilation,
            tiles=tiles,
        )
    else:
        accum = jnp.zeros((token_count, channels), jnp.float32)
        onehot = bool(past_matmul) and request_owned_history and state_len > 0
        if onehot:
            owned = has_initial_states & (slots >= 0)
            table = jnp.where(
                owned[:, None, None], history, jnp.zeros((), history.dtype)
            )
            table = table.reshape(-1, channels)
            uses = request_rows(has_initial_states, req) & (
                request_rows(slots, req) >= 0
            )
        for tap in range(weight.shape[-1]):
            distance = state_len - tap * dilation
            position = relative - distance
            # x[t - distance]: a static shift. Rows t < distance (zero here) have
            # position < 0 and take history or zero below.
            current = jnp.pad(x, ((distance, 0), (0, 0)))[:token_count]
            if onehot:
                column = request_rows(safe_slots, req) * state_len + jnp.clip(
                    position + state_len, 0, state_len - 1
                )
                column = jnp.where(uses & (position < 0), column, -1)
                select = (
                    column[:, None] == jnp.arange(table.shape[0])[None, :]
                ).astype(table.dtype)
                past = jnp.dot(
                    select, table, preferred_element_type=jnp.float32
                ).astype(x.dtype)
                past = jnp.where(
                    request_rows(has_initial_states, req)[:, None], past, 0
                )
                value = jnp.where((position >= 0)[:, None], current, past)
            elif fast_history and distance == 0:
                # Packed positions are nonnegative, so distance 0 reads no history.
                value = current
            elif (
                fast_history
                and state_len
                and distance > 0
                and requests * distance < token_count
            ):
                # History supplies only rows with relative < distance: gather
                # O(R*distance*C) elements instead of one history row per token.
                # Inactive scatter destinations are out of bounds and dropped.
                offsets = jnp.arange(distance, dtype=jnp.int32)
                past = history_at(safe_slots[:, None], state_len - distance + offsets)
                past = jnp.where(has_initial_states[:, None, None], past, 0)
                destinations = starts[:-1, None] + offsets
                lengths = starts[1:] - starts[:-1]
                active = (offsets < lengths[:, None]) & (slots[:, None] >= 0)
                destinations = jnp.where(active, destinations, token_count)
                value = jnp.where((position >= 0)[:, None], current, 0)
                value = value.at[destinations.reshape(-1)].set(
                    past.reshape(-1, channels), mode="drop"
                )
            else:
                # A one-tap convolution has no historical state and only distance 0.
                past = (
                    history_at(
                        request_rows(safe_slots, req),
                        jnp.clip(position + state_len, 0, state_len - 1),
                    )
                    if state_len
                    else jnp.zeros_like(x)
                )
                past = jnp.where(
                    request_rows(has_initial_states, req)[:, None], past, 0
                )
                value = jnp.where((position >= 0)[:, None], current, past)
            accum = accum + value.astype(jnp.float32) * weight[:, tap].astype(
                jnp.float32
            )
        pre = _bf16(accum)
    output = _bf16(jax.nn.silu(pre.astype(jnp.float32)))
    output = jnp.where(valid[:, None], output, 0)

    if state_len == 0:
        return output, history

    lengths = starts[1:] - starts[:-1]
    positions = lengths[:, None] - state_len + jnp.arange(state_len)[None, :]
    past = history_at(
        safe_slots[:, None], jnp.clip(positions + state_len, 0, state_len - 1)
    )
    past = jnp.where(has_initial_states[:, None, None], past, 0)
    current = x[jnp.clip(starts[:-1, None] + positions, 0, token_count - 1)]
    updated = jnp.where((positions >= 0)[..., None], current, past)
    if request_owned_history:
        return output, updated
    # Scatter padding out of bounds with drop, so it cannot alias an active
    # slot (including when starts has repeated trailing entries).
    destinations = jnp.where((lengths > 0) & (slots >= 0), slots, history.shape[0])
    history = history.at[destinations].set(updated, mode="drop")
    return output, history
