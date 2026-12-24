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
"""Inkling2 short convolutions over a ragged batch with carried request state.

For token ``t`` of a request, with taps indexed by lag (lag 0 = ``t`` itself):

    y_t = (sum_{lag < K} w_t[lag] * x_{t - lag} + x_t) / sqrt(n * K + 1)

in fp32, where ``w_t = taps`` (``n = 1``) or, for the dynamic convolution,
``w_t[lag, c] = taps[lag, c] + dyn_taps[t, c // (C / H), lag]`` (``n = 2``).
Inputs before this step come from the request's carried state, and are zero
for a request with no context before this step.

The state of every stream of a layer lives in one pool ``[num_slots, K - 1,
D_total]``: a stream owns channels ``[chan_offset, chan_offset + C)`` and its
rows hold the request's last ``K - 1`` inputs, oldest first. A request's slot
is ``state_indices[r]``. Per-token taps are why this does not reuse
``layers/core/causal_conv1d.py``, whose taps are per channel.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc
from vllm_torchtpu.models.inkling2_mini.kernels import sharded_conv
from vllm_torchtpu.models.inkling2_mini.kernels.short_conv import (
    short_conv,
    short_conv_chained,
    short_conv_read_pieces,
    write_pieces,
)
from vllm_torchtpu.models.inkling2_mini.ops.ragged import token_sequence_ids


def taps_by_lag(conv_weight: torch.Tensor) -> torch.Tensor:
    """Depthwise ``nn.Conv1d`` weight ``[C, 1, K]``, whose last tap weights the
    current token, as ``[K, C]`` taps indexed by lag."""
    return conv_weight[:, 0, :].flip(-1).transpose(0, 1).contiguous()


def ragged_short_conv(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(y [T, C] in x.dtype, updated pool)``. The XLA reference of
    ``kernels/short_conv.py``, which the TPU entry points run.

    Args:
      x: ``[T, C]`` inputs; tokens past the active requests are padding.
      pool: ``[num_slots, K - 1, D_total]`` carried inputs.
      taps: ``[K, C]`` static taps by lag.
      dyn_taps: ``[T, H, K]`` per-token taps by lag shared by the ``C / H``
        channels of each head, or None.
      state_indices: ``[max_num_seqs]`` pool slot of each request.
      query_start_loc: ``[max_num_seqs + 1]``.
      request_distribution: ``[3]``, active request count at index 2.
      seq_lens: ``[max_num_seqs]`` lengths including this step's tokens.
      chan_offset: first pool channel of this stream.
    """
    num_tokens, channels = x.shape
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_slots = pool.shape[0]
    max_num_seqs = state_indices.shape[0]
    if taps.shape != (kernel_size, channels) or pool.shape[1] != history:
        raise ValueError(
            f"Taps {taps.shape} and pool {pool.shape} do not fit x {x.shape}."
        )
    if chan_offset + channels > pool.shape[2]:
        raise ValueError(
            f"Channels [{chan_offset}, {chan_offset + channels}) exceed the pool "
            f"width {pool.shape[2]}."
        )

    num_valid_seqs, qsl, query_lens = clip_query_start_loc(
        query_start_loc, request_distribution
    )
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    sequence_ids = token_sequence_ids(qsl, num_tokens)
    offset = token - qsl[sequence_ids]

    seq = jnp.arange(max_num_seqs, dtype=jnp.int32)
    valid_slot = (state_indices >= 0) & (state_indices < num_slots)
    active = valid_slot & (seq < num_valid_seqs)
    use_state = active & (seq_lens > query_lens)
    channel_slice = slice(chan_offset, chan_offset + channels)
    window = jnp.where(
        use_state[:, None, None],
        pool[jnp.where(use_state, state_indices, 0), :, channel_slice],
        0,
    )

    weights = taps.astype(jnp.float32)
    if dyn_taps is not None:
        heads = dyn_taps.shape[1]
        if dyn_taps.shape != (num_tokens, heads, kernel_size) or channels % heads:
            raise ValueError(f"Bad dyn_taps {dyn_taps.shape} for x {x.shape}.")
        per_channel = jnp.repeat(dyn_taps.astype(jnp.float32), channels // heads, 1)
        weights = weights.T[None] + per_channel  # [T, C, K]
    acc = x.astype(jnp.float32)
    for lag in range(kernel_size):
        from_x = jnp.pad(x, ((lag, 0), (0, 0)))[:num_tokens]
        # Row history - lag + offset of the window precedes the request's first
        # token by lag - offset rows; it is read only while offset < lag.
        state_row = jnp.clip(history - lag + offset, 0, history - 1)
        shifted = jnp.where(
            (offset >= lag)[:, None], from_x, window[sequence_ids, state_row]
        ).astype(jnp.float32)
        tap = weights[lag] if dyn_taps is None else weights[:, :, lag]
        acc = acc + tap * shifted
    num_tap_sets = 1 if dyn_taps is None else 2
    y = acc / math.sqrt(num_tap_sets * kernel_size + 1)
    y = jnp.where((token < total_tokens)[:, None], y, 0).astype(x.dtype)

    # The last `history` inputs of [window, x] for each request.
    row = jnp.arange(history, dtype=jnp.int32)
    local = query_lens[:, None] - history + row
    from_x = x[jnp.clip(qsl[:-1, None] + local, 0, num_tokens - 1)]
    from_window = jnp.take_along_axis(
        window, jnp.clip(query_lens[:, None] + row, 0, history - 1)[..., None], 1
    )
    new_window = jnp.where((local >= 0)[..., None], from_x, from_window)
    keep = active & (query_lens > 0) & (qsl[1:] <= total_tokens)
    # Each slot takes the window of the kept request that owns it, if any; a
    # gather and a static-slice update instead of a scatter (see ragged.py).
    owner = keep[None, :] & (
        state_indices[None, :] == jnp.arange(num_slots, dtype=jnp.int32)[:, None]
    )
    updated = jnp.where(
        owner.any(axis=1)[:, None, None],
        new_window[jnp.argmax(owner, axis=1)].astype(pool.dtype),
        pool[:, :, channel_slice],
    )
    pool = pool.at[:, :, channel_slice].set(updated)
    return y, pool


def _pick_rows(index: jax.Array, rows: jax.Array) -> jax.Array:
    """``rows[index]`` for ``index`` ``[N]`` and ``rows`` ``[M, D]``, zero
    where ``index`` is out of range: a one-hot matmul, exact for finite bf16
    ``rows`` (one nonzero product per output, f32 accumulation), and far
    cheaper on TPU than XLA's row gather."""
    one_hot = index[:, None] == jnp.arange(rows.shape[0], dtype=index.dtype)
    picked = jnp.dot(
        one_hot.astype(rows.dtype), rows, preferred_element_type=jnp.float32
    )
    return picked.astype(rows.dtype)


def _select(index: jax.Array, options: list[jax.Array]) -> jax.Array:
    """``options[index]`` per leading row, ``index`` in ``[0, len(options))``."""
    out = options[-1]
    for i in range(len(options) - 2, -1, -1):
        out = jnp.where((index == i)[:, None], options[i], out)
    return out


def exchange_rows(
    partial: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    tp_size: int,
    history: int,
    block_positions: jax.Array | None = None,
) -> jax.Array:
    """The rows of a token-sharded conv input that a rank needs beyond its
    own shard, picked from this rank's partial sum ``[T, C]`` of the input:
    their sum over the ranks is the input's rows.

    Rank ``r`` owns rows ``[r * S, (r + 1) * S)`` of the ``T = tp_size * S``
    tokens. Returns ``[(tp_size - 1 + max_num_seqs) * history, C]``: first the
    last ``history`` rows of shards ``0 .. tp_size - 2`` (the rows the lags of
    the next shard's first tokens read), then the last ``history`` rows of
    each request (its next carried state), oldest first.

    ``block_positions`` (int32 ``[tp_size]``), when given, says ``partial``'s
    row blocks are permuted: shard ``r``'s rows sit in block
    ``block_positions[r]`` (a collective over a device-sorted group).
    """
    num_tokens, channels = partial.shape
    shard_rows = num_tokens // tp_size

    def row(t: jax.Array) -> jax.Array:
        if block_positions is None:
            return t
        return block_positions[t // shard_rows] * shard_rows + t % shard_rows

    _, qsl, _ = clip_query_start_loc(query_start_loc, request_distribution)
    if block_positions is None:
        halos = [
            partial[max(end - history, 0) : end]
            for end in range(shard_rows, num_tokens, shard_rows)
        ]
        # A shard shorter than the history: its halo starts before row 0.
        halos = [jnp.pad(h, ((history - h.shape[0], 0), (0, 0))) for h in halos]
        halo_rows = []
    else:
        # The same rows by index: a halo crosses into earlier shards' blocks.
        lags = jnp.arange(history, dtype=jnp.int32) - history
        halo_rows = [
            jnp.int32(end) + lags for end in range(shard_rows, num_tokens, shard_rows)
        ]
        halos = []
    # Few rows: a plain gather is cheap here, and reads only those rows.
    tails = (qsl[1:, None] + jnp.arange(history, dtype=jnp.int32) - history).reshape(-1)
    tails = jnp.concatenate([*halo_rows, tails])
    picked = jnp.where(
        ((tails >= 0) & (tails < num_tokens))[:, None],
        partial[row(jnp.clip(tails, 0, num_tokens - 1))],
        0,
    )
    return jnp.concatenate([*halos, picked]).astype(partial.dtype)


def shard_exchange_rows(
    x_shard: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    rank: jax.Array,
    *,
    tp_size: int,
    history: int,
) -> jax.Array:
    """``exchange_rows`` of a conv input this rank holds complete rows of:
    the rows of its shard ``[S, C]`` (``rank`` a 1-element int32 array), zero
    where another rank owns the row. Their sum over the ranks is
    ``exchange_rows`` of the whole input, exactly (one nonzero term a row)."""
    shard_rows = x_shard.shape[0]
    num_tokens = tp_size * shard_rows
    _, qsl, _ = clip_query_start_loc(query_start_loc, request_distribution)
    lags = jnp.arange(history, dtype=jnp.int32) - history
    halo_ends = jnp.arange(1, tp_size, dtype=jnp.int32) * shard_rows
    rows = jnp.concatenate(
        [(halo_ends[:, None] + lags).reshape(-1), (qsl[1:, None] + lags).reshape(-1)]
    )
    local = rows - rank[0] * shard_rows
    owned = (rows >= 0) & (rows < num_tokens) & (local >= 0) & (local < shard_rows)
    return jnp.where(
        owned[:, None], x_shard[jnp.clip(local, 0, shard_rows - 1)], 0
    ).astype(x_shard.dtype)


def sharded_short_conv(
    x_shard: jax.Array,
    exchanged: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    rank: jax.Array,
    *,
    tp_size: int,
    chan_offset: int,
    kernel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``ragged_short_conv`` (static taps) of this rank's token shard
    ``[S, C]`` of a ``tp_size * S``-token step, same results.

    ``exchanged`` is the sum over the ranks of ``exchange_rows``: the rows the
    shard's first lags read from the previous shard, and each request's last
    inputs, which every rank writes to the (replicated) pool. Slots and
    state rows are picked by one-hot matmuls rather than gathers. With
    ``kernel``, the output rows are ``kernels/sharded_conv.py``'s.
    """
    shard_rows, channels = x_shard.shape
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_slots = pool.shape[0]
    max_num_seqs = state_indices.shape[0]
    if taps.shape != (kernel_size, channels) or pool.shape[1] != history:
        raise ValueError(
            f"Taps {taps.shape} and pool {pool.shape} do not fit x {x_shard.shape}."
        )
    if chan_offset + channels > pool.shape[2]:
        raise ValueError(
            f"Channels [{chan_offset}, {chan_offset + channels}) exceed the pool "
            f"width {pool.shape[2]}."
        )
    if exchanged.shape != ((tp_size - 1 + max_num_seqs) * history, channels):
        raise ValueError(f"Bad exchanged rows {exchanged.shape} for x {x_shard.shape}.")

    num_valid_seqs, qsl, query_lens = clip_query_start_loc(
        query_start_loc, request_distribution
    )
    total_tokens = jnp.minimum(qsl[-1], tp_size * shard_rows)
    first = rank[0] * shard_rows
    token = first + jnp.arange(shard_rows, dtype=jnp.int32)
    sequence_ids = token_sequence_ids(qsl, shard_rows, first)
    starts = jnp.arange(qsl.shape[0] - 1, dtype=jnp.int32) == sequence_ids[:, None]
    offset = token - jnp.sum(jnp.where(starts, qsl[:-1], 0), axis=1)

    seq = jnp.arange(max_num_seqs, dtype=jnp.int32)
    valid_slot = (state_indices >= 0) & (state_indices < num_slots)
    active = valid_slot & (seq < num_valid_seqs)
    use_state = active & (seq_lens > query_lens)
    channel_slice = slice(chan_offset, chan_offset + channels)
    # Rows of `history` carried inputs are kept flat, [rows, history * C].
    stream = pool[:, :, channel_slice].reshape(num_slots, history * channels)
    # Zero for a request without carried state.
    window = _pick_rows(jnp.where(use_state, state_indices, -1), stream)

    def carried(flat: jax.Array) -> list[jax.Array]:
        return [flat[:, k * channels : (k + 1) * channels] for k in range(history)]

    halos, tails = jnp.split(exchanged, [(tp_size - 1) * history])
    # Rank 0 reads no previous rows: a lag before row 0 precedes every request.
    previous = jax.lax.dynamic_slice_in_dim(
        halos, jnp.maximum(rank[0] - 1, 0) * history, history
    )
    valid = token < total_tokens
    if kernel:
        y = sharded_conv.sharded_conv_rows(
            x_shard,
            previous,
            window.reshape(max_num_seqs, history, channels),
            taps,
            sequence_ids,
            offset,
            valid,
        )
    else:
        token_window = carried(_pick_rows(sequence_ids, window))
        rows = jnp.concatenate([previous, x_shard])
        weights = taps.astype(jnp.float32)
        acc = x_shard.astype(jnp.float32)
        for lag in range(kernel_size):
            from_x = rows[history - lag : history - lag + shard_rows]
            state_row = jnp.clip(history - lag + offset, 0, history - 1)
            shifted = jnp.where(
                (offset >= lag)[:, None], from_x, _select(state_row, token_window)
            ).astype(jnp.float32)
            acc = acc + weights[lag] * shifted
        y = acc / math.sqrt(kernel_size + 1)
        y = jnp.where(valid[:, None], y, 0).astype(x_shard.dtype)

    # As ragged_short_conv, with each request's last inputs from `tails`.
    tails = carried(tails.reshape(max_num_seqs, history * channels))
    new_window = jnp.concatenate(
        [
            jnp.where(
                (query_lens - history + j >= 0)[:, None],
                tails[j],
                _select(jnp.clip(query_lens + j, 0, history - 1), carried(window)),
            )
            for j in range(history)
        ],
        axis=1,
    )
    keep = active & (query_lens > 0) & (qsl[1:] <= total_tokens)
    # Each slot takes the window of the first kept request that owns it.
    owner = keep[None, :] & (
        state_indices[None, :] == jnp.arange(num_slots, dtype=jnp.int32)[:, None]
    )
    owned = owner.any(axis=1)
    updated = jnp.where(
        owned[:, None],
        _pick_rows(jnp.where(owned, jnp.argmax(owner, axis=1), -1), new_window),
        stream,
    )
    pool = jax.lax.dynamic_update_slice_in_dim(
        pool,
        updated.reshape(num_slots, history, channels).astype(pool.dtype),
        chan_offset,
        axis=2,
    )
    return y, pool


def inkling2_short_conv(
    x: torch.Tensor,
    pool: torch.Tensor,
    taps: torch.Tensor,
    *,
    dyn_taps: torch.Tensor | None = None,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    seq_lens: torch.Tensor,
    chan_offset: int,
) -> torch.Tensor:
    """Torch entry of the short conv (``kernels/short_conv.py``, same results
    as ``ragged_short_conv``); updates ``pool`` in place."""
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    if dyn_taps is None:
        new_pool, y = _static_conv_op(pool, x, taps, *metadata, chan_offset)
    else:
        new_pool, y = _dynamic_conv_op(pool, x, taps, dyn_taps, *metadata, chan_offset)
    # Donation plus copy_ is aliased in place by XLA.
    pool.copy_(new_pool)
    return y


@pallas.jax_op("pallas::inkling2_mini_short_conv", donate_argnums=(0,))
def _static_conv_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array]:
    y, pool = short_conv(
        x,
        pool,
        taps,
        None,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
    )
    return pool, y


@pallas.jax_op("pallas::inkling2_mini_dynamic_short_conv", donate_argnums=(0,))
def _dynamic_conv_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array]:
    y, pool = short_conv(
        x,
        pool,
        taps,
        dyn_taps,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
    )
    return pool, y


def _fake_conv(
    pool: torch.Tensor, x: torch.Tensor, *args: object
) -> tuple[torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(pool), torch.empty_like(x)


_static_conv_op.register_fake(_fake_conv)
_dynamic_conv_op.register_fake(_fake_conv)


def inkling2_short_conv_chain(
    x: torch.Tensor,
    pool: torch.Tensor,
    taps: torch.Tensor,
    *,
    dyn_taps: torch.Tensor | None = None,
    rows: torch.Tensor | None = None,
    flush: tuple[torch.Tensor, int] | None = None,
    prefetch: tuple[int, int] | None = None,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    seq_lens: torch.Tensor,
    chan_offset: int,
    widest: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Torch entry of ``short_conv_chained`` for the calls of one pool in
    stream order: the first passes ``prefetch`` (and ``dyn_taps``), the middle
    ones ``rows``, ``flush`` and ``prefetch``, the last ``rows`` and
    ``flush``, and all the channels of the chain's widest stream as
    ``widest``. Every call but the last leaves its new rows to the next one.
    Returns ``(y, new rows, prefetched rows)`` (None where the call has none);
    updates ``pool`` in place."""
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    new_rows = prefetched = None
    if rows is None:
        assert flush is None and prefetch is not None
        if dyn_taps is None:
            new_pool, y, new_rows, prefetched = _chain_first_op(
                pool, x, taps, *metadata, chan_offset, widest, *prefetch
            )
        else:
            new_pool, y, new_rows, prefetched = _dynamic_chain_first_op(
                pool, x, taps, dyn_taps, *metadata, chan_offset, widest, *prefetch
            )
    else:
        assert flush is not None and dyn_taps is None
        if prefetch is None:
            new_pool, y = _chain_last_op(
                pool, x, taps, rows, flush[0], *metadata, chan_offset, widest, flush[1]
            )
        else:
            new_pool, y, new_rows, prefetched = _chain_middle_op(
                pool,
                x,
                taps,
                rows,
                flush[0],
                *metadata,
                chan_offset,
                widest,
                flush[1],
                *prefetch,
            )
    pool.copy_(new_pool)
    return y, new_rows, prefetched


@pallas.jax_op("pallas::inkling2_mini_short_conv_chain_first", donate_argnums=(0,))
def _chain_first_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    widest: int,
    prefetch_offset: int,
    prefetch_channels: int,
) -> tuple[jax.Array, ...]:
    y, pool, new_rows, prefetched = short_conv_chained(
        x,
        pool,
        taps,
        None,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
        widest=widest,
        prefetch=(prefetch_offset, prefetch_channels),
        defer=True,
    )
    return pool, y, new_rows, prefetched


@pallas.jax_op(
    "pallas::inkling2_mini_dynamic_short_conv_chain_first", donate_argnums=(0,)
)
def _dynamic_chain_first_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    widest: int,
    prefetch_offset: int,
    prefetch_channels: int,
) -> tuple[jax.Array, ...]:
    y, pool, new_rows, prefetched = short_conv_chained(
        x,
        pool,
        taps,
        dyn_taps,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
        widest=widest,
        prefetch=(prefetch_offset, prefetch_channels),
        defer=True,
    )
    return pool, y, new_rows, prefetched


@pallas.jax_op("pallas::inkling2_mini_short_conv_chain_middle", donate_argnums=(0,))
def _chain_middle_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    rows: jax.Array,
    flush: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    widest: int,
    flush_offset: int,
    prefetch_offset: int,
    prefetch_channels: int,
) -> tuple[jax.Array, ...]:
    y, pool, new_rows, prefetched = short_conv_chained(
        x,
        pool,
        taps,
        None,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
        widest=widest,
        rows=rows,
        flush=(flush, flush_offset),
        prefetch=(prefetch_offset, prefetch_channels),
        defer=True,
    )
    return pool, y, new_rows, prefetched


@pallas.jax_op("pallas::inkling2_mini_short_conv_chain_last", donate_argnums=(0,))
def _chain_last_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    rows: jax.Array,
    flush: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    widest: int,
    flush_offset: int,
) -> tuple[jax.Array, jax.Array]:
    y, pool, _, _ = short_conv_chained(
        x,
        pool,
        taps,
        None,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
        widest=widest,
        rows=rows,
        flush=(flush, flush_offset),
    )
    return pool, y


def inkling2_short_conv_read_pieces(
    x: torch.Tensor | None,
    pool: torch.Tensor,
    taps: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    dyn_taps: torch.Tensor | None = None,
    column: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    seq_lens: torch.Tensor,
    chan_offset: int,
    piece_offsets: tuple[int, int],
    piece_width: int,
    flush: tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor] | None = None,
    project: tuple[tuple[torch.Tensor, torch.Tensor], ...] = (),
) -> tuple[torch.Tensor, ...]:
    """Torch entry of ``short_conv_read_pieces`` for two piece streams, its
    own stream's new rows deferred: returns ``(y, piece rows of the first, of
    the second, new rows)``; updates ``pool`` (and ``flush``'s other pool,
    given its two piece rows and the deferred rows of this stream) in place.
    With ``project`` ``((inputs, weight), (inputs, weight))`` (the two streams'
    projections, weights ``[in, out]``), ``x`` None and ``taps`` the two
    streams' static taps, the call makes x from them. The op takes the
    weights, the taps and the pool in that order, the order in which a step
    projecting in XLA first reads them (``Inkling2Attention._kv_projection``)."""
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    args = (column, *metadata, chan_offset, *piece_offsets, piece_width)
    if project:
        assert x is None and dyn_taps is None and isinstance(taps, tuple)
        (first_inputs, first), (second_inputs, second) = project
        # One input for both read once (in the op, both arguments are it).
        shared = int(second_inputs is first_inputs)
        operands = (first_inputs, second_inputs, first, second, *taps, pool)
        if flush is None:
            new_pool, *out = _projected_read_pieces_op(*operands, *args, shared)
        else:
            other, pieces, rows = flush
            new_pool, new_other, *out = _projected_read_pieces_flush_op(
                *operands, other, *pieces, rows, *args, shared
            )
            other.copy_(new_other)
        pool.copy_(new_pool)
        return tuple(out)
    assert x is not None and isinstance(taps, torch.Tensor)
    if flush is not None:
        other, pieces, rows = flush
        if dyn_taps is None:
            new_pool, new_other, *out = _read_pieces_flush_op(
                pool, other, x, taps, *pieces, rows, *args
            )
        else:
            new_pool, new_other, *out = _dynamic_read_pieces_flush_op(
                pool, other, x, taps, dyn_taps, *pieces, rows, *args
            )
        other.copy_(new_other)
    elif dyn_taps is None:
        new_pool, *out = _read_pieces_op(pool, x, taps, *args)
    else:
        new_pool, *out = _dynamic_read_pieces_op(pool, x, taps, dyn_taps, *args)
    pool.copy_(new_pool)
    return tuple(out)


def _read_pieces(
    pool: jax.Array,
    x: jax.Array | None,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    column: jax.Array,
    metadata: tuple[jax.Array, ...],
    chan_offset: int,
    piece_offsets: tuple[int, int],
    piece_width: int,
    flush: tuple[jax.Array, tuple[jax.Array, ...], jax.Array] | None = None,
    project: tuple[tuple[jax.Array, jax.Array], ...] = (),
) -> tuple[jax.Array, ...]:
    y, pool, pieces, other, new_rows = short_conv_read_pieces(
        x,
        pool,
        taps,
        dyn_taps,
        *metadata,
        chan_offset=chan_offset,
        column=column,
        piece_offsets=piece_offsets,
        piece_width=piece_width,
        flush=None if flush is None else flush[:2],
        flush_rows=None if flush is None else flush[2],
        defer=True,
        project=project,
    )
    out = (y, *pieces, new_rows)
    return (pool, *out) if other is None else (pool, other, *out)


@pallas.jax_op("pallas::inkling2_mini_short_conv_read_pieces", donate_argnums=(0,))
def _read_pieces_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    column: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    first_offset: int,
    second_offset: int,
    piece_width: int,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    return _read_pieces(
        pool,
        x,
        taps,
        None,
        column,
        metadata,
        chan_offset,
        (first_offset, second_offset),
        piece_width,
    )


@pallas.jax_op(
    "pallas::inkling2_mini_dynamic_short_conv_read_pieces", donate_argnums=(0,)
)
def _dynamic_read_pieces_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array,
    column: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    first_offset: int,
    second_offset: int,
    piece_width: int,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    return _read_pieces(
        pool,
        x,
        taps,
        dyn_taps,
        column,
        metadata,
        chan_offset,
        (first_offset, second_offset),
        piece_width,
    )


def _fake_read_pieces(
    pool: torch.Tensor, x: torch.Tensor, *args: object
) -> tuple[torch.Tensor, ...]:
    piece_width = args[-1]
    assert isinstance(piece_width, int)
    piece = _slot_rows(pool, piece_width)
    return (
        torch.empty_like(pool),
        torch.empty_like(x),
        piece,
        torch.empty_like(piece),
        _slot_rows(pool, x.shape[1]),
    )


@pallas.jax_op(
    "pallas::inkling2_mini_short_conv_read_pieces_flush", donate_argnums=(0, 1)
)
def _read_pieces_flush_op(
    pool: jax.Array,
    other: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    first_rows: jax.Array,
    second_rows: jax.Array,
    rows: jax.Array,
    column: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    first_offset: int,
    second_offset: int,
    piece_width: int,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    return _read_pieces(
        pool,
        x,
        taps,
        None,
        column,
        metadata,
        chan_offset,
        (first_offset, second_offset),
        piece_width,
        flush=(other, (first_rows, second_rows), rows),
    )


@pallas.jax_op(
    "pallas::inkling2_mini_dynamic_short_conv_read_pieces_flush",
    donate_argnums=(0, 1),
)
def _dynamic_read_pieces_flush_op(
    pool: jax.Array,
    other: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array,
    first_rows: jax.Array,
    second_rows: jax.Array,
    rows: jax.Array,
    column: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    first_offset: int,
    second_offset: int,
    piece_width: int,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    return _read_pieces(
        pool,
        x,
        taps,
        dyn_taps,
        column,
        metadata,
        chan_offset,
        (first_offset, second_offset),
        piece_width,
        flush=(other, (first_rows, second_rows), rows),
    )


def _fake_read_pieces_flush(
    pool: torch.Tensor, other: torch.Tensor, x: torch.Tensor, *args: object
) -> tuple[torch.Tensor, ...]:
    new_pool, *out = _fake_read_pieces(pool, x, *args)
    return new_pool, torch.empty_like(other), *out


@pallas.jax_op(
    "pallas::inkling2_mini_projected_short_conv_read_pieces", donate_argnums=(6,)
)
def _projected_read_pieces_op(
    first_inputs: jax.Array,
    second_inputs: jax.Array,
    first_weight: jax.Array,
    second_weight: jax.Array,
    first_taps: jax.Array,
    second_taps: jax.Array,
    pool: jax.Array,
    column: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    first_offset: int,
    second_offset: int,
    piece_width: int,
    shared: int,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    return _read_pieces(
        pool,
        None,
        jnp.concatenate([first_taps, second_taps], axis=1),
        None,
        column,
        metadata,
        chan_offset,
        (first_offset, second_offset),
        piece_width,
        project=_projections(
            first_inputs, second_inputs, first_weight, second_weight, shared
        ),
    )


@pallas.jax_op(
    "pallas::inkling2_mini_projected_short_conv_read_pieces_flush",
    donate_argnums=(6, 7),
)
def _projected_read_pieces_flush_op(
    first_inputs: jax.Array,
    second_inputs: jax.Array,
    first_weight: jax.Array,
    second_weight: jax.Array,
    first_taps: jax.Array,
    second_taps: jax.Array,
    pool: jax.Array,
    other: jax.Array,
    first_rows: jax.Array,
    second_rows: jax.Array,
    rows: jax.Array,
    column: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
    first_offset: int,
    second_offset: int,
    piece_width: int,
    shared: int,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    return _read_pieces(
        pool,
        None,
        jnp.concatenate([first_taps, second_taps], axis=1),
        None,
        column,
        metadata,
        chan_offset,
        (first_offset, second_offset),
        piece_width,
        flush=(other, (first_rows, second_rows), rows),
        project=_projections(
            first_inputs, second_inputs, first_weight, second_weight, shared
        ),
    )


def _projections(
    first_inputs: jax.Array,
    second_inputs: jax.Array,
    first_weight: jax.Array,
    second_weight: jax.Array,
    shared: int,
) -> tuple[tuple[jax.Array, jax.Array], ...]:
    """A projecting call's ``project``; with ``shared``, both inputs are the
    first (the kernel then reads them once)."""
    second_inputs = first_inputs if shared else second_inputs
    return (first_inputs, first_weight), (second_inputs, second_weight)


def _projected_x(
    inputs: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """An empty x of a projecting call."""
    return inputs.new_empty((inputs.shape[0], first.shape[1] + second.shape[1]))


def _fake_projected_read_pieces(
    first_inputs: torch.Tensor,
    second_inputs: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_taps: torch.Tensor,
    second_taps: torch.Tensor,
    pool: torch.Tensor,
    *args: object,
) -> tuple[torch.Tensor, ...]:
    x = _projected_x(first_inputs, first, second)
    return _fake_read_pieces(pool, x, *args[:-1])


def _fake_projected_read_pieces_flush(
    first_inputs: torch.Tensor,
    second_inputs: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_taps: torch.Tensor,
    second_taps: torch.Tensor,
    pool: torch.Tensor,
    other: torch.Tensor,
    *args: object,
) -> tuple[torch.Tensor, ...]:
    x = _projected_x(first_inputs, first, second)
    return _fake_read_pieces_flush(pool, other, x, *args[:-1])


_read_pieces_op.register_fake(_fake_read_pieces)
_dynamic_read_pieces_op.register_fake(_fake_read_pieces)
_read_pieces_flush_op.register_fake(_fake_read_pieces_flush)
_dynamic_read_pieces_flush_op.register_fake(_fake_read_pieces_flush)
_projected_read_pieces_op.register_fake(_fake_projected_read_pieces)
_projected_read_pieces_flush_op.register_fake(_fake_projected_read_pieces_flush)


def inkling2_write_pieces(
    pool: torch.Tensor,
    column: torch.Tensor,
    pieces: tuple[torch.Tensor, torch.Tensor],
    piece_offsets: tuple[int, int],
    rows: torch.Tensor,
    chan_offset: int,
) -> None:
    """Torch entry of ``write_pieces`` for two piece streams and a deferred
    stream's rows at ``chan_offset``; updates ``pool`` in place."""
    pool.copy_(
        _write_pieces_op(pool, column, *pieces, rows, *piece_offsets, chan_offset)
    )


@pallas.jax_op("pallas::inkling2_mini_short_conv_write_pieces", donate_argnums=(0,))
def _write_pieces_op(
    pool: jax.Array,
    column: jax.Array,
    first: jax.Array,
    second: jax.Array,
    rows: jax.Array,
    first_offset: int,
    second_offset: int,
    chan_offset: int,
) -> jax.Array:
    return write_pieces(
        pool,
        column,
        (first, second),
        (first_offset, second_offset),
        (rows, chan_offset),
    )


@_write_pieces_op.register_fake
def _(pool: torch.Tensor, *args: object) -> torch.Tensor:
    del args
    return torch.empty_like(pool)


def _slot_rows(pool: torch.Tensor, channels: int) -> torch.Tensor:
    """An empty ``[K - 1, num_slots, channels]`` slot-row array of ``pool``."""
    return pool.new_empty((pool.shape[1], pool.shape[0], channels))


def _fake_chain(
    pool: torch.Tensor, x: torch.Tensor, *args: object
) -> tuple[torch.Tensor, ...]:
    prefetch_channels = args[-1]
    assert isinstance(prefetch_channels, int)
    return (
        torch.empty_like(pool),
        torch.empty_like(x),
        _slot_rows(pool, x.shape[1]),
        _slot_rows(pool, prefetch_channels),
    )


_chain_first_op.register_fake(_fake_chain)
_dynamic_chain_first_op.register_fake(_fake_chain)
_chain_middle_op.register_fake(_fake_chain)
_chain_last_op.register_fake(_fake_conv)


def inkling2_exchange_rows(
    partial: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    tp_size: int,
    history: int,
) -> torch.Tensor:
    """Torch entry of ``exchange_rows``."""
    return _exchange_rows_op(
        partial, query_start_loc, request_distribution, tp_size, history
    )


def inkling2_exchange_block_rows(
    partial: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    block_positions: torch.Tensor,
    tp_size: int,
    history: int,
) -> torch.Tensor:
    """Torch entry of ``exchange_rows`` of a ``partial`` whose row blocks are
    permuted (``block_positions``)."""
    return _exchange_block_rows_op(
        partial,
        query_start_loc,
        request_distribution,
        block_positions,
        tp_size,
        history,
    )


def inkling2_shard_exchange_rows(
    x_shard: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    rank: torch.Tensor,
    tp_size: int,
    history: int,
) -> torch.Tensor:
    """Torch entry of ``shard_exchange_rows``."""
    return _shard_exchange_rows_op(
        x_shard, query_start_loc, request_distribution, rank, tp_size, history
    )


def inkling2_sharded_short_conv(
    x_shard: torch.Tensor,
    exchanged: torch.Tensor,
    pool: torch.Tensor,
    taps: torch.Tensor,
    *,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    seq_lens: torch.Tensor,
    rank: torch.Tensor,
    tp_size: int,
    chan_offset: int,
) -> torch.Tensor:
    """Torch entry of ``sharded_short_conv``; updates ``pool`` in place."""
    new_pool, y = _sharded_conv_op(
        pool,
        x_shard,
        exchanged,
        taps,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        rank,
        tp_size,
        chan_offset,
    )
    pool.copy_(new_pool)
    return y


@pallas.jax_op("pallas::inkling2_mini_exchange_rows")
def _exchange_rows_op(
    partial: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    tp_size: int,
    history: int,
) -> jax.Array:
    return exchange_rows(
        partial,
        query_start_loc,
        request_distribution,
        tp_size=tp_size,
        history=history,
    )


@_exchange_rows_op.register_fake
def _(
    partial: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    tp_size: int,
    history: int,
) -> torch.Tensor:
    del request_distribution
    rows = (tp_size - 1 + query_start_loc.shape[0] - 1) * history
    return partial.new_empty((rows, partial.shape[1]))


@pallas.jax_op("pallas::inkling2_mini_exchange_block_rows")
def _exchange_block_rows_op(
    partial: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    block_positions: jax.Array,
    tp_size: int,
    history: int,
) -> jax.Array:
    return exchange_rows(
        partial,
        query_start_loc,
        request_distribution,
        tp_size=tp_size,
        history=history,
        block_positions=block_positions,
    )


@_exchange_block_rows_op.register_fake
def _(
    partial: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    block_positions: torch.Tensor,
    tp_size: int,
    history: int,
) -> torch.Tensor:
    del request_distribution, block_positions
    rows = (tp_size - 1 + query_start_loc.shape[0] - 1) * history
    return partial.new_empty((rows, partial.shape[1]))


@pallas.jax_op("pallas::inkling2_mini_shard_exchange_rows")
def _shard_exchange_rows_op(
    x_shard: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    rank: jax.Array,
    tp_size: int,
    history: int,
) -> jax.Array:
    return shard_exchange_rows(
        x_shard,
        query_start_loc,
        request_distribution,
        rank,
        tp_size=tp_size,
        history=history,
    )


@_shard_exchange_rows_op.register_fake
def _(
    x_shard: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    rank: torch.Tensor,
    tp_size: int,
    history: int,
) -> torch.Tensor:
    del request_distribution, rank
    rows = (tp_size - 1 + query_start_loc.shape[0] - 1) * history
    return x_shard.new_empty((rows, x_shard.shape[1]))


@pallas.jax_op("pallas::inkling2_mini_sharded_short_conv", donate_argnums=(0,))
def _sharded_conv_op(
    pool: jax.Array,
    x_shard: jax.Array,
    exchanged: jax.Array,
    taps: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    rank: jax.Array,
    tp_size: int,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array]:
    y, pool = sharded_short_conv(
        x_shard,
        exchanged,
        pool,
        taps,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        rank,
        tp_size=tp_size,
        chan_offset=chan_offset,
        kernel=sharded_conv.supports(*x_shard.shape, taps.shape[0] - 1),
    )
    return pool, y


_sharded_conv_op.register_fake(_fake_conv)
