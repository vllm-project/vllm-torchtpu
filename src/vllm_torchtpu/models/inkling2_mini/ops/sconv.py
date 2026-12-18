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

The state of every stream of a layer lives in one pool ``[num_slots, R,
D_total]``, ``R >= K - 1``: a stream owns channels ``[chan_offset, chan_offset
+ C)`` and its first ``K - 1`` rows hold the request's last ``K - 1`` inputs,
oldest first (later rows are spare). A request's slot is
``state_indices[r]``. Per-token taps are why this does not reuse
``layers/core/causal_conv1d.py``, whose taps are per channel.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc
from vllm_torchtpu.models.inkling2_mini.kernels.scatter_row_pairs import (
    scatter_row_pairs,
)
from vllm_torchtpu.models.inkling2_mini.kernels.short_conv_planes import (
    planes_conv_step,
    planes_fit,
    planes_read_step,
    planes_write_step,
    scalar_table,
)
from vllm_torchtpu.models.inkling2_mini.kernels.short_conv_rows import (
    rows_fit,
    tiled_short_conv,
)
from vllm_torchtpu.models.inkling2_mini.kernels.short_conv_step import (
    short_conv_step,
    step_fits,
)

# Steps of up to this many tokens (the decode buckets) run as one Pallas
# step-kernel call when it fits VMEM. Its fp32 staging grows with the token
# count, so larger steps take the path that tiles the rows.
_STEP_KERNEL_MAX_TOKENS = 128
# On steps of more than PLANES_MIN_TOKENS and up to PLANES_MAX_TOKENS tokens
# (the 32-token decode bucket) a layer visit's first conv reads every stream's
# state, its later convs take it from there and its last writes every
# stream's new state (``planes_kv_convs``); other steps read and write state
# per stream. The 16-token bucket stays per stream: in that
# program the planes made the MoE routing fusion and all-reduces slower than
# the conv kernels they saved.
PLANES_MIN_TOKENS = 16
PLANES_MAX_TOKENS = 32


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
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(y [T, C] in x.dtype, updated pool)``.

    Args:
      x: ``[T, C]`` inputs; tokens past the active requests are padding.
      pool: ``[num_slots, R >= K - 1, D_total]`` carried inputs.
      taps: ``[K, C]`` static taps by lag.
      dyn_taps: ``[T, H, K]`` per-token taps by lag shared by the ``C / H``
        channels of each head, or None.
      state_indices: ``[max_num_seqs]`` pool slot of each request.
      query_start_loc: ``[max_num_seqs + 1]``.
      request_distribution: ``[3]``, active request count at index 2.
      seq_lens: ``[max_num_seqs]`` lengths including this step's tokens.
      chan_offset: first pool channel of this stream.
      interpret: run the Pallas kernels in interpret mode (CPU tests).
    """
    (y,), pool = ragged_short_convs(
        (x,),
        pool,
        (taps,),
        None if dyn_taps is None else (dyn_taps,),
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
        interpret=interpret,
    )
    return y, pool


def ragged_short_convs(
    xs: Sequence[jax.Array],
    pool: jax.Array,
    taps: Sequence[jax.Array],
    dyn_taps: Sequence[jax.Array] | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    chan_offset: int,
    interpret: bool = False,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """``ragged_short_conv`` of streams that own adjacent pool channels, the
    first from ``chan_offset``; small steps run all of them in one kernel
    call. Returns ``(ys, updated pool)``."""
    num_tokens = xs[0].shape[0]
    kernel_size = taps[0].shape[0]
    history = kernel_size - 1
    num_slots = pool.shape[0]
    max_num_seqs = state_indices.shape[0]
    offsets = [chan_offset]
    for i, (x, stream_taps) in enumerate(zip(xs, taps, strict=True)):
        if (
            x.shape[0] != num_tokens
            or stream_taps.shape != (kernel_size, x.shape[1])
            or pool.shape[1] < history
        ):
            raise ValueError(
                f"Taps {stream_taps.shape} and pool {pool.shape} do not fit x "
                f"{x.shape}."
            )
        if dyn_taps is not None:
            heads = dyn_taps[i].shape[1]
            if dyn_taps[i].shape != (num_tokens, heads, kernel_size) or (
                x.shape[1] % heads
            ):
                raise ValueError(f"Bad dyn_taps {dyn_taps[i].shape} for x {x.shape}.")
        offsets.append(offsets[-1] + x.shape[1])
    if offsets[-1] > pool.shape[2]:
        raise ValueError(
            f"Channels [{chan_offset}, {offsets[-1]}) exceed the pool width "
            f"{pool.shape[2]}."
        )
    channels = offsets[-1] - chan_offset

    slots = _request_slots(
        num_tokens, num_slots, state_indices, query_start_loc,
        request_distribution, seq_lens,
    )  # fmt: skip
    qsl, query_lens, total_tokens = slots.qsl, slots.query_lens, slots.total_tokens
    use_state, keep = slots.use_state, slots.keep
    read_slots, write_slots = slots.read_slots, slots.write_slots
    step_weights_shape = (
        (kernel_size, channels)
        if dyn_taps is None
        else (kernel_size, num_tokens, channels)
    )

    # The streams take the step kernel together or not at all.
    if num_tokens > _STEP_KERNEL_MAX_TOKENS or not step_fits(
        num_tokens, channels, max_num_seqs, history, pool.dtype, step_weights_shape
    ):
        ys = []
        for i, x in enumerate(xs):
            if dyn_taps is None and rows_fit(
                num_tokens, x.shape[1], max_num_seqs, history, pool.dtype
            ):
                y, pool = tiled_short_conv(
                    x,
                    pool,
                    taps[i],
                    qsl[:-1],
                    query_lens,
                    read_slots,
                    write_slots,
                    total_tokens,
                    chan_offset=offsets[i],
                    interpret=interpret,
                )
            else:
                y, pool = _xla_short_conv(
                    x,
                    pool,
                    taps[i],
                    None if dyn_taps is None else dyn_taps[i],
                    state_indices,
                    qsl,
                    query_lens,
                    total_tokens,
                    use_state,
                    keep,
                    chan_offset=offsets[i],
                    interpret=interpret,
                )
            ys.append(y)
        return tuple(ys), pool

    weights = _step_weights(xs, taps, dyn_taps)
    return short_conv_step(
        xs,
        pool,
        weights,
        qsl[:-1],
        query_lens,
        read_slots,
        write_slots,
        total_tokens,
        num_tap_sets=1 if dyn_taps is None else 2,
        chan_offset=chan_offset,
        interpret=interpret,
    )


class _RequestSlots(NamedTuple):
    qsl: jax.Array  # [S + 1] clipped to the valid requests
    query_lens: jax.Array  # [S]
    total_tokens: jax.Array  # scalar: real tokens of the step
    use_state: jax.Array  # [S] the request reads its carried state
    keep: jax.Array  # [S] the request's new state is kept
    read_slots: jax.Array  # [S] slot of the carried state, -1 for none (zeros)
    write_slots: jax.Array  # [S] slot taking the new state, -1 for none


def _request_slots(
    num_tokens: int,
    num_slots: int,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
) -> _RequestSlots:
    """Which pool slot each request of the step reads and writes."""
    max_num_seqs = state_indices.shape[0]
    num_valid_seqs, qsl, query_lens = clip_query_start_loc(
        query_start_loc, request_distribution
    )
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    seq = jnp.arange(max_num_seqs, dtype=jnp.int32)
    valid_slot = (state_indices >= 0) & (state_indices < num_slots)
    active = valid_slot & (seq < num_valid_seqs)
    use_state = active & (seq_lens > query_lens)
    keep = active & (query_lens > 0) & (qsl[1:] <= total_tokens)
    # Each slot takes the new rows of the first kept request that owns it.
    earlier = seq[None, :] < seq[:, None]
    shadowed = jnp.any(
        earlier & keep[None, :] & (state_indices[None, :] == state_indices[:, None]),
        axis=1,
    )
    return _RequestSlots(
        qsl=qsl,
        query_lens=query_lens,
        total_tokens=total_tokens,
        use_state=use_state,
        keep=keep,
        read_slots=jnp.where(use_state, state_indices, -1),
        write_slots=jnp.where(keep & ~shadowed, state_indices, -1),
    )


def _step_weights(
    xs: Sequence[jax.Array],
    taps: Sequence[jax.Array],
    dyn_taps: Sequence[jax.Array] | None,
) -> list[jax.Array]:
    """The step kernels' weights per stream: the static taps ``[K, C]``, or
    with dynamic taps fp32 per-token weights ``[K, T, C]``."""
    if dyn_taps is None:
        return list(taps)
    weights = []
    for x, stream_taps, dyn in zip(xs, taps, dyn_taps, strict=True):
        per_channel = jnp.repeat(dyn.astype(jnp.float32), x.shape[1] // dyn.shape[1], 1)
        weights.append(
            stream_taps.astype(jnp.float32)[:, None, :]
            + jnp.transpose(per_channel, (2, 0, 1))
        )
    return weights


def _xla_short_conv(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
    dyn_taps: jax.Array | None,
    state_indices: jax.Array,
    qsl: jax.Array,
    query_lens: jax.Array,
    total_tokens: jax.Array,
    use_state: jax.Array,
    keep: jax.Array,
    *,
    chan_offset: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    """One stream of ``ragged_short_convs`` in XLA, for steps the step kernel
    does not take."""
    num_tokens, channels = x.shape
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_slots = pool.shape[0]
    max_num_seqs = state_indices.shape[0]
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    starts = qsl[:-1]
    static_taps = taps.astype(jnp.float32)
    heads = None if dyn_taps is None else dyn_taps.shape[1]
    channel_slice = slice(chan_offset, chan_offset + channels)
    state = (slice(None), slice(history), channel_slice)
    slot = jnp.where(use_state, state_indices, 0)
    # Each request's carried rows, as one row gather from the pool's channels
    # in (history row, slot) order: a gather of [K - 1, C] slot windows from
    # the 3-D pool lowers to a loop over requests on TPU.
    pool_rows = jnp.swapaxes(pool[state], 0, 1)
    window = _split(
        jnp.where(
            jnp.tile(use_state, history)[:, None],
            pool_rows.reshape(history * num_slots, channels)[
                jnp.concatenate([h * num_slots + slot for h in range(history)])
            ],
            0,
        ),
        history,
    )  # window[h]: [max_num_seqs, C], row h of each request's carried inputs

    def tap_weights(dyn: jax.Array | None) -> list[jax.Array]:
        """Per-lag fp32 weights of the tokens whose dynamic taps are ``dyn``."""
        if dyn is None:
            return [static_taps[lag] for lag in range(kernel_size)]
        per_channel = jnp.repeat(dyn.astype(jnp.float32), channels // heads, 1)
        return [static_taps[lag] + per_channel[:, :, lag] for lag in range(kernel_size)]

    num_tap_sets = 1 if dyn_taps is None else 2
    norm = math.sqrt(num_tap_sets * kernel_size + 1)

    def conv(current: jax.Array, shifted: list[jax.Array], weights) -> jax.Array:
        acc = current.astype(jnp.float32)
        for lag in range(kernel_size):
            acc = acc + weights[lag] * shifted[lag].astype(jnp.float32)
        return acc / norm

    # Tokens at least K - 1 past their request's start read only x.
    y = conv(
        x,
        [jnp.pad(x, ((lag, 0), (0, 0)))[:num_tokens] for lag in range(kernel_size)],
        tap_weights(dyn_taps),
    )
    y = jnp.where((token < total_tokens)[:, None], y, 0).astype(x.dtype)

    # The first K - 1 tokens of each request ("heads", offset j) also read the
    # window: lag `lag` of head j is x row j - lag, or window row
    # K - 1 - lag + j while j < lag.
    # One row gather of x for the heads and for the new windows' last rows.
    x_rows = jnp.concatenate(
        [starts + j for j in range(history)]
        + [starts + query_lens - history + h for h in range(history)]
    )
    x_rows = jnp.clip(x_rows, 0, num_tokens - 1)
    x_split = _split(x[x_rows], 2 * history)
    x_head, x_last = x_split[:history], x_split[history:]
    dyn_head = (
        [None] * history
        if dyn_taps is None
        else _split(dyn_taps[x_rows[: history * max_num_seqs]], history)
    )
    head_y = []
    for j in range(history):
        shifted = [
            x_head[j - lag] if j >= lag else window[history - lag + j]
            for lag in range(kernel_size)
        ]
        head_y.append(
            conv(x_head[j], shifted, tap_weights(dyn_head[j])).astype(x.dtype)
        )
    head_valid = [
        (j < query_lens) & (starts + j < total_tokens) for j in range(history)
    ]
    y = _merge_heads(y, head_y, head_valid, qsl, total_tokens, interpret=interpret)

    # The last `history` inputs of [window, x] for each request.
    # Each slot takes the window of the kept request that owns it, if any; a
    # gather and a static-slice update instead of a scatter (see ragged.py).
    owner = keep[None, :] & (
        state_indices[None, :] == jnp.arange(num_slots, dtype=jnp.int32)[:, None]
    )
    owned = owner.any(axis=1)[:, None, None]
    first_owner = jnp.argmax(owner, axis=1)
    new_rows = []
    for h in range(history):
        local = query_lens - history + h
        window_row = jnp.clip(query_lens + h, 0, history - 1)
        from_window = window[history - 1]
        for k in range(history - 1):
            from_window = jnp.where((window_row == k)[:, None], window[k], from_window)
        new_rows.append(jnp.where((local >= 0)[:, None], x_last[h], from_window))
    # Row h of slot s is new row h of its owner: one gather in (h, s) order.
    owned_rows = jnp.concatenate(new_rows)[
        jnp.concatenate([h * max_num_seqs + first_owner for h in range(history)])
    ]
    owned_rows = jnp.swapaxes(owned_rows.reshape(history, num_slots, channels), 0, 1)
    updated = jnp.where(owned, owned_rows.astype(pool.dtype), pool[state])
    # Whole slot rows, spare ones kept: an update of only the state rows
    # lowers to a scatter.
    updated = jnp.concatenate([updated, pool[:, history:, channel_slice]], axis=1)
    pool = pool.at[:, :, channel_slice].set(updated)
    return y, pool


def _split(rows: jax.Array, parts: int) -> list[jax.Array]:
    """``rows`` cut into ``parts`` equal consecutive blocks."""
    size = rows.shape[0] // parts
    return [rows[i * size : (i + 1) * size] for i in range(parts)]


def _merge_heads(
    y: jax.Array,
    head_y: list[jax.Array],
    head_valid: list[jax.Array],
    qsl: jax.Array,
    total_tokens: jax.Array,
    *,
    interpret: bool,
) -> jax.Array:
    """``y`` with token ``qsl[r] + j`` replaced by ``head_y[j][r]`` wherever
    ``head_valid[j][r]``: the tokens at offset ``j < len(head_y)`` of their
    request."""
    num_tokens = y.shape[0]
    history = len(head_y)
    num_seqs = qsl.shape[0] - 1
    table = jnp.concatenate(head_y)  # row j * num_seqs + r

    def merged(token: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Whether each of ``token`` is a head, and its merged output."""
        sequence_ids = jnp.sum(
            qsl[None, 1:num_seqs] <= token[:, None], axis=1, dtype=jnp.int32
        )
        offset = token - qsl[sequence_ids]
        # The same tokens as head_valid, indexed by token instead of (j, r).
        is_head = (offset < history) & (token < total_tokens)
        index = jnp.clip(offset, 0, history - 1) * num_seqs + sequence_ids
        return is_head, jnp.where(is_head[:, None], table[index], y[token])

    if num_tokens % 2:  # Row pairs need an even token count.
        return merged(jnp.arange(num_tokens, dtype=jnp.int32))[1]
    # Heads in request order, so the two heads sharing a pair are adjacent;
    # the pair is written once, by its first head.
    head = jnp.stack([qsl[:-1] + j for j in range(history)], axis=1).reshape(-1)
    valid = jnp.stack(head_valid, axis=1).reshape(-1)
    first_row = head - head % 2
    is_head, rows = merged(jnp.stack([first_row, first_row + 1], axis=1).reshape(-1))
    first_is_head = is_head.reshape(-1, 2)[:, 0]
    write = valid & ((head % 2 == 0) | ~first_is_head)
    return scatter_row_pairs(
        y, rows, jnp.where(write, head // 2, -1), interpret=interpret
    )


def on_planes_path(
    num_tokens: int, pool: jax.Array | torch.Tensor, kernel_size: int, num_seqs: int
) -> bool:
    """Whether a step's visits share one state read and one state write per
    visit (the planes path). Only the token count may be symbolic (in a
    trace), so it is compared last and only against a constant: anything else
    would specialize the traced bucket."""
    return (
        kernel_size == 4
        and tuple(pool.shape[1:2]) == (4,)
        and str(pool.dtype).endswith("bfloat16")
        and planes_fit(PLANES_MAX_TOKENS, pool.shape[2], num_seqs)
        and PLANES_MIN_TOKENS < num_tokens <= PLANES_MAX_TOKENS
    )


def _planes_read(
    pool: jax.Array,
    xs: tuple[jax.Array, jax.Array],
    taps: tuple[jax.Array, jax.Array],
    dyn_taps: tuple[jax.Array, jax.Array] | None,
    metadata: tuple[jax.Array, ...],
    *,
    interpret: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, jax.Array], jax.Array, jax.Array]:
    """``(ys, planes, kv_rows, table)`` of a planes-path visit's key and
    value convs (the pool's first channels): every request's window as
    planes, the two streams' new windows and the step's scalar table, which
    the visit's later convs take (``planes_read_step``)."""
    slots = _request_slots(xs[0].shape[0], pool.shape[0], *metadata)
    table = scalar_table(
        slots.qsl[:-1],
        slots.query_lens,
        slots.read_slots,
        slots.write_slots,
        slots.total_tokens,
    )
    ys, planes, kv_rows, pool = planes_read_step(
        xs,
        pool,
        _step_weights(xs, taps, dyn_taps),
        table,
        num_tap_sets=1 if dyn_taps is None else 2,
        interpret=interpret,
    )
    return ys, planes, kv_rows, table, pool


class ConvPlanes(NamedTuple):
    """What a planes-path visit's convs hand on (``planes_kv_convs``):
    every request's window per token as two ``[T, D]`` planes, the key and
    value streams' new windows ``[2, S, C_kv]`` and the scalar table (all
    int32 across the torch boundary, the kernels' uint32 bits), and, after
    the attention-output conv, its input, whose new windows the visit's last
    conv writes."""

    even: torch.Tensor
    odd: torch.Tensor
    kv_rows: torch.Tensor
    table: torch.Tensor
    carried: torch.Tensor | None = None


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
    """Torch entry of ``ragged_short_conv``; updates ``pool`` in place."""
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
    y, pool = ragged_short_conv(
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
    y, pool = ragged_short_conv(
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


def inkling2_short_conv_pair(
    xs: tuple[torch.Tensor, torch.Tensor],
    pool: torch.Tensor,
    taps: tuple[torch.Tensor, torch.Tensor],
    *,
    dyn_taps: tuple[torch.Tensor, torch.Tensor] | None = None,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    seq_lens: torch.Tensor,
    chan_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``inkling2_short_conv`` of two streams at adjacent pool channels, the
    first from ``chan_offset``, in one op; updates ``pool`` in place."""
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    if dyn_taps is None:
        new_pool, *ys = _static_conv_pair_op(pool, *xs, *taps, *metadata, chan_offset)
    else:
        new_pool, *ys = _dynamic_conv_pair_op(
            pool, *xs, *taps, *dyn_taps, *metadata, chan_offset
        )
    pool.copy_(new_pool)
    return ys[0], ys[1]


@pallas.jax_op("pallas::inkling2_mini_short_conv_pair", donate_argnums=(0,))
def _static_conv_pair_op(
    pool: jax.Array,
    x0: jax.Array,
    x1: jax.Array,
    taps0: jax.Array,
    taps1: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    ys, pool = ragged_short_convs(
        (x0, x1),
        pool,
        (taps0, taps1),
        None,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
    )
    return pool, *ys


@pallas.jax_op("pallas::inkling2_mini_dynamic_short_conv_pair", donate_argnums=(0,))
def _dynamic_conv_pair_op(
    pool: jax.Array,
    x0: jax.Array,
    x1: jax.Array,
    taps0: jax.Array,
    taps1: jax.Array,
    dyn_taps0: jax.Array,
    dyn_taps1: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    ys, pool = ragged_short_convs(
        (x0, x1),
        pool,
        (taps0, taps1),
        (dyn_taps0, dyn_taps1),
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
    )
    return pool, *ys


def planes_kv_convs(
    pool: torch.Tensor,
    xs: tuple[torch.Tensor, torch.Tensor],
    taps: tuple[torch.Tensor, torch.Tensor],
    dyn_taps: tuple[torch.Tensor, torch.Tensor] | None,
    metadata: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, ConvPlanes]:
    """A planes-path visit's key and value convs (``on_planes_path``);
    returns ``(y_k, y_v, planes)``. Reads ``pool`` only: the visit's last
    conv (``planes_write``) writes these streams' new state."""
    if dyn_taps is None:
        outs = _planes_read_op(pool, *xs, *taps, *metadata)
    else:
        outs = _planes_read_dyn_op(pool, *xs, *taps, *dyn_taps, *metadata)
    new_pool, y_k, y_v, *planes = outs
    # The read call writes nothing; the alias keeps the pool's in-place
    # chain through the visit's three calls.
    pool.copy_(new_pool)
    return y_k, y_v, ConvPlanes(*planes)


def planes_conv(
    x: torch.Tensor, taps: torch.Tensor, planes: ConvPlanes, chan_offset: int
) -> tuple[torch.Tensor, ConvPlanes]:
    """A static-tap stream after its visit's ``planes_kv_convs``, not the
    visit's last: returns ``(y, planes)`` with ``x`` carried on to the last
    conv, which writes this stream's new state."""
    assert planes.carried is None
    y = _planes_conv_op(x, taps, planes.even, planes.odd, planes.table, chan_offset)
    return y, ConvPlanes(planes.even, planes.odd, planes.kv_rows, planes.table, x)


def planes_write(
    pool: torch.Tensor,
    x: torch.Tensor,
    taps: torch.Tensor,
    planes: ConvPlanes,
    chan_offset: int,
) -> torch.Tensor:
    """The visit's last static-tap stream after ``planes_conv``; writes every
    stream's new state into ``pool`` in place."""
    assert planes.carried is not None
    new_pool, y = _planes_write_op(
        pool, x, taps, planes.carried, planes.kv_rows, planes.even, planes.odd,
        planes.table, chan_offset,
    )  # fmt: skip
    pool.copy_(new_pool)
    return y


def _to_torch(*words: jax.Array) -> tuple[jax.Array, ...]:
    return tuple(jax.lax.bitcast_convert_type(w, jnp.int32) for w in words)


def _from_torch(*words: jax.Array) -> tuple[jax.Array, ...]:
    return tuple(jax.lax.bitcast_convert_type(w, jnp.uint32) for w in words)


@pallas.jax_op("pallas::inkling2_mini_planes_read", donate_argnums=(0,))
def _planes_read_op(
    pool: jax.Array,
    x0: jax.Array,
    x1: jax.Array,
    taps0: jax.Array,
    taps1: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    (y0, y1), planes, kv_rows, table, pool = _planes_read(
        pool, (x0, x1), (taps0, taps1), None, metadata
    )
    return pool, y0, y1, *_to_torch(*planes, kv_rows), table


@pallas.jax_op("pallas::inkling2_mini_planes_read_dyn", donate_argnums=(0,))
def _planes_read_dyn_op(
    pool: jax.Array,
    x0: jax.Array,
    x1: jax.Array,
    taps0: jax.Array,
    taps1: jax.Array,
    dyn_taps0: jax.Array,
    dyn_taps1: jax.Array,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    seq_lens: jax.Array,
) -> tuple[jax.Array, ...]:
    metadata = (state_indices, query_start_loc, request_distribution, seq_lens)
    (y0, y1), planes, kv_rows, table, pool = _planes_read(
        pool, (x0, x1), (taps0, taps1), (dyn_taps0, dyn_taps1), metadata
    )
    return pool, y0, y1, *_to_torch(*planes, kv_rows), table


@pallas.jax_op("pallas::inkling2_mini_planes_conv")
def _planes_conv_op(
    x: jax.Array,
    taps: jax.Array,
    even: jax.Array,
    odd: jax.Array,
    table: jax.Array,
    chan_offset: int,
) -> jax.Array:
    return planes_conv_step(
        x, taps, _from_torch(even, odd), table, chan_offset=chan_offset
    )


@pallas.jax_op("pallas::inkling2_mini_planes_write", donate_argnums=(0,))
def _planes_write_op(
    pool: jax.Array,
    x: jax.Array,
    taps: jax.Array,
    carried: jax.Array,
    kv_rows: jax.Array,
    even: jax.Array,
    odd: jax.Array,
    table: jax.Array,
    chan_offset: int,
) -> tuple[jax.Array, jax.Array]:
    (kv_rows,) = _from_torch(kv_rows)
    y, pool = planes_write_step(
        x, taps, carried, kv_rows, _from_torch(even, odd), pool, table,
        chan_offset=chan_offset,
    )  # fmt: skip
    return pool, y


def _fake_conv(
    pool: torch.Tensor, x: torch.Tensor, *args: object
) -> tuple[torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(pool), torch.empty_like(x)


def _fake_conv_pair(
    pool: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, *args: object
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(pool), torch.empty_like(x0), torch.empty_like(x1)


def _fake_planes_conv(x: torch.Tensor, *args: object) -> torch.Tensor:
    del args
    return torch.empty_like(x)


def _fake_planes_read(
    pool: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, *args: object
) -> tuple[torch.Tensor, ...]:
    # The trailing metadata starts with state_indices [S].
    num_seqs = args[-4].shape[0]
    plane = (x0.shape[0], pool.shape[2])
    kv_rows = (2, num_seqs, x0.shape[1] + x1.shape[1])
    words = [
        pool.new_empty(shape, dtype=torch.int32) for shape in (plane, plane, kv_rows)
    ]
    table = pool.new_empty((8 * num_seqs,), dtype=torch.int32)
    return (
        torch.empty_like(pool),
        torch.empty_like(x0),
        torch.empty_like(x1),
        *words,
        table,
    )


_static_conv_op.register_fake(_fake_conv)
_dynamic_conv_op.register_fake(_fake_conv)
_static_conv_pair_op.register_fake(_fake_conv_pair)
_dynamic_conv_pair_op.register_fake(_fake_conv_pair)
_planes_read_op.register_fake(_fake_planes_read)
_planes_read_dyn_op.register_fake(_fake_planes_read)
_planes_conv_op.register_fake(_fake_planes_conv)
_planes_write_op.register_fake(_fake_conv)
