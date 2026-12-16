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
from vllm_torchtpu.models.inkling2_mini.kernels.short_conv import short_conv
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
