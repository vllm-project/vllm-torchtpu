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
"""Inkling short convolutions over a ragged batch with carried request state.

For token ``t`` of a request, with taps indexed by lag (lag 0 = ``t`` itself):

    y_t = sum_{lag < K} taps[lag] * x_{t - lag} + x_t

in fp32, rounded to ``x.dtype``. Inputs before this step come from the
request's carried state, and are zero for a request with no context before
this step.

The state of every stream of a layer lives in one pool ``[num_slots, K - 1,
D_total]``: a stream owns channels ``[chan_offset, chan_offset + C)`` and its
rows hold the request's last ``K - 1`` inputs, oldest first. A request's slot
is ``state_indices[r]``. The residual term and the multi-stream pool are why
this does not reuse ``layers/core/causal_conv1d.py``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc
from vllm_torchtpu.models.inkling.kernels import short_conv as conv_kernel
from vllm_torchtpu.models.inkling.ops.ragged import lookup, one_hot, token_sequence_ids

# One-hot row selections stay exact for an fp32 pool too.
_EXACT = jax.lax.Precision.HIGHEST


def taps_by_lag(conv_weight: torch.Tensor) -> torch.Tensor:
    """Depthwise ``nn.Conv1d`` weight ``[C, 1, K]``, whose last tap weights the
    current token, as ``[K, C]`` taps indexed by lag."""
    return conv_weight[:, 0, :].flip(-1).transpose(0, 1).contiguous()


def ragged_short_conv(
    x: jax.Array,
    pool: jax.Array,
    taps: jax.Array,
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
      pool: ``[num_slots, K - 1, D_total]`` carried inputs.
      taps: ``[K, C]`` taps by lag.
      state_indices: ``[max_num_seqs]`` pool slot of each request.
      query_start_loc: ``[max_num_seqs + 1]``.
      request_distribution: ``[3]``, active request count at index 2.
      seq_lens: ``[max_num_seqs]`` lengths including this step's tokens.
      chan_offset: first pool channel of this stream.
      interpret: run the Pallas kernel on the host, for tests without a TPU.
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
    offset = token - lookup(qsl[:-1], sequence_ids)

    seq = jnp.arange(max_num_seqs, dtype=jnp.int32)
    valid_slot = (state_indices >= 0) & (state_indices < num_slots)
    active = valid_slot & (seq < num_valid_seqs)
    use_state = active & (seq_lens > query_lens)
    keep = active & (query_lens > 0) & (qsl[1:] <= total_tokens)
    if conv_kernel.step_supports(num_tokens, channels, kernel_size):
        # Decode-sized steps: one kernel, state read and written in place.
        return conv_kernel.short_conv_step(
            x,
            pool,
            taps.astype(jnp.float32),
            qsl[:-1],
            qsl[1:],
            jnp.where(use_state, state_indices, -1),
            jnp.where(keep, state_indices, -1),
            total_tokens[None],
            chan_offset=chan_offset,
            interpret=interpret,
        )
    channel_slice = slice(chan_offset, chan_offset + channels)
    stream = pool[:, :, channel_slice]
    # Row selections are one-hot matmuls (exact): see ragged.py.
    window = jnp.einsum(
        "rj,jkc->rkc",
        one_hot(jnp.where(use_state, state_indices, -1), num_slots, pool.dtype),
        stream,
        precision=_EXACT,
    )
    window_rows = window.reshape(max_num_seqs * history, channels)
    if conv_kernel.supports(num_tokens, channels, kernel_size):
        y = conv_kernel.short_conv(
            x,
            window_rows.astype(jnp.float32),
            taps.astype(jnp.float32),
            qsl[:-1],
            qsl[1:],
            total_tokens[None],
            interpret=interpret,
        )
    else:
        y = _shifted_sum(x, window_rows, taps, sequence_ids, offset, total_tokens)

    # The last `history` inputs of [window, x] for each request.
    row = jnp.arange(history, dtype=jnp.int32)
    local = query_lens[:, None] - history + row
    from_x = x[jnp.clip(qsl[:-1, None] + local, 0, num_tokens - 1)]
    from_window = jnp.take_along_axis(
        window, jnp.clip(query_lens[:, None] + row, 0, history - 1)[..., None], 1
    )
    new_window = jnp.where((local >= 0)[..., None], from_x, from_window)
    owner = one_hot(jnp.where(keep, state_indices, -1), num_slots, pool.dtype)
    updated = jnp.einsum(
        "rj,rkc->jkc", owner, new_window.astype(pool.dtype), precision=_EXACT
    )
    owned = owner.sum(axis=0) > 0
    pool = pool.at[:, :, channel_slice].set(
        jnp.where(owned[:, None, None], updated, stream)
    )
    return y, pool


def _shifted_sum(
    x: jax.Array,
    window_rows: jax.Array,
    taps: jax.Array,
    sequence_ids: jax.Array,
    offset: jax.Array,
    total_tokens: jax.Array,
) -> jax.Array:
    """XLA form of ``kernels/short_conv.py`` for shapes it does not tile."""
    num_tokens = x.shape[0]
    kernel_size = taps.shape[0]
    history = kernel_size - 1
    num_rows = window_rows.shape[0]
    weights = taps.astype(jnp.float32)
    acc = x.astype(jnp.float32)
    for lag in range(kernel_size):
        from_x = jnp.pad(x, ((lag, 0), (0, 0)))[:num_tokens]
        # Row history - lag + offset of the window precedes the request's first
        # token by lag - offset rows; it is read only while offset < lag.
        state_row = jnp.where(
            offset < lag, sequence_ids * history + history - lag + offset, -1
        )
        from_state = jnp.dot(
            one_hot(state_row, num_rows, window_rows.dtype),
            window_rows,
            precision=_EXACT,
        ).astype(x.dtype)
        shifted = jnp.where((offset >= lag)[:, None], from_x, from_state).astype(
            jnp.float32
        )
        acc = acc + weights[lag] * shifted
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    return jnp.where((token < total_tokens)[:, None], acc, 0).astype(x.dtype)


def inkling_short_conv(
    x: torch.Tensor,
    pool: torch.Tensor,
    taps: torch.Tensor,
    *,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    seq_lens: torch.Tensor,
    chan_offset: int,
) -> torch.Tensor:
    """Torch entry of ``ragged_short_conv``; updates ``pool`` in place."""
    new_pool, y = _conv_op(
        pool,
        x,
        taps,
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset,
    )
    # Donation plus copy_ is aliased in place by XLA.
    pool.copy_(new_pool)
    return y


@pallas.jax_op("pallas::inkling_short_conv", donate_argnums=(0,))
def _conv_op(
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
        state_indices,
        query_start_loc,
        request_distribution,
        seq_lens,
        chan_offset=chan_offset,
    )
    return pool, y


@_conv_op.register_fake
def _(
    pool: torch.Tensor, x: torch.Tensor, *args: object
) -> tuple[torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(pool), torch.empty_like(x)
