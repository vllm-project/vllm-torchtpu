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
"""Loop-free ragged depthwise causal 1D convolution in JAX for Mamba-2 and KDA.

Because ``kernel_size`` is static, the entire convolution reduces to
``kernel_size`` shifted multiply-accumulates over the token axis with no token
loop. Only taps reaching back past a sequence's first token read from that
sequence's carried history window, so every row is computed from shifted copies
of ``x`` and the first ``kernel_size - 1`` rows of each sequence are recomputed
from the window and written over them.

A per-token dynamic-slice / dynamic-update-slice loop over a megabyte-wide
state pool costs ~13.3 us/token (27 ms for 2,048 tokens) vs. 0.36 ms in this
tap-vectorized form, which agrees bit for bit on every live slot.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc


def _short_conv_tokens(
    x: jax.Array,
    conv_state: jax.Array,
    w_kd: jax.Array,
    conv_bias: jax.Array | None,
    qsl: jax.Array,
    query_lens: jax.Array,
    state_indices: jax.Array,
    has_init: jax.Array,
    num_valid_seqs: jax.Array,
    total_tokens: jax.Array,
    *,
    activation: str | None,
) -> tuple[jax.Array, jax.Array]:
    """Loop-free ragged convolution body over static ``kernel_size`` taps."""
    num_tokens, dim = x.shape
    num_seqs = state_indices.shape[0]
    num_slots = conv_state.shape[0]
    kernel_size = w_kd.shape[0]
    history = kernel_size - 1

    sequence_all = jnp.arange(num_seqs, dtype=jnp.int32)
    valid_slot = (state_indices >= 0) & (state_indices < num_slots)
    use_init = has_init & valid_slot & (sequence_all < num_valid_seqs)

    # Gather per-sequence carried windows; zero out sequences without history
    # or with invalid sentinel slot indices (e.g. PAD_SLOT_ID = -1).
    safe_read_slots = jnp.where(use_init, state_indices, 0)
    state_broadcast = use_init.reshape((num_seqs,) + (1,) * (conv_state.ndim - 1))
    windows = jnp.where(state_broadcast, conv_state[safe_read_slots], 0)
    windows_2d = windows.reshape(num_seqs, history, dim)

    def tap_sum(taps: list[jax.Array]) -> jax.Array:
        # Accumulated in tap order, as the per-token loop reduced its stacked
        # window, so the two agree bit for bit.
        w = w_kd.astype(jnp.float32)
        acc = taps[0].astype(jnp.float32) * w[0]
        for j in range(1, kernel_size):
            acc = acc + taps[j].astype(jnp.float32) * w[j]
        if conv_bias is not None:
            acc = acc + conv_bias.astype(jnp.float32)
        if activation in ("silu", "swish"):
            acc = jax.nn.silu(acc)
        return acc.astype(x.dtype)

    # Tap j reads the row `history - j` places behind the current token. Only a
    # sequence's first `history` rows reach back past its start, so every row is
    # first computed from shifted copies of `x` alone (one pass over the tokens,
    # no per-token gather), and those head rows are then recomputed with their
    # out-of-sequence taps read from the carried window.
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    walked = token_ids < total_tokens
    output = tap_sum(
        [
            jnp.pad(x, ((history - j, 0), (0, 0)))[:num_tokens]
            for j in range(kernel_size)
        ]
    )
    output = jnp.where(walked[:, None], output, 0)

    # Head row p of a sequence reads tap j from row `p + j` of its carried
    # window followed by its first `history` inputs.
    head = jnp.arange(history, dtype=jnp.int32)
    head_tokens = qsl[:-1][:, None] + head[None, :]
    head_window = jnp.concatenate(
        [windows_2d, x[jnp.minimum(head_tokens, num_tokens - 1)]], axis=1
    )
    head_taps = [head_window[:, j : j + history] for j in range(kernel_size)]
    head_kept = (head[None, :] < query_lens[:, None]) & (head_tokens < total_tokens)
    head_rows = jnp.where(head_kept, head_tokens, num_tokens).reshape(-1)
    output = output.at[head_rows].set(
        tap_sum(head_taps).reshape(num_seqs * history, dim), mode="drop"
    )

    # Update outgoing history windows from the last `history` inputs of each
    # sequence, preserving older incoming state rows when query_len < history.
    rows = jnp.arange(history, dtype=jnp.int32)
    local = query_lens[:, None] - history + rows
    from_x = x[jnp.clip(qsl[:-1][:, None] + local, 0, num_tokens - 1)]
    from_window = jnp.take_along_axis(
        windows_2d,
        jnp.clip(query_lens[:, None] + rows, 0, history - 1)[..., None],
        axis=1,
    )
    new_window = jnp.where((local >= 0)[..., None], from_x, from_window)
    if conv_state.ndim > 3:
        new_window = new_window.reshape(num_seqs, history, *conv_state.shape[2:])

    # Route inactive, overflowing, padded, and -1 sentinel sequences to
    # `num_slots` with `mode="drop"` so live requests in slot 0 are never
    # overwritten and partially clipped sequences do not corrupt `conv_state`.
    keep = (
        (query_lens > 0)
        & (sequence_all < num_valid_seqs)
        & (qsl[1:] <= total_tokens)
        & valid_slot
    )
    write_indices = jnp.where(keep, state_indices, num_slots)
    new_state = conv_state.at[write_indices].set(
        new_window.astype(conv_state.dtype), mode="drop"
    )
    return output, new_state


def ragged_causal_conv1d(
    x: jax.Array,
    conv_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array | None = None,
    has_initial_state: jax.Array | None = None,
    *,
    seq_lens: jax.Array | None = None,
    activation: str | None = None,
    kernel_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Depthwise causal 1D convolution over a ragged batch without a token loop.

    Args:
      x: ``(num_tokens, dim)`` in ``bfloat16`` or ``float32``.
      conv_state: ``(num_slots, kernel_size - 1, dim)`` (3D) or
        ``(num_slots, kernel_size - 1, 1, dim)`` (4D), in ``bfloat16`` or
        ``float32``.
      conv_weight: ``(dim, 1, kernel_size)`` (3D PyTorch depthwise layout) or
        ``(kernel_size, dim)`` (2D tap-major layout).
      conv_bias: Optional ``(dim,)`` bias added in ``float32`` before activation.
      query_start_loc: ``(num_seqs + 1,)`` cumulative token offsets.
      state_indices: ``(num_seqs,)`` cache slot per sequence (``-1`` ignored).
      distribution: Optional ``(3,)`` ``[num_decode, ..., num_valid_seqs]``.
      has_initial_state: Optional ``(num_seqs,)`` bool mask; derived from
        ``seq_lens > query_lens`` when omitted. At least one of
        ``has_initial_state`` or ``seq_lens`` must be provided.
      seq_lens: Optional ``(num_seqs,)`` total sequence lengths.
      activation: ``None``, ``"silu"``, or ``"swish"``.
      kernel_size: Optional static kernel width check against ``conv_state``.

    Returns:
      ``(output, new_conv_state)`` matching ``x`` and ``conv_state`` shapes/dtypes.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x (num_tokens, dim), got {x.shape}.")
    num_tokens, dim = x.shape

    if conv_state.ndim not in (3, 4):
        raise ValueError(
            "Expected 3D (num_slots, K-1, dim) or 4D (num_slots, K-1, 1, dim) "
            f"conv_state, got {conv_state.shape}."
        )
    history = conv_state.shape[1]
    resolved_kernel_size = history + 1
    if resolved_kernel_size < 2:
        raise ValueError(
            "Expected kernel_size >= 2 (conv_state.shape[1] >= 1), "
            f"got {conv_state.shape}."
        )
    if kernel_size is not None and kernel_size != resolved_kernel_size:
        raise ValueError(
            f"conv_state history {history} does not match kernel_size={kernel_size}."
        )
    if math.prod(conv_state.shape[2:]) != dim:
        raise ValueError(
            f"conv_state trailing shape {conv_state.shape[2:]} "
            f"does not match x dim {dim}."
        )

    if conv_weight.ndim == 3:
        if conv_weight.shape != (dim, 1, resolved_kernel_size):
            raise ValueError(
                f"Expected 3D conv_weight shape {(dim, 1, resolved_kernel_size)}, "
                f"got {conv_weight.shape}."
            )
        w_kd = jnp.swapaxes(conv_weight[:, 0, :], 0, 1)
    elif conv_weight.ndim == 2:
        if conv_weight.shape != (resolved_kernel_size, dim):
            raise ValueError(
                f"Expected 2D conv_weight shape {(resolved_kernel_size, dim)}, "
                f"got {conv_weight.shape}."
            )
        w_kd = conv_weight
    else:
        raise ValueError(f"Expected 2D or 3D conv_weight, got {conv_weight.shape}.")

    if conv_bias is not None and conv_bias.shape != (dim,):
        raise ValueError(f"Expected conv_bias shape {(dim,)}, got {conv_bias.shape}.")
    if activation not in (None, "silu", "swish"):
        raise ValueError(
            f"Unsupported activation {activation!r}; expected None, 'silu', or 'swish'."
        )
    if state_indices.ndim != 1:
        raise ValueError(
            f"Expected 1D state_indices (num_seqs,), got {state_indices.shape}."
        )
    num_seqs = state_indices.shape[0]
    if query_start_loc.shape != (num_seqs + 1,):
        raise ValueError(
            f"Expected query_start_loc shape {(num_seqs + 1,)}, "
            f"got {query_start_loc.shape}."
        )

    if has_initial_state is None and seq_lens is None:
        raise ValueError("Either has_initial_state or seq_lens must be provided.")

    if num_tokens == 0 or num_seqs == 0:
        return jnp.zeros_like(x), conv_state

    num_valid_seqs, qsl, query_lens = clip_query_start_loc(
        query_start_loc, distribution
    )
    if has_initial_state is not None:
        if has_initial_state.shape != (num_seqs,):
            raise ValueError(
                f"Expected has_initial_state shape {(num_seqs,)}, "
                f"got {has_initial_state.shape}."
            )
        has_init = has_initial_state.astype(bool)
    else:
        assert seq_lens is not None
        if seq_lens.shape != (num_seqs,):
            raise ValueError(
                f"Expected seq_lens shape {(num_seqs,)}, got {seq_lens.shape}."
            )
        has_init = seq_lens > query_lens

    # Dummy AOT runs may describe more one-token requests than fit in the
    # current token bucket; normal runtime metadata instead repeats the true
    # token total in its padded request tail.
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    return _short_conv_tokens(
        x,
        conv_state,
        w_kd,
        conv_bias,
        qsl,
        query_lens,
        state_indices,
        has_init,
        num_valid_seqs,
        total_tokens,
        activation=activation,
    )
