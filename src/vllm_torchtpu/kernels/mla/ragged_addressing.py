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
"""Pure-JAX ragged-sequence addressing helpers for MLA KV caches and attention."""

import jax
import jax.numpy as jnp


def _sequence_membership(
    num_tokens: int,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Returns `(tok [T], seq_id [T], member [T, S])` via interval membership."""
    max_num_seqs = cu_q_lens.shape[0] - 1
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    tok_col = tok[:, None]
    seq_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)[None, :]
    member = (tok_col >= cu_q_lens[None, :-1]) & (tok_col < cu_q_lens[None, 1:])
    if num_seqs is not None:
        member = member & (seq_idx < num_seqs)
    # Clamped so overlapping (malformed) intervals cannot sum past the last slot.
    seq_id = jnp.minimum(
        jnp.sum(jnp.where(member, seq_idx, 0), axis=1), max(max_num_seqs - 1, 0)
    )
    return tok, seq_id, member


def token_seq_ids(
    cu_q_lens: jax.Array,
    num_tokens: int,
    num_seqs: jax.Array | int | None = None,
) -> jax.Array:
    """Maps each token in `[0, num_tokens)` to its sequence ID (`0` on padding).

    Uses a `[T, S]` interval membership mask rather than `jnp.searchsorted`
    (which lowers to a binary-search `while` loop) or
    `jnp.repeat(..., total_repeat_length=...)` (which lowers to `cumsum` +
    non-unique `scatter-add` + `cumsum`, expanding into a loop on TPU). When
    `num_seqs` is provided, trailing slots `>= num_seqs` in `cu_q_lens` are
    masked out so callers that only populate `cu_q_lens[:num_seqs + 1]` cannot
    collide with active intervals.
    """
    _, seq_id, _ = _sequence_membership(num_tokens, cu_q_lens, num_seqs=num_seqs)
    return seq_id


def _row_positions(
    num_tokens: int,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    num_seqs: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-row `(token, sequence, global KV position, valid)`.

    `pos` counts back from `seq_lens`, which already includes this step's
    tokens, so a chunked-prefill continuation resumes at the right offset
    rather than at zero.

    Without `num_seqs`, requires `query_start_loc` (`shape [max_num_seqs + 1]`)
    to be monotonically non-decreasing across all slots (empty trailing slots
    repeat the last offset, as padded by `TPUModelRunner`) so intervals are
    disjoint. When `num_seqs` is given, slots `>= num_seqs` are ignored, the
    same contract as `token_seq_ids`. Uses a `[T, S]` interval membership mask
    instead of `jnp.searchsorted` (which lowers to an HLO `while` loop). Padded
    tokens index past the last active interval (`seq_id = 0`, `valid = False`)
    so gathers stay in bounds and every caller masks them out the same way.
    Shared by the sharded and unsharded writers so they cannot drift into two
    different notions of where a row belongs.
    """
    if seq_lens.shape[0] != query_start_loc.shape[0] - 1:
        raise ValueError(
            f"seq_lens length ({seq_lens.shape[0]}) must equal "
            f"query_start_loc length - 1 ({query_start_loc.shape[0] - 1})."
        )
    tok, seq_id, member = _sequence_membership(
        num_tokens, query_start_loc, num_seqs=num_seqs
    )
    pos_offset = seq_lens - query_start_loc[1:]
    pos = tok + jnp.sum(jnp.where(member, pos_offset[None, :], 0), axis=1)
    valid = jnp.any(member, axis=1)
    return tok, seq_id, pos, valid
