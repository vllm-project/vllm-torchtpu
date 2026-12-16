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
"""Scatter-free ragged indexing for the Inkling2 ops.

XLA expands the small index scatters of ``layers/core/mamba_utils.py``
``token_sequence_ids`` into a ``while`` loop with one step per index on TPU
(about 150 us for 32 requests); comparisons against every boundary cost a few
microseconds at these sizes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def token_sequence_ids(
    query_start_loc: jax.Array, num_tokens: int, first: jax.Array | int = 0
) -> jax.Array:
    """Sequence of each of the tokens ``first .. first + num_tokens - 1``: the
    number of interior starts at or below it.

    Zero-length sequences repeat a start and so advance the index past
    themselves; tokens past the last sequence map to the last index.
    """
    num_seqs = query_start_loc.shape[0] - 1
    token = first + jnp.arange(num_tokens, dtype=jnp.int32)
    starts = query_start_loc[1:num_seqs]
    return jnp.sum(starts[None, :] <= token[:, None], axis=1, dtype=jnp.int32)


def rank_positions(counts: jax.Array, size: int) -> jax.Array:
    """``out[s]`` = number of entries of the non-decreasing ``counts`` that are
    ``<= s``, for ``s < size``: with ``counts`` an inclusive cumsum of flags,
    the index of the ``(s + 1)``-th flag, or ``len(counts)`` past the last."""
    s = jnp.arange(size, dtype=jnp.int32)
    return jnp.sum(counts[None, :] <= s[:, None], axis=1, dtype=jnp.int32)
