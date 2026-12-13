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
"""RPA v3 metadata cut to a block of the step's query rows, so the step's
attention can run as one call per block of rows, in row order: each call
writes its rows' KV into the cache before a later call reads them."""

import jax
import jax.numpy as jnp


def query_rows_metadata(
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    lo: int,
    rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`(kv_lens, page_indices, cu_q_lens, distribution)` for the query rows
    [lo, lo + rows) alone: the requests with rows there, moved to the front,
    each with those rows as its queries and its context up to the last of
    them; the slots after them read as empty requests.

    The fixed-length segments of `distribution` (decode, verify windows) keep
    only the requests whole in these rows: a request cut by either end of
    them goes to the mixed segment, and so does every request after it.

    The requests move by one dynamic slice of each array; an integer gather
    here can be offloaded to the SparseCore."""
    max_seqs = kv_lens.shape[0]
    hi = lo + rows
    slot = jnp.arange(max_seqs, dtype=jnp.int32)
    starts, ends = cu_q_lens[:-1], cu_q_lens[1:]
    real = slot < distribution[2]
    # Requests are contiguous in row order: those ending by `lo` come first.
    first = jnp.sum((ends <= lo) & real, dtype=jnp.int32)
    num = jnp.sum((starts < hi) & real, dtype=jnp.int32) - first
    used = slot < num

    def shifted(x: jax.Array) -> jax.Array:
        padded = jnp.concatenate([x, jnp.zeros_like(x)])
        return jax.lax.dynamic_slice_in_dim(padded, first, x.shape[0])

    first_start = jax.lax.dynamic_slice_in_dim(
        starts, jnp.minimum(first, max_seqs - 1), 1
    )
    moved_ends = shifted(ends)
    pages = shifted(page_indices.reshape(max_seqs, -1))

    def whole(segment_end: jax.Array) -> jax.Array:
        n = jnp.sum((ends <= hi) & (slot < segment_end), dtype=jnp.int32) - first
        return jnp.where(first_start[0] < lo, 0, jnp.clip(n, 0, num))

    return (
        jnp.where(used, shifted(kv_lens) - jnp.maximum(moved_ends - hi, 0), 0),
        jnp.where(used[:, None], pages, 0).reshape(-1),
        jnp.concatenate([first_start, moved_ends]).clip(lo, hi) - lo,
        jnp.stack([whole(distribution[0]), whole(distribution[1]), num]),
    )
