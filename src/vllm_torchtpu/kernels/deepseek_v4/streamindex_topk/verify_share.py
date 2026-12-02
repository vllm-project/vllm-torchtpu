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
"""One indexer top-k per MTP verify request (TPU_DSA_VERIFY_TOPK_SHARE).

Under MTP a decode request carries `K + 1` query rows at consecutive positions
`p0 .. p0 + K`: the committed token and its `K` drafts. The indexer scores
every row against the whole context and picks a causal top-k per row, so the
scoring, the SparseCore top-k and the cross-rank merge all run on `K + 1` rows
per request. This module runs them on one row per request instead and hands
the result back as one list per row:

* `compact_inputs`: the indexer inputs of each request's first row only. Row
  0 is the committed position, so its list is exactly the list it gets
  without sharing; a draft row's query is speculative, and the last row (the
  most speculative one) would also select positions the earlier rows must not
  see, which the attention kernel does not mask (it attends to whatever its
  list holds).
* `expand_rows`: row `j` of a request takes row 0's list plus the positions
  `p0 + 1 .. p0 + j` (its own and the earlier drafts', at most `K`), which row
  0's causal top-k can never contain. Under DCP each rank appends the ones it
  owns, as rank-local indices, behind its packed prefix, so the attention side
  still sees a left-packed, `-1` padded list per (rank, row).

A row with more than `num_new` predecessors in its request (a prompt chunk
on a decode step) gets its own position and the `num_new - 1` before it:
always causal, never without itself, but not the positions in between.

Nothing here touches the KV writes: the caller still writes every row's
indexer key with the step's full metadata before scoring.
"""

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.metadata import (
    cp_global_to_local,
    cp_owner_rank,
    cp_rank_as_data,
)

# Pass the shared rows take (`TPU_DSA_VERIFY_TOPK_SHARE`).
MODE_MIXED = 1
MODE_DECODE = 2


def shared_row_count(
    num_tokens: int, num_seqs: int, dcp_size: int, max_tokens: int
) -> int | None:
    """Static row count of the shared indexer call for a padded bucket, or
    None when the bucket keeps one top-k per row.

    One row per request slot (`num_seqs`, the padded request count of the
    metadata), never more than the bucket, rounded up to a multiple of
    `dcp_size` because the all-to-all merge splits the rows over the DCP
    ranks. Sharing applies only when that is fewer rows than the bucket and
    the bucket is at most `max_tokens`.
    """
    if num_tokens <= 0 or num_tokens > max_tokens:
        return None
    rows = min(num_seqs, num_tokens)
    if dcp_size > 1:
        rows = -(-rows // dcp_size) * dcp_size
    return rows if rows < num_tokens else None


def compact_metadata(
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    num_tokens: int,
    num_rows: int,
    mode: int = MODE_MIXED,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`(row_idx, seq_lens_c, cu_q_lens_c, distribution_c)` of the shared call.

    `row_idx` (i32[num_rows]) is each request's first row in the bucket
    (padding requests and slots past the metadata point at row 0; their
    q_len is 0, so nothing reads them). In the compact metadata every live
    request has one query row whose context is its first row's:
    `seq_lens - q_len + 1`. `distribution_c` puts them all in the MIXED pass
    (`MODE_MIXED`) or all in the DECODE pass (`MODE_DECODE`).
    """
    num_seqs = seq_lens.shape[0]
    if num_rows < num_seqs:
        raise ValueError(f"{num_rows} shared rows cannot hold {num_seqs} request slots")
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    live = q_lens > 0
    num_live = jnp.sum(live.astype(jnp.int32))
    first = jnp.where(live, cu_q_lens[:-1], 0)
    first = jnp.clip(first, 0, num_tokens - 1).astype(jnp.int32)
    row_idx = jnp.zeros((num_rows,), jnp.int32).at[:num_seqs].set(first)
    seq_lens_c = jnp.where(live, seq_lens - q_lens + 1, seq_lens).astype(seq_lens.dtype)
    cu_q_lens_c = jnp.minimum(
        jnp.arange(num_seqs + 1, dtype=cu_q_lens.dtype), num_live
    ).astype(cu_q_lens.dtype)
    if mode == MODE_DECODE:
        distribution_c = jnp.stack([num_live, num_live, num_live])
    else:
        zero = jnp.zeros((), jnp.int32)
        distribution_c = jnp.stack([zero, zero, num_live])
    return row_idx, seq_lens_c, cu_q_lens_c, distribution_c.astype(jnp.int32)


def compact_inputs(
    q: jax.Array,
    weights: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    num_rows: int,
    mode: int = MODE_MIXED,
    distribution: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """`(q_c, weights_c, seq_lens_c, cu_q_lens_c, distribution_c)`: the
    indexer inputs of each request's first row (see `compact_metadata`).

    When `distribution` is passed from a `jax_op` wrapper, tie `distribution_c`
    to `distribution[0]` via an identically-zero comparison so `jax.export`
    keeps the operand in the lowered MLIR `@main` signature.
    """
    row_idx, seq_lens_c, cu_q_lens_c, distribution_c = compact_metadata(
        seq_lens, cu_q_lens, q.shape[0], num_rows, mode
    )
    if distribution is not None:
        zero_tie = (distribution[0] != distribution[0]).astype(distribution_c.dtype)
        distribution_c = distribution_c + zero_tie
    return (
        jnp.take(q, row_idx, axis=0),
        jnp.take(weights, row_idx, axis=0),
        seq_lens_c,
        cu_q_lens_c,
        distribution_c,
    )


def expand_rows(
    rows_c: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    rank: jax.Array | int,
    *,
    num_tokens: int,
    dcp_size: int,
    interleave_size: int,
    num_new: int,
) -> jax.Array:
    """One rank's `[num_tokens, k]` top-k rows from its `[num_rows, k]` shared
    rows (left-packed, `-1` padded; rank-local indices under DCP, global
    positions without).

    Row `j` of a request (first row at position `p0 = seq_len - q_len`) takes
    its request's shared row and, behind its packed prefix, the positions
    `p0 + max(1, j - num_new + 1) .. p0 + j` this rank owns. Padding rows are
    all `-1`. A row already `k` full gives up its last entries to them.
    """
    num_seqs = seq_lens.shape[0]
    width = rows_c.shape[1]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    total = cu_q_lens[-1]
    req = jnp.sum((tok[:, None] >= cu_q_lens[None, 1:]).astype(jnp.int32), axis=1)
    req = jnp.minimum(req, num_seqs - 1).astype(jnp.int32)
    real = tok < total
    seq_iota = jnp.arange(num_seqs, dtype=jnp.int32)[None, :]
    req_mask = req[:, None] == seq_iota
    start = jnp.sum(jnp.where(req_mask, cu_q_lens[:-1][None, :], 0), axis=1)
    end = jnp.sum(jnp.where(req_mask, cu_q_lens[1:][None, :], 0), axis=1)
    seq_len_req = jnp.sum(jnp.where(req_mask, seq_lens[None, :], 0), axis=1)
    j = tok - start
    q_len = end - start
    p0 = seq_len_req - q_len
    rows = jnp.where(real[:, None], jnp.take(rows_c, req, axis=0), -1)
    if num_new <= 0:
        return rows.astype(rows_c.dtype)

    # Candidate m is the row's own position minus m: newest first.
    m = jnp.arange(num_new, dtype=jnp.int32)
    off = j[:, None] - m[None, :]
    pos = p0[:, None] + off
    want = real[:, None] & (off >= 1)
    if dcp_size > 1:
        owned = want & (cp_owner_rank(pos, dcp_size, interleave_size) == rank)
        local = cp_global_to_local(pos, dcp_size, interleave_size)
    else:
        owned = want
        local = pos
    num_add = jnp.sum(owned.astype(jnp.int32), axis=1)
    count = jnp.sum((rows >= 0).astype(jnp.int32), axis=1)
    first_slot = jnp.minimum(count, width - num_add)
    # The owned candidates, packed to the front in candidate order.
    order = jnp.cumsum(owned.astype(jnp.int32), axis=1) - 1
    pick = owned[:, :, None] & (order[:, :, None] == m[None, None, :])
    packed = jnp.sum(jnp.where(pick, local[:, :, None], 0), axis=1)
    rel = jnp.arange(width, dtype=jnp.int32)[None, :] - first_slot[:, None]
    out = rows
    for c in range(num_new):
        val_c = jnp.broadcast_to(packed[:, c : c + 1], (num_tokens, width))
        out = jnp.where((rel == c) & (c < num_add[:, None]), val_c, out)
    return out.astype(rows_c.dtype)


def expand_rows_dcp(
    local_c: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    *,
    mesh,
    axis_name: str,
    num_tokens: int,
    dcp_size: int,
    interleave_size: int,
    num_new: int,
    rank_ids: jax.Array | None = None,
) -> jax.Array:
    """`expand_rows` on every rank of a DCP top-k sharded over `axis_name`
    (global leading dim `dcp_size * num_rows` -> `dcp_size * num_tokens`).

    `rank_ids` (`TPU_DCP_RANK_OPERAND`), when given, is i32[dcp_size] sharded
    over `axis_name` with entry r = r.
    """
    P = jax.sharding.PartitionSpec

    def _local(rows_c, seq_lens_, cu_q_lens_, *rank_arg):
        rank = rank_arg[0][0] if rank_arg else cp_rank_as_data(axis_name, dcp_size)
        return expand_rows(
            rows_c,
            seq_lens_,
            cu_q_lens_,
            rank,
            num_tokens=num_tokens,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            num_new=num_new,
        )

    rank_args = () if rank_ids is None else (rank_ids,)
    return jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(axis_name), P(), P()) + (P(axis_name),) * len(rank_args),
        out_specs=P(axis_name),
        check_vma=False,
    )(local_c, seq_lens, cu_q_lens, *rank_args)
