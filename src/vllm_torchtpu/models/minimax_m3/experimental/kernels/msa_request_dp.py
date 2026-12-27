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
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/msa_request_dp.py
# at 640a369fd0 (D tree).
"""Request-owned MSA decode attention ("request DP") for a TP group.

Today's decode (TP 8 / DCP 8) spreads every request's KV over the 8 ranks by
token, so every rank gathers all 64 query heads of every row, attends over
its 1/8 of the selected blocks, and the partials are LSE-merged with an
all-gather plus a bf16 reduce-scatter (~37 KB per row per layer of
collectives, paid by every rank for every request).

Here each request's whole KV lives on one rank of the group, its *owner*.
The projections stay tensor parallel. Inside attention two all-to-alls swap
heads for rows (Ulysses): each rank sends every owner its query heads (and
its KV head's new K/V/index-query rows) of that owner's requests, the owner
runs the MSA forward over all 4 KV heads of its requests alone
(`msa_local_heads`: dcp 1, no candidate exchange, no merge), and a second
all-to-all returns each rank its query heads of every row. Collectives per
layer: ~2 x 2 KB per row instead of ~37 KB, and per-request kernel overhead
is paid once (on the owner) instead of on all 8 ranks.

Owner compaction: rank ``o`` serves the requests ``s`` with ``owner[s] == o``
in step order, at most ``seqs_per_rank`` of them, each with ``decode_rows``
rows (decode steps only: every request has exactly ``decode_rows`` query
rows). The owner of a request is derived from its block table by the caller
(``block_id // pages_per_rank`` with a partitioned block pool).

Runs inside a ``shard_map`` over ``axis`` (the TP group).
"""

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp,
    msa_fp4,
    msa_local_heads,
)


def owner_plan(
    owner: jax.Array,
    seq_lens: jax.Array,
    distribution: jax.Array,
    *,
    group: int,
    seqs_per_rank: int,
    decode_rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(local_seq [group, S_r], counts [group], local_dist [group, 3])``.

    ``owner [S]`` int32 (-1 for padding slots), ``S_r = seqs_per_rank``.
    ``local_seq[o, i]`` is the step slot of owner ``o``'s ``i``-th request
    (``S``, a padding slot, past its count). Requests keep their step order,
    so each distribution class boundary maps to a count of owned requests.
    """
    num_seqs = owner.shape[0]
    real = (owner >= 0) & (seq_lens > 0)
    key = jnp.where(real, owner, group)
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    sorted_key = key[order]
    counts = jnp.sum(
        key[None, :] == jnp.arange(group, dtype=key.dtype)[:, None], axis=1
    ).astype(jnp.int32)
    starts = jnp.cumsum(counts) - counts
    i = jnp.arange(seqs_per_rank, dtype=jnp.int32)
    idx = jnp.minimum(starts[:, None] + i[None, :], num_seqs - 1)
    ok = (i[None, :] < counts[:, None]) & (
        sorted_key[idx] == jnp.arange(group)[:, None]
    )
    local_seq = jnp.where(ok, order[idx], num_seqs)
    slot = jnp.arange(num_seqs, dtype=jnp.int32)
    mine = key[None, :] == jnp.arange(group)[:, None]  # [group, S]
    local_dist = jnp.sum(
        mine[:, None, :] & (slot[None, None, :] < distribution[None, :, None]),
        axis=2,
    ).astype(jnp.int32)
    del decode_rows
    return local_seq, jnp.minimum(counts, seqs_per_rank), local_dist


def _rows(local_seq: jax.Array, decode_rows: int) -> jax.Array:
    """Step rows ``[group, S_r * decode_rows]`` of each owner's requests; a
    padding slot (``S``) maps to the ``decode_rows`` rows past the step."""
    j = jnp.arange(decode_rows, dtype=jnp.int32)
    rows = local_seq[..., None] * decode_rows + j
    return rows.reshape(local_seq.shape[0], -1)


def request_dp_attend(
    rank: jax.Array,
    q: jax.Array,
    kvi: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_cache: jax.Array | None,
    seq_lens: jax.Array,
    local_tables: jax.Array,
    owner: jax.Array,
    distribution: jax.Array,
    *,
    axis: str,
    group: int,
    seqs_per_rank: int,
    decode_rows: int,
    kv_head_replicas: int,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    candidates: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """One rank's request-DP MSA layer.

    ``q [T, Hl, D]``: this rank's query heads of every step row (unrotated).
    ``kvi [T, 3, D]``: this rank's KV head's new ``k``, ``v``, ``index_q``
    (KV head ``rank // kv_head_replicas``). ``index_k [T, D]``: the shared
    index-key head (every rank computes it). ``kv_cache`` / ``index_cache`` /
    ``scale_cache``: this rank's pages, rows of all ``G = group /
    kv_head_replicas`` KV heads. ``local_tables [S, P]``: each request's
    page ids in its owner's cache (rows of other owners are ignored).
    ``owner [S]``: each slot's owner rank (-1: padding). ``T == S *
    decode_rows``.

    With ``candidates`` (MSA index reuse, a Shared layer: this rank's
    packed candidates ``[S_r * decode_rows, G * 2 * topk]`` of the Full
    layer) the layer only writes and attends. Returns ``(kv_cache,
    index_cache, scale_cache, out [T, Hl, D], candidates)``.
    """
    num_tokens, heads_local, dim = q.shape
    num_seqs = seq_lens.shape[0]
    assert num_tokens == num_seqs * decode_rows, (num_tokens, num_seqs, decode_rows)
    kv_heads = group // kv_head_replicas
    rank = msa_dcp.rank_array(rank)[0]
    local_seq, counts, local_dist = owner_plan(
        owner,
        seq_lens,
        distribution,
        group=group,
        seqs_per_rank=seqs_per_rank,
        decode_rows=decode_rows,
    )
    rows = _rows(local_seq, decode_rows)  # [group, R_r]
    rows_r = rows.shape[1]

    # Heads -> rows: send owner o its rows of this rank's heads. Padding
    # slots read the appended zero row.
    def pad_rows(x):
        return jnp.concatenate([x, jnp.zeros((decode_rows,) + x.shape[1:], x.dtype)])

    q_send = pad_rows(q)[rows]  # [group, R_r, Hl, D]
    kvi_send = pad_rows(kvi)[rows]  # [group, R_r, 3, D]
    q_recv = jax.lax.all_to_all(q_send, axis, 0, 0, tiled=False)
    kvi_recv = jax.lax.all_to_all(kvi_send, axis, 0, 0, tiled=False)
    # q_recv[s]: rank s's heads [s * Hl, (s + 1) * Hl) of my rows.
    q_own = jnp.swapaxes(q_recv, 0, 1).reshape(rows_r, group * heads_local, dim)
    kvi_own = kvi_recv[::kv_head_replicas]  # one replica per KV head
    k_own, v_own, iq_own = (
        jnp.swapaxes(kvi_own[:, :, c], 0, 1) for c in range(3)
    )  # [R_r, G, D]
    mine = jnp.take(local_seq, rank, axis=0)  # [S_r]
    my_rows = jnp.take(rows, rank, axis=0)
    ik_own = pad_rows(index_k)[my_rows]
    count = jnp.take(counts, rank, axis=0)
    valid = jnp.arange(seqs_per_rank) < count
    padded_lens = jnp.concatenate([seq_lens, jnp.zeros((1,), seq_lens.dtype)])
    padded_tables = jnp.concatenate(
        [local_tables, jnp.zeros((1, local_tables.shape[1]), local_tables.dtype)]
    )
    sl_own = jnp.where(valid, padded_lens[mine], 0)
    bt_own = padded_tables[mine].reshape(-1)
    real_rows = count * decode_rows
    cu_own = jnp.minimum(
        jnp.arange(seqs_per_rank + 1, dtype=jnp.int32) * decode_rows, real_rows
    )
    dist_own = jnp.take(local_dist, rank, axis=0)
    fp4 = scale_cache is not None
    if candidates is None:
        out = msa_local_heads.msa_forward_local_heads(
            q_own, k_own, v_own, iq_own, ik_own, kv_cache, index_cache,
            sl_own, bt_own, cu_own, dist_own,
            sm_scale=sm_scale, topk=topk, init_blocks=init_blocks,
            local_blocks=local_blocks, scale_cache=scale_cache,
            interpret=interpret, return_candidates=True,
        )  # fmt: skip
        if fp4:
            kv_cache, index_cache, scale_cache, heads, candidates = out
        else:
            kv_cache, index_cache, heads, candidates = out
    else:
        written = msa_dcp.msa_write_dcp(
            k_own, v_own, ik_own, kv_cache, index_cache, sl_own, bt_own, cu_own,
            rank=0, dcp=1, scale_cache=scale_cache, interpret=interpret,
        )  # fmt: skip
        if fp4:
            kv_cache, index_cache, scale_cache = written
            q_att = msa_fp4.rotate_queries(q_own)
        else:
            kv_cache, index_cache = written
            q_att = q_own
        part, lse = msa_dcp.msa_attend_dcp(
            q_att, kv_cache, candidates[None], sl_own, bt_own, cu_own,
            sm_scale=sm_scale, topk=topk, rank=0, dcp=1,
            scale_cache=scale_cache, interpret=interpret,
        )  # fmt: skip
        part = jnp.where((lse > -jnp.inf)[..., None], part, jnp.zeros_like(part))
        heads = jnp.swapaxes(part, 0, 1)
        if fp4:
            heads = msa_fp4.unrotate_output(heads)
    del kv_heads
    # Rows -> heads: owner sends rank s heads [s * Hl, (s + 1) * Hl) of its rows.
    back = jnp.swapaxes(heads.reshape(rows_r, group, heads_local, dim), 0, 1)
    got = jax.lax.all_to_all(back, axis, 0, 0, tiled=False)  # [owner, R_r, Hl, D]
    out = jnp.zeros((num_tokens + decode_rows, heads_local, dim), got.dtype)
    out = out.at[rows.reshape(-1)].set(got.reshape(-1, heads_local, dim), mode="drop")
    return kv_cache, index_cache, scale_cache, out[:num_tokens], candidates
