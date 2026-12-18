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
"""DCP attention's collectives over a named DCP mesh axis, as one-round Pallas
remote DMAs: the query-head all-gather and the merge of the ranks' partials.

At decode sizes every XLA collective of the GQA DCP attention is latency bound
(f32 LSE all-gather of 32 KiB, reduce-scatter of 1 MiB). Here the merge is one
exchange (`axis_all_to_all`) of each rank's bf16 partial and LSEs for the
destination's heads, then a local merge, instead of an LSE all-gather, an f32
weighting and a reduce-scatter.
"""

import functools

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.collectives import (
    axis_all_gather,
    axis_all_to_all,
    valid_rows,
)


def _lane_width(head_dim: int) -> int:
    """Lanes an LSE is broadcast across so the merge stays lane-dense: a whole
    vreg row when the head dim fills whole rows, else the head dim."""
    return 128 if head_dim % 128 == 0 else head_dim


def merge_exchanged_partials(
    ctx_out: jax.Array,
    ctx_lse: jax.Array,
    new_out: jax.Array,
    new_lse: jax.Array,
) -> jax.Array:
    """LSE-weighted merge of every DCP rank's cache partial and the new-token
    partial for this rank's heads, in f32, rounded once.

    Args:
        ctx_out: [R, T, H, D], block r is rank r's cache-pass partial.
        ctx_lse: [R, T, H], their log-sum-exps.
        new_out: [T, H, D], the new-token pass.
        new_lse: [T, H], its log-sum-exps.
    Returns:
        [T, H, D] in new_out.dtype.
    """
    num_ranks, num_tokens, heads, head_dim = ctx_out.shape
    lanes = _lane_width(head_dim)

    def lane_dense(lse):  # [..., T, H] -> f32 [..., T, H, L], every lane equal
        return jnp.broadcast_to(lse.astype(jnp.float32)[..., None], (*lse.shape, lanes))

    # One broadcast of every rank's LSEs: per rank it measured slower.
    ctx_lses = lane_dense(ctx_lse)
    lses = [ctx_lses[r] for r in range(num_ranks)] + [lane_dense(new_lse)]
    parts = [ctx_out[r] for r in range(num_ranks)] + [new_out]

    shift = functools.reduce(
        jnp.maximum, [jnp.where(jnp.isfinite(x), x, -jnp.inf) for x in lses]
    )
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    weights = [jnp.where(jnp.isfinite(x), jnp.exp(x - shift), 0.0) for x in lses]
    norm = functools.reduce(jnp.add, weights)
    norm = jnp.where(norm > 0, norm, 1.0)

    # Per lane block of the head dim, so every operand stays [T, H, L] with
    # the LSE lanes lined up against the partial's. Unrolled multiply-adds: a
    # multiply-then-sum over the partial axis lowers to a dot that rounds its
    # f32 operands to bf16. `where`, not `*`: a zero-weight partial may be NaN
    # (NaN * 0 = NaN).
    blocks = []
    for c in range(0, head_dim, lanes):
        acc = None
        for w, part in zip(weights, parts):
            part = part[..., c : c + lanes].astype(jnp.float32)
            term = jnp.where(w > 0, w * part, 0.0)
            acc = term if acc is None else acc + term
        blocks.append(acc / norm)
    return jnp.concatenate(blocks, axis=-1).astype(new_out.dtype)


def _row_spec(axes, num_tokens: int) -> valid_rows.RowSpec | None:
    """Rows of a bucket that splits into whole granules move only while
    valid; other buckets move whole."""
    if num_tokens % valid_rows.GRANULE:
        return None
    return valid_rows.RowSpec(axes=axes, total=num_tokens)


def dcp_gather_heads(
    query: jax.Array,
    rank: int,
    axis: str,
    *,
    n_valid: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside ``shard_map``: ``query`` [T, H, D] of every rank of `axis` ->
    [T, R * H, D] in rank order, as ``lax.all_gather(.., axis=1, tiled=True)``.

    Gathered as [T, R, H, D] (whole [H, D] tiles per copy), the layout the RPA
    kernel reads the query in. With `n_valid` (the step's token count, int32,
    one element) only the valid rows move; the padding rows of the result are
    unwritten (the RPA passes read no padding row)."""
    num_tokens = query.shape[0]
    rows = None if n_valid is None else _row_spec((0,), num_tokens)
    (gathered,) = axis_all_gather.all_gather(
        [query],
        jnp.full((1,), rank, jnp.int32),
        axis,
        axes=[1],
        tiled=[False],
        rows=rows,
        n_valid=None if rows is None else n_valid,
        interpret=interpret,
    )
    num_tokens, num_ranks, heads, head_dim = gathered.shape
    return gathered.reshape(num_tokens, num_ranks * heads, head_dim)


def dcp_exchange_merge(
    ctx_out: jax.Array,
    ctx_lse: jax.Array,
    new_out: jax.Array,
    new_lse: jax.Array,
    rank: int,
    axis: str,
    *,
    n_valid: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside ``shard_map``: this rank's attention output [T, H, D] from its
    cache-pass partial over every rank's heads (``ctx_out`` [T, R * H, D],
    ``ctx_lse`` [T, R * H]) and its new-token pass (``new_out``, ``new_lse``).

    Each rank sends head block d of its partial and LSEs to rank d in one
    exchange, then merges the R partials and the new-token one locally: the
    result `cp_lse_ag_out_rs` + `merge_attn_results` compute, summed in
    another order and rounded to bf16 once instead of twice. Both cross
    rank-major, so each copy is one contiguous block (strided blocks and
    lane-broadcast LSEs measured slower). With `n_valid` (the step's token
    count) only the partials' valid rows move (the LSEs are a few hundred
    bytes and move whole), and the output's padding rows are zero.
    """
    num_tokens, all_heads, head_dim = ctx_out.shape
    num_ranks = jax.lax.axis_size(axis)
    heads = all_heads // num_ranks
    out_blocks = ctx_out.reshape(num_tokens, num_ranks, heads, head_dim).transpose(
        1, 0, 2, 3
    )
    lse_blocks = (
        ctx_lse.astype(jnp.float32)
        .reshape(num_tokens, num_ranks, heads)
        .transpose(1, 0, 2)
        .reshape(num_ranks, num_tokens * heads)
    )
    rows = None if n_valid is None else _row_spec((1, None), num_tokens)
    out_blocks, lse_blocks = axis_all_to_all.all_to_all(
        [out_blocks, lse_blocks],
        jnp.full((1,), rank, jnp.int32),
        axis,
        axes=[0, 0],
        rows=rows,
        n_valid=None if rows is None else n_valid,
        interpret=interpret,
    )
    lse_blocks = lse_blocks.reshape(num_ranks, num_tokens, heads)
    merged = merge_exchanged_partials(out_blocks, lse_blocks, new_out, new_lse)
    if n_valid is None:
        return merged
    # The unwritten rows of the exchanged partials hold stale bytes.
    row = jax.lax.broadcasted_iota(jnp.int32, merged.shape, 0)
    valid = row < jnp.asarray(n_valid, jnp.int32).reshape(())
    return jnp.where(valid, merged, jnp.zeros_like(merged))
