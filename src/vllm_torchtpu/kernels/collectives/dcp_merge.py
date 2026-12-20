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
destination's heads, then a local merge in one Pallas call, instead of an LSE
all-gather, an f32 weighting and a reduce-scatter.

Partials cross and merge as [rows, D] matrices, a row per (token, head): the
[T, H, D] form with H = 2 packs two rows per vreg tile, which made the XLA
merge 4x slower than its bytes.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives import (
    axis_all_gather,
    axis_all_to_all,
    valid_rows,
)


def merge_supports(num_tokens: int, heads: int) -> bool:
    """Whether `dcp_exchange_merge` takes `num_tokens` x `heads` rows: it keeps
    every operand in VMEM, the rows' LSEs on whole 128-lane rows, and finds a
    row's token by shift."""
    rows = num_tokens * heads
    return rows % 128 == 0 and rows <= MAX_MERGE_ROWS and not heads & (heads - 1)


class NewTokenAttention(NamedTuple):
    """How the merge attends the step's new tokens (the RPA passes' settings)."""

    sm_scale: float
    k_scale: float = 1.0
    v_scale: float = 1.0
    sliding_window: int | None = None
    soft_cap: float | None = None


# Rows (tokens x heads) the VMEM-resident merge takes: its partials are
# R x rows x D bf16 (4 MiB at DCP8, D=256, 1024 rows) plus f32 temporaries.
MAX_MERGE_ROWS = 1024


def _new_token_partial(cu_q_lens_ref, distribution_ref, q_ref, k_ref, v_ref, attn):
    """This rank's heads attending the step's new tokens, in f32: each token
    sees its own sequence's new tokens up to itself.

    cu_q_lens_ref [max_num_seqs + 1] and distribution_ref [3]: the step's
    sequences; q_ref [rows, D] (row = token * heads + head); k_ref, v_ref [T, D].
    Returns the partial [rows, D] (zero for rows that see no token) and its
    log-sum-exps [rows, 1] (-inf there).
    """
    rows = q_ref.shape[0]
    num_tokens = k_ref.shape[0]
    heads = rows // num_tokens
    key = jax.lax.broadcasted_iota(jnp.int32, (1, num_tokens), 1)

    def mark_end(i, end):
        start, stop = cu_q_lens_ref[i], cu_q_lens_ref[i + 1]
        return jnp.where((key >= start) & (key < stop), stop, end)

    # Each key token's sequence end; 0 past the valid tokens, so no row sees them.
    seq_end = jax.lax.fori_loop(
        0, distribution_ref[2], mark_end, jnp.zeros((1, num_tokens), jnp.int32)
    )
    token = jax.lax.broadcasted_iota(jnp.int32, (rows, num_tokens), 0) // heads
    visible = (key <= token) & (token < seq_end)
    if attn.sliding_window is not None:
        visible &= token - key < attn.sliding_window

    scores = jax.lax.dot_general(
        q_ref[...],
        k_ref[...].astype(q_ref.dtype),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) * (attn.sm_scale * attn.k_scale)
    if attn.soft_cap is not None:
        scores = attn.soft_cap * jnp.tanh(scores / attn.soft_cap)
    peak = jnp.max(jnp.where(visible, scores, -jnp.inf), axis=1, keepdims=True)
    peak = jnp.where(jnp.isfinite(peak), peak, 0.0)
    probs = jnp.where(visible, jnp.exp(scores - peak), 0.0)
    total = jnp.sum(probs, axis=1, keepdims=True)
    out = jnp.dot(
        probs.astype(q_ref.dtype),
        v_ref[...].astype(q_ref.dtype),
        preferred_element_type=jnp.float32,
    ) * (attn.v_scale / jnp.where(total > 0, total, 1.0))
    lse = jnp.where(total > 0, peak + jnp.log(total), -jnp.inf)
    return out, lse


def _merge_kernel(
    n_valid_ref,
    cu_q_lens_ref,
    distribution_ref,
    out_ref,
    lse_ref,
    q_ref,
    k_ref,
    v_ref,
    merged_ref,
    *,
    attn,
):
    """LSE-weighted merge of R cache partials and the new-token partial
    (`_new_token_partial`), in f32.

    n_valid_ref: [valid tokens]; out_ref [R, rows, D] bf16 (block r: rank r's
    partial); lse_ref [R, rows] f32; q_ref [rows, D]; k_ref, v_ref
    [T, D]; merged_ref [rows, D]. Rows of tokens >= the valid count are zero.
    """
    num_ranks, rows, head_dim = out_ref.shape
    new_out, new_lse = _new_token_partial(
        cu_q_lens_ref, distribution_ref, q_ref, k_ref, v_ref, attn
    )
    lses = lse_ref[...]
    # Rows to sublanes: one LSE column per partial.
    pad = (-num_ranks) % 8
    if pad:
        lses = jnp.concatenate([lses, jnp.full((pad, rows), -jnp.inf, jnp.float32)])
    lses = lses.T  # [rows, R + pad]
    finite, new_finite = jnp.isfinite(lses), jnp.isfinite(new_lse)
    shift = jnp.maximum(
        jnp.max(jnp.where(finite, lses, -jnp.inf), axis=1, keepdims=True),
        jnp.where(new_finite, new_lse, -jnp.inf),
    )
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    weights = jnp.where(finite, jnp.exp(lses - shift), 0.0)
    new_weight = jnp.where(new_finite, jnp.exp(new_lse - shift), 0.0)
    norm = jnp.sum(weights, axis=1, keepdims=True) + new_weight
    inv_norm = 1.0 / jnp.where(norm > 0, norm, 1.0)

    acc = new_weight * new_out
    for r in range(num_ranks):
        w = weights[:, r : r + 1]
        # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
        acc = acc + jnp.where(w > 0, w * out_ref[r].astype(jnp.float32), 0.0)
    num_tokens = k_ref.shape[0]
    token = jax.lax.broadcasted_iota(jnp.int32, (rows, head_dim), 0) // (
        rows // num_tokens
    )
    merged_ref[...] = jnp.where(token < n_valid_ref[0], acc * inv_norm, 0.0).astype(
        merged_ref.dtype
    )


def merge_exchanged_partials(
    ctx_out: jax.Array,
    ctx_lse: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    n_valid: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    attn: NewTokenAttention,
    interpret: bool = False,
) -> jax.Array:
    """LSE-weighted merge of every DCP rank's cache partial and this rank's
    heads attending the step's new tokens, in f32, rounded once.

    Args:
        ctx_out: [R, rows, D], block r is rank r's cache-pass partial; a row
            per (token, head), token-major.
        ctx_lse: [R, rows] f32, their log-sum-exps.
        query: [rows, D], this rank's heads.
        key, value: [T, D], the step's new tokens (KV cache dtype).
        n_valid: int32, one element: the step's token count; rows of later
            tokens come out zero.
        cu_q_lens, distribution: the step's sequences, as the RPA passes take
            them.
        attn: how the new tokens are attended.
    Returns:
        [rows, D] in query.dtype.
    """
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_merge_kernel, attn=attn),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, in_specs=[vmem] * 5, out_specs=vmem
        ),
        out_shape=jax.ShapeDtypeStruct(query.shape, query.dtype),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="dcp_merge_partials",
    )(
        jnp.asarray(n_valid, jnp.int32).reshape(1),
        cu_q_lens.astype(jnp.int32),
        distribution.astype(jnp.int32),
        ctx_out,
        ctx_lse,
        query,
        key,
        value,
    )


def _row_spec(axes, num_rows: int, granule: int) -> valid_rows.RowSpec | None:
    """Rows of a bucket that splits into whole granules move only while
    valid; other buckets move whole."""
    if num_rows % granule:
        return None
    return valid_rows.RowSpec(axes=axes, total=num_rows, granule=granule)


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
    rows = None if n_valid is None else _row_spec((0,), num_tokens, valid_rows.GRANULE)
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
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    rank: int,
    axis: str,
    *,
    attn: NewTokenAttention,
    n_valid: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside ``shard_map``: this rank's attention output [T, H, D] from its
    cache-pass partial over every rank's heads (``ctx_out`` [T, R * H, D],
    ``ctx_lse`` [T, R * H]) and its heads (``query`` [T, H, D]) attending the
    step's new tokens (``key``, ``value`` [T, 1, D] in the KV cache dtype) as
    `attn` says.

    Each rank sends head block d of its partial and LSEs to rank d in one
    exchange, then merges the R partials and the new-token attention locally
    (`merge_exchanged_partials`): the result the NEW_TOKENS_ONLY pass,
    `cp_lse_ag_out_rs` and `merge_attn_results` compute, summed in another
    order and rounded to bf16 once instead of three times. Both cross
    rank-major, so each copy is one contiguous block. With `n_valid` (the
    step's token count) only the partials' valid rows move (the LSEs are a few
    hundred bytes and move whole); the output's padding rows are zero either
    way. The new tokens are not written to the KV cache here
    (`batched_rpa.cp_kv_write`).
    """
    num_tokens, all_heads, head_dim = ctx_out.shape
    num_ranks = jax.lax.axis_size(axis)
    heads = all_heads // num_ranks
    rows = num_tokens * heads
    if not merge_supports(num_tokens, heads):
        raise ValueError(
            f"{num_tokens} tokens x {heads} heads: the merge needs a multiple "
            f"of 128 rows, at most {MAX_MERGE_ROWS}, and a power-of-two head count"
        )
    out_blocks = (
        ctx_out.reshape(num_tokens, num_ranks, heads, head_dim)
        .transpose(1, 0, 2, 3)
        .reshape(num_ranks, rows, head_dim)
    )
    lse_blocks = (
        ctx_lse.astype(jnp.float32)
        .reshape(num_tokens, num_ranks, heads)
        .transpose(1, 0, 2)
        .reshape(num_ranks, rows)
    )
    spec = (
        None
        if n_valid is None
        else _row_spec((1, None), rows, valid_rows.GRANULE * heads)
    )
    if n_valid is None:
        n_valid = jnp.full((1,), num_tokens, jnp.int32)
    out_blocks, lse_blocks = axis_all_to_all.all_to_all(
        [out_blocks, lse_blocks],
        jnp.full((1,), rank, jnp.int32),
        axis,
        axes=[0, 0],
        rows=spec,
        n_valid=None
        if spec is None
        else jnp.asarray(n_valid, jnp.int32).reshape(1) * heads,
        interpret=interpret,
    )
    merged = merge_exchanged_partials(
        out_blocks,
        lse_blocks,
        query.reshape(rows, head_dim),
        key.reshape(num_tokens, head_dim),
        value.reshape(num_tokens, head_dim),
        n_valid,
        cu_q_lens,
        distribution,
        attn=attn,
        interpret=interpret,
    )
    return merged.reshape(num_tokens, heads, head_dim)


def sharded_gather_heads(mesh, rank: int, axis: str, *, interpret: bool = False):
    """`dcp_gather_heads` over `mesh`, in the global form a jax_op runs:
    ``query`` [R * T, H, D] holds each rank's block along `axis`, ``n_valid``
    int32 [1] is replicated; returns [R * T, R * H, D]."""
    local, replicated = P(axis), P()

    def fn(query: jax.Array, n_valid: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda q, nv: dcp_gather_heads(
                q, rank, axis, n_valid=nv, interpret=interpret
            ),
            mesh=mesh,
            in_specs=(local, replicated),
            out_specs=local,
            check_vma=False,
        )(query, n_valid)

    return fn


def sharded_exchange_merge(
    mesh,
    rank: int,
    axis: str,
    attn: NewTokenAttention,
    *,
    interpret: bool = False,
):
    """`dcp_exchange_merge` over `mesh`, in the global form a jax_op runs: the
    five per-rank operands hold each rank's block along `axis`; ``n_valid``
    (int32 [1]), ``cu_q_lens`` and ``distribution`` are replicated; returns
    [R * T, H, D]."""
    local, replicated = P(axis), P()

    def fn(
        ctx_out: jax.Array,
        ctx_lse: jax.Array,
        query: jax.Array,
        key: jax.Array,
        value: jax.Array,
        n_valid: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            lambda co, cl, q, k, v, nv, cu, dist: dcp_exchange_merge(
                co,
                cl,
                q,
                k,
                v,
                cu,
                dist,
                rank,
                axis,
                attn=attn,
                n_valid=nv,
                interpret=interpret,
            ),
            mesh=mesh,
            in_specs=(local,) * 5 + (replicated,) * 3,
            out_specs=local,
            check_vma=False,
        )(ctx_out, ctx_lse, query, key, value, n_valid, cu_q_lens, distribution)

    return fn
