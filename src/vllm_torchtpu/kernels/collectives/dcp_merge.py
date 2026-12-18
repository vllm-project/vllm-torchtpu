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

# Rows (tokens x heads) the VMEM-resident merge takes: its partials are
# R x rows x D bf16 (4 MiB at DCP8, D=256, 1024 rows) plus f32 temporaries.
MAX_MERGE_ROWS = 1024


def _merge_kernel(meta_ref, out_ref, lse_ref, new_out_ref, new_lse_ref, merged_ref):
    """LSE-weighted merge of R cache partials and the new-token partial.

    meta_ref: [n_valid rows]; out_ref [R, rows, D] bf16 (block r: rank r's
    partial); lse_ref [R, rows] f32; new_out_ref [rows, D]; new_lse_ref
    [1, rows] f32; merged_ref [rows, D]. Rows >= n_valid are zero.
    """
    num_ranks, rows, head_dim = out_ref.shape
    lses = jnp.concatenate([lse_ref[...], new_lse_ref[...]], axis=0)  # [R + 1, rows]
    finite = jnp.isfinite(lses)
    shift = jnp.max(jnp.where(finite, lses, -jnp.inf), axis=0, keepdims=True)
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    weights = jnp.where(finite, jnp.exp(lses - shift), 0.0)
    norm = jnp.sum(weights, axis=0, keepdims=True)
    weights = weights / jnp.where(norm > 0, norm, 1.0)
    # Rows to sublanes: one weight column per partial.
    pad = (-(num_ranks + 1)) % 8
    if pad:
        weights = jnp.concatenate([weights, jnp.zeros((pad, rows), jnp.float32)])
    columns = weights.T  # [rows, R + 1 + pad]

    def term(i, part):
        w = columns[:, i : i + 1]
        # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
        return jnp.where(w > 0, w * part.astype(jnp.float32), 0.0)

    acc = term(num_ranks, new_out_ref[...])
    for r in range(num_ranks):
        acc = acc + term(r, out_ref[r])
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, head_dim), 0)
    merged_ref[...] = jnp.where(row < meta_ref[0], acc, 0.0).astype(merged_ref.dtype)


def merge_exchanged_partials(
    ctx_out: jax.Array,
    ctx_lse: jax.Array,
    new_out: jax.Array,
    new_lse: jax.Array,
    n_valid_rows: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """LSE-weighted merge of every DCP rank's cache partial and the new-token
    partial for this rank's heads, in f32, rounded once.

    Args:
        ctx_out: [R, rows, D], block r is rank r's cache-pass partial.
        ctx_lse: [R, rows] f32, their log-sum-exps.
        new_out: [rows, D], the new-token pass.
        new_lse: [1, rows] f32, its log-sum-exps.
        n_valid_rows: int32, one element: rows at and past it come out zero.
    Returns:
        [rows, D] in new_out.dtype.
    """
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _merge_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[vmem] * 4, out_specs=vmem
        ),
        out_shape=jax.ShapeDtypeStruct(new_out.shape, new_out.dtype),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="dcp_merge_partials",
    )(
        jnp.asarray(n_valid_rows, jnp.int32).reshape(1),
        ctx_out,
        ctx_lse,
        new_out,
        new_lse,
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
    exchange, then merges the R partials and the new-token one locally
    (`merge_exchanged_partials`): the result `cp_lse_ag_out_rs` +
    `merge_attn_results` compute, summed in another order and rounded to bf16
    once instead of twice. Both cross rank-major, so each copy is one
    contiguous block. With `n_valid` (the step's token count) only the
    partials' valid rows move (the LSEs are a few hundred bytes and move
    whole), and the output's padding rows are zero.
    """
    num_tokens, all_heads, head_dim = ctx_out.shape
    num_ranks = jax.lax.axis_size(axis)
    heads = all_heads // num_ranks
    rows = num_tokens * heads
    if rows % 128 or rows > MAX_MERGE_ROWS:
        # The merge keeps the rows' LSEs on lanes and every operand in VMEM.
        raise ValueError(
            f"{num_tokens} tokens x {heads} heads: the merge needs a multiple "
            f"of 128 rows, at most {MAX_MERGE_ROWS}"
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
    n_valid_rows = (
        jnp.full((1,), rows, jnp.int32)
        if n_valid is None
        else jnp.asarray(n_valid, jnp.int32).reshape(1) * heads
    )
    out_blocks, lse_blocks = axis_all_to_all.all_to_all(
        [out_blocks, lse_blocks],
        jnp.full((1,), rank, jnp.int32),
        axis,
        axes=[0, 0],
        rows=spec,
        n_valid=None if spec is None else n_valid_rows,
        interpret=interpret,
    )
    merged = merge_exchanged_partials(
        out_blocks,
        lse_blocks,
        new_out.reshape(rows, head_dim),
        new_lse.astype(jnp.float32).reshape(1, rows),
        n_valid_rows,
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


def sharded_exchange_merge(mesh, rank: int, axis: str, *, interpret: bool = False):
    """`dcp_exchange_merge` over `mesh`, in the global form a jax_op runs:
    the four partial operands hold each rank's block along `axis`,
    ``n_valid`` int32 [1] is replicated; returns [R * T, H, D]."""
    local, replicated = P(axis), P()

    def fn(
        ctx_out: jax.Array,
        ctx_lse: jax.Array,
        new_out: jax.Array,
        new_lse: jax.Array,
        n_valid: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            lambda co, cl, no, nl, nv: dcp_exchange_merge(
                co, cl, no, nl, rank, axis, n_valid=nv, interpret=interpret
            ),
            mesh=mesh,
            in_specs=(local, local, local, local, replicated),
            out_specs=local,
            check_vma=False,
        )(ctx_out, ctx_lse, new_out, new_lse, n_valid)

    return fn
