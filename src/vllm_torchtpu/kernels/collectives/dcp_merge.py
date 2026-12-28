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
Pallas call: an exchange (`axis_all_to_all`'s protocol) of each rank's bf16
partial and LSEs for the destination's heads, during which the rank attends
the step's new tokens, then a local merge, instead of an LSE all-gather, an
f32 weighting, a reduce-scatter and a NEW_TOKENS_ONLY attention pass.

Partials merge as [rows, D] matrices in VMEM, a row per (token, head): the
[T, H, D] form with H = 2 packs two rows per vreg tile, which made the XLA
merge 4x slower than its bytes.

The call reads its operands where their producers leave them, in HBM: the
cache pass's output as it is ([T, R, H, D]; each rank's head block crosses as
one strided copy), this rank's query in the projection kernel's [T, H, D], and
the new tokens and step metadata, copied in by the kernel while its peers
reach the barrier. Left to XLA, they were staged in VMEM by copies it can only
issue once the cache pass, which takes all of VMEM, has ended, and relaid by
ops that run then.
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

# Heads per 32-bit word of the cache pass's bf16 LSE rows.
LSE_PACKING = 2


def _new_token_partial(cu_q_lens_ref, distribution_ref, q_ref, k_ref, v_ref, attn):
    """This rank's heads attending the step's new tokens, in f32: each token
    sees its own sequence's new tokens up to itself.

    cu_q_lens_ref [max_num_seqs + 1] and distribution_ref [3]: the step's
    sequences; q_ref [T, heads, D]; k_ref, v_ref [T, D]. Rows are
    token * heads + head.
    Returns the partial [rows, D] (zero for rows that see no token) and its
    log-sum-exps [rows, 1] (-inf there).
    """
    num_tokens, heads, head_dim = q_ref.shape
    rows = num_tokens * heads
    q = q_ref[...].reshape(rows, head_dim)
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
        q,
        k_ref[...].astype(q.dtype),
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
        probs.astype(q.dtype),
        v_ref[...].astype(q.dtype),
        preferred_element_type=jnp.float32,
    ) * (attn.v_scale / jnp.where(total > 0, total, 1.0))
    lse = jnp.where(total > 0, peak + jnp.log(total), -jnp.inf)
    return out, lse


def _merge_into(merged_ref, n_valid, out_ref, lses, new_out, new_lse, num_tokens):
    """merged_ref [rows, D] <- the LSE-weighted merge of out_ref [R, T, H, D]
    (LSEs `lses` [R, rows] f32) and the new-token partial, in f32; rows of
    tokens >= n_valid are zero."""
    num_ranks = out_ref.shape[0]
    rows, head_dim = merged_ref.shape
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
        partial = out_ref[r].reshape(rows, head_dim).astype(jnp.float32)
        acc = acc + jnp.where(w > 0, w * partial, 0.0)
    token = jax.lax.broadcasted_iota(jnp.int32, (rows, head_dim), 0) // (
        rows // num_tokens
    )
    merged_ref[...] = jnp.where(token < n_valid, acc * inv_norm, 0.0).astype(
        merged_ref.dtype
    )


def _compact_lses(raw_ref, reached_ref, compact_ref, heads: int) -> None:
    """compact_ref [R, 1, rows] f32 <- the cache pass's LSEs as the merge reads
    them: raw_ref [T * W, LSE_PACKING, lanes] (bf16 rows, one per token and
    head, its value on every lane: token t's heads are its W 32-bit words of
    LSE_PACKING heads) and reached_ref [T] (int32 in SMEM, 0 for a token the
    pass reached no row of: its LSE rows are unwritten). A row of rank r's block is
    token * heads + head, `heads` being each rank's. Rows not reached, and
    non-finite LSEs, become -inf; the merge gives either no weight, so the
    result is the same as the LSEs taken lane 0 and masked."""
    num_ranks, _, rows = compact_ref.shape
    lanes = raw_ref.shape[-1]
    num_tokens = rows // heads
    words_per_token = raw_ref.shape[0] // num_tokens
    token = jax.lax.broadcasted_iota(jnp.int32, (1, rows), 1) // heads

    def mark(t, reached):
        return jnp.where(token == t, reached_ref[t], reached)

    reached = (
        jax.lax.fori_loop(
            0, num_tokens, mark, jnp.zeros((1, rows), jnp.int32), unroll=8
        )
        != 0
    )

    def words(w):  # token t's w-th word, for every t: [T, lanes]
        rows_w = raw_ref[pl.ds(w, num_tokens, words_per_token)]
        return pltpu.bitcast(rows_w, jnp.uint32).reshape(num_tokens, lanes)

    for r in range(num_ranks):
        if heads >= LSE_PACKING:
            # The rank's words, token-major -> [rows, lanes] bf16.
            first = r * heads // LSE_PACKING
            ws = [words(first + i) for i in range(heads // LSE_PACKING)]
            ws = ws[0] if len(ws) == 1 else jnp.stack(ws, 1).reshape(-1, lanes)
            rank_rows = pltpu.bitcast(ws, jnp.bfloat16)
        else:  # one head: half of each token's word
            pair = pltpu.bitcast(words(r // LSE_PACKING), jnp.bfloat16)
            rank_rows = pair.reshape(num_tokens, LSE_PACKING, lanes)[:, r % LSE_PACKING]
        lse = rank_rows.astype(jnp.float32).T[:1]  # lanes hold one value
        compact_ref[r] = jnp.where(reached & jnp.isfinite(lse), lse, -jnp.inf)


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


@functools.cache
def _call(
    num_ranks,
    heads,
    head_dim,
    num_tokens,
    num_seqs,
    lanes,
    dtype,
    kv_dtype,
    mesh_axis,
    attn,
    interpret,
):
    """The exchange, the new-token attention and the merge in one call: the
    attention runs while the exchange's copies fly; the cache pass's LSEs are
    compacted while the peers reach the barrier."""
    rows = num_tokens * heads
    # Rows of a partial's [T, H, D] block are tokens.
    spec = _row_spec((0, None), num_tokens, valid_rows.GRANULE)

    def kernel(
        meta_hbm,
        cu_q_lens_hbm,
        distribution_hbm,
        out_hbm,
        lse_raw_hbm,
        reached_hbm,
        q_hbm,
        k_hbm,
        v_hbm,
        merged_ref,
        meta_ref,
        cu_q_lens_ref,
        distribution_ref,
        q_ref,
        k_ref,
        v_ref,
        lse_raw,
        reached,
        lses_ref,
        recv_out,
        recv_lse,
        in_sem,
        send_sem,
        recv_sem,
        local_sem,
    ):
        inputs = [
            pltpu.make_async_copy(src, dst, in_sem.at[i])
            for i, (src, dst) in enumerate(
                (
                    (meta_hbm, meta_ref),
                    (cu_q_lens_hbm, cu_q_lens_ref),
                    (distribution_hbm, distribution_ref),
                    (q_hbm, q_ref),
                    (k_hbm, k_ref),
                    (v_hbm, v_ref),
                    (lse_raw_hbm, lse_raw),
                    (reached_hbm, reached),
                )
            )
        ]
        for copy in inputs:
            copy.start()
        # (source, receive buffer, the source's rank axis, row axis of a block)
        parts = ((out_hbm, recv_out, 1, 0), (lses_ref, recv_lse, 0, None))

        def block(ref, r, rank_axis, axis, n_rows):
            view = ref.at[(slice(None),) * rank_axis + (r,)]
            return valid_rows.view(view, axis, n_rows)

        def sends(n_rows):
            for step in range(1, num_ranks):
                target = jax.lax.rem(me + step, num_ranks)
                for i, (hbm, vmem, rank_axis, axis) in enumerate(parts):
                    yield pltpu.make_async_remote_copy(
                        block(hbm, target, rank_axis, axis, n_rows),
                        block(vmem, me, 0, axis, n_rows),
                        send_sem.at[i, step],
                        recv_sem.at[i, me],
                        device_id={mesh_axis: target},
                        device_id_type=pl.DeviceIdType.MESH,
                    )

        def local(n_rows):
            for i, (hbm, vmem, rank_axis, axis) in enumerate(parts):
                yield pltpu.make_async_copy(
                    block(hbm, me, rank_axis, axis, n_rows),
                    block(vmem, me, 0, axis, n_rows),
                    local_sem.at[i],
                )

        def start(n_rows):
            for copy in (*sends(n_rows), *local(n_rows)):
                copy.start()

        def finish(n_rows):
            for copy in local(n_rows):
                copy.wait()
            for step in range(1, num_ranks):
                src = jax.lax.rem(me + num_ranks - step, num_ranks)
                for i, (_, vmem, _, axis) in enumerate(parts):
                    dst = block(vmem, src, 0, axis, n_rows)
                    pltpu.make_async_copy(dst, dst, recv_sem.at[i, src]).wait_recv()

        def drain_sends(n_rows):
            for copy in sends(n_rows):
                copy.wait_send()

        barrier = pltpu.get_barrier_semaphore()
        for d in range(num_ranks):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={mesh_axis: d},
                device_id_type=pl.DeviceIdType.MESH,
            )
        inputs[-2].wait()
        inputs[-1].wait()
        _compact_lses(lse_raw, reached, lses_ref, heads)
        # Every peer has entered the call: its receive buffers are live.
        pl.semaphore_wait(barrier, num_ranks)
        inputs[0].wait()
        me, n_valid = meta_ref[0], meta_ref[1]
        valid_rows.for_valid_rows(spec, n_valid, start)
        for copy in inputs[1:-2]:
            copy.wait()
        new_out, new_lse = _new_token_partial(
            cu_q_lens_ref, distribution_ref, q_ref, k_ref, v_ref, attn
        )
        valid_rows.for_valid_rows(spec, n_valid, finish)
        lses = jnp.concatenate([recv_lse[r] for r in range(num_ranks)])
        _merge_into(merged_ref, n_valid, recv_out, lses, new_out, new_lse, num_tokens)
        valid_rows.for_valid_rows(spec, n_valid, drain_sends)

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[hbm_spec] * 9,
            out_specs=vmem_spec,
            scratch_shapes=[
                pltpu.SMEM((2,), jnp.int32),
                pltpu.SMEM((num_seqs + 1,), jnp.int32),
                pltpu.SMEM((3,), jnp.int32),
                pltpu.VMEM((num_tokens, heads, head_dim), dtype),
                pltpu.VMEM((num_tokens, head_dim), kv_dtype),
                pltpu.VMEM((num_tokens, head_dim), kv_dtype),
                pltpu.VMEM(
                    (num_tokens * num_ranks * heads // LSE_PACKING, LSE_PACKING, lanes),
                    dtype,
                ),
                pltpu.SMEM((num_tokens,), jnp.int32),
                # A [1, rows] block per rank, each on its own tiles: this
                # rank's LSEs, compacted for the exchange.
                pltpu.VMEM((num_ranks, 1, rows), jnp.float32),
                pltpu.VMEM((num_ranks, num_tokens, heads, head_dim), dtype),
                # The LSE blocks received, laid out as above.
                pltpu.VMEM((num_ranks, 1, rows), jnp.float32),
                pltpu.SemaphoreType.DMA((8,)),
                pltpu.SemaphoreType.DMA((2, num_ranks)),
                pltpu.SemaphoreType.DMA((2, num_ranks)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((rows, head_dim), dtype),
        compiler_params=pltpu.CompilerParams(
            collective_id=axis_all_gather.COLLECTIVE_ID
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"dcp_exchange_merge-r{rows}",
    )


def dcp_exchange_merge(
    ctx_out: jax.Array,
    ctx_lse: jax.Array,
    reached: jax.Array,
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
    cache-pass partial over every rank's heads (``ctx_out`` [T, R * H, D];
    ``ctx_lse`` [T, R * H, lanes], the pass's LSE rows as it writes them, a
    row's value on every lane, in ``ctx_out``'s dtype; ``reached`` [T], false
    for tokens the pass reached no row of, whose LSE rows are unwritten) and
    its heads (``query`` [T, H, D]) attending the step's new tokens (``key``,
    ``value`` [T, 1, D] in the KV cache dtype) as `attn` says.

    One call: each rank sends head block d of its partial (one strided copy
    out of [T, R, H, D], H * D contiguous per token) and LSEs (rank-major) to
    rank d, straight into the destination's VMEM, attends the new tokens while
    those copies fly, then
    merges the R cache partials and the new-token one in f32, rounded to bf16
    once (the NEW_TOKENS_ONLY pass, `cp_lse_ag_out_rs` and
    `merge_attn_results` round at least three times). With `n_valid` (the
    step's token count) only the partials' valid rows move; the output's
    padding rows are zero either way. The new tokens are not written to the KV
    cache here (`batched_rpa.cp_kv_write`)."""
    num_tokens, all_heads, head_dim = ctx_out.shape
    num_ranks = jax.lax.axis_size(axis)
    heads = all_heads // num_ranks
    if not merge_supports(num_tokens, heads):
        raise ValueError(
            f"{num_tokens} tokens x {heads} heads: the merge needs a multiple "
            f"of 128 rows, at most {MAX_MERGE_ROWS}, and a power-of-two head count"
        )
    lanes = ctx_lse.shape[-1]
    if (
        ctx_lse.shape != (num_tokens, all_heads, lanes)
        or ctx_lse.dtype != ctx_out.dtype
        or jnp.dtype(ctx_lse.dtype).itemsize * LSE_PACKING != 4
        or all_heads % LSE_PACKING
    ):
        raise ValueError(
            f"LSE rows {ctx_lse.shape} {ctx_lse.dtype}: want {(num_tokens, all_heads)}"
            f" x lanes in {ctx_out.dtype}, bf16 heads in whole 32-bit words"
        )
    call = _call(
        num_ranks,
        heads,
        head_dim,
        num_tokens,
        cu_q_lens.shape[0] - 1,
        lanes,
        jnp.dtype(query.dtype),
        jnp.dtype(key.dtype),
        axis,
        attn,
        interpret,
    )
    if n_valid is None:
        n_valid = jnp.full((1,), num_tokens, jnp.int32)
    meta = jnp.stack([jnp.int32(rank), jnp.asarray(n_valid, jnp.int32).reshape(())])
    hbm = functools.partial(pltpu.with_memory_space_constraint, memory_space=pltpu.HBM)
    merged = call(
        hbm(meta),
        hbm(cu_q_lens.astype(jnp.int32)),
        hbm(distribution.astype(jnp.int32)),
        hbm(ctx_out.reshape(num_tokens, num_ranks, heads, head_dim)),
        hbm(ctx_lse.reshape(-1, LSE_PACKING, lanes)),
        hbm(reached.astype(jnp.int32)),
        hbm(query),
        hbm(key.reshape(num_tokens, head_dim)),
        hbm(value.reshape(num_tokens, head_dim)),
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
    mesh, rank: int, axis: str, attn: NewTokenAttention, *, interpret: bool = False
):
    """`dcp_exchange_merge` over `mesh`, in the global form a jax_op runs: the
    six per-rank operands hold each rank's block along `axis`; ``n_valid``
    (int32 [1]), ``cu_q_lens`` and ``distribution`` are replicated; returns
    [R * T, H, D]."""
    local, replicated = P(axis), P()

    def fn(
        ctx_out: jax.Array,
        ctx_lse: jax.Array,
        reached: jax.Array,
        query: jax.Array,
        key: jax.Array,
        value: jax.Array,
        n_valid: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            lambda co, cl, re, q, k, v, nv, cu, dist: dcp_exchange_merge(
                co,
                cl,
                re,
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
            in_specs=(local,) * 6 + (replicated,) * 3,
            out_specs=local,
            check_vma=False,
        )(
            ctx_out,
            ctx_lse,
            reached,
            query,
            key,
            value,
            n_valid,
            cu_q_lens,
            distribution,
        )

    return fn
