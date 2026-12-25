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
"""Inkling2 block attention residual and the RMSNorm after it.

Per row (fp32 throughout, as ``ops/attn_res.py:block_attn_res`` and
``model.py:rms_norm``), with sources ``s`` and queries ``q``:

    r_s   = rsqrt(mean(src_s^2) + eps)
    x_q   = sum_s softmax_s(q . src_s * r_s / sqrt(H)) * r_s * src_s
    out_o = bf16(x_q * rsqrt(mean(x_q^2) + eps) * w_o)

One call holds every row of a step, for all of a layer input's queries and
norms: each bf16 source is read once for its sum of squares and query dots
(its fp32 copy stays in VMEM for the weighted sum), and the mix is normed in
VMEM. Row sums accumulate in 128-lane partials and fold across lanes once per
source. A decode step's rows are one grid-less block; a prefill or mixed
step's run as a grid of row tiles, whose sources and outputs the pipeline
moves behind the previous tile's compute. Rows are independent and every row
runs the same instructions either way.

A block's ``r_s`` is the same in every later call, so a call takes those of the
leading blocks as earlier calls computed them (bitwise the same values, from
the same instructions) and skips their sums of squares; it returns the ones it
computes for later calls.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# Lanes of a returned inverse RMS: each row's value on every lane.
INV_RMS_LANES = _LANES
# Rows per group: one packed bf16 sublane tile. Rows are independent, so each
# group runs the whole computation and its per-row scalars stay in 2 vregs.
_GROUP_ROWS = 16
# Lanes per column chunk: up to 8 fp32 vregs of a 16-row group.
_MAX_CHUNK_LANES = 512
# Calls of at most this many rows (the decode buckets) hold them all in VMEM,
# where XLA stages the operands behind the ops before the call.
WHOLE_MAX_ROWS = 32
# Rows per grid step of a larger call. On a 512-row bench call 64-row tiles ran
# 0-20% faster than 32-row ones; 128-row tiles need over 34 MiB of scoped VMEM
# at 9 sources.
_TILE_ROWS = 64
# The grid path's scoped VMEM, of the core's 64 MiB.
_MAX_GRID_VMEM = 48 << 20
# Rows per grid step of ``attn_res_norm_prefixed``: 128-row tiles ran 5-13%
# faster than 64-row ones on a 512-row bench call.
_PREFIXED_TILE_ROWS = 128


def supports(num_rows: int, hidden: int) -> bool:
    """Whether the kernel takes ``[num_rows, hidden]`` sources."""
    return num_rows % _GROUP_ROWS == 0 and hidden % _LANES == 0


def _tile_rows(num_rows: int) -> int:
    tile = _TILE_ROWS
    while num_rows % tile:
        tile //= 2
    return tile


def _chunk_lanes(hidden: int) -> int:
    lanes = _MAX_CHUNK_LANES
    while hidden % lanes:
        lanes //= 2
    return lanes


def _fold(x: jax.Array) -> jax.Array:
    """``[R, k * 128] -> [R, 128]``: the sum of the 128-lane slices."""
    out = x[:, :_LANES]
    for k in range(1, x.shape[1] // _LANES):
        out = out + x[:, k * _LANES : (k + 1) * _LANES]
    return out


def _row_operands(args: Sequence[jax.Array]) -> list[jax.Array]:
    """Kept in HBM: left free, XLA stages each whole row operand into VMEM
    before the call; in HBM, the pipeline fetches tiles behind the compute."""
    return [pltpu.with_memory_space_constraint(a, memory_space=pltpu.HBM) for a in args]


def _kernel(
    *refs,
    num_blocks: int,
    num_cached: int,
    num_returned: int,
    num_last: int,
    num_queries: int,
    num_outputs: int,
    eps: float,
):
    refs = list(refs)

    def take(n):
        taken = refs[:n]
        del refs[:n]
        return taken

    block_refs = take(num_blocks)
    last_refs = take(num_last)
    (q_ref,) = take(1)
    w_refs = take(num_outputs)
    cached_refs = take(num_cached)  # [T, 128]: r of blocks[:num_cached]
    out_refs = take(num_outputs)
    rms_refs = take(num_returned)  # [T, 128]: r of the next sources
    (f32_ref,) = take(1)  # [num_sources, G, H]: the group's sources in fp32
    (x_ref,) = take(1)  # [G, H]: one query's mix
    assert not refs

    num_rows, hidden = out_refs[0].shape
    num_sources = num_blocks + 1
    lanes = _chunk_lanes(hidden)
    chunks = [slice(c, c + lanes) for c in range(0, hidden, lanes)]

    def row_sum(acc):
        return jnp.sum(acc, axis=-1, keepdims=True)

    def group(rows):
        def load(s, cols):
            if s < num_blocks:
                return block_refs[s][rows, cols].astype(jnp.float32)
            v = last_refs[0][rows, cols].astype(jnp.float32)
            for r in last_refs[1:]:
                v = v + r[rows, cols].astype(jnp.float32)
            return v

        # Pass 1: per source, the sum of squares and every query's dot; the
        # fp32 values are kept for pass 2.
        inv_rms, logits = [], []
        for s in range(num_sources):
            cached = s < num_cached
            sq = jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)
            dots = [jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)] * num_queries
            for cols in chunks:
                v = load(s, cols)
                f32_ref[s, :, cols] = v
                if not cached:
                    sq = sq + _fold(v * v)
                for q in range(num_queries):
                    dots[q] = dots[q] + _fold(v * q_ref[q : q + 1, cols])
            if cached:
                # All 128 lanes: a [G, 1] slice would cost a lane broadcast.
                r = cached_refs[s][rows, :]
            else:
                r = jax.lax.rsqrt(row_sum(sq) / hidden + eps)
            if num_cached <= s < num_cached + num_returned:
                rms_refs[s - num_cached][rows] = jnp.broadcast_to(
                    r, (_GROUP_ROWS, _LANES)
                )
            inv_rms.append(r)
            logits.append([row_sum(d) * (r * hidden**-0.5) for d in dots])

        for q in range(num_queries):
            # Softmax over the sources, folded with each source's inverse RMS.
            col = [logits[s][q] for s in range(num_sources)]
            top = functools.reduce(jnp.maximum, col)
            exps = [jnp.exp(c - top) for c in col]
            denom = functools.reduce(jnp.add, exps)
            weights = [e / denom * r for e, r in zip(exps, inv_rms, strict=True)]
            if num_cached:  # [G, 128]: one vreg column, repeated across a chunk
                weights = [jnp.tile(w, (1, lanes // _LANES)) for w in weights]

            # Pass 2: the weighted sum, then the RMSNorm of each output of it.
            sq = jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)
            for cols in chunks:
                x = weights[0] * f32_ref[0, :, cols]
                for s in range(1, num_sources):
                    x = x + weights[s] * f32_ref[s, :, cols]
                x_ref[:, cols] = x
                sq = sq + _fold(x * x)
            r = jax.lax.rsqrt(row_sum(sq) / hidden + eps)
            for o in range(num_outputs) if num_queries == 1 else [q]:
                for cols in chunks:
                    w = w_refs[o][cols].astype(jnp.float32).reshape(1, -1)
                    out_refs[o][rows, cols] = (x_ref[:, cols] * r * w).astype(
                        out_refs[o].dtype
                    )

    for g in range(num_rows // _GROUP_ROWS):
        group(slice(g * _GROUP_ROWS, (g + 1) * _GROUP_ROWS))


def attn_res_norm(
    blocks: Sequence[jax.Array],
    last: Sequence[jax.Array],
    queries: jax.Array,
    norm_weights: Sequence[jax.Array],
    *,
    eps: float,
    block_inv_rms: Sequence[jax.Array] = (),
    last_inv_rms: bool = False,
    interpret: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """``rms_norm(block_attn_res(blocks, sum(last), queries), w)``, one
    ``[T, H]`` per norm weight, in ``last[0]``'s dtype, and the inverse RMS
    this call computes of the uncached blocks (and of the last source).

    Up to 32 rows every operand is a VMEM block of the whole array: XLA
    stages the block states and parameters ahead of the call, behind the ops
    before it. More rows run as a grid of row tiles.

    Args:
      blocks: the block states, each ``[T, H]``.
      last: one or two ``[T, H]`` summed in fp32 into the last source.
      queries: fp32 ``[num_queries, H]``; output ``o`` normalizes mix ``o``
        (or mix 0 when there is one query).
      norm_weights: the ``[H]`` RMSNorm weight of each output.
      block_inv_rms: the inverse RMS of ``blocks[:len(block_inv_rms)]``, as
        an earlier call returned them.
      last_inv_rms: also return the last source's inverse RMS (a block's,
        when ``last`` is one block state).

    Returns:
      The outputs, and fp32 ``[T, INV_RMS_LANES]`` inverse RMS of
      ``blocks[len(block_inv_rms):]``, then of the last source if asked.
    """
    rows, hidden = last[0].shape
    num_queries = queries.shape[0]
    num_outputs = len(norm_weights)
    if num_queries not in (1, num_outputs):
        raise ValueError(f"{num_queries} queries for {num_outputs} outputs.")
    if len(last) not in (1, 2) or not supports(rows, hidden):
        raise ValueError(f"{len(last)} last terms of shape {last[0].shape}.")
    num_blocks = len(blocks)
    num_cached = len(block_inv_rms)
    if num_cached > num_blocks:
        raise ValueError(f"{num_cached} inverse RMS for {num_blocks} blocks.")
    num_returned = num_blocks - num_cached + last_inv_rms
    kernel = functools.partial(
        _kernel,
        num_blocks=num_blocks,
        num_cached=num_cached,
        num_returned=num_returned,
        num_last=len(last),
        num_queries=num_queries,
        num_outputs=num_outputs,
        eps=eps,
    )
    elements = rows * hidden
    # For XLA's scheduler, which overlaps the operands' staging with the ops
    # before the call.
    num_sources = num_blocks + 1
    num_computed = num_sources - num_cached
    cost = pl.CostEstimate(
        # Per source: its query dots and each query's weighted sum, squares of
        # the uncached; per output: its sum of squares and the scaling.
        flops=2
        * elements
        * (num_sources * 2 * num_queries + num_computed + 2 * num_outputs),
        transcendentals=rows * (num_computed + num_sources * num_queries + num_queries),
        bytes_accessed=2 * elements * (num_blocks + len(last) + num_outputs)
        + 4 * rows * INV_RMS_LANES * (num_cached + num_returned),
    )
    out_shape = [jax.ShapeDtypeStruct((rows, hidden), last[0].dtype)] * num_outputs
    out_shape += [
        jax.ShapeDtypeStruct((rows, INV_RMS_LANES), jnp.float32)
    ] * num_returned
    scratch_shapes = [
        pltpu.VMEM((num_sources, _GROUP_ROWS, hidden), jnp.float32),
        pltpu.VMEM((_GROUP_ROWS, hidden), jnp.float32),
    ]
    args = (*blocks, *last, queries, *norm_weights, *block_inv_rms)
    if rows <= WHOLE_MAX_ROWS:
        outs = pl.pallas_call(
            kernel,
            out_shape=out_shape,
            scratch_shapes=scratch_shapes,
            cost_estimate=cost,
            interpret=interpret,
        )(*args)
    else:
        tile = _tile_rows(rows)
        row_tile = pl.BlockSpec((tile, hidden), lambda i: (i, 0))
        rms_tile = pl.BlockSpec((tile, INV_RMS_LANES), lambda i: (i, 0))
        num_row_inputs = num_blocks + len(last)
        in_specs = [row_tile] * num_row_inputs
        in_specs += [pl.BlockSpec(queries.shape, lambda i: (0, 0))]
        in_specs += [pl.BlockSpec((hidden,), lambda i: (0,))] * num_outputs
        in_specs += [rms_tile] * num_cached
        params = num_row_inputs + 1 + num_outputs
        args = (
            *_row_operands(args[:num_row_inputs]),
            *args[num_row_inputs:params],
            *_row_operands(args[params:]),
        )
        # Double-buffered row tiles and parameters, the fp32 scratch, and room
        # for Mosaic's temporaries.
        vmem = 2 * tile * hidden * 2 * (num_row_inputs + num_outputs)
        vmem += 2 * tile * INV_RMS_LANES * 4 * (num_cached + num_returned)
        vmem += 2 * hidden * 4 * (num_queries + num_outputs)
        vmem += 4 * _GROUP_ROWS * hidden * (num_sources + 1)
        vmem += 8 << 20
        if vmem > _MAX_GRID_VMEM:
            raise ValueError(
                f"{num_sources} sources of {hidden} need {vmem} B of VMEM."
            )
        outs = pl.pallas_call(
            kernel,
            out_shape=out_shape,
            grid=(rows // tile,),
            in_specs=in_specs,
            out_specs=[row_tile] * num_outputs + [rms_tile] * num_returned,
            scratch_shapes=scratch_shapes,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",), vmem_limit_bytes=vmem
            ),
            cost_estimate=cost,
            interpret=interpret,
        )(*args)
    return list(outs[:num_outputs]), list(outs[num_outputs:])


# --- A mix split around its last source ----------------------------------------
#
# A sequence-parallel layer's block states are fixed long before the partial
# block that completes each of its mixes: they are known while the step waits
# on the collective that produces it. ``attn_res_prefix`` mixes the blocks
# alone, per query, then; ``attn_res_norm_prefixed`` adds the last source to
# each prefix and norms, the only part left between that collective and the
# next. Per row and query, with the blocks' logits ``l_b`` and the last
# source's ``l_h`` (as in the module docstring):
#
#     lse   = log(sum_b exp(l_b))
#     mix   = sum_b softmax_b(l_b) * r_b * src_b          (the prefix, fp32)
#     m     = max(lse, l_h)
#     x     = (exp(lse - m) * mix + exp(l_h - m) * r_h * h)
#             / (exp(lse - m) + exp(l_h - m))
#
# the one-call mix up to the order of its fp32 sums.


def _prefix_kernel(
    *refs,
    num_blocks: int,
    num_cached: int,
    query_rows: tuple[int, ...],
    eps: float,
):
    refs = list(refs)

    def take(n):
        taken = refs[:n]
        del refs[:n]
        return taken

    block_refs = take(num_blocks)
    # (ref, row) of every query, in order.
    queries = [
        (ref, i) for ref, n in zip(take(len(query_rows)), query_rows) for i in range(n)
    ]
    num_queries = len(queries)
    cached_refs = take(num_cached)
    mix_refs = take(num_queries)  # [T, H] fp32 per query
    lse_refs = take(num_queries)  # [T, 128] per query
    rms_refs = take(num_blocks - num_cached)
    (f32_ref,) = take(1)  # [num_blocks, G, H]
    assert not refs

    num_rows, hidden = mix_refs[0].shape
    lanes = _chunk_lanes(hidden)
    chunks = [slice(c, c + lanes) for c in range(0, hidden, lanes)]

    def row_sum(acc):
        return jnp.sum(acc, axis=-1, keepdims=True)

    def group(rows):
        inv_rms, logits = [], []
        for s in range(num_blocks):
            cached = s < num_cached
            sq = jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)
            dots = [jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)] * num_queries
            for cols in chunks:
                v = block_refs[s][rows, cols].astype(jnp.float32)
                f32_ref[s, :, cols] = v
                if not cached:
                    sq = sq + _fold(v * v)
                for q, (q_ref, i) in enumerate(queries):
                    dots[q] = dots[q] + _fold(v * q_ref[i : i + 1, cols])
            if cached:
                r = cached_refs[s][rows, :]
            else:
                r = jax.lax.rsqrt(row_sum(sq) / hidden + eps)
                rms_refs[s - num_cached][rows] = jnp.broadcast_to(
                    r, (_GROUP_ROWS, _LANES)
                )
            inv_rms.append(r)
            logits.append([row_sum(d) * (r * hidden**-0.5) for d in dots])

        for q in range(num_queries):
            col = [logits[s][q] for s in range(num_blocks)]
            top = functools.reduce(jnp.maximum, col)
            exps = [jnp.exp(c - top) for c in col]
            denom = functools.reduce(jnp.add, exps)
            lse = top + jnp.log(denom)
            lse_refs[q][rows] = jnp.broadcast_to(lse, (_GROUP_ROWS, _LANES))
            weights = [e / denom * r for e, r in zip(exps, inv_rms, strict=True)]
            weights = [jnp.broadcast_to(w, (_GROUP_ROWS, _LANES)) for w in weights]
            weights = [jnp.tile(w, (1, lanes // _LANES)) for w in weights]
            for cols in chunks:
                x = weights[0] * f32_ref[0, :, cols]
                for s in range(1, num_blocks):
                    x = x + weights[s] * f32_ref[s, :, cols]
                mix_refs[q][rows, cols] = x

    for g in range(num_rows // _GROUP_ROWS):
        group(slice(g * _GROUP_ROWS, (g + 1) * _GROUP_ROWS))


def attn_res_prefix(
    blocks: Sequence[jax.Array],
    queries: Sequence[jax.Array],
    *,
    eps: float,
    block_inv_rms: Sequence[jax.Array] = (),
    tile_rows: int = _TILE_ROWS,
    interpret: bool = False,
) -> tuple[list[jax.Array], list[jax.Array], list[jax.Array]]:
    """The blocks' part of each query's mix, for ``attn_res_norm_prefixed``.

    Args:
      blocks: the block states, each ``[T, H]``, at least one; ``T`` more than
        32 rows (a row-tile grid).
      queries: fp32 ``[n, H]`` arrays: the queries in order, as one per
        mix the prefixes complete takes them.
      block_inv_rms: as ``attn_res_norm``'s.

    Returns:
      Per query, the fp32 ``[T, H]`` mix of the blocks and the fp32
      ``[T, INV_RMS_LANES]`` log-sum-exp of their logits (each row's value on
      every lane); and the inverse RMS of ``blocks[len(block_inv_rms):]``.
    """
    rows, hidden = blocks[0].shape
    num_blocks, num_cached = len(blocks), len(block_inv_rms)
    query_rows = tuple(q.shape[0] for q in queries)
    num_queries = sum(query_rows)
    if not supports(rows, hidden) or rows <= WHOLE_MAX_ROWS:
        raise ValueError(f"Unsupported prefix of {blocks[0].shape}.")
    if num_cached > num_blocks:
        raise ValueError(f"{num_cached} inverse RMS for {num_blocks} blocks.")
    num_returned = num_blocks - num_cached
    tile = _tile_rows(rows) if rows % tile_rows else tile_rows
    row_tile = pl.BlockSpec((tile, hidden), lambda i: (i, 0))
    rms_tile = pl.BlockSpec((tile, INV_RMS_LANES), lambda i: (i, 0))
    vmem = 2 * tile * hidden * (2 * num_blocks + 4 * num_queries)
    vmem += 2 * tile * INV_RMS_LANES * 4 * (num_blocks + num_queries)
    vmem += 2 * hidden * 4 * num_queries
    vmem += 4 * _GROUP_ROWS * hidden * num_blocks
    vmem += 8 << 20
    if vmem > _MAX_GRID_VMEM:
        raise ValueError(f"{num_blocks} blocks of {hidden} need {vmem} B of VMEM.")
    elements = rows * hidden
    outs = pl.pallas_call(
        functools.partial(
            _prefix_kernel,
            num_blocks=num_blocks,
            num_cached=num_cached,
            query_rows=query_rows,
            eps=eps,
        ),
        # In HBM, where the finishing call reads them: left to XLA, the
        # prefixes came out in VMEM and were evicted on the critical path.
        out_shape=[
            pltpu.HBM(shape, jnp.float32)
            for shape in [(rows, hidden)] * num_queries
            + [(rows, INV_RMS_LANES)] * (num_queries + num_returned)
        ],
        grid=(rows // tile,),
        in_specs=[row_tile] * num_blocks
        + [pl.BlockSpec(q.shape, lambda i: (0, 0)) for q in queries]
        + [rms_tile] * num_cached,
        out_specs=[row_tile] * num_queries + [rms_tile] * (num_queries + num_returned),
        scratch_shapes=[pltpu.VMEM((num_blocks, _GROUP_ROWS, hidden), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=vmem
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * elements * num_blocks * (2 * num_queries + 1),
            transcendentals=rows * num_queries * (num_blocks + 1),
            bytes_accessed=2 * elements * num_blocks + 4 * elements * num_queries,
        ),
        interpret=interpret,
    )(*_row_operands(blocks), *queries, *_row_operands(block_inv_rms))
    return (
        list(outs[:num_queries]),
        list(outs[num_queries : 2 * num_queries]),
        list(outs[2 * num_queries :]),
    )


def _prefixed_kernel(
    *refs,
    num_last: int,
    num_queries: int,
    num_outputs: int,
    last_inv_rms: bool,
    eps: float,
):
    refs = list(refs)

    def take(n):
        taken = refs[:n]
        del refs[:n]
        return taken

    mix_refs = take(num_queries)
    lse_refs = take(num_queries)
    last_refs = take(num_last)
    (q_ref,) = take(1)
    w_refs = take(num_outputs)
    out_refs = take(num_outputs)
    rms_refs = take(int(last_inv_rms))
    (f32_ref,) = take(1)  # [G, H]: the last source in fp32
    (x_ref,) = take(1)  # [G, H]: one query's mix
    assert not refs

    num_rows, hidden = out_refs[0].shape
    lanes = _chunk_lanes(hidden)
    chunks = [slice(c, c + lanes) for c in range(0, hidden, lanes)]

    def row_sum(acc):
        return jnp.sum(acc, axis=-1, keepdims=True)

    def group(rows):
        sq = jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)
        dots = [jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)] * num_queries
        for cols in chunks:
            v = last_refs[0][rows, cols].astype(jnp.float32)
            for r in last_refs[1:]:
                v = v + r[rows, cols].astype(jnp.float32)
            f32_ref[:, cols] = v
            sq = sq + _fold(v * v)
            for q in range(num_queries):
                dots[q] = dots[q] + _fold(v * q_ref[q : q + 1, cols])
        r = jax.lax.rsqrt(row_sum(sq) / hidden + eps)
        if last_inv_rms:
            rms_refs[0][rows] = jnp.broadcast_to(r, (_GROUP_ROWS, _LANES))

        for q in range(num_queries):
            lse = lse_refs[q][rows, :]
            logit = row_sum(dots[q]) * (r * hidden**-0.5)
            top = jnp.maximum(lse, logit)
            e_prefix, e_last = jnp.exp(lse - top), jnp.exp(logit - top)
            denom = e_prefix + e_last
            w_prefix = jnp.tile(e_prefix / denom, (1, lanes // _LANES))
            w_last = jnp.tile(e_last / denom * r, (1, lanes // _LANES))
            sq = jnp.zeros((_GROUP_ROWS, _LANES), jnp.float32)
            for cols in chunks:
                x = w_prefix * mix_refs[q][rows, cols] + w_last * f32_ref[:, cols]
                x_ref[:, cols] = x
                sq = sq + _fold(x * x)
            r_x = jax.lax.rsqrt(row_sum(sq) / hidden + eps)
            for o in range(num_outputs) if num_queries == 1 else [q]:
                for cols in chunks:
                    w = w_refs[o][cols].astype(jnp.float32).reshape(1, -1)
                    out_refs[o][rows, cols] = (x_ref[:, cols] * r_x * w).astype(
                        out_refs[o].dtype
                    )

    for g in range(num_rows // _GROUP_ROWS):
        group(slice(g * _GROUP_ROWS, (g + 1) * _GROUP_ROWS))


def attn_res_norm_prefixed(
    prefix: tuple[Sequence[jax.Array], Sequence[jax.Array]],
    last: Sequence[jax.Array],
    queries: jax.Array,
    norm_weights: Sequence[jax.Array],
    *,
    eps: float,
    last_inv_rms: bool = False,
    tile_rows: int = _PREFIXED_TILE_ROWS,
    interpret: bool = False,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """``attn_res_norm`` of the blocks ``attn_res_prefix`` mixed into
    ``prefix`` (its mixes and log-sum-exps, for the same ``queries``), and
    ``last``: one or two ``[T, H]`` summed in fp32 into the last source.
    Returns the outputs and, with ``last_inv_rms``, the last source's inverse
    RMS."""
    mixes, lses = prefix
    rows, hidden = last[0].shape
    num_queries, num_outputs = queries.shape[0], len(norm_weights)
    if num_queries not in (1, num_outputs):
        raise ValueError(f"{num_queries} queries for {num_outputs} outputs.")
    if len(mixes) != num_queries or len(lses) != num_queries:
        raise ValueError(f"{len(mixes)} prefixes for {num_queries} queries.")
    if len(last) not in (1, 2) or not supports(rows, hidden) or rows <= WHOLE_MAX_ROWS:
        raise ValueError(f"{len(last)} last terms of shape {last[0].shape}.")
    tile = _tile_rows(rows) if rows % tile_rows else tile_rows
    row_tile = pl.BlockSpec((tile, hidden), lambda i: (i, 0))
    rms_tile = pl.BlockSpec((tile, INV_RMS_LANES), lambda i: (i, 0))
    vmem = 2 * tile * hidden * (4 * num_queries + 2 * (len(last) + num_outputs))
    vmem += 2 * tile * INV_RMS_LANES * 4 * (num_queries + last_inv_rms)
    vmem += 2 * hidden * 4 * (num_queries + num_outputs)
    vmem += 4 * _GROUP_ROWS * hidden * 2
    vmem += 8 << 20
    if vmem > _MAX_GRID_VMEM:
        raise ValueError(f"{num_queries} prefixes of {hidden} need {vmem} B of VMEM.")
    # ``last`` stays where its producers (the output conv, the residual add)
    # leave it, often VMEM: constrained to HBM it took an eviction copy on the
    # critical path (2.1-2.4 us a call).
    operands = [*_row_operands([*mixes, *lses]), *last, queries, *norm_weights]
    elements = rows * hidden
    outs = pl.pallas_call(
        functools.partial(
            _prefixed_kernel,
            num_last=len(last),
            num_queries=num_queries,
            num_outputs=num_outputs,
            last_inv_rms=last_inv_rms,
            eps=eps,
        ),
        out_shape=[jax.ShapeDtypeStruct((rows, hidden), last[0].dtype)] * num_outputs
        + [jax.ShapeDtypeStruct((rows, INV_RMS_LANES), jnp.float32)] * last_inv_rms,
        grid=(rows // tile,),
        in_specs=[row_tile] * num_queries
        + [rms_tile] * num_queries
        + [row_tile] * len(last)
        + [pl.BlockSpec(queries.shape, lambda i: (0, 0))]
        + [pl.BlockSpec((hidden,), lambda i: (0,))] * num_outputs,
        out_specs=[row_tile] * num_outputs + [rms_tile] * last_inv_rms,
        scratch_shapes=[
            pltpu.VMEM((_GROUP_ROWS, hidden), jnp.float32),
            pltpu.VMEM((_GROUP_ROWS, hidden), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=vmem
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * elements * (2 * num_queries + 1 + 3 * num_queries),
            transcendentals=rows * (1 + 3 * num_queries),
            bytes_accessed=4 * elements * num_queries
            + 2 * elements * (len(last) + num_outputs),
        ),
        interpret=interpret,
    )(*operands)
    return list(outs[:num_outputs]), list(outs[num_outputs:])
