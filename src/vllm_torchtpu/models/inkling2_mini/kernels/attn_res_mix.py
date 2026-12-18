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
"""One layer input of Inkling2 in one kernel: the block attention residual
mix, the loop message gates and the RMSNorms.

Per token (fp32 throughout, as ``ops/attn_res.py`` and ``model.py``):

    x_q  = sum_s softmax_s(q . rms(src_s) / sqrt(H)) * rms(src_s)
    m_o  = the same mix of the message sources with message query o
    x_o  = (1 - f) * x_q + g * m_o,  [f, g] = tanh(bf16(bf16(rms(x_q)) Dx^T
                                         + bf16(rms(m_o)) Dm^T) FG^T)
    out_o = bf16(rms(x_o) * w_o)

with the gate only when message sources are given. Tokens are tiled by
rows; every intermediate stays in VMEM, so HBM sees only the bf16 sources
and outputs. Tiles past the step's real tokens read nothing and write
zeros.

The last source can be the residual stream's next state, given as its
pending terms (``h + a + out``): summed in fp32, rounded as the stream is,
and returned, so the kernel stands in for the residual add.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Token rows per grid step; a multiple of the bf16 sublane tile (16).
_BLOCK_TOKENS = 256
# Rows per step of the per-token (VPU) loops inside a tile.
_ROW_CHUNK = 16
# Output columns per step of the gate's up projection.
_GATE_COLUMNS = 256
_NT = (((1,), (1,)), ((), ()))


class MessageGates(NamedTuple):
    """The message sources and gate weights of a core layer's pass >= 1.

    ``queries[query_offset + o]`` mixes the message gating output ``o``,
    with ``down[o]`` ``[R, 2H]`` and ``forget_gain[o]`` ``[2H, R']``, of
    which the first ``R`` columns are read (``R' >= R``: a lane-padded
    forget_gain keeps its row-major layout in HBM, so XLA does not relayout
    it per call).
    """

    blocks: Sequence[jax.Array]
    last: jax.Array
    queries: jax.Array
    query_offset: int
    down: Sequence[jax.Array]
    forget_gain: Sequence[jax.Array]


def supports(hidden: int) -> bool:
    """Whether the kernel takes this hidden size (whole lane tiles)."""
    return hidden % 128 == 0


def row_parts_fit(num_tokens: int, num_parts: int) -> bool:
    """Whether ``row_part`` of ``attn_res_mix`` takes ``num_parts`` parts of
    ``num_tokens``: equal parts that start on a token tile."""
    rows = num_tokens // num_parts
    return rows * num_parts == num_tokens and rows % min(_BLOCK_TOKENS, rows) == 0


def _row_chunk(block_tokens: int) -> int:
    # A decode-sized tile runs as one chunk (one loop step, no loop overhead).
    if block_tokens <= 2 * _ROW_CHUNK:
        return block_tokens
    for rows in (_ROW_CHUNK, 8):
        if block_tokens % rows == 0:
            return rows
    return block_tokens


def _kernel(
    total_ref,
    *refs,
    num_blocks: int,
    num_partial: int,
    pending: bool,
    num_queries: int,
    num_outputs: int,
    num_msg_blocks: int | None,
    msg_query_offset: int,
    eps: float,
):
    refs = list(refs)

    def take(n):
        out = refs[:n]
        del refs[:n]
        return out

    block_refs = take(num_blocks)
    partial_refs = take(num_partial)
    (query_ref,) = take(1)
    norm_refs = take(num_outputs)
    gated = num_msg_blocks is not None
    if gated:
        msg_refs = take(num_msg_blocks + 1)
        (msg_query_ref,) = take(1)
        down_refs = take(num_outputs)
        fg_refs = take(num_outputs)
    out_refs = take(num_outputs)
    last_out = take(1)[0] if pending else None
    if gated:
        x_scr = take(num_queries)
        xn_scr = take(num_queries)
        m_scr = take(num_outputs)
        mn_scr = take(num_outputs)
        (y_scr,) = take(1)
    assert not refs

    block_tokens, hidden = out_refs[0].shape
    stream_dtype = partial_refs[0].dtype
    rows = _row_chunk(block_tokens)
    tile_start = pl.program_id(0) * block_tokens
    total = total_ref[0]

    def mix_of(o):
        return o if num_queries > 1 else 0

    def inv_rms(v):
        return jax.lax.rsqrt(jnp.sum(v * v, axis=-1, keepdims=True) / hidden + eps)

    def mix(loaders, q_ref, q_rows):
        """``attn_res.block_attn_res`` of the sources ``loaders`` load, for the
        query rows ``q_rows`` of ``q_ref``."""
        queries = [q_ref[q : q + 1, :] for q in q_rows]
        invs, logits = [], []
        for load in loaders:
            v = load()
            inv = inv_rms(v)
            invs.append(inv)
            logits.append(
                [
                    jnp.sum(v * q, axis=-1, keepdims=True) * (inv * hidden**-0.5)
                    for q in queries
                ]
            )
        outs = []
        for j in range(len(q_rows)):
            col = [logits[s][j] for s in range(len(loaders))]
            top = functools.reduce(jnp.maximum, col)
            exps = [jnp.exp(c - top) for c in col]
            denom = functools.reduce(jnp.add, exps)
            weights = [e / denom * inv for e, inv in zip(exps, invs)]
            out = weights[0] * loaders[0]()
            for w, load in zip(weights[1:], loaders[1:]):
                out = out + w * load()
            outs.append(out)
        return outs

    def source_loaders(row_slice):
        loaders = [
            (lambda r=r: r[row_slice, :].astype(jnp.float32)) for r in block_refs
        ]

        def last():
            v = partial_refs[0][row_slice, :].astype(jnp.float32)
            for r in partial_refs[1:]:
                v = v + r[row_slice, :].astype(jnp.float32)
            return v

        if last_out is None:
            return loaders + [last]
        # reduce_precision, not a cast pair: Mosaic (and XLA's excess
        # precision) fold an fp32 -> bf16 -> fp32 round trip away.
        rounded = jax.lax.reduce_precision(
            last(),
            exponent_bits=jnp.finfo(stream_dtype).nexp,
            mantissa_bits=jnp.finfo(stream_dtype).nmant,
        )
        last_out[row_slice, :] = rounded.astype(last_out.dtype)
        return loaders + [lambda: rounded]

    def norm_store(o, row_slice, v, inv, row0, nrows):
        token = row0 + jax.lax.broadcasted_iota(jnp.int32, (nrows, 1), 0)
        w = norm_refs[o][...].astype(jnp.float32).reshape(1, hidden)
        out_refs[o][row_slice, :] = jnp.where(token < total, v * inv * w, 0.0).astype(
            out_refs[o].dtype
        )

    def gate_rows(part, part_rows):
        """The message gates and output norms of rows ``part`` of the tile,
        ``part_rows`` each."""
        rs = pl.ds(part * part_rows, part_rows)
        columns = _GATE_COLUMNS if hidden % _GATE_COLUMNS == 0 else hidden
        for o in range(num_outputs):
            q = mix_of(o)
            down = down_refs[o]
            g = jax.lax.dot_general(
                xn_scr[q][rs, :],
                down[:, :hidden],
                _NT,
                preferred_element_type=jnp.float32,
            ) + jax.lax.dot_general(
                mn_scr[o][rs, :],
                down[:, hidden:],
                _NT,
                preferred_element_type=jnp.float32,
            )
            g = g.astype(down.dtype)
            rank = g.shape[1]
            fg = fg_refs[o]
            sumsq = jnp.zeros((part_rows, 1), jnp.float32)
            for c in range(hidden // columns):
                cols = pl.ds(c * columns, columns)
                forget, gain = (
                    jnp.tanh(
                        jax.lax.dot_general(
                            g,
                            fg[pl.ds(offset + c * columns, columns), pl.ds(0, rank)],
                            _NT,
                            preferred_element_type=jnp.float32,
                        )
                    )
                    for offset in (0, hidden)
                )
                y = (1 - forget) * x_scr[q][rs, cols] + gain * m_scr[o][rs, cols]
                y_scr[rs, cols] = y
                sumsq = sumsq + jnp.sum(y * y, axis=-1, keepdims=True)
            inv = jax.lax.rsqrt(sumsq / hidden + eps)

            token = (
                tile_start
                + part * part_rows
                + jax.lax.broadcasted_iota(jnp.int32, (part_rows, 1), 0)
            )
            w = norm_refs[o][...].astype(jnp.float32).reshape(1, hidden)
            for c in range(hidden // columns):
                cols = pl.ds(c * columns, columns)
                w_cols = w[:, c * columns : (c + 1) * columns]
                out_refs[o][rs, cols] = jnp.where(
                    token < total, y_scr[rs, cols] * inv * w_cols, 0.0
                ).astype(out_refs[o].dtype)

    @pl.when(tile_start >= total)
    def _():
        for r in [*out_refs, last_out]:
            if r is not None:
                r[...] = jnp.zeros(r.shape, r.dtype)

    @pl.when(tile_start < total)
    def _():
        def row_body(c, carry):
            r0 = pl.multiple_of(c * rows, rows)
            row_slice = pl.ds(r0, rows)
            xs = mix(source_loaders(row_slice), query_ref, range(num_queries))
            if not gated:
                for o in range(num_outputs):
                    x = xs[mix_of(o)]
                    norm_store(o, row_slice, x, inv_rms(x), tile_start + r0, rows)
                return carry
            for q, x in enumerate(xs):
                x_scr[q][row_slice, :] = x
                xn_scr[q][row_slice, :] = (x * inv_rms(x)).astype(xn_scr[q].dtype)
            msg_loaders = [
                (lambda r=r: r[row_slice, :].astype(jnp.float32)) for r in msg_refs
            ]
            ms = mix(
                msg_loaders,
                msg_query_ref,
                range(msg_query_offset, msg_query_offset + num_outputs),
            )
            for o, m in enumerate(ms):
                m_scr[o][row_slice, :] = m
                mn_scr[o][row_slice, :] = (m * inv_rms(m)).astype(mn_scr[o].dtype)
            return carry

        num_chunks = block_tokens // rows
        if not gated:
            # Unrolled: the scheduler overlaps one chunk's reductions with the next.
            jax.lax.fori_loop(0, num_chunks, row_body, 0, unroll=True)
            return
        for c in range(num_chunks):
            row_body(c, 0)
        # With one query, the gates run per row half: the first half's gates
        # (MXU, EUP) depend only on its own mixes, so the scheduler overlaps
        # them with the second half's mixes (VALU); three mixes per row leave
        # the gates nothing to hide behind.
        if num_queries > 1 or num_chunks % 2 or block_tokens <= 2 * _ROW_CHUNK:
            gate_rows(0, block_tokens)
        else:
            gate_rows(0, block_tokens // 2)
            gate_rows(1, block_tokens // 2)


def _vmem_limit(
    block_tokens: int,
    hidden: int,
    num_sources: int,
    num_queries: int,
    num_outputs: int,
    gates: MessageGates | None,
    pending: bool,
) -> int:
    """Scoped VMEM of one call: double-buffered bf16 token tiles in and out,
    the gate scratch and weights, and room for Mosaic's temporaries."""
    tile = block_tokens * hidden * 2
    total = 2 * tile * (num_sources + num_outputs + pending)
    if gates is not None:
        total += 2 * tile * (len(gates.blocks) + 1)
        # fp32 x (per mix), m (per output) and y; bf16 rms(x) and rms(m).
        total += tile * (3 * num_queries + 3 * num_outputs + 2)
        weights = sum(d.size * d.dtype.itemsize for d in gates.down)
        # forget_gain [2H, R < 128] pads its lanes to 128.
        weights += sum(
            fg.shape[0] * 128 * fg.dtype.itemsize for fg in gates.forget_gain
        )
        total += weights
    return total + (8 << 20)


def attn_res_mix(
    blocks: Sequence[jax.Array],
    partial: Sequence[jax.Array],
    queries: jax.Array,
    norm_weights: Sequence[jax.Array],
    total: jax.Array,
    *,
    eps: float,
    gates: MessageGates | None = None,
    pending: bool = False,
    block_tokens: int = _BLOCK_TOKENS,
    row_part: tuple[int, int] = (0, 1),
    interpret: bool = False,
) -> list[jax.Array]:
    """The normed (and gated) layer inputs, one bf16 ``[T, H]`` per norm weight,
    then, with ``pending``, the last source.

    Args:
      blocks: the block states, each ``[T, H]``.
      partial: one to three ``[T, H]`` summed in fp32, in order, into the last
        source; with ``row_part``, a term may instead hold only the part's
        ``T / n`` rows.
      queries: fp32 ``[num_queries, H]``; output ``o`` normalizes mix ``o``
        (or mix 0 when there is one query).
      norm_weights: the ``[H]`` RMSNorm weight of each output.
      total: int32 count of real tokens; later rows of every output are 0.
      gates: the message gates of a core layer's pass >= 1, or None.
      pending: ``partial`` is the residual stream's pending terms: their sum
        is rounded to ``partial``'s dtype, as the stream is, before it is
        mixed, and returned (rows of tiles with no real token are 0).
      block_tokens: token rows per grid step (at most the token count).
      row_part: ``(p, n)``: only the rows of part ``p`` of ``n`` equal row
        parts of the step, read from the full sources: outputs are
        ``[T / n, H]``.
    """
    sources = [*blocks, *partial]
    step_tokens = max(s.shape[0] for s in sources)
    hidden = partial[0].shape[1]
    part, num_parts = row_part
    num_tokens = step_tokens // num_parts
    if num_tokens * num_parts != step_tokens or not 0 <= part < num_parts:
        raise ValueError(f"Row part {row_part} of {step_tokens} tokens.")
    if any(t.shape[0] not in (step_tokens, num_tokens) for t in partial) or any(
        b.shape[0] != step_tokens for b in blocks
    ):
        raise ValueError(f"Source rows do not match row part {row_part}.")
    num_queries = queries.shape[0]
    num_outputs = len(norm_weights)
    if num_queries not in (1, num_outputs):
        raise ValueError(f"{num_queries} queries for {num_outputs} outputs.")
    if not 1 <= len(partial) <= 3:
        raise ValueError(f"{len(partial)} partial terms.")
    out_dtype = partial[0].dtype
    # A last tile past the tokens computes padding rows, whose writes are dropped.
    block_tokens = min(block_tokens, num_tokens)
    grid = (pl.cdiv(num_tokens, block_tokens),)
    first_row = part * num_tokens
    if first_row % block_tokens:
        raise ValueError(f"Row part {row_part} does not start on a tile.")
    first_tile = first_row // block_tokens

    def part_tile(i, total_ref):
        # Tiles past the part's real tokens re-read its last real tile: no DMA.
        last = jnp.maximum(total_ref[0] - 1, 0) // block_tokens
        return jnp.minimum(i, last)

    def token_map(i, total_ref):
        return (first_tile + part_tile(i, total_ref), 0)

    def part_token_map(i, total_ref):
        return (part_tile(i, total_ref), 0)

    def whole(shape, buffers=2):
        return pl.BlockSpec(
            shape,
            lambda i, total_ref: (0,) * len(shape),
            pipeline_mode=pl.Buffered(buffers),
        )

    tokens = pl.BlockSpec((block_tokens, hidden), token_map)
    part_tokens = pl.BlockSpec((block_tokens, hidden), part_token_map)
    inputs = [*sources, queries, *norm_weights]
    in_specs = [tokens if s.shape[0] == step_tokens else part_tokens for s in sources]
    in_specs += [whole(queries.shape)]
    in_specs += [whole((hidden,))] * num_outputs
    scratch = []
    num_msg_blocks = None
    if gates is not None:
        if len(gates.down) != num_outputs or len(gates.forget_gain) != num_outputs:
            raise ValueError("One gate per output.")
        num_msg_blocks = len(gates.blocks)
        inputs += [*gates.blocks, gates.last, gates.queries, *gates.down]
        inputs += list(gates.forget_gain)
        in_specs += [tokens] * (num_msg_blocks + 1) + [whole(gates.queries.shape)]
        # The weights' blocks never change: one buffer each.
        in_specs += [whole(d.shape, buffers=1) for d in gates.down]
        in_specs += [whole(fg.shape, buffers=1) for fg in gates.forget_gain]
        gate_dtype = gates.down[0].dtype
        f32 = pltpu.VMEM((block_tokens, hidden), jnp.float32)
        low = pltpu.VMEM((block_tokens, hidden), gate_dtype)
        scratch = (
            [f32] * num_queries
            + [low] * num_queries
            + [f32] * num_outputs
            + [low] * num_outputs
            + [f32]
        )
    # The kernel counts rows from the part's first row.
    part_total = jnp.clip(
        jnp.reshape(total, (1,)).astype(jnp.int32) - first_row, 0, num_tokens
    )
    num_returned = num_outputs + pending
    kernel = functools.partial(
        _kernel,
        num_blocks=len(blocks),
        num_partial=len(partial),
        pending=pending,
        num_queries=num_queries,
        num_outputs=num_outputs,
        num_msg_blocks=num_msg_blocks,
        msg_query_offset=0 if gates is None else gates.query_offset,
        eps=eps,
    )
    outs = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=grid,
            in_specs=in_specs,
            out_specs=[pl.BlockSpec((block_tokens, hidden), lambda i, t: (i, 0))]
            * num_returned,
            scratch_shapes=scratch,
        ),
        out_shape=[jax.ShapeDtypeStruct((num_tokens, hidden), out_dtype)]
        * num_returned,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_vmem_limit(
                block_tokens,
                hidden,
                len(sources),
                num_queries,
                num_outputs,
                gates,
                pending,
            ),
        ),
        interpret=interpret,
    )(part_total, *inputs)
    return list(outs)
