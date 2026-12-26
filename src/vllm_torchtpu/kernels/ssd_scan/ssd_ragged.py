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
"""Fused Pallas TPU kernel for the Mamba-2 chunked SSD scan of a ragged batch.

One call runs the whole chunked SSD (intra-chunk output, chunk states,
inter-chunk recurrence, state-to-output, the ``D`` skip) for every sequence of
a ragged token batch. The token rows are cut into fixed chunks of
``chunk_size`` consecutive rows, without padding sequences to chunk multiples: a
chunk may hold the tail of one sequence, several whole short sequences (decode
rows) and the head of the next. Within a chunk each row only sees earlier rows
of its own sequence (a segment mask), every segment starts from its sequence's
incoming state (the carry from the previous chunk, the cached initial state,
or zero) and the segment that ends a sequence writes its final state.

The kernel reads the conv output rows ``x | B | C`` and ``dt`` token-major and
writes ``y`` token-major, so no pack/unpack or relayout runs around it. The
chunk states and the carry stay in VMEM; initial states are DMA'd from the
state cache through a ring of buffers in sequence order and final states are
DMA'd out through another ring. A grid step runs several chunks: first the
work of each that does not depend on the carry, then their segments in order.

Every MXU contraction pairs an operand exactly representable in bfloat16 (bf16
activations, 0/1 masks) with a float32 one split into bfloat16 parts: three
parts, exact products, for everything that reaches the carried state; two parts
(16 mantissa bits) for terms that only reach the bf16 output ``y``. Where the
parts fit, they are stacked along the contraction so one MXU pass sums them.
The state is carried transposed, ``(N, H * P)`` per group, as the state cache
stores it, so neither the per-chunk contractions nor the state copies need
transposes.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ssd_scan.mamba2_conv import (
    CONV_LANES as _CONV_LANES,
)
from vllm_torchtpu.kernels.ssd_scan.mamba2_conv import (
    ConvBlockRefs,
    RaggedConvInput,
    conv_block,
    conv_block_scalars,
    conv_scratch_shapes,
    conv_vmem_bytes,
    ragged_conv1d_supported,
)

# Rows per grid step (whole chunks), at most: the carry-free work of the
# step's chunks overlaps. Short batches take one step of whole chunks.
_BLOCK_ROWS = 1024
# Fewest rows per grid step over a longer batch: the transposed dt block puts
# tokens along lanes.
_MIN_BLOCK_ROWS = 128
# Rows per SSD chunk the model layers use: larger chunks carry the state
# between fewer chunks, at a quadratic cost within each.
RAGGED_SSD_CHUNK_SIZE = 256
# Initial-state buffers read ahead, and final-state buffers being written.
_IN_RING = 4
# Rows of the window a short segment runs on (the bf16 sublane tile).
_SHORT = 16
_OUT_RING = 4

_NN = (((1,), (0,)), ((), ()))  # a @ b
_NT = (((1,), (1,)), ((), ()))  # a @ b.T


def _split(x: jax.Array, parts: int) -> list[jax.Array]:
    """``parts`` bfloat16 arrays summing to float32 ``x`` (exactly for 3)."""
    out = []
    r = x
    for k in range(parts):
        part = r.astype(jnp.bfloat16)
        out.append(part)
        if k + 1 < parts:
            r = r - part.astype(jnp.float32)
    return out


def _dot(a: jax.Array, b: jax.Array, dims, *, split: str, parts: int = 3) -> jax.Array:
    """``dot_general(a, b)`` in bf16 MXU passes, float32 accumulation.

    The operand named by ``split`` ("lhs" or "rhs") is float32 and is split
    into ``parts`` bfloat16 parts; the other must be exactly representable in
    bfloat16 (bf16 activations, 0/1 masks). Three parts keep every product
    exact; two keep 16 mantissa bits of the split operand.
    """
    f32_op, other = (a, b) if split == "lhs" else (b, a)
    other = other.astype(jnp.bfloat16)
    out = None
    for part in _split(f32_op.astype(jnp.float32), parts):
        lhs, rhs = (part, other) if split == "lhs" else (other, part)
        p = jax.lax.dot_general(lhs, rhs, dims, preferred_element_type=jnp.float32)
        out = p if out is None else out + p
    return out


def _dot_stacked(
    a: jax.Array, b: jax.Array, dims, *, split: str, parts: int = 3
) -> jax.Array:
    """``_dot`` with the parts stacked along the contraction, so the MXU sums
    them within its passes (one pass while the stacked contraction fits)."""
    f32_op, other = (a, b) if split == "lhs" else (b, a)
    other = other.astype(jnp.bfloat16)
    split_parts = _split(f32_op.astype(jnp.float32), parts)
    (lhs_axis,), (rhs_axis,) = dims[0]
    if split == "lhs":
        lhs = jnp.concatenate(split_parts, axis=lhs_axis)
        rhs = jnp.concatenate([other] * parts, axis=rhs_axis)
    else:
        lhs = jnp.concatenate([other] * parts, axis=lhs_axis)
        rhs = jnp.concatenate(split_parts, axis=rhs_axis)
    return jax.lax.dot_general(lhs, rhs, dims, preferred_element_type=jnp.float32)


def _lane_group_parts(x: jax.Array) -> jax.Array:
    """bfloat16 parts of float32 ``x`` whose value repeats in 3 lane groups:
    group ``g`` holds part ``g`` of ``_split(x, 3)``, so one contraction
    against a 0/1 matrix stacked 3 times sums the parts, exactly."""
    group = jax.lax.broadcasted_iota(jnp.int32, x.shape, x.ndim - 1) // (
        x.shape[-1] // 3
    )
    hi, mid, lo = (p.astype(jnp.float32) for p in _split(x, 3))
    return jnp.where(group == 0, hi, jnp.where(group == 1, mid, lo)).astype(
        jnp.bfloat16
    )


def _ragged_ssd_kernel(
    # Scalar prefetch (SMEM, int32).
    seq_start_ref,  # [S + 1] clipped query start locations
    seq_dma_ref,  # [S] read-ahead rank of the initial state, -1: none
    seq_out_ref,  # [S] final-state row, -1: none
    chunk_lo_ref,  # [n_chunks] first sequence that may touch the chunk
    chunk_hi_ref,  # [n_chunks] one past the last one
    dma_slot_ref,  # [S + 1] cache slot per read-ahead rank; last: rank count
    # Inputs.
    xbc_ref,  # VMEM bf16[block_rows, H * P + 2 * G * N]: x | B | C
    dt_ref,  # VMEM f32[H, block_rows]: dt, transposed
    a_col_ref,  # VMEM f32[H, 1]: A
    a_row_ref,  # VMEM f32[1, 3H]: A, 3 times
    d_ref,  # VMEM f32[1, H * P]: D, repeated over P
    expand_ref,  # VMEM bf16[3H, H * P]: 1 where lane // P == row % H
    cache_ref,  # HBM f32[num_slots, N, H * P]
    # Outputs.
    y_ref,  # VMEM [block_rows, H * P], or [H * P, block_rows] when y_transposed
    final_ref,  # HBM f32[k_cap, N, H * P]
    # Scratch, per chunk of the step where indexed by chunk.
    carry_ref,  # VMEM f32[G, N, H * P / G]: the state, transposed per group
    acc_ref,  # VMEM f32[chunks, chunk, H * P]: y before the D skip
    xdt_ref,  # VMEM bf16[chunks, chunk, H * P]: dt * x
    ecs_ref,  # VMEM f32[chunks, chunk, H * P]: exp(cs), per head
    cs_ref,  # VMEM f32[chunks, chunk, 3H]: segment-local cumsum of dt * A, 3 times
    to_end_ref,  # VMEM f32[chunks, chunk, 3H]: its sum over the segment's later rows
    bt_ref,  # VMEM bf16[chunks, G, N, chunk]: B transposed
    in_buf,  # VMEM f32[_IN_RING, N, H * P]
    in_sem,  # DMA[_IN_RING]
    out_buf,  # VMEM f32[_OUT_RING, N, H * P]
    out_sem,  # DMA[_OUT_RING]
    count_ref,  # SMEM i32[1]: final states issued
    *,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_seqs: int,
    chunk: int,
    y_transposed: bool,
):
    blk = pl.program_id(0)
    block_rows = xbc_ref.shape[0]
    chunks = block_rows // chunk
    hp = n_heads * head_dim
    gp = hp // n_groups  # lanes per group
    kh = 128 // head_dim  # heads per 128-lane tile
    num_dma = dma_slot_ref[num_seqs]

    def in_copy(rank):
        r = rank % _IN_RING
        return pltpu.make_async_copy(
            cache_ref.at[dma_slot_ref[rank]], in_buf.at[r], in_sem.at[r]
        )

    def out_copy(o, row):
        return pltpu.make_async_copy(out_buf.at[o], final_ref.at[row], out_sem.at[o])

    def start_read(rank):
        @pl.when(rank < num_dma)
        def _():
            in_copy(rank).start()

    def wait_write(o):
        @pl.when(o < count_ref[0])
        def _():
            out_copy(o, 0).wait()

    @pl.when(blk == 0)
    def _():
        count_ref[0] = 0
        for r in range(_IN_RING):
            start_read(r)

    expand = expand_ref[...]  # bf16 0/1
    iota_r = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 0)
    iota_c = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 1)
    lane_head = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1) // head_dim

    def expand_heads(v3):  # f32[rows, 3H] (3 copies) -> f32[rows, H * P], exact
        return jax.lax.dot_general(
            _lane_group_parts(v3), expand, _NN, preferred_element_type=jnp.float32
        )

    def tile_lanes(m, k):  # bf16 0/1 [C, C] -> [C, k * C], m repeated along lanes
        if chunk % 128 == 0:
            return jnp.concatenate([m] * k, axis=1)
        eye_k = (
            jax.lax.broadcasted_iota(jnp.int32, (chunk, k * chunk), 1) % chunk
            == jax.lax.broadcasted_iota(jnp.int32, (chunk, k * chunk), 0)
        ).astype(jnp.bfloat16)
        return jax.lax.dot_general(
            m, eye_k, _NN, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    def b_of(xbc, g):
        return xbc[:, hp + g * d_state : hp + (g + 1) * d_state]

    def c_of(xbc, g):
        return xbc[:, hp + (n_groups + g) * d_state : hp + (n_groups + g + 1) * d_state]

    # Per row: dt 3 times and the id of its sequence (-1 past the last one),
    # tokens along lanes, then transposed so tokens run along sublanes.
    # Only sequences [lo, hi) meet the step's rows; every earlier one has ended.
    row_g = blk * block_rows + jax.lax.broadcasted_iota(jnp.int32, (8, block_rows), 1)
    lo = chunk_lo_ref[blk * chunks]
    hi = chunk_hi_ref[blk * chunks + chunks - 1]
    seq_id = jax.lax.fori_loop(
        lo + 1,
        hi + 1,
        lambda i, ids: ids + (row_g >= seq_start_ref[i]).astype(jnp.int32),
        jnp.full((8, block_rows), lo, jnp.int32),
    )
    seq_id = jnp.where(row_g < seq_start_ref[num_seqs], seq_id, -1)
    dt_t = dt_ref[...]
    rows_t = jnp.concatenate(
        [dt_t, dt_t, dt_t, seq_id.astype(jnp.float32)], axis=0
    )  # [3H + 8, block_rows]
    rows_c = rows_t.T  # [block_rows, 3H + 8]

    def chunk_rows(j):
        """The chunk's xbc, dt (both orientations) and sequence ids.

        Rows past the last sequence (id -1) hold whatever the runner padded
        with; they are zeroed so the masked contractions never multiply them in.
        """
        lanes = slice(j * chunk, (j + 1) * chunk)
        sid = 3 * n_heads
        seq_row = rows_t[sid : sid + 1, lanes]  # [1, C]
        seq_col = rows_c[lanes, sid : sid + 1]  # [C, 1]
        xbc = jnp.where(seq_col >= 0, xbc_ref[lanes, :], 0)
        dt_t = jnp.where(seq_row >= 0, rows_t[:n_heads, lanes], 0.0)  # [H, C]
        dt_c = jnp.where(seq_col >= 0, rows_c[lanes, :sid], 0.0)  # [C, 3H]
        return xbc, dt_t, dt_c, seq_row, seq_col

    def chunk_local(j):
        """Everything of chunk ``j`` that does not depend on the carry."""
        xbc, dt_t, dt_c, seq_row, seq_col = chunk_rows(j)
        mask = (iota_c <= iota_r) & (seq_col == seq_row) & (seq_row >= 0)
        maskf = mask.astype(jnp.bfloat16)
        # Segment-local inclusive cumsum of the log decay (3 copies along lanes,
        # for the expansions): its parts stack along the contraction against
        # the mask repeated 3 times.
        p3_parts = jnp.concatenate(_split(dt_c * a_row_ref[...], 3), axis=0)
        cs = jax.lax.dot_general(
            tile_lanes(maskf, 3),
            p3_parts,
            _NN,
            preferred_element_type=jnp.float32,
        )  # [C, 3H]
        cs_ref[j] = cs
        # Each row's decay to its segment's last row in the chunk, summed over
        # the later rows: its error scales with that sum, not with the cumsum.
        later = (iota_c > iota_r) & (seq_col == seq_row) & (seq_row >= 0)
        to_end_ref[j] = jax.lax.dot_general(
            tile_lanes(later.astype(jnp.bfloat16), 3),
            p3_parts,
            _NN,
            preferred_element_type=jnp.float32,
        )  # [C, 3H]
        xdt = (xbc[:, :hp].astype(jnp.float32) * expand_heads(dt_c)).astype(
            jnp.bfloat16
        )
        xdt_ref[j] = xdt
        ecs_ref[j] = jnp.exp(expand_heads(cs))
        for g in range(n_groups):
            bt_ref[j, g] = b_of(xbc, g).T  # [N, C]

        # Intra-chunk output y[q] = sum_s (C_q . B_s) exp(cs_q - cs_s) x_s,
        # one head at a time, per block of target rows over the source rows up
        # to the block's end (the rest is above the diagonal). Decays as powers
        # of two: exp(x) is exp2(x * log2(e)), scaled once per row and head
        # instead of once per decay entry.
        cs2 = cs[:, :n_heads] * jnp.float32(1.4426950408889634)  # [C, H]
        cs2_t = cs2.T  # [H, C], the same values
        cbs = [
            jax.lax.dot_general(
                c_of(xbc, g), b_of(xbc, g), _NT, preferred_element_type=jnp.float32
            )
            for g in range(n_groups)
        ]
        qb = min(chunk, 128)
        for q0 in range(0, chunk, qb):
            rq = slice(q0, q0 + qb)
            ke = q0 + qb
            for t in range(hp // 128):
                x_tile = xdt[:ke, t * 128 : (t + 1) * 128]
                y_tile = None
                for k in range(kh):
                    h = t * kh + k
                    decay = jnp.where(
                        mask[rq, :ke],
                        jnp.exp2(cs2[rq, h : h + 1] - cs2_t[h : h + 1, :ke]),
                        0.0,
                    )
                    z = _dot(
                        cbs[h * n_groups // n_heads][rq, :ke] * decay,
                        x_tile,
                        _NN,
                        split="lhs",
                        parts=2,
                    )
                    y_tile = (
                        z if y_tile is None else jnp.where(lane_head == k, z, y_tile)
                    )
                acc_ref[j, rq, t * 128 : (t + 1) * 128] = y_tile

    def chunk_carry(j):
        """Chunk ``j``'s segments: state-to-output, states and the carry."""
        chunk_id = blk * chunks + j
        base = chunk_id * chunk
        xbc = chunk_rows(j)[0]

        def seg_step(i, _):
            start = seq_start_ref[i]
            end = seq_start_ref[i + 1]
            b = jnp.clip(start - base, 0, chunk)
            e = jnp.clip(end - base, 0, chunk)

            @pl.when(e > b)
            def _():
                first = start >= base
                last_chunk = end <= base + chunk
                rank = seq_dma_ref[i]

                @pl.when(first & (rank >= 0))
                def _():
                    in_copy(rank).wait()
                    s0 = in_buf[rank % _IN_RING]  # [N, H * P]
                    for g in range(n_groups):
                        carry_ref[g] = s0[:, g * gp : (g + 1) * gp]
                    start_read(rank + _IN_RING)

                @pl.when(first & (rank < 0))
                def _():
                    carry_ref[...] = jnp.zeros_like(carry_ref)

                out_row = seq_out_ref[i]

                def finish(s_new):
                    @pl.when(jnp.logical_not(last_chunk))
                    def _():
                        for g in range(n_groups):
                            carry_ref[g] = s_new[g]

                    @pl.when(last_chunk & (out_row >= 0))
                    def _():
                        n = count_ref[0]
                        o = n % _OUT_RING

                        @pl.when(n >= _OUT_RING)
                        def _():
                            out_copy(o, 0).wait()

                        for g in range(n_groups):
                            out_buf[o, :, g * gp : (g + 1) * gp] = s_new[g]
                        out_copy(o, out_row).start()
                        count_ref[0] = n + 1

                def segment(r0, rows):
                    """The segment's work on chunk rows [r0, r0 + rows), which
                    hold all of its rows: output from the incoming state, the
                    state at its last row."""
                    row = r0 + jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
                    in_seg = (row >= b) & (row < e)
                    cs_w = cs_ref[j, pl.ds(r0, rows)]  # [rows, 3H]
                    # The decay over the whole segment, for the incoming state
                    # (one cumsum value: no difference to lose precision in).
                    cs_last = jnp.sum(
                        jnp.where(row == e - 1, cs_w, 0.0), axis=0, keepdims=True
                    )  # [1, 3H]
                    # Each row's decay to the segment's last row, per head.
                    w = jnp.where(in_seg, jnp.exp(to_end_ref[j, pl.ds(r0, rows)]), 0.0)
                    x_w = xdt_ref[j, pl.ds(r0, rows)].astype(
                        jnp.float32
                    ) * expand_heads(w)
                    dec = expand_heads(
                        jnp.exp(jnp.broadcast_to(cs_last, (8, 3 * n_heads)))
                    )[:1]
                    xbc_w = xbc_ref[pl.ds(j * chunk + r0, rows), :]
                    y_off = []
                    s_new = []
                    for g in range(n_groups):
                        lanes = slice(g * gp, (g + 1) * gp)
                        s_in = carry_ref[g]  # [N, gp]
                        # Off-diagonal output from the incoming state; y only.
                        y_off.append(
                            _dot_stacked(
                                c_of(xbc_w, g), s_in, _NN, split="rhs", parts=2
                            )
                        )
                        if rows == chunk:
                            b_t = bt_ref[j, g]  # [N, C]
                        else:
                            b_t = jnp.where(in_seg, b_of(xbc_w, g), 0).T
                        s_new.append(
                            # [b_t] * 3 needs lane-aligned rows to stack.
                            (_dot_stacked if rows % 128 == 0 else _dot)(
                                b_t, x_w[:, lanes], _NN, split="rhs"
                            )
                            + s_in * dec[:, lanes]
                        )
                    y_off = (
                        y_off[0] if n_groups == 1 else jnp.concatenate(y_off, axis=1)
                    )
                    acc_ref[j, pl.ds(r0, rows)] += jnp.where(
                        in_seg, ecs_ref[j, pl.ds(r0, rows)] * y_off, 0.0
                    )
                    finish(s_new)

                # A segment inside one aligned window of _SHORT rows (decode
                # rows, short tails) runs on that window only.
                short = (b // _SHORT) == ((e - 1) // _SHORT)

                @pl.when(short)
                def _():
                    segment(pl.multiple_of((b // _SHORT) * _SHORT, _SHORT), _SHORT)

                @pl.when(jnp.logical_not(short))
                def _():
                    segment(0, chunk)

            return 0

        jax.lax.fori_loop(chunk_lo_ref[chunk_id], chunk_hi_ref[chunk_id], seg_step, 0)

        y_scan = acc_ref[j].astype(jnp.bfloat16).astype(jnp.float32)
        x_f32 = xbc[:, :hp].astype(jnp.float32)
        y = y_scan + x_f32 * d_ref[...]
        if y_transposed:
            y_ref[:, j * chunk : (j + 1) * chunk] = y.T.astype(y_ref.dtype)
        else:
            y_ref[j * chunk : (j + 1) * chunk, :] = y.astype(y_ref.dtype)

    # The carry-free work of every chunk first, as one block of straight-line
    # code, so the chunks' dependency chains overlap.
    for j in range(chunks):
        chunk_local(j)
    for j in range(chunks):
        chunk_carry(j)

    @pl.when(blk == pl.num_programs(0) - 1)
    def _():
        for o in range(_OUT_RING):
            wait_write(o)


def _ragged_conv_ssd_kernel(
    *refs,
    num_chunks: int,
    history: int,
    silu: bool,
    has_bias: bool,
    **ssd_statics,
):
    """``_ragged_ssd_kernel`` on rows that one step of the ragged conv
    (``conv_block``) writes into VMEM just before. Its operands, after
    ``_ragged_ssd_kernel``'s six scalar-prefetch ones: the conv's slot, flag,
    total and range scalars (``ConvBlockRefs``; its start_ref is the scan's),
    then the conv's ``num_chunks`` input tiles, weight and bias in place of
    ``xbc_ref``; the conv cache (HBM) after ``cache_ref``, and aliased with it
    an output after ``final_ref``; then the conv's scratch and the rows,
    VMEM bf16[block_rows, H * P + 2 * G * N], after the scan's scratch."""
    ssd_scalars, refs = refs[:6], refs[6:]
    (slot_ref, flag_ref, total_ref, range_ref), refs = refs[:4], refs[4:]
    x_refs, refs = refs[:num_chunks], refs[num_chunks:]
    (w_ref, b_ref), refs = refs[:2], refs[2:]
    ssd_inputs, refs = refs[:6], refs[6:]  # dt_ref ... cache_ref
    conv_state_ref, y_ref, final_ref, conv_state_out_ref, *refs = refs
    *ssd_scratch, ext_ref, acc_ref, win_ref, new_ref, sem, rows_ref = refs
    conv = ConvBlockRefs(
        ssd_scalars[0],
        slot_ref,
        flag_ref,
        total_ref,
        range_ref,
        tuple(x_refs),
        w_ref,
        b_ref,
        conv_state_ref,
        conv_state_out_ref,
        ext_ref,
        acc_ref,
        win_ref,
        new_ref,
        sem,
    )

    def write_rows(c, rows):
        rows_ref[:, c * _CONV_LANES : (c + 1) * _CONV_LANES] = rows.astype(
            rows_ref.dtype
        )

    conv_block(
        conv,
        write_rows,
        num_seqs=ssd_statics["num_seqs"],
        history=history,
        silu=silu,
        has_bias=has_bias,
    )
    _ragged_ssd_kernel(
        *ssd_scalars,
        rows_ref,
        *ssd_inputs,
        y_ref,
        final_ref,
        *ssd_scratch,
        **ssd_statics,
    )


def _step_rows(num_tokens: int, chunk_size: int, block_rows: int) -> int:
    """Rows per grid step of ``ragged_ssd_pallas``: short batches take fewer."""
    return min(block_rows, max(1, pl.cdiv(num_tokens, chunk_size)) * chunk_size)


def _conv_runs_in_steps(width: int, step: int, num_tokens: int) -> bool:
    """Whether the conv of ``width`` channels runs in grid steps of ``step``
    rows over ``num_tokens``: whole input tiles, whole steps."""
    return (
        width % _CONV_LANES == 0 and step % _CONV_LANES == 0 and num_tokens % step == 0
    )


def _conv_ssd_vmem_bytes(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    chunk_size: int,
    step: int,
    num_seqs: int,
) -> int:
    """VMEM of a ``ragged_ssd_pallas`` call running the conv, ``step`` rows
    per grid step: the scan's, less its double-buffered row blocks (the conv's
    input tiles replace them), and the conv's. An overcount here is not free:
    on NemotronH (TP8) a 3 MiB larger limit made XLA stop prefetching the
    in_proj weight into VMEM, +4 us per Mamba layer."""
    width = n_heads * head_dim + 2 * n_groups * d_state
    row_blocks = 2 * max(chunk_size, step) * 2 * width
    return (
        ragged_ssd_vmem_bytes(n_heads, head_dim, n_groups, d_state, chunk_size, step)
        - row_blocks
        + conv_vmem_bytes(step, width, num_seqs)
    )


def ragged_conv_ssd_supported(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    chunk_size: int,
    block_rows: int,
    num_tokens: int,
    num_seqs: int,
    vmem_capacity_bytes: int,
) -> bool:
    """Whether ``ragged_ssd_pallas`` with ``chunk_size`` and ``block_rows``
    (``ragged_ssd_block_rows``) can run the conv in its grid steps over a
    bucket of ``num_tokens`` rows and ``num_seqs`` sequences, on a core with
    this VMEM."""
    width = n_heads * head_dim + 2 * n_groups * d_state
    step = _step_rows(num_tokens, chunk_size, block_rows)
    return _conv_runs_in_steps(width, step, num_tokens) and ragged_ssd_fits_vmem(
        _conv_ssd_vmem_bytes(
            n_heads, head_dim, n_groups, d_state, chunk_size, step, num_seqs
        ),
        vmem_capacity_bytes,
    )


def ragged_ssd_supported(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    chunk_size: int,
    dtype: jax.typing.DTypeLike,
    state_dtype: jax.typing.DTypeLike,
) -> bool:
    """Whether ``ragged_ssd_pallas`` takes these per-device shapes and dtypes.

    The activations must be bfloat16 (the MXU passes rely on them being exact
    in bfloat16) and the state cache float32. Callers also check
    ``ragged_ssd_vmem_bytes`` against the core's VMEM.
    """
    hp = n_heads * head_dim
    return (
        jnp.dtype(dtype) == jnp.bfloat16
        and jnp.dtype(state_dtype) == jnp.float32
        and n_heads % n_groups == 0
        and (hp // n_groups) % 128 == 0
        and 128 % head_dim == 0
        and d_state % 128 == 0
        and chunk_size % 64 == 0
        and _BLOCK_ROWS % chunk_size == 0
    )


def ragged_ssd_vmem_bytes(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    chunk_size: int,
    block_rows: int = _BLOCK_ROWS,
) -> int:
    """VMEM one ``ragged_ssd_pallas`` call with ``block_rows`` rows per grid
    step holds: blocks, scratch, temporaries."""
    hp = n_heads * head_dim
    rows = max(chunk_size, block_rows)
    state = hp * d_state * 4
    # Double-buffered blocks: xbc and y (bf16), dt (f32).
    blocks = 2 * rows * (2 * (hp + 2 * n_groups * d_state) + 4 * n_heads + 2 * hp)
    params = 2 * (8 * 128 + 8 * hp + 24 * hp) * 4
    scratch = (1 + _IN_RING + _OUT_RING) * state + rows * (
        hp * (4 + 2 + 4) + 2 * 128 * 4 + n_groups * d_state * 2
    )
    # Live values: the per-row metadata, the incoming and new state with their
    # bf16 parts, chunk-wide float32 temporaries and the (chunk, chunk) masks,
    # decays and their parts.
    temps = (
        2 * rows * 128 * 4
        + 6 * state
        + 8 * chunk_size * hp * 4
        + 12 * chunk_size * chunk_size * 4
    )
    return blocks + params + scratch + temps


# Mosaic's own scratch beside the kernel's buffers.
_VMEM_HEADROOM_BYTES = 4 * 1024 * 1024


def ragged_ssd_fits_vmem(vmem_bytes: int, vmem_capacity_bytes: int) -> bool:
    """Whether a call needing ``vmem_bytes`` fits a core with this VMEM."""
    return vmem_bytes + _VMEM_HEADROOM_BYTES <= vmem_capacity_bytes


def ragged_ssd_block_rows(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    chunk_size: int,
    vmem_capacity_bytes: int,
) -> int | None:
    """Rows per grid step for ``ragged_ssd_pallas`` on a core with this VMEM:
    the most whole chunks, up to ``_BLOCK_ROWS`` and at least
    ``_MIN_BLOCK_ROWS``, that fit; None when none does. ``chunk_size`` must
    pass ``ragged_ssd_supported``."""
    rows = _BLOCK_ROWS
    while rows >= max(chunk_size, _MIN_BLOCK_ROWS):
        need = ragged_ssd_vmem_bytes(
            n_heads, head_dim, n_groups, d_state, chunk_size, rows
        )
        if ragged_ssd_fits_vmem(need, vmem_capacity_bytes):
            return rows
        rows //= 2
    return None


def ragged_ssd_pallas(
    xbc: jax.Array | None,
    dt: jax.Array,
    A: jax.Array,
    D: jax.Array,
    state_cache: jax.Array,
    query_start_loc: jax.Array,
    num_valid_seqs: jax.Array,
    state_slots: jax.Array,
    read_initial_state: jax.Array,
    *,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_out_states: int,
    chunk_size: int = 64,
    block_rows: int = _BLOCK_ROWS,
    y_transposed: bool = False,
    conv: RaggedConvInput | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Chunked Mamba-2 SSD over a ragged batch, ``D`` skip included.

    For each sequence ``s`` with rows ``[q_s, q_{s+1})`` and incoming state
    ``h`` (its cached state when ``read_initial_state[s]``, else zero), runs
      h_t = exp(dt_t A) h_{t-1} + (dt_t x_t)^T B_t,   y_t = h_t C_t + D x_t
    per head, with ``dt_t x_t`` rounded to ``x.dtype`` as the scan input.

    Args:
      xbc: ``(T, H * P + 2 * G * N)`` bfloat16 conv output rows ``x | B | C``,
        or None with ``conv``.
      dt: ``(T, H)`` float32 discretization step (after softplus).
      A: ``(H,)`` float32 (negative) state decay rate.
      D: ``(H,)`` skip weight.
      state_cache: ``(num_slots, N, H * P)`` float32 state cache, transposed
        (read only).
      query_start_loc: ``(S + 1,)`` row offsets, clipped to the valid
        sequences (``clip_query_start_loc``); rows past the last valid
        sequence belong to none.
      num_valid_seqs: scalar count of valid sequences.
      state_slots: ``(S,)`` cache slot per sequence (read when
        ``read_initial_state``).
      read_initial_state: ``(S,)`` bool, start from the cached state.
      num_out_states: rows of the returned final states; final state ``k``
        belongs to the ``k``-th non-empty valid sequence.
      chunk_size: rows per SSD chunk (``ragged_ssd_supported``).
      block_rows: rows per grid step at most, whole chunks
        (``ragged_ssd_block_rows``); short batches take fewer.
      y_transposed: write ``y`` as ``(H * P, T)`` and return its transpose:
        a bitcast when XLA lays ``y`` out token-minor, as it does when ``y``
        meets a token-minor projection (the gate of the gated norm).
      conv: compute the rows ``x | B | C`` in each grid step, from the conv
        input (``RaggedConvInput``), where ``xbc`` would be read: they stay
        in VMEM. Needs ``ragged_conv_ssd_supported``.

    Returns:
      ``(y, final_states)``: ``y`` ``(T, H * P)`` bfloat16 and
      ``final_states`` ``(num_out_states, N, H * P)`` float32 (rows past the
      non-empty sequences are unwritten); with ``conv``, then its updated
      ``conv_state``.
    """
    hp = n_heads * head_dim
    width = hp + 2 * n_groups * d_state
    if (xbc is None) == (conv is None):
        raise ValueError("Pass xbc or conv, not both.")
    if conv is None:
        num_tokens, dtype = xbc.shape[0], xbc.dtype
        if xbc.shape[1] != width:
            raise ValueError(f"Unexpected xbc shape {xbc.shape}.")
    else:
        num_tokens, dtype = conv.projected_t.shape[1], conv.projected_t.dtype
        if conv.conv_state.shape[2] != width:
            raise ValueError(f"Unexpected conv_state shape {conv.conv_state.shape}.")
    num_seqs = query_start_loc.shape[0] - 1
    num_slots = state_cache.shape[0]
    if not ragged_ssd_supported(
        n_heads, head_dim, n_groups, d_state, chunk_size, dtype, state_cache.dtype
    ):
        raise ValueError(
            f"Unsupported: {n_heads} heads x {head_dim} in {n_groups} groups, "
            f"d_state {d_state}, chunk_size {chunk_size}, {dtype} activations, "
            f"{state_cache.dtype} states."
        )
    if state_cache.shape[1:] != (d_state, hp):
        raise ValueError(f"Unexpected state_cache shape {state_cache.shape}.")
    if block_rows % chunk_size:
        raise ValueError(
            f"block_rows {block_rows} is not whole chunks of {chunk_size}."
        )

    block_rows = _step_rows(num_tokens, chunk_size, block_rows)
    if conv is not None:
        history = conv.conv_state.shape[0]
        if not ragged_conv1d_supported(
            conv.projected_t.shape[0],
            num_tokens,
            conv.x_offset,
            width,
            history + 1,
            dtype,
            conv.conv_state.dtype,
        ) or conv.weight.shape != (history + 1, width):
            raise ValueError(
                f"Unsupported conv: {conv.projected_t.shape} {dtype} rows from "
                f"{conv.x_offset} x {width}, {conv.weight.shape} taps, "
                f"{conv.conv_state.dtype} state."
            )
        if not _conv_runs_in_steps(width, block_rows, num_tokens):
            raise ValueError(
                f"The conv of {width} channels does not run in steps of "
                f"{block_rows} of {num_tokens} rows."
            )
    chunks = block_rows // chunk_size
    padded = pl.cdiv(num_tokens, block_rows) * block_rows
    if block_rows < padded and block_rows % _MIN_BLOCK_ROWS:
        raise ValueError(
            f"block_rows {block_rows} over {padded} rows is not a multiple of "
            f"{_MIN_BLOCK_ROWS}."
        )
    n_chunks = padded // chunk_size
    pad = padded - num_tokens
    starts = query_start_loc.astype(jnp.int32)
    lens = starts[1:] - starts[:-1]
    live = (jnp.arange(num_seqs, dtype=jnp.int32) < num_valid_seqs) & (lens > 0)
    needs_dma = live & read_initial_state
    dma_rank = jnp.cumsum(needs_dma.astype(jnp.int32)) - 1
    seq_dma = jnp.where(needs_dma, dma_rank, -1)
    num_dma = jnp.sum(needs_dma.astype(jnp.int32))
    dma_slot = (
        jnp.zeros((num_seqs + 1,), jnp.int32)
        .at[jnp.where(needs_dma, dma_rank, num_seqs + 1)]
        .set(jnp.clip(state_slots, 0, num_slots - 1).astype(jnp.int32), mode="drop")
        .at[num_seqs]
        .set(num_dma)
    )
    seq_out = jnp.where(live, jnp.cumsum(live.astype(jnp.int32)) - 1, -1).astype(
        jnp.int32
    )
    # dt transposed: tokens run along lanes.
    dt_t = jnp.pad(dt.astype(jnp.float32), ((0, pad), (0, 0))).T
    chunk_base = jnp.arange(n_chunks, dtype=jnp.int32) * chunk_size
    # Sequences [lo, hi) are the ones whose rows can meet the chunk.
    chunk_lo = jnp.sum(starts[None, 1:] <= chunk_base[:, None], axis=1).astype(
        jnp.int32
    )
    chunk_hi = jnp.sum(
        starts[None, :-1] < chunk_base[:, None] + chunk_size, axis=1
    ).astype(jnp.int32)

    expand = (
        jnp.arange(hp, dtype=jnp.int32)[None, :] // head_dim
        == jnp.arange(3 * n_heads, dtype=jnp.int32)[:, None] % n_heads
    ).astype(jnp.bfloat16)
    statics = dict(
        n_heads=n_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        num_seqs=num_seqs,
        chunk=chunk_size,
        y_transposed=y_transposed,
    )
    state_shape = (d_state, hp)
    vmem_bytes = (
        ragged_ssd_vmem_bytes(
            n_heads, head_dim, n_groups, d_state, chunk_size, block_rows
        )
        if conv is None
        else _conv_ssd_vmem_bytes(
            n_heads, head_dim, n_groups, d_state, chunk_size, block_rows, num_seqs
        )
    )
    scalars = [starts, seq_dma.astype(jnp.int32), seq_out, chunk_lo, chunk_hi, dma_slot]
    if conv is None:
        kernel = functools.partial(_ragged_ssd_kernel, **statics)
        row_specs = [pl.BlockSpec((block_rows, width), lambda i, *_: (i, 0))]
        row_args = [jnp.pad(xbc, ((0, pad), (0, 0)))]
        conv_specs, conv_args, conv_out = [], [], []
        conv_scratch, aliases = [], {}
    else:
        num_chunks = width // _CONV_LANES
        kernel = functools.partial(
            _ragged_conv_ssd_kernel,
            num_chunks=num_chunks,
            history=history,
            silu=conv.silu,
            has_bias=conv.bias is not None,
            **statics,
        )
        scalars += conv_block_scalars(
            query_start_loc,
            conv.state_slots,
            conv.read_window,
            conv.write_window,
            conv.total_tokens,
            num_slots=conv.conv_state.shape[1],
            num_tokens=num_tokens,
            block_tokens=block_rows,
            history=history,
        )[1:]
        x_block = conv.x_offset // _CONV_LANES
        bias = jnp.zeros((width,), jnp.float32) if conv.bias is None else conv.bias
        row_specs = [
            pl.BlockSpec(
                (_CONV_LANES, block_rows),
                functools.partial(lambda c, i, *_: (c, i), x_block + c),
            )
            for c in range(num_chunks)
        ] + [
            pl.BlockSpec((history + 1, width), lambda i, *_: (0, 0)),
            pl.BlockSpec((1, width), lambda i, *_: (0, 0)),
        ]
        row_args = [conv.projected_t] * num_chunks + [
            conv.weight.astype(jnp.float32),
            bias.astype(jnp.float32).reshape(1, width),
        ]
        conv_specs = [pl.BlockSpec(memory_space=pl.ANY)]
        conv_args = [conv.conv_state]
        conv_out = [jax.ShapeDtypeStruct(conv.conv_state.shape, conv.conv_state.dtype)]
        conv_scratch = conv_scratch_shapes(block_rows, width, num_seqs) + [
            pltpu.VMEM((block_rows, width), dtype)
        ]
        # The conv cache, the last input, is updated in place.
        aliases = {len(scalars) + len(row_args) + 6: 2}
    outs = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((hp, padded) if y_transposed else (padded, hp), dtype),
            jax.ShapeDtypeStruct((num_out_states, *state_shape), jnp.float32),
            *conv_out,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            grid=(padded // block_rows,),
            in_specs=[
                *row_specs,
                pl.BlockSpec((n_heads, block_rows), lambda i, *_: (0, i)),
                pl.BlockSpec((n_heads, 1), lambda i, *_: (0, 0)),
                pl.BlockSpec((1, 3 * n_heads), lambda i, *_: (0, 0)),
                pl.BlockSpec((1, hp), lambda i, *_: (0, 0)),
                pl.BlockSpec((3 * n_heads, hp), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                *conv_specs,
            ],
            out_specs=(
                pl.BlockSpec((hp, block_rows), lambda i, *_: (0, i))
                if y_transposed
                else pl.BlockSpec((block_rows, hp), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                *conv_specs,
            ),
            scratch_shapes=[
                pltpu.VMEM((n_groups, d_state, hp // n_groups), jnp.float32),
                pltpu.VMEM((chunks, chunk_size, hp), jnp.float32),
                pltpu.VMEM((chunks, chunk_size, hp), jnp.bfloat16),
                pltpu.VMEM((chunks, chunk_size, hp), jnp.float32),
                pltpu.VMEM((chunks, chunk_size, 3 * n_heads), jnp.float32),
                pltpu.VMEM((chunks, chunk_size, 3 * n_heads), jnp.float32),
                pltpu.VMEM((chunks, n_groups, d_state, chunk_size), jnp.bfloat16),
                pltpu.VMEM((_IN_RING, *state_shape), jnp.float32),
                pltpu.SemaphoreType.DMA((_IN_RING,)),
                pltpu.VMEM((_OUT_RING, *state_shape), jnp.float32),
                pltpu.SemaphoreType.DMA((_OUT_RING,)),
                pltpu.SMEM((1,), jnp.int32),
                *conv_scratch,
            ],
        ),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_bytes + _VMEM_HEADROOM_BYTES,
        ),
        interpret=interpret,
        name="ssd_ragged_pallas",
    )(
        *scalars,
        *row_args,
        dt_t,
        A.astype(jnp.float32).reshape(n_heads, 1),
        jnp.tile(A.astype(jnp.float32), 3).reshape(1, 3 * n_heads),
        jnp.repeat(D.astype(jnp.float32), head_dim)[None, :],
        expand,
        state_cache,
        *conv_args,
    )
    y = outs[0][:, :num_tokens].T if y_transposed else outs[0][:num_tokens]
    return (y, *outs[1:])
