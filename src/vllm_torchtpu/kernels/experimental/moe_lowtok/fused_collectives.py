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
"""The moe_lowtok decode layer with its DP dispatch and EP combine inside the kernel.

On a DP x TP expert-parallel decode layout the routed MoE layer is an all-gather of
the engine rows and router logits over the DP axis, the moe_lowtok call over the
rank's experts, a DP reduce-scatter of the partial sums and a TP all-reduce, each
its own program. This entry runs the collectives as remote DMAs between the cores
of the (dp, tp) mesh inside one Pallas call: the rows and logits are pushed to
the DP peers in the prologue while the expert weight ring primes, and the partial
sums are reduced onto their owning engine in the epilogue. The expert loop is
moe_lowtok's, with a weight ring of one expert, and applies each expert to the
rows routed to it only.

The dispatch is hierarchical: each core pushes one column half of its rows to
its DP peers and the TP pair exchanges the halves over the intra-chip link (half
the inter-chip bytes). So is the combine: the TP pair reduce-scatters column
halves intra-chip, each core pushes its half of the foreign blocks to the
owners, and the pair exchanges the finished halves. Both need tp == 2.

Every stage sums in float32 and rounds once; the two cores of a TP pair end with
the same bytes. The caller runs the entry inside a shard_map over a mesh whose
axes are (DP_AXIS, TP_AXIS) in that order, with TP pairs on one chip, and passes
the core's index on each axis as data.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_lowtok.kernel import (
    FP8_DTYPE,
    LANE,
    dot_f32,
    quantize_rows,
    select_topk,
    stream_experts,
    weight_layout,
    weight_ring_scratch,
)
from vllm_torchtpu.kernels.experimental.small_collectives.common import (
    MESH,
    MOE_LOWTOK_FUSED_COLLECTIVE_ID,
    wait_bytes_of,
)

# Row blocks are pushed by DMA and sliced by rows; bf16 tiles are 16 sublanes.
_ROW_TILE = 16
# Rows of one fp8 sublane tile: FP8 rows are pushed in whole tiles.
FP8_ROW_TILE = 32
# Rows per gathered block of the gather formulation: one fp8 sublane tile. An
# expert routed more rows runs several passes over the same resident weights.
GATHER_ROWS = FP8_ROW_TILE
# The scatter-back carries each f32 contribution as three bf16 pieces stacked
# along the contraction dim, so one matmul reconstructs it exactly.
_PIECES = 3

# Barrier semaphore group, kept apart from the others in
# small_collectives/common.py.
COLLECTIVE_ID = MOE_LOWTOK_FUSED_COLLECTIVE_ID
DP_AXIS = "dp"
TP_AXIS = "tp"
# Cores in a TP pair: the dispatch and combine split each row block into two
# column halves, one per core of a chip.
TP_PAIR = 2
_VMEM_FRACTION = 0.92
_VMEM_MARGIN = 1.3


def engine_rows(tokens: int) -> int:
    """Rows per engine the kernel moves: ``tokens`` padded to whole bf16 tiles."""
    return pl.cdiv(tokens, _ROW_TILE) * _ROW_TILE


def fp8_dispatch_fits(tokens: int) -> bool:
    """Whether ``dispatch_fp8`` can push ``tokens`` rows per engine: the row
    blocks must be whole fp8 tiles."""
    return engine_rows(tokens) % FP8_ROW_TILE == 0


def _push(src, dst, send_sem, recv_sem, dp_idx, tp_idx):
    pltpu.make_async_remote_copy(
        src_ref=src,
        dst_ref=dst,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id=(dp_idx, tp_idx),
        device_id_type=MESH,
    ).start()


def _barrier(dp, tp):
    """Every core signals every core once and waits for all of them.

    A core enters a call only after every peer has finished the previous one,
    so the scratch a peer pushes into is never still being read.
    """
    sem = pltpu.get_barrier_semaphore()
    for j in range(dp):
        for u in range(tp):
            pl.semaphore_signal(
                sem, 1, device_id=(jnp.int32(j), jnp.int32(u)), device_id_type=MESH
            )
    pl.semaphore_wait(sem, dp * tp)


def _rows_of(d, rows_l):
    if isinstance(d, int):
        return pl.ds(d * rows_l, rows_l)
    return pl.ds(pl.multiple_of(d * rows_l, _ROW_TILE), rows_l)


def _stream_ring(
    gid_s,
    hits_s,
    wtab_ref,
    x_all,
    s13_hbm,
    s2_hbm,
    w13_hbm,
    w2_hbm,
    acc,
    ids,
    w13_buf,
    w2_buf,
    s13_buf,
    s2_buf,
    w13_sem,
    w2_sem,
    *,
    n_experts,
    inter,
    w13_parts,
    before_compute,
    gather,
    xs_all=None,
):
    """moe_lowtok's expert loop (`stream_experts`), each expert applied only
    to the rows routed to it, through the gather of `_gather_scratch`."""
    rows = wtab_ref.shape[0]

    def setup():
        before_compute()
        acc[...] = jnp.zeros_like(acc)
        _gather_prologue(gid_s, wtab_ref, x_all, xs_all, gather, rows)

        def compute(expert, part):
            _gather_expert(
                gid_s,
                gather,
                expert,
                part,
                w13_buf.at[0],
                w13_buf.at[1],
                s13_buf.at[0],
                s13_buf.at[1],
                w2_buf.at[0],
                s2_buf.at[0],
                acc,
                rows=rows,
                fp8_rows=xs_all is not None,
            )

        return compute

    stream_experts(
        hits_s,
        ids,
        s13_hbm,
        s2_hbm,
        w13_hbm,
        w2_hbm,
        w13_buf,
        w2_buf,
        s13_buf,
        s2_buf,
        w13_sem,
        w2_sem,
        n_collect=n_experts,
        inter=inter,
        w13_parts=w13_parts,
        gid_of=lambda e: gid_s[0, e],
        setup=setup,
    )


def _gather_rows_of(rows):
    """Rows of the gather-side operands: the routed rows padded to whole
    128-row tiles."""
    return max(LANE, pl.cdiv(rows, LANE) * LANE)


def _gather_scratch(sc, rows, hidden, inter):
    """Append the gather formulation's scratch to `sc` in `_gather_prologue`'s
    order; returns the number of entries appended."""
    first = len(sc.shapes)
    g_rows = _gather_rows_of(rows)
    max_pass = pl.cdiv(rows, GATHER_ROWS)
    sc.vmem((g_rows, hidden), jnp.bfloat16)  # the routed rows as the gather operand
    sc.vmem((g_rows, LANE), jnp.float32)  # routing weights of the local lane block
    sc.vmem((g_rows, LANE), jnp.float32)  # exclusive prefix count per local lane
    sc.vmem((LANE, g_rows), jnp.float32)  # the same, transposed
    sc.vmem((LANE, g_rows), jnp.float32)  # routing weights, transposed
    sc.vmem((8, g_rows), jnp.float32)  # per-row scales as a lane row (fp8 rows)
    sc.vmem((1, LANE), jnp.int32)
    sc.add(pltpu.SMEM((1, LANE), jnp.int32), pltpu.SemaphoreType.DMA((1,)))
    sc.vmem((max_pass, GATHER_ROWS, hidden), FP8_DTYPE)  # gathered rows, quantized
    sc.vmem((max_pass, GATHER_ROWS, LANE), jnp.float32)  # their scales
    sc.vmem((max_pass, GATHER_ROWS, LANE), jnp.float32)  # their routing weights
    sc.vmem((max_pass, GATHER_ROWS, inter), jnp.float32)  # gate, then gate * up
    sc.vmem(
        (LANE, hidden), jnp.bfloat16
    )  # the contribution pieces, K rows of the scatter
    return len(sc.shapes) - first


def _gather_prologue(gid_s, wtab_ref, x_all, xs_all, g, rows):
    """Routing positions, transposed tables and the gather operand, once per call.

    The gather operand is zero in every row no expert in the rank's 128-lane
    block takes: every padded row (its router logits are -inf, so it has no
    routing weight) and every row routed only outside the block. The gather
    is a one-hot matmul over all rows, so a NaN or Inf left in such a row
    would reach every gathered row (0 * NaN is NaN). When ranks hold fewer
    than LANE experts the block also holds other ranks' experts (two ranks of
    64 at EP8 over 512 experts), and a row only they take keeps its values:
    it has routing weight, so it is not a padded row, and the one-hot gather
    multiplies it by exactly zero for this rank's experts.
    """
    x_g, w_blk, pos, pos_t, w_t, xs_t, counts_v, counts_s, csem, *_ = g
    g_rows = x_g.shape[0]
    hidden = x_g.shape[1]
    first = gid_s[0, 0]
    blk = pl.multiple_of((first >> 7) << 7, LANE)
    w_rows = wtab_ref[:, pl.ds(blk, LANE)]
    # Every lane of the block, other ranks' experts in it included.
    taken = jnp.sum(jnp.where(w_rows != 0, 1.0, 0.0), axis=1, keepdims=True)
    if g_rows > rows:
        w_rows = jnp.concatenate(
            [w_rows, jnp.zeros((g_rows - rows, LANE), jnp.float32)], axis=0
        )
        x_g[pl.ds(rows, g_rows - rows), :] = jnp.zeros(
            (g_rows - rows, hidden), jnp.bfloat16
        )
    w_blk[...] = w_rows
    mask = jnp.where(w_rows != 0, 1.0, 0.0)
    row_i = lax.broadcasted_iota(jnp.int32, (g_rows, g_rows), 0)
    col_i = lax.broadcasted_iota(jnp.int32, (g_rows, g_rows), 1)
    lower = jnp.where(row_i > col_i, 1.0, 0.0).astype(jnp.bfloat16)
    upper = jnp.where(row_i < col_i, 1.0, 0.0).astype(jnp.bfloat16)
    mask_bf = mask.astype(jnp.bfloat16)
    pos[...] = jnp.dot(lower, mask_bf, preferred_element_type=jnp.float32)
    pos_t[...] = jnp.dot(
        jnp.transpose(mask).astype(jnp.bfloat16),
        upper,
        preferred_element_type=jnp.float32,
    )
    w_t[...] = jnp.transpose(w_rows)
    counts_v[...] = jnp.sum(mask, axis=0, keepdims=True).astype(jnp.int32)
    copy = pltpu.make_async_copy(counts_v, counts_s, csem.at[0])
    copy.start()
    # Selected in float32, as the kernel's other masks; exact for bf16 rows.
    x_g[pl.ds(0, rows), :] = jnp.where(
        jnp.broadcast_to(taken, (rows, hidden)) != 0,
        x_all[...].astype(jnp.bfloat16).astype(jnp.float32),
        0.0,
    ).astype(jnp.bfloat16)
    if xs_all is not None:
        xs_rows = xs_all[...]
        if g_rows > rows:
            xs_rows = jnp.concatenate(
                [xs_rows, jnp.zeros((g_rows - rows, LANE), jnp.float32)], axis=0
            )
        xs_t[...] = jnp.transpose(xs_rows)[0:8, :]
    g[-1][...] = jnp.zeros(g[-1].shape, g[-1].dtype)
    copy.wait()


def _gather_expert(
    gid_s,
    g,
    expert,
    part,
    w_gate,
    w_up,
    s_gate,
    s_up,
    w_down,
    s_down,
    acc,
    *,
    rows,
    fp8_rows,
):
    """One expert's unit on its routed rows: a one-hot matmul gathers them in
    blocks of GATHER_ROWS, the matmuls run on each block, and a second one
    scatters the f32 results back as three bf16 pieces, so the sum is exact."""
    (
        x_g,
        w_blk,
        pos,
        pos_t,
        w_t,
        xs_t,
        counts_v,
        counts_s,
        csem,
        xq_buf,
        xs_buf,
        wk_buf,
        h_g,
        pieces,
    ) = g
    g_rows = x_g.shape[0]
    first = gid_s[0, 0]
    blk = (first >> 7) << 7
    lane = expert + (first - blk)
    n_pass = (counts_s[0, lane] + (GATHER_ROWS - 1)) // GATHER_ROWS
    lane_i = lax.broadcasted_iota(jnp.int32, (g_rows, LANE), 1)
    sub_i = lax.broadcasted_iota(jnp.int32, (LANE, g_rows), 0)
    p_i = lax.broadcasted_iota(jnp.int32, (GATHER_ROWS, g_rows), 0).astype(jnp.float32)

    def row_tables():
        pos_row = jnp.sum(
            jnp.where(sub_i == lane, pos_t[...], 0.0), axis=0, keepdims=True
        )
        w_row = jnp.sum(jnp.where(sub_i == lane, w_t[...], 0.0), axis=0, keepdims=True)
        return pos_row, w_row

    def one_hot_t(k, pos_row, w_row):
        base = (k * GATHER_ROWS).astype(jnp.float32)
        return jnp.where((w_row != 0) & (pos_row - base == p_i), 1.0, 0.0)

    @pl.when(part == 0)
    def _gate():
        pos_row, w_row = row_tables()

        def pass_k(k, carry):
            sel = one_hot_t(k, pos_row, w_row)
            w_k = jnp.sum(jnp.where(sel != 0, w_row, 0.0), axis=1, keepdims=True)
            x_rows = jnp.dot(
                sel.astype(jnp.bfloat16), x_g[...], preferred_element_type=jnp.float32
            )
            if fp8_rows:
                x_q = x_rows.astype(FP8_DTYPE)
                x_s = jnp.sum(
                    jnp.where(sel != 0, xs_t[0:1, :], 0.0), axis=1, keepdims=True
                )
            else:
                x_q, x_s = quantize_rows(x_rows)
            xq_buf[k] = x_q
            xs_buf[k] = jnp.broadcast_to(x_s, (GATHER_ROWS, LANE))
            wk_buf[k] = jnp.broadcast_to(w_k, (GATHER_ROWS, LANE))
            h = dot_f32(x_q, w_gate[...])
            gate = h * x_s * s_gate[...]
            h_g[k] = gate * jax.nn.sigmoid(gate)
            return carry

        lax.fori_loop(0, n_pass, pass_k, 0)

    @pl.when(part == 1)
    def _up():
        def pass_k(k, carry):
            h = dot_f32(xq_buf[k], w_up[...])
            up = h * xs_buf[k][:, 0:1] * s_up[...]
            h_g[k] = h_g[k] * up
            return carry

        lax.fori_loop(0, n_pass, pass_k, 0)

    @pl.when(part == 2)
    def _down():
        pos_col = jnp.sum(
            jnp.where(lane_i == lane, pos[...], 0.0), axis=1, keepdims=True
        )
        w_col = jnp.sum(
            jnp.where(lane_i == lane, w_blk[...], 0.0), axis=1, keepdims=True
        )
        piece_lane = (lane_i & (GATHER_ROWS - 1)).astype(jnp.float32)
        in_pieces = lane_i < _PIECES * GATHER_ROWS

        def pass_k(k, carry):
            a_q, a_s = quantize_rows(h_g[k])
            row_scale = a_s * wk_buf[k][:, 0:1]
            o = dot_f32(a_q, w_down[...])
            contrib = (o * s_down[...]) * row_scale
            hi = contrib.astype(jnp.bfloat16)
            rest = contrib - hi.astype(jnp.float32)
            mid = rest.astype(jnp.bfloat16)
            lo = (rest - mid.astype(jnp.float32)).astype(jnp.bfloat16)
            pieces[pl.ds(0, GATHER_ROWS), :] = hi
            pieces[pl.ds(GATHER_ROWS, GATHER_ROWS), :] = mid
            pieces[pl.ds(2 * GATHER_ROWS, GATHER_ROWS), :] = lo
            base = (k * GATHER_ROWS).astype(jnp.float32)
            scatter = jnp.where(
                (w_col != 0) & (pos_col - base == piece_lane) & in_pieces, 1.0, 0.0
            ).astype(jnp.bfloat16)
            back = jnp.dot(scatter, pieces[...], preferred_element_type=jnp.float32)
            acc[...] += back[:rows]
            return carry

        lax.fori_loop(0, n_pass, pass_k, 0)


def _kernel(
    gid_s,
    rank_s,
    *refs,
    n_experts,
    inter,
    w13_parts,
    topk,
    dp,
    tp,
    dispatch_fp8,
    gather_entries,
    topk_weights_dtype,
):
    d, t = rank_s[0], rank_s[1]
    _kernel_body(
        d,
        t,
        gid_s,
        *refs,
        n_experts=n_experts,
        inter=inter,
        w13_parts=w13_parts,
        topk=topk,
        dp=dp,
        tp=tp,
        dispatch_fp8=dispatch_fp8,
        gather_entries=gather_entries,
        topk_weights_dtype=topk_weights_dtype,
    )


def _kernel_body(
    d,
    t,
    gid_s,
    x_ref,
    lg_ref,
    s13_hbm,
    s2_hbm,
    w13_hbm,
    w2_hbm,
    out_ref,
    *scratch,
    n_experts,
    inter,
    w13_parts,
    topk,
    dp,
    tp,
    dispatch_fp8,
    gather_entries,
    topk_weights_dtype,
):
    scratch = list(scratch)

    def take(n):
        taken, scratch[:n] = scratch[:n], []
        return taken

    hidden = x_ref.shape[1]
    half = hidden // 2
    rows_l = x_ref.shape[0]
    # Bound below only for the FP8 dispatch; Any, so the type checker does not
    # narrow it to None.
    xs_all: Any = None
    x_all, lg_all, dsem, xrecv = take(4)
    if dispatch_fp8:
        xs_all = take(1)[0]
    ids, hits_v, hits_s, hsem, wtab = take(5)
    ring = take(6)
    acc = take(1)[0]
    c_send, c_recv1, c_half, c_recv2, csem = take(5)
    gscratch = tuple(take(gather_entries))
    assert not scratch

    _barrier(dp, tp)

    # Logits first: the top-k and the hit collection only need them.
    for j in range(dp):

        @pl.when(j != d)
        def _(j=j):
            _push(lg_ref, lg_all.at[_rows_of(d, rows_l)], dsem.at[0], dsem.at[1], j, t)

    lg_all[_rows_of(d, rows_l), :] = lg_ref[...]
    mine = _rows_of(d, rows_l)
    if dispatch_fp8:
        # The rows quantized per row before the push: the same values the
        # loop would produce from the gathered bf16 rows, in half the bytes.
        x_q_l, x_s_l = quantize_rows(x_ref[...].astype(jnp.float32))
        x_all[mine, :] = x_q_l
        xs_all[mine, :] = jnp.broadcast_to(x_s_l, (rows_l, LANE))
        for j in range(dp):

            @pl.when(j != d)
            def _(j=j):
                _push(xs_all.at[mine], xs_all.at[mine], dsem.at[5], dsem.at[6], j, t)

    else:
        x_all[mine, :] = x_ref[...]
    for u, cols in ((0, pl.ds(0, half)), (1, pl.ds(half, half))):

        @pl.when(t == u)
        def _(cols=cols):
            for j in range(dp):

                @pl.when(j != d)
                def _(j=j):
                    _push(
                        x_all.at[mine, cols],
                        x_all.at[mine, cols],
                        dsem.at[2],
                        xrecv.at[d],
                        j,
                        t,
                    )

    wait_bytes_of(lg_all.at[pl.ds(0, (dp - 1) * rows_l)], dsem.at[1])

    wtab[...] = select_topk(
        lg_all[...], topk, from_logits=True, topk_weights_dtype=topk_weights_dtype
    )
    hit = jnp.any(wtab[...] != 0, axis=0, keepdims=True)
    hits_v[...] = jnp.where(hit, 1, 0).astype(jnp.int32)
    hcopy = pltpu.make_async_copy(hits_v, hits_s, hsem.at[0])
    hcopy.start()
    hcopy.wait()

    def rows_ready():
        if dispatch_fp8:
            wait_bytes_of(xs_all.at[pl.ds(0, (dp - 1) * rows_l)], dsem.at[6])
        # Each foreign block's column half lands from its DP peer and is
        # forwarded to the TP partner, whose other half arrives the same way.
        for u, cols in ((0, pl.ds(0, half)), (1, pl.ds(half, half))):

            @pl.when(t == u)
            def _(cols=cols):
                for j in range(dp):

                    @pl.when(j != d)
                    def _(j=j):
                        wait_bytes_of(x_all.at[_rows_of(j, rows_l), cols], xrecv.at[j])
                        _push(
                            x_all.at[_rows_of(j, rows_l), cols],
                            x_all.at[_rows_of(j, rows_l), cols],
                            dsem.at[3],
                            dsem.at[4],
                            d,
                            1 - t,
                        )

                wait_bytes_of(x_all.at[pl.ds(0, (dp - 1) * rows_l), cols], dsem.at[4])

    _stream_ring(
        gid_s,
        hits_s,
        wtab,
        x_all,
        s13_hbm,
        s2_hbm,
        w13_hbm,
        w2_hbm,
        acc,
        ids,
        *ring,
        n_experts=n_experts,
        inter=inter,
        w13_parts=w13_parts,
        before_compute=rows_ready,
        gather=gscratch,
        xs_all=xs_all if dispatch_fp8 else None,
    )

    c_send[...] = acc[...].astype(c_send.dtype)
    # Stage 1: the partner's half of my partial sums, summed intra-chip.
    for u, mine, theirs in (
        (0, pl.ds(0, half), pl.ds(half, half)),
        (1, pl.ds(half, half), pl.ds(0, half)),
    ):

        @pl.when(t == u)
        def _(theirs=theirs):
            _push(c_send.at[:, theirs], c_recv1, csem.at[0], csem.at[1], d, 1 - t)

    wait_bytes_of(c_recv1, csem.at[1])
    for u, mine, theirs in (
        (0, pl.ds(0, half), pl.ds(half, half)),
        (1, pl.ds(half, half), pl.ds(0, half)),
    ):

        @pl.when(t == u)
        def _(mine=mine):
            c_half[...] = (acc[:, mine] + c_recv1[...].astype(jnp.float32)).astype(
                c_half.dtype
            )

    # Stage 2: the chip partials of the foreign blocks to their owners.
    c_recv2[pl.ds(d, 1)] = jnp.zeros((1, rows_l, half), c_recv2.dtype)
    for j in range(dp):

        @pl.when(j != d)
        def _(j=j):
            _push(
                c_half.at[_rows_of(j, rows_l)],
                c_recv2.at[d],
                csem.at[2],
                csem.at[3],
                j,
                t,
            )

    wait_bytes_of(c_recv2.at[pl.ds(0, dp - 1)], csem.at[3])
    fin = c_half[_rows_of(d, rows_l), :].astype(jnp.float32)
    for j in range(dp):
        fin = fin + c_recv2[j].astype(jnp.float32)
    fin = fin.astype(out_ref.dtype)
    # Stage 3: the finished halves exchanged intra-chip.
    for u, mine, theirs in (
        (0, pl.ds(0, half), pl.ds(half, half)),
        (1, pl.ds(half, half), pl.ds(0, half)),
    ):

        @pl.when(t == u)
        def _(mine=mine):
            out_ref[:, mine] = fin
            _push(
                out_ref.at[:, mine],
                out_ref.at[:, mine],
                csem.at[4],
                csem.at[5],
                d,
                1 - t,
            )

    wait_bytes_of(out_ref.at[:, pl.ds(0, half)], csem.at[5])
    wait_bytes_of(c_recv1, csem.at[0])
    wait_bytes_of(c_recv2.at[pl.ds(0, dp - 1)], csem.at[2])
    wait_bytes_of(out_ref.at[:, pl.ds(0, half)], csem.at[4])

    wait_bytes_of(lg_all.at[pl.ds(0, (dp - 1) * rows_l)], dsem.at[0])
    if dispatch_fp8:
        wait_bytes_of(xs_all.at[pl.ds(0, (dp - 1) * rows_l)], dsem.at[5])
    wait_bytes_of(x_all.at[pl.ds(0, (dp - 1) * rows_l), pl.ds(0, half)], dsem.at[2])
    wait_bytes_of(x_all.at[pl.ds(0, (dp - 1) * rows_l), pl.ds(0, half)], dsem.at[3])


class _Scratch:
    """The scratch list and the VMEM bytes it declares."""

    def __init__(self):
        self.shapes = []
        self.vmem_bytes = 0

    def vmem(self, shape, dtype):
        n = 1
        for dim in shape:
            n *= int(dim)
        self.vmem_bytes += n * jnp.dtype(dtype).itemsize
        self.shapes.append(pltpu.VMEM(tuple(shape), dtype))

    def add(self, *shapes):
        """Append scratch entries, counting the VMEM ones' bytes."""
        for entry in shapes:
            if entry.memory_space == pltpu.VMEM:
                n = 1
                for dim in entry.shape:
                    n *= int(dim)
                self.vmem_bytes += n * jnp.dtype(entry.dtype).itemsize
        self.shapes.extend(shapes)


def unsupported_reason(*, hidden, inter, n_experts, n_logits, dp, tp):
    """Why `moe_lowtok_fused` cannot run a layer of these sizes on a dp x tp
    mesh, or None. The torch op arms only where this is None."""
    if tp != TP_PAIR:
        return (
            "the dispatch and combine split each row block between the two "
            f"cores of a chip (tp == {TP_PAIR}), got tp={tp}"
        )
    if dp < 2:
        return f"the dispatch and combine need at least two DP engines, got dp={dp}"
    if hidden % (2 * LANE):
        return f"hidden {hidden} is not a multiple of {2 * LANE}"
    if inter % (2 * LANE):
        return f"the intermediate width {inter} must be a multiple of {2 * LANE}"
    if LANE % n_experts:
        return (
            f"{n_experts} experts per rank do not divide {LANE}: the routed-row "
            f"gather reads the routing weights of one {LANE}-lane block per "
            "rank, so a rank's experts must not cross a block; serve this "
            "expert split with moe_lowtok's scores entry and XLA collectives"
        )
    if n_logits != n_experts * dp * tp:
        return (
            f"router logits over {n_logits} experts, but the {dp} x {tp} "
            f"ranks of {n_experts} experts each hold {n_experts * dp * tp}; pass "
            "every expert's logit, in rank order"
        )
    return None


def _logits_dtype(dtype):
    """The router logits keep their dtype, as moe_lowtok's scores entry does."""
    return dtype if dtype in (jnp.bfloat16, jnp.float32) else jnp.dtype(jnp.float32)


def _plan(tokens, hidden, inter, n_experts, n_logits, logits_dtype, dp, dispatch_fp8):
    """The kernel's scratch, the number of gather entries in it, and its VMEM
    operand bytes, for `tokens` rows per engine."""
    lanes = pl.cdiv(n_logits, LANE) * LANE
    rows_l = engine_rows(tokens)
    rows = rows_l * dp
    half = hidden // 2
    sc = _Scratch()
    sc.vmem((rows, hidden), FP8_DTYPE if dispatch_fp8 else jnp.bfloat16)
    sc.vmem((rows, lanes), logits_dtype)
    sc.add(pltpu.SemaphoreType.DMA((7,)), pltpu.SemaphoreType.DMA((dp,)))
    if dispatch_fp8:
        sc.vmem((rows, LANE), jnp.float32)
    sc.add(pltpu.SMEM((n_experts,), jnp.int32))
    sc.vmem((1, lanes), jnp.int32)
    sc.add(pltpu.SMEM((1, lanes), jnp.int32), pltpu.SemaphoreType.DMA((1,)))
    sc.vmem((rows, lanes), jnp.float32)
    sc.add(*weight_ring_scratch(hidden, inter, 2))
    sc.vmem((rows, hidden), jnp.float32)
    sc.vmem((rows, hidden), jnp.bfloat16)
    sc.vmem((rows, half), jnp.bfloat16)
    sc.vmem((rows, half), jnp.bfloat16)
    sc.vmem((dp, rows_l, half), jnp.bfloat16)
    sc.add(pltpu.SemaphoreType.DMA((6,)))
    gather_entries = _gather_scratch(sc, rows, hidden, inter)
    operand_bytes = (
        rows_l * hidden * 2
        + rows_l * lanes * jnp.dtype(logits_dtype).itemsize
        + rows_l * hidden * 2
        # x quantized to fp8 and its f32 cast, the dot results
        + rows * hidden * 5
        + rows * 2 * inter * 4
    )
    return sc, gather_entries, operand_bytes


def _vmem_need_and_limit(scratch_bytes, operand_bytes):
    """The VMEM the kernel asks for (declared scratch and VMEM operands plus a
    compiler margin) and the chip's limit for it."""
    need = int((scratch_bytes + operand_bytes) * _VMEM_MARGIN)
    limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * _VMEM_FRACTION)
    return need, limit


def fits_vmem(tokens, hidden, inter, n_experts, n_logits, logits_dtype, dp):
    """Whether `moe_lowtok_fused`'s VMEM plan fits the chip at `tokens` rows
    per engine, in the dispatch form the torch op picks (`fp8_dispatch_fits`)."""
    sc, _, operand_bytes = _plan(
        tokens,
        hidden,
        inter,
        n_experts,
        n_logits,
        _logits_dtype(logits_dtype),
        dp,
        fp8_dispatch_fits(tokens),
    )
    need, limit = _vmem_need_and_limit(sc.vmem_bytes, operand_bytes)
    return need <= limit


@functools.partial(
    jax.jit,
    static_argnames=("topk", "dp", "tp", "dispatch_fp8", "topk_weights_dtype"),
)
def moe_lowtok_fused(
    x,
    logits,
    w13,
    s13,
    w2,
    s2,
    experts_start=0,
    *,
    rank,
    topk,
    dp,
    tp,
    dispatch_fp8=False,
    topk_weights_dtype=jnp.bfloat16,
):
    """The routed-expert sum of this engine's rows, with the collectives in the kernel.

    Inside a shard_map over a (DP_AXIS, TP_AXIS) mesh; `rank` ([2] int32) is
    this core's index on each axis, as data: outside a kernel
    `lax.axis_index` lowers to `partition-id`, which the torch bridge's
    export path refuses. `x` [rows, hidden] bf16 and `logits`
    [rows, experts] bf16 are this engine's own rows; the kernel gathers them
    over the DP axis, and the result is this engine's rows [rows, hidden]
    summed over every rank. This rank holds experts
    [experts_start, experts_start + E): E must divide LANE and experts_start
    must be a multiple of E, so that the rank's experts sit in one LANE-wide
    block of the routing table, the block the routed-row gather reads. E is
    checked here; experts_start is traced, so the caller guarantees it. The
    torch op passes `moe_routing.get_experts_start`, rank x E under linear
    expert-parallel placement when every rank holds E experts, as the logits
    check below requires. `dispatch_fp8` pushes
    the rows quantized per row to fp8 with their scale (half the bytes, the
    same values the kernel computes from bf16 rows); it needs row blocks of
    whole fp8 tiles (`fp8_dispatch_fits`). `topk_weights_dtype` is the
    routing weights' dtype, as in moe_lowtok: bf16 (the default) rounds them
    through bf16, float32 keeps them (the scores entry's choice under
    TPU_MOE_TOPK_WEIGHTS_FLOAT32).
    """
    tokens, hidden = x.shape
    n_experts, two_inter = w13.shape[0], w13.shape[2]
    reason = unsupported_reason(
        hidden=hidden,
        inter=two_inter // 2,
        n_experts=n_experts,
        n_logits=logits.shape[1],
        dp=dp,
        tp=tp,
    )
    if reason is not None:
        raise ValueError(reason)
    n_experts, inter, w13_parts, _ = weight_layout(x, w13)
    lanes = pl.cdiv(logits.shape[1], LANE) * LANE
    rows_l = engine_rows(tokens)
    if dispatch_fp8 and not fp8_dispatch_fits(tokens):
        raise ValueError(
            f"dispatch_fp8 needs {rows_l} rows per engine to be a multiple of "
            f"{FP8_ROW_TILE}"
        )
    pad_rows = rows_l - tokens
    x_rows = jnp.pad(x, ((0, pad_rows), (0, 0)))
    logits = logits.astype(_logits_dtype(logits.dtype))
    lg_rows = jnp.pad(
        logits,
        ((0, pad_rows), (0, lanes - logits.shape[1])),
        constant_values=jnp.asarray(-jnp.inf, dtype=logits.dtype),
    )
    s13 = s13.reshape(n_experts, 1, 2 * inter).astype(jnp.float32)
    s2 = s2.reshape(n_experts, 1, hidden).astype(jnp.float32)
    gid = (experts_start + jnp.arange(n_experts, dtype=jnp.int32)).reshape(1, n_experts)
    sc, gather_entries, operand_bytes = _plan(
        tokens,
        hidden,
        inter,
        n_experts,
        logits.shape[1],
        lg_rows.dtype,
        dp,
        dispatch_fp8,
    )
    need, limit = _vmem_need_and_limit(sc.vmem_bytes, operand_bytes)
    if need > limit:
        raise ValueError(
            f"the fused few-token kernel needs {need} bytes of VMEM at {rows_l} "
            f"rows per engine over {dp} engines, above the chip's {limit}; "
            "the torch op takes such a step with XLA's collectives (fits_vmem)"
        )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # The forms in the name: hierarchical dispatch (q: FP8 rows) and combine,
    # a weight ring of one expert and the routed-row gather.
    name = f"moe_lowtok_fused_dih{'q' if dispatch_fp8 else ''}_cih_r1_g"
    prefetch = (gid, jnp.asarray(rank, jnp.int32).reshape(2))
    out = pl.pallas_call(
        functools.partial(
            _kernel,
            n_experts=n_experts,
            inter=inter,
            w13_parts=w13_parts,
            topk=topk,
            dp=dp,
            tp=tp,
            dispatch_fp8=dispatch_fp8,
            gather_entries=gather_entries,
            topk_weights_dtype=topk_weights_dtype,
        ),
        out_shape=jax.ShapeDtypeStruct((rows_l, hidden), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[vmem, vmem, hbm, hbm, hbm, hbm],
            out_specs=vmem,
            scratch_shapes=tuple(sc.shapes),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=need,
            collective_id=COLLECTIVE_ID,
        ),
        name=name,
    )(*prefetch, x_rows, lg_rows, s13, s2, w13, w2)
    return out[:tokens]
