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

"""The layer's shared expert inside the push kernel, on its least busy cores.

The push kernel starts and ends together on every core: a core with fewer
expert visits waits at the end for the busiest core's result rows. With
MOE_FUSED_EP_PUSH_SHARED_IN_KERNEL, no core runs the shared expert as its own
ops. Instead the `ep // group` cores with the fewest visited experts
each run it for `group` ranks' rows (their own included) inside that
wait: every core pushes its token rows, as the routed path already quantized
them (FP8 and a row scale), to its shared core after the entry barrier, the
shared core runs the FP8 SwiGLU MLP once its own visits and pushes are out,
and pushes each rank its rows back.

The choice is made from the routing exchange's count table, which is
identical on every core, so every core computes the same plan
(`shared_core_plan`). The weights stream through the routed weight slots,
which are idle once the last visit has run (`SharedLayout`). The math is
`quantized_matmul.shared_expert._kernel`'s, with the gate/up contraction
split in two halves of the hidden axis, because a routed slot holds half
the hidden rows of an eight-bit window.
"""

import dataclasses

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    _FP8_MAX,
    _row_scale,
    silu_and_mul_with_clamp,
)

# 4 ranks a shared core (2 shared cores at EP 8) up to 64 rows a shard: 2 ranks
# on 4 cores at 64 rows was slower, the 3rd and 4th least busy cores lacking
# the slack (decode b6-b8: kernel +5.2 against +3.5 us a layer, next exchange
# +2.8 us).
GROUP = 4
MAX_GROUP_ROWS = 256


def shared_group(rows, ep):
    """Ranks per shared core for `rows` token rows a shard: GROUP when a shared
    core then holds at most MAX_GROUP_ROWS rows and GROUP divides ep, else 0
    (none fits). The plan table has 2 + group rows: target core and slot per
    rank, then each core's members by slot (-1 off shared cores).
    """
    return GROUP if GROUP * rows <= MAX_GROUP_ROWS and ep % GROUP == 0 else 0


# fused_shared_expert's decode tuning (T=288): gate/up and down window
# widths, stream depth, and the rows staged per step.
GATE_UP_WIDTH = 256
DOWN_WIDTH = 1024
DEPTH = 3
QUANT_ROWS = 32
LANES = 128
SCALE_COLUMNS = 3  # xs, hmax, hs, each a lane block wide


def shared_core_plan(counts, *, ep, g_local, group):
    """The [2 + group, ep] i32 plan from the [ep, e_total] count table.

    A core's load is its visited experts (any routed row), then its rows; the
    `ep // group` least loaded cores (ties to the lower rank) are the
    shared cores, in load order. The other ranks go to them in rank order,
    group - 1 each, behind the shared core's own slot 0.
    """
    per = counts.sum(axis=0).astype(jnp.int32).reshape(ep, g_local)
    visits = jnp.sum(per > 0, axis=1, dtype=jnp.int32)
    rows = jnp.minimum(per.sum(axis=1), 65535)
    load = visits * 65536 + rows
    d = jnp.arange(ep, dtype=jnp.int32)
    # Masked sums over [ep, ep] stand in for sort, cumsum and gather, so XLA
    # fuses the plan into a few reductions (a separate op: 0.1-0.6 us on TPU7x).
    earlier = (load[None, :] < load[:, None]) | (
        (load[None, :] == load[:, None]) & (d[None, :] < d[:, None])
    )
    order = jnp.sum(earlier, axis=1, dtype=jnp.int32)  # 0 = least loaded
    n_shared = ep // group
    shared = order < n_shared
    others = jnp.logical_not(shared)
    # Rank among the non-shared ranks: non-shared ranks below it.
    pos = jnp.sum(others[None, :] & (d[None, :] < d[:, None]), axis=1, dtype=jnp.int32)
    group_of = jnp.where(shared, order, pos // (group - 1))
    slot = jnp.where(shared, 0, 1 + pos % (group - 1))
    # The shared core of each rank's group: the shared rank of that order.
    target = jnp.sum(
        jnp.where(
            shared[None, :] & (order[None, :] == group_of[:, None]), d[None, :], 0
        ),
        axis=1,
    )
    s = jnp.arange(group, dtype=jnp.int32)
    member = jnp.sum(
        jnp.where(
            (group_of[None, None, :] == group_of[:, None, None])
            & (slot[None, None, :] == s[None, :, None]),
            d,
            0,
        ),
        axis=2,
    )  # [ep core, slot]: the rank at that slot of the core's group
    member = jnp.where(shared[:, None], member, -1)
    return jnp.concatenate([target[None], slot[None], member.T], axis=0)


@dataclasses.dataclass(frozen=True)
class SharedLayout:
    """Where the shared expert's buffers sit in the routed weight slots 0, 1.

    The four-bit slots are u32 [nbuf, hidden / 8, 2 * inter_r] (w1) and
    [nbuf, inter_r / 8, hidden] (w2); viewed as eight-bit they hold hidden / 2
    and inter_r / 2 rows, so gate/up windows split the hidden contraction in
    two halves. w1 slot 0 holds the gate/up windows, then down windows; w1
    slot 1 the remaining down windows, then h / hq and the gate/up products;
    w2 slot 0 q; w2 slot 1 the down products, the row scales and the
    output staging. Columns are disjoint wherever two views share rows.
    """

    rows: int  # a group's token rows
    hidden: int
    inter: int  # the shared expert's intermediate size
    half: int  # hidden / 2, one contraction half
    dn_at: tuple  # (w1 slot, column) of each down window's stream slot
    h_col: int  # column of h (bf16) and hq (eight-bit) in w1 slot 1
    hq_row: int  # eight-bit row of hq, past h's bf16 rows
    zb_col: int  # f32 column of the gate/up products in w1 slot 1
    q_row: int  # eight-bit row of q in w2 slot 0
    scale_col: int  # f32 column of xs, hmax, hs in w2 slot 1
    ob_col: int  # bf16 column of the output staging in w2 slot 1

    @classmethod
    def fit(cls, *, rows, hidden, inter_routed, inter, nbuf):
        """The layout, or None where these shapes do not fit the slots."""
        W, DW = GATE_UP_WIDTH, DOWN_WIDTH
        w1_rows8, w1_cols = hidden // 2, 2 * inter_routed
        w2_rows8, w2_cols = inter_routed // 2, hidden
        if (
            nbuf < 2
            or hidden % (2 * LANES)
            or (hidden // 2) % 32
            or rows % 64
            or inter % W
            or hidden % DW
            or inter > w1_rows8
        ):
            return None
        gu_cols = 4 * DEPTH * W
        dn_at, col, slot = [], gu_cols, 0
        for _ in range(DEPTH):
            if col + DW > w1_cols:
                slot, col = slot + 1, 0
            if slot > 1:
                return None
            dn_at.append((slot, col))
            col += DW
        h_col = col if slot == 1 else 0
        zb_col = h_col + inter
        scale_col = 2 * DW
        ob_col = scale_col + (SCALE_COLUMNS + 1) * LANES
        fits = (
            gu_cols <= w1_cols
            # w1 slot 1: h rows (bf16), hq rows (eight-bit) below, zb beside.
            and 3 * rows <= w1_rows8
            and rows <= w1_rows8 // 4
            and zb_col + 4 * W <= w1_cols
            # w2 slot 0: q (eight-bit).
            and rows <= w2_rows8
            # w2 slot 1: zd and the scales (f32), ob (bf16) beside them.
            and rows <= w2_rows8 // 4
            and ob_col + 2 * DW <= w2_cols
            and 2 * inter <= w1_cols
        )
        if not fits:
            return None
        return cls(
            rows,
            hidden,
            inter,
            hidden // 2,
            tuple(dn_at),
            h_col,
            2 * rows,
            zb_col,
            0,
            scale_col,
            ob_col,
        )


@dataclasses.dataclass(frozen=True)
class SharedBuffers:
    """The VMEM refs run_shared_expert works in, each a function of its index.

    `gu(slot, part, half)` [hidden / 2, GATE_UP_WIDTH] f8 (part 0 gate, 1 up),
    `dn(slot)` [inter, DOWN_WIDTH] f8, `zb(parity, part)` [rows, GATE_UP_WIDTH]
    f32, `zd(parity)` [rows, DOWN_WIDTH] f32, `ob(parity)` [rows, DOWN_WIDTH]
    bf16; q f8 [rows, hidden], h bf16 / hq f8 [rows, inter], xs,
    hmax, hs f32 [rows, LANES] (lane-replicated), s13b [1, 2 * inter], s2b
    [1, hidden] f32.
    """

    gu: object
    dn: object
    zb: object
    zd: object
    ob: object
    q: object
    h: object
    hq: object
    xs: object
    hmax: object
    hs: object
    s13b: object
    s2b: object


def carve(lay, w1_vm, w2_vm, w1s_vm, w2s_vm):
    """SharedBuffers as views of the routed four-bit weight slots."""
    R, H, inter, W, DW = lay.rows, lay.hidden, lay.inter, GATE_UP_WIDTH, DOWN_WIDTH
    f8, bf16, f32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32

    def view(ref, slot, dtype):
        return ref.at[slot].bitcast(dtype)

    gu_all = view(w1_vm, 0, f8)  # [hidden / 2, 2 * inter_routed]
    zb_all = view(w1_vm, 1, f32)
    zd_all = view(w2_vm, 1, f32)
    ob_all = view(w2_vm, 1, bf16)

    def scale(k):
        return zd_all.at[pl.ds(0, R), pl.ds(lay.scale_col + k * LANES, LANES)]

    def dn(slot):
        w1_slot, col = lay.dn_at[slot]
        return view(w1_vm, w1_slot, f8).at[pl.ds(0, inter), pl.ds(col, DW)]

    return SharedBuffers(
        gu=lambda slot, part, half: gu_all.at[
            :, pl.ds(((slot * 2 + part) * 2 + half) * W, W)
        ],
        dn=dn,
        zb=lambda parity, part: zb_all.at[
            pl.ds(0, R), pl.ds(lay.zb_col + (2 * parity + part) * W, W)
        ],
        zd=lambda parity: zd_all.at[pl.ds(0, R), pl.ds(parity * DW, DW)],
        ob=lambda parity: ob_all.at[pl.ds(0, R), pl.ds(lay.ob_col + parity * DW, DW)],
        q=view(w2_vm, 0, f8).at[pl.ds(lay.q_row, R), pl.ds(0, H)],
        h=view(w1_vm, 1, bf16).at[pl.ds(0, R), pl.ds(lay.h_col, inter)],
        hq=view(w1_vm, 1, f8).at[pl.ds(lay.hq_row, R), pl.ds(lay.h_col, inter)],
        xs=scale(0),
        hmax=scale(1),
        hs=scale(2),
        s13b=w1s_vm.at[0, pl.ds(0, 1), pl.ds(0, 2 * inter)],
        s2b=w2s_vm.at[0, pl.ds(0, 1), pl.ds(0, H)],
    )


def run_shared_expert(lay, buf, stage_rows, out_hbm, w13, s13, w2, s2, sems, *, limit):
    """down(silu_and_mul_with_clamp(gate_up(x))) for lay.rows rows.

    `stage_rows(q, xs, sem)` fills buf.q with the rows' FP8 values and buf.xs
    with their row scales (x ~= q * xs) and returns once they have landed,
    DMAs on `sem`. `out_hbm` bf16 [rows, hidden]; w13 f8 [hidden, 2 * inter],
    s13 f32 [1, 2 * inter], w2 f8 [inter, hidden], s2 f32 [1, hidden], all
    HBM; `buf` the SharedBuffers. `sems` = DMA sems [N_SEMS]: rows, two scale
    tables, gate/up and down windows, the two output parities.
    """
    R, H, inter, half = lay.rows, lay.hidden, lay.inter, lay.half
    W, DW = GATE_UP_WIDTH, DOWN_WIDTH
    n_up = inter // W
    n_down = H // DW
    n_stream = n_up + n_down
    f8, bf16, f32 = w13.dtype, out_hbm.dtype, jnp.float32
    gu_window, dn_window, zb, zd, ob = buf.gu, buf.dn, buf.zb, buf.zd, buf.ob
    q, h, hq = buf.q, buf.h, buf.hq
    xs, hmax, hs, s13b, s2b = buf.xs, buf.hmax, buf.hs, buf.s13b, buf.s2b

    x_sem, s_sems = sems.at[0], (sems.at[1], sems.at[2])
    gu_sems = [sems.at[3 + k] for k in range(DEPTH)]
    dn_sems = [sems.at[3 + DEPTH + k] for k in range(DEPTH)]
    o_sems = [sems.at[3 + 2 * DEPTH + k] for k in range(2)]

    def stream(i):
        slot = i % DEPTH
        if i < n_up:
            return tuple(
                pltpu.make_async_copy(
                    w13.at[pl.ds(k * half, half), pl.ds(part * inter + i * W, W)],
                    gu_window(slot, part, k),
                    gu_sems[slot],
                )
                for part in (0, 1)
                for k in (0, 1)
            )
        j = i - n_up
        rows = inter // 2
        return tuple(
            pltpu.make_async_copy(
                w2.at[pl.ds(c * rows, rows), pl.ds(j * DW, DW)],
                dn_window(slot).at[pl.ds(c * rows, rows)],
                dn_sems[slot],
            )
            for c in (0, 1)
        )

    def start(i):
        if i < n_stream:
            for c in stream(i):
                c.start()

    def wait(i):
        for c in stream(i):
            c.wait()

    def output(j):
        return pltpu.make_async_copy(
            ob(j % 2), out_hbm.at[:, pl.ds(j * DW, DW)], o_sems[j % 2]
        )

    scales = (
        pltpu.make_async_copy(s13, s13b, s_sems[0]),
        pltpu.make_async_copy(s2, s2b, s_sems[1]),
    )
    for i in range(DEPTH):
        start(i)
    for c in scales:
        c.start()
    stage_rows(q, xs, x_sem)

    for c in scales:
        c.wait()

    def dot(a, b):
        return lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=f32
        )

    # As fused_shared_expert: window i + 1's matmuls are issued before window
    # i's epilogue, so the MXU and the vector unit overlap.
    def gate_up_dots(i):
        wait(i)
        slot = i % DEPTH
        for part in (0, 1):
            zb(i % 2, part)[...] = dot(
                q[:, pl.ds(0, half)], gu_window(slot, part, 0)[...]
            ) + dot(q[:, pl.ds(half, half)], gu_window(slot, part, 1)[...])
        start(i + DEPTH)

    def gate_up_epilogue(i):
        x_scale = xs[:, pl.ds(0, 1)]
        zs = [
            ((zb(i % 2, part)[...] * x_scale) * s13b[:, pl.ds(col, W)]).astype(bf16)
            for part, col in enumerate((i * W, inter + i * W))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        h[:, pl.ds(i * W, W)] = a
        m = jnp.max(jnp.abs(a.astype(f32)), axis=1, keepdims=True)
        if i:
            m = jnp.maximum(hmax[:, pl.ds(0, 1)], m)
        hmax[...] = jnp.broadcast_to(m, (R, LANES))

    def down_dot(j):
        wait(n_up + j)
        zd(j % 2)[...] = dot(hq[...], dn_window((n_up + j) % DEPTH)[...])
        start(n_up + j + DEPTH)

    def down_epilogue(j):
        if j >= 2:
            output(j - 2).wait()
        z = (zd(j % 2)[...] * hs[:, pl.ds(0, 1)]) * s2b[:, pl.ds(j * DW, DW)]
        ob(j % 2)[...] = z.astype(bf16)
        output(j).start()

    gate_up_dots(0)
    for i in range(n_up):
        if i + 1 < n_up:
            gate_up_dots(i + 1)
        gate_up_epilogue(i)

    s = _row_scale(hmax[:, pl.ds(0, 1)])
    hs[...] = jnp.broadcast_to(s, (R, LANES))
    hq[...] = jnp.clip(h[...].astype(f32) / s, -_FP8_MAX, _FP8_MAX).astype(f8)

    down_dot(0)
    for j in range(n_down):
        if j + 1 < n_down:
            down_dot(j + 1)
        down_epilogue(j)
    for j in range(max(n_down - 2, 0), n_down):
        output(j).wait()


N_SEMS = 3 + 2 * DEPTH + 2


def jax_reference(x, w13, s13, w2, s2, *, limit):
    """The unfused XLA path the in-kernel expert reproduces (for tests)."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
        fp8_swiglu_down,
        fp8_swiglu_gate_up,
    )

    return fp8_swiglu_down(fp8_swiglu_gate_up(x, w13, s13, limit=limit), w2, s2)
