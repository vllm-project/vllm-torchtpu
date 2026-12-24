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
"""The shared expert's down projection inside the v2 ring kernel: its first units in the tails of the last column block's 128-row loop (``loop_units``), the rest in
the last drain (``shared_down_overlapped``, as ``fused._shared_down_overlapped``), with explicit-MXU tile products.

The v2 loops use the low-level MXU ops (push / acc / pop), which Mosaic does not allow in one program with ``jnp.matmul``, so the product is written with the same ops:
a unit is two 256-column tiles (one per MXU) over ``tm`` rows (<= 256), K accumulated in the MXU's FP32 accumulators (16-row groups), one unit per ring poll.
The chip pair's rows ``[2 rows, inner]`` against the layer's ``[inner, hidden]`` weights (FP32): this core's rows into its half of ``partial`` ``[2 rows, hidden]``,
the chip partner's rows straight from VMEM into the partner's ``partner`` ``[rows, hidden]`` (the partner half of ``partial`` is not written). A column pair's units take the partner's rows first.
The first column pair's units read the rows into VMEM, where every later column pair takes them from."""
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from .loops import T, F32

POP_FROM = 1      # the previous unit's pops are spread over K steps POP_FROM .. KT - 2 of a unit: its last products have long left the MXU by then
DRAIN_TILES = 2      # row tiles the last drain takes through each pushed weight tile: a unit is MXU-issue bound, and pushing a tile costs as many MXU slots as its 16 row groups' products


def supports(rows, inner, hidden):
    return rows % 16 == 0 and inner % T == 0 and inner > POP_FROM * T and hidden % (2 * T) == 0


def unit_rows(rows):
    return min(256, rows & -rows)      # whole tiles of the chip partner's half: a divisor of rows, a multiple of 16


class Units:
    """The shared down's units, in their order: a unit is two 256-column tiles (one per MXU) of ``tm`` rows, column pair by column pair, the chip partner's row tiles
    of each column pair first. ``mid`` ``[2 rows, inner]``, ``down`` ``[inner, hidden]`` (HBM refs); ``received``: the DMA semaphore the partner's copies into
    ``partner`` signal."""

    def __init__(self, mid, down, partial, partner, received, *, rows):
        pair, inner = mid.shape
        hidden = down.shape[-1]
        assert pair == 2 * rows and supports(rows, inner, hidden), (rows, inner, hidden)
        self.mid, self.down, self.partial, self.partner, self.received = mid, down, partial, partner, received
        self.inner, self.tm = inner, unit_rows(rows)
        self.NG, self.KT, self.CW = self.tm // 16, inner // T, 2 * T
        self.row_tiles, self.count, self.columns = pair // self.tm, rows // self.tm, hidden // self.CW
        self.units = self.columns * self.row_tiles
        self.drain_tiles = DRAIN_TILES if self.count % DRAIN_TILES == 0 else 1      # a drain step's row tiles: rows of one chip of the pair, under one column pair
        self.rank = lax.axis_index("k3_sp")
        self.first = (1 - (self.rank & 1)) * self.count      # the partner's row tiles are [first, first + count), taken mod row_tiles

    def place(self, u):
        column, i = u // self.row_tiles, u % self.row_tiles
        tile = self.first + i
        return column, i, jnp.where(tile >= self.row_tiles, tile - self.row_tiles, tile)

    def lhs_copy(self, u, dst, sem):      # unit u's rows
        return pltpu.make_async_copy(self.mid.at[pl.ds(self.place(u)[2] * self.tm, self.tm)], dst, sem)

    def w_copy(self, column, dst, sem):
        return pltpu.make_async_copy(self.down.at[:, pl.ds(column * self.CW, self.CW)], dst, sem)

    def theirs(self, u, src, sem):      # unit u's tiles of the partner's rows, from `src` [tm, CW] into its `partner`
        column, i, _ = self.place(u)
        return pltpu.make_async_remote_copy(src, self.partner.at[pl.ds(i * self.tm, self.tm), pl.ds(column * self.CW, self.CW)], sem, self.received,
                                            device_id=(self.rank ^ 1,), device_id_type=pl.DeviceIdType.MESH)

    def own(self, u, src, sem):      # unit u's tiles of this core's rows, into its half of `partial`
        column, _, tile = self.place(u)
        return pltpu.make_async_copy(src, self.partial.at[pl.ds(tile * self.tm, self.tm), pl.ds(column * self.CW, self.CW)], sem)

    def store_start(self, u, src, sem):
        to_partner = self.place(u)[1] < self.count
        pl.when(to_partner)(lambda: self.theirs(u, src, sem).start())
        pl.when(jnp.logical_not(to_partner))(lambda: self.own(u, src, sem).start())

    def store_wait(self, u, src, sem):      # `src` has been read
        to_partner = self.place(u)[1] < self.count
        pl.when(to_partner)(lambda: self.theirs(u, src, sem).wait_send())
        pl.when(jnp.logical_not(to_partner))(lambda: self.own(u, src, sem).wait())

    def received_all(self, out, sems):      # the partner's tiles of our rows, as many and as large as ours of its rows (`out` [2, tm, CW], `sems` [2]: as the stores')
        for column in range(self.columns):
            for i in range(self.count):
                u = column * self.row_tiles + i
                self.theirs(u, out.at[u & 1], sems.at[u & 1]).wait_recv()

    def pop(self, acc, dst, m, g):      # group g of MXU m -> its rows of `dst` [tm, CW]
        dst[g * 16:(g + 1) * 16, m * T:(m + 1) * T] = pltpu.matmul_pop(acc)

    def push(self, weights, kk, m, buffer):
        pltpu.matmul_push_rhs(weights[kk * T:(kk + 1) * T, m * T:(m + 1) * T], buffer, m)

    def acc(self, acc, lhs, g, kk):      # the 16-row group g of K step kk (latches the step's weights at g == 0)
        pltpu.matmul_acc_lhs(acc, lhs[g * 16:(g + 1) * 16, kk * T:(kk + 1) * T], (kk % 2) if g == 0 else None)


def loop_units(units, count, lhs, weights, out, lhs_sems, w_sems, out_sems, accs):
    """The first units of ``units`` (a ``Units``), one per iteration of a down loop (split.TAIL): ``head(u)`` runs after the iteration's poll, ``tail(u)``
    after its slots, in their basic block, so its products overlap the slots' trailing VALU work. One accumulator set ``accs`` (NG per MXU, MXU 0's first)
    holds a unit until the next tail pops it. ``lhs`` ``[2, tm, inner]`` (the next unit's rows load a whole iteration ahead), ``weights`` ``[2, inner, CW]``
    (column pairs, the next one loading under the current one's units) and ``out`` ``[2, tm, CW]`` FP32 are double buffers, each with its DMA semaphores.
    ``count``: the units the loop runs (traced, >= 1 when it runs any). Returns (prologue, head, tail, epilogue): ``prologue()`` before the loop,
    ``epilogue()`` after it."""
    U = units; NG = U.NG
    A = [accs[m * NG:(m + 1) * NG] for m in range(2)]

    def lhs_copy(u):
        return U.lhs_copy(u, lhs.at[u & 1], lhs_sems.at[u & 1])

    def w_copy(column):
        return U.w_copy(column, weights.at[column & 1], w_sems.at[column & 1])

    def store_start(u):
        U.store_start(u, out.at[u & 1], out_sems.at[u & 1])

    def store_wait(u):      # out[u & 1] has been read
        U.store_wait(u, out.at[u & 1], out_sems.at[u & 1])

    def pops(u):
        for m in range(2):
            for g in range(NG): U.pop(A[m][g], out.at[u & 1], m, g)

    def prologue():
        for m in range(2):
            for g in range(NG): pltpu.matmul_pop(A[m][g])      # clear the accumulators (as the v2 loops')
        lhs_copy(0).start(); w_copy(0).start()

    def head(u):
        column, i, _ = U.place(u)
        pl.when(u >= 3)(lambda: store_wait(u - 3))      # out[(u - 1) & 1] is free for the tail's pops
        pl.when(u >= 2)(lambda: store_start(u - 2))      # popped in the previous tail
        lhs_copy(u).wait()
        lhs_copy(jnp.minimum(u + 1, U.units - 1)).start()      # into the buffer the previous tail read (after the last unit: awaited by the epilogue)
        pl.when(i == 0)(lambda: w_copy(column).wait())
        pl.when((i == 0) & ((column + 1) * U.row_tiles < count))(lambda: w_copy(column + 1).start())      # into the buffer the previous column pair's tails read, if a unit of the loop reads it

    def tail(u):
        column = U.place(u)[0]
        pops(u - 1)      # the cleared set before unit 0: never stored
        for m in range(2): U.push(weights.at[column & 1], 0, m, 0)
        for kk in range(U.KT):
            for m in range(2):
                if kk + 1 < U.KT: U.push(weights.at[column & 1], kk + 1, m, (kk + 1) % 2)
                for g in range(NG): U.acc(A[m][g], lhs.at[u & 1], g, kk)

    def epilogue():
        k = count
        pl.when(k >= 2)(lambda: store_start(k - 2))
        pl.when(k >= 3)(lambda: store_wait(k - 3))
        pops(k - 1)
        store_start(k - 1)
        pl.when(k >= 2)(lambda: store_wait(k - 2))
        store_wait(k - 1)
        lhs_copy(jnp.minimum(k, U.units - 1)).wait()

    return prologue, head, tail, epilogue


def loop_scratch(rows, inner, dtype):
    """``loop_units``' buffers (lhs, weights, out, their DMA semaphores) for the units of ``rows`` rows of ``dtype`` mid rows and weights, as scratch shapes"""
    tm = unit_rows(rows)
    return [pltpu.VMEM((2, tm, inner), dtype), pltpu.VMEM((2, inner, 2 * T), dtype), pltpu.VMEM((2, tm, 2 * T), F32),
            pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,))]


def shared_down_overlapped(reduce, units, *, start=0):
    """``reduce(idle, polls)``: the ring drain, which calls ``idle(poll)`` after each of at least ``polls`` polls; runs units ``start`` .. ``units.units - 1``
    (``start`` < ``units.units``, a multiple of ``units.drain_tiles``: the earlier ones ran in ``loop_units``), ``units.drain_tiles`` of them (a step) per poll, then takes the partner's tiles of every unit."""
    U = units; R = U.drain_tiles; NG, KT, row_tiles, columns, total = U.NG, U.KT, U.row_tiles, U.columns, U.units
    G = R * NG      # a step's 16-row groups per MXU
    pop_step = lambda g: POP_FROM + g * (KT - 1 - POP_FROM) // G      # the K step of a step after which it pops the previous step's group g (both MXUs)

    def scoped(lhs, weights, out, lhs_sems, w_sems, out_sems, *accs):
        A = [[list(accs[(2 * p + m) * G:(2 * p + m + 1) * G]) for m in range(2)] for p in range(2)]      # A[p][m]: the accumulators of the steps of parity p

        def lhs_copy(u):      # unit u's row tile into lhs[i], where the later column pairs' units of that row tile take it from
            i = U.place(u)[1]
            return U.lhs_copy(u, lhs.at[i], lhs_sems.at[i % (2 * R)])

        def w_copy(column):
            return U.w_copy(column, weights.at[column & 1], w_sems.at[column & 1])

        def stores(u0, q, f):      # f(unit, its rows in `out`, its semaphore) for the units of the step from u0, popped into out[q]
            for r in range(R): f(u0 + r, out.at[q, r], out_sems.at[q, r])

        def product(u0, p):      # the step from unit u0 (parity p) into A[p], popping the previous step's A[1 - p] between its K steps (the first step pops the cleared set)
            wslot, i0 = (u0 // row_tiles) & 1, u0 % row_tiles
            for m in range(2): U.push(weights.at[wslot], 0, m, 0)
            for kk in range(KT):
                for m in range(2):
                    if kk + 1 < KT: U.push(weights.at[wslot], kk + 1, m, (kk + 1) % 2)
                    for g in range(G):      # each pushed weight tile serves all R row tiles: a row's K steps accumulate in the same order as one tile alone
                        rows = lhs.at[i0 + g // NG]
                        pltpu.matmul_acc_lhs(A[p][m][g], rows[(g % NG) * 16:(g % NG + 1) * 16, kk * T:(kk + 1) * T], (kk % 2) if g == 0 else None)
                for g in range(G):
                    if pop_step(g) == kk:
                        for m in range(2): U.pop(A[1 - p][m][g], out.at[1 - p, g // NG], m, g % NG)

        def step(u0, p):
            column, i0, _ = U.place(u0)
            fresh = (i0 == 0) | (u0 == start)      # the step's column pair's weights are awaited here
            @pl.when(u0 - start < row_tiles)
            def _():
                for r in range(R): lhs_copy(u0 + r).wait()
            @pl.when((u0 + R - start < row_tiles) & (u0 + R < total))
            def _():
                for r in range(R): lhs_copy(u0 + R + r).start()
            pl.when(fresh)(lambda: w_copy(column).wait())
            pl.when(fresh & (column + 1 < columns))(lambda: w_copy(column + 1).start())      # the next column pair's weights into the other buffer
            pl.when(u0 - start >= 3 * R)(lambda: stores(u0 - 3 * R, 1 - p, U.store_wait))      # out[1 - p] is free for the previous step's rows
            product(u0, p)
            pl.when(u0 - start >= R)(lambda: stores(u0 - R, 1 - p, U.store_start))

        for p in range(2):
            for m in range(2):
                for g in range(G): pltpu.matmul_pop(A[p][m][g])      # clear the accumulators (as the v2 loops')
        w_copy(U.place(start)[0]).start()
        for r in range(R): lhs_copy(start + r).start()

        def poll_step(u0):
            for p in range(2): pl.when(((u0 // R) & 1) == p)(lambda p=p: step(u0, p))
        reduce(lambda poll: pl.when(start + poll * R < total)(lambda: poll_step(start + poll * R)), (total - start) // R)
        last = total - R; lp = (last // R) & 1      # the last step
        pl.when(last - 2 * R >= start)(lambda: stores(last - 2 * R, lp, U.store_wait))      # out[lp] is free
        for m in range(2):
            for g in range(G): U.pop(A[lp][m][g], out.at[lp, g // NG], m, g % NG)
        stores(last, lp, U.store_start)
        pl.when(last - R >= start)(lambda: stores(last - R, 1 - lp, U.store_wait))
        stores(last, lp, U.store_wait)
        U.received_all(out.at[:, 0], out_sems.at[:, 0])

    pl.run_scoped(scoped, pltpu.VMEM((row_tiles, U.tm, U.inner), U.mid.dtype), pltpu.VMEM((2, U.inner, U.CW), U.down.dtype), pltpu.VMEM((2, R, U.tm, U.CW), F32),
                  pltpu.SemaphoreType.DMA((2 * R,)), pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2, R)),
                  *[pltpu.ACC(m)((16, T), F32) for _ in range(2) for m in range(2) for _ in range(G)])
