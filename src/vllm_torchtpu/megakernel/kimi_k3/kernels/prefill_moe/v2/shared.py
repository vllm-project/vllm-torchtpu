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
"""The shared expert's down projection inside the v2 ring kernel's last drain: ``fused._shared_down_overlapped`` with explicit-MXU tile products.

The v2 loops use the low-level MXU ops (push / acc / pop), which Mosaic does not allow in one program with ``jnp.matmul``, so the product is written with the same ops:
a unit is two 256-column tiles (one per MXU) over ``tm`` rows (<= 256), K accumulated in the MXU's FP32 accumulators (16-row groups), one unit per ring poll.
Same transfers as the fused version: this core's half of the chip pair's rows ``[2 rows, inner]`` against the layer's ``[inner, hidden]`` weights into ``partial`` ``[2 rows, hidden]`` (FP32);
a column pair's units take the chip partner's rows first, which then cross to the partner's ``partner`` ``[rows, hidden]`` while the rest compute."""
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused
from .loops import T, F32

PAIR_COPIES = fused.PAIR_EXCHANGE_COPIES


def supports(rows, inner, hidden):
    return rows % (8 * PAIR_COPIES) == 0 and rows % 16 == 0 and inner % T == 0 and hidden % (2 * T) == 0


def unit_rows(rows):
    return min(256, rows & -rows)      # whole tiles of the chip partner's half: a divisor of rows, a multiple of 16


def shared_down_overlapped(reduce, mid, down, partial, partner, sems, *, rows):
    """``reduce(idle, polls)``: the ring drain, which calls ``idle(poll)`` after each of at least ``polls`` polls. ``mid`` ``[2 rows, inner]``, ``down`` ``[inner, hidden]`` (HBM refs)."""
    pair, inner = mid.shape
    hidden = down.shape[-1]
    assert pair == 2 * rows and supports(rows, inner, hidden), (rows, inner, hidden)
    tm = unit_rows(rows); NG = tm // 16; KT = inner // T; CW = 2 * T
    row_tiles, count, columns = pair // tm, rows // tm, hidden // CW
    units, size = columns * row_tiles, rows // PAIR_COPIES
    rank = lax.axis_index("k3_sp")
    theirs = 1 - (rank & 1)
    first = theirs * count      # the partner's row tiles are [first, first + count), taken mod row_tiles

    def scoped(lhs, weights, out, lhs_sems, w_sems, out_sem, *accs):
        A = [list(accs[m * NG:(m + 1) * NG]) for m in range(2)]

        def place(u):
            column, i = u // row_tiles, u % row_tiles
            tile = first + i
            return column, i, jnp.where(tile >= row_tiles, tile - row_tiles, tile)

        def lhs_copy(u):
            slot = u & 1
            return pltpu.make_async_copy(mid.at[pl.ds(place(u)[2] * tm, tm)], lhs.at[slot], lhs_sems.at[slot])

        def w_copy(column):
            slot = column & 1
            return pltpu.make_async_copy(down.at[:, pl.ds(column * CW, CW)], weights.at[slot], w_sems.at[slot])

        def store(u):
            column, _, tile = place(u)
            return pltpu.make_async_copy(out, partial.at[pl.ds(tile * tm, tm), pl.ds(column * CW, CW)], out_sem)

        def exchange(column, part):
            return pltpu.make_async_remote_copy(
                partial.at[pl.ds(theirs * rows + part * size, size), pl.ds(column * CW, CW)],
                partner.at[pl.ds(part * size, size), pl.ds(column * CW, CW)], sems.at[0], sems.at[1],
                device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH)

        def stored(u):
            store(u).wait()
            column, i, _ = place(u)

            @pl.when(i == count - 1)
            def cross():
                for part in range(PAIR_COPIES):
                    exchange(column, part).start()

        def product(u):
            slot, wslot = u & 1, (u // row_tiles) & 1
            wt = lambda m, kk: weights[wslot, kk * T:(kk + 1) * T, m * T:(m + 1) * T]
            for m in range(2): pltpu.matmul_push_rhs(wt(m, 0), 0, m)
            for kk in range(KT):
                for m in range(2):
                    if kk + 1 < KT: pltpu.matmul_push_rhs(wt(m, kk + 1), (kk + 1) % 2, m)
                    for g in range(NG):
                        pltpu.matmul_acc_lhs(A[m][g], lhs[slot, g * 16:(g + 1) * 16, kk * T:(kk + 1) * T], (kk % 2) if g == 0 else None)
            for m in range(2):
                for g in range(NG): out[g * 16:(g + 1) * 16, m * T:(m + 1) * T] = pltpu.matmul_pop(A[m][g])

        def unit(u):
            column, i, _ = place(u)
            lhs_copy(u).wait()
            pl.when(u + 1 < units)(lambda: lhs_copy(u + 1).start())
            pl.when(i == 0)(lambda: w_copy(column).wait())
            pl.when((i == 0) & (column + 1 < columns))(lambda: w_copy(column + 1).start())      # the next column pair's weights into the other buffer
            pl.when(u > 0)(lambda: stored(u - 1))
            product(u)
            store(u).start()

        for m in range(2):
            for g in range(NG): pltpu.matmul_pop(A[m][g])      # clear the accumulators (as the v2 loops')
        w_copy(0).start(); lhs_copy(0).start()
        reduce(lambda poll: pl.when(poll < units)(lambda: unit(poll)), units)
        stored(units - 1)
        for column in range(columns):
            for part in range(PAIR_COPIES):
                exchange(column, part).wait_send()
                exchange(column, part).wait_recv()

    pl.run_scoped(scoped, pltpu.VMEM((2, tm, inner), mid.dtype), pltpu.VMEM((2, inner, CW), down.dtype), pltpu.VMEM((tm, CW), F32),
                  pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA,
                  *[pltpu.ACC(m)((16, T), F32) for m in range(2) for _ in range(NG)])
