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
"""The routing exchange of a decode-size step, as one TensorCore kernel.

The job of plan_kernel's exchange kernel (payload all-gather, rows in expert
order, dispatch, shard and pair tables), and the SparseCore pre-push's, done
the way a step of few rows allows:

* the payloads land in the peers' VMEM and the tables are built from there;
* the vector unit quantizes the rows and puts them in expert order in VMEM, and
  one DMA writes them out, instead of one DMA per row;
* the rows of every destination's first visits are pushed from VMEM. They need
  no barrier: this shard holds every peer's payload, so every peer is inside
  the call, and none leaves it before its own rows have landed;
* the shared expert is staged meanwhile: its gate/up weight is brought into VMEM,
  since the exchange leaves HBM idle, and its rows are quantized while the
  pushed rows land.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel as plan
from vllm_torchtpu.kernels.experimental.push_fused_moe import tc_exchange as tx
from vllm_torchtpu.kernels.fused_moe.v2.kernel import rowquant_fp8
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import quantize_rows

LANES = 128
_WEIGHT_ROW_CHUNKS = 4  # DMAs a weight half moves as
_QUANT_ROWS = 8  # rows quantized at once: one register height of bf16


def _weight_copies(weight, halves, sem):
    """The DMAs that bring [k, 2 * n] `weight` into its two [k, n] halves."""
    k, n = halves[0].shape
    rows = k // _WEIGHT_ROW_CHUNKS
    return [
        pltpu.make_async_copy(
            weight.at[pl.ds(c * rows, rows), pl.ds(h * n, n)],
            half.at[pl.ds(c * rows, rows)],
            sem,
        )
        for h, half in enumerate(halves)
        for c in range(_WEIGHT_ROW_CHUNKS)
    ]


def _gather_rows(src, dst, row_map):
    """dst[m & 0xFFFF] = src[m >> 16] for every m of build_local_ranks' map."""

    def one(j, c):
        m = row_map[j]
        dst[pl.ds(m & 0xFFFF, 1), :, :] = src[pl.ds(m >> 16, 1), :, :]
        return c

    lax.fori_loop(0, row_map.shape[0], one, jnp.int32(0), unroll=8)


def _push_first_visits(me, table, rows, slab, send_sem, recv_sem, *, ep, n_pre):
    """Start this shard's rows of visits [0, n_pre) towards every
    destination's expert slab. `table`: the dispatch segments' three words
    (rows, source row, slab row), n_pre lines each, one lane a destination."""

    def push(v, d, start):
        n = table[v, d] & 0xFFFF

        @pl.when(n > 0)
        def _():
            start(
                rows.at[pl.ds(table[n_pre + v, d], n)],
                slab.at[pl.ds(table[2 * n_pre + v, d], n)],
            )

    def local(src, dst):
        pltpu.make_async_copy(src, dst, recv_sem).start()

    for v in range(n_pre):

        def remote(i, c, v=v):
            d = lax.rem(me + i, ep)  # staggered by rank, as in the expert kernel

            def send(src, dst):
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst,
                    send_sem=send_sem,
                    recv_sem=recv_sem,
                    device_id=(d,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

            push(v, d, send)
            return c

        lax.fori_loop(1, ep, remote, jnp.int32(0), unroll=ep - 1)
        push(v, me, local)


def _wait_rows(ref, sem, n):
    @pl.when(n > 0)
    def _():
        rows = ref.at[pl.ds(0, n)]
        pltpu.make_async_copy(rows, rows, sem).wait()


@functools.cache
def _build(
    *, ep, g, width, count_at, scale_at, t_local, topk, n_pre, tile_m, light_prepush,
    single_barrier, slab_rows, slab_end, row_shape, row_dtype, inter,
):  # fmt: skip
    i32 = jnp.int32
    n_rows = t_local * topk
    pay_shape = (ep, tx._slab_rows(width), LANES)
    cnt_row, cnt_rows = plan._count_rows(count_at, ep, g)
    pos, mirror, *slab_pairs = plan._pair_rows_out_shapes(ep, n_rows, scale_at)
    # A zeroed buffer per call for the scale slab's scatter (see plan_kernel).
    zeros = jax.ShapeDtypeStruct((slab_end + math.prod(slab_pairs[0].shape),), i32)
    # What this kernel writes to HBM itself: its readers take it from there, and
    # XLA would otherwise evict each piece from VMEM on its own.
    shipped = (
        jax.ShapeDtypeStruct(pay_shape, i32),
        jax.ShapeDtypeStruct((n_rows, *row_shape), row_dtype),
        *slab_pairs,
        zeros,
        *plan._table_out_shapes(ep, g)[: plan.N_DISPATCH_TABLES],
    )
    n_table = plan._align(3 * n_pre + 1, 8)

    def kernel(
        rank_sm, map_sm, payload, seg3, shared_in, shipped_hbm, slab, pos_o,
        mirror_o, shared_o, shipped_vm, rows_vm, r3_vm, table_vm, table_sm, sems,
    ):  # fmt: skip
        send, recv, local, table_sem, push_send, push_recv, tail = sems
        pay_vm, sorted_vm, slab_vm, bits_vm, zero_vm, *tables_vm = shipped_vm
        ship_pay, ship_rows, ship_slab, ship_bits, ship_zero, *ship_tables = (
            pltpu.make_async_copy(vm, hbm, tail)
            for vm, hbm in zip(shipped_vm, shipped_hbm)
        )
        me = rank_sm[0]
        x, w13 = shared_in
        q, scale, *halves = shared_o
        weights = _weight_copies(w13, halves, tail)
        for c in weights:
            c.start(priority=1)  # no row or payload queues behind them

        def in_flight():
            for r in range(0, t_local, _QUANT_ROWS):
                block = pl.ds(r, min(_QUANT_ROWS, t_local - r))
                rows, _ = rowquant_fp8(x[block, :])
                rows_vm[block] = rows.reshape(-1, *row_shape)
            _gather_rows(rows_vm, sorted_vm, map_sm)
            ship_rows.start()
            zero_vm[...] = jnp.zeros(zero_vm.shape, i32)
            ship_zero.start()

        tx._exchange(
            ep, me, payload, pay_vm, send, recv, local, in_flight,
            single_barrier=single_barrier,
        )  # fmt: skip
        ship_pay.start()
        plan._relane_counts(
            pay_vm[:, pl.ds(cnt_row, cnt_rows), :], r3_vm,
            count_at=count_at - cnt_row * LANES, g=g,
        )  # fmt: skip
        t = plan._tables(
            r3_vm[...], seg3[...], me, ep=ep, g=g, n_pre=n_pre, tile_m=tile_m,
            light_prepush=light_prepush,
        )  # fmt: skip
        plan._store_tables(t, tables_vm, ep=ep, g=g)
        for c in ship_tables:
            c.start()

        for i, words in enumerate(t["seg"]):
            table_vm[pl.ds(i * n_pre, n_pre), :] = words[:n_pre]
        table_vm[pl.ds(3 * n_pre, 1), :] = t["small"][2]  # the pre-push counts
        table_copy = pltpu.make_async_copy(table_vm, table_sm, table_sem)
        table_copy.start()
        table_copy.wait()
        _push_first_visits(
            me, table_sm, sorted_vm, slab, push_send, push_recv, ep=ep, n_pre=n_pre
        )

        recv_base, mirror_base = (jnp.concatenate(b, 1) for b in t["plan"][:2])
        plan._pair_rows(
            me, pay_vm, recv_base, mirror_base, t["plan"][2],
            (pos_o, mirror_o, slab_vm, bits_vm), ep=ep, g=g, n=n_rows, topk=topk,
            slab_end=slab_end, scale_at=scale_at,
        )  # fmt: skip
        ship_slab.start()
        ship_bits.start()
        quantize_rows(x, q, scale)

        landing = [table_sm[3 * n_pre, i] for i in range(4)]
        _wait_rows(slab, push_recv, landing[0] + landing[1])
        _wait_rows(sorted_vm, push_send, landing[2] + landing[3])
        for c in (
            ship_pay, ship_rows, ship_slab, ship_bits, ship_zero, *ship_tables, *weights
        ):  # fmt: skip
            c.wait()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    k = math.prod(row_shape)
    shared_out = tuple(
        jax.ShapeDtypeStruct(shape, dtype)
        for shape, dtype in (
            ((t_local, k), row_dtype),
            ((t_local, 1), jnp.float32),
            ((k, inter), row_dtype),
            ((k, inter), row_dtype),
        )
    )
    dma = pltpu.SemaphoreType.DMA
    scratch = (
        tuple(pltpu.VMEM(a.shape, a.dtype) for a in shipped),
        pltpu.VMEM((t_local, *row_shape), row_dtype),
        pltpu.VMEM((ep, ep, LANES), i32),
        pltpu.VMEM((n_table, LANES), i32),
        pltpu.SMEM((n_table, LANES), i32),
        (dma,) * 7,
    )
    # An FP8 row of 40 lane blocks takes 64 in VMEM: whole registers.
    row_bytes = plan._align(row_shape[0], 32) * LANES
    held = (n_rows + t_local) * row_bytes + 4 * sum(
        math.prod(a.shape) for a in shipped if a.dtype == i32
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm, vmem, (vmem, hbm)],
            out_specs=(
                (hbm,) * len(shipped),
                hbm,
                vmem,
                vmem,
                (vmem,) * len(shared_out),
            ),
            scratch_shapes=scratch,
            grid=(),
        ),
        out_shape=(
            tuple(pltpu.HBM(a.shape, a.dtype) for a in shipped),
            pltpu.HBM((slab_rows, *row_shape), row_dtype),
            pos,
            mirror,
            shared_out,
        ),
        # Only what the call holds, so XLA can keep the weight beside it.
        compiler_params=tx._compiler_params(held + (2 << 20)),
        name=f"moe_decode_exchange_ep{ep}_t{t_local}_k{topk}",
    )


def decode_exchange(
    packed, rank, row_map, seg_start, *, ep, e_total, topk, scale_at, count_at,
    n_pre, tile_m, light_prepush, single_barrier, slab_rows, shared,
):  # fmt: skip
    """This shard's side of the exchange. `packed` is its routing payload,
    `row_map` and `seg_start` build_local_ranks', `shared` its rows x [t, k] and
    the shared expert's w13. Returns
    (payloads [ep * width], rows in expert order, build_push_tables' dispatch
    and shard tables, build_pair_rows' tuple with the scatter's zeros last, the
    expert slab holding the first `n_pre` visits' rows, (quantized x, its row
    scales, w13's halves) in VMEM)."""
    x, w13 = shared
    (t_local, k), width, g = x.shape, packed.size, e_total // ep
    slab_end = plan.scale_scatter_end(slab_rows)
    r, payload = tx._payload(packed, rank, width)
    shipped, slab, pos, mirror, shared_out = _build(
        ep=ep,
        g=g,
        width=width,
        count_at=count_at,
        scale_at=scale_at,
        t_local=t_local,
        topk=topk,
        n_pre=n_pre,
        tile_m=tile_m,
        light_prepush=light_prepush,
        single_barrier=single_barrier,
        slab_rows=slab_rows,
        slab_end=slab_end,
        row_shape=(k // LANES, LANES),
        row_dtype=w13.dtype,
        inter=w13.shape[1] // 2,
    )(
        r,
        row_map.astype(jnp.int32).reshape(-1),
        payload,
        plan._seg3(seg_start, ep, g),
        (x, pltpu.with_memory_space_constraint(w13, pltpu.HBM)),
    )
    payloads, sorted_rows, slab_row, bits, zeros, *tables = shipped
    pairs = plan._unpack_pair_rows((pos, mirror, slab_row, bits), t_local, topk)
    return (
        tx._unpad(payloads, ep, width),
        sorted_rows,
        plan._unpack_tables(tables),
        (*pairs, zeros),
        slab,
        shared_out,
    )
