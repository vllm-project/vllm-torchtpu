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
"""The combine of a routing-plan MoE layer in one TensorCore kernel.

Where the routing plan kernel runs (decode buckets), the XLA combine is a
chain of small ops per layer: the pair table sliced out of the plan's output,
the arrival-row scales looked up through a one-hot matmul over the whole
scale mirror, an XLA row gather of the K * t_local arrival rows and the
weighted sum. This kernel reads the plan's pair table from SMEM, gathers the
rows and their scale rows by DMA and sums them, with the same arithmetic as
layer._combine_arrivals: coef = scale * weight in f32, the K terms summed in
slot order, one rounding to the output dtype, and a row that routes nowhere
written as zero.
"""

import threading

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2.host import HIDDEN_LANE_BLOCK, pow2_shift
from vllm_torchtpu.kernels.fused_moe.v2.plan_kernel import (
    PAIR_MIRROR,
    PAIR_NOWHERE,
    PAIR_POS,
)

# Tokens one output relayout covers: the sublane count of a bf16 tile.
GROUP = 16


def decode_combine_fits(t_local):
    """Whether this kernel is built for t_local; otherwise the XLA combine runs."""
    return t_local % GROUP == 0


def _build(
    *,
    t_local,
    topk,
    recv_rows,
    lane_blocks,
    mirror_sublanes,
    tile_m,
    wire_dtype,
    out_dtype,
    interpret,
):
    pairs = t_local * topk
    lanes = HIDDEN_LANE_BLOCK
    hidden = lane_blocks * lanes
    shift = pow2_shift(tile_m, "the mirror's lane count")
    last_scale = mirror_sublanes * tile_m - 1
    if not decode_combine_fits(t_local):
        raise ValueError(f"the combine relays out {GROUP} tokens at a time")

    def kernel(
        table_sm,
        weight_sm,
        arr_hbm,
        scale_hbm,
        out_ref,
        rows_vm,
        scale_vm,
        tile_vm,
        sems,
    ):
        # The whole mirror is one DMA; each pair then reads its sublane.
        scale_copy = pltpu.make_async_copy(
            scale_hbm.at[pl.ds(0, mirror_sublanes)], scale_vm, sems.at[1]
        )
        scale_copy.start()
        for i in range(t_local):
            for k in range(topk):
                p = i * topk + k
                row = jnp.minimum(table_sm[PAIR_POS, p], recv_rows - 1)
                # Alternate queues: one small descriptor per row retires
                # slower on one in-order queue than the row's own bytes.
                pltpu.make_async_copy(arr_hbm.at[row], rows_vm.at[p], sems.at[0]).start(
                    priority=k % 2
                )
        lane_id = lax.broadcasted_iota(jnp.int32, (1, tile_m), 1)
        scale_copy.wait()
        # Waits for every row: the semaphore counts the buffer's bytes.
        pltpu.make_async_copy(rows_vm, rows_vm, sems.at[0]).wait()
        for i in range(t_local):
            acc = None
            routes = None
            for k in range(topk):
                p = i * topk + k
                scl = jnp.minimum(table_sm[PAIR_MIRROR, p], last_scale)
                line = scale_vm[pl.ds(scl >> shift, 1), :]
                # The max over one live lane is that lane's value as stored.
                scale = jnp.max(
                    jnp.where(lane_id == (scl & (tile_m - 1)), line, -jnp.inf),
                    axis=1,
                    keepdims=True,
                )
                coef = scale * weight_sm[k, i]
                term = rows_vm[p].astype(jnp.float32) * coef
                acc = term if acc is None else acc + term
                live = table_sm[PAIR_NOWHERE, p] == 0
                routes = live if routes is None else routes | live
            # A row that routed nowhere read rows nobody wrote: zero it, as
            # zero times an unwritten NaN is not zero. The selector sends every
            # pair of such a row to e_total (layer.select_local), which is what
            # the plan's flag marks, so the flag is the layer's row_routes.
            keep = jnp.full((lane_blocks, lanes), routes.astype(jnp.int32)) != 0
            tile_vm[i] = jnp.where(
                keep, acc.astype(out_dtype), jnp.zeros((), out_dtype)
            )
        for g in range(t_local // GROUP):
            out_ref[pl.ds(g * GROUP, GROUP)] = tile_vm[pl.ds(g * GROUP, GROUP)].reshape(
                GROUP, hidden
            )

    # The rows and the mirror are read where the expert kernel wrote them.
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm, hbm],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=(
                pltpu.VMEM((pairs, lane_blocks, lanes), wire_dtype),
                pltpu.VMEM((mirror_sublanes, tile_m), jnp.float32),
                pltpu.VMEM((t_local, lane_blocks, lanes), out_dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"moe_v2_decode_combine_t{t_local}_k{topk}",
    )


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def decode_combine(
    pair_table, topk_weights, arrivals, arrival_scales, *, out_dtype, interpret=False
):
    """[t_local, hidden] = sum_k weight * scale * arrivals[pos], rows that
    route nowhere zero.

    pair_table is the routing plan's [8, pair lanes] i32 pair table
    (plan_kernel.routing_plan's `pair_table`), topk_weights the router
    weights [t_local, topk] f32, arrivals the kernel's [rows, lane blocks,
    128] wire rows and arrival_scales its [sublanes, tile_m] f32 mirror.
    `interpret` runs the kernel body on the host (tests only).
    """
    t_local, topk = topk_weights.shape
    recv_rows, lane_blocks, _ = arrivals.shape
    mirror_sublanes, tile_m = arrival_scales.shape
    key = (
        t_local,
        topk,
        recv_rows,
        lane_blocks,
        mirror_sublanes,
        tile_m,
        jnp.dtype(arrivals.dtype).name,
        jnp.dtype(out_dtype).name,
        interpret,
    )
    call = _CACHE.get(key)
    if call is None:
        with _CACHE_LOCK:
            call = _CACHE.get(key)
            if call is None:
                call = _build(
                    t_local=t_local,
                    topk=topk,
                    recv_rows=recv_rows,
                    lane_blocks=lane_blocks,
                    mirror_sublanes=mirror_sublanes,
                    tile_m=tile_m,
                    wire_dtype=arrivals.dtype,
                    out_dtype=out_dtype,
                    interpret=interpret,
                )
                _CACHE[key] = call
    # Slot-major, the order the selector writes the weights in.
    # Kept in HBM: XLA otherwise stages both whole buffers into VMEM ahead of
    # the kernel, which reads only the rows the plan names.
    arrivals, arrival_scales = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM)
        for a in (arrivals, arrival_scales)
    )
    return call(
        pair_table, topk_weights.astype(jnp.float32).T, arrivals, arrival_scales
    )
