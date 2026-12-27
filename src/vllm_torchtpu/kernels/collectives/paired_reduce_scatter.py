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
"""Two pairs of TensorCores exchange only the remote half of the local sum."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def paired_reduce_scatter(x: jax.Array, *, axis_name: str) -> jax.Array:
    """BF16 reduce-scatter for two chips with two adjacent EP ranks each.

    For rank r, the local pair reduces the blocks destined for r and r^2.
    Each rank then sends its second partial sum to r^2. A receive semaphore
    per tile is necessary because remote DMA completion may be out of order.
    """
    if (
        x.shape != (4096, 6144)
        or x.dtype != jnp.bfloat16
        or jax.lax.axis_size(axis_name) != 4
    ):
        raise ValueError("Expected four ranks with BF16[4096,6144] per rank")
    rows, width = x.shape[0] // 4, x.shape[1]
    tile = 64
    count = rows // tile

    def kernel(src, dst, buf, local, load, send, recv, write):
        rank = jax.lax.axis_index(axis_name)
        barrier = pltpu.get_barrier_semaphore()
        for bit in (1, 2):
            pl.semaphore_signal(barrier, 1, device_id={axis_name: rank ^ bit})
        pl.semaphore_wait(barrier, 2)

        def transmit(a, b, index, peer, k):
            pltpu.make_async_remote_copy(
                a, b, send.at[index], recv.at[index, k], device_id={axis_name: peer}
            ).start()

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait()

        def block(ref, index, k):
            return ref.at[pl.ds(index * rows + k * tile, tile), :]

        def merge(a, b):
            for offset in range(0, tile, 16):
                s = pl.ds(offset, 16)
                a[s, :] = a[s, :] + b[s, :]

        @pl.loop(0, count)
        def exchange_local(k):
            for j in (1, 0):
                transmit(
                    block(src, rank ^ (2 * j + 1), k), block(buf, j, k), j, rank ^ 1, k
                )

        def load_two(k):
            for j in (1, 0):
                pltpu.make_async_copy(
                    block(src, rank ^ (2 * j), k), local.at[k % 2, j], load.at[k % 2, j]
                ).start()

        load_two(0)

        @pl.loop(0, count)
        def reduce_local(k):
            @pl.when(k + 1 < count)
            def prefetch():
                load_two(k + 1)

            for j in (1, 0):
                a = block(buf, j, k)
                wait(a, recv.at[j, k])
                wait(a, load.at[k % 2, j])
                merge(a, local.at[k % 2, j])
                if j == 1:
                    transmit(a, block(buf, 2, k), 2, rank ^ 2, k)

        @pl.loop(0, count)
        def reduce_remote(k):
            a = block(buf, 0, k)
            b = block(buf, 2, k)
            wait(b, recv.at[2, k])
            merge(a, b)
            pltpu.make_async_copy(a, block(dst, 0, k), write).start()

        # Each stream sent exactly one output block. Its source stays live
        # until this aggregate wait, including the forwarded partial sum.
        wait(dst, write)
        for i in range(3):
            wait(dst, send.at[i])

    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((3 * rows, width), x.dtype),
                pltpu.VMEM((2, 2, tile, width), x.dtype),
                dma((2, 2)),
                dma((3,)),
                dma((3, count)),
                dma,
            ],
            grid=(),
        ),
        name="paired_reduce_scatter",
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8,
        ),
    )(x)
