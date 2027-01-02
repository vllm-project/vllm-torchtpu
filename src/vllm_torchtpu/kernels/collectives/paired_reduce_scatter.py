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


def paired_reduce_scatter_f32_masked(
    x_f32: jax.Array, mask: jax.Array, *, axis_name: str
) -> jax.Array:
    """Fused mask + FP32->BF16 cast + paired EP4 reduce-scatter.

    Consumes the raw FP32 output ``(>=4096, 6144)`` and per-row validity mask
    from ``sc_ragged_gather_reduce_v2`` directly in VMEM, eliminating the
    standalone HBM ``f32 -> bf16`` post-processing fusion while preserving the
    exact BF16 two-hop reduction tree and ICI byte volume.
    """
    if (
        x_f32.ndim != 2
        or x_f32.shape[0] < 4096
        or x_f32.shape[1] != 6144
        or x_f32.dtype != jnp.float32
        or mask.ndim != 1
        or mask.shape[0] < 4096
        or jax.lax.axis_size(axis_name) != 4
    ):
        raise ValueError(
            "Expected four ranks with FP32[>=4096,6144] and mask[>=4096] per rank"
        )
    rows, width = 1024, 6144
    tile = 64
    count = rows // tile
    mask_i32 = jnp.broadcast_to(mask[:4096].astype(jnp.int32)[:, None], (4096, 128))

    def kernel(
        src,
        mask_ref,
        dst,
        buf,
        send_buf,
        stage_f32,
        load_sem,
        send,
        recv,
        write,
    ):
        rank = jax.lax.axis_index(axis_name)
        barrier = pltpu.get_barrier_semaphore()
        for bit in (1, 2):
            pl.semaphore_signal(barrier, 1, device_id={axis_name: rank ^ bit})
        pl.semaphore_wait(barrier, 2)

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait()

        def block(ref, index, k):
            return ref.at[pl.ds(index * rows + k * tile, tile), :]

        def load_tile_f32(index, k, dst_vmem, sem):
            pltpu.make_async_copy(block(src, index, k), dst_vmem, sem).start()

        def mask_and_cast(v_f32, dst_bf16, index, k):
            base = index * rows + k * tile
            for offset in range(0, tile, 16):
                s = pl.ds(offset, 16)
                m = mask_ref[pl.ds(base + offset, 16), 0:1] != 0
                v = jnp.where(m, v_f32[s, :], jnp.float32(0.0))
                dst_bf16[s, :] = v.astype(jnp.bfloat16)

        def merge_masked_f32(a, v_f32, index, k):
            base = index * rows + k * tile
            for offset in range(0, tile, 16):
                s = pl.ds(offset, 16)
                m = mask_ref[pl.ds(base + offset, 16), 0:1] != 0
                v = jnp.where(m, v_f32[s, :], jnp.float32(0.0)).astype(jnp.bfloat16)
                a[s, :] = a[s, :] + v

        def merge_masked_f32_and_remote(a, v_f32, b_remote, index, k):
            base = index * rows + k * tile
            for offset in range(0, tile, 16):
                s = pl.ds(offset, 16)
                m = mask_ref[pl.ds(base + offset, 16), 0:1] != 0
                v = jnp.where(m, v_f32[s, :], jnp.float32(0.0)).astype(jnp.bfloat16)
                # Preserve the exact BF16 tree order: (recv_local + local) + remote.
                a[s, :] = (a[s, :] + v) + b_remote[s, :]

        def start_pair_load(j_val, k, slot):
            load_tile_f32(
                rank ^ (2 * j_val + 1),
                k,
                stage_f32.at[slot, 0],
                load_sem.at[slot, 0],
            )
            load_tile_f32(
                rank ^ (2 * j_val),
                k,
                stage_f32.at[slot, 1],
                load_sem.at[slot, 1],
            )

        # Phase 1: j=1 tiles (destined for rank^2 across remote ICI).
        # Fusing mask+cast into the local merge avoids a VMEM bf16 round-trip,
        # and running j=1 first launches remote ICI transfers tile-by-tile so
        # Phase 2's local-half work overlaps cross-chip/cross-host ICI flight.
        start_pair_load(1, 0, 0)

        @pl.loop(0, count)
        def phase_remote_half(k):
            slot = k % 2
            next_slot = (k + 1) % 2

            @pl.when(k + 1 < count)
            def prefetch_next():
                start_pair_load(1, k + 1, next_slot)

            @pl.when(k + 1 == count)
            def prefetch_local_half():
                start_pair_load(0, 0, next_slot)

            sb = send_buf.at[slot]

            @pl.when(k >= 2)
            def wait_prev_send():
                wait(sb, send.at[slot])

            sf_send = stage_f32.at[slot, 0]
            wait(sf_send, load_sem.at[slot, 0])
            mask_and_cast(sf_send, sb, rank ^ 3, k)
            pltpu.make_async_remote_copy(
                sb,
                block(buf, 1, k),
                send.at[slot],
                recv.at[1, k],
                device_id={axis_name: rank ^ 1},
            ).start()

            sf_loc = stage_f32.at[slot, 1]
            wait(sf_loc, load_sem.at[slot, 1])
            a = block(buf, 1, k)
            wait(a, recv.at[1, k])
            merge_masked_f32(a, sf_loc, rank ^ 2, k)
            pltpu.make_async_remote_copy(
                a,
                block(buf, 2, k),
                send.at[2],
                recv.at[2, k],
                device_id={axis_name: rank ^ 2},
            ).start()

        # Phase 2: j=0 local half + fused remote merge and async HBM store.
        @pl.loop(0, count)
        def phase_local_and_store(k):
            slot = (count + k) % 2
            next_slot = (count + k + 1) % 2

            @pl.when(k + 1 < count)
            def prefetch_next():
                start_pair_load(0, k + 1, next_slot)

            sb = send_buf.at[slot]
            wait(sb, send.at[slot])
            sf_send = stage_f32.at[slot, 0]
            wait(sf_send, load_sem.at[slot, 0])
            mask_and_cast(sf_send, sb, rank ^ 1, k)
            pltpu.make_async_remote_copy(
                sb,
                block(buf, 0, k),
                send.at[slot],
                recv.at[0, k],
                device_id={axis_name: rank ^ 1},
            ).start()

            sf_loc = stage_f32.at[slot, 1]
            wait(sf_loc, load_sem.at[slot, 1])
            a = block(buf, 0, k)
            b = block(buf, 2, k)
            wait(a, recv.at[0, k])
            wait(b, recv.at[2, k])
            merge_masked_f32_and_remote(a, sf_loc, b, rank, k)
            pltpu.make_async_copy(a, block(dst, 0, k), write).start()

        wait(dst, write)
        wait(send_buf.at[0], send.at[0])
        wait(send_buf.at[1], send.at[1])
        wait(dst, send.at[2])

    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((3 * rows, width), jnp.bfloat16),
                pltpu.VMEM((2, tile, width), jnp.bfloat16),
                pltpu.VMEM((2, 2, tile, width), jnp.float32),
                dma((2, 2)),
                dma((3,)),
                dma((3, count)),
                dma,
            ],
            grid=(),
        ),
        name="paired_reduce_scatter_f32_masked",
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8,
        ),
    )(x_f32, mask_i32)
