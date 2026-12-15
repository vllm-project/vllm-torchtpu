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
"""Low-latency all-reduce of a small [m, h] tensor over the n ranks of a 1-D mesh.

XLA's TPU all-reduce is a ring: a decode-sized payload pays its sequential
steps and their synchronization, not its bytes. `all_reduce` picks, by row
count: the one-shot kernel below, the two-shot kernel of
`experimental/moe_tp_decode/all_reduce.py` (reduce-scatter and all-gather by
direct remote DMAs: two rounds, each rank sending 2 (n - 1) / n partials
instead of n - 1), or `lax.psum`. One-shot: every rank sends its whole partial
to every other rank in one round of remote DMAs, then sums the n slots locally,
in f32 and in mesh order, so every rank computes the same sum.

Protocol: every rank signals the barrier semaphore once on every rank, self
included, and waits for n signals before its first remote copy, so every peer
is inside the kernel and its receive scratch is live. Rank r's copy lands in
slot r of each peer's scratch and counts on that peer's semaphore r. Every send
is waited before exit, so every semaphore ends at 0.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

COLLECTIVE_ID = 0
# Row counts per path, from a chained bench of bf16 [m, 2048] over 4 tpu7x
# TensorCores of 2 chips (us exposed per all-reduce, XLA / one-shot /
# two-shot): m=16 10.5 / 5.4 / 7.3, m=32 11.0 / 8.3 / 8.0, m=64 12.5 / 14.1 /
# 10.5. One-shot sends (n - 1) partials per rank, so it loses as m grows.
ONE_SHOT_MAX_ROWS = 16
MAX_ROWS = 64
# The one-shot receive scratch (n partials) stays far inside the default scoped
# VMEM limit at this size.
_ONE_SHOT_MAX_SCRATCH_BYTES = 4 << 20
_LANES = 128
_MESH = pl.DeviceIdType.MESH


def supported(n: int, m: int, h: int, dtype) -> bool:
    """Whether an [m, h] partial of `dtype` over n ranks takes the one-shot
    kernel."""
    tile_rows = 8 * (4 // jnp.dtype(dtype).itemsize)  # packed sublane tile
    return (
        n >= 2
        and jnp.dtype(dtype) == jnp.bfloat16
        and 0 < m <= ONE_SHOT_MAX_ROWS
        and m % tile_rows == 0
        and h % _LANES == 0
        and n * m * h * jnp.dtype(dtype).itemsize <= _ONE_SHOT_MAX_SCRATCH_BYTES
    )


def _two_shot(n: int, m: int, h: int, dtype):
    """The two-shot kernel as pallas_call(meta, x), or None when it does not
    take this partial."""
    from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

    if (
        jnp.dtype(dtype) != jnp.bfloat16
        or not ONE_SHOT_MAX_ROWS < m <= MAX_ROWS
        or not all_reduce.supported(n, m, h, pltpu.get_tpu_info())
    ):
        return None
    return all_reduce.standalone(all_reduce.make_spec(n, m, h))


def _kernel(rank_ref, x_ref, out_ref, recv, send_sem, recv_sem, *, n):
    me = rank_ref[0]
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, n)
    sends = []
    for step in range(1, n):
        copy = pltpu.make_async_remote_copy(
            x_ref,
            recv.at[me],
            send_sem.at[step],
            recv_sem.at[me],
            device_id=(lax.rem(me + step, n),),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    for step in range(1, n):
        peer = lax.rem(me + n - step, n)
        pltpu.make_async_copy(
            recv.at[peer], recv.at[peer], recv_sem.at[peer]
        ).wait_recv()
    own = x_ref[...].astype(jnp.float32)
    acc = jnp.zeros(own.shape, jnp.float32)
    for slot in range(n):
        acc = acc + jnp.where(me == slot, own, recv[slot].astype(jnp.float32))
    out_ref[...] = acc.astype(out_ref.dtype)
    for copy in sends:
        copy.wait_send()


@functools.cache
def one_shot_all_reduce(n: int, m: int, h: int, dtype=jnp.bfloat16):
    """pallas_call(rank, x) -> the sum of x over the n ranks.

    rank: int32 [1], this device's index in the 1-D mesh (the same order on
    every rank); x: [m, h] of `dtype`. Call under shard_map over that mesh.
    """
    if not supported(n, m, h, dtype):
        raise ValueError(f"one-shot all-reduce of {dtype}[{m}, {h}] over {n} ranks")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_kernel, n=n),
        out_shape=jax.ShapeDtypeStruct((m, h), dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((n, m, h), dtype),
            pltpu.SemaphoreType.DMA((n,)),
            pltpu.SemaphoreType.DMA((n,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name=f"one_shot_all_reduce-m_{m}-h_{h}-n_{n}",
    )


def all_reduce(x: jax.Array, rank: jax.Array, *, axis: str, n: int) -> jax.Array:
    """`x` ([m, h]) summed over mesh axis `axis` of n devices, inside
    shard_map: one-shot when `supported`, else two-shot up to MAX_ROWS, else
    `lax.psum`. rank: this device's index on the axis, one int32 of any shape."""
    m, h = x.shape
    if supported(n, m, h, x.dtype):
        return one_shot_all_reduce(n, m, h, x.dtype)(rank.reshape(1), x)
    two_shot = _two_shot(n, m, h, x.dtype)
    if two_shot is not None:
        # meta = (n_valid, rank): every row is valid, the full-matrix path.
        meta = jnp.stack([jnp.int32(m), rank.reshape(()).astype(jnp.int32)])
        return two_shot(meta, x)
    return lax.psum(x, axis)
