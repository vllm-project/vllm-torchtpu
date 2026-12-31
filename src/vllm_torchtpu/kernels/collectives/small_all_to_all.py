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
"""All-to-all of small [n, m, w] blocks over the n ranks of a 1-D mesh axis.

Rank `me` copies its block `d` straight into slot `me` of rank `d`'s output,
all n - 1 copies at once: one round of latency, where XLA's TPU all-to-all
spends several. The result is `lax.all_to_all(x, axis, 0, 0, tiled=True)`
on `x.reshape(n * m, w)`, reshaped to [n, m, w].

The barrier and completion argument is `small_all_gather`'s, whose collective
id this kernel shares: every rank signals every rank's barrier and waits for
all n signals before its first remote copy, so every peer's output is live; a
rank leaves only after every peer's block has arrived, and a peer sends only
after its own barrier wait, so its signals for a later call cannot reach a
rank still waiting here. Every copy is waited before exit."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.butterfly_all_reduce import COLLECTIVE_ID

_MESH = pl.DeviceIdType.MESH
_LANES = 128
# Largest per-peer block: the whole [n, m, w] input and output sit in VMEM.
MAX_BLOCK_BYTES = 512 * 1024


def supported(n: int, m: int, w: int, dtype) -> bool:
    """Whether [n, m, w] blocks of `dtype` fit the kernel: lane-aligned rows,
    sublane-whole blocks and at most `MAX_BLOCK_BYTES` per block."""
    itemsize = jnp.dtype(dtype).itemsize
    return (
        n >= 2
        and m >= 1
        and m % (32 // itemsize) == 0
        and w % _LANES == 0
        and m * w * itemsize <= MAX_BLOCK_BYTES
    )


def _kernel(x_ref, out_ref, send_sem, recv_sem, *, axis: str, n: int):
    me = lax.axis_index(axis)
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, n)
    sends = []
    for k in range(1, n):
        dst = lax.rem(me + k, n)
        copy = pltpu.make_async_remote_copy(
            x_ref.at[dst],
            out_ref.at[me],
            send_sem.at[k - 1],
            recv_sem,
            device_id=(dst,),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    out_ref[me] = x_ref[me]
    # DMA semaphores count bytes: one wait the size of n - 1 blocks covers the
    # peers' copies (block `me` is written locally).
    pltpu.make_async_copy(
        out_ref.at[pl.ds(0, n - 1)], out_ref.at[pl.ds(0, n - 1)], recv_sem
    ).wait_recv()
    for copy in sends:
        copy.wait_send()


def all_to_all_call(axis: str, n: int, m: int, w: int, dtype):
    """pallas_call(x [n, m, w]) -> [n, m, w], slot s holding rank s's block
    `me`, for the n ranks of mesh axis `axis`; call under shard_map over that
    axis. Check `supported` first."""
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_kernel, axis=axis, n=n),
        out_shape=jax.ShapeDtypeStruct((n, m, w), dtype),
        in_specs=[vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((n - 1,)),
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name=f"small_all_to_all-m_{m}-w_{w}-n_{n}-{jnp.dtype(dtype).name}",
    )
