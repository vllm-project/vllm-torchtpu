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
"""All-gather of a small [m, w] block over the n ranks of a 1-D mesh axis.

XLA's TPU all-gather runs a ring of n - 1 dependent steps, which at a few KiB
per rank are all latency. Here every rank copies its block straight into slot
`me` of every peer's [n, m, w] output at once: one round of latency, at n - 1
times the bytes, the right trade while a step's latency outweighs its transfer.
The result is the same values as `lax.all_gather(x, axis)`.

The barrier semaphore gets one signal from every rank (this one included) and
is waited for all of them before the first remote copy, so every peer's output
buffer is live. A rank's result holds every rank's block, and a rank sends its
block only after its own barrier wait, so a rank that has finished this call
has seen every rank pass its barrier: its signals for a later call on the same
collective id cannot reach a rank still waiting here (the argument of
`butterfly_all_reduce`, whose collective id this kernel shares). Every copy is
waited before exit, so every semaphore ends at 0."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.butterfly_all_reduce import COLLECTIVE_ID

_MESH = pl.DeviceIdType.MESH
_LANES = 128
# Largest per-rank block the kernel takes: every rank sends n - 1 copies of it.
MAX_BLOCK_BYTES = 32 * 1024


def supported(n: int, m: int, w: int, dtype) -> bool:
    """Whether an [m, w] block of `dtype` over n ranks fits the kernel:
    lane-aligned rows of at most `MAX_BLOCK_BYTES`."""
    return (
        n >= 2
        and m >= 1
        and w % _LANES == 0
        and m * w * jnp.dtype(dtype).itemsize <= MAX_BLOCK_BYTES
    )


def _kernel(x_ref, out_ref, send_sem, recv_sem, *, axis: str, n: int):
    me = lax.axis_index(axis)
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, n)
    mine = out_ref.at[me]
    sends = []
    for k in range(1, n):
        copy = pltpu.make_async_remote_copy(
            x_ref,
            mine,
            send_sem.at[k - 1],
            recv_sem,
            device_id=(lax.rem(me + k, n),),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    mine[...] = x_ref[...]
    # DMA semaphores count bytes: one wait the size of n - 1 slots covers the
    # peers' copies (slot `me` is written locally).
    pltpu.make_async_copy(
        out_ref.at[pl.ds(0, n - 1)], out_ref.at[pl.ds(0, n - 1)], recv_sem
    ).wait_recv()
    for copy in sends:
        copy.wait_send()


def all_gather_call(axis: str, n: int, m: int, w: int, dtype):
    """pallas_call(x [m, w]) -> [n, m, w], slot i holding rank i's x, for the
    n ranks of mesh axis `axis`; call under shard_map over that axis. Check
    `supported` first."""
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
        name=f"small_all_gather-m_{m}-w_{w}-n_{n}",
    )
