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
"""Butterfly (recursive-doubling) all-reduce of a bf16 [m, h] partial over the
n = 2^k ranks of a 1-D mesh axis, for decode-sized payloads.

In step s every rank exchanges its whole running sum with the rank whose mesh
index differs in bit s, then adds the two in f32 and rounds to bf16. f32
addition is commutative, so both ends of an exchange hold the same bf16 value,
and after the last step every rank holds the same sum. That is log2(n)
dependent exchanges of the full partial, against 2 (n - 1) ring steps: the
fewest round trips, at more bytes, which is the right trade while a step's
latency outweighs its transfer. Mesh indices 2i and 2i + 1 should be the two
TensorCores of one chip, so the first exchange takes the die-to-die link.

The barrier semaphore gets one signal from each partner and from this rank at
entry, and is waited for all of them before the first remote copy, so every
partner's receive buffers are live. A partner can only signal its next call's
entry after it received this rank's data of the current one, which this rank
sends after its own wait, so signals never cross calls. The same holds against
the other kernels on collective id 0 in one program (the barrier semaphore is
the id's): the result depends on every rank, so once a rank has it, every rank
has passed this call's barrier. Every copy is waited before exit, so every
semaphore ends at 0.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
_MESH = pl.DeviceIdType.MESH


def supported(n: int, m: int, h: int, info) -> bool:
    """Whether a bf16 [m, h] partial over n ranks fits the kernel: n a power
    of two, whole bf16 row tiles and lane-aligned rows."""
    tile_rows = info.get_sublane_tiling(BF16)
    return (
        n >= 2
        and n & (n - 1) == 0
        and m >= tile_rows
        and m % tile_rows == 0
        and h % info.num_lanes == 0
    )


def _kernel(x_ref, out_ref, recv, part, send_sem, recv_sem, *, axis: str, n: int):
    steps = n.bit_length() - 1
    me = lax.axis_index(axis)
    partners = [lax.bitwise_xor(me, 1 << s) for s in range(steps)]
    barrier = pltpu.get_barrier_semaphore()
    for d in (me, *partners):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, steps + 1)
    sends = []
    src = x_ref
    for s, peer in enumerate(partners):
        copy = pltpu.make_async_remote_copy(
            src,
            recv.at[s],
            send_sem.at[s],
            recv_sem.at[s],
            device_id=(peer,),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
        pltpu.make_async_copy(recv.at[s], recv.at[s], recv_sem.at[s]).wait_recv()
        total = (src[...].astype(F32) + recv[s].astype(F32)).astype(BF16)
        if s + 1 < steps:
            part[s] = total
            src = part.at[s]
        else:
            out_ref[...] = total.astype(out_ref.dtype)
    for copy in sends:
        copy.wait_send()


def all_reduce_call(axis: str, n: int, m: int, h: int):
    """pallas_call(x bf16 [m, h]) -> x summed over the n ranks of mesh axis
    `axis`; call under shard_map over that axis. Check `supported` first."""
    steps = n.bit_length() - 1
    tile = m * h * 2
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_kernel, axis=axis, n=n),
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        in_specs=[vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((steps, m, h), BF16),
            pltpu.VMEM((max(steps - 1, 1), m, h), BF16),
            pltpu.SemaphoreType.DMA((steps,)),
            pltpu.SemaphoreType.DMA((steps,)),
        ],
        compiler_params=pltpu.CompilerParams(
            # in, out, the step buffers and two f32 temporaries, twice over
            vmem_limit_bytes=2 * tile * (2 * steps + 5),
            collective_id=COLLECTIVE_ID,
        ),
        name=f"butterfly_all_reduce-m_{m}-h_{h}-n_{n}",
    )


def selftest_inputs(n: int, m: int, h: int) -> np.ndarray:
    """[n, m, h] f32 partials of small integers, so every partial sum is exact
    in bf16 and the reduction is exact; they differ by rank, row and lane."""
    d = np.arange(n)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :]
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)


def selftest_ok(x: np.ndarray, out) -> bool:
    """One rank's check of an all-reduce of selftest_inputs."""
    return bool(np.array_equal(np.asarray(out, np.float32), x.sum(0)))
