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
# pyrefly: ignore-errors

# Provenance: copied from src/vllm_torchtpu/kernels/collectives/oneshot_all_gather.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""One-shot all-gather of a small block over one mesh axis.

Every rank writes its block straight into every peer's output by remote DMA,
one round after a barrier, instead of the multi-step collective XLA emits. For
payloads of a few KiB the collective costs its latency, not its bytes.
"""

import functools
import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Barrier semaphore id, shared with the tree's other Pallas collectives. One
# all-peers barrier per call suffices between calls of this kernel: a rank
# leaves only after every peer's block has landed. It assumes no other id-0
# Pallas collective runs right before it in the same program (one that lets a
# rank leave while a peer still waits on its barrier would need the double
# barrier of kernels/collectives/util.py).
COLLECTIVE_ID = 0
_VMEM_SLACK = 4 << 20


def _kernel(x_ref, o_ref, send_sems, recv_sems, *, axis: str, size: int):
    me = lax.axis_index(axis)
    # Every peer is inside this kernel (its output buffer is live) before any
    # rank writes into it.
    barrier = pltpu.get_barrier_semaphore()
    for d in range(1, size):
        pl.semaphore_signal(
            barrier,
            1,
            device_id=((me + d) % size,),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, size - 1)

    def copy(d, peer, slot):
        # Rank r sends to r + d with semaphore pair d: the block rank me - d
        # sends lands in slot me - d and signals recv_sems[d] here.
        return pltpu.make_async_remote_copy(
            x_ref,
            o_ref.at[slot],
            send_sems.at[d],
            recv_sems.at[d],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    for d in range(1, size):
        copy(d, (me + d) % size, me).start()
    o_ref[me] = x_ref[...]
    for d in range(1, size):
        copy(d, (me + d) % size, me).wait_send()
    for d in range(1, size):
        src = (me - d) % size
        copy(d, src, src).wait_recv()


def oneshot_all_gather(x: jax.Array, axis: str, size: int) -> jax.Array:
    """``x`` on each rank of mesh axis ``axis`` (``size`` ranks) -> [size, ...]
    in rank order, as ``lax.all_gather(x, axis)``. Call inside ``shard_map``;
    the block and the result are kept in VMEM (lanes padded to 128)."""
    rows = math.prod(x.shape[:-1])
    lanes = -(-x.shape[-1] // 128) * 128
    vmem = (size + 1) * rows * lanes * x.dtype.itemsize
    return pl.pallas_call(
        functools.partial(_kernel, axis=axis, size=size),
        out_shape=jax.ShapeDtypeStruct((size, *x.shape), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((size,)),
            pltpu.SemaphoreType.DMA((size,)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=max(32 << 20, vmem + _VMEM_SLACK),
        ),
    )(x)
