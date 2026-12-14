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
"""All-reduce of a small bf16 [rows, hidden] block over one mesh axis by
recursive doubling, as one Pallas kernel.

After a handshake with its round partners, round j sends the running sum to
peer me ^ 2^j by remote DMA and adds the block that peer sent: log2(n) rounds,
where XLA's ring all-reduce takes 2 (n - 1) dependent steps. At decode sizes
(tens of KiB) the collective costs its latency, not its bytes. Each round adds
in f32 and rounds to bf16; both ranks of a pair add the same two values, so
every rank ends with the same bits and the result stays replicated.

Measured on tpu7x, 4 ranks (2 chips x 2 TensorCores), [rows, 2048] bf16, per
call in a chain of dependent calls: 6.0 / 7.3 / 10.5 / 16.8 us at 16 / 32 /
64 / 128 rows, against XLA's 10.5 / 11.2 / 12.9 / 15.5 us.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Barrier semaphore id. Every Pallas kernel compiled with the same id in one
# program shares one barrier semaphore; 0, 3, 4 and 5 are taken by the MoE and
# DeepSeek-V4 kernels, any of which can share a forward pass with this one.
COLLECTIVE_ID = 6
_MESH = pl.DeviceIdType.MESH
_BF16_TILE_ROWS = 16
_LANES = 128
# Largest block per rank the kernel beats XLA's all-reduce on: 256 KiB is
# [64, 2048] bf16, -19% in the chain above; at [128, 2048] it loses by 9%.
MAX_BYTES = 256 * 1024


def supports_ranks(num_ranks: int) -> bool:
    """Whether the kernel runs over num_ranks ranks: a power of two, so that
    the XOR peers of every round exist."""
    return num_ranks >= 2 and num_ranks & (num_ranks - 1) == 0


def supported(num_ranks: int, rows: int, hidden: int, dtype) -> bool:
    """Whether the kernel takes a [rows, hidden] block of `dtype` (a JAX
    dtype) over num_ranks ranks: whole bf16 tiles."""
    return (
        supports_ranks(num_ranks)
        and jnp.dtype(dtype) == jnp.bfloat16
        and rows > 0
        and rows % _BF16_TILE_ROWS == 0
        and hidden % _LANES == 0
    )


def _kernel(rank_ref, x_ref, o_ref, partials, slots, send_sems, recv_sems, *, n):
    me = rank_ref[0]
    rounds = n.bit_length() - 1
    # Each round's partner is inside this kernel (its slots are live) before
    # this rank writes into them, and only the partners: a late non-partner
    # does not hold up round 0. A partner signals call k + 1 only after this
    # rank's call-k block reached it, which this rank sends after its own
    # call-k wait, so that wait counts call-k signals only.
    barrier = pltpu.get_barrier_semaphore()
    for j in range(rounds):
        pl.semaphore_signal(
            barrier, 1, device_id=(me ^ (1 << j),), device_id_type=_MESH
        )
    pl.semaphore_wait(barrier, rounds)
    src = x_ref
    copies = []
    for j in range(rounds):
        copy = pltpu.make_async_remote_copy(
            src,
            slots.at[j],
            send_sems.at[j],
            recv_sems.at[j],
            device_id=(me ^ (1 << j),),
            device_id_type=_MESH,
        )
        copy.start()
        copy.wait_recv()
        copies.append(copy)
        dst = o_ref if j == rounds - 1 else partials.at[j]
        total = src[...].astype(jnp.float32) + slots[j].astype(jnp.float32)
        dst[...] = total.astype(dst.dtype)
        src = dst
    for copy in copies:
        copy.wait_send()


def takes(num_ranks: int, rows: int, hidden: int, dtype) -> bool:
    """Whether a [rows, hidden] block is better served by this kernel than by
    XLA's all-reduce: supported, and at most MAX_BYTES."""
    return (
        supported(num_ranks, rows, hidden, dtype)
        and rows * hidden * jnp.dtype(dtype).itemsize <= MAX_BYTES
    )


def small_all_reduce(x: jax.Array, rank: jax.Array, *, num_ranks: int) -> jax.Array:
    """The sum of ``x`` ([rows, hidden] bf16) over the ``num_ranks`` ranks of
    the 1-D mesh this runs under (inside ``shard_map``). ``rank``: this rank's
    mesh index as int32 data (any shape of one element); the mesh must be in
    ascending device-id order."""
    rows, hidden = x.shape
    if not supported(num_ranks, rows, hidden, x.dtype):
        raise ValueError(
            f"small_all_reduce of {x.dtype}[{rows}, {hidden}] over {num_ranks} "
            "ranks needs bf16, a power-of-two rank count and whole bf16 tiles"
        )
    rounds = num_ranks.bit_length() - 1
    block = rows * hidden * x.dtype.itemsize
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_kernel, n=num_ranks),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((max(rounds - 1, 1), rows, hidden), x.dtype),
            pltpu.VMEM((rounds, rows, hidden), x.dtype),
            pltpu.SemaphoreType.DMA((rounds,)),
            pltpu.SemaphoreType.DMA((rounds,)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            # In, out, the slots and partials, and the f32 sums.
            vmem_limit_bytes=max(32 << 20, (2 * rounds + 6) * block),
        ),
        name=f"small_all_reduce-r{rows}-h{hidden}-n{num_ranks}",
    )(rank.reshape(1).astype(jnp.int32), x)
