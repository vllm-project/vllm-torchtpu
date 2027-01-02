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
"""Shared ring topology, barrier semaphore, and VMEM scratch utilities for small
collectives."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
MESH = pl.DeviceIdType.MESH

# Barrier semaphore groups (pltpu.CompilerParams.collective_id) of the Pallas
# collectives that can run in one decode program; each needs its own. The fused
# EP MoE kernels use 0 and 3 (kernels/fused_moe/v3/layout.py); all_reduce.py
# lists the ids held elsewhere in the package.
ALL_REDUCE_COLLECTIVE_ID = 10
REDUCE_SCATTER_COLLECTIVE_ID = 12
MOE_LOWTOK_FUSED_COLLECTIVE_ID = 9


def peer(j, axis, dict_ids):
    """The device id of core ``j`` on ``axis``. A dict id names only that axis:
    JAX fills each other axis of the mesh with this core's own index, in the
    Mosaic lowering and in the interpreter."""
    return {axis: jnp.int32(j)} if dict_ids else (jnp.int32(j),)


def barrier(num_cores, axis, dict_ids):
    """Every core signals every core once, itself included, and waits for all.
    One per call suffices: a peer sends call k's data only after its own call-k
    barrier, and a core ends call k only after all that data has landed."""
    sem = pltpu.get_barrier_semaphore()
    for j in range(num_cores):
        pl.semaphore_signal(
            sem, 1, device_id=peer(j, axis, dict_ids), device_id_type=MESH
        )
    pl.semaphore_wait(sem, num_cores)


def wait_bytes_of(ref_slice, sem):
    """Block until ``sem`` has counted the bytes of ``ref_slice``."""
    pltpu.make_async_copy(ref_slice, ref_slice, sem).wait()


def push(src, dst, send_sem, recv_sem, j, axis, dict_ids):
    pltpu.make_async_remote_copy(
        src_ref=src,
        dst_ref=dst,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id=peer(j, axis, dict_ids),
        device_id_type=MESH,
    ).start()


def split_rank(refs, rank_operand, axis):
    """This core's index and the remaining refs."""
    if rank_operand:
        rank_ref, *refs = refs
        return rank_ref[0], refs
    return lax.axis_index(axis), refs


def sum_slots(slots, n):
    """Float32 sum over the leading axis of a VMEM ref, rounded once."""
    acc = slots[0].astype(jnp.float32)
    for j in range(1, n):
        acc = acc + slots[j].astype(jnp.float32)
    return acc


def xor_tree_sum(own, arrivals, n):
    """Float32 sum of ``own`` and ``arrivals[k]`` for k in range(n - 1), slot k
    holding the block of the peer at XOR offset k + 1 (core ``me ^ (k + 1)`` in
    the one-shot form), as a balanced tree: every node adds the same two sets of
    peers on every core, so all cores round to the same bits. ``n`` is a power
    of two."""
    assert n > 0 and n & (n - 1) == 0, n
    terms = [own.astype(jnp.float32)]
    terms += [arrivals[k].astype(jnp.float32) for k in range(n - 1)]
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] for i in range(0, len(terms), 2)]
    return terms[0]


def call(kernel, x, out_rows, rank, scratch, collective_id, name):
    rank_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] if rank is not None else []
    args = (() if rank is None else (rank.astype(jnp.int32),)) + (x,)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_rows, x.shape[1]), x.dtype),
        in_specs=[*rank_specs, pl.BlockSpec()],
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=name,
    )(*args)
