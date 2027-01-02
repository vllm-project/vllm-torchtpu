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
"""Latency-bound all-gather of a few small arrays over one named mesh axis.

One Pallas call per batch of arrays: a barrier among the axis's n ranks (every
peer's outputs are live), then every rank copies each of its arrays straight
from HBM into its own slot of every peer's output by remote DMA (all copies in
flight at once), copies them into its own slot locally, and waits for the
n - 1 copies it receives. One round, no staging through VMEM; the outputs are
`jax.lax.all_gather`'s, bit for bit (a gather only moves bytes).

It takes the axis by name under a ``shard_map`` so peers along `mesh_axis`
exchange slots directly by mesh coordinate. Called by
`distributed.narrow_tp_all_gather` with `collective_id=26`, keeping its barrier
isolated from the tree's other remote-DMA collectives (ids 0 and 3 to 5).
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Collective ids must be disjoint across concurrent remote-DMA kernels:
# kernels that share an id share one barrier semaphore.
_MESH = pl.DeviceIdType.MESH


def _out_shape(shape: tuple[int, ...], n: int, axis: int, tiled: bool):
    if tiled:
        return shape[:axis] + (n * shape[axis],) + shape[axis + 1 :]
    return shape[:axis] + (n,) + shape[axis:]


@functools.cache
def _call(
    mesh_axis: str,
    n: int,
    parts: tuple,
    interpret: bool,
    collective_id: int,
):
    """parts: ((shape, dtype, axis, tiled), ...) of the arrays one rank sends."""
    k = len(parts)

    def slot(ref, i, r):
        shape, _, axis, tiled = parts[i]
        if tiled:
            size = shape[axis]
            index = pl.ds(pl.multiple_of(r * size, size), size)
        else:
            index = r
        return ref.at[(slice(None),) * axis + (index,)]

    def kernel(meta_ref, *refs):
        x_refs, o_refs = refs[:k], refs[k : 2 * k]
        send_sem, recv_sem, local_sem = refs[2 * k :]
        me = meta_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(
                barrier, inc=1, device_id={mesh_axis: d}, device_id_type=_MESH
            )
        # Every peer has entered the call: its outputs are live.
        pl.semaphore_wait(barrier, n)

        sends = []
        for step in range(1, n):
            target = lax.rem(me + step, n)
            for i in range(k):
                copy = pltpu.make_async_remote_copy(
                    x_refs[i],
                    slot(o_refs[i], i, me),
                    send_sem.at[i, step],
                    recv_sem.at[i, me],
                    device_id={mesh_axis: target},
                    device_id_type=_MESH,
                )
                copy.start()
                sends.append(copy)
        local = []
        for i in range(k):
            copy = pltpu.make_async_copy(
                x_refs[i],
                slot(o_refs[i], i, me),
                local_sem.at[i],
            )
            copy.start()
            local.append(copy)
        for copy in local:
            copy.wait()
        for step in range(1, n):
            src = lax.rem(me + n - step, n)
            for i in range(k):
                dst = slot(o_refs[i], i, src)
                pltpu.make_async_copy(dst, dst, recv_sem.at[i, src]).wait_recv()
        for copy in sends:
            copy.wait_send()

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    # Outputs pinned to HBM, where the remote copies land: left to XLA, it
    # places them in VMEM and evicts them before a consumer that takes all of
    # VMEM.
    out_shape = tuple(
        pltpu.HBM(_out_shape(shape, n, axis, tiled), dtype)
        for shape, dtype, axis, tiled in parts
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_spec] * k,
            out_specs=tuple([any_spec] * k),
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((k, n)),
                pltpu.SemaphoreType.DMA((k, n)),
                pltpu.SemaphoreType.DMA((k,)),
            ],
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"axis_all_gather-k_{k}-n_{n}-cid_{collective_id}",
    )


def all_gather(
    xs,
    rank: jax.Array,
    mesh_axis: str,
    *,
    axes,
    tiled,
    collective_id: int,
    interpret: bool = False,
):
    """``[jax.lax.all_gather(x, mesh_axis, axis=a, tiled=t) for x, a, t in
    zip(xs, axes, tiled)]`` in one Pallas call. Call under a ``shard_map``
    over a mesh with axis `mesh_axis`; ``rank`` (int32, any shape of one
    element) is this device's index along it."""
    xs = tuple(xs)
    n = jax.lax.axis_size(mesh_axis)
    parts = tuple(
        (tuple(x.shape), x.dtype, int(a), bool(t)) for x, a, t in zip(xs, axes, tiled)
    )
    meta = jax.numpy.stack([jax.numpy.asarray(rank, jax.numpy.int32).reshape(())])
    return list(_call(mesh_axis, n, parts, interpret, collective_id)(meta, *xs))
