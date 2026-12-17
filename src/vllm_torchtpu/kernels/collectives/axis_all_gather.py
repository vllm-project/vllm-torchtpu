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

`tp_all_reduce.all_gather_small` is the same protocol on a 1-D mesh over the
whole TP world; this one takes the axis by name, so under a ``shard_map`` over
the full-world ``(lane, dcp)`` mesh (`distributed.dcp.get_or_create_dcp_mesh`)
it gathers within each lane's DCP group: peer ``j`` is the device at the same
lane coordinate and ``dcp`` coordinate ``j``. Its own collective id keeps its
barrier apart from the other remote-DMA kernels' (0: tp_all_reduce and the DCP
page exchange, 3: qar, 5: tp group exchange).

At decode sizes XLA's all-gather of a few KiB to a few hundred KiB costs about
6 us flat whatever the bytes (ICI latency); the MiniMax M3 DCP attention runs
three of them per layer (`msa_dcp_heads._dcp_attend`).
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Own barrier id: 7 is rows_all_to_all (TPU_MINIMAX_M3_SP_A2A_PALLAS) on this line,
# 11 the DCP-4 stage, 6 the draft pair merge (collective_id_audit).
COLLECTIVE_ID = 13
_MESH = pl.DeviceIdType.MESH


def _out_shape(shape: tuple[int, ...], n: int, axis: int, tiled: bool):
    if tiled:
        return shape[:axis] + (n * shape[axis],) + shape[axis + 1 :]
    return shape[:axis] + (n,) + shape[axis:]


@functools.cache
def _call(mesh_axis: str, n: int, parts: tuple, interpret: bool):
    """parts: ((shape, dtype, axis, tiled), ...) of the arrays one rank sends."""
    k = len(parts)

    def slot(ref, part, r):
        shape, _, axis, tiled = part
        if tiled:
            size = shape[axis]
            index = pl.ds(pl.multiple_of(r * size, size), size)
        else:
            index = r
        return ref.at[(slice(None),) * axis + (index,)]

    def kernel(rank_ref, *refs):
        x_refs, o_refs = refs[:k], refs[k : 2 * k]
        send_sem, recv_sem, local_sem = refs[2 * k :]
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(
                barrier, inc=1, device_id={mesh_axis: d}, device_id_type=_MESH
            )
        # Every peer has entered the call: its outputs are live.
        pl.semaphore_wait(barrier, n)
        sends = []
        for step in range(1, n):
            # Rank r's step-th copies go to rank (r + step) % n: no two ranks'
            # step-th copies share a target.
            target = lax.rem(me + step, n)
            for i, part in enumerate(parts):
                copy = pltpu.make_async_remote_copy(
                    x_refs[i],
                    slot(o_refs[i], part, me),
                    send_sem.at[i, step],
                    recv_sem.at[i, me],
                    device_id={mesh_axis: target},
                    device_id_type=_MESH,
                )
                copy.start()
                sends.append(copy)
        local = []
        for i, part in enumerate(parts):
            copy = pltpu.make_async_copy(
                x_refs[i], slot(o_refs[i], part, me), local_sem.at[i]
            )
            copy.start()
            local.append(copy)
        for copy in local:
            copy.wait()
        for step in range(1, n):
            src = lax.rem(me + n - step, n)
            for i, part in enumerate(parts):
                dst = slot(o_refs[i], part, src)
                pltpu.make_async_copy(dst, dst, recv_sem.at[i, src]).wait_recv()
        for copy in sends:
            copy.wait_send()

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    out_shape = tuple(
        jax.ShapeDtypeStruct(_out_shape(shape, n, axis, tiled), dtype)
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
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"axis_all_gather-k_{k}-n_{n}",
    )


def payload_bytes(x: jax.Array) -> int:
    """Bytes one rank sends to each peer for `x`."""
    return x.size * x.dtype.itemsize


def all_gather(
    xs,
    rank: jax.Array,
    mesh_axis: str,
    *,
    axes,
    tiled,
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
    return list(
        _call(mesh_axis, n, parts, interpret)(
            rank.reshape(1).astype(jax.numpy.int32), *xs
        )
    )
