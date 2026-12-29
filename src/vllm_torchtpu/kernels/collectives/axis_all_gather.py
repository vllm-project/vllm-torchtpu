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

It takes the axis by name, so under a ``shard_map`` over the full-world
``(lane, dcp)`` mesh (`distributed.dcp.get_or_create_dcp_mesh`) it gathers
within each lane's DCP group: peer ``j`` is the device at the same lane
coordinate and ``dcp`` coordinate ``j``. Its collective id (shared with
`axis_all_to_all` and `dcp_merge.dcp_exchange_merge`, which also leave only
after their receives and sends are done) keeps its barrier apart from the
tree's other remote-DMA kernels, which use ids 0, 3 to 5, 7 and 8.

At decode sizes an XLA all-gather of a few KiB to a few hundred KiB costs its
latency, not its bytes; the GQA DCP attention gathers its query heads with
this (`kernels/collectives/dcp_merge.py`).
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import valid_rows

# Collective ids must be disjoint across concurrent remote-DMA kernels:
# kernels that share an id share one barrier semaphore.
COLLECTIVE_ID = 9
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
    rows,
    has_peer_order: bool,
    interpret: bool,
    collective_id: int = COLLECTIVE_ID,
):
    """parts: ((shape, dtype, axis, tiled), ...) of the arrays one rank sends;
    rows: a `valid_rows.RowSpec` over them (and their slots), or None."""
    k = len(parts)

    def slot(ref, i, r, n_rows):
        shape, _, axis, tiled = parts[i]
        if tiled:
            size = shape[axis]
            index = pl.ds(pl.multiple_of(r * size, size), size)
        else:
            index = r
        view = ref.at[(slice(None),) * axis + (index,)]
        return valid_rows.view(view, rows and rows.axes[i], n_rows)

    def source(ref, i, n_rows):
        return valid_rows.view(ref, rows and rows.axes[i], n_rows)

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

        def gather(n_rows):
            sends = []
            for step in range(1, n):
                # Rank r's step-th copies go to rank (r + step) % n (or the
                # peer_order table, e.g. a Gray-code Hamiltonian cycle): no two
                # ranks' step-th copies share a target.
                target = (
                    meta_ref[2 + step - 1] if has_peer_order else lax.rem(me + step, n)
                )
                for i in range(k):
                    copy = pltpu.make_async_remote_copy(
                        source(x_refs[i], i, n_rows),
                        slot(o_refs[i], i, me, n_rows),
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
                    source(x_refs[i], i, n_rows),
                    slot(o_refs[i], i, me, n_rows),
                    local_sem.at[i],
                )
                copy.start()
                local.append(copy)
            for copy in local:
                copy.wait()
            for step in range(1, n):
                src = (
                    meta_ref[2 + (n - 1) + step - 1]
                    if has_peer_order
                    else lax.rem(me + n - step, n)
                )
                for i in range(k):
                    dst = slot(o_refs[i], i, src, n_rows)
                    pltpu.make_async_copy(dst, dst, recv_sem.at[i, src]).wait_recv()
            for copy in sends:
                copy.wait_send()

        valid_rows.for_valid_rows(rows, meta_ref[1], gather)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    # Outputs pinned to HBM, where the remote copies land: left to XLA, it
    # places them in VMEM and evicts them before a consumer that takes all of
    # VMEM (the RPA passes).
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
        name=(
            f"axis_all_gather-k_{k}-n_{n}"
            if collective_id == COLLECTIVE_ID
            else f"axis_all_gather-k_{k}-n_{n}-cid_{collective_id}"
        ),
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
    rows: valid_rows.RowSpec | None = None,
    n_valid: jax.Array | None = None,
    peer_targets: tuple[int, ...] | None = None,
    peer_srcs: tuple[int, ...] | None = None,
    collective_id: int = COLLECTIVE_ID,
    interpret: bool = False,
):
    """``[jax.lax.all_gather(x, mesh_axis, axis=a, tiled=t) for x, a, t in
    zip(xs, axes, tiled)]`` in one Pallas call. Call under a ``shard_map``
    over a mesh with axis `mesh_axis`; ``rank`` (int32, any shape of one
    element) is this device's index along it.

    With `rows` and `n_valid` (int32, one element, the same on every rank),
    only the first `n_valid` rows (rounded up, `valid_rows`) of each array
    move; the rest of each slot is unwritten."""
    xs = tuple(xs)
    n = jax.lax.axis_size(mesh_axis)
    parts = tuple(
        (tuple(x.shape), x.dtype, int(a), bool(t)) for x, a, t in zip(xs, axes, tiled)
    )
    if (rows is None) != (n_valid is None):
        raise ValueError("pass rows and n_valid together")
    if (peer_targets is None) != (peer_srcs is None):
        raise ValueError("pass peer_targets and peer_srcs together")
    has_peer_order = peer_targets is not None
    meta_elems = [
        jax.numpy.asarray(rank, jax.numpy.int32).reshape(()),
        jax.numpy.zeros((), jax.numpy.int32)
        if n_valid is None
        else jax.numpy.asarray(n_valid, jax.numpy.int32).reshape(()),
    ]
    if peer_targets is not None and peer_srcs is not None:
        if len(peer_targets) != n - 1 or len(peer_srcs) != n - 1:
            raise ValueError(
                f"peer_targets/peer_srcs must have length {n - 1}, got "
                f"{len(peer_targets)} and {len(peer_srcs)}"
            )
        meta_elems.extend(jax.numpy.int32(v) for v in peer_targets)
        meta_elems.extend(jax.numpy.int32(v) for v in peer_srcs)
    meta = jax.numpy.stack(meta_elems)
    return list(
        _call(mesh_axis, n, parts, rows, has_peer_order, interpret, collective_id)(
            meta, *xs
        )
    )
