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
"""Latency-bound all-to-all of a few small arrays over one named mesh axis.

The exchange counterpart of `axis_all_gather`, with the same protocol: one
Pallas call per batch of arrays, a barrier among the axis's n ranks (every
peer's outputs are live), then every rank copies block ``t`` of each array
straight from HBM into slot ``me`` of rank ``t``'s output by remote DMA (all
copies in flight at once), copies its own block locally, and waits for the
n - 1 copies it receives. One round, no staging through VMEM; the outputs are
``jax.lax.all_to_all(x, axis, split_axis=a, concat_axis=a, tiled=True)``'s,
bit for bit (an exchange only moves bytes).

Under a ``shard_map`` over the full-world ``(lane, dcp)`` mesh
(`distributed.dcp.get_or_create_dcp_mesh`) it exchanges within each lane's
DCP group, as `axis_all_gather` does. It shares that kernel's collective id:
two calls in a row are safe because a rank leaves only after every peer's
blocks have landed in it and its own sends have completed, so no rank can
signal a later call's barrier while a peer still waits in an earlier one's.

`dcp_merge.dcp_exchange_merge` runs this protocol inline, with the receive
buffers in VMEM and work between the copies' start and their waits: a fix
here must be made there too.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import axis_all_gather, valid_rows

COLLECTIVE_ID = axis_all_gather.COLLECTIVE_ID
_MESH = pl.DeviceIdType.MESH


@functools.cache
def _call(mesh_axis: str, n: int, parts: tuple, rows, interpret: bool):
    """parts: ((shape, dtype, axis), ...) of the arrays one rank sends, each
    split into n blocks along `axis`; rows: a `valid_rows.RowSpec` over the
    blocks, or None."""
    k = len(parts)

    def block(ref, i, r, n_rows):
        shape, _, axis = parts[i]
        size = shape[axis] // n
        index = pl.ds(pl.multiple_of(r * size, size), size)
        view = ref.at[(slice(None),) * axis + (index,)]
        return valid_rows.view(view, rows and rows.axes[i], n_rows)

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

        def exchange(n_rows):
            sends = []
            for step in range(1, n):
                # Rank r's step-th copies go to rank (r + step) % n: no two
                # ranks' step-th copies share a target.
                target = lax.rem(me + step, n)
                for i in range(k):
                    copy = pltpu.make_async_remote_copy(
                        block(x_refs[i], i, target, n_rows),
                        block(o_refs[i], i, me, n_rows),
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
                    block(x_refs[i], i, me, n_rows),
                    block(o_refs[i], i, me, n_rows),
                    local_sem.at[i],
                )
                copy.start()
                local.append(copy)
            for copy in local:
                copy.wait()
            for step in range(1, n):
                src = lax.rem(me + n - step, n)
                for i in range(k):
                    dst = block(o_refs[i], i, src, n_rows)
                    pltpu.make_async_copy(dst, dst, recv_sem.at[i, src]).wait_recv()
            for copy in sends:
                copy.wait_send()

        valid_rows.for_valid_rows(rows, meta_ref[1], exchange)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    out_shape = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype, _ in parts)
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
        name=f"axis_all_to_all-k_{k}-n_{n}",
    )


def all_to_all(
    xs,
    rank: jax.Array,
    mesh_axis: str,
    *,
    axes,
    rows: valid_rows.RowSpec | None = None,
    n_valid: jax.Array | None = None,
    interpret: bool = False,
):
    """``[jax.lax.all_to_all(x, mesh_axis, a, a, tiled=True) for x, a in
    zip(xs, axes)]`` in one Pallas call: block ``t`` of ``x`` along ``a`` goes
    to rank ``t``, and block ``r`` of the result came from rank ``r``. Call
    under a ``shard_map`` over a mesh with axis `mesh_axis`; ``rank`` (int32,
    any shape of one element) is this device's index along it.

    With `rows` and `n_valid` (int32, one element, the same on every rank),
    only the first `n_valid` rows (rounded up, `valid_rows`) of each block
    move; the rest of the result is unwritten."""
    xs = tuple(xs)
    n = jax.lax.axis_size(mesh_axis)
    parts = tuple((tuple(x.shape), x.dtype, int(a)) for x, a in zip(xs, axes))
    for shape, _, a in parts:
        if shape[a] % n:
            raise ValueError(f"axis {a} of {shape} does not split into {n} blocks")
    if (rows is None) != (n_valid is None):
        raise ValueError("pass rows and n_valid together")
    meta = jnp.stack(
        [
            jnp.asarray(rank, jnp.int32).reshape(()),
            jnp.zeros((), jnp.int32)
            if n_valid is None
            else jnp.asarray(n_valid, jnp.int32).reshape(()),
        ]
    )
    return list(_call(mesh_axis, n, parts, rows, interpret)(meta, *xs))
