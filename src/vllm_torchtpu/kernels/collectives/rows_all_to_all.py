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
"""All-to-all of large row blocks in HBM by direct remote DMAs.

Block j of every input [n, ...] goes to rank j; block r of every output is
what rank r sent. One barrier, then n - 1 remote copies per input started at
once (the DMA engines route them; the sibling core's on the package link,
the others over ICI) plus one local copy. The bytes move unchanged, so the
outputs equal XLA's all-to-all bit for bit.

XLA's TensorCore all-to-all of the SP o_proj heads (e4m3 [8, 1024, 1024],
7 MiB sent per rank) takes ~95 us per call in the served c32 prefill; this
one starts every copy at once and has no per-peer step.
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Distinct from the other collectives' ids so concurrent kernels don't share
# barrier semaphores.
COLLECTIVE_ID = 7
_MESH = pl.DeviceIdType.MESH


@functools.cache
def _call(n: int, shapes: tuple, interpret=None):
    """inputs of `shapes` ((shape, dtype) per input, leading dim n) -> same."""
    k = len(shapes)

    def kernel(rank_ref, *refs):
        xs, outs = refs[:k], refs[k:2 * k]
        send_sem, recv_sem, local_sem = refs[2 * k:]
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for dv in range(n):
            pl.semaphore_signal(barrier, 1, device_id=(dv,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        sends, locals_ = [], []
        for i in range(k):
            for step in range(1, n):
                j = lax.rem(me + step, n)
                copy = pltpu.make_async_remote_copy(
                    xs[i].at[j],
                    outs[i].at[me],
                    send_sem.at[i * n + step],
                    recv_sem.at[i * n + me],
                    device_id=(j,),
                    device_id_type=_MESH,
                )
                copy.start()
                sends.append(copy)
            local = pltpu.make_async_copy(xs[i].at[me], outs[i].at[me], local_sem.at[i])
            local.start()
            locals_.append(local)
        for i in range(k):
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(
                    outs[i].at[t], outs[i].at[t], recv_sem.at[i * n + t]
                ).wait_recv()
        for local in locals_:
            local.wait()
        for copy in sends:
            copy.wait_send()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(s, d) for s, d in shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm] * k,
            out_specs=[hbm] * k,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((k * n,)),
                pltpu.SemaphoreType.DMA((k * n,)),
                pltpu.SemaphoreType.DMA((k,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name="rows_all_to_all-" + "-".join(
            "x".join(map(str, s)) for s, _ in shapes
        ),
        **kw,
    )


def all_to_all(xs: tuple, rank: jax.Array, n: int, interpret=None) -> tuple:
    """Block j of each x in `xs` ([n, ...], any dtype) goes to mesh rank j; out
    block r is rank r's block for this rank. Call under shard_map over the
    1-D mesh; rank (int32, one element) is this device's mesh index."""
    for x in xs:
        if x.shape[0] != n:
            raise ValueError(f"leading dim {x.shape[0]} != {n} ranks")
    shapes = tuple((tuple(x.shape), x.dtype) for x in xs)
    return tuple(_call(n, shapes, interpret)(rank.reshape(1).astype(jax.numpy.int32), *xs))
