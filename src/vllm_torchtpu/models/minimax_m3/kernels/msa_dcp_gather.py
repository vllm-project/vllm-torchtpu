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
"""A one-shot all-gather over a mesh axis on the TensorCore, in the input's
own dtype and layout: behind one entry barrier, every rank copies its block
from HBM straight into every peer's output by remote DMA, all peers in flight
at once.

The MSA DCP decode gathers (K/V rows, candidates, small query gathers) move
tens to hundreds of KiB per rank. At 8 ranks of a 2x2x1, XLA's TensorCore
all-gather costs 10-12 us per call there whatever the payload, this gather
4.8 us plus ~10 us per MiB of output (j-a35cdc6b, standalone loop). In a
decode step it wins only while no SparseCore all-gather (the layer's query
gather, from 1 MiB) runs beside it: its 7 DMAs in flight slow down more under
that traffic than XLA's gather does.

`all_to_all` is the same one-shot call for an all-to-all: each rank's block
``d`` goes straight to rank ``d``.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_COLLECTIVE_ID = 0

GATHERS = ("rows", "shared", "cand", "q", "kvq")


def token_ranges(spec: str) -> dict[str, tuple[int, int]]:
    """``{gather: (lo, hi)}`` of a TPU_MINIMAX_M3_DCP_PALLAS_GATHER spec
    (``"rows=352-512,q=1-48"``)."""
    ranges = {}
    for item in filter(None, (x.strip() for x in spec.split(","))):
        name, _, span = (x.strip() for x in item.partition("="))
        lo, _, hi = (x.strip() for x in span.partition("-"))
        if (
            name not in GATHERS
            or name in ranges
            or not lo.isdigit()
            or not hi.isdigit()
            or int(lo) > int(hi)
        ):
            raise ValueError(
                f"TPU_MINIMAX_M3_DCP_PALLAS_GATHER={spec!r}: want "
                f"<gather>=<lo>-<hi> items, gather one of {GATHERS}"
            )
        ranges[name] = (int(lo), int(hi))
    return ranges


def routes(gather: str, num_tokens) -> bool:
    """Whether a step of `num_tokens` takes `all_gather` for `gather`
    (TPU_MINIMAX_M3_DCP_PALLAS_GATHER, read when a program is traced)."""
    from vllm_torchtpu import envs

    span = token_ranges(envs.TPU_MINIMAX_M3_DCP_PALLAS_GATHER).get(gather)
    return span is not None and max(1, span[0]) <= num_tokens <= span[1]


@functools.cache
def _gather_call(
    shapes: tuple[tuple[int, ...], ...],
    dtypes: tuple,
    axis: str,
    dcp: int,
    interpret: bool,
):
    """The gather of ``len(shapes)`` operands behind one entry barrier."""
    n = len(shapes)

    def device(d):
        # The CPU interpreter's discharge of a remote DMA takes a bare index
        # on a 1-D mesh; TPU takes the named axis.
        return d if interpret else {axis: d}

    def kernel(rank_ref, *refs):
        x_refs, out_refs = refs[:n], refs[n : 2 * n]
        send_sem, recv_sem, local_sem = refs[2 * n :]
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id=device(jnp.int32(d)),
                device_id_type=pl.DeviceIdType.MESH,
            )
        # Every rank has entered the call: its output buffers are live.
        pl.semaphore_wait(barrier, dcp)
        sends = []
        for step in range(1, dcp):
            for i in range(n):
                copy = pltpu.make_async_remote_copy(
                    x_refs[i],
                    out_refs[i].at[me],
                    send_sem.at[i * dcp + step],
                    recv_sem.at[i * dcp + me],
                    device_id=device(lax.rem(me + step, dcp)),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                sends.append(copy)
        locals_ = []
        for i in range(n):
            local = pltpu.make_async_copy(
                x_refs[i], out_refs[i].at[me], local_sem.at[i]
            )
            local.start()
            locals_.append(local)
        for local in locals_:
            local.wait()
        for step in range(1, dcp):
            src = lax.rem(me + dcp - step, dcp)
            for i in range(n):
                pltpu.make_async_copy(
                    out_refs[i].at[src], out_refs[i].at[src], recv_sem.at[i * dcp + src]
                ).wait_recv()
        for copy in sends:
            copy.wait_send()

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_spec] * n,
            out_specs=[any_spec] * n,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((n * dcp,)),
                pltpu.SemaphoreType.DMA((n * dcp,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((dcp, *shape), dtype)
            for shape, dtype in zip(shapes, dtypes)
        ],
        compiler_params=pltpu.CompilerParams(collective_id=_COLLECTIVE_ID),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_gather",
    )


def all_gather(
    x: jax.Array, rank: jax.Array, *, axis: str, dcp: int, interpret: bool = False
) -> jax.Array:
    """``jax.lax.all_gather(x, axis, axis=0)`` (``[dcp, *x.shape]``, rank
    order) inside a ``shard_map`` over `axis`; ``rank`` is this rank's index
    on `axis` (an int32 scalar or ``[1]``)."""
    return all_gather_many((x,), rank, axis=axis, dcp=dcp, interpret=interpret)[0]


def all_gather_many(
    xs: tuple[jax.Array, ...],
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """`all_gather` of each of ``xs`` in one call: one entry barrier, every
    operand's copies in flight together."""
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    call = _gather_call(
        tuple(tuple(x.shape) for x in xs),
        tuple(x.dtype for x in xs),
        axis,
        dcp,
        interpret,
    )
    return tuple(call(rank, *xs))


@functools.cache
def _all_to_all_call(
    shape: tuple[int, ...], dtype, axis: str, dcp: int, interpret: bool
):
    def device(d):
        return d if interpret else {axis: d}

    def kernel(rank_ref, x_ref, out_ref, send_sem, recv_sem, local_sem):
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id=device(jnp.int32(d)),
                device_id_type=pl.DeviceIdType.MESH,
            )
        # Every rank has entered the call: its output buffer is live.
        pl.semaphore_wait(barrier, dcp)
        sends = []
        for step in range(1, dcp):
            dst = lax.rem(me + step, dcp)
            copy = pltpu.make_async_remote_copy(
                x_ref.at[dst],
                out_ref.at[me],
                send_sem.at[step],
                recv_sem.at[me],
                device_id=device(dst),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            sends.append(copy)
        local = pltpu.make_async_copy(x_ref.at[me], out_ref.at[me], local_sem)
        local.start()
        local.wait()
        for step in range(1, dcp):
            src = lax.rem(me + dcp - step, dcp)
            pltpu.make_async_copy(
                out_ref.at[src], out_ref.at[src], recv_sem.at[src]
            ).wait_recv()
        for copy in sends:
            copy.wait_send()

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_spec],
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((dcp,)),
                pltpu.SemaphoreType.DMA((dcp,)),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
        compiler_params=pltpu.CompilerParams(collective_id=_COLLECTIVE_ID),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_all_to_all",
    )


def all_to_all(
    x: jax.Array, rank: jax.Array, *, axis: str, dcp: int, interpret: bool = False
) -> jax.Array:
    """``jax.lax.all_to_all(x, axis, 0, 0, tiled=True)`` of ``x [dcp, ...]``
    (block ``d`` goes to rank ``d``; ``out[s]`` is rank ``s``'s block for
    this rank) inside a ``shard_map`` over `axis`, as one call: one entry
    barrier, every block's remote copy in flight together."""
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    return _all_to_all_call(tuple(x.shape), x.dtype, axis, dcp, interpret)(rank, x)
