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
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/msa_dcp_gather.py
# at ff06e621b6 (D tree).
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

Given the group's chip layout (`chip_peers`: each rank's sibling core on its
chip, then its partner, the core of its own index, on every other chip), a
block crosses each chip boundary once: a rank sends its block to its sibling
and its partners, and forwards each partner's block to its sibling. Sending
every block to every rank straight crosses the chip links twice per block.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# The barrier semaphore of the one-shot MSA DCP collectives.
COLLECTIVE_ID = 0

GATHERS = ("rows", "shared", "cand", "q", "kvq", "skvq")


def token_ranges(spec: str) -> dict[str, tuple[int, int]]:
    """``{gather: (lo, hi)}`` of a ``dcp_pallas_gather`` spec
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
                f"dcp_pallas_gather={spec!r}: want "
                f"<gather>=<lo>-<hi> items, gather one of {GATHERS}"
            )
        ranges[name] = (int(lo), int(hi))
    return ranges


def routes(gather: str, num_tokens) -> bool:
    """Whether a step of `num_tokens` takes `all_gather` for `gather`
    (knob ``dcp_pallas_gather``, read when a program is traced)."""
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

    span = token_ranges(model_plan.value("dcp_pallas_gather")).get(gather)
    return span is not None and max(1, span[0]) <= num_tokens <= span[1]


@functools.cache
def _gather_call(
    shapes: tuple[tuple[int, ...], ...],
    dtypes: tuple,
    axis: str,
    dcp: int,
    interpret: bool,
    width: int = 0,
):
    """The gather of ``len(shapes)`` operands behind one entry barrier;
    `width` > 0: through the chip partners of a `chip_peers` table of that
    width (its rows follow the rank in the scalar-prefetch operand)."""
    n = len(shapes)
    # Send semaphores per operand: one per direct send, one per forward.
    sends_per = 2 * width - 1 if width else dcp

    def device(d):
        # The CPU interpreter's discharge of a remote DMA takes a bare index
        # on a 1-D mesh; TPU takes the named axis.
        return d if interpret else {axis: d}

    def kernel(meta_ref, *refs):
        x_refs, out_refs = refs[:n], refs[n : 2 * n]
        send_sem, recv_sem, local_sem = refs[2 * n :]
        me = meta_ref[0]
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

        def send(i, src_ref, src, slot, peer):
            # Block `src` of operand `i` into `peer`'s output; the peer waits
            # for it on the semaphore of `src`, whoever sends it.
            copy = pltpu.make_async_remote_copy(
                src_ref,
                out_refs[i].at[src],
                send_sem.at[i * sends_per + slot],
                recv_sem.at[i * dcp + src],
                device_id=device(peer),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            sends.append(copy)

        def wait_recv(i, src):
            block = out_refs[i].at[src]
            pltpu.make_async_copy(block, block, recv_sem.at[i * dcp + src]).wait_recv()

        def local_copies():
            locals_ = []
            for i in range(n):
                local = pltpu.make_async_copy(
                    x_refs[i], out_refs[i].at[me], local_sem.at[i]
                )
                local.start()
                locals_.append(local)
            for local in locals_:
                local.wait()

        if width:
            row = 1 + me * width
            sib = meta_ref[row]
            partners = [meta_ref[row + 1 + k] for k in range(width - 1)]
            sib_row = 1 + sib * width
            for k, peer in enumerate([*partners, sib]):
                for i in range(n):
                    send(i, x_refs[i], me, k, peer)
            local_copies()
            for k, src in enumerate(partners):
                for i in range(n):
                    wait_recv(i, src)
                    send(i, out_refs[i].at[src], src, width + k, sib)
            # The sibling's block, and its partners' that it forwards.
            for src in [sib] + [meta_ref[sib_row + 1 + k] for k in range(width - 1)]:
                for i in range(n):
                    wait_recv(i, src)
        else:
            for step in range(1, dcp):
                for i in range(n):
                    send(i, x_refs[i], me, step, lax.rem(me + step, dcp))
            local_copies()
            for step in range(1, dcp):
                src = lax.rem(me + dcp - step, dcp)
                for i in range(n):
                    wait_recv(i, src)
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
                pltpu.SemaphoreType.DMA((n * sends_per,)),
                pltpu.SemaphoreType.DMA((n * dcp,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((dcp, *shape), dtype)
            for shape, dtype in zip(shapes, dtypes)
        ],
        # Every copy started is waited for: no exit check of the semaphores.
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, disable_semaphore_checks=True
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_gather",
    )


def chip_layout_ok(devices) -> bool:
    """Whether `devices` (with ``.coords`` and ``.core_on_chip``) are the 8
    cores of 4 chips x 2 cores that `chip_peers` takes."""
    chips = {tuple(d.coords[:2]) for d in devices}
    cores = {(tuple(d.coords[:2]), int(d.core_on_chip)) for d in devices}
    return (
        len(devices) == 8
        and len(cores) == 8
        and len(chips) == 4
        and {k for _, k in cores} == {0, 1}
    )


def chip_peers(devices) -> np.ndarray:
    """int32 ``[8, 4]`` over the mesh order of the 8 cores of a 2x2x1
    (devices with ``.coords`` and ``.core_on_chip``): per rank its sibling,
    then its partners on the other chips, the diagonal chip first (chips in
    sorted (x, y) order, so the diagonal is position ``pos ^ 3``)."""
    if not chip_layout_ok(devices):
        raise ValueError("chip partners need 4 chips x 2 cores")
    chips = sorted({tuple(d.coords[:2]) for d in devices})
    index = {(tuple(d.coords[:2]), int(d.core_on_chip)): i for i, d in enumerate(devices)}
    rows = []
    for d in devices:
        chip, core = tuple(d.coords[:2]), int(d.core_on_chip)
        pos = chips.index(chip)
        partners = [index[(chips[pos ^ m], core)] for m in (3, 1, 2)]
        rows.append([index[(chip, 1 - core)], *partners])
    return np.asarray(rows, np.int32)


def all_gather(
    x: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    peers: np.ndarray | None = None,
    interpret: bool = False,
) -> jax.Array:
    """``jax.lax.all_gather(x, axis, axis=0)`` (``[dcp, *x.shape]``, rank
    order) inside a ``shard_map`` over `axis`; ``rank`` is this rank's index
    on `axis` (an int32 scalar or ``[1]``)."""
    return all_gather_many(
        (x,), rank, axis=axis, dcp=dcp, peers=peers, interpret=interpret
    )[0]


def all_gather_many(
    xs: tuple[jax.Array, ...],
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    peers: np.ndarray | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """`all_gather` of each of ``xs`` in one call: one entry barrier, every
    operand's copies in flight together. `peers` (`chip_peers`): through the
    chip partners."""
    meta = jnp.asarray(rank, jnp.int32).reshape(1)
    width = 0
    if peers is not None:
        if peers.shape[0] != dcp:
            raise ValueError(f"chip peers {peers.shape} of a {dcp}-rank group")
        width = peers.shape[1]
        meta = jnp.concatenate([meta, jnp.asarray(peers.reshape(-1), jnp.int32)])
    call = _gather_call(
        tuple(tuple(x.shape) for x in xs),
        tuple(x.dtype for x in xs),
        axis,
        dcp,
        interpret,
        width,
    )
    return tuple(call(meta, *xs))
