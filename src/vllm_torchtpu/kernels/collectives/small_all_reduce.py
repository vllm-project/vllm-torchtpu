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
"""Low-latency all-reduce of a small bf16 [m, h] tensor over a 1-D mesh.

A latency-bound all-reduce (a decode step's attention / GDN output projection,
[16, 4096] bf16 = 128 KiB per device) costs about 15 us as an XLA all-reduce
on a tpu7x 2x2x1 host. This kernel does it in one Pallas call with two
remote-DMA rounds:

  barrier   every rank signals the barrier semaphore of every rank (itself
            included) at entry and waits for n signals before its first remote
            copy, so every peer is inside the kernel and its buffers are live.
  scatter   rank r owns column chunk r ([m, h / n]); every rank DMAs chunk t
            of its partial, straight from HBM, into slot `me` of rank t's VMEM
            receive buffer (the own chunk by a local copy).
  reduce    the n slots are summed in f32 in slot (mesh) order and rounded to
            bf16 once, so the result does not depend on the rank and is at
            least as accurate as a bf16 ring.
  gather    every rank DMAs its reduced chunk into column chunk `me` of every
            rank's output (HBM), the own chunk by a local copy.

Each receive slot has its own semaphore indexed by sender, rank r's i-th copy
goes to rank (r + i) % n, and every send is waited before exit, so every
semaphore ends at 0. The protocol is the one of
kernels/experimental/moe_tp_decode/all_reduce.py without the row paths, reading
its operand from HBM and writing its result to HBM, so there is no VMEM
staging copy on either side.

A one-shot variant (every rank sends its whole partial to every peer, one
round) is slower on tpu7x for every size >= 16 rows: a remote DMA between
chips moves only ~40 GB/s per stream, so its 7x bytes outweigh the round it
saves.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
_MESH = pl.DeviceIdType.MESH
# VMEM: the receive slots and the reduced chunk ([n + 1, m, h / n] bf16, i.e.
# about (1 + 1 / n) m h bf16) plus the f32 sum; ask for 2x.
_VMEM_HEADROOM = 2.0
_VMEM_FLOOR = 16 << 20


def tile_rows() -> int:
    return pltpu.get_tpu_info().get_sublane_tiling(BF16)


def supported(n: int, m: int, h: int, dtype) -> bool:
    """Whether the kernel takes a [m, h] `dtype` operand over n ranks: bf16,
    lane-aligned column chunks and whole bf16 row tiles."""
    info = pltpu.get_tpu_info()
    return (
        jnp.dtype(dtype) == jnp.dtype(BF16)
        and n >= 2
        and h % n == 0
        and (h // n) % info.num_lanes == 0
        and m >= 1
        and m % info.get_sublane_tiling(BF16) == 0
    )


def vmem_limit_bytes(n: int, m: int, h: int) -> int:
    w = h // n
    need = (n + 1) * m * w * 2 + 2 * m * w * 4
    return max(int(need * _VMEM_HEADROOM), _VMEM_FLOOR)


def _cols(ref, t, w):
    return ref.at[:, pl.ds(pl.multiple_of(t * w, w), w)]


def scratch_shapes(n: int, m: int, w: int) -> list:
    """The kernel's scratch, in the order `start` and `finish` take it: the
    receive slots, the reduced chunk and the semaphores."""
    return [
        pltpu.VMEM((n, m, w), BF16),
        pltpu.VMEM((m, w), BF16),
        *[pltpu.SemaphoreType.DMA((n,)) for _ in range(4)],
        pltpu.SemaphoreType.DMA((2,)),
    ]


def start(me, x_ref, scratch, *, n, w):
    """Barrier, then the scatter of x_ref's column chunks (the protocol's
    first round). Returns what `finish` takes."""
    recv, _, rs_send, rs_recv, _, _, loc = scratch
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    own = pltpu.make_async_copy(_cols(x_ref, me, w), recv.at[me], loc.at[0])
    own.start()
    pl.semaphore_wait(barrier, n)

    scatter = []
    for step in range(1, n):
        t = lax.rem(me + step, n)
        copy = pltpu.make_async_remote_copy(
            _cols(x_ref, t, w),
            recv.at[me],
            rs_send.at[step],
            rs_recv.at[me],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        scatter.append(copy)
    return own, scatter


def device_chips(devices) -> tuple[int, ...] | None:
    """The chip of each of `devices` (an index per distinct `coords`), or
    None when a device does not report its coordinates."""
    coords = [getattr(d, "coords", None) for d in devices]
    if None in coords:
        return None
    index: dict[tuple[int, ...], int] = {}
    return tuple(index.setdefault(tuple(c), len(index)) for c in coords)


@functools.cache
def chip_routes(chips: tuple[int, ...]):
    """For ranks on chips of two TensorCores each (`chips[r]`, rank r's chip),
    per rank: its sibling (the chip's other rank), its counterparts (the
    rank of its core index on each other chip) and its sibling's
    counterparts; None for any other layout."""
    by_chip: dict[int, list[int]] = {}
    for r, c in enumerate(chips):
        by_chip.setdefault(c, []).append(r)
    groups = list(by_chip.values())
    if len(groups) < 2 or any(len(g) != 2 for g in groups):
        return None
    sib = [g[1 - g.index(r)] for r in range(len(chips)) for g in groups if r in g]
    core = [by_chip[chips[r]].index(r) for r in range(len(chips))]
    cps = [tuple(g[core[r]] for g in groups if r not in g) for r in range(len(chips))]
    return tuple(sib), tuple(cps), tuple(cps[sib[r]] for r in range(len(chips)))


def _pick(me, table):
    """table[me] for a static table, on the scalar unit."""
    v = table[0]
    for r in range(1, len(table)):
        v = jnp.where(me == r, table[r], v)
    return v


def _gather_by_chip(me, red, out_ref, scratch, routes, *, w):
    """The gather with each chunk crossing to each other chip once: to the
    rank of this rank's core index there, which forwards it to its sibling
    (half the inter-chip bytes of a copy to every rank). Every receive slot
    still gets one copy. Returns the sends."""
    _, _, _, _, ag_send, ag_recv, loc = scratch
    sib, cps, scps = routes
    sb = _pick(me, sib)
    cp = [_pick(me, [c[j] for c in cps]) for j in range(len(cps[0]))]
    scp = [_pick(me, [c[j] for c in scps]) for j in range(len(scps[0]))]
    own_ag = pltpu.make_async_copy(red, _cols(out_ref, me, w), loc.at[1])
    own_ag.start()
    sends = []
    for t in [sb, *cp]:
        copy = pltpu.make_async_remote_copy(
            red,
            _cols(out_ref, me, w),
            ag_send.at[1 + len(sends)],
            ag_recv.at[me],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    for o in cp:
        dst = _cols(out_ref, o, w)
        pltpu.make_async_copy(dst, dst, ag_recv.at[o]).wait_recv()
        copy = pltpu.make_async_remote_copy(
            dst,
            dst,
            ag_send.at[1 + len(sends)],
            ag_recv.at[o],
            device_id=(sb,),
            device_id_type=_MESH,
        )
        copy.start()
        sends.append(copy)
    own_ag.wait()
    for o in [sb, *scp]:
        dst = _cols(out_ref, o, w)
        pltpu.make_async_copy(dst, dst, ag_recv.at[o]).wait_recv()
    return sends


def finish(me, out_ref, scratch, started, *, n, w, chips=None):
    """Reduce this rank's chunk and gather every chunk into out_ref (HBM or
    VMEM) on every rank; returns once out_ref holds the sum. Given `chips`
    (each rank's chip) with two ranks per chip, the gather goes by chip
    (`_gather_by_chip`). Returns the sends, which must be waited before the
    kernel exits."""
    recv, red, _, rs_recv, ag_send, ag_recv, loc = scratch
    own, scatter = started
    acc = None
    for s in range(n):

        @pl.when(s == me)
        def _own():
            own.wait()

        @pl.when(s != me)
        def _peer():
            # Byte-exact wait: a local descriptor of the received view.
            pltpu.make_async_copy(recv.at[s], recv.at[s], rs_recv.at[s]).wait_recv()

        v = recv[s].astype(F32)
        acc = v if acc is None else acc + v
    red[...] = acc.astype(red.dtype)

    routes = None if chips is None else chip_routes(chips)
    if routes is not None:
        return (*scatter, *_gather_by_chip(me, red, out_ref, scratch, routes, w=w))
    own_ag = pltpu.make_async_copy(red, _cols(out_ref, me, w), loc.at[1])
    own_ag.start()
    gather = []
    for step in range(1, n):
        t = lax.rem(me + step, n)
        copy = pltpu.make_async_remote_copy(
            red,
            _cols(out_ref, me, w),
            ag_send.at[step],
            ag_recv.at[me],
            device_id=(t,),
            device_id_type=_MESH,
        )
        copy.start()
        gather.append(copy)
    own_ag.wait()
    for step in range(1, n):
        t = lax.rem(me + (n - step), n)
        dst = _cols(out_ref, t, w)
        pltpu.make_async_copy(dst, dst, ag_recv.at[t]).wait_recv()
    return (*scatter, *gather)


def _kernel(rank_ref, x_ref, out_ref, *scratch, n, w):
    me = rank_ref[0]
    sends = finish(me, out_ref, scratch, start(me, x_ref, scratch, n=n, w=w), n=n, w=w)
    for copy in sends:
        copy.wait_send()


def kernel_name(n: int, m: int, h: int) -> str:
    return f"small_all_reduce-m_{m}-h_{h}-n_{n}"


@functools.cache
def small_all_reduce_call(n: int, m: int, h: int):
    """pallas_call(rank int32 [1], x bf16 [m, h]) -> bf16 [m, h], the sum of x
    over the n ranks. Call under shard_map over the 1-D mesh of n ranks, with
    rank this device's index in it; every rank must make the same call."""
    if not supported(n, m, h, BF16):
        raise ValueError(f"{kernel_name(n, m, h)}: unsupported geometry")
    w = h // n
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        functools.partial(_kernel, n=n, w=w),
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm],
            out_specs=hbm,
            scratch_shapes=scratch_shapes(n, m, w),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes(n, m, h),
            # No has_side_effects: under torch_tpu's SPMD partitioner a
            # side-effecting custom call needs a sharding it does not get.
            collective_id=COLLECTIVE_ID,
        ),
        name=kernel_name(n, m, h),
    )


def all_reduce(x, rank, *, axis_name: str, n: int, max_bytes: int):
    """Per-rank body (inside shard_map): the sum of x over the mesh axis.

    The kernel serves operands of at most max_bytes whose row count rounds up
    to whole bf16 row tiles (rows are zero-padded, then sliced off); every
    other operand takes lax.psum. The choice depends on static shapes only, so
    every rank makes it alike."""
    m, h = x.shape
    tr = tile_rows()
    mp = -(-m // tr) * tr
    if mp * h * x.dtype.itemsize > max_bytes or not supported(n, mp, h, x.dtype):
        return lax.psum(x, axis_name)
    xp = x if mp == m else jnp.pad(x, ((0, mp - m), (0, 0)))
    out = small_all_reduce_call(n, mp, h)(rank.reshape((1,)).astype(jnp.int32), xp)
    return out if mp == m else out[:m]
