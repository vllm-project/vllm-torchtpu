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
"""Latency-bound all-reduce of a small bf16 tensor over the n ranks of a 1-D mesh.

One Pallas call: a barrier (every peer's scratch is live), a reduce-scatter of
n column chunks [m, h / n] (rank r owns chunk r), an f32 sum of the n slots in
rank order rounded to bf16, and an all-gather of the owned chunk into every
peer's output. Every rank gets the same bits. Rank r's i-th copy goes to rank
(r + i) % n, so no two ranks' i-th copies share a target.

`all_reduce` takes any bf16 [rows, hidden] and runs the kernel on a [16 k, w]
view of it (rows padded with zeros when the view needs it): at decode sizes the
data is latency bound, and the 16-row bf16 tile of the narrowest view moves
the fewest tiles per copy. On a tpu7x 2x2x1 (8 TensorCores) it all-reduces
bf16[8, 6144] in 8.3 us against 14.6 us for XLA's TensorCore all-reduce, and
bf16[24, 6144] in 12.1 us against 18.3 us; at 64 rows the two meet.

kernels/experimental/moe_tp_decode/all_reduce.py runs the same protocol as a
fused kernel's epilogue (row paths by n_valid, the own chunk by local DMA);
its `standalone` on the same views takes 9.0 us at 8 rows and 12.7 at 24, so
this unfused call keeps its own, leaner body.
"""

import dataclasses
import functools
import math
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
# `group_exchange`'s barrier: only a group's members signal it, so a rank of
# another group running ahead into a TP-wide kernel cannot complete its count.
GROUP_COLLECTIVE_ID = 5
_MESH = pl.DeviceIdType.MESH
# MKB_AR_XOR=1 (default off; read at trace time through XOR_ORDER[0]): the n - 1 remote copies of one exchange
# round (this flat all-reduce's reduce-scatter and all-gather, group_exchange, Kernel A's flat all-reduces) are
# issued to peer me ^ m for m = n - 1, ..., 1 instead of (me + step) % n. With the tpu7x mesh order (index =
# 2 * chip + core, chips in sorted (x, y) order) the diagonal chip's two cores (two ICI hops) go first, the
# sibling core (on-package link) last. Each m is a permutation of the ranks, so no two ranks' k-th copies share
# a target (the property (me + step) % n has). Only the issue order changes: the receive order, the semaphore per
# source and the rank-order f32 sum stay, so the bits are the same. n must be a power of two (else the default).
XOR_ORDER = [os.environ.get("MKB_AR_XOR", "0") == "1"]


def xor_on(n: int) -> bool:
    """Whether rounds over n ranks take the XOR issue order (MKB_AR_XOR and n a power of two > 1)."""
    return bool(XOR_ORDER[0]) and n > 1 and n & (n - 1) == 0


def send_order(me, n: int):
    """The n - 1 sends of one round: [(send semaphore slot, peer)] in issue order. Default (me + s) % n on slot
    s; under xor_on(n) me ^ m on slot m for m = n - 1 .. 1. Slots are distinct and in 1..n-1 either way."""
    if xor_on(n):
        return [(m, jnp.bitwise_xor(me, m)) for m in range(n - 1, 0, -1)]
    return [(s, lax.rem(me + s, n)) for s in range(1, n)]


def send_at(i, me, n: int):
    """send_order's i-th entry for a traced i in [0, n); i = n - 1 gives (an unused slot, me): a loop over
    i in [0, n) visits the n - 1 peers in issue order, then this rank's own index."""
    if xor_on(n):
        m = n - 1 - i
        return m, jnp.bitwise_xor(me, m)
    return i + 1, lax.rem(me + i + 1, n)


_TILE_ROWS = 16  # bf16 sublane tiling
_LANES = 128
# Input, output and the n receive slots live in VMEM: ~3x the view.
MAX_VIEW_BYTES = 4 << 20
# `cost_estimate`: tp_all_reduce_hier's fitted duration model and the tpu7x
# bf16 MXU rate per TensorCore that XLA converts flops to time at.
_EST_FIXED_US = 8.0
_EST_US_PER_MIB = 12.5
_PEAK_FLOPS_PER_US = 1.155e9


def view_shape(rows: int, hidden: int, n: int) -> tuple[int, int, int]:
    """(padded rows, view rows, view width) for an all-reduce of [rows, hidden]
    over n ranks: the view is [16, w] with w a multiple of n lanes, the rows
    padded with zeros to the fewest that allow it."""
    quantum = _TILE_ROWS * n * _LANES
    step = quantum // math.gcd(hidden, quantum)
    padded = -(-rows // step) * step
    return padded, _TILE_ROWS, padded * hidden // _TILE_ROWS


def view_bytes(rows: int, hidden: int, n: int) -> int:
    _, m, w = view_shape(rows, hidden, n)
    return m * w * jnp.dtype(BF16).itemsize


def cost_estimate(view_bytes: int) -> pl.CostEstimate:
    """The call's expected duration as XLA should see it, stated as flops (XLA
    times a custom call by its flops alone): tp_all_reduce_hier's fitted
    8 us + 12.5 us/MiB at the bf16 MXU rate per TensorCore. Without it the call
    looks free, and memory-space assignment does not start a prefetch across
    it (decode at 24 rows: the next layer's 9 MiB fp8 QKV weight copy runs
    exposed at the layer start, 3.7 us)."""
    us = _EST_FIXED_US + _EST_US_PER_MIB * view_bytes / (1 << 20)
    return pl.CostEstimate(
        flops=int(us * _PEAK_FLOPS_PER_US),
        transcendentals=0,
        bytes_accessed=2 * view_bytes,
    )


@dataclasses.dataclass(frozen=True)
class Parts:
    """The all-reduce body for a parent kernel (MKB stage.run): kern(rank_ref, x_ref, out_ref, *scratch), x / out
    VMEM [m, h] bf16; the parent sets collective_id and holds the scratch."""
    kern: object
    scratch: tuple
    collective_id: int
    vmem_bytes: int


@functools.cache
def parts(n: int, m: int, h: int) -> Parts:
    """`_call`'s body and scratch (same kernel, same bits)."""
    w = h // n

    def kernel(rank_ref, x_ref, out_ref, recv, red, rs_send, rs_recv, ag_send, ag_recv):
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)

        def chunk(ref, t):
            return ref.at[:, pl.ds(pl.multiple_of(t * w, w), w)]

        def send_all(src_of, dst, send_sem, recv_sem):
            sends = []
            for step, t in send_order(me, n):
                copy = pltpu.make_async_remote_copy(
                    src_of(t),
                    dst,
                    send_sem.at[step],
                    recv_sem.at[me],
                    device_id=(t,),
                    device_id_type=_MESH,
                )
                copy.start()
                sends.append(copy)
            return sends

        def recv_all(dst_of, recv_sem):
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(dst_of(t), dst_of(t), recv_sem.at[t]).wait_recv()

        sends = send_all(lambda t: chunk(x_ref, t), recv.at[me], rs_send, rs_recv)
        recv[me] = x_ref[:, pl.ds(pl.multiple_of(me * w, w), w)]
        recv_all(lambda t: recv.at[t], rs_recv)
        acc = recv[0].astype(F32)
        for s in range(1, n):
            acc = acc + recv[s].astype(F32)
        red[...] = acc.astype(BF16)
        out_ref[:, pl.ds(pl.multiple_of(me * w, w), w)] = red[...]
        sends += send_all(lambda t: red, chunk(out_ref, me), ag_send, ag_recv)
        recv_all(lambda t: chunk(out_ref, t), ag_recv)
        for copy in sends:
            copy.wait_send()

    view = m * h * jnp.dtype(BF16).itemsize
    scratch = (
        pltpu.VMEM((n, m, w), BF16),
        pltpu.VMEM((m, w), BF16),
        *[pltpu.SemaphoreType.DMA((n,)) for _ in range(4)],
    )
    return Parts(kernel, scratch, COLLECTIVE_ID, 4 * view + (1 << 20))


@functools.cache
def _call(n: int, m: int, h: int, estimate: bool = False):
    p = parts(n, m, h)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view = m * h * jnp.dtype(BF16).itemsize
    return pl.pallas_call(
        p.kern,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=list(p.scratch),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=4 * view + (1 << 20)
        ),
        cost_estimate=cost_estimate(view) if estimate else None,
        name=f"tp_all_reduce-m_{m}-h_{h}-n_{n}",
    )


@functools.cache
def _gather_call(n: int, m: int, w: int, dtype):
    def kernel(rank_ref, x_ref, out_ref, send_sem, recv_sem):
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)

        def block(t):
            return out_ref.at[pl.ds(pl.multiple_of(t * m, m), m)]

        sends = []
        for step in range(1, n):
            copy = pltpu.make_async_remote_copy(
                x_ref,
                block(me),
                send_sem.at[step],
                recv_sem.at[me],
                device_id=(lax.rem(me + step, n),),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        out_ref[pl.ds(pl.multiple_of(me * m, m), m)] = x_ref[...]
        for step in range(1, n):
            t = lax.rem(me + n - step, n)
            pltpu.make_async_copy(block(t), block(t), recv_sem.at[t]).wait_recv()
        for copy in sends:
            copy.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n * m, w), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[pltpu.SemaphoreType.DMA((n,)) for _ in range(2)],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name=f"tp_all_gather_small-m_{m}-w_{w}-n_{n}",
    )


def gather_view(numel: int, itemsize: int) -> tuple[int, int] | None:
    """(rows, lanes) of the [rows, 128] view one rank sends, rows a whole
    number of sublane tiles (8 for 32-bit, 16 for 16-bit; zero padded), or
    None when the dtype has no such view. The copies move bytes, so a 16-bit
    tensor goes as it is rather than packed into 32-bit words."""
    if itemsize not in (2, 4):
        return None
    sublanes = 32 // (8 * itemsize) * 8
    rows = -(-numel // (sublanes * _LANES)) * sublanes
    return rows, _LANES


def all_gather_small(x: jax.Array, rank: jax.Array, n: int) -> jax.Array:
    """Concatenation over the n ranks (rank order) of a small 32- or 16-bit x
    [rows, ...] along rows: one barrier and one direct copy to every peer, a
    latency-bound replacement for XLA's TensorCore all-gather of a few KiB
    (16 KiB of row scales: ~20 us there). Call under shard_map."""
    m, w = gather_view(x.size, x.dtype.itemsize)
    flat = x.reshape(-1)
    flat = jnp.pad(flat, (0, m * w - flat.size))
    out = _gather_call(n, m, w, x.dtype)(
        rank.reshape(1).astype(jnp.int32), flat.reshape(m, w)
    )
    out = out.reshape(n, m * w)[:, : x.size]
    return out.reshape(n * x.shape[0], *x.shape[1:])


# A parent kernel (MKB) traces the group exchange as one of several stages with remote copies: it sets
# BARRIER_OVERRIDE[0] to a REGULAR semaphore of its scratch owned by this stage alone (mkb/layer.py `barrier`).
BARRIER_OVERRIDE = [None]
# A parent kernel whose earlier barrier round already covers this group in the same call (every peer has entered the
# call and the destination is the parent's call-lifetime scratch) sets BARRIER_SKIP[0] = True: the group exchange then
# starts its copies without a barrier round of its own (TPU_MINIMAX_M3_MK_C32_A2A_NO_BARRIER).
BARRIER_SKIP = [False]


def _group_barrier():
    return BARRIER_OVERRIDE[0] if BARRIER_OVERRIDE[0] is not None else pltpu.get_barrier_semaphore()


@dataclasses.dataclass(frozen=True)
class GroupParts:
    """`group_exchange`'s body split for a parent kernel that overlaps local work with the copies:
    sends = start(rank_ref, x_ref, out_ref, send_sem, recv_sem) runs the group barrier, starts the g - 1 remote
    copies and writes this rank's own block; finish(rank_ref, out_ref, recv_sem, sends) waits for the g - 1
    incoming blocks and the sends. kern = start then finish (the served kernel). x / out VMEM, out [g, m, w];
    scratch = the two DMA semaphore arrays."""
    start: object
    finish: object
    kern: object
    scratch: tuple
    collective_id: int


@functools.cache
def group_parts(n: int, stride: int, gather: bool, interpret: bool = False) -> GroupParts:
    """`interpret`: the form for a parent kernel under the CPU discharge interpreter (pallas_call(interpret=True),
    e.g. next to the fused DCP attention, whose ref bitcasts the TPU-semantic interpreter lacks): device ids as a
    bare index (that interpreter's remote copies take no tuple), send waits through local descriptors (it does not
    trace a remote wait_send) and no barrier round (it runs the ranks in lockstep and has no remote signal). The
    same copies otherwise."""
    g = n // stride

    def start(rank_ref, x_ref, out_ref, send_sem, recv_sem):
        me = rank_ref[0]
        a, b = me // stride, lax.rem(me, stride)

        def peer(j):
            return b + j * stride if interpret else (b + j * stride,)

        if not interpret and not BARRIER_SKIP[0]:
            barrier = _group_barrier()
            for j in range(g):
                pl.semaphore_signal(barrier, inc=1, device_id=peer(j), device_id_type=_MESH)
            pl.semaphore_wait(barrier, g)

        def block(j):
            return x_ref if gather else x_ref.at[j]

        sends = []
        for step, j in send_order(a, g):
            copy = pltpu.make_async_remote_copy(
                block(j),
                out_ref.at[a],
                send_sem.at[step],
                recv_sem.at[a],
                device_id=peer(j),
                device_id_type=_MESH,
            )
            copy.start()
            # The discharge interpreter does not trace a remote copy's wait_send: wait its send semaphore through
            # a local descriptor of the block's size there.
            sends.append(pltpu.make_async_copy(block(j), block(j), send_sem.at[step]) if interpret else copy)
        out_ref[a] = x_ref[...] if gather else x_ref[a]
        return sends

    def finish(rank_ref, out_ref, recv_sem, sends):
        a = rank_ref[0] // stride
        for step in range(1, g):
            t = lax.rem(a + g - step, g)
            recv = pltpu.make_async_copy(out_ref.at[t], out_ref.at[t], recv_sem.at[t])
            recv.wait_recv()
        for copy in sends:
            if interpret:
                copy.wait()
            else:
                copy.wait_send()

    def kern(rank_ref, x_ref, out_ref, send_sem, recv_sem):
        finish(rank_ref, out_ref, recv_sem, start(rank_ref, x_ref, out_ref, send_sem, recv_sem))

    scratch = tuple(pltpu.SemaphoreType.DMA((g,)) for _ in range(2))
    return GroupParts(start, finish, kern, scratch, GROUP_COLLECTIVE_ID)


@functools.cache
def _group_call(n: int, stride: int, m: int, w: int, dtype, gather: bool):
    """`group_exchange`'s kernel: rank r = a * stride + b talks to the g = n /
    stride ranks b, b + stride, ... (its group); out block j is what group
    member j sent it."""
    g = n // stride
    kernel = group_parts(n, stride, gather).kern

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((g, m, w), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[pltpu.SemaphoreType.DMA((g,)) for _ in range(2)],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=GROUP_COLLECTIVE_ID),
        name=f"tp_group_{'gather' if gather else 'all_to_all'}-m_{m}-n_{n}-s_{stride}",
    )


def group_exchange(
    x: jax.Array, rank: jax.Array, n: int, stride: int, gather: bool
) -> jax.Array:
    """Exchange of small 32- or 16-bit blocks within the groups of ranks {b, b +
    stride, ...} (the g = n / stride ranks sharing ``rank % stride``):
    `gather` sends x [rows, ...] to every member (out [g * rows, ...], the
    concatenation in group order); else block j of x [g, rows, ...] goes to
    member j (out block j is member j's block for this rank). One barrier
    among the group and one direct copy per peer: g - 1 copies of a block
    where `all_gather_small` makes n - 1 of all of x. Call under shard_map."""
    g = n // stride
    rows = x.shape[0] if gather else x.shape[1]
    numel = x.size if gather else x.size // g
    m, w = gather_view(numel, x.dtype.itemsize)
    flat = x.reshape(1 if gather else g, -1)
    flat = jnp.pad(flat, ((0, 0), (0, m * w - numel))).reshape(-1, m, w)
    out = _group_call(n, stride, m, w, x.dtype, gather)(
        rank.reshape(1).astype(jnp.int32), flat[0] if gather else flat
    )
    tail = x.shape[1:] if gather else x.shape[2:]
    out = out.reshape(g, m * w)[:, :numel]
    return out.reshape(g * rows, *tail) if gather else out.reshape(g, rows, *tail)


@functools.cache
def _lane_gather_call(n: int, lane: int, m: int, wl: int, ws: int, dtype):
    """`lane_gather`'s kernel: one barrier among the n ranks, then this rank's
    shared rows to every peer and its local rows to the peers of its lane."""

    def kernel(rank_ref, loc_ref, sh_ref, loc_out, sh_out, sh_send, sh_recv, loc_send,
               loc_recv):
        me = rank_ref[0]
        first, mine = me // lane * lane, lax.rem(me, lane)
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        sends = []
        for step in range(1, n):
            copy = pltpu.make_async_remote_copy(
                sh_ref, sh_out.at[me], sh_send.at[step], sh_recv.at[me],
                device_id=(lax.rem(me + step, n),), device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        for step in range(1, lane):
            copy = pltpu.make_async_remote_copy(
                loc_ref, loc_out.at[mine], loc_send.at[step], loc_recv.at[mine],
                device_id=(first + lax.rem(mine + step, lane),), device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        sh_out[me] = sh_ref[...]
        loc_out[mine] = loc_ref[...]
        for step in range(1, n):
            t = lax.rem(me + n - step, n)
            pltpu.make_async_copy(sh_out.at[t], sh_out.at[t], sh_recv.at[t]).wait_recv()
        for step in range(1, lane):
            t = lax.rem(mine + lane - step, lane)
            pltpu.make_async_copy(loc_out.at[t], loc_out.at[t], loc_recv.at[t]).wait_recv()
        for copy in sends:
            copy.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((lane, m, wl), dtype),
            jax.ShapeDtypeStruct((n, m, ws), dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem],
            out_specs=(vmem, vmem),
            scratch_shapes=[pltpu.SemaphoreType.DMA((k,)) for k in (n, n, lane, lane)],
        ),
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name=f"tp_lane_gather-m_{m}-wl_{wl}-ws_{ws}-n_{n}-l_{lane}",
    )


def lane_gather(
    local: jax.Array, shared: jax.Array, rank: jax.Array, n: int, lane: int
) -> tuple[jax.Array, jax.Array]:
    """`all_gather_small` of ``shared [m, ws]`` over the n ranks and of ``local
    [m, wl]`` over this rank's lane (the `lane` consecutive ranks ``rank //
    lane * lane ..``), in one barrier round: ``(local_all [lane, m, wl],
    shared_all [n, m, ws])`` in rank order. A rank receives ``n - 1`` shared
    blocks and ``lane - 1`` local ones where gathering both everywhere moves
    ``n - 1`` of each. Rows ``m`` a whole number of sublane tiles, widths of
    lane tiles. Call under shard_map."""
    m, wl = local.shape
    if shared.shape[0] != m or local.dtype != shared.dtype:
        raise ValueError(f"lane_gather: local {local.shape}, shared {shared.shape}")
    return _lane_gather_call(n, lane, m, wl, shared.shape[1], local.dtype)(
        rank.reshape(1).astype(jnp.int32), local, shared
    )


def direct_ok(rows: int, hidden: int, n: int, direct_rows: int) -> bool:
    """Whether `all_reduce` runs on x's own [rows, hidden] layout: direct_rows
    > 0 divides rows and every rank's column chunk is whole lane tiles."""
    return (
        direct_rows > 0
        and rows % direct_rows == 0
        and rows % 8 == 0
        and hidden % (n * _LANES) == 0
    )


def all_reduce(
    x: jax.Array, rank: jax.Array, n: int, direct_rows: int = 0,
    cost_min_rows: int = 0,
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the n ranks; call under shard_map over
    the 1-D mesh. rank (int32, one element) must be this device's mesh index.

    direct_rows > 0: when it divides rows, the kernel runs on x itself
    (column chunks [rows, hidden / n]) and skips the copies into and out of
    the [16, w] view. Each element is still summed in rank order, so the bits
    are the same as the view's.

    cost_min_rows > 0: calls of at least that many rows carry `cost_estimate`
    (a scheduling hint only; same kernel, same bits)."""
    rows, hidden = x.shape
    estimate = 0 < cost_min_rows <= rows
    if direct_ok(rows, hidden, n, direct_rows):
        return _call(n, rows, hidden, estimate)(rank.reshape(1).astype(jnp.int32), x)
    padded, m, w = view_shape(rows, hidden, n)
    xp = jnp.pad(x, ((0, padded - rows), (0, 0))) if padded != rows else x
    out = _call(n, m, w, estimate)(rank.reshape(1).astype(jnp.int32), xp.reshape(m, w))
    # Relayout to [rows, hidden] here: left to XLA, the reshape sinks into the
    # consumer (the residual add + RMSNorm), which then runs on the [16, w] view
    # at 0.78 us instead of 0.15 us.
    return lax.optimization_barrier(out.reshape(padded, hidden)[:rows])
