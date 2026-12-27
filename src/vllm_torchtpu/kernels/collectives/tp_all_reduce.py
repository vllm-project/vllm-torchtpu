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

import functools
import math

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
_TILE_ROWS = 16  # bf16 sublane tiling
_LANES = 128
# Input, output and the n receive slots live in VMEM: ~3x the view.
MAX_VIEW_BYTES = 4 << 20
# A latency-bound all-reduce call's duration as XLA should see it, fitted on
# served tpu7x decode captures of bf16[m, 6144] (tp_all_reduce_hier, fastest
# core: 15.2 us at 48 rows, 22.8 us at 96); also this kernel's 16-row calls
# (~10.3 us) and tp_all_reduce_rh's 96-row bf16 calls (~20 us) in twin decode
# profiles. A scheduling hint, not a model.
EST_FIXED_US = 8.0
EST_US_PER_MIB = 12.5
# tpu7x bf16 MXU rate per TensorCore, the rate XLA converts flops to time at.
PEAK_FLOPS_PER_US = 1.155e9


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
    """An all-reduce call's expected duration, stated as flops: XLA times a
    custom call by its flops alone (bytes_accessed and
    remote_bytes_transferred left the schedule unchanged in a deviceless
    tpu7x compile). Without it the call looks free, and memory-space
    assignment drops weight prefetches that would overlap it.
    bytes_accessed (input and output) is kept for cost analyses that read it."""
    us = EST_FIXED_US + EST_US_PER_MIB * view_bytes / (1 << 20)
    return pl.CostEstimate(
        flops=int(us * PEAK_FLOPS_PER_US),
        transcendentals=0,
        bytes_accessed=2 * view_bytes,
    )


@functools.cache
def _call(n: int, m: int, h: int, estimate: bool = False):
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
            for step in range(1, n):
                t = lax.rem(me + step, n)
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

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view = m * h * jnp.dtype(BF16).itemsize
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((n, m, w), BF16),
                pltpu.VMEM((m, w), BF16),
                *[pltpu.SemaphoreType.DMA((n,)) for _ in range(4)],
            ],
        ),
        # Every DMA is waited before the kernel ends and its offsets are
        # in range by construction: no Mosaic bounds or exit-semaphore checks.
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=4 * view + (1 << 20),
            disable_bounds_checks=True, disable_semaphore_checks=True,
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


@functools.cache
def _group_call(n: int, stride: int, m: int, w: int, dtype, gather: bool):
    """`group_exchange`'s kernel: rank r = a * stride + b talks to the g = n /
    stride ranks b, b + stride, ... (its group); out block j is what group
    member j sent it."""
    g = n // stride

    def kernel(rank_ref, x_ref, out_ref, send_sem, recv_sem):
        me = rank_ref[0]
        a, b = me // stride, lax.rem(me, stride)

        def peer(j):
            return (b + j * stride,)

        barrier = pltpu.get_barrier_semaphore()
        for j in range(g):
            pl.semaphore_signal(barrier, inc=1, device_id=peer(j), device_id_type=_MESH)
        pl.semaphore_wait(barrier, g)

        def block(j):
            return x_ref if gather else x_ref.at[j]

        sends = []
        for step in range(1, g):
            j = lax.rem(a + step, g)
            copy = pltpu.make_async_remote_copy(
                block(j),
                out_ref.at[a],
                send_sem.at[step],
                recv_sem.at[a],
                device_id=peer(j),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        out_ref[a] = x_ref[...] if gather else x_ref[a]
        for step in range(1, g):
            t = lax.rem(a + g - step, g)
            recv = pltpu.make_async_copy(out_ref.at[t], out_ref.at[t], recv_sem.at[t])
            recv.wait_recv()
        for copy in sends:
            copy.wait_send()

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
        # Stride 1 is one group of every rank: a TP-wide kernel, on the TP barrier.
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID if stride == 1 else GROUP_COLLECTIVE_ID
        ),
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


# VMEM cap of the one-shot kernel: n receive slots + in/out + headroom.
ONESHOT_MAX_VMEM_BYTES = 24 << 20


def oneshot_ok(rows: int, hidden: int, n: int) -> bool:
    """Whether `all_reduce_oneshot` takes x [rows, hidden]: whole sublane
    tiles and its n + 3 copies within ONESHOT_MAX_VMEM_BYTES."""
    view = rows * hidden * jnp.dtype(BF16).itemsize
    return rows > 0 and rows % 8 == 0 and (n + 3) * view + (1 << 20) <= ONESHOT_MAX_VMEM_BYTES


@functools.cache
def _call_oneshot(n: int, m: int, h: int, estimate: bool = False):
    """One-shot form: every rank pushes its whole [m, h] to every peer's slot,
    then sums the n slots in rank order (f32, rounded to bf16), so each rank
    computes the full sum itself. One exchange round after the barrier
    instead of two (reduce-scatter, then all-gather); n - 1 times the bytes
    of each copy. Each element is summed in rank order in f32 like `_call`."""

    def kernel(rank_ref, x_ref, out_ref, recv, send_sem, recv_sem):
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        sends = []
        for step in range(1, n):
            t = lax.rem(me + step, n)
            copy = pltpu.make_async_remote_copy(
                x_ref,
                recv.at[me],
                send_sem.at[step],
                recv_sem.at[me],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        recv[me] = x_ref[...]
        for step in range(1, n):
            t = lax.rem(me + n - step, n)
            pltpu.make_async_copy(recv.at[t], recv.at[t], recv_sem.at[t]).wait_recv()
        acc = recv[0].astype(F32)
        for s in range(1, n):
            acc = acc + recv[s].astype(F32)
        out_ref[...] = acc.astype(BF16)
        for copy in sends:
            copy.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view = m * h * jnp.dtype(BF16).itemsize
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((n, m, h), BF16),
                pltpu.SemaphoreType.DMA((n,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        # Every DMA is waited before the kernel ends and its offsets are in
        # range by construction (as `_call` and `tp_all_reduce_hier._call`).
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=(n + 3) * view + (1 << 20),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        cost_estimate=cost_estimate(view) if estimate else None,
        name=f"tp_all_reduce_oneshot-m_{m}-h_{h}-n_{n}",
    )


def all_reduce_oneshot(
    x: jax.Array, rank: jax.Array, n: int, estimate: bool = False
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the n ranks by the one-shot kernel
    (`_call_oneshot`); requires `oneshot_ok`. Call under shard_map."""
    rows, hidden = x.shape
    return _call_oneshot(n, rows, hidden, estimate)(
        rank.reshape(1).astype(jnp.int32), x
    )


def oneshot_add_norm_vmem_bytes(rows: int, hidden: int, n: int) -> int:
    """VMEM budget of `_call_oneshot_add_norm`: n receive slots, x, res,
    normed, r, norm weight (8 sublanes), and f32 add/norm temporaries."""
    view = rows * hidden * jnp.dtype(BF16).itemsize
    return (n + 8) * view + 8 * hidden * 4 + (2 << 20)


def oneshot_add_norm_ok(rows: int, hidden: int, n: int) -> bool:
    """Whether `all_reduce_oneshot_add_norm` takes x [rows, hidden]: whole
    sublane tiles and its VMEM within ONESHOT_MAX_VMEM_BYTES."""
    return (
        rows > 0
        and rows % 8 == 0
        and hidden % _LANES == 0
        and oneshot_add_norm_vmem_bytes(rows, hidden, n) <= ONESHOT_MAX_VMEM_BYTES
    )


@functools.cache
def _call_oneshot_add_norm(
    n: int, m: int, h: int, eps: float, estimate: bool = False
):
    """`_call_oneshot` with the decoder's residual add + RMSNorm fused into
    the epilogue in VMEM while the peer sends drain: r = bf16(y + res) (bit
    for bit `all_reduce_oneshot` followed by the add), normed = bf16(f32(r) *
    rsqrt(mean(f32(r)^2) + eps) * w), where w [1, h] is the f32 norm weight."""

    def kernel(
        rank_ref, x_ref, res_ref, w_ref, n_out, r_out, recv, send_sem, recv_sem
    ):
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        sends = []
        for step in range(1, n):
            t = lax.rem(me + step, n)
            copy = pltpu.make_async_remote_copy(
                x_ref,
                recv.at[me],
                send_sem.at[step],
                recv_sem.at[me],
                device_id=(t,),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        recv[me] = x_ref[...]
        for step in range(1, n):
            t = lax.rem(me + n - step, n)
            pltpu.make_async_copy(recv.at[t], recv.at[t], recv_sem.at[t]).wait_recv()
        acc = recv[0].astype(F32)
        for s in range(1, n):
            acc = acc + recv[s].astype(F32)
        y = acc.astype(BF16)
        r = (y.astype(F32) + res_ref[...].astype(F32)).astype(BF16)
        r_out[...] = r
        rf = r.astype(F32)
        inv = lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + F32(eps))
        n_out[...] = (rf * inv * w_ref[0:1, :]).astype(BF16)
        for copy in sends:
            copy.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view = m * h * jnp.dtype(BF16).itemsize
    out_shape = jax.ShapeDtypeStruct((m, h), BF16)
    return pl.pallas_call(
        kernel,
        out_shape=(out_shape, out_shape),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem, vmem],
            out_specs=(vmem, vmem),
            scratch_shapes=[
                pltpu.VMEM((n, m, h), BF16),
                pltpu.SemaphoreType.DMA((n,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=oneshot_add_norm_vmem_bytes(m, h, n),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        cost_estimate=cost_estimate(view) if estimate else None,
        name=f"tp_all_reduce_oneshot_norm-m_{m}-h_{h}-n_{n}",
    )


def all_reduce_oneshot_add_norm(
    x: jax.Array,
    res: jax.Array,
    w: jax.Array,
    rank: jax.Array,
    n: int,
    eps: float,
    estimate: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """(normed, r): `all_reduce_oneshot` of bf16 x [rows, hidden] fused with
    ``r = bf16(y + res)`` and RMSNorm with f32 weight ``w [hidden]`` in VMEM.
    Requires `oneshot_add_norm_ok`. Call under shard_map."""
    rows, hidden = x.shape
    return _call_oneshot_add_norm(n, rows, hidden, float(eps), estimate)(
        rank.reshape(1).astype(jnp.int32),
        x,
        res.astype(BF16),
        w.reshape(1, hidden).astype(F32),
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
    *,
    estimate: bool = False,
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the n ranks; call under shard_map over
    the 1-D mesh. rank (int32, one element) must be this device's mesh index.

    direct_rows > 0: when it divides rows, the kernel runs on x itself
    (column chunks [rows, hidden / n]) and skips the copies into and out of
    the [16, w] view. Each element is still summed in rank order, so the bits
    are the same as the view's.

    cost_min_rows > 0: calls of at least that many rows carry `cost_estimate`
    (a scheduling hint only; same kernel, same bits). estimate: every call
    carries it (a positional bool in the cost_min_rows slot acts the same)."""
    rows, hidden = x.shape
    estimate = estimate or 0 < cost_min_rows <= rows
    if direct_ok(rows, hidden, n, direct_rows):
        return _call(n, rows, hidden, estimate)(rank.reshape(1).astype(jnp.int32), x)
    padded, m, w = view_shape(rows, hidden, n)
    xp = jnp.pad(x, ((0, padded - rows), (0, 0))) if padded != rows else x
    out = _call(n, m, w, estimate)(rank.reshape(1).astype(jnp.int32), xp.reshape(m, w))
    # Relayout to [rows, hidden] here: left to XLA, the reshape sinks into the
    # consumer (the residual add + RMSNorm), which then runs on the [16, w] view
    # at 0.78 us instead of 0.15 us.
    return lax.optimization_barrier(out.reshape(padded, hidden)[:rows])
