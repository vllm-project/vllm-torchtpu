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
_MESH = pl.DeviceIdType.MESH
_TILE_ROWS = 16  # bf16 sublane tiling
_LANES = 128
# Input, output and the n receive slots live in VMEM: ~3x the view.
MAX_VIEW_BYTES = 4 << 20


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


@functools.cache
def _call(n: int, m: int, h: int):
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
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=4 * view + (1 << 20)
        ),
        name=f"tp_all_reduce-m_{m}-h_{h}-n_{n}",
    )


@functools.cache
def _gather_call(n: int, m: int, w: int, dtype, axis: str | None = None):
    def peer(d):
        # On a mesh of more axes, `axis` names the one gathered over.
        return (d,) if axis is None else {axis: d}

    def kernel(rank_ref, x_ref, out_ref, send_sem, recv_sem):
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=peer(d), device_id_type=_MESH)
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
                device_id=peer(lax.rem(me + step, n)),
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
    """(rows, lanes) of the 32-bit [rows, 128] view one rank sends, rows a
    multiple of 8 (zero padded), or None when the tensor does not fit it."""
    if itemsize != 4:
        return None
    return small_view(numel, itemsize)


def small_view(numel: int, itemsize: int) -> tuple[int, int]:
    """(rows, lanes) of the [rows, 128] view of a 32- or 16-bit tensor,
    rows whole sublane tiles (zero padded)."""
    tile = {4: 8, 2: _TILE_ROWS}[itemsize]
    return -(-numel // (tile * _LANES)) * tile, _LANES


def reduce_scatter_small(
    x: jax.Array, rank: jax.Array, n: int, axis: str | None = None
) -> jax.Array:
    """Block `rank` of the n ranks' sum of a small 32- or 16-bit x
    [n * b, ...] (blocks of b rows): one barrier, one direct copy of block t
    to rank t, then an f32 sum of the n blocks in rank order, rounded to
    x.dtype. A latency-bound replacement for XLA's reduce-scatter, which
    libtpu offloads to the SparseCore at a ~20 us floor. Every rank's block
    has the same bits whatever the rank. Call under shard_map; `axis` as
    `all_gather_small`. Needs x.size / n whole [tile, 128] views."""
    return reduce_scatter_small_many((x,), rank, n, axis)[0]


def reduce_scatter_small_many(
    xs: tuple[jax.Array, ...], rank: jax.Array, n: int, axis: str | None = None
) -> tuple[jax.Array, ...]:
    """`reduce_scatter_small` of every x in `xs` (dtypes may differ) in one
    call: one barrier for all of them."""
    views = []
    for x in xs:
        block = x.size // n
        m, w = small_view(block, x.dtype.itemsize)
        if m * w != block or x.shape[0] % n:
            raise ValueError(
                f"reduce_scatter_small: {x.shape} {x.dtype} over {n} ranks"
            )
        views.append((m, w, jnp.dtype(x.dtype)))
    outs = _reduce_scatter_call(n, tuple(views), axis)(
        rank.reshape(1).astype(jnp.int32),
        *(x.reshape(n, m, w) for x, (m, w, _) in zip(xs, views)),
    )
    return tuple(
        out.reshape(x.shape[0] // n, *x.shape[1:]) for out, x in zip(outs, xs)
    )


# Rows summed per loop step of `reduce_scatter_small` (n f32 slices in vregs).
_RS_SUM_ROWS = 32


@functools.cache
def _reduce_scatter_call(n: int, views: tuple, axis: str | None = None):
    def peer(d):
        return (d,) if axis is None else {axis: d}

    k = len(views)

    def kernel(rank_ref, *refs):
        x_refs, out_refs = refs[:k], refs[k : 2 * k]
        recvs, sems = refs[2 * k : 3 * k], refs[3 * k :]
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=peer(d), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        sends = []
        for j in range(k):
            for step in range(1, n):
                t = lax.rem(me + step, n)
                copy = pltpu.make_async_remote_copy(
                    x_refs[j].at[t],
                    recvs[j].at[me],
                    sems[2 * j].at[step],
                    sems[2 * j + 1].at[me],
                    device_id=peer(t),
                    device_id_type=_MESH,
                )
                copy.start()
                sends.append(copy)
        for j in range(k):
            recv, x_ref, out_ref = recvs[j], x_refs[j], out_refs[j]
            recv[me] = x_ref[me]
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(
                    recv.at[t], recv.at[t], sems[2 * j + 1].at[t]
                ).wait_recv()
            rows = math.gcd(views[j][0], _RS_SUM_ROWS)

            def body(i, carry, recv=recv, out_ref=out_ref, rows=rows):
                r = pl.ds(pl.multiple_of(i * rows, rows), rows)
                acc = recv[0, r].astype(F32)
                for s in range(1, n):
                    acc = acc + recv[s, r].astype(F32)
                out_ref[r] = acc.astype(out_ref.dtype)
                return carry

            lax.fori_loop(0, views[j][0] // rows, body, 0)
        for copy in sends:
            copy.wait_send()

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    view_bytes_ = sum(m * w * dtype.itemsize for m, w, dtype in views)
    name = "_".join(f"m_{m}-w_{w}" for m, w, _ in views)
    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((m, w), dtype) for m, w, dtype in views),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem] * k,
            out_specs=tuple([vmem] * k),
            scratch_shapes=[
                *[pltpu.VMEM((n, m, w), dtype) for m, w, dtype in views],
                *[pltpu.SemaphoreType.DMA((n,)) for _ in range(2 * k)],
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=(2 * n + 1) * view_bytes_ + (1 << 20),
        ),
        name=f"tp_reduce_scatter_small-{name}-n_{n}",
    )


def all_gather_small(
    x: jax.Array, rank: jax.Array, n: int, axis: str | None = None
) -> jax.Array:
    """Concatenation over the n ranks (rank order) of a small 32- or 16-bit x
    [rows, ...] along rows: one barrier and one direct copy to every peer, a
    latency-bound replacement for XLA's TensorCore all-gather of a few KiB
    (16 KiB of row scales: ~20 us there). Call under shard_map; `axis`, the
    mesh axis gathered over when the mesh has more than one (rank is the
    index along it)."""
    m, w = small_view(x.size, x.dtype.itemsize)
    flat = x.reshape(-1)
    flat = jnp.pad(flat, (0, m * w - flat.size))
    out = _gather_call(n, m, w, x.dtype, axis)(
        rank.reshape(1).astype(jnp.int32), flat.reshape(m, w)
    )
    out = out.reshape(n, m * w)[:, : x.size]
    return out.reshape(n * x.shape[0], *x.shape[1:])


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
    x: jax.Array, rank: jax.Array, n: int, direct_rows: int = 0
) -> jax.Array:
    """Sum of bf16 x [rows, hidden] over the n ranks; call under shard_map over
    the 1-D mesh. rank (int32, one element) must be this device's mesh index.

    direct_rows > 0: when it divides rows, the kernel runs on x itself
    (column chunks [rows, hidden / n]) and skips the copies into and out of
    the [16, w] view. Each element is still summed in rank order, so the bits
    are the same as the view's."""
    rows, hidden = x.shape
    if direct_ok(rows, hidden, n, direct_rows):
        return _call(n, rows, hidden)(rank.reshape(1).astype(jnp.int32), x)
    padded, m, w = view_shape(rows, hidden, n)
    xp = jnp.pad(x, ((0, padded - rows), (0, 0))) if padded != rows else x
    out = _call(n, m, w)(rank.reshape(1).astype(jnp.int32), xp.reshape(m, w))
    # Relayout to [rows, hidden] here: left to XLA, the reshape sinks into the
    # consumer (the residual add + RMSNorm), which then runs on the [16, w] view
    # at 0.78 us instead of 0.15 us.
    return lax.optimization_barrier(out.reshape(padded, hidden)[:rows])
