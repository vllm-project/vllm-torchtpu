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
"""A vocab-parallel LM head and the all-gather of its logits in one call.

At decode sizes the LM head (``x @ w.T`` with ``x`` bf16 [m, k] and this
rank's vocab shard ``w`` bf16 [v, k], vLLM's ``ParallelLMHead`` layout) is
bound by reading ``w`` from HBM, and XLA all-gathers its [m, v] output only
after the whole matmul is done, with nothing left to overlap the gather. This
kernel streams ``w`` in contiguous [rows, k] tiles through a VMEM ring (each
tile is a finished block of output columns: there is no accumulation across
tiles), and sends every group of finished column blocks to every rank's
output as soon as it is done, so the gather runs under the weight stream and
only the last group's sends are left after it.

  barrier   every rank signals the barrier semaphore of every rank (itself
            included) at entry and waits for n signals before its first remote
            copy, so every peer is inside the kernel and its output is live.
  stream    tile t of w is multiplied by x (float32 accumulation over the
            whole of k in one dot, then rounded to bf16, as XLA's matmul; the
            accumulation order differs, so a logit can round to the
            neighbouring bf16 value).
  gather    group g (``tiles // _GROUPS`` tiles) of the columns of the rank
            holding vocab block b goes to columns ``b * v + g * group_width``
            of every rank's [m, n * v] output, the own copy by a local DMA.
            Each receive is waited per sender and group, and every send before
            exit, so every semaphore ends at 0.

Ranks are addressed by mesh index, but the output is in vocab-block order:
the caller passes each mesh index's block (its TP rank, which holds that
vocab shard), since the mesh's device order need not be the TP group's.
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
_NT = (((1,), (1,)), ((), ()))
# Largest activation row count routed here (the decode request buckets).
MAX_ROWS = 32
_LANES = 128
_SUBLANES = 16
# Weight bytes per ring slot, and slots in flight.
_TILE_BYTES = 12 * 1024 * 1024
_NBUF = 3
# Remote sends per rank and peer: fewer, larger DMAs, but a larger last group
# whose sends are not hidden.
_GROUPS = 8


def tile_rows(v: int, k: int) -> int:
    """The largest lane-multiple row count dividing v whose tile fits
    _TILE_BYTES, with at least _GROUPS tiles."""
    rows = max(_LANES, min(_TILE_BYTES // (2 * k), v // _GROUPS) // _LANES * _LANES)
    while v % rows:
        rows -= _LANES
    return rows


def vmem_limit_bytes(m: int, v: int, k: int) -> int:
    return _NBUF * tile_rows(v, k) * k * 2 + m * k * 2 + m * v * 2 + (8 << 20)


def supported(n: int, m: int, v: int, k: int) -> bool:
    """Whether the kernel takes x [m, k] and a [v, k] shard over n ranks: whole
    bf16 row tiles of x, lane-aligned k and v, and _GROUPS groups of whole
    tiles."""
    if not (1 <= m <= MAX_ROWS and m % _SUBLANES == 0 and n >= 1):
        return False
    if k % _LANES or v % _LANES:
        return False
    tiles = v // tile_rows(v, k)
    return tiles % _GROUPS == 0


def _kernel(
    ranks_ref,
    x_hbm,
    w_hbm,
    out_hbm,
    x_v,
    wbuf,
    o_v,
    wsem,
    lsem,
    send_sem,
    recv_sem,
    *,
    n,
    v,
    rows,
):
    me = ranks_ref[0]
    tiles = v // rows
    per_group = tiles // _GROUPS
    gw = per_group * rows

    def weight_copy(t):
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(t * rows, rows), :], wbuf.at[t % _NBUF], wsem.at[t % _NBUF]
        )

    x_copy = pltpu.make_async_copy(x_hbm, x_v, lsem.at[0])
    x_copy.start()
    for t in range(min(_NBUF, tiles)):
        weight_copy(t).start()
    if n > 1:
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    x_copy.wait()
    if n > 1:
        pl.semaphore_wait(barrier, n)

    def out_cols(mesh_index, g):
        start = pl.multiple_of(ranks_ref[1 + mesh_index] * v + g * gw, _LANES)
        return out_hbm.at[:, pl.ds(start, gw)]

    local, remote = [], []
    # Unrolled: ring slots and output lane offsets are static.
    for t in range(tiles):
        weight_copy(t).wait()
        y = lax.dot_general(x_v[...], wbuf[t % _NBUF], _NT, preferred_element_type=F32)
        o_v[:, t * rows : (t + 1) * rows] = y.astype(o_v.dtype)
        if t + _NBUF < tiles:
            weight_copy(t + _NBUF).start()
        if (t + 1) % per_group:
            continue
        g = t // per_group
        src = o_v.at[:, g * gw : (g + 1) * gw]
        own = pltpu.make_async_copy(src, out_cols(me, g), lsem.at[1])
        own.start()
        local.append(own)
        for step in range(1, n):
            copy = pltpu.make_async_remote_copy(
                src,
                out_cols(me, g),
                send_sem.at[step],
                recv_sem.at[me],
                device_id=(lax.rem(me + step, n),),
                device_id_type=_MESH,
            )
            copy.start()
            remote.append(copy)

    for step in range(1, n):
        sender = lax.rem(me + n - step, n)
        for g in range(_GROUPS):
            dst = out_cols(sender, g)
            # Byte-exact wait: a local descriptor of the received view.
            pltpu.make_async_copy(dst, dst, recv_sem.at[sender]).wait_recv()
    for copy in local:
        copy.wait()
    for copy in remote:
        copy.wait_send()


def kernel_name(n: int, m: int, v: int, k: int) -> str:
    return f"lm_head_all_gather-m_{m}-v_{v}-k_{k}-n_{n}"


@functools.cache
def lm_head_all_gather_call(n: int, m: int, v: int, k: int):
    """pallas_call(ranks int32 [1 + n], x bf16 [m, k], w bf16 [v, k]) -> bf16
    [m, n * v]: x @ w.T of every rank, mesh index i's in columns
    ranks[1 + i] * v.. . Call under shard_map over the 1-D mesh of n ranks,
    with ranks[0] this device's index in it and ranks[1:] a permutation of
    range(n); every rank must make the same call."""
    if not supported(n, m, v, k):
        raise ValueError(f"{kernel_name(n, m, v, k)}: unsupported geometry")
    rows = tile_rows(v, k)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    collective = {"collective_id": COLLECTIVE_ID} if n > 1 else {}
    return pl.pallas_call(
        functools.partial(_kernel, n=n, v=v, rows=rows),
        out_shape=jax.ShapeDtypeStruct((m, n * v), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((m, k), BF16),
                pltpu.VMEM((_NBUF, rows, k), BF16),
                pltpu.VMEM((m, v), BF16),
                pltpu.SemaphoreType.DMA((_NBUF,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((n,)),
                pltpu.SemaphoreType.DMA((n,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes(m, v, k),
            # No has_side_effects: under torch_tpu's SPMD partitioner a
            # side-effecting custom call needs a sharding it does not get.
            **collective,
        ),
        name=kernel_name(n, m, v, k),
    )


def lm_head_all_gather(x, w, ranks, *, axis_name: str, n: int):
    """Per-rank body (inside shard_map): the [m, n * v] logits of every rank,
    in vocab-block order: mesh index i's x @ w.T in columns ranks[1 + i] * v..,
    with ranks int32 [1 + n] as `lm_head_all_gather_call` takes it. The kernel
    serves row counts that round up to at most MAX_ROWS whole bf16 row tiles
    (rows are zero-padded, then sliced off); every other row count takes XLA's
    matmul and all-gather. The choice depends on static shapes only, so every
    rank makes it alike."""
    m, k = x.shape
    v = w.shape[0]
    mp = -(-m // _SUBLANES) * _SUBLANES
    ranks = ranks.reshape((1 + n,)).astype(jnp.int32)
    if not supported(n, mp, v, k):
        y = lax.dot_general(x, w, _NT, preferred_element_type=F32).astype(x.dtype)
        by_mesh = lax.all_gather(y, axis_name, axis=1)  # [m, n, v]
        by_block = jnp.take(by_mesh, jnp.argsort(ranks[1:]), axis=1)
        return by_block.reshape(m, n * v)
    xp = x if mp == m else jnp.pad(x, ((0, mp - m), (0, 0)))
    w = pltpu.with_memory_space_constraint(w, pltpu.MemorySpace.HBM)
    out = lm_head_all_gather_call(n, mp, v, k)(ranks, xp, w)
    return out if mp == m else out[:m]
