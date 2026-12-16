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
"""Low-latency all-reduce of a small [m, h] tensor over the n ranks of a 1-D mesh.

XLA's TPU all-reduce is a ring: a decode-sized payload pays its sequential
steps and their synchronization, not its bytes. `all_reduce` picks, by row
count: the one-shot kernel below, the two-shot kernel of
`experimental/moe_tp_decode/all_reduce.py` (reduce-scatter and all-gather by
direct remote DMAs: two rounds, each rank sending 2 (n - 1) / n partials
instead of n - 1), or `lax.psum`. One-shot: every rank sends its whole partial
to every other rank in one round of remote DMAs, then sums the n slots locally,
in f32 and in mesh order, so every rank computes the same sum.

Rows past the step's valid tokens are padding. `counts` packs the step's
(valid, padded) token counts as `layers/adapter/token_padding.pack_token_counts`
does (padded << 16 | valid). When padded is the partial's row count m and valid <= m / k
for a fold factor k, the one-shot kernel sends only the first m / k rows, as one
[m, h / k] matrix q[j * m / k + r, x] = p[r, j * h / k + x] (the largest such k),
and rows >= valid come out +0; otherwise it sends and sums all m rows. So
every partial whose row count is the step's padded count must hold the step's
tokens, valid ones first: true of the decoder's activations, which are the
partials the TP group all-reduces while a step runs.

Protocol: every rank signals the barrier semaphore once on every rank, self
included, at entry, and waits for n signals before its first remote copy, so
every peer is inside the kernel and its receive scratch is live. Rank r's copy
lands in slot r of each peer's scratch and counts on that peer's semaphore r.
Every send is waited before exit, so every semaphore ends at 0.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

COLLECTIVE_ID = 0
# Row counts per path, from a chained bench of bf16 [m, 2048] over 4 tpu7x
# TensorCores of 2 chips (us exposed per all-reduce, XLA / one-shot /
# two-shot): m=16 10.5 / 5.4 / 7.3, m=32 11.0 / 8.3 / 8.0, m=64 12.5 / 14.1 /
# 10.5. One-shot sends (n - 1) partials per rank, so it loses as m grows.
ONE_SHOT_MAX_ROWS = 16
MAX_ROWS = 64
# The one-shot receive scratch (n partials, full and folded) stays far inside
# the default scoped VMEM limit at this size.
_ONE_SHOT_MAX_SCRATCH_BYTES = 4 << 20
# One-shot fold factors, largest first: k sends m / k rows as [m, h / k].
_FOLDS = (4, 2)
_LANES = 128
_MESH = pl.DeviceIdType.MESH


def _folds(n: int, m: int, h: int, dtype) -> tuple[int, ...]:
    """The fold factors whose receive scratch fits beside the full one."""
    slot_row_bytes = n * m * jnp.dtype(dtype).itemsize
    room = _ONE_SHOT_MAX_SCRATCH_BYTES - slot_row_bytes * h
    folds = []
    for k in _FOLDS:
        if m % k == 0 and h % (k * _LANES) == 0 and slot_row_bytes * h // k <= room:
            folds.append(k)
            room -= slot_row_bytes * h // k
    return tuple(folds)


def supported(n: int, m: int, h: int, dtype) -> bool:
    """Whether an [m, h] partial of `dtype` over n ranks takes the one-shot
    kernel."""
    tile_rows = 8 * (4 // jnp.dtype(dtype).itemsize)  # packed sublane tile
    return (
        n >= 2
        and jnp.dtype(dtype) == jnp.bfloat16
        and 0 < m <= ONE_SHOT_MAX_ROWS
        and m % tile_rows == 0
        and h % _LANES == 0
        and n * m * h * jnp.dtype(dtype).itemsize <= _ONE_SHOT_MAX_SCRATCH_BYTES
    )


def fold_factors(n: int, m: int, h: int, dtype) -> tuple[int, ...]:
    """The one-shot fold factors of this partial; () when the one-shot kernel
    does not take it."""
    return _folds(n, m, h, dtype) if supported(n, m, h, dtype) else ()


def _two_shot(n: int, m: int, h: int, dtype):
    """The two-shot kernel as pallas_call(meta, x), or None when it does not
    take this partial."""
    from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

    if (
        jnp.dtype(dtype) != jnp.bfloat16
        or not ONE_SHOT_MAX_ROWS < m <= MAX_ROWS
        or not all_reduce.supported(n, m, h, pltpu.get_tpu_info())
    ):
        return None
    return all_reduce.standalone(all_reduce.make_spec(n, m, h))


def _fold(p, k):
    """[m, h] f32 -> [m, h / k] f32 whose row j * m / k + r is row r's lane
    block j (rows >= m / k of p are dropped)."""
    m, h = p.shape
    r, w = m // k, h // k
    row = lax.broadcasted_iota(jnp.int32, (m, w), 0)
    q = p[:, :w]
    for j in range(1, k):
        blk = pltpu.roll(p[:, j * w : (j + 1) * w], j * r, 0)
        q = jnp.where(row >= j * r, blk, q)
    return q


def _unfold(q, k, nv, out_ref):
    """Inverse of _fold into out_ref ([m, h]); rows >= nv are +0."""
    m, w = q.shape
    r = m // k
    row = lax.broadcasted_iota(jnp.int32, (m, w), 0)
    for j in range(k):
        blk = q if j == 0 else pltpu.roll(q, m - j * r, 0)
        out_ref[:, j * w : (j + 1) * w] = jnp.where(row < nv, blk, 0.0).astype(
            out_ref.dtype
        )


def _kernel(rank_ref, counts_ref, x_ref, out_ref, *scratch, n, folds):
    """One path per call, picked by the valid rows nv: fold k when
    m / (previous k) < nv <= m / k, else every row."""
    recv, fold_recv = scratch[0], scratch[1 : 1 + len(folds)]
    send_sem, recv_sem = scratch[1 + len(folds) :]
    me = rank_ref[0]
    m = x_ref.shape[0]
    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    counts = counts_ref[0]
    nv = jnp.where(counts >> 16 == m, counts & 0xFFFF, m)

    def exchange(src, slots):
        """src -> slot `me` of every peer's `slots`; the f32 sum of the n
        slots in mesh order, src standing in for my own (never written)."""
        pl.semaphore_wait(barrier, n)
        sends = []
        for step in range(1, n):
            copy = pltpu.make_async_remote_copy(
                src,
                slots.at[me],
                send_sem.at[step],
                recv_sem.at[me],
                device_id=(lax.rem(me + step, n),),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        for step in range(1, n):
            peer = lax.rem(me + n - step, n)
            pltpu.make_async_copy(
                slots.at[peer], slots.at[peer], recv_sem.at[peer]
            ).wait_recv()
        own = src[...].astype(jnp.float32)
        acc = jnp.zeros(own.shape, jnp.float32)
        for slot in range(n):
            acc = acc + jnp.where(me == slot, own, slots[slot].astype(jnp.float32))
        return acc, sends

    above = None  # rows the previous (larger) fold could not hold
    for k, slots in zip(folds, fold_recv):
        rows = m // k
        take = nv <= rows if above is None else (nv > above) & (nv <= rows)

        @pl.when(take)
        def _fold_path(k=k, slots=slots):
            # The own slot of `slots` is never written by a peer: stage there.
            slots[me] = _fold(x_ref[...].astype(jnp.float32), k).astype(slots.dtype)
            acc, sends = exchange(slots.at[me], slots)
            _unfold(acc, k, nv, out_ref)
            for copy in sends:
                copy.wait_send()

        above = rows

    def full_path():
        acc, sends = exchange(x_ref, recv)
        out_ref[...] = acc.astype(out_ref.dtype)
        for copy in sends:
            copy.wait_send()

    if above is None:
        full_path()
    else:
        pl.when(nv > above)(full_path)


@functools.cache
def one_shot_all_reduce(n: int, m: int, h: int, dtype=jnp.bfloat16):
    """pallas_call(rank, counts, x) -> the sum of x over the n ranks.

    rank: int32 [1], this device's index in the 1-D mesh (the same order on
    every rank); counts: int32 [1], the step's packed token counts (module
    docstring), the same on every rank; x: [m, h] of `dtype`. Call under
    shard_map over that mesh.
    """
    if not supported(n, m, h, dtype):
        raise ValueError(f"one-shot all-reduce of {dtype}[{m}, {h}] over {n} ranks")
    folds = _folds(n, m, h, dtype)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        functools.partial(_kernel, n=n, folds=folds),
        out_shape=jax.ShapeDtypeStruct((m, h), dtype),
        in_specs=[smem, smem, vmem],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((n, m, h), dtype),
            *[pltpu.VMEM((n, m, h // k), dtype) for k in folds],
            pltpu.SemaphoreType.DMA((n,)),
            pltpu.SemaphoreType.DMA((n,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name=f"one_shot_all_reduce-m_{m}-h_{h}-n_{n}",
    )


def all_reduce(
    x: jax.Array, rank: jax.Array, counts: jax.Array, *, axis: str, n: int
) -> jax.Array:
    """`x` ([m, h]) summed over mesh axis `axis` of n devices, inside
    shard_map: one-shot when `supported`, else two-shot up to MAX_ROWS, else
    `lax.psum`. rank: this device's index on the axis, one int32 of any shape;
    counts: the step's packed token counts, one int32 of any shape (see the
    module docstring; only the one-shot kernel reads them)."""
    m, h = x.shape
    if supported(n, m, h, x.dtype):
        call = one_shot_all_reduce(n, m, h, x.dtype)
        return call(rank.reshape(1), counts.reshape(1), x)
    two_shot = _two_shot(n, m, h, x.dtype)
    if two_shot is not None:
        # meta = (n_valid, rank): every row is valid, the full-matrix path.
        meta = jnp.stack([jnp.int32(m), rank.reshape(()).astype(jnp.int32)])
        return two_shot(meta, x)
    return lax.psum(x, axis)
