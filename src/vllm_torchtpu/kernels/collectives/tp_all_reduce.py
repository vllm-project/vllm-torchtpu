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
"""All-reduce of a bf16 [m, h] partial over the n ranks of a 1-D mesh in one
Pallas kernel launch.

The exchange runs in levels. A level partitions the ranks into groups of one
size g, and gives each rank a position in its group. The reduce-scatter walks
the levels in order: at level l a rank splits its current partial (h columns
at level 0, w_{l-1} after) into g column blocks of width w_l = w_{l-1} / g,
sends block p to the member at position p, and sums the g blocks it receives
in position order in f32, rounded to bf16. The all-gather walks the levels
back: at level l a rank sends its block to every member of its group, into the
member's level l - 1 buffer (the output at level 0) at the column block of its
own position. Rank r ends up owning the columns its positions name, and every
rank ends with the whole sum.

One level of all n ranks is the direct form: two exchange rounds, every rank
sending to every peer. Two levels (groups of ranks that share fast links, then
one rank per such group at each position) take four rounds and send a 1/g_0
share of the data over the links between groups; each further level adds two
rounds and divides the bytes the outer levels move again.

Peers come from tables, so any mesh order works: peer[r, l, p] is the mesh
index of the rank at position p of rank r's level-l group, and pos[r, l] is
rank r's position in it. The barrier semaphore gets one signal from every rank
at entry and is waited for n signals before the first remote copy, so every
peer's scratch and output are live. A rank writes a peer's level buffer at a
block only after receiving that block from the peer, so no write lands on data
the peer still sends. Every copy is waited before exit, so every semaphore
ends at 0.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
LANES = 128
# bf16 sublane tiling: rows travel and are summed in whole tiles.
TILE_ROWS = 16
# Rows of one f32 accumulation block (an [rows, w] f32 value stays in vregs
# for the widths used here).
SUM_ROWS = 32
_MESH = pl.DeviceIdType.MESH
_VMEM_HEADROOM = 1.5
_VMEM_SLACK = 4 << 20
# Scratch the kernel may take; larger row counts (prefill chunks) run the
# psum instead.
VMEM_BUDGET = 12 << 20


@dataclasses.dataclass(frozen=True)
class Levels:
    """The exchange's levels over n ranks (hashable; a jit key)."""

    sizes: tuple[int, ...]  # group size at each level
    peer: tuple[int, ...]  # [n, levels, max(sizes)], row-major
    pos: tuple[int, ...]  # [n, levels], row-major

    @property
    def n(self) -> int:
        return math.prod(self.sizes)

    @property
    def gmax(self) -> int:
        return max(self.sizes)


def direct_levels(n: int) -> Levels:
    """One level of all n ranks in mesh order."""
    return Levels((n,), tuple(p for _ in range(n) for p in range(n)), tuple(range(n)))


def indexed_levels(index, sizes) -> Levels:
    """Levels from a mixed-radix index: index[r][l] is rank r's position at
    level l (0 <= index[r][l] < sizes[l], every combination once); rank r's
    level-l group is the ranks whose index differs from r's only at l."""
    sizes = tuple(int(g) for g in sizes)
    index = [tuple(int(p) for p in ix) for ix in index]
    n, n_levels = len(index), len(sizes)
    if math.prod(sizes) != n or sorted(index) != sorted(np.ndindex(*sizes)):
        raise ValueError(f"index {index} does not cover sizes {sizes} once")
    rank_of = {ix: r for r, ix in enumerate(index)}
    gmax = max(sizes)
    peer = np.zeros((n, n_levels, gmax), np.int64)
    for r, ix in enumerate(index):
        for level, g in enumerate(sizes):
            for p in range(g):
                peer[r, level, p] = rank_of[ix[:level] + (p,) + ix[level + 1 :]]
    pos = np.asarray(index, np.int64)
    return Levels(sizes, tuple(peer.ravel().tolist()), tuple(pos.ravel().tolist()))


def grouped_levels(groups) -> Levels:
    """Two levels: `groups` (mesh indices, equal sizes, members in the order
    given), then for each position the ranks at that position of every group,
    in the order of `groups`."""
    groups = [[int(r) for r in g] for g in groups]
    g0 = len(groups[0])
    if any(len(g) != g0 for g in groups):
        raise ValueError(f"groups {groups} differ in size")
    index = {r: (p, b) for b, g in enumerate(groups) for p, r in enumerate(g)}
    if sorted(index) != list(range(g0 * len(groups))):
        raise ValueError(f"groups {groups} are not a partition of the ranks")
    return indexed_levels([index[r] for r in range(len(index))], (g0, len(groups)))


@dataclasses.dataclass(frozen=True)
class Plan:
    """Static geometry of one all-reduce (hashable; a jit key)."""

    m: int
    h: int
    levels: Levels

    @property
    def n(self) -> int:
        return self.levels.n

    def width(self, level: int) -> int:
        """Columns a rank holds after reduce-scattering through `level`."""
        return self.h // math.prod(self.levels.sizes[: level + 1])


def supported(m: int, h: int, levels: Levels) -> bool:
    """Whether every level's blocks are lane aligned, rows whole tiles and
    the scratch within VMEM_BUDGET."""
    if levels.n < 2 or m < TILE_ROWS or m % TILE_ROWS:
        return False
    w = h
    for g in levels.sizes:
        if w % g or (w // g) % LANES:
            return False
        w //= g
    return vmem_bytes(Plan(m, h, levels)) <= VMEM_BUDGET


def make_plan(m: int, h: int, levels: Levels) -> Plan:
    if not supported(m, h, levels):
        raise ValueError(
            f"all-reduce of [{m}, {h}] at levels {levels.sizes} needs rows a "
            f"multiple of {TILE_ROWS} and {LANES}-lane blocks at every level"
        )
    return Plan(m, h, levels)


def kernel_name(plan: Plan) -> str:
    sizes = "x".join(str(g) for g in plan.levels.sizes)
    return f"tp_all_reduce-m_{plan.m}-h_{plan.h}-l_{sizes}"


def vmem_bytes(plan: Plan) -> int:
    """Scratch bytes: per level the g received blocks and the summed block,
    plus the f32 accumulator."""
    total = 0
    for level, g in enumerate(plan.levels.sizes):
        w = plan.width(level)
        total += (g + 1) * plan.m * w * 2 + min(plan.m, SUM_ROWS) * w * 4
    return total


def _scratch(plan: Plan) -> list:
    out = []
    for level, g in enumerate(plan.levels.sizes):
        w = plan.width(level)
        out += [
            pltpu.VMEM((g, plan.m, w), BF16),
            pltpu.VMEM((plan.m, w), BF16),
            *[pltpu.SemaphoreType.DMA((g,)) for _ in range(4)],
        ]
    return [*out, pltpu.SemaphoreType.DMA((2 * len(plan.levels.sizes),))]


def _block(ref, p, w):
    """Column block p (traced) of width w of a 2-D ref."""
    return ref.at[:, pl.ds(pl.multiple_of(p * w, w), w)]


def _sum_blocks(recv, out, g):
    """out = the f32 sum of recv[0..g) in slot order, rounded to out's dtype."""
    m = out.shape[0]
    rb = math.gcd(m, SUM_ROWS)

    def body(i, carry):
        r = pl.multiple_of(i * rb, rb)
        acc = recv[0, pl.ds(r, rb), :].astype(F32)
        for q in range(1, g):
            acc = acc + recv[q, pl.ds(r, rb), :].astype(F32)
        out[pl.ds(r, rb), :] = acc.astype(out.dtype)
        return carry

    lax.fori_loop(0, m // rb, body, 0)


def _kernel(plan: Plan, me_ref, peer_ref, pos_ref, x_ref, o_ref, *scr):
    lv = plan.levels
    n_levels, gmax = len(lv.sizes), lv.gmax
    per = [scr[6 * i : 6 * i + 6] for i in range(n_levels)]
    loc = scr[6 * n_levels]
    me = me_ref[0]

    def my_pos(level):
        return pos_ref[me * n_levels + level]

    def peer_at(level, p):
        return peer_ref[(me * n_levels + level) * gmax + p]

    barrier = pltpu.get_barrier_semaphore()
    for d in range(lv.n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, lv.n)

    sends = []

    def exchange(level, g, src_of, dst_of, own_sem, send_sem, recv_sem):
        """Start src_of(p) -> member p's dst_of(mine) for every p, wait for
        every member's copy into my dst_of(q)."""
        mine = my_pos(level)
        own = pltpu.make_async_copy(src_of(mine), dst_of(mine), own_sem)
        own.start()
        for step in range(1, g):
            p = lax.rem(mine + step, g)
            copy = pltpu.make_async_remote_copy(
                src_of(p),
                dst_of(mine),
                send_sem.at[step],
                recv_sem.at[mine],
                device_id=(peer_at(level, p),),
                device_id_type=_MESH,
            )
            copy.start()
            sends.append(copy)
        own.wait()
        for step in range(1, g):
            q = lax.rem(mine + g - step, g)
            pltpu.make_async_copy(dst_of(q), dst_of(q), recv_sem.at[q]).wait_recv()

    src = x_ref
    for level, g in enumerate(lv.sizes):
        recv, part, rs_send, rs_recv, _, _ = per[level]
        w = plan.width(level)
        exchange(
            level,
            g,
            functools.partial(_block, src, w=w),
            lambda p, recv=recv: recv.at[p],
            loc.at[2 * level],
            rs_send,
            rs_recv,
        )
        _sum_blocks(recv, part, g)
        src = part

    for level in reversed(range(n_levels)):
        g = lv.sizes[level]
        _, part, _, _, ag_send, ag_recv = per[level]
        dst = o_ref if level == 0 else per[level - 1][1]
        exchange(
            level,
            g,
            lambda p, part=part: part,
            functools.partial(_block, dst, w=plan.width(level)),
            loc.at[2 * level + 1],
            ag_send,
            ag_recv,
        )

    for copy in sends:
        copy.wait_send()


def tables(levels: Levels) -> tuple[np.ndarray, np.ndarray]:
    """The peer and position tables as int32 arrays, the kernel's operands."""
    return (
        np.asarray(levels.peer, np.int32),
        np.asarray(levels.pos, np.int32),
    )


def all_reduce_call(plan: Plan):
    """pallas_call(rank, peer, pos, x) -> sum over the mesh of x.

    rank: int32 [1], this device's mesh index; peer, pos: `tables(levels)`
    (replicated); x and out: bf16 [m, h] in HBM. Call under shard_map over the
    1-D mesh the tables index.
    """
    limit = int(vmem_bytes(plan) * _VMEM_HEADROOM) + _VMEM_SLACK
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_kernel, plan),
        out_shape=jax.ShapeDtypeStruct((plan.m, plan.h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=[hbm],
            out_specs=hbm,
            scratch_shapes=_scratch(plan),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=limit, collective_id=COLLECTIVE_ID
        ),
        name=kernel_name(plan),
    )


def all_reduce(x, rank, levels: Levels, axis_name: str):
    """Per-rank body under shard_map: the kernel where `supported`, else a
    psum over `axis_name`. x: [m, h] bf16; rank: int32 [1] or [1, 1]."""
    m, h = x.shape
    if x.dtype != BF16 or not supported(m, h, levels):
        return lax.psum(x, axis_name)
    peer, pos = tables(levels)
    call = all_reduce_call(make_plan(m, h, levels))
    return call(
        rank.reshape((1,)).astype(jnp.int32), jnp.asarray(peer), jnp.asarray(pos), x
    )


def selftest_inputs(n: int, m: int, h: int) -> np.ndarray:
    """[n, m, h] f32 partials whose partial and full sums are integers exact
    in bf16 and differ between ranks, rows and 128-lane blocks, so a block
    that lands at the wrong rank, row or column changes the sum."""
    d = np.arange(n)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :] // LANES
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
