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
"""Reduce-scatter and all-gather of a bf16 [rows, hidden] block over the 16
cores of a 2x2x2 slice of 2-core chips, or the 8 cores of a 2x2 plane of one
(a pipeline stage's 4 chips), as rotated halving-doubling by remote DMAs.

Today's XLA collectives over the 16 cores run one ring in mesh order, which
keeps one chip link per direction busy. Halving-doubling crosses the chip-mate
link and the x, y and z chip links one after another. The rotated form splits
the columns into three parts and runs three halving-doublings at once, each
taking the chip axes in another order (x y z, y z x, z x y), so every chip link
carries a part in every phase. Over 8 cores it is two parts on the plane's two
chip axes (x y, y x), each with two chip phases.

    reduce_scatter  The chip-mate phase first (each core sends its mate the 8
                    row blocks the mate's chip half owns and adds the 8 it
                    receives, each block's first chip phase sent as soon as its
                    sum is done), then three chip phases, each sending half of
                    the blocks still held to the axis neighbour (same core
                    index) and adding the half it receives. Each add reads two
                    bf16 blocks, adds in float32 and rounds to bf16, as XLA's
                    bf16 reduce-scatter rounds every partial sum.
    all_gather      Three chip phases, each sending every block held so far to
                    the axis neighbour, each block forwarded to the chip-mate
                    as it lands. No arithmetic: the output is bitwise the
                    tiled all-gather's.

(Over 8 cores: 4 blocks to the mate and two chip phases.)

Row block m of the [cores r, hidden] block is the sum (reduce-scatter) or the
shard (all-gather) of the core at mesh index m, as ``lax.psum_scatter`` and
``lax.all_gather`` with ``tiled=True`` over the mesh axis leave them. The mesh
may list the cores in any order: ``peer_table`` reads each core's chip
coordinates and core index and writes, per mesh index, the peers and the row
blocks of every phase. The kernels read the group size off the table's length.

Under the torch bridge the core's own index arrives as data (an int32 [1] in
SMEM) and peers take the dict form keyed by the axis name; every wait goes on a
local descriptor of the same bytes (small_collectives/common.py).
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

CORES = 16
LANES = 128
# Barrier semaphore group; the other collective kernels use 0, 5, 7, 9, 11 and
# 13. Both kernels here signal the same four peers, so they share one group.
COLLECTIVE_ID = 15
AXES = ("x", "y", "z")
TABLE_WIDTH = 64
MESH = pl.DeviceIdType.MESH

# Within chip phase k: the received slots in the order the next phase needs
# them (a group of n chip axes takes the phases k < n).
_PRIORITIES = {2: (2, 3, 1, 0), 1: (1, 0), 0: (0,)}


class Schedule:
    """The rotated halving-doubling over 2^n chips of 2 cores on n chip axes
    (n = 3: a 2x2x2 slice, 16 cores; n = 2: a 2x2 plane, 8 cores): n parts,
    each taking the chip axes in another rotation.

    Reduce-scatter scratch per part: 2^n slots for the chip-mate's partial
    sums (they become the sums), then 2^(n-1), ..., 1 slots for the blocks
    received in the chip phases (phase k, the part's k-th gather axis,
    receives 2^k). Table columns: the partner per (part, chip phase), the
    mate, then the per-part block columns of each kind."""

    def __init__(self, n):
        self.n = n
        self.cores = 2 ** (n + 1)
        self.parts = n
        self.mate = 2**n
        self.chip = 2**n - 1
        self.slots = 2 ** (n + 1) - 1
        self.top = n - 1
        self.base = {self.top: 2**n}
        for k in range(self.top, 0, -1):
            self.base[k - 1] = self.base[k] + 2**k
        self.priority = {k: _PRIORITIES[k] for k in range(n)}
        self.sends = {
            k: tuple(s + 2**k for s in self.priority[k]) for k in self.priority
        }
        self.mate_order = self.sends[self.top] + self.priority[self.top]
        self.partner = 0
        self.mate_col = n * self.parts
        self.rs_to_mate = self.mate_col + 1
        self.rs_own = self.rs_to_mate + self.mate * self.parts
        self.ag_send = self.mate_col + 1
        self.ag_recv = self.ag_send + self.chip * self.parts
        assert self.rs_own + self.mate * self.parts <= TABLE_WIDTH


SCHEDULES = {s.cores: s for s in (Schedule(3), Schedule(2))}
_S16 = SCHEDULES[CORES]


def schedule(cores=CORES):
    """The Schedule of a group of `cores` cores (16 or 8)."""
    if cores not in SCHEDULES:
        raise ValueError(f"the rotated collectives run over 16 or 8 cores, not {cores}")
    return SCHEDULES[cores]


def table_cores(table):
    """The group size a peer table was written for (its static length)."""
    return int(table.shape[0]) // TABLE_WIDTH


def rotations(axes):
    """The parts' chip-axis orders over `axes`: every rotation of them."""
    axes = tuple(axes)
    return tuple(axes[j:] + axes[:j] for j in range(len(axes)))


# The 2x2x2 slice's schedule, under the names the other kernels import.
ROTATIONS = rotations(AXES)
PARTS = len(ROTATIONS)
_SLOTS = _S16.slots
_BASE = _S16.base
_PRIORITY = _S16.priority
_SENDS = _S16.sends
_MATE_ORDER = _S16.mate_order
_PARTNER = _S16.partner
_MATE = _S16.mate_col
_RS_TO_MATE = _S16.rs_to_mate
_RS_OWN = _S16.rs_own
_AG_SEND = _S16.ag_send
_AG_RECV = _S16.ag_recv


class Layout:
    """The cores of a 2x2x2 slice of 2-core chips, or of a 2x2 plane of one,
    by mesh index: each core's peer on every chip axis of the group (same core
    index) and its chip-mate. ``axes`` are the chip axes the group spans."""

    def __init__(self, places):
        """``places``: (chip coords (x, y, z), core on chip) per mesh index."""
        self.places = [
            (tuple(int(c) for c in coords[:3]), int(core)) for coords, core in places
        ]
        self.index = {p: m for m, p in enumerate(self.places)}
        chips = {coords for coords, _ in self.places}
        self.values = [sorted({c[a] for c in chips if len(c) == 3}) for a in range(3)]
        self.axes = tuple(AXES[a] for a in range(3) if len(self.values[a]) > 1)
        n = len(self.axes)
        self.cores = 2 ** (n + 1)
        if (
            n not in (2, 3)
            or len(self.places) != self.cores
            or len(self.index) != self.cores
            or any(len(v) > 2 for v in self.values)
            or any(len(c) != 3 for c in chips)
            or chips != set(itertools.product(*self.values))
            or {core for _, core in self.places} - {0, 1}
        ):
            raise ValueError(
                f"the cores {self.places} are not a 2x2x2 slice of 2-core chips "
                "nor a 2x2 plane of one"
            )
        self.rotations = rotations(self.axes)
        self.schedule = SCHEDULES[self.cores]

    def peer(self, m, axis):
        coords, core = self.places[m]
        if axis == "c":
            return self.index[(coords, 1 - core)]
        moved = list(coords)
        a = AXES.index(axis)
        lo, hi = self.values[a]
        moved[a] = hi if moved[a] == lo else lo
        return self.index[(tuple(moved), core)]

    def flipped(self, m, axes):
        for axis in axes:
            m = self.peer(m, axis)
        return m

    def reduce_scatter_row(self, m):
        """Partner of each (part, chip phase), the mate, then per (part, slot i)
        the row block it sends the mate and its own row block that slot i sums.
        Slot i of a part holds the block of the core whose chip differs from
        the holder's on the axes of i's set bits (bit t: the part's t-th gather
        axis); in chip phase k the holder sends slot i (bit k set) to its
        axis-k partner, whose slot i - 2^k names the same block."""
        n = len(self.axes)
        mate = self.peer(m, "c")
        partners, to_mate, own = [], [], []
        for order in self.rotations:
            partners += [self.peer(m, order[k]) for k in range(n)]
            to_mate += [self.flipped(mate, _bits(order, i)) for i in range(2**n)]
            own += [self.flipped(m, _bits(order, i)) for i in range(2**n)]
        return partners + [mate] + to_mate + own

    def all_gather_row(self, m):
        """Partner of each (part, chip phase), the mate, then per (part, chip
        phase k, i < 2^k) the block it sends and the block it receives. Block i
        of phase k is the core whose chip differs from the holder's on the axes
        of i's set bits; the partner receives the list in the same order."""
        partners, sends, recvs = [], [], []
        for order in self.rotations:
            for k in range(len(order)):
                partner = self.peer(m, order[k])
                partners.append(partner)
                for i in range(2**k):
                    bits = [order[t] for t in range(k) if i >> t & 1]
                    sends.append(self.flipped(m, bits))
                    recvs.append(self.flipped(partner, bits))
        return partners + [self.peer(m, "c")] + sends + recvs


def _bits(order, i):
    return [order[t] for t in range(len(order)) if i >> t & 1]


def peer_table(places, kind):
    """int32 [cores * TABLE_WIDTH]: row m is mesh index m's table for `kind`
    ("reduce_scatter" or "all_gather"), over the 16 or 8 cores of `places`."""
    layout = Layout(places)
    row_of = {
        "reduce_scatter": layout.reduce_scatter_row,
        "all_gather": layout.all_gather_row,
    }[kind]
    rows = []
    for m in range(layout.cores):
        row = row_of(m)
        rows.append(row + [0] * (TABLE_WIDTH - len(row)))
    return np.asarray(rows, dtype=np.int32).reshape(-1)


def part_widths(hidden, parts=PARTS):
    """Column widths of the parts: whole 128-lane tiles, as even as they go."""
    if hidden % LANES:
        raise ValueError(f"hidden {hidden} is not a multiple of {LANES} lanes")
    tiles = hidden // LANES
    return [LANES * (tiles // parts + (j < tiles % parts)) for j in range(parts)]


def reduce_scatter_supports(rows, hidden, cores=CORES):
    """Shapes the reduce-scatter over `cores` is written for: 16-row blocks of
    whole tiles, one equal part per rotation."""
    return rows % (cores * 16) == 0 and hidden % (schedule(cores).parts * LANES) == 0


def all_gather_supports(rows, hidden, dtype=jnp.bfloat16, cores=CORES):
    """Whether all_gather over `cores` takes [rows, hidden] of `dtype`: whole
    packed row tiles (16 bf16 rows, 32 fp8 rows) and at least one lane tile
    per part."""
    tile_rows = 8 * 4 // jnp.dtype(dtype).itemsize
    return (
        rows % max(tile_rows, 16) == 0
        and hidden % LANES == 0
        and hidden >= schedule(cores).parts * LANES
    )


def _peer(p, axis, dict_ids):
    return {axis: p} if dict_ids else (p,)


def _wait(ref, sem):
    pltpu.make_async_copy(ref, ref, sem).wait()


def _barrier(peers, axis, dict_ids):
    sem = pltpu.get_barrier_semaphore()
    for p in peers:
        pl.semaphore_signal(
            sem, 1, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
        )
    pl.semaphore_wait(sem, len(peers))


def reduce_scatter(x, rank, table, *, axis, dict_ids=True, interpret=None, name=None):
    """x [cores r, hidden] bf16 (this core's partial sum) -> [r, hidden] bf16,
    the sum over the cores of row block `rank`. rank int32 [1] (this core's
    mesh index), table int32 [cores * TABLE_WIDTH] (peer_table
    "reduce_scatter"), cores 16 or 8."""
    T, H = x.shape
    cores = table_cores(table)
    if not reduce_scatter_supports(T, H, cores):
        raise ValueError(f"reduce_scatter over {cores} cores does not take [{T}, {H}]")
    g = schedule(cores)
    r = T // cores
    nsub = g.parts
    W = H // nsub
    RC = 16
    CC = 512 if W % 512 == 0 else LANES

    def slot(buf, j, s):
        return buf.at[j * g.slots + s]

    def add_into(dst, src):
        """dst += src over [r, W] bf16 VMEM blocks: float32 add, rounded to bf16."""

        def rows(a, carry):
            rs = pl.ds(pl.multiple_of(a * RC, RC), RC)

            def cols(b, carry2):
                cs = pl.ds(pl.multiple_of(b * CC, CC), CC)
                dst[rs, cs] = (
                    dst[rs, cs].astype(jnp.float32) + src[rs, cs].astype(jnp.float32)
                ).astype(jnp.bfloat16)
                return carry2

            return lax.fori_loop(0, W // CC, cols, carry)

        lax.fori_loop(0, r // RC, rows, 0)

    def kernel(rank_ref, t_ref, x_ref, o_ref, buf, tmp, lsem, send, recv, msend, osem):
        base = rank_ref[0] * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        mate = at(g.mate_col)
        _barrier([mate] + [at(g.partner + k) for k in range(g.n)], axis, dict_ids)

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        def rows_of(ref, block, j):
            return ref.at[pl.ds(block * r, r), pl.ds(j * W, W)]

        seq = [(j, i) for i in g.mate_order for j in range(nsub)]

        def own_copy(n):
            j, i = seq[n]
            return pltpu.make_async_copy(
                rows_of(x_ref, at(g.rs_own + j * g.mate + i), j),
                tmp.at[n % 2],
                lsem.at[n % 2],
            )

        own_copy(0).start()
        for i in g.mate_order:
            for j in range(nsub):
                remote(
                    rows_of(x_ref, at(g.rs_to_mate + j * g.mate + i), j),
                    slot(buf, j, i),
                    msend,
                    recv.at[j * g.slots + i],
                    mate,
                )

        done = []

        def complete(j, i):
            """Slot i of part j = the mate's partial sum + this core's own block."""
            n = len(done)
            assert seq[n] == (j, i), (seq[n], (j, i))
            if n + 1 < len(seq):
                own_copy(n + 1).start()
            own_copy(n).wait()
            _wait(slot(buf, j, i), recv.at[j * g.slots + i])
            add_into(slot(buf, j, i), tmp.at[n % 2])
            done.append((j, i))

        for k in range(g.top, -1, -1):
            for i in g.sends[k]:
                for j in range(nsub):
                    if k == g.top:
                        complete(j, i)
                    dst = g.base[k] + i - 2**k
                    remote(
                        slot(buf, j, i),
                        slot(buf, j, dst),
                        send,
                        recv.at[j * g.slots + dst],
                        at(g.partner + j * g.n + k),
                    )
            for i in g.priority[k]:
                for j in range(nsub):
                    if k == g.top:
                        complete(j, i)
                    _wait(
                        slot(buf, j, g.base[k] + i),
                        recv.at[j * g.slots + g.base[k] + i],
                    )
                    add_into(slot(buf, j, i), slot(buf, j, g.base[k] + i))
        outs = [
            pltpu.make_async_copy(slot(buf, j, 0), o_ref.at[:, pl.ds(j * W, W)], osem)
            for j in range(nsub)
        ]
        for c in outs:
            c.start()
        _wait(x_ref.at[pl.ds(0, g.mate * r)], msend)
        _wait(x_ref.at[pl.ds(0, g.chip * r)], send)
        for c in outs:
            c.wait()

    need = (nsub * g.slots + 2) * r * W * 2
    kw = {"interpret": interpret} if interpret is not None else {}
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((r, H), jnp.bfloat16),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[
            pltpu.VMEM((nsub * g.slots, r, W), jnp.bfloat16),
            pltpu.VMEM((2, r, W), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((nsub * g.slots,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=max(32 << 20, need + (8 << 20)),
        ),
        name=name or f"rotated_reduce_scatter_t{T}_h{H}",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, x.astype(jnp.bfloat16))


def all_gather(x, rank, table, *, axis, dict_ids=True, interpret=None, name=None):
    """x [r, hidden] bf16 (this core's shard) -> [cores r, hidden] bf16, row
    block m the shard of mesh index m. rank int32 [1] (this core's mesh index),
    table int32 [cores * TABLE_WIDTH] (peer_table "all_gather"), cores 16 or
    8."""
    (out,) = all_gather_many(
        (x.astype(jnp.bfloat16),),
        rank,
        table,
        axis=axis,
        dict_ids=dict_ids,
        interpret=interpret,
        name=name,
    )
    return out


def all_gather_many(xs, rank, table, *, axis, dict_ids=True, interpret=None, name=None):
    """`all_gather` of several arrays of the same row count, each in its own
    type, in one kernel: xs [r, hidden_i] -> [cores r, hidden_i], every array
    sent part by part along the same rotations as one block would be."""
    r = xs[0].shape[0]
    cores = table_cores(table)
    for x in xs:
        if x.shape[0] != r or not all_gather_supports(r, x.shape[1], x.dtype, cores):
            raise ValueError(
                f"all_gather over {cores} cores does not take "
                f"{x.dtype}[{x.shape[0]}, {x.shape[1]}]"
            )
    g = schedule(cores)
    T = cores * r
    nsub = g.parts
    count = len(xs)
    widths = [part_widths(x.shape[1], nsub) for x in xs]
    starts = [[sum(w[:j]) for j in range(nsub)] for w in widths]

    def kernel(rank_ref, t_ref, *refs):
        x_refs, o_refs = refs[:count], refs[count : 2 * count]
        stages = refs[2 * count : 3 * count]
        lsem, send, recv, msend, mrecv = refs[3 * count :]
        me = rank_ref[0]
        base = me * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        def blk(a, block, j):
            return o_refs[a].at[pl.ds(block * r, r), pl.ds(starts[a][j], widths[a][j])]

        def own(a, j):
            return x_refs[a].at[:, pl.ds(starts[a][j], widths[a][j])]

        mate = at(g.mate_col)
        peers = [at(g.partner + j * g.n + k) for j in range(nsub) for k in range(g.n)]
        _barrier([mate] + peers[: g.n], axis, dict_ids)

        local_in = [
            pltpu.make_async_copy(x_refs[a], stages[a], lsem.at[a])
            for a in range(count)
        ]
        for copy in local_in:
            copy.start()

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        for j in range(nsub):
            for a in range(count):
                remote(own(a, j), blk(a, me, j), msend, mrecv, mate)
        for k in range(g.n + 1):
            for j in range(nsub):
                if k > 0:
                    for i in range(2 ** (k - 1)):
                        n = j * g.chip + 2 ** (k - 1) - 1 + i
                        block = at(g.ag_recv + n)
                        for a in range(count):
                            _wait(blk(a, block, j), recv.at[a * g.chip * nsub + n])
                        for a in range(count):
                            remote(
                                blk(a, block, j), blk(a, block, j), msend, mrecv, mate
                            )
                if k < g.n:
                    partner = peers[j * g.n + k]
                    for i in range(2**k):
                        n = j * g.chip + 2**k - 1 + i
                        block = at(g.ag_send + n)
                        for a in range(count):
                            src = own(a, j) if i == 0 else blk(a, block, j)
                            remote(
                                src,
                                blk(a, block, j),
                                send,
                                recv.at[a * g.chip * nsub + n],
                                partner,
                            )
        local_out = []
        for a in range(count):
            local_in[a].wait()
            copy = pltpu.make_async_copy(
                stages[a], o_refs[a].at[pl.ds(me * r, r)], lsem.at[count + a]
            )
            copy.start()
            local_out.append(copy)
        for a in range(count):
            _wait(o_refs[a].at[pl.ds(0, g.chip * r)], send)
            _wait(o_refs[a].at[pl.ds(0, g.mate * r)], msend)
            _wait(o_refs[a].at[pl.ds(0, g.mate * r)], mrecv)
        for copy in local_out:
            copy.wait()

    kw = {"interpret": interpret} if interpret is not None else {}
    hidden = "_".join(str(x.shape[1]) for x in xs)
    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((T, x.shape[1]), x.dtype) for x in xs),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            *(pl.BlockSpec(memory_space=pl.ANY) for _ in xs),
        ],
        out_specs=tuple(pl.BlockSpec(memory_space=pl.ANY) for _ in xs),
        scratch_shapes=[
            *(pltpu.VMEM(x.shape, x.dtype) for x in xs),
            pltpu.SemaphoreType.DMA((2 * count,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((g.chip * nsub * count,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=32 << 20
        ),
        name=name or f"rotated_all_gather_t{T}_h{hidden}",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, *xs)


def _chunked(x, rows, call):
    """`call` on each `rows`-row chunk of x, in order, concatenated."""
    outs = [call(x[c * rows : (c + 1) * rows]) for c in range(x.shape[0] // rows)]
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0)


def reduce_scatter_chunks(x, rank, table, *, axis, chunk, dict_ids=True):
    """One reduce_scatter per `chunk`-row chunk of x, the outputs in chunk
    order: `lax.psum_scatter(tiled=True)` of each chunk, concatenated."""
    return _chunked(
        x, chunk, lambda c: reduce_scatter(c, rank, table, axis=axis, dict_ids=dict_ids)
    )


def all_gather_chunks(x, rank, table, *, axis, chunk, dict_ids=True):
    """One all_gather per `chunk`-row chunk of this core's rows x, the outputs
    in chunk order: `lax.all_gather(tiled=True)` of each chunk, concatenated."""
    return _chunked(
        x, chunk, lambda c: all_gather(c, rank, table, axis=axis, dict_ids=dict_ids)
    )


def all_gather_many_chunks(xs, rank, table, *, axis, chunk, dict_ids=True):
    """`all_gather_chunks` of several arrays of the same rows in one kernel
    per chunk: the outputs of each array in chunk order."""
    calls = [
        all_gather_many(
            [x[c * chunk : (c + 1) * chunk] for x in xs],
            rank,
            table,
            axis=axis,
            dict_ids=dict_ids,
        )
        for c in range(xs[0].shape[0] // chunk)
    ]
    if len(calls) == 1:
        return calls[0]
    return tuple(jnp.concatenate(parts, 0) for parts in zip(*calls))


_FUSED_VMEM_MAX = 56 << 20


def matmul_reduce_scatter_supports(rows, k, hidden, w_dtype, cores=CORES):
    """Shapes the fused projection and reduce-scatter over `cores` is written
    for: the reduce-scatter's shapes, an fp8 weight of whole lane tiles, and
    the weight, the quantized rows and the scratch inside the core's VMEM."""
    if not reduce_scatter_supports(rows, hidden, cores) or w_dtype != jnp.float8_e4m3fn:
        return False
    if k % LANES:
        return False
    return _matmul_reduce_scatter_vmem(rows, k, hidden, cores) <= _FUSED_VMEM_MAX


def _matmul_reduce_scatter_vmem(rows, k, hidden, cores=CORES):
    g = schedule(cores)
    r = rows // cores
    nsub = g.parts
    W = hidden // nsub
    blocks = (nsub * g.slots + g.mate * nsub + 2) * r * W * 2
    padded_r = -(-r // 32) * 32
    return (
        blocks
        + k * hidden
        + cores * padded_r * k
        + cores * padded_r * LANES * 4
        + 8 * hidden * 4
    )


def matmul_reduce_scatter(
    x_q,
    x_scale,
    w_q,
    w_s,
    rank,
    table,
    *,
    axis,
    dict_ids=True,
    interpret=None,
    name=None,
):
    """This core's rows of the sum over the cores of the per-channel fp8
    projection of x, in one kernel: the projection's row blocks are computed
    in the order the rotated reduce-scatter sends them, each sent while the
    next is computed.

    x_q [cores r, k] fp8 and x_scale [cores r, 1] float32 are ``quantize_tensor``
    of the core's activations x; w_q [k, hidden] fp8 and w_s [hidden] float32
    the weight and its per-channel scale. Each block is
    bf16(float32(x_q . w_q) * x_scale * w_s), ``xla_quantized_matmul``'s
    expression; the sum is ``reduce_scatter``'s. Returns [r, hidden] bf16:
    row block `rank` of the sum."""
    T, K = x_q.shape
    H = w_q.shape[1]
    cores = table_cores(table)
    if not matmul_reduce_scatter_supports(T, K, H, w_q.dtype, cores):
        raise ValueError(
            f"matmul_reduce_scatter over {cores} cores does not take "
            f"[{T}, {K}] x [{K}, {H}]"
        )
    g = schedule(cores)
    r = T // cores
    nsub = g.parts
    W = H // nsub
    RC = 16
    CC = 512 if W % 512 == 0 else LANES

    def slot(buf, j, s):
        return buf.at[j * g.slots + s]

    def add_into(dst, src):
        def rows(a, carry):
            rs = pl.ds(pl.multiple_of(a * RC, RC), RC)

            def cols(b, carry2):
                cs = pl.ds(pl.multiple_of(b * CC, CC), CC)
                dst[rs, cs] = (
                    dst[rs, cs].astype(jnp.float32) + src[rs, cs].astype(jnp.float32)
                ).astype(jnp.bfloat16)
                return carry2

            return lax.fori_loop(0, W // CC, cols, carry)

        lax.fori_loop(0, r // RC, rows, 0)

    def kernel(
        rank_ref,
        t_ref,
        xq_ref,
        xs_ref,
        w_ref,
        ws_ref,
        o_ref,
        buf,
        stage,
        tmp,
        send,
        recv,
        msend,
        osem,
    ):
        base = rank_ref[0] * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        def project(dst, block, j):
            """dst [r, W] = row block `block` of the partial, column part j."""
            xq = xq_ref[block]
            xs = xs_ref[block]

            def cols(b, carry):
                cs = pl.ds(pl.multiple_of(j * W + b * CC, CC), CC)
                y = lax.dot_general(
                    xq,
                    w_ref[:, cs],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dst[:, pl.ds(pl.multiple_of(b * CC, CC), CC)] = (
                    y * xs * ws_ref[:, cs]
                ).astype(jnp.bfloat16)
                return carry

            lax.fori_loop(0, W // CC, cols, 0)

        mate = at(g.mate_col)
        _barrier([mate] + [at(g.partner + k) for k in range(g.n)], axis, dict_ids)

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        n = 0
        for i in g.mate_order:
            for j in range(nsub):
                project(stage.at[n], at(g.rs_to_mate + j * g.mate + i), j)
                remote(
                    stage.at[n], slot(buf, j, i), msend, recv.at[j * g.slots + i], mate
                )
                n += 1

        done = []

        def complete(j, i):
            """Slot i of part j = the mate's partial sum + this core's own block."""
            k = len(done)
            project(tmp.at[k % 2], at(g.rs_own + j * g.mate + i), j)
            _wait(slot(buf, j, i), recv.at[j * g.slots + i])
            add_into(slot(buf, j, i), tmp.at[k % 2])
            done.append((j, i))

        for k in range(g.top, -1, -1):
            for i in g.sends[k]:
                for j in range(nsub):
                    if k == g.top:
                        complete(j, i)
                    dst = g.base[k] + i - 2**k
                    remote(
                        slot(buf, j, i),
                        slot(buf, j, dst),
                        send,
                        recv.at[j * g.slots + dst],
                        at(g.partner + j * g.n + k),
                    )
            for i in g.priority[k]:
                for j in range(nsub):
                    if k == g.top:
                        complete(j, i)
                    _wait(
                        slot(buf, j, g.base[k] + i),
                        recv.at[j * g.slots + g.base[k] + i],
                    )
                    add_into(slot(buf, j, i), slot(buf, j, g.base[k] + i))
        outs = [
            pltpu.make_async_copy(slot(buf, j, 0), o_ref.at[:, pl.ds(j * W, W)], osem)
            for j in range(nsub)
        ]
        for c in outs:
            c.start()
        _wait(stage, msend)
        _wait(buf.at[pl.ds(0, g.chip * nsub)], send)
        for c in outs:
            c.wait()

    need = _matmul_reduce_scatter_vmem(T, K, H, cores)
    kw = {"interpret": interpret} if interpret is not None else {}
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((r, H), jnp.bfloat16),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=[
            pltpu.VMEM((nsub * g.slots, r, W), jnp.bfloat16),
            pltpu.VMEM((g.mate * nsub, r, W), jnp.bfloat16),
            pltpu.VMEM((2, r, W), jnp.bfloat16),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((nsub * g.slots,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(32 << 20, need + (8 << 20)), 64 << 20),
        ),
        name=name or f"rotated_matmul_reduce_scatter_t{T}_k{K}_h{H}",
        **kw,
    )(
        rank.reshape(1).astype(jnp.int32),
        table,
        x_q.reshape(cores, r, K),
        x_scale.astype(jnp.float32).reshape(cores, r, 1),
        w_q,
        w_s.astype(jnp.float32).reshape(1, H),
    )


def matmul_reduce_scatter_chunks(
    x_q, x_scale, w_q, w_s, rank, table, *, axis, chunk, dict_ids=True
):
    """One matmul_reduce_scatter per `chunk`-row chunk of the core's quantized
    activations, the outputs in chunk order: the per-chunk reduce-scatter of
    ``xla_quantized_matmul``, concatenated."""
    outs = [
        matmul_reduce_scatter(
            x_q[c * chunk : (c + 1) * chunk],
            x_scale[c * chunk : (c + 1) * chunk],
            w_q,
            w_s,
            rank,
            table,
            axis=axis,
            dict_ids=dict_ids,
        )
        for c in range(x_q.shape[0] // chunk)
    ]
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0)
