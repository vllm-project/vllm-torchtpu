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
cores of a 2x2x2 slice or the 8 cores of a 2x2x1 slice of 2-core chips, as
rotated halving-doubling by remote DMAs.

Today's XLA collectives over the slice run one ring in mesh order, which keeps
one chip link per direction busy. Halving-doubling crosses the chip-mate link
and the active chip axes one after another. The rotated form splits the columns
into one part per active chip axis (three parts on 2x2x2: x y z, y z x, z x y;
two parts on 2x2x1: x y, y x) and runs the halving-doublings at once, each
taking the chip axes in another cyclic order, so every active chip link carries
a part in every phase.

    reduce_scatter  The chip-mate phase first (each core sends its mate the 8
                    or 4 row blocks the mate's chip half owns and adds the half
                    it receives, each block's first chip phase sent as soon as
                    its sum is done), then 3 (or 2) chip phases, each sending
                    half of the blocks still held to the axis neighbour (same
                    core index) and adding the half it receives. Each add reads
                    two bf16 blocks, adds in float32 and rounds to bf16, as
                    XLA's bf16 reduce-scatter rounds every partial sum.
    all_gather      3 (or 2) chip phases, each sending every block held so far
                    to the axis neighbour, each block forwarded to the
                    chip-mate as it lands. No arithmetic: the output is bitwise
                    the tiled all-gather's.

Row block m of the [cores * r, hidden] block is the sum (reduce-scatter) or the
shard (all-gather) of the core at mesh index m, as ``lax.psum_scatter`` and
``lax.all_gather`` with ``tiled=True`` over the mesh axis leave them. The mesh
may list the cores in any order: ``peer_table`` reads each core's chip
coordinates and core index and writes, per mesh index, the peers and the row
blocks of every phase.

Under the torch bridge the core's own index arrives as data (an int32 [1] in
SMEM) and peers take the dict form keyed by the axis name; every wait goes on a
local descriptor of the same bytes (small_collectives/common.py).
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

CORES = 16
SUPPORTED_CORES = (8, 16)
LANES = 128
# Barrier semaphore group; the other collective kernels use 0, 5, 7, 9, 11 and
# 13. Both kernels here signal the same peers, so they share one group.
COLLECTIVE_ID = 15
ROTATIONS = (("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y"))
ROTATIONS_8 = (("x", "y"), ("y", "x"))
PARTS = len(ROTATIONS)
AXES = ("x", "y", "z")
TABLE_WIDTH = 64
MESH = pl.DeviceIdType.MESH


@dataclasses.dataclass(frozen=True)
class _Spec:
    cores: int
    chips: int
    phases: int
    nsub: int
    slots: int
    base: dict[int, int]
    priority: dict[int, tuple[int, ...]]
    sends: dict[int, tuple[int, ...]]
    mate_order: tuple[int, ...]
    phase_ks: tuple[int, ...]
    ag_blocks: int
    partner: int
    mate: int
    rs_to_mate: int
    rs_own: int
    ag_send: int
    ag_recv: int


def _make_spec(cores: int) -> _Spec:
    if cores == 16:
        phases, nsub = 3, 3
        priority = {2: (2, 3, 1, 0), 1: (1, 0), 0: (0,)}
    elif cores == 8:
        phases, nsub = 2, 2
        priority = {1: (1, 0), 0: (0,)}
    else:
        raise ValueError(f"rotated_collectives supports {SUPPORTED_CORES} cores, got {cores}")
    chips = cores // 2
    slots = 2 * chips - 1
    base = {k: 2 * chips - 2 ** (k + 1) for k in range(phases)}
    sends = {k: tuple(s + 2**k for s in priority[k]) for k in priority}
    top = phases - 1
    mate_order = sends[top] + priority[top]
    phase_ks = tuple(range(top, -1, -1))
    ag_blocks = chips - 1
    partner = 0
    mate = phases * nsub
    rs_to_mate = mate + 1
    rs_own = rs_to_mate + chips * nsub
    ag_send = mate + 1
    ag_recv = ag_send + ag_blocks * nsub
    return _Spec(
        cores=cores,
        chips=chips,
        phases=phases,
        nsub=nsub,
        slots=slots,
        base=base,
        priority=priority,
        sends=sends,
        mate_order=mate_order,
        phase_ks=phase_ks,
        ag_blocks=ag_blocks,
        partner=partner,
        mate=mate,
        rs_to_mate=rs_to_mate,
        rs_own=rs_own,
        ag_send=ag_send,
        ag_recv=ag_recv,
    )


_SPECS = {c: _make_spec(c) for c in SUPPORTED_CORES}
_SPEC_16 = _SPECS[16]

# 16-core module constants retained for callers and unit tests.
_SLOTS = _SPEC_16.slots
_BASE = _SPEC_16.base
_PRIORITY = _SPEC_16.priority
_SENDS = _SPEC_16.sends
_MATE_ORDER = _SPEC_16.mate_order
_PARTNER = _SPEC_16.partner
_MATE = _SPEC_16.mate
_RS_TO_MATE = _SPEC_16.rs_to_mate
_RS_OWN = _SPEC_16.rs_own
_AG_SEND = _SPEC_16.ag_send
_AG_RECV = _SPEC_16.ag_recv


def spec_for(cores: int) -> _Spec:
    """Schedule and table layout for ``cores`` (8 or 16)."""
    if cores not in _SPECS:
        raise ValueError(
            f"rotated_collectives supports {SUPPORTED_CORES} cores, got {cores}"
        )
    return _SPECS[cores]


def cores_of_table(table) -> int:
    """Number of mesh cores encoded in ``table`` ([cores * TABLE_WIDTH])."""
    size = int(np.size(table) if isinstance(table, np.ndarray) else table.size)
    if size % TABLE_WIDTH or (size // TABLE_WIDTH) not in _SPECS:
        raise ValueError(
            f"peer table size {size} is not {SUPPORTED_CORES} * {TABLE_WIDTH}"
        )
    return size // TABLE_WIDTH


def spec_for_table(table) -> _Spec:
    return _SPECS[cores_of_table(table)]


class Layout:
    """The cores of a 2x2x2 (16-core) or 2x2x1 (8-core) slice of 2-core chips
    by mesh index: each core's peer on every active chip axis (same core index)
    and its chip-mate."""

    def __init__(self, places):
        """``places``: (chip coords (x, y[, z]), core on chip) per mesh index."""
        norm = []
        for coords, core in places:
            c = tuple(int(v) for v in coords[:3])
            if len(c) == 2:
                c = (*c, 0)
            norm.append((c, int(core)))
        self.places = norm
        self.index = {p: m for m, p in enumerate(self.places)}
        self.cores = len(self.places)
        chips = {coords for coords, _ in self.places}
        cores_on_chip = {core for _, core in self.places}
        axis_vals = [sorted({coords[d] for coords in chips}) for d in range(3)]
        active_dims = [d for d, vals in enumerate(axis_vals) if len(vals) > 1]
        want_axes = 3 if self.cores == 16 else 2
        axis_pair: dict[str, dict[int, int]] = {}
        axes_ok = len(active_dims) == want_axes and all(
            len(axis_vals[d]) == 2 and axis_vals[d][1] - axis_vals[d][0] == 1
            for d in active_dims
        )
        if axes_ok:
            for d in active_dims:
                a, b = axis_vals[d]
                axis_pair[AXES[d]] = {a: b, b: a}
        if (
            self.cores not in SUPPORTED_CORES
            or len(self.index) != self.cores
            or cores_on_chip != {0, 1}
            or len(chips) != self.cores // 2
            or any(len(coords) != 3 for coords in chips)
            or not axes_ok
            or not all(
                (coords, 1 - core) in self.index
                and all(
                    (
                        tuple(
                            axis_pair[AXES[d]][coords[d]] if i == d else coords[i]
                            for i in range(3)
                        ),
                        core,
                    )
                    in self.index
                    for d in active_dims
                )
                for coords, core in self.places
            )
        ):
            raise ValueError(
                f"the cores {self.places} are not a 2x2x2 slice "
                "(or 2x2x1 slice) of 2-core chips"
            )
        self._axis_pair = axis_pair
        self.axes = tuple(AXES[d] for d in active_dims)
        self.spec = spec_for(self.cores)
        self.rotations = tuple(
            self.axes[j:] + self.axes[:j] for j in range(len(self.axes))
        )

    def peer(self, m, axis):
        coords, core = self.places[m]
        if axis == "c":
            return self.index[(coords, 1 - core)]
        if axis not in self._axis_pair:
            raise ValueError(f"axis {axis!r} is not active in {self.axes}")
        d = AXES.index(axis)
        moved = list(coords)
        moved[d] = self._axis_pair[axis][coords[d]]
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
        phases = self.spec.phases
        chips = self.spec.chips
        mate = self.peer(m, "c")
        partners, to_mate, own = [], [], []
        for order in self.rotations:
            partners += [self.peer(m, order[k]) for k in range(phases)]
            to_mate += [self.flipped(mate, _bits(order, i)) for i in range(chips)]
            own += [self.flipped(m, _bits(order, i)) for i in range(chips)]
        return partners + [mate] + to_mate + own

    def all_gather_row(self, m):
        """Partner of each (part, chip phase), the mate, then per (part, chip
        phase k, i < 2^k) the block it sends and the block it receives. Block i
        of phase k is the core whose chip differs from the holder's on the axes
        of i's set bits; the partner receives the list in the same order."""
        phases = self.spec.phases
        partners, sends, recvs = [], [], []
        for order in self.rotations:
            for k in range(phases):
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
    ("reduce_scatter" or "all_gather")."""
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
    """Shapes the reduce-scatter is written for: 16-row blocks of whole tiles,
    equal parts across the active chip rotations."""
    if cores not in _SPECS:
        return False
    nsub = _SPECS[cores].nsub
    return rows % (cores * 16) == 0 and hidden % (nsub * LANES) == 0


def all_gather_supports(rows, hidden, dtype=jnp.bfloat16, cores=CORES):
    """Whether all_gather takes [rows, hidden] of `dtype`: whole packed row
    tiles (16 bf16 rows, 32 fp8 rows) and at least one lane tile per part."""
    if cores not in _SPECS:
        return False
    nsub = _SPECS[cores].nsub
    tile_rows = 8 * 4 // jnp.dtype(dtype).itemsize
    return (
        rows % max(tile_rows, 16) == 0
        and hidden % LANES == 0
        and hidden >= nsub * LANES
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


_RS_FAST_VMEM_MAX = 54 << 20
_AG_VMEM_MAX = 48 << 20


def reduce_scatter(
    x, rank, table, *, axis, dict_ids=True, fast=False, interpret=None, name=None
):
    """x [cores * r, hidden] bf16 (this core's partial sum) -> [r, hidden] bf16,
    the sum over the cores of row block `rank`. rank int32 [1] (this core's mesh
    index), table int32 [cores * TABLE_WIDTH] (peer_table "reduce_scatter")."""
    spec = spec_for_table(table)
    cores, chips, phases, nsub, slots = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.slots,
    )
    T, H = x.shape
    if not reduce_scatter_supports(T, H, cores=cores):
        raise ValueError(
            f"reduce_scatter ({cores} cores) does not take [{T}, {H}]"
        )
    r = T // cores
    W = H // nsub
    RC = 16
    CC = 512 if W % 512 == 0 else LANES
    top_k = phases - 1
    buf_bytes = nsub * slots * r * W * 2
    x_bytes = T * H * 2
    use_fast = bool(fast) and (buf_bytes + x_bytes <= _RS_FAST_VMEM_MAX)
    fast_order = (7, 6, 3, 5, 2, 4, 1, 0) if cores == 16 else (3, 2, 1, 0)

    def slot(buf, j, s):
        return buf.at[j * slots + s]

    def add_into(dst, src):
        """dst += src over [r, W] bf16 VMEM blocks: float32 add, rounded to bf16."""
        step_r = 32 if r >= 32 and r % 32 == 0 else RC
        step_c = W if W <= 2048 else next(
            s for s in (2048, 1536, 1024, 512, LANES) if W % s == 0
        )
        if (r // step_r) * (W // step_c) * slots * nsub <= 360:
            for a in range(0, r, step_r):
                rs = pl.ds(a, step_r)
                for b in range(0, W, step_c):
                    cs = pl.ds(b, step_c)
                    dst[rs, cs] = (
                        dst[rs, cs].astype(jnp.float32)
                        + src[rs, cs].astype(jnp.float32)
                    ).astype(jnp.bfloat16)
            return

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

    if use_fast:
        def fast_kernel(
            rank_ref,
            t_ref,
            x_ref,
            o_ref,
            buf,
            x_vmem,
            lsem_mate,
            lsem_own,
            send,
            recv,
            msend,
            osem,
        ):
            base = rank_ref[0] * TABLE_WIDTH

            def at(column):
                return t_ref[base + column]

            def remote(src, dst, s, rv, p):
                pltpu.make_async_remote_copy(
                    src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
                ).start()

            def rows_of(ref, block, j):
                return ref.at[pl.ds(block * r, r), pl.ds(j * W, W)]

            mate = at(spec.mate)
            peers = [mate] + [at(spec.partner + k) for k in range(phases)]
            bsem = pltpu.get_barrier_semaphore()
            for p in peers:
                pl.semaphore_signal(
                    bsem, 1, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
                )

            # All rotations share the exact same `chips` mate-bound row blocks
            # (the other core-on-chip) and `chips` own row blocks. Stage them
            # into VMEM via contiguous [r, H] HBM bursts: `to_mate` overlaps
            # with the entry barrier, and `own` overlaps with mate ICI sends.
            for i in fast_order:
                blk = at(spec.rs_to_mate + i)
                pltpu.make_async_copy(
                    x_ref.at[pl.ds(blk * r, r)],
                    x_vmem.at[pl.ds(blk * r, r)],
                    lsem_mate,
                ).start()
            for i in fast_order:
                blk = at(spec.rs_own + i)
                pltpu.make_async_copy(
                    x_ref.at[pl.ds(blk * r, r)],
                    x_vmem.at[pl.ds(blk * r, r)],
                    lsem_own,
                ).start()

            pl.semaphore_wait(bsem, len(peers))
            _wait(x_vmem.at[pl.ds(0, chips * r)], lsem_mate)

            # Fire all mate sends from VMEM in fast_order so slots needed by
            # inter-chip phases land first without strided HBM reads.
            for i in fast_order:
                for j in range(nsub):
                    remote(
                        rows_of(x_vmem, at(spec.rs_to_mate + j * chips + i), j),
                        slot(buf, j, i),
                        msend,
                        recv.at[j * slots + i],
                        mate,
                    )

            _wait(x_vmem.at[pl.ds(0, chips * r)], lsem_own)

            outs = []
            for i in fast_order:
                for j in range(nsub):
                    _wait(slot(buf, j, i), recv.at[j * slots + i])
                    add_into(
                        slot(buf, j, i),
                        rows_of(x_vmem, at(spec.rs_own + j * chips + i), j),
                    )
                    for k in spec.phase_ks:
                        if (i >> k) & 1:
                            dst = spec.base[k] + i - (1 << k)
                            remote(
                                slot(buf, j, i),
                                slot(buf, j, dst),
                                send,
                                recv.at[j * slots + dst],
                                at(spec.partner + j * phases + k),
                            )
                            break
                        s = spec.base[k] + i
                        _wait(slot(buf, j, s), recv.at[j * slots + s])
                        add_into(slot(buf, j, i), slot(buf, j, s))
                    if i == 0:
                        c = pltpu.make_async_copy(
                            slot(buf, j, 0),
                            o_ref.at[:, pl.ds(j * W, W)],
                            osem,
                        )
                        c.start()
                        outs.append(c)

            _wait(x_vmem.at[pl.ds(0, chips * r)], msend)
            _wait(x_vmem.at[pl.ds(0, (chips - 1) * r)], send)
            for c in outs:
                c.wait()

        need = buf_bytes + x_bytes
        kw = {"interpret": interpret} if interpret is not None else {}
        return pl.pallas_call(
            fast_kernel,
            out_shape=jax.ShapeDtypeStruct((r, H), jnp.bfloat16),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((nsub * slots, r, W), jnp.bfloat16),
                pltpu.VMEM((T, H), jnp.bfloat16),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((nsub * slots,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
            compiler_params=pltpu.CompilerParams(
                collective_id=COLLECTIVE_ID,
                vmem_limit_bytes=min(max(32 << 20, need + (8 << 20)), 64 << 20),
            ),
            name=name or f"rotated_reduce_scatter_c{cores}_t{T}_h{H}_fast",
            **kw,
        )(rank.reshape(1).astype(jnp.int32), table, x.astype(jnp.bfloat16))

    def kernel(rank_ref, t_ref, x_ref, o_ref, buf, tmp, lsem, send, recv, msend, osem):
        base = rank_ref[0] * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        mate = at(spec.mate)
        _barrier(
            [mate] + [at(spec.partner + k) for k in range(phases)], axis, dict_ids
        )

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        def rows_of(ref, block, j):
            return ref.at[pl.ds(block * r, r), pl.ds(j * W, W)]

        seq = [(j, i) for i in spec.mate_order for j in range(nsub)]

        def own_copy(n):
            j, i = seq[n]
            return pltpu.make_async_copy(
                rows_of(x_ref, at(spec.rs_own + j * chips + i), j),
                tmp.at[n % 2],
                lsem.at[n % 2],
            )

        own_copy(0).start()
        for i in spec.mate_order:
            for j in range(nsub):
                remote(
                    rows_of(x_ref, at(spec.rs_to_mate + j * chips + i), j),
                    slot(buf, j, i),
                    msend,
                    recv.at[j * slots + i],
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
            _wait(slot(buf, j, i), recv.at[j * slots + i])
            add_into(slot(buf, j, i), tmp.at[n % 2])
            done.append((j, i))

        for k in spec.phase_ks:
            for i in spec.sends[k]:
                for j in range(nsub):
                    if k == top_k:
                        complete(j, i)
                    dst = spec.base[k] + i - 2**k
                    remote(
                        slot(buf, j, i),
                        slot(buf, j, dst),
                        send,
                        recv.at[j * slots + dst],
                        at(spec.partner + j * phases + k),
                    )
            for i in spec.priority[k]:
                for j in range(nsub):
                    if k == top_k:
                        complete(j, i)
                    _wait(
                        slot(buf, j, spec.base[k] + i),
                        recv.at[j * slots + spec.base[k] + i],
                    )
                    add_into(slot(buf, j, i), slot(buf, j, spec.base[k] + i))
        outs = [
            pltpu.make_async_copy(slot(buf, j, 0), o_ref.at[:, pl.ds(j * W, W)], osem)
            for j in range(nsub)
        ]
        for c in outs:
            c.start()
        _wait(x_ref.at[pl.ds(0, chips * r)], msend)
        _wait(x_ref.at[pl.ds(0, (chips - 1) * r)], send)
        for c in outs:
            c.wait()

    need = (nsub * slots + 2) * r * W * 2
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
            pltpu.VMEM((nsub * slots, r, W), jnp.bfloat16),
            pltpu.VMEM((2, r, W), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((nsub * slots,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=max(32 << 20, need + (8 << 20)),
        ),
        name=name or f"rotated_reduce_scatter_c{cores}_t{T}_h{H}",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, x.astype(jnp.bfloat16))


def all_gather(
    x, rank, table, *, axis, dict_ids=True, vmem=False, interpret=None, name=None
):
    """x [r, hidden] bf16 (this core's shard) -> [cores * r, hidden] bf16, row
    block m the shard of mesh index m. rank int32 [1] (this core's mesh index),
    table int32 [cores * TABLE_WIDTH] (peer_table "all_gather")."""
    (out,) = all_gather_many(
        (x.astype(jnp.bfloat16),),
        rank,
        table,
        axis=axis,
        dict_ids=dict_ids,
        vmem=vmem,
        interpret=interpret,
        name=name,
    )
    return out


def all_gather_many(
    xs, rank, table, *, axis, dict_ids=True, vmem=False, interpret=None, name=None
):
    """`all_gather` of several arrays of the same row count, each in its own
    type, in one kernel: xs [r, hidden_i] -> [cores * r, hidden_i], every array
    sent part by part along the same rotations as one block would be."""
    spec = spec_for_table(table)
    cores, chips, phases, nsub, ag_blocks = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.ag_blocks,
    )
    r = xs[0].shape[0]
    for x in xs:
        if x.shape[0] != r or not all_gather_supports(
            r, x.shape[1], x.dtype, cores=cores
        ):
            raise ValueError(
                f"all_gather ({cores} cores) does not take "
                f"{x.dtype}[{x.shape[0]}, {x.shape[1]}]"
            )
    T = cores * r
    count = len(xs)
    widths = [part_widths(x.shape[1], nsub) for x in xs]
    starts = [[sum(w[:j]) for j in range(nsub)] for w in widths]
    out_bytes = sum(T * x.shape[1] * jnp.dtype(x.dtype).itemsize for x in xs)
    use_vmem = bool(vmem) and (out_bytes <= _AG_VMEM_MAX)

    if use_vmem:
        def vmem_kernel(rank_ref, t_ref, *refs):
            x_refs, o_refs = refs[:count], refs[count : 2 * count]
            o_bufs = refs[2 * count : 3 * count]
            lsem, send, recv, msend, mrecv = refs[3 * count :]
            me = rank_ref[0]
            base = me * TABLE_WIDTH

            def at(column):
                return t_ref[base + column]

            def blk(a, block, j):
                return o_bufs[a].at[
                    pl.ds(block * r, r), pl.ds(starts[a][j], widths[a][j])
                ]

            mate = at(spec.mate)
            peers = [
                at(spec.partner + j * phases + k)
                for j in range(nsub)
                for k in range(phases)
            ]
            bsem = pltpu.get_barrier_semaphore()
            for p in [mate] + peers[:phases]:
                pl.semaphore_signal(
                    bsem, 1, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
                )

            # Overlap contiguous local input load into this core's own block
            # (never written by any peer) with the entry barrier.
            local_in = [
                pltpu.make_async_copy(
                    x_refs[a], o_bufs[a].at[pl.ds(me * r, r)], lsem.at[a]
                )
                for a in range(count)
            ]
            for copy in local_in:
                copy.start()

            pl.semaphore_wait(bsem, phases + 1)
            for copy in local_in:
                copy.wait()

            def remote(src, dst, s, rv, p):
                pltpu.make_async_remote_copy(
                    src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
                ).start()

            for j in range(nsub):
                for a in range(count):
                    remote(blk(a, me, j), blk(a, me, j), msend, mrecv.at[a], mate)
            for k in range(phases + 1):
                for j in range(nsub):
                    if k > 0:
                        for i in range(2 ** (k - 1)):
                            n = j * ag_blocks + 2 ** (k - 1) - 1 + i
                            block = at(spec.ag_recv + n)
                            for a in range(count):
                                _wait(
                                    blk(a, block, j), recv.at[a * ag_blocks * nsub + n]
                                )
                            for a in range(count):
                                remote(
                                    blk(a, block, j),
                                    blk(a, block, j),
                                    msend,
                                    mrecv.at[a],
                                    mate,
                                )
                    if k < phases:
                        partner = peers[j * phases + k]
                        for i in range(2**k):
                            n = j * ag_blocks + 2**k - 1 + i
                            block = at(spec.ag_send + n)
                            for a in range(count):
                                src = blk(a, me, j) if i == 0 else blk(a, block, j)
                                remote(
                                    src,
                                    blk(a, block, j),
                                    send,
                                    recv.at[a * ag_blocks * nsub + n],
                                    partner,
                                )

            # Once array a's mate forwards land, o_bufs[a] holds all `cores`
            # blocks; drain contiguously to HBM while awaiting outbound DMAs.
            local_out = []
            for a in range(count):
                _wait(o_bufs[a].at[pl.ds(0, chips * r)], mrecv.at[a])
                copy = pltpu.make_async_copy(
                    o_bufs[a], o_refs[a], lsem.at[count + a]
                )
                copy.start()
                local_out.append(copy)
            for a in range(count):
                _wait(o_bufs[a].at[pl.ds(0, ag_blocks * r)], send)
                _wait(o_bufs[a].at[pl.ds(0, chips * r)], msend)
            for copy in local_out:
                copy.wait()

        kw = {"interpret": interpret} if interpret is not None else {}
        hidden = "_".join(str(x.shape[1]) for x in xs)
        return pl.pallas_call(
            vmem_kernel,
            out_shape=tuple(jax.ShapeDtypeStruct((T, x.shape[1]), x.dtype) for x in xs),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                *(pl.BlockSpec(memory_space=pl.ANY) for _ in xs),
            ],
            out_specs=tuple(pl.BlockSpec(memory_space=pl.ANY) for _ in xs),
            scratch_shapes=[
                *(pltpu.VMEM((T, x.shape[1]), x.dtype) for x in xs),
                pltpu.SemaphoreType.DMA((2 * count,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((ag_blocks * nsub * count,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((count,)),
            ],
            compiler_params=pltpu.CompilerParams(
                collective_id=COLLECTIVE_ID,
                vmem_limit_bytes=min(max(32 << 20, out_bytes + (8 << 20)), 64 << 20),
            ),
            name=name or f"rotated_all_gather_c{cores}_t{T}_h{hidden}_vmem",
            **kw,
        )(rank.reshape(1).astype(jnp.int32), table, *xs)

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

        mate = at(spec.mate)
        peers = [
            at(spec.partner + j * phases + k)
            for j in range(nsub)
            for k in range(phases)
        ]
        _barrier([mate] + peers[:phases], axis, dict_ids)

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
        for k in range(phases + 1):
            for j in range(nsub):
                if k > 0:
                    for i in range(2 ** (k - 1)):
                        n = j * ag_blocks + 2 ** (k - 1) - 1 + i
                        block = at(spec.ag_recv + n)
                        for a in range(count):
                            _wait(
                                blk(a, block, j), recv.at[a * ag_blocks * nsub + n]
                            )
                        for a in range(count):
                            remote(
                                blk(a, block, j), blk(a, block, j), msend, mrecv, mate
                            )
                if k < phases:
                    partner = peers[j * phases + k]
                    for i in range(2**k):
                        n = j * ag_blocks + 2**k - 1 + i
                        block = at(spec.ag_send + n)
                        for a in range(count):
                            src = own(a, j) if i == 0 else blk(a, block, j)
                            remote(
                                src,
                                blk(a, block, j),
                                send,
                                recv.at[a * ag_blocks * nsub + n],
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
            _wait(o_refs[a].at[pl.ds(0, ag_blocks * r)], send)
            _wait(o_refs[a].at[pl.ds(0, chips * r)], msend)
            _wait(o_refs[a].at[pl.ds(0, chips * r)], mrecv)
        for copy in local_out:
            copy.wait()

    need = sum(
        (T + 2 * r) * x.shape[1] * jnp.dtype(x.dtype).itemsize for x in xs
    )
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
            pltpu.SemaphoreType.DMA((ag_blocks * nsub * count,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(32 << 20, need + (8 << 20)), 64 << 20),
        ),
        name=name or f"rotated_all_gather_c{cores}_t{T}_h{hidden}",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, *xs)


def _chunked(x, rows, call):
    """`call` on each `rows`-row chunk of x, in order, concatenated."""
    outs = [call(x[c * rows : (c + 1) * rows]) for c in range(x.shape[0] // rows)]
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0)


def reduce_scatter_chunks(
    x, rank, table, *, axis, chunk, dict_ids=True, fast=False
):
    """One reduce_scatter per `chunk`-row chunk of x, the outputs in chunk
    order: `lax.psum_scatter(tiled=True)` of each chunk, concatenated."""
    return _chunked(
        x,
        chunk,
        lambda c: reduce_scatter(
            c, rank, table, axis=axis, dict_ids=dict_ids, fast=fast
        ),
    )


def all_gather_chunks(
    x, rank, table, *, axis, chunk, dict_ids=True, vmem=False
):
    """One all_gather per `chunk`-row chunk of this core's rows x, the outputs
    in chunk order: `lax.all_gather(tiled=True)` of each chunk, concatenated."""
    if not vmem and x.shape[0] > chunk and x.shape[0] % chunk == 0:
        return all_gather_many_chunks(
            (x,), rank, table, axis=axis, chunk=chunk, dict_ids=dict_ids, vmem=False
        )[0]
    return _chunked(
        x,
        chunk,
        lambda c: all_gather(
            c, rank, table, axis=axis, dict_ids=dict_ids, vmem=vmem
        ),
    )


def _all_gather_many_multichunk_hbm(
    xs, rank, table, *, axis, chunk, dict_ids=True, interpret=None, name=None
):
    """Single-kernel multi-chunk rotated all-gather (bit-identical to
    `all_gather_many_chunks(..., vmem=False)`). Eliminates inter-chunk kernel
    launch, second barrier, and `jnp.concatenate` HBM copies."""
    xs = tuple(xs)
    spec = spec_for_table(table)
    cores, chips, phases, nsub = spec.cores, spec.chips, spec.phases, spec.nsub
    ag_blocks = chips - 1
    r_total = xs[0].shape[0]
    nchunks = r_total // chunk
    r = chunk
    T_total = cores * r_total
    count = len(xs)
    widths = [part_widths(x.shape[1], parts=nsub) for x in xs]
    starts = [[sum(ws[:j]) for j in range(nsub)] for ws in widths]

    def hbm_kernel(rank_ref, t_ref, *refs):
        x_refs, o_refs = refs[:count], refs[count : 2 * count]
        stages = refs[2 * count : 3 * count]
        lsem, send, recv, msend, mrecv = refs[3 * count :]
        me = rank_ref[0]
        base = me * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        def blk(a, c, block, j):
            return o_refs[a].at[
                pl.ds((c * cores + block) * r, r),
                pl.ds(starts[a][j], widths[a][j]),
            ]

        def own(a, c, j):
            return x_refs[a].at[
                pl.ds(c * r, r),
                pl.ds(starts[a][j], widths[a][j]),
            ]

        mate = at(spec.mate)
        peers = [
            at(spec.partner + j * phases + k)
            for j in range(nsub)
            for k in range(phases)
        ]
        bsem = pltpu.get_barrier_semaphore()
        for p in [mate] + peers[:phases]:
            pl.semaphore_signal(
                bsem, 1, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            )

        local_in = [
            pltpu.make_async_copy(x_refs[a], stages[a], lsem.at[a])
            for a in range(count)
        ]
        for cp in local_in:
            cp.start()
        pl.semaphore_wait(bsem, phases + 1)

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        for c in range(nchunks):
            for j in range(nsub):
                for a in range(count):
                    remote(own(a, c, j), blk(a, c, me, j), msend, mrecv, mate)
        for k in range(phases + 1):
            for c in range(nchunks):
                for j in range(nsub):
                    if k > 0:
                        for i in range(2 ** (k - 1)):
                            n = j * ag_blocks + 2 ** (k - 1) - 1 + i
                            block = at(spec.ag_recv + n)
                            sem_idx = c * count * ag_blocks * nsub
                            for a in range(count):
                                _wait(
                                    blk(a, c, block, j),
                                    recv.at[sem_idx + a * ag_blocks * nsub + n],
                                )
                            for a in range(count):
                                remote(
                                    blk(a, c, block, j),
                                    blk(a, c, block, j),
                                    msend,
                                    mrecv,
                                    mate,
                                )
                    if k < phases:
                        partner = peers[j * phases + k]
                        for i in range(2**k):
                            n = j * ag_blocks + 2**k - 1 + i
                            block = at(spec.ag_send + n)
                            sem_idx = c * count * ag_blocks * nsub
                            for a in range(count):
                                src = own(a, c, j) if i == 0 else blk(a, c, block, j)
                                remote(
                                    src,
                                    blk(a, c, block, j),
                                    send,
                                    recv.at[sem_idx + a * ag_blocks * nsub + n],
                                    partner,
                                )
        local_out = []
        for a in range(count):
            local_in[a].wait()
            for c in range(nchunks):
                cp = pltpu.make_async_copy(
                    stages[a].at[pl.ds(c * r, r)],
                    o_refs[a].at[pl.ds((c * cores + me) * r, r)],
                    lsem.at[count + a * nchunks + c],
                )
                cp.start()
                local_out.append(cp)
        for a in range(count):
            _wait(o_refs[a].at[pl.ds(0, nchunks * ag_blocks * r)], send)
            _wait(o_refs[a].at[pl.ds(0, nchunks * chips * r)], msend)
            _wait(o_refs[a].at[pl.ds(0, nchunks * chips * r)], mrecv)
        for cp in local_out:
            cp.wait()

    stage_bytes = sum(r_total * x.shape[1] * jnp.dtype(x.dtype).itemsize for x in xs)
    kw = {"interpret": interpret} if interpret is not None else {}
    hidden = "_".join(str(x.shape[1]) for x in xs)
    return pl.pallas_call(
        hbm_kernel,
        out_shape=tuple(
            jax.ShapeDtypeStruct((T_total, x.shape[1]), x.dtype) for x in xs
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            *(pl.BlockSpec(memory_space=pl.ANY) for _ in xs),
        ],
        out_specs=tuple(pl.BlockSpec(memory_space=pl.ANY) for _ in xs),
        scratch_shapes=[
            *(pltpu.VMEM(x.shape, x.dtype) for x in xs),
            pltpu.SemaphoreType.DMA((count + nchunks * count,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((nchunks * ag_blocks * nsub * count,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(32 << 20, stage_bytes + (8 << 20)), 64 << 20),
        ),
        name=name or f"rotated_all_gather_mc_c{cores}_t{T_total}_nc{nchunks}_h{hidden}",
        **kw,
    )(rank.reshape(1).astype(jnp.int32), table, *xs)


def all_gather_many_chunks(
    xs, rank, table, *, axis, chunk, dict_ids=True, vmem=False
):
    """`all_gather_chunks` of several arrays of the same rows in one kernel
    per chunk: the outputs of each array in chunk order."""
    xs = tuple(xs)
    nchunks = xs[0].shape[0] // chunk
    if (
        nchunks > 1
        and not vmem
        and xs[0].shape[0] % chunk == 0
        and all(
            all_gather_supports(chunk, x.shape[1], x.dtype, cores=cores_of_table(table))
            for x in xs
        )
    ):
        stage_bytes = sum(
            x.shape[0] * x.shape[1] * jnp.dtype(x.dtype).itemsize for x in xs
        )
        if stage_bytes <= (48 << 20):
            return _all_gather_many_multichunk_hbm(
                xs, rank, table, axis=axis, chunk=chunk, dict_ids=dict_ids
            )
    calls = [
        all_gather_many(
            [x[c * chunk : (c + 1) * chunk] for x in xs],
            rank,
            table,
            axis=axis,
            dict_ids=dict_ids,
            vmem=vmem,
        )
        for c in range(nchunks)
    ]
    if len(calls) == 1:
        return calls[0]
    return tuple(jnp.concatenate(parts, 0) for parts in zip(*calls))


_FUSED_VMEM_MAX = 56 << 20


def matmul_reduce_scatter_supports(rows, k, hidden, w_dtype, cores=CORES):
    """Shapes the fused projection and reduce-scatter is written for: the
    reduce-scatter's shapes, an fp8 weight of whole lane tiles, and the weight,
    the quantized rows and the scratch inside the core's VMEM."""
    if (
        not reduce_scatter_supports(rows, hidden, cores=cores)
        or w_dtype != jnp.float8_e4m3fn
    ):
        return False
    if k % LANES:
        return False
    return _matmul_reduce_scatter_vmem(rows, k, hidden, cores=cores) <= _FUSED_VMEM_MAX


def _matmul_reduce_scatter_vmem(rows, k, hidden, cores=CORES):
    spec = spec_for(cores)
    r = rows // cores
    nsub = spec.nsub
    W = hidden // nsub
    blocks = (nsub * spec.slots + spec.chips * nsub + 2) * r * W * 2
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
    fast=False,
    interpret=None,
    name=None,
):
    """This core's rows of the sum over the cores of the per-channel fp8
    projection of x, in one kernel: the projection's row blocks are computed
    in the order the rotated reduce-scatter sends them, each sent while the
    next is computed.

    x_q [cores * r, k] fp8 and x_scale [cores * r, 1] float32 are ``quantize_tensor``
    of the core's activations x; w_q [k, hidden] fp8 and w_s [hidden] float32
    the weight and its per-channel scale. Each block is
    bf16(float32(x_q . w_q) * x_scale * w_s), ``xla_quantized_matmul``'s
    expression; the sum is ``reduce_scatter``'s. Returns [r, hidden] bf16:
    row block `rank` of the sum."""
    spec = spec_for_table(table)
    cores, chips, phases, nsub, slots = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.slots,
    )
    T, K = x_q.shape
    H = w_q.shape[1]
    if not matmul_reduce_scatter_supports(T, K, H, w_q.dtype, cores=cores):
        raise ValueError(
            f"matmul_reduce_scatter ({cores} cores) does not take [{T}, {K}] x [{K}, {H}]"
        )
    r = T // cores
    W = H // nsub
    RC = 16
    if fast and r >= 256 and W % 256 == 0:
        CC = 256
    else:
        CC = 512 if W % 512 == 0 else LANES
    top_k = phases - 1
    # Slot visitation order that fires every inter-chip phase as early as its
    # inputs are ready so k=top_k..0 all overlap with remaining matmuls.
    fast_order = (7, 6, 3, 5, 2, 4, 1, 0) if cores == 16 else (3, 2, 1, 0)

    def slot(buf, j, s):
        return buf.at[j * slots + s]

    def add_into(dst, src):
        step_r = 32 if r >= 32 and r % 32 == 0 else RC
        step_c = W if W <= 2048 else next(
            s for s in (2048, 1536, 1024, 512, LANES) if W % s == 0
        )
        if (r // step_r) * (W // step_c) * slots * nsub <= 360:
            for a in range(0, r, step_r):
                rs = pl.ds(a, step_r)
                for b in range(0, W, step_c):
                    cs = pl.ds(b, step_c)
                    dst[rs, cs] = (
                        dst[rs, cs].astype(jnp.float32)
                        + src[rs, cs].astype(jnp.float32)
                    ).astype(jnp.bfloat16)
            return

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

            def cols(b, carry):
                cs = pl.ds(pl.multiple_of(j * W + b * CC, CC), CC)
                y = lax.dot_general(
                    xq_ref[block],
                    w_ref[:, cs],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dst[:, pl.ds(pl.multiple_of(b * CC, CC), CC)] = (
                    y * xs_ref[block] * ws_ref[:, cs]
                ).astype(jnp.bfloat16)
                return carry

            lax.fori_loop(0, W // CC, cols, 0)

        mate = at(spec.mate)
        peers = [mate] + [at(spec.partner + k) for k in range(phases)]

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        if fast:
            # Overlap entry barrier signals with the very first mate-bound
            # projection before any remote DMA writes into a peer's `buf`.
            bsem = pltpu.get_barrier_semaphore()
            for p in peers:
                pl.semaphore_signal(
                    bsem, 1, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
                )
            first_i = fast_order[0]
            project(stage.at[0], at(spec.rs_to_mate + first_i), 0)
            pl.semaphore_wait(bsem, len(peers))

            n = 0
            done_k = 0
            outs = []
            for step_idx, i in enumerate(fast_order):
                # Stage 0: send all parts of slot `i` to mate.
                for j in range(nsub):
                    if not (step_idx == 0 and j == 0):
                        project(stage.at[n], at(spec.rs_to_mate + j * chips + i), j)
                    remote(
                        stage.at[n],
                        slot(buf, j, i),
                        msend,
                        recv.at[j * slots + i],
                        mate,
                    )
                    n += 1
                # Stage 1 + eager inter-chip halving-doubling for slot `i`.
                for j in range(nsub):
                    project(tmp.at[done_k % 2], at(spec.rs_own + j * chips + i), j)
                    _wait(slot(buf, j, i), recv.at[j * slots + i])
                    add_into(slot(buf, j, i), tmp.at[done_k % 2])
                    done_k += 1
                    for k in spec.phase_ks:
                        if (i >> k) & 1:
                            dst = spec.base[k] + i - (1 << k)
                            remote(
                                slot(buf, j, i),
                                slot(buf, j, dst),
                                send,
                                recv.at[j * slots + dst],
                                at(spec.partner + j * phases + k),
                            )
                            break
                        s = spec.base[k] + i
                        _wait(slot(buf, j, s), recv.at[j * slots + s])
                        add_into(slot(buf, j, i), slot(buf, j, s))
                    if i == 0:
                        c = pltpu.make_async_copy(
                            slot(buf, j, 0), o_ref.at[:, pl.ds(j * W, W)], osem
                        )
                        c.start()
                        outs.append(c)

            _wait(stage, msend)
            _wait(buf.at[pl.ds(0, (chips - 1) * nsub)], send)
            for c in outs:
                c.wait()
            return

        _barrier(peers, axis, dict_ids)

        n = 0
        for i in spec.mate_order:
            for j in range(nsub):
                project(stage.at[n], at(spec.rs_to_mate + j * chips + i), j)
                remote(
                    stage.at[n], slot(buf, j, i), msend, recv.at[j * slots + i], mate
                )
                n += 1

        done = []

        def complete(j, i):
            """Slot i of part j = the mate's partial sum + this core's own block."""
            k = len(done)
            project(tmp.at[k % 2], at(spec.rs_own + j * chips + i), j)
            _wait(slot(buf, j, i), recv.at[j * slots + i])
            add_into(slot(buf, j, i), tmp.at[k % 2])
            done.append((j, i))

        for k in spec.phase_ks:
            for i in spec.sends[k]:
                for j in range(nsub):
                    if k == top_k:
                        complete(j, i)
                    dst = spec.base[k] + i - 2**k
                    remote(
                        slot(buf, j, i),
                        slot(buf, j, dst),
                        send,
                        recv.at[j * slots + dst],
                        at(spec.partner + j * phases + k),
                    )
            for i in spec.priority[k]:
                for j in range(nsub):
                    if k == top_k:
                        complete(j, i)
                    _wait(
                        slot(buf, j, spec.base[k] + i),
                        recv.at[j * slots + spec.base[k] + i],
                    )
                    add_into(slot(buf, j, i), slot(buf, j, spec.base[k] + i))
        outs = [
            pltpu.make_async_copy(slot(buf, j, 0), o_ref.at[:, pl.ds(j * W, W)], osem)
            for j in range(nsub)
        ]
        for c in outs:
            c.start()
        _wait(stage, msend)
        _wait(buf.at[pl.ds(0, (chips - 1) * nsub)], send)
        for c in outs:
            c.wait()

    need = _matmul_reduce_scatter_vmem(T, K, H, cores=cores)
    kw = {"interpret": interpret} if interpret is not None else {}
    suffix = "_fp" if fast else ""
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
            pltpu.VMEM((nsub * slots, r, W), jnp.bfloat16),
            pltpu.VMEM((chips * nsub, r, W), jnp.bfloat16),
            pltpu.VMEM((2, r, W), jnp.bfloat16),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((nsub * slots,)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(32 << 20, need + (8 << 20)), 64 << 20),
        ),
        name=name or f"rotated_matmul_reduce_scatter_c{cores}_t{T}_k{K}_h{H}{suffix}",
        **kw,
    )(
        rank.reshape(1).astype(jnp.int32),
        table,
        x_q.reshape(cores, r, K),
        x_scale.astype(jnp.float32).reshape(cores, r, 1),
        w_q,
        w_s.astype(jnp.float32).reshape(1, H),
    )


def _matmul_reduce_scatter_bf16_vmem(
    chunk, k, hidden, cores=CORES, *, fuse_own_add=True
):
    spec = spec_for(cores)
    r = chunk // cores
    nsub = spec.nsub
    W = hidden // nsub
    buf_bytes = (
        nsub * spec.slots + spec.chips * nsub + (0 if fuse_own_add else 2)
    ) * r * W * 2
    padded_r = -(-r // 32) * 32
    return (
        buf_bytes
        + k * hidden
        + cores * padded_r * k
        + cores * padded_r * LANES * 4
        + 2 * padded_r * k * 2
        + 8 * hidden * 4
    )


def matmul_reduce_scatter_bf16_supports(
    chunk, k, hidden, w_dtype, cores=CORES
):
    """Whether `matmul_reduce_scatter_bf16_chunks` supports `chunk`-row blocks."""
    if not matmul_reduce_scatter_supports(
        chunk, k, hidden, w_dtype, cores=cores
    ):
        return False
    r = chunk // cores
    if r != 16 and r % 32 != 0:
        return False
    return _matmul_reduce_scatter_bf16_vmem(chunk, k, hidden, cores=cores) <= _FUSED_VMEM_MAX


def matmul_reduce_scatter_bf16_chunks(
    x_bf16,
    w_q,
    w_s,
    rank,
    table,
    *,
    axis,
    chunk,
    dict_ids=True,
    interpret=None,
    name=None,
):
    """Fused per-row FP8 quantization + multi-chunk rotated `matmul_reduce_scatter`.

    Takes 2D `x_bf16 [nchunks * chunk, k]` directly from HBM (`pl.ANY`),
    double-buffers `[r, k]` bf16 blocks into VMEM, quantizes in-VMEM into
    `(xq_buf, xs_buf)` without materializing `x_q` in HBM, pins `w_q` in VMEM
    across all chunks, fuses own-partial bf16 rounding + f32 accumulation
    directly into `buf`, and writes `[nchunks * r, hidden]` directly without
    `jnp.concatenate`. Bit-exact with `quantize_tensor(x_bf16, w_q.dtype)`
    followed by `matmul_reduce_scatter_chunks(..., fast=True)`."""
    spec = spec_for_table(table)
    cores, chips, phases, nsub, slots = (
        spec.cores,
        spec.chips,
        spec.phases,
        spec.nsub,
        spec.slots,
    )
    T_total, K = x_bf16.shape
    H = w_q.shape[1]
    if T_total % chunk != 0 or not matmul_reduce_scatter_bf16_supports(
        chunk, K, H, w_q.dtype, cores=cores
    ):
        raise ValueError(
            f"matmul_reduce_scatter_bf16_chunks ({cores} cores, chunk={chunk}) "
            f"does not take [{T_total}, {K}] x [{K}, {H}]"
        )
    nchunks = T_total // chunk
    r = chunk // cores
    W = H // nsub
    RC = 16
    if r >= 256 and W % 256 == 0:
        CC = 256
    else:
        CC = 512 if W % 512 == 0 else LANES
    qs_rows = (
        64
        if (r >= 64 and r % 64 == 0)
        else (32 if (r >= 32 and r % 32 == 0) else r)
    )
    fast_order = (7, 6, 3, 5, 2, 4, 1, 0) if cores == 16 else (3, 2, 1, 0)
    q_max = float(jnp.finfo(w_q.dtype).max)
    use_tmp = (
        nchunks == 1
        and _matmul_reduce_scatter_bf16_vmem(
            chunk, K, H, cores=cores, fuse_own_add=False
        )
        <= _FUSED_VMEM_MAX
    )
    fuse_own_add = not use_tmp
    overlap_quant = use_tmp

    def slot(buf, j, s):
        return buf.at[j * slots + s]

    def add_into(dst, src):
        step_r = 32 if r >= 32 and r % 32 == 0 else RC
        step_c = W if W <= 2048 else next(
            s for s in (2048, 1536, 1024, 512, LANES) if W % s == 0
        )
        if (r // step_r) * (W // step_c) * slots * nsub <= 360:
            for a in range(0, r, step_r):
                rs = pl.ds(a, step_r)
                for b in range(0, W, step_c):
                    cs = pl.ds(b, step_c)
                    dst[rs, cs] = (
                        dst[rs, cs].astype(jnp.float32)
                        + src[rs, cs].astype(jnp.float32)
                    ).astype(jnp.bfloat16)
            return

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
        xbf_in,
        w_ref,
        ws_ref,
        o_ref,
        *scratch,
    ):
        if fuse_own_add:
            buf, stage, xq_buf, xs_buf, xbf_stage, send, recv, msend, osem, xsem = (
                scratch
            )
            tmp = None
        else:
            (
                buf,
                stage,
                tmp,
                xq_buf,
                xs_buf,
                xbf_stage,
                send,
                recv,
                msend,
                osem,
                xsem,
            ) = scratch
        base = rank_ref[0] * TABLE_WIDTH

        def at(column):
            return t_ref[base + column]

        def _quant_block_from_stage(src_s, dst_blk):
            for s0 in range(0, r, qs_rows):
                rs = pl.ds(s0, qs_rows)
                xf = src_s[rs, :].astype(jnp.float32)
                amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
                scale = amax / jnp.float32(q_max)
                scale = jnp.where(scale == 0.0, jnp.float32(1.0), scale)
                xs_buf[dst_blk, rs, :] = scale
                xq_buf[dst_blk, rs, :] = jnp.clip(xf / scale, -q_max, q_max).astype(
                    w_q.dtype
                )

        def quantize_list(c, blks, prefetched_0=None):
            n_blks = len(blks)
            copies = [None] * n_blks
            if prefetched_0 is not None:
                copies[0] = prefetched_0
            else:
                b0 = blks[0]
                copies[0] = pltpu.make_async_copy(
                    xbf_in.at[pl.ds((c * cores + b0) * r, r)],
                    xbf_stage.at[0],
                    xsem.at[0],
                )
                copies[0].start()
            for idx in range(n_blks):
                if idx + 1 < n_blks:
                    bn = blks[idx + 1]
                    copies[idx + 1] = pltpu.make_async_copy(
                        xbf_in.at[pl.ds((c * cores + bn) * r, r)],
                        xbf_stage.at[(idx + 1) % 2],
                        xsem.at[(idx + 1) % 2],
                    )
                    copies[idx + 1].start()
                copies[idx].wait()
                _quant_block_from_stage(xbf_stage.at[idx % 2], blks[idx])

        def project(dst, block, j):
            xs_col = xs_buf[block]

            def cols(b, carry):
                cs = pl.ds(pl.multiple_of(j * W + b * CC, CC), CC)
                y = lax.dot_general(
                    xq_buf[block],
                    w_ref[:, cs],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                dst[:, pl.ds(pl.multiple_of(b * CC, CC), CC)] = (
                    y * xs_col * ws_ref[:, cs]
                ).astype(jnp.bfloat16)
                return carry

            lax.fori_loop(0, W // CC, cols, 0)

        def project_add(dst, block, j):
            xs_col = xs_buf[block]

            def cols(b, carry):
                cs_w = pl.ds(pl.multiple_of(j * W + b * CC, CC), CC)
                cs_d = pl.ds(pl.multiple_of(b * CC, CC), CC)
                y = lax.dot_general(
                    xq_buf[block],
                    w_ref[:, cs_w],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                own_bf16 = (y * xs_col * ws_ref[:, cs_w]).astype(jnp.bfloat16)
                dst[:, cs_d] = (
                    dst[:, cs_d].astype(jnp.float32) + own_bf16.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                return carry

            lax.fori_loop(0, W // CC, cols, 0)

        mate = at(spec.mate)
        peers = [mate] + [at(spec.partner + k) for k in range(phases)]

        def remote(src, dst, s, rv, p):
            pltpu.make_async_remote_copy(
                src, dst, s, rv, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
            ).start()

        bsem = pltpu.get_barrier_semaphore()
        first_i = fast_order[0]
        mate_blks = [at(spec.rs_to_mate + i) for i in fast_order]
        own_blks = [at(spec.rs_own + i) for i in fast_order]
        first_blk = mate_blks[0] if overlap_quant else 0
        next_b0 = pltpu.make_async_copy(
            xbf_in.at[pl.ds(first_blk * r, r)], xbf_stage.at[0], xsem.at[0]
        )
        next_b0.start()

        for c in range(nchunks):
            for p in peers:
                pl.semaphore_signal(
                    bsem, 1, device_id=_peer(p, axis, dict_ids), device_id_type=MESH
                )
            if overlap_quant:
                quantize_list(c, mate_blks, next_b0)
                next_b0 = None
                own_b0 = pltpu.make_async_copy(
                    xbf_in.at[pl.ds((c * cores + own_blks[0]) * r, r)],
                    xbf_stage.at[0],
                    xsem.at[0],
                )
                own_b0.start()
            else:
                quantize_list(c, list(range(cores)), next_b0)
                next_b0 = None
                own_b0 = None
                if c + 1 < nchunks:
                    next_b0 = pltpu.make_async_copy(
                        xbf_in.at[pl.ds(((c + 1) * cores) * r, r)],
                        xbf_stage.at[0],
                        xsem.at[0],
                    )
                    next_b0.start()

            project(stage.at[0], at(spec.rs_to_mate + first_i), 0)
            pl.semaphore_wait(bsem, len(peers))

            n = 0
            done_k = 0
            outs = []
            for step_idx, i in enumerate(fast_order):
                for j in range(nsub):
                    if not (step_idx == 0 and j == 0):
                        project(stage.at[n], at(spec.rs_to_mate + j * chips + i), j)
                    remote(
                        stage.at[n],
                        slot(buf, j, i),
                        msend,
                        recv.at[j * slots + i],
                        mate,
                    )
                    n += 1
                if overlap_quant and step_idx == 0:
                    quantize_list(c, own_blks, own_b0)
                    if c + 1 < nchunks:
                        next_b0 = pltpu.make_async_copy(
                            xbf_in.at[pl.ds(((c + 1) * cores + mate_blks[0]) * r, r)],
                            xbf_stage.at[0],
                            xsem.at[0],
                        )
                        next_b0.start()
                for j in range(nsub):
                    if fuse_own_add:
                        _wait(slot(buf, j, i), recv.at[j * slots + i])
                        project_add(
                            slot(buf, j, i), at(spec.rs_own + j * chips + i), j
                        )
                    else:
                        project(
                            tmp.at[done_k % 2], at(spec.rs_own + j * chips + i), j
                        )
                        _wait(slot(buf, j, i), recv.at[j * slots + i])
                        add_into(slot(buf, j, i), tmp.at[done_k % 2])
                    done_k += 1
                    for k in spec.phase_ks:
                        if (i >> k) & 1:
                            dst = spec.base[k] + i - (1 << k)
                            remote(
                                slot(buf, j, i),
                                slot(buf, j, dst),
                                send,
                                recv.at[j * slots + dst],
                                at(spec.partner + j * phases + k),
                            )
                            break
                        s = spec.base[k] + i
                        _wait(slot(buf, j, s), recv.at[j * slots + s])
                        add_into(slot(buf, j, i), slot(buf, j, s))
                    if i == 0:
                        oc = pltpu.make_async_copy(
                            slot(buf, j, 0),
                            o_ref.at[pl.ds(c * r, r), pl.ds(j * W, W)],
                            osem,
                        )
                        oc.start()
                        outs.append(oc)

            _wait(stage, msend)
            _wait(buf.at[pl.ds(0, (chips - 1) * nsub)], send)
            for oc in outs:
                oc.wait()

    need = _matmul_reduce_scatter_bf16_vmem(
        chunk, K, H, cores=cores, fuse_own_add=fuse_own_add
    )
    scratch_shapes = [
        pltpu.VMEM((nsub * slots, r, W), jnp.bfloat16),
        pltpu.VMEM((chips * nsub, r, W), jnp.bfloat16),
    ]
    if not fuse_own_add:
        scratch_shapes.append(pltpu.VMEM((2, r, W), jnp.bfloat16))
    scratch_shapes += [
        pltpu.VMEM((cores, r, K), w_q.dtype),
        pltpu.VMEM((cores, r, 1), jnp.float32),
        pltpu.VMEM((2, r, K), jnp.bfloat16),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((nsub * slots,)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((2,)),
    ]
    tag = f"{'fa' if fuse_own_add else 'tmp'}_{'ov' if overlap_quant else 'seq'}_q{qs_rows}_cc{CC}"
    kw = {"interpret": interpret} if interpret is not None else {}
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((nchunks * r, H), jnp.bfloat16),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(32 << 20, need + (6 << 20)), 64 << 20),
        ),
        name=name or f"rotated_matmul_reduce_scatter_bf16_c{cores}_t{T_total}_nc{nchunks}_{tag}",
        **kw,
    )(
        rank.reshape(1).astype(jnp.int32),
        table,
        x_bf16,
        w_q,
        w_s.astype(jnp.float32).reshape(1, H),
    )


def matmul_reduce_scatter_chunks(
    x_q, x_scale, w_q, w_s, rank, table, *, axis, chunk, dict_ids=True, fast=False
):
    """One matmul_reduce_scatter per `chunk`-row chunk of the core's quantized
    activations, the outputs in chunk order: the per-chunk reduce-scatter of
    ``xla_quantized_matmul``, concatenated."""
    nchunks = x_q.shape[0] // chunk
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
            fast=fast,
        )
        for c in range(nchunks)
    ]
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0)
