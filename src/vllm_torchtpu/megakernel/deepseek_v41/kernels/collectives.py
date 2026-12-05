# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-kernel collectives over the ranks of one host (rank = 2 * chip + core).

The all-reduce sums an FP32 ``[rows, hidden]`` partial over the ranks. Each
rank rounds its partial to BF16 for the wire, the sums run in FP32 in an order
that does not depend on the receiving rank, and the result is rounded to BF16,
the rounding point of the projection outputs it carries, so every rank holds
the same bits. Algorithms (``AllReduceSpec.algorithm``):

* ``oneshot``: the whole packet to the other ranks in one phase, summed in rank
  order.
* ``twolevel``: the packet to the chip's other core (``rank ^ 1``), the pair sum
  in core order rounded to BF16, then the pair sums to the same core of the
  other chips (``rank ^ 2``, ``^ 4``, ``^ 6``), summed in chip order.
* ``rsag``: reduce-scatter of column chunks (rank ``j`` sums chunk ``j`` in rank
  order), then an all-gather of the chunk sums: bit-identical to ``oneshot``.
* ``hier``: the pair exchange of column halves (core ``c`` sums half ``c``),
  a reduce-scatter of the half over the chips' same core (chip ``q`` sums
  quarter ``q`` of the half), the all-gather back and the pair exchange of the
  halves: bit-identical to ``twolevel``.
* ``mesh2d`` (8 ranks on a 2x2 chip mesh): a reduce-scatter over the core pair
  and then the first chip neighbour (core 0's half takes x first, core 1's half
  y first, so both chip links carry the same bytes; no diagonal two-hop
  traffic), an exchange of the two kept chunks with the second neighbour (as
  many bytes as its reduce-scatter and all-gather, one step fewer), and the
  all-gathers back. Sums in coordinate order with a BF16 rounding at
  every step: core, first chip dimension, second (a fixed tree per column
  half, the same on every rank; each step adds two terms, so the operand order
  does not matter; one rounding more than ``hier``). ``pieces`` row pieces run
  the steps staggered.

Packets are chunk-major ``[chunks, rows, lanes]`` BF16 buffers: chunk ``j``
holds columns ``j * C .. (j + 1) * C`` of the partial, as ``[rows, C]`` from 16
rows (the BF16 tile) and below that flattened row-major into ``[rows * C / 128,
128]``, so a one-row partial travels without row padding.

Exchanges write into persistent inboxes (kernel-lifetime scratch) and alternate
``slots`` from call to call (with ``handshake``, see below, the inboxes may live
only for the call). A rank sends call ``k + 2`` only after every peer
has sent it call ``k + 1``, which a peer does only after consuming call ``k``,
so two slots need no barrier between calls; the kernel calls :func:`barrier`
once before its first exchange. Every phase has its own send and receive
semaphore per slot, and a call waits for its own sends before it returns, so
its send buffers are free for the next call.

With ``AllReduceSpec.handshake`` (one slot) the caller provides the buffers
(:meth:`AllReduceSpec.buffers`: the send packet and the inboxes), for example
in a ``pl.run_scoped`` region that reuses buffers dead by then, and keeps only
the semaphores (:meth:`AllReduceSpec.sync`) kernel-lifetime: a call first
signals the peers it exchanges with and waits for theirs, so no peer writes
into this rank's inboxes before it has reached the call, and it returns only
when every copy to and from it has landed.

:func:`default_algorithm` / :func:`default_pieces` pick the form by rows (the
selection every all-reduce site shares).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from .common import round_up

BF16, F32 = jnp.bfloat16, jnp.float32
LANES = 128
BF16_TILE_ROWS = 16
SUM_ROWS = 64  # rows of one block of the FP32 sums
ALGORITHMS = ("oneshot", "twolevel", "rsag", "hier", "mesh2d")
COLLECTIVE_ID = 0


def default_algorithm(rows: int) -> str:
    """The fastest form by rows per call on one 2x2x1 host (8 ranks)."""
    if rows <= 2:
        return "oneshot"
    if rows < 8:
        return "twolevel"
    if rows < 32:
        return "rsag"
    return "hier" if rows < 96 else "mesh2d"


def default_pieces(rows: int) -> int:
    """mesh2d row pieces (on 2x2x1, pieces of 32-128 rows are fastest)."""
    for pieces, multiple in ((4, 64), (3, 48), (2, 32)):
        if rows % multiple == 0:
            return pieces
    return 1


def barrier(rank, ranks: int) -> None:
    """Every rank of the axis has entered the kernel (its scratch exists).

    Needs ``collective_id`` in the kernel's compiler parameters.
    """
    sem = pltpu.get_barrier_semaphore()
    for offset in range(1, ranks):
        pl.semaphore_signal(
            sem, 1, device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH
        )
    pl.semaphore_wait(sem, ranks - 1)


@dataclasses.dataclass(frozen=True)
class Packet:
    """Chunk-major BF16 layout of a ``[rows, hidden]`` partial."""

    rows: int
    hidden: int
    chunks: int

    def __post_init__(self):
        if self.hidden % (self.chunks * LANES):
            raise ValueError(
                f"hidden {self.hidden} must split into {self.chunks} chunks "
                f"of whole lane tiles"
            )

    @property
    def width(self) -> int:
        return self.hidden // self.chunks

    @property
    def flat(self) -> bool:
        return self.rows < BF16_TILE_ROWS

    @property
    def chunk_shape(self) -> tuple[int, int]:
        if self.flat:
            return round_up(self.rows * self.width // LANES, BF16_TILE_ROWS), LANES
        return round_up(self.rows, BF16_TILE_ROWS), self.width

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.chunks, *self.chunk_shape)

    def encode(self, x, chunk: int):
        """Chunk ``chunk`` of the FP32 value ``x`` [rows, hidden] in BF16."""
        part = x[:, chunk * self.width : (chunk + 1) * self.width].astype(F32)
        if self.flat:
            part = part.reshape(self.rows * self.width // LANES, LANES)
        pad = self.chunk_shape[0] - part.shape[0]
        if pad:
            part = jnp.concatenate([part, jnp.zeros((pad, part.shape[1]), F32)])
        return part.astype(BF16)

    def decode(self, chunk_value):
        """The [rows, width] value of one stored chunk."""
        if self.flat:
            used = self.rows * self.width // LANES
            return chunk_value[:used].astype(F32).reshape(self.rows, self.width)
        return chunk_value[: self.rows]


@dataclasses.dataclass(frozen=True)
class AllReduceSpec:
    """One all-reduce site: ``ranks`` ranks, an FP32 ``[rows, hidden]`` partial."""

    rows: int
    hidden: int
    ranks: int = 8
    algorithm: str = "oneshot"
    slots: int = 2
    # mesh2d: row pieces whose phases are staggered (piece p in step j while
    # piece p + 1 is in step j - 1), so the links stay busy.
    pieces: int = 1
    # Caller-provided buffers that live only for the call: a handshake with
    # the exchanging peers before the first copy, one slot.
    handshake: bool = False

    @classmethod
    def for_rows(cls, rows: int, hidden: int, ranks: int = 8, **options):
        """The spec of the shared selection by rows (algorithm, pieces)."""
        algorithm = options.pop("algorithm", "") or default_algorithm(rows)
        if algorithm == "mesh2d" and ranks != 8:
            algorithm = "hier"
        pieces = options.pop("pieces", 0) or (
            default_pieces(round_up(rows, BF16_TILE_ROWS))
            if algorithm == "mesh2d"
            else 1
        )
        return cls(rows, hidden, ranks, algorithm, pieces=pieces, **options)

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        if self.ranks < 2 or self.ranks & (self.ranks - 1):
            raise ValueError(f"ranks must be a power of two, not {self.ranks}")
        if self.algorithm in ("twolevel", "hier") and self.ranks < 4:
            raise ValueError(f"{self.algorithm} needs at least two chips")
        if self.algorithm == "mesh2d" and self.ranks != 8:
            raise ValueError("mesh2d runs on 8 ranks (2x2 chips x 2 cores)")
        if self.pieces > 1 and (
            self.algorithm != "mesh2d"
            or self.packet.flat
            or self.packet.chunk_shape[0] % (self.pieces * BF16_TILE_ROWS)
        ):
            raise ValueError("row pieces: mesh2d over whole 16-row tiles each")
        if self.handshake and self.slots != 1:
            raise ValueError("handshake inboxes take one slot")
        self.packet  # noqa: B018

    @property
    def chips(self) -> int:
        return self.ranks // 2

    @property
    def packet(self) -> Packet:
        chunks = 1 if self.algorithm in ("oneshot", "twolevel") else self.ranks
        return Packet(self.rows, self.hidden, chunks)

    def scratch(self) -> dict[str, Any]:
        """Kernel-lifetime scratch, by name (see :class:`AllReduce`): the
        buffers and the semaphores."""
        return {**self.buffers(), **self.sync()}

    def sync(self) -> dict[str, Any]:
        """The semaphores (kernel-lifetime also with ``handshake``)."""
        phases = {"oneshot": 1, "twolevel": 2, "rsag": 2, "hier": 4, "mesh2d": 5}
        shape = (phases[self.algorithm], self.slots)
        if self.algorithm == "mesh2d":
            shape = (phases["mesh2d"], self.pieces, self.slots)
        sem = pltpu.SemaphoreType.DMA(shape)
        out: dict[str, Any] = {"send_sem": sem, "recv_sem": sem}
        if self.handshake:
            out["handshake"] = pltpu.SemaphoreType.REGULAR
        return out

    def buffers(self) -> dict[str, Any]:
        """The send packet and the inboxes, by name."""
        packet, slots, ranks = self.packet, self.slots, self.ranks
        rows, lanes = packet.chunk_shape
        chunks = packet.chunks

        def vmem(*shape):
            return pltpu.VMEM(shape, BF16)

        if self.algorithm == "oneshot":
            buffers = {"send": vmem(chunks, rows, lanes)}
            buffers["recv"] = vmem(slots, ranks, chunks, rows, lanes)
        elif self.algorithm == "twolevel":
            buffers = {
                "send": vmem(chunks, rows, lanes),
                "pair": vmem(slots, 2, chunks, rows, lanes),
                "chip": vmem(slots, self.chips, chunks, rows, lanes),
            }
        elif self.algorithm == "rsag":
            buffers = {
                "send": vmem(chunks, rows, lanes),
                "scatter": vmem(slots, ranks, rows, lanes),
                "gather": vmem(slots, chunks, rows, lanes),
            }
        elif self.algorithm == "hier":
            half = chunks // 2
            buffers = {
                "send": vmem(chunks, rows, lanes),
                "pair": vmem(slots, 2, half, rows, lanes),
                "scatter": vmem(slots, self.chips, rows, lanes),
                "gather": vmem(slots, chunks, rows, lanes),
            }
        else:
            buffers = {
                "send": vmem(chunks, rows, lanes),
                "pair": vmem(slots, 4, rows, lanes),
                "first": vmem(slots, 2, rows, lanes),
                "second": vmem(slots, 2, rows, lanes),
                "gather": vmem(slots, chunks, rows, lanes),
            }
        return buffers

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for ref in self.buffers().values()
        )


class AllReduce:
    """The all-reduce of ``spec`` over its scratch ``refs`` (names of
    :meth:`AllReduceSpec.scratch`); ``rank`` is this rank's index on the mesh
    axis whose ranks the spec sums over."""

    def __init__(self, spec: AllReduceSpec, refs: dict, rank):
        self.spec, self.refs, self.rank = spec, refs, rank
        self.packet = spec.packet
        # Work of the caller that runs once, while the next call's first
        # copies are in flight.
        self.meanwhile: Callable[[], None] | None = None

    def _run_meanwhile(self) -> None:
        work, self.meanwhile = self.meanwhile, None
        if work is not None:
            work()

    def _copy(self, src, dst, phase, slot, offset):
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=self.refs["send_sem"].at[phase, slot],
            recv_sem=self.refs["recv_sem"].at[phase, slot],
            device_id=(self.rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _exchange(self, copies):
        """Start every copy, then wait for the peers' copies to this rank (the
        same byte counts as ours)."""
        for copy in copies:
            copy.start()
        self._run_meanwhile()
        for copy in copies:
            copy.wait_recv()
        return copies

    @staticmethod
    def _drain(copies):
        for copy in copies:
            copy.wait_send()

    def _sum(self, sources, write):
        """``write(block, value)``: the BF16 sum of ``sources`` (refs of one
        packet chunk each), accumulated in FP32 in list order, by row block."""
        rows = sources[0].shape[0]
        step = rows if self.packet.flat else min(rows, SUM_ROWS)
        for start in range(0, rows, step):
            block = pl.ds(start, min(step, rows - start))
            total = sources[0][block, :].astype(F32)
            for source in sources[1:]:
                total = total + source[block, :].astype(F32)
            write(block, total.astype(BF16))

    def _sum_out(self, chunk_sources, out):
        """``out`` = the decoded BF16 sums of ``chunk_sources[chunk]``."""
        packet = self.packet
        for chunk, sources in enumerate(chunk_sources):
            columns = slice(chunk * packet.width, (chunk + 1) * packet.width)
            if packet.flat:
                total = sources[0][...].astype(F32)
                for source in sources[1:]:
                    total = total + source[...].astype(F32)
                out[:, columns] = packet.decode(total.astype(BF16)).astype(out.dtype)
                continue

            def write(block, value, columns=columns):
                if block.start + block.size > packet.rows:
                    value = value[: packet.rows - block.start]
                    block = pl.ds(block.start, value.shape[0])
                out[block, columns] = value.astype(out.dtype)

            self._sum(sources, write)

    def _unpack(self, chunk_refs, out):
        packet = self.packet
        for chunk, ref in enumerate(chunk_refs):
            columns = slice(chunk * packet.width, (chunk + 1) * packet.width)
            out[:, columns] = packet.decode(ref[...]).astype(out.dtype)

    def _peers(self):
        """The offsets (``rank ^ offset``) this rank exchanges with."""
        algorithm, ranks = self.spec.algorithm, self.spec.ranks
        if algorithm in ("oneshot", "rsag"):
            return list(range(1, ranks))
        if algorithm in ("twolevel", "hier"):
            return [1] + [2 * q for q in range(1, self.spec.chips)]
        core = self.rank % 2
        to_first = jnp.where(core == 0, 2, 4)
        return [1, to_first, 6 - to_first]

    def _handshake(self) -> None:
        """Every peer this rank exchanges with has reached the call."""
        sem = self.refs["handshake"]
        peers = self._peers()
        for offset in peers:
            pl.semaphore_signal(
                sem,
                1,
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(sem, len(peers))

    def reduce(self, x, out, slot) -> None:
        """``out`` [rows, hidden] (any float dtype) = the BF16 sum over ranks of
        ``x`` (an FP32 value or ref); ``slot`` alternates between calls."""
        send = self.refs["send"]
        for chunk in range(self.packet.chunks):
            send[chunk] = self.packet.encode(x, chunk)
        if self.spec.handshake:
            self._handshake()
        getattr(self, "_" + self.spec.algorithm)(out, slot)

    def stages(self, x, out, slot):
        """``mesh2d`` as a generator: :meth:`reduce`, pausing after each stage
        (its copies issued) with ``(stage, pieces)``, the row pieces whose rows
        are final in ``out`` from that stage on, so the caller can run other
        work meanwhile; exhausting it completes the all-reduce."""
        if self.spec.algorithm != "mesh2d":
            raise ValueError("stages are a mesh2d schedule")
        send = self.refs["send"]
        for chunk in range(self.packet.chunks):
            send[chunk] = self.packet.encode(x, chunk)
        if self.spec.handshake:
            self._handshake()
        yield from self._mesh2d_stages(out, slot)

    def _oneshot(self, out, slot):
        refs, rank, ranks = self.refs, self.rank, self.spec.ranks
        send, recv = refs["send"], refs["recv"]
        recv[slot, rank] = send[...]
        copies = self._exchange(
            [
                self._copy(send, recv.at[slot, rank], 0, slot, offset)
                for offset in range(1, ranks)
            ]
        )
        self._sum_out(
            [
                [recv.at[slot, r, chunk] for r in range(ranks)]
                for chunk in range(self.packet.chunks)
            ],
            out,
        )
        self._drain(copies)

    def _twolevel(self, out, slot):
        refs, rank, chips = self.refs, self.rank, self.spec.chips
        send, pair, chip = refs["send"], refs["pair"], refs["chip"]
        core, chip_index = rank % 2, rank // 2
        pair[slot, core] = send[...]
        first = self._exchange([self._copy(send, pair.at[slot, core], 0, slot, 1)])
        for chunk in range(self.packet.chunks):

            def write(block, value, chunk=chunk):
                chip[slot, chip_index, chunk, block, :] = value

            self._sum([pair.at[slot, c, chunk] for c in range(2)], write)
        own = chip.at[slot, chip_index]
        second = self._exchange(
            [self._copy(own, own, 1, slot, 2 * q) for q in range(1, chips)]
        )
        self._sum_out(
            [
                [chip.at[slot, q, chunk] for q in range(chips)]
                for chunk in range(self.packet.chunks)
            ],
            out,
        )
        self._drain(first + second)

    def _rsag(self, out, slot):
        refs, rank, ranks = self.refs, self.rank, self.spec.ranks
        send, scatter, gather = refs["send"], refs["scatter"], refs["gather"]
        scatter[slot, rank] = send[rank]
        first = self._exchange(
            [
                self._copy(
                    send.at[rank ^ offset], scatter.at[slot, rank], 0, slot, offset
                )
                for offset in range(1, ranks)
            ]
        )

        def write(block, value):
            gather[slot, rank, block, :] = value

        self._sum([scatter.at[slot, r] for r in range(ranks)], write)
        own = gather.at[slot, rank]
        second = self._exchange(
            [self._copy(own, own, 1, slot, offset) for offset in range(1, ranks)]
        )
        self._unpack([gather.at[slot, c] for c in range(ranks)], out)
        self._drain(first + second)

    def _hier(self, out, slot):
        refs, rank, chips = self.refs, self.rank, self.spec.chips
        send, pair = refs["send"], refs["pair"]
        scatter, gather = refs["scatter"], refs["gather"]
        half = self.packet.chunks // 2
        core, chip_index = rank % 2, rank // 2
        # The other core's half of this rank's packet goes to it; this core's
        # half stays.
        pair[slot, core] = send[pl.ds(core * half, half)]
        other = send.at[pl.ds((1 - core) * half, half)]
        first = self._exchange([self._copy(other, pair.at[slot, core], 0, slot, 1)])
        # The pair sums of this core's half replace that half (never sent).
        for q in range(half):

            def write(block, value, q=q):
                send[core * half + q, block, :] = value

            self._sum([pair.at[slot, c, q] for c in range(2)], write)
        # Quarter q of the half goes to chip q's same core; this chip sums
        # its own quarter over the chips.
        own_quarter = core * half + chip_index
        scatter[slot, chip_index] = send[own_quarter]
        second = self._exchange(
            [
                self._copy(
                    send.at[core * half + (chip_index ^ q)],
                    scatter.at[slot, chip_index],
                    1,
                    slot,
                    2 * q,
                )
                for q in range(1, chips)
            ]
        )

        def write_quarter(block, value):
            gather[slot, own_quarter, block, :] = value

        self._sum([scatter.at[slot, q] for q in range(chips)], write_quarter)
        own = gather.at[slot, own_quarter]
        third = self._exchange(
            [self._copy(own, own, 2, slot, 2 * q) for q in range(1, chips)]
        )
        half_view = gather.at[slot, pl.ds(core * half, half)]
        fourth = self._exchange([self._copy(half_view, half_view, 3, slot, 1)])
        self._unpack([gather.at[slot, c] for c in range(self.packet.chunks)], out)
        self._drain(first + second + third + fourth)

    def _mesh2d(self, out, slot):
        for _ in self._mesh2d_stages(out, slot):
            pass

    def _mesh2d_stages(self, out, slot):
        refs, rank, spec = self.refs, self.rank, self.spec
        send, pair = refs["send"], refs["pair"]
        first, second, gather = refs["first"], refs["second"], refs["gather"]
        core, chip = rank % 2, rank // 2
        x, y = chip % 2, chip // 2
        # Core 0's half goes x then y, core 1's y then x: a = the coordinate
        # along the first dimension, b along the second.
        a = jnp.where(core == 0, x, y)
        to_first = jnp.where(core == 0, 2, 4)
        to_second = 6 - to_first
        half = 4 * core
        keep = half + 2 * a  # the two chunks kept after the first dimension
        pieces = spec.pieces
        prows = self.packet.chunk_shape[0] // pieces

        def rows(ref, p, start=0, size=None):
            """Rows ``start .. start + size`` of piece ``p`` of a chunk view."""
            block = pl.ds(p * prows + start, prows if size is None else size)
            if len(ref.shape) == 3:
                return ref.at[:, block, :]
            return ref.at[block, :]

        def copy(src, dst, phase, p, offset):
            return pltpu.make_async_remote_copy(
                src_ref=rows(src, p),
                dst_ref=rows(dst, p),
                send_sem=refs["send_sem"].at[phase, p, slot],
                recv_sem=refs["recv_sem"].at[phase, p, slot],
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def summed(mine, peer, dst, p):
            """``dst`` rows of piece ``p`` = BF16(this rank's + the peer's
            values) in FP32, by row block (two terms: the same bits in either
            order, so every rank of the pair computes the same sum)."""
            for start in range(0, prows, SUM_ROWS):
                size = min(SUM_ROWS, prows - start)
                total = rows(mine, p, start, size)[...].astype(F32) + rows(
                    peer, p, start, size
                )[...].astype(F32)
                rows(dst, p, start, size)[...] = total.astype(BF16)

        def phase(j, p):
            """The local work before step ``j`` of piece ``p``, then its copy."""
            if j == 0:  # core: this core sums its half of the chip's partials
                return copy(send.at[pl.ds(4 - half, 4)], pair.at[slot], 0, p, 1)
            if j == 1:  # first chip dimension: keep chunks 2 a, 2 a + 1
                for q in range(4):
                    summed(send.at[half + q], pair.at[slot, q], send.at[half + q], p)
                return copy(
                    send.at[pl.ds(half + 2 - 2 * a, 2)], first.at[slot], 1, p, to_first
                )
            if j == 2:  # second chip dimension: both kept chunks both ways
                for q in range(2):
                    summed(send.at[keep + q], first.at[slot, q], send.at[keep + q], p)
                return copy(send.at[pl.ds(keep, 2)], second.at[slot], 2, p, to_second)
            if j == 3:  # summed over all ranks; the all-gathers back: first dimension
                for q in range(2):
                    summed(
                        send.at[keep + q],
                        second.at[slot, q],
                        gather.at[slot, keep + q],
                        p,
                    )
                view = gather.at[slot, pl.ds(keep, 2)]
                return copy(view, view, 3, p, to_first)
            view = gather.at[slot, pl.ds(half, 4)]  # core
            return copy(view, view, 4, p, 1)

        # Piece p runs step j at stage p + j; a stage first waits for the
        # arrivals its steps build on, then starts their copies, the youngest
        # piece first (its short core steps go out before the older pieces'
        # chip steps).
        steps, started = 5, {}
        width = self.packet.width

        def finish(p):
            """Piece ``p`` has landed everywhere: its rows into ``out``."""
            started[(steps - 1, p)].wait_recv()
            lo = p * prows
            used = min(prows, self.packet.rows - lo)
            for c in range(self.packet.chunks if used > 0 else 0):
                value = rows(gather.at[slot, c], p)[...]
                out[pl.ds(lo, used), c * width : (c + 1) * width] = value[:used].astype(
                    out.dtype
                )

        # A piece's rows are written out at the stage after its last step, so
        # they can be used while the younger pieces are still travelling.
        for stage in range(pieces + steps):
            done = []
            for p in reversed(range(pieces)):
                j = stage - p
                if j == steps and pieces > 1:
                    finish(p)
                    done.append(p)
                if not 0 <= j < steps:
                    continue
                if j:
                    started[(j - 1, p)].wait_recv()
                started[(j, p)] = phase(j, p)
                started[(j, p)].start()
            self._run_meanwhile()
            if pieces == 1 and stage == steps:
                started[(steps - 1, 0)].wait_recv()
                self._unpack(
                    [gather.at[slot, c] for c in range(self.packet.chunks)], out
                )
                done.append(0)
            yield stage, done
        for copy_ in started.values():
            copy_.wait_send()


@dataclasses.dataclass(frozen=True)
class AllGatherSpec:
    """An all-gather of a small ``[rows, lanes]`` payload from every rank."""

    rows: int
    lanes: int
    dtype: jax.typing.DTypeLike = F32
    ranks: int = 8
    slots: int = 2

    def scratch(self) -> dict[str, Any]:
        return {
            "gathered": pltpu.VMEM(
                (self.slots, self.ranks, self.rows, self.lanes), self.dtype
            ),
            "send_sem": pltpu.SemaphoreType.DMA((self.slots,)),
            "recv_sem": pltpu.SemaphoreType.DMA((self.slots,)),
        }


class AllGather:
    """Gather ``[rows, lanes]`` from every rank into ``gathered[slot]``
    ([ranks, rows, lanes], rank-major); the same slot rule as :class:`AllReduce`.
    :meth:`start` and :meth:`finish` split a call so other work can run while
    the payloads travel."""

    def __init__(self, spec: AllGatherSpec, refs: dict, rank):
        self.spec, self.refs, self.rank = spec, refs, rank

    def _copies(self, slot):
        refs, rank = self.refs, self.rank
        own = refs["gathered"].at[slot, rank]
        return [
            pltpu.make_async_remote_copy(
                src_ref=own,
                dst_ref=own,
                send_sem=refs["send_sem"].at[slot],
                recv_sem=refs["recv_sem"].at[slot],
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for offset in range(1, self.spec.ranks)
        ]

    def start(self, x, slot) -> None:
        """Store this rank's payload ``x`` and send it to every peer."""
        self.refs["gathered"].at[slot, self.rank][...] = x.astype(self.spec.dtype)
        for copy in self._copies(slot):
            copy.start()

    def finish(self, slot):
        """Wait for the peers' payloads and this rank's sends; returns the
        gathered ref ``[ranks, rows, lanes]``."""
        copies = self._copies(slot)
        for copy in copies:
            copy.wait_recv()
        for copy in copies:
            copy.wait_send()
        return self.refs["gathered"].at[slot]

    def __call__(self, x, slot):
        self.start(x, slot)
        return self.finish(slot)


@dataclasses.dataclass(frozen=True)
class AllToAllSpec:
    """An all-to-all of one ``[rows, lanes]`` chunk per destination rank."""

    rows: int
    lanes: int = LANES
    dtype: jax.typing.DTypeLike = BF16
    ranks: int = 8
    slots: int = 2

    def scratch(self) -> dict[str, Any]:
        return {
            "inbox": pltpu.VMEM(
                (self.slots, self.ranks, self.rows, self.lanes), self.dtype
            ),
            "send_sem": pltpu.SemaphoreType.DMA((self.slots,)),
            "recv_sem": pltpu.SemaphoreType.DMA((self.slots,)),
        }

    def vmem_bytes(self) -> int:
        return math.prod(self.scratch()["inbox"].shape) * jnp.dtype(self.dtype).itemsize


# -- owner rows: reduce-scatter and all-gather ------------------------------------

ROW_TREES = ("mesh2d", "hier")


@dataclasses.dataclass(frozen=True)
class OwnerRowsSpec:
    """Owner-row collectives over the 8 ranks of a 2x2x1 host: rank ``o`` owns
    ``owned`` rows. A full ``[ranks * owned_p, hidden]`` array holds owner
    ``o``'s rows at ``o * owned_p`` (``owned_p``: ``owned`` padded to whole
    16-row BF16 tiles).

    :class:`OwnerReduceScatter` sums an FP32 partial of every row over the
    ranks and leaves each owner its rows, in the sum order of the all-reduce
    ``tree`` (``mesh2d`` or ``hier``: the same bits as that all-reduce);
    :class:`OwnerAllGather` gives every rank every owner's rows. Both take
    caller-provided buffers (:meth:`rs_buffers`, :meth:`ag_buffers`) behind a
    handshake with their peers, like ``AllReduceSpec.handshake``; only
    :meth:`sync` is kernel-lifetime.

    Packets are ``[2 halves, 2 cores, 4 chips, owned_p, hidden / 2]`` BF16:
    owner ``2 * chip + core``'s column half ``h``. ``pieces`` row pieces of
    each owner block (whole 16-row tiles; 0: by rows) run the steps
    staggered, as mesh2d's all-reduce pieces: the same sums, the same bits.
    """

    owned: int
    hidden: int = 5120
    ranks: int = 8
    tree: str = "mesh2d"
    pieces: int = 0

    def __post_init__(self):
        if self.ranks != 8:
            raise ValueError("owner-row collectives run on 8 ranks (2x2 chips x 2)")
        if self.tree not in ROW_TREES:
            raise ValueError(f"tree must be one of {ROW_TREES}")
        if self.hidden % (2 * LANES):
            raise ValueError("hidden must split into two halves of whole lane tiles")
        if self.owned_p % (self.n_pieces * BF16_TILE_ROWS):
            raise ValueError("row pieces: whole 16-row tiles of each owner block")

    @property
    def n_pieces(self) -> int:
        if self.pieces:
            return self.pieces
        tiles = self.owned_p // BF16_TILE_ROWS
        return max(d for d in (1, 2, 3, 4) if tiles % d == 0)

    @property
    def owned_p(self) -> int:
        return round_up(self.owned, BF16_TILE_ROWS)

    @property
    def rows(self) -> int:
        """Rows of the full (padded, owner-major) array."""
        return self.ranks * self.owned_p

    @property
    def half(self) -> int:
        return self.hidden // 2

    def _block(self, *lead):
        return pltpu.VMEM((*lead, self.owned_p, self.half), BF16)

    def rs_buffers(self) -> dict[str, Any]:
        out = {"send": self._block(2, 2, 4), "pair": self._block(2, 4)}
        if self.tree == "mesh2d":
            out |= {"first": self._block(2, 2), "second": self._block(2)}
        else:
            out["chips"] = self._block(2, 4)
        return out

    def ag_buffers(self) -> dict[str, Any]:
        return {"gathered": self._block(2, 2, 4)}

    def sync(self) -> dict[str, Any]:
        """Per collective: DMA semaphores by (step, piece, copy) and the
        handshake."""
        sem = pltpu.SemaphoreType.DMA((3, self.n_pieces, 6))
        return {
            "rs_send_sem": sem,
            "rs_recv_sem": sem,
            "rs_handshake": pltpu.SemaphoreType.REGULAR,
            "ag_send_sem": sem,
            "ag_recv_sem": sem,
            "ag_handshake": pltpu.SemaphoreType.REGULAR,
        }

    @staticmethod
    def _bytes(refs) -> int:
        return sum(
            math.prod(r.shape) * jnp.dtype(r.dtype).itemsize for r in refs.values()
        )

    def rs_bytes(self) -> int:
        return self._bytes(self.rs_buffers())

    def ag_bytes(self) -> int:
        return self._bytes(self.ag_buffers())


class _OwnerRows:
    def __init__(self, spec: OwnerRowsSpec, refs: dict, rank, prefix: str):
        self.spec, self.refs, self.rank = spec, refs, rank
        self.prefix = prefix
        self.core, self.chip = rank % 2, rank // 2
        self.x, self.y = self.chip % 2, self.chip // 2
        self.prows = spec.owned_p // spec.n_pieces
        self.copies = []

    def _rows(self, ref, p):
        """Piece ``p``'s rows of a block view (rows: the second-minor axis)."""
        lead = (slice(None),) * (len(ref.shape) - 2)
        return ref.at[(*lead, pl.ds(p * self.prows, self.prows), slice(None))]

    def _copy(self, src, dst, step, p, index, offset):
        refs, pre = self.refs, self.prefix
        copy = pltpu.make_async_remote_copy(
            src_ref=self._rows(src, p),
            dst_ref=self._rows(dst, p),
            send_sem=refs[pre + "send_sem"].at[step, p, index],
            recv_sem=refs[pre + "recv_sem"].at[step, p, index],
            device_id=(self.rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        self.copies.append(copy)
        return copy

    def _handshake(self, peers) -> None:
        sem = self.refs[self.prefix + "handshake"]
        for offset in peers:
            pl.semaphore_signal(
                sem,
                1,
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(sem, len(peers))

    def _run(self, steps: int, work, final=None) -> None:
        """Piece ``p`` runs step ``j`` at stage ``p + j`` (``work(j, p)``: its
        local work on step ``j - 1``'s arrivals, then its copies), the
        youngest piece first in a stage; ``final(p)`` after its last step's
        arrivals. Returns when every copy to and from this rank landed."""
        started = {}
        pieces = self.spec.n_pieces
        for stage in range(pieces + steps):
            for p in reversed(range(pieces)):
                j = stage - p
                if 0 < j <= steps:
                    for copy in started[(j - 1, p)]:
                        copy.wait_recv()
                if j == steps and final is not None:
                    final(p)
                if 0 <= j < steps:
                    started[(j, p)] = work(j, p)
        for copy in self.copies:
            copy.wait_send()
        self.copies = []

    def _add(self, mine, peer, dst, p) -> None:
        """Piece ``p`` of ``dst`` = BF16(``mine`` + ``peer``) in FP32 (two
        terms: the same bits in either order)."""
        for start in range(0, self.prows, SUM_ROWS):
            size = min(SUM_ROWS, self.prows - start)
            block = pl.ds(p * self.prows + start, size)
            total = mine[block, :].astype(F32) + peer[block, :].astype(F32)
            dst[block, :] = total.astype(BF16)

    def _out(self, out, p, h, total_of) -> None:
        """Rows of piece ``p`` (the owned ones) of ``out``'s column half
        ``h`` = ``total_of(block)`` (FP32 of a row block)."""
        spec = self.spec
        for start in range(0, self.prows, SUM_ROWS):
            lo = p * self.prows + start
            size = min(SUM_ROWS, self.prows - start)
            used = min(size, spec.owned - lo)
            if used <= 0:
                continue
            total = total_of(pl.ds(lo, size)).astype(BF16)
            out[pl.ds(lo, used), pl.ds(h * spec.half, spec.half)] = total[:used].astype(
                out.dtype
            )


class OwnerReduceScatter(_OwnerRows):
    """``out`` [owned, hidden] = this owner's rows of the sum over the ranks
    of every rank's FP32 ``x`` [ranks * owned_p, hidden] (owner-major), BF16
    wire, in the sum order of ``spec.tree``'s all-reduce."""

    def __init__(self, spec: OwnerRowsSpec, refs: dict, rank):
        super().__init__(spec, refs, rank, "rs_")

    def __call__(self, x, out) -> None:
        spec, refs = self.spec, self.refs
        send = refs["send"]
        rp, half = spec.owned_p, spec.half
        for o in range(spec.ranks):
            for h in range(2):
                send[h, o % 2, o // 2] = x[
                    o * rp : (o + 1) * rp, h * half : (h + 1) * half
                ].astype(BF16)
        mesh = spec.tree == "mesh2d"
        self._handshake([1, 2, 4] if mesh else [1, 2, 4, 6])
        if mesh:
            self._run(3, self._mesh2d_step, lambda p: self._mesh2d_out(out, p))
        else:
            self._run(2, self._hier_step, lambda p: self._hier_out(out, p))

    def _pair(self, p):
        """Core pair: the other core's owners' rows go to it."""
        send, pair = self.refs["send"], self.refs["pair"]
        c = self.core
        return [self._copy(send.at[h, 1 - c], pair.at[h], 0, p, h, 1) for h in range(2)]

    def _pair_sums(self, p) -> None:
        """This core's owners' rows become the pair sums."""
        send, pair = self.refs["send"], self.refs["pair"]
        c = self.core
        for h in range(2):
            for q in range(4):
                self._add(send.at[h, c, q], pair.at[h, q], send.at[h, c, q], p)

    def _mesh2d_step(self, j, p):
        """Column half 0 sums along x, then y; half 1 along y, then x."""
        refs = self.refs
        send, first, second = refs["send"], refs["first"], refs["second"]
        c, x0, y0 = self.core, self.x, self.y
        if j == 0:
            return self._pair(p)
        if j == 1:  # first dimension: each half keeps the owners of its line
            self._pair_sums(p)
            step = []
            for k in range(2):
                step.append(  # half 0 to the x neighbour: its owners (1 - x, k)
                    self._copy(
                        send.at[0, c, (1 - x0) + 2 * k], first.at[0, k], 1, p, k, 2
                    )
                )
                step.append(  # half 1 to the y neighbour: its owners (k, 1 - y)
                    self._copy(
                        send.at[1, c, k + 2 * (1 - y0)], first.at[1, k], 1, p, 2 + k, 4
                    )
                )
            return step
        for k in range(2):  # second dimension: the neighbour's own rows to it
            own0, own1 = send.at[0, c, x0 + 2 * k], send.at[1, c, k + 2 * y0]
            self._add(own0, first.at[0, k], own0, p)
            self._add(own1, first.at[1, k], own1, p)
        return [
            self._copy(send.at[0, c, x0 + 2 * (1 - y0)], second.at[0], 2, p, 0, 4),
            self._copy(send.at[1, c, (1 - x0) + 2 * y0], second.at[1], 2, p, 1, 2),
        ]

    def _mesh2d_out(self, out, p) -> None:
        send, second = self.refs["send"], self.refs["second"]
        c, own = self.core, self.chip
        for h in range(2):
            mine, peer = send.at[h, c, own], second.at[h]
            self._out(
                out,
                p,
                h,
                lambda block, mine=mine, peer=peer: mine[block, :].astype(F32)
                + peer[block, :].astype(F32),
            )

    def _hier_step(self, j, p):
        """The four chips' pair sums in chip order, one FP32 sum per half."""
        send, chips = self.refs["send"], self.refs["chips"]
        c, chip = self.core, self.chip
        if j == 0:
            return self._pair(p)
        self._pair_sums(p)
        step = []
        for q in range(1, 4):
            for h in range(2):
                step.append(
                    self._copy(
                        send.at[h, c, chip ^ q],
                        chips.at[h, chip],
                        1,
                        p,
                        2 * (q - 1) + h,
                        2 * q,
                    )
                )
        for h in range(2):
            rows = pl.ds(p * self.prows, self.prows)
            chips[h, chip, rows, :] = send[h, c, chip, rows, :]
        return step

    def _hier_out(self, out, p) -> None:
        chips = self.refs["chips"]

        def total(block, h):
            value = chips[h, 0, block, :].astype(F32)
            for q in range(1, 4):
                value = value + chips[h, q, block, :].astype(F32)
            return value

        for h in range(2):
            self._out(out, p, h, lambda block, h=h: total(block, h))


class OwnerAllGather(_OwnerRows):
    """Every owner's ``owned`` rows on every rank: :meth:`__call__` gathers
    this rank's ``x`` [owned or owned_p, hidden] into ``gathered`` and
    :meth:`unpack` lays the owners' rows out owner-major."""

    def __init__(self, spec: OwnerRowsSpec, refs: dict, rank):
        super().__init__(spec, refs, rank, "ag_")

    def __call__(self, x) -> None:
        spec, refs = self.spec, self.refs
        g = refs["gathered"]
        rp, half = spec.owned_p, spec.half
        c, chip = self.core, self.chip
        for h in range(2):
            value = x[:, h * half : (h + 1) * half].astype(BF16)
            if value.shape[0] < rp:
                value = jnp.concatenate(
                    [value, jnp.zeros((rp - value.shape[0], half), BF16)]
                )
            g[h, c, chip] = value
        self._handshake([1, 2, 4])
        self._run(3, self._step)

    def _step(self, j, p):
        """Half 0 along y, then x; half 1 along x, then y; then the core pair."""
        g = self.refs["gathered"]
        c, chip, x0, y0 = self.core, self.chip, self.x, self.y
        if j == 0:
            return [
                self._copy(g.at[0, c, chip], g.at[0, c, chip], 0, p, 0, 4),
                self._copy(g.at[1, c, chip], g.at[1, c, chip], 0, p, 1, 2),
            ]
        if j == 1:
            step = []
            for k in range(2):
                a, b = g.at[0, c, x0 + 2 * k], g.at[1, c, k + 2 * y0]
                step.append(self._copy(a, a, 1, p, k, 2))
                step.append(self._copy(b, b, 1, p, 2 + k, 4))
            return step
        return [self._copy(g.at[h, c], g.at[h, c], 2, p, h, 1) for h in range(2)]

    def unpack(self, out) -> None:
        """``out`` [ranks * owned_p, hidden] = the owners' rows, owner-major."""
        spec, g = self.spec, self.refs["gathered"]
        rp, half = spec.owned_p, spec.half
        for o in range(spec.ranks):
            for h in range(2):
                out[pl.ds(o * rp, rp), pl.ds(h * half, half)] = g[
                    h, o % 2, o // 2
                ].astype(out.dtype)


def owner_rows_call(mesh, spec: OwnerRowsSpec, ops: str = "rs+ag", *, interpret=None):
    """Standalone wrapper for tests and timing: ``f(iterations, x)``, ``x``
    FP32 [ranks * rows, hidden] sharded (each rank's full owner-major
    partial). Each iteration runs ``ops``: ``rs+ag`` sets ``x`` to the
    all-gathered reduce-scatter of ``x / ranks`` (an all-reduce), ``rs`` /
    ``ag`` one collective alone. Returns each rank's last full array (BF16;
    ``rs``: the owner's rows at its own block)."""
    (axis,) = mesh.axis_names
    names, shapes = _scratch_list(spec.sync())
    scale = 1.0 / spec.ranks
    rp = spec.owned_p

    def kernel(count_ref, x_ref, out_ref, *scratch):
        refs = dict(zip(names, scratch))
        rank = lax.axis_index(axis)
        barrier(rank, spec.ranks)
        out_ref[...] = x_ref[...].astype(BF16)

        @pl.loop(0, count_ref[0])
        def _(i):
            if "rs" in ops:

                def rs(**buffers):
                    x = out_ref[...].astype(F32) * scale
                    own = out_ref.at[pl.ds(rank * rp, spec.owned)]
                    OwnerReduceScatter(spec, {**refs, **buffers}, rank)(x, own)

                pl.run_scoped(rs, **spec.rs_buffers())
            if "ag" in ops:

                def ag(**buffers):
                    gather = OwnerAllGather(spec, {**refs, **buffers}, rank)
                    gather(out_ref.at[pl.ds(rank * rp, rp)])
                    gather.unpack(out_ref)

                pl.run_scoped(ag, **spec.ag_buffers())

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.rows, spec.hidden), BF16),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=vmem),
        ],
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(
                spec.rs_bytes()
                + spec.ag_bytes()
                + 3 * spec.rows * spec.hidden * 4
                + (16 << 20),
                100 << 20,
            ),
            has_side_effects=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_owner_rows_{ops.replace('+', '_')}",
    )
    return jax.jit(
        jax.shard_map(
            call, mesh=mesh, in_specs=(P(), P(axis)), out_specs=P(axis), check_vma=False
        )
    )


def _scratch_list(scratch: dict[str, Any]):
    return list(scratch), list(scratch.values())


def all_reduce_call(mesh, spec: AllReduceSpec, *, interpret=None):
    """Standalone wrapper for tests and timing.

    ``f(iterations, x)``: ``iterations`` int32 [1] (replicated), ``x`` FP32
    [ranks * rows, hidden] sharded over the mesh axis. Runs ``x <- AR(x) /
    ranks`` that many times inside one kernel (slots alternating) and returns
    the last result per rank, BF16, with the same sharding.
    """
    (axis,) = mesh.axis_names
    # With ``handshake`` the buffers live only inside each call (a scope).
    names, shapes = _scratch_list(spec.sync() if spec.handshake else spec.scratch())
    scale = 1.0 / spec.ranks

    def kernel(count_ref, x_ref, out_ref, *scratch):
        refs = dict(zip(names, scratch))
        rank = lax.axis_index(axis)
        barrier(rank, spec.ranks)
        out_ref[...] = x_ref[...].astype(BF16)

        @pl.loop(0, count_ref[0])
        def _(i):
            x = out_ref[...].astype(F32) * scale
            if not spec.handshake:
                AllReduce(spec, refs, rank).reduce(x, out_ref, lax.rem(i, spec.slots))
                return

            def call(**buffers):
                AllReduce(spec, {**refs, **buffers}, rank).reduce(x, out_ref, 0)

            pl.run_scoped(call, **spec.buffers())

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.rows, spec.hidden), BF16),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=vmem),
        ],
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(
                spec.vmem_bytes() + 3 * spec.rows * spec.hidden * 4 + (16 << 20),
                100 << 20,
            ),
            has_side_effects=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_all_reduce_{spec.algorithm}",
    )
    return jax.jit(
        jax.shard_map(
            call, mesh=mesh, in_specs=(P(), P(axis)), out_specs=P(axis), check_vma=False
        )
    )


def all_gather_call(mesh, spec: AllGatherSpec, *, interpret=None):
    """Standalone wrapper: ``f(iterations, x)`` with ``x`` [ranks * rows, lanes]
    sharded; each iteration gathers the current payload and keeps rank 0's
    entry plus this rank's index, so the chain depends on every exchange.
    Returns [ranks * ranks * rows, lanes]: every rank's last gathered buffer."""
    (axis,) = mesh.axis_names
    names, shapes = _scratch_list(spec.scratch())

    def kernel(count_ref, x_ref, out_ref, *scratch):
        refs = dict(zip(names, scratch))
        rank = lax.axis_index(axis)
        barrier(rank, spec.ranks)
        gather = AllGather(spec, refs, rank)
        out_ref[0] = x_ref[...]

        @pl.loop(0, count_ref[0])
        def _(i):
            slot = lax.rem(i, spec.slots)
            gathered = gather(out_ref[0], slot)
            out_ref[...] = gathered[...]

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.ranks, spec.rows, spec.lanes), spec.dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=vmem),
        ],
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, has_side_effects=True
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_all_gather",
    )

    def local(count, x):
        return call(count, x).reshape(spec.ranks * spec.rows, spec.lanes)

    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P(axis)),
            out_specs=P(axis),
            check_vma=False,
        )
    )
