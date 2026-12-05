# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Window-sized collectives over one host's ranks, HBM to HBM, in row chunks.

Rank ``r`` = 2 * chip + core on a 2x2 chip mesh without wraparound: its core
mate is ``r ^ 1`` (the chip's pair path), its neighbours ``r ^ 2`` (x) and
``r ^ 4`` (y) one link away, the diagonal chip's same core ``r ^ 6`` two.
Every rank holds one stripe of ``rows`` rows; a stripe moves as ``chunks``
row chunks, so later hops of a chunk overlap the first hops of later ones.
Core ``k``'s first neighbour ``A`` is ``r ^ 2`` for core 0 and ``r ^ 4`` for
core 1, its second ``B`` the other one: core 0 uses x first, core 1 y first,
so both links of a chip carry the same bytes.

* :func:`all_gather` (``buf [ranks, rows, cols]``, this rank's stripe at
  ``buf[rank]`` on entry, every stripe on exit):

  - ``direct``: the stripe to all 7 peers (a diagonal copy takes two
    links: a directed link carries 8 stripes' bytes per call);
  - ``relay``: chip-level receive (CO-01(hierarchical-two-level-reduction)):
    the stripe to the mate and to the same core of both neighbour chips;
    ``A`` forwards it to its own ``B``, the diagonal chip; every rank
    forwards the three stripes it received over the links to its mate.
    3 stripes' bytes per directed link, the ring minimum.

* :func:`reduce_scatter` (``part [ranks, rows, cols]`` FP32; stripe ``j``
  summed over the ranks into rank ``j``'s ``out [rows, cols]`` BF16; every
  term on the wire BF16, sums in FP32, the result BF16):

  - ``direct``: each rank's BF16 term of stripe ``j`` to rank ``j``, summed
    there in rank order (one rounding of each term and of the total, the
    decode ``rsag`` bits); 8 stripes' bytes per directed link;
  - ``relay``: the core pair first (core ``k`` sums the pair's terms of the
    core-``k`` stripes ``P[s]``), then ``P[A]`` and ``P[D]`` (``D = r ^ 6``)
    to ``A``; ``A``'s ``P_A[B]`` arrives, ``r`` sends ``P_A[B] + P[B]`` to
    ``B``; the owner sums its ``P[r]``, ``A``'s one-chip and ``B``'s two-chip
    arrivals in that order. A BF16 rounding at each step (the decode
    ``mesh2d`` class); 3 stripes' bytes per directed link.

* :func:`all_to_all` (``send [ranks, rows, cols]`` -> ``recv [ranks, rows,
  cols]``, chunk ``d`` to rank ``d``): direct (every byte moves its own
  distance: the minimum).

Receive semaphores are indexed by (inbox slot, chunk); each arrives once per
call.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
ALGORITHMS = ("direct", "relay")


@dataclasses.dataclass(frozen=True)
class StripeSpec:
    """``rows`` rows of ``cols`` columns per rank stripe, moved as
    ``chunks`` row chunks; FP32 sums in ``tile_rows``-row VMEM tiles."""

    rows: int
    cols: int
    dtype: Any = BF16
    chunks: int = 8
    algorithm: str = "relay"
    ranks: int = 8
    tile_rows: int = 32

    def __post_init__(self):
        if self.ranks != 8:
            raise NotImplementedError("one 2x2 host: 8 ranks")
        if self.rows % self.chunks or self.chunk_rows % self.tile_rows:
            raise ValueError(f"{self.rows} rows in {self.chunks} chunks of whole tiles")
        if self.algorithm not in ALGORITHMS:
            raise ValueError(self.algorithm)

    @property
    def chunk_rows(self) -> int:
        return self.rows // self.chunks

    def sems(self) -> dict[str, Any]:
        return {
            "recv": pltpu.SemaphoreType.DMA((self.ranks, self.chunks)),
            "send": pltpu.SemaphoreType.DMA(()),
        }

    def sum_scratch(self, terms: int = 3) -> dict[str, Any]:
        rows, cols = self.tile_rows, self.cols
        return {
            "bf16": pltpu.VMEM((2, terms, rows, cols), BF16),
            "f32": pltpu.VMEM((2, rows, cols), F32),
            "out": pltpu.VMEM((2, rows, cols), BF16),
            "in_sem": pltpu.SemaphoreType.DMA((2,)),
            "out_sem": pltpu.SemaphoreType.DMA((2,)),
        }

    def stripe_bytes(self) -> int:
        return self.rows * self.cols * jnp.dtype(self.dtype).itemsize


def _peers(rank):
    """(A, B): this core's first and second neighbour."""
    core = lax.rem(rank, 2)
    a = jnp.where(core == 0, rank ^ 2, rank ^ 4)
    b = jnp.where(core == 0, rank ^ 4, rank ^ 2)
    return a, b


class _Copies:
    """Remote copies of one call: started ones are waited at the end."""

    def __init__(self, spec: StripeSpec, rank, sems):
        self.spec, self.rank, self.sems = spec, rank, sems
        self.started = []

    def _copy(self, src, dst, peer, slot, c):
        spec = self.spec
        block = pl.ds(c * spec.chunk_rows, spec.chunk_rows)
        return pltpu.make_async_remote_copy(
            src_ref=src.at[block],
            dst_ref=dst.at[block],
            send_sem=self.sems["send"],
            recv_sem=self.sems["recv"].at[slot, c],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def send(self, src, dst, peer, slot, c) -> None:
        """Chunk ``c`` of ``src`` into ``peer``'s ``dst`` (its slot ``slot``)."""
        copy = self._copy(src, dst, peer, slot, c)
        copy.start()
        self.started.append(copy)

    def arrived(self, dst, slot, c) -> None:
        self._copy(dst, dst, self.rank, slot, c).wait_recv()

    def finish(self) -> None:
        for copy in self.started:
            copy.wait_send()


# -- all-gather -------------------------------------------------------------


def all_gather(spec: StripeSpec, rank, buf, sems) -> None:
    """Every rank's stripe into every rank's ``buf`` (see the module)."""
    io = _Copies(spec, rank, sems)

    def send(stripe, c, peer):
        io.send(buf.at[stripe], buf.at[stripe], peer, stripe, c)

    def arrived(stripe, c):
        io.arrived(buf.at[stripe], stripe, c)

    if spec.algorithm == "direct":
        for c in range(spec.chunks):
            for offset in range(1, spec.ranks):
                send(rank, c, rank ^ offset)
        for c in range(spec.chunks):
            for offset in range(1, spec.ranks):
                arrived(rank ^ offset, c)
    else:
        a, b = _peers(rank)
        lag = 1
        for step in range(spec.chunks + lag):
            if step < spec.chunks:
                for peer in (rank ^ 1, a, b):
                    send(rank, step, peer)
            c = step - lag
            if c < 0:
                continue
            # A's stripe on to B (A's diagonal); then the three link
            # arrivals to the mate (the diagonal one arrives from B).
            arrived(a, c)
            send(a, c, b)
            send(a, c, rank ^ 1)
            arrived(b, c)
            send(b, c, rank ^ 1)
            arrived(rank ^ 6, c)
            send(rank ^ 6, c, rank ^ 1)
        mate = rank ^ 1
        for c in range(spec.chunks):
            for stripe in (mate, mate ^ 2, mate ^ 4, mate ^ 6):
                arrived(stripe, c)
    io.finish()


# -- reduce-scatter -----------------------------------------------------------


def _tile_sum(spec: StripeSpec, terms, out, c, scratch) -> None:
    """``out`` chunk ``c`` = BF16 of the FP32 sum of ``terms`` in order;
    a term is ``(ref, is_f32)``: an FP32 term (at most one, the first) is
    rounded to BF16 first (its wire value). Tiles of ``tile_rows`` rows in
    two VMEM slots: the next tile's loads and the last one's store overlap
    this tile's sum."""
    rows = spec.tile_rows
    tiles = spec.chunk_rows // rows

    def block(t):
        return pl.ds(c * spec.chunk_rows + t * rows, rows)

    def load(t, i, slot):
        ref, is_f32 = terms[i]
        dst = scratch["f32"].at[slot] if is_f32 else scratch["bf16"].at[slot, i]
        return pltpu.make_async_copy(ref.at[block(t)], dst, scratch["in_sem"].at[slot])

    def store(t, slot):
        return pltpu.make_async_copy(
            scratch["out"].at[slot], out.at[block(t)], scratch["out_sem"].at[slot]
        )

    for i in range(len(terms)):
        load(0, i, 0).start()
    for t in range(tiles):
        slot = t % 2
        if t + 1 < tiles:
            for i in range(len(terms)):
                load(t + 1, i, 1 - slot).start()
        for i in range(len(terms)):
            load(t, i, slot).wait()
        total = None
        for i, (_, is_f32) in enumerate(terms):
            if is_f32:
                value = scratch["f32"][slot].astype(BF16).astype(F32)
            else:
                value = scratch["bf16"][slot, i].astype(F32)
            total = value if total is None else total + value
        assert total is not None
        if t >= 2:
            store(t - 2, slot).wait()
        scratch["out"][slot] = total.astype(BF16)
        store(t, slot).start()
    for t in range(max(tiles - 2, 0), tiles):
        store(t, t % 2).wait()


def reduce_scatter(spec: StripeSpec, rank, part, out, wire, inbox, sems, scratch):
    """Stripe ``j`` of every rank's ``part`` (HBM FP32 ``[ranks, rows,
    cols]``) summed into rank ``j``'s ``out`` (HBM BF16 ``[rows, cols]``);
    ``wire`` and ``inbox`` HBM BF16 ``[ranks, rows, cols]`` work buffers
    (this rank's terms and sums; the arrivals by slot)."""
    io = _Copies(spec, rank, sems)
    if spec.algorithm == "direct":
        for c in range(spec.chunks):
            for offset in range(1, spec.ranks):
                j = rank ^ offset
                _tile_sum(spec, [(part.at[j], True)], wire.at[j], c, scratch)
                io.send(wire.at[j], inbox.at[rank], j, rank, c)
            _tile_sum(spec, [(part.at[rank], True)], inbox.at[rank], c, scratch)
        for c in range(spec.chunks):
            for offset in range(1, spec.ranks):
                io.arrived(inbox.at[rank ^ offset], rank ^ offset, c)
            # Rank order: the same association at every owner.
            terms = [(inbox.at[j], False) for j in range(spec.ranks)]
            _tile_sum(spec, terms, out, c, scratch)
        io.finish()
        return
    mate = rank ^ 1
    a, b = _peers(rank)
    mine = (rank, a, b, rank ^ 6)  # this core's stripes
    # Inbox slots: the mate's terms of this core's stripes at their stripe;
    # A's one-chip sum at rank ^ 1, A's sum for B at rank ^ 3, B's
    # two-chip sum at rank ^ 5 (slots of the mate's stripes, unused here).
    one, relay, two = rank ^ 1, rank ^ 3, rank ^ 5
    for c in range(spec.chunks):
        for s in (mate, mate ^ 2, mate ^ 4, mate ^ 6):
            _tile_sum(spec, [(part.at[s], True)], wire.at[s], c, scratch)
            io.send(wire.at[s], inbox.at[s], mate, s, c)
    for c in range(spec.chunks):
        for s in mine:
            io.arrived(inbox.at[s], s, c)
            _tile_sum(
                spec, [(part.at[s], True), (inbox.at[s], False)], wire.at[s], c, scratch
            )
        io.send(wire.at[a], inbox.at[a ^ 1], a, a ^ 1, c)  # A's one-chip sum
        io.send(wire.at[rank ^ 6], inbox.at[a ^ 3], a, a ^ 3, c)  # for A to relay
        io.arrived(inbox.at[relay], relay, c)
        _tile_sum(
            spec,
            [(inbox.at[relay], False), (wire.at[b], False)],
            wire.at[b],
            c,
            scratch,
        )
        io.send(wire.at[b], inbox.at[b ^ 5], b, b ^ 5, c)  # B's two-chip sum
    for c in range(spec.chunks):
        io.arrived(inbox.at[one], one, c)
        io.arrived(inbox.at[two], two, c)
        terms = [(wire.at[rank], False), (inbox.at[one], False), (inbox.at[two], False)]
        _tile_sum(spec, terms, out, c, scratch)
    io.finish()


# -- all-to-all -----------------------------------------------------------------


def all_to_all(spec: StripeSpec, rank, send, recv, sems) -> None:
    """Chunk ``d`` of ``send`` to rank ``d``'s ``recv[rank]`` (this rank's own
    chunk stays in ``send[rank]``: the caller reads it there)."""
    io = _Copies(spec, rank, sems)
    for c in range(spec.chunks):
        for offset in range(1, spec.ranks):
            peer = rank ^ offset
            io.send(send.at[peer], recv.at[rank], peer, rank, c)
    for c in range(spec.chunks):
        for offset in range(1, spec.ranks):
            io.arrived(recv.at[rank ^ offset], rank ^ offset, c)
    io.finish()
