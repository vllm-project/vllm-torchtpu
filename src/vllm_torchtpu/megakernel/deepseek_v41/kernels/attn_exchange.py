# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two all-to-alls of attention DP ("dp8"): request ``b``'s rows are
attended by its owner rank ``b % ranks`` with all 64 heads.

* queries: after q_b each rank holds every row's eight heads of its o_group;
  the input chain writes them into per-owner chunks (:meth:`writer`), and the
  owner receives the 64 heads of its rows (:meth:`start_queries`,
  :meth:`wait_queries`, :meth:`queries`);
* outputs: the owner's attention output goes back to the o_groups, each rank
  receiving every row's eight heads of its group before wo_a
  (:meth:`send_outputs` after the core, or :meth:`send_rows` per bundle of
  core rows during it, the core's output and the send chunks then rings of
  two bundles); phase 3 reads them from the inbox (:meth:`rows`).

A chunk is ``[owned rows * 8, 512]`` BF16 (row ``i``'s eight heads at rows
``8 i ..``): no BF16 tile padding on the wire. Queries use inbox slot 0,
outputs slot 1; a slot is rewritten only after every rank has passed the
other exchange, so no extra handshake is needed.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import collectives

BF16 = jnp.bfloat16
HEADS = 8  # per o_group
HEAD_DIM = 512
QUERIES, OUTPUTS = 0, 1  # inbox slots


@dataclasses.dataclass(frozen=True)
class ExchangeSpec:
    """``requests`` requests of ``group`` rows dealt round robin to
    ``ranks`` owners."""

    requests: int
    group: int = 1
    ranks: int = 8

    @property
    def owned_requests(self) -> int:
        return -(-self.requests // self.ranks)

    @property
    def rows(self) -> int:
        """Rows per owner (the owner's core rows)."""
        return self.owned_requests * self.group

    @property
    def step_rows(self) -> int:
        return self.requests * self.group

    def placement(self, t: int) -> tuple[int, int] | None:
        """``(owner, owner row)`` of step row ``t`` (None past the requests)."""
        if t >= self.step_rows:
            return None
        b, r = divmod(t, self.group)
        return b % self.ranks, (b // self.ranks) * self.group + r

    @property
    def all_to_all(self) -> collectives.AllToAllSpec:
        return collectives.AllToAllSpec(
            rows=self.rows * HEADS, lanes=HEAD_DIM, ranks=self.ranks
        )

    def scratch(self) -> dict[str, Any]:
        """Kernel-lifetime: the two inbox slots and their semaphores (and the
        send semaphores of the two output pieces in flight)."""
        return self.all_to_all.scratch() | {"piece_sem": pltpu.SemaphoreType.DMA((2,))}

    def chunks(self, rows: int | None = None) -> Any:
        """A send buffer: [ranks, rows * 8, 512] BF16 (all owned rows)."""
        rows = self.rows if rows is None else rows
        return pltpu.VMEM((self.ranks, rows * HEADS, HEAD_DIM), BF16)

    def owned(self, rows: int | None = None) -> Any:
        """The owner's queries or outputs: [rows, 64, 512] BF16."""
        rows = self.rows if rows is None else rows
        return pltpu.VMEM((rows, HEADS * self.ranks, HEAD_DIM), BF16)


class AttentionExchange:
    def __init__(self, spec: ExchangeSpec, refs: dict, rank):
        self.spec, self.refs, self.rank = spec, refs, rank

    def _copy(self, send, slot, peer):
        """The remote copy of chunk ``peer`` of ``send`` into ``peer``'s inbox
        ``slot`` at this rank."""
        refs = self.refs
        return pltpu.make_async_remote_copy(
            src_ref=send.at[peer],
            dst_ref=refs["inbox"].at[slot, self.rank],
            send_sem=refs["send_sem"].at[slot],
            recv_sem=refs["recv_sem"].at[slot],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _peers(self):
        return [self.rank ^ offset for offset in range(1, self.spec.ranks)]

    def _start(self, send, slot):
        self.refs["inbox"][slot, self.rank] = send[self.rank]
        copies = [self._copy(send, slot, peer) for peer in self._peers()]
        for copy in copies:
            copy.start()
        return copies

    @staticmethod
    def _wait(copies) -> None:
        for copy in copies:
            copy.wait_recv()
        for copy in copies:
            copy.wait_send()

    # -- queries ----------------------------------------------------------------

    def writer(self, send):
        """The input chain's ``q_out(start, value)``: each row's eight heads
        into its owner's chunk of ``send``."""
        spec = self.spec

        def write(start, value):
            for k in range(value.shape[0]):
                place = spec.placement(start + k)
                if place is not None:
                    d, i = place
                    send[d, pl.ds(i * HEADS, HEADS), :] = value[k]

        return write

    def start_queries(self, send):
        """Send the query chunks; returns what :meth:`wait_queries` waits
        (other work, e.g. the indexer, may run in between)."""
        return self._start(send, QUERIES)

    def wait_queries(self, copies) -> None:
        """After this, ``send`` is free and the inbox holds the queries."""
        self._wait(copies)

    def queries(self, own) -> None:
        """The received queries into ``own`` [rows, 64, 512]."""
        inbox = self.refs["inbox"].at[QUERIES]
        for g in range(self.spec.ranks):
            for i in range(self.spec.rows):
                heads = inbox[g, pl.ds(i * HEADS, HEADS), :]
                own[i, pl.ds(g * HEADS, HEADS), :] = heads

    # -- outputs ----------------------------------------------------------------

    def _pack(self, own, send, base, rows) -> None:
        """Rows ``base .. base + rows - 1`` (``base`` may be traced) of
        ``own`` into the chunks; two rows per store, a whole BF16 tile."""
        for g in range(self.spec.ranks):
            for r in range(0, rows, 2):
                pair = [own[base + r + j, pl.ds(g * HEADS, HEADS), :] for j in (0, 1)]
                at = pl.multiple_of((base + r) * HEADS, 2 * HEADS)
                send[g, pl.ds(at, 2 * HEADS), :] = jnp.concatenate(pair)

    def send_outputs(self, own, send) -> None:
        """All of the owner's outputs ``own`` [rows, 64, 512] to the o_groups
        (after the core)."""
        spec = self.spec
        for g in range(spec.ranks):
            for i in range(spec.rows):
                send[g, pl.ds(i * HEADS, HEADS), :] = own[i, pl.ds(g * HEADS, HEADS), :]
        self._wait(self._start(send, OUTPUTS))

    def _piece(self, send, peer, parity, k, rows):
        """Output piece ``k`` (ring slot ``parity``) of ``rows`` core rows to
        ``peer``."""
        refs, size = self.refs, rows * HEADS
        src = send.at[peer, pl.ds(pl.multiple_of(parity * size, 2 * HEADS), size)]
        dst = refs["inbox"].at[
            OUTPUTS, self.rank, pl.ds(pl.multiple_of(k * size, 2 * HEADS), size)
        ]
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=refs["piece_sem"].at[parity],
            recv_sem=refs["recv_sem"].at[OUTPUTS],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def send_rows(self, own, send, k, rows) -> None:
        """Piece ``k`` (traced) of ``rows`` core rows to the o_groups, during
        the core: ``own`` [2 rows, 64, 512] and ``send`` [ranks, 2 rows * 8,
        512] hold two pieces (slot ``k % 2``). :meth:`finish_rows` waits."""
        parity = lax.rem(k, 2)

        @pl.when(k >= 2)
        def _():  # piece k - 2 has left this slot
            for peer in self._peers():
                self._piece(send, peer, parity, k - 2, rows).wait_send()

        size = rows * HEADS
        self._pack(own, send, parity * rows, rows)
        src = pl.ds(pl.multiple_of(parity * size, 2 * HEADS), size)
        dst = pl.ds(pl.multiple_of(k * size, 2 * HEADS), size)
        self.refs["inbox"][OUTPUTS, self.rank, dst] = send[self.rank, src]
        for peer in self._peers():
            self._piece(send, peer, parity, k, rows).start()

    def finish_rows(self, send, rows) -> None:
        """Wait every peer's pieces and this rank's last two."""
        pieces = self.spec.rows // rows
        for k in range(pieces):
            for peer in self._peers():
                self._piece(send, peer, k % 2, k, rows).wait_recv()
        for k in range(max(pieces - 2, 0), pieces):
            for peer in self._peers():
                self._piece(send, peer, k % 2, k, rows).wait_send()

    def rows(self, start: int, size: int, stage):
        """Step rows ``start .. start + size - 1``: their eight heads of this
        rank's o_group, [size, 8, 512] BF16 (zeros past the requests), copied
        from the output inbox through ``stage`` [>= size, 8, 512] (phase 3's
        ``attn`` rows, one row block at a time)."""
        inbox = self.refs["inbox"].at[OUTPUTS]
        for k, t in enumerate(range(start, start + size)):
            place = self.spec.placement(t)
            if place is None:
                stage[k] = jnp.zeros((HEADS, HEAD_DIM), BF16)
            else:
                d, i = place
                stage[k] = inbox[d, pl.ds(i * HEADS, HEADS), :]
        return stage[pl.ds(0, size)]
