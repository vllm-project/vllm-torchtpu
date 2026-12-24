# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The stage's cached prefix page all-gather (``prefill_megakernel``'s
``kimi_prefill_prefix_page_gather``) run from inside another kernel.

The host kernel calls :meth:`PageRing.start` before its own work,
:meth:`PageRing.poll` between pieces of it and :meth:`PageRing.finish` after
it. The ring lays pages out as the standalone kernel does: rank r's pages of
arena group g land in group g's ``out`` from slot ``r * slots + 1``. Each
owner's pages ride the six streams in contiguous shares, each rank receives a
stream's step-k pages and forwards them downstream, a share in one copy per
power-of-two run of its pages (few large copies, not one per page). A poll
only takes a step whose pages have all arrived, so the host's work fills the
ring's waits; :meth:`finish` waits for the rest.
Every arena group runs its own ring over the same streams, with a receive
semaphore per group, stream and step (a neighbour may run steps ahead).
Every page lands as the pool holds it, so the gathered pages are the
standalone kernel's bit for bit.
"""

import functools

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_megakernel import GATHER_STREAMS

DONE = 1 << 30  # a finished stream's arrival threshold: never met


def scratch_shapes(groups, ranks):
    """The ring's scratch, in :class:`PageRing`'s ``refs`` order."""
    return (pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA((GATHER_STREAMS, )),
            pltpu.SemaphoreType.DMA((groups, GATHER_STREAMS, ranks)), pltpu.SemaphoreType.REGULAR,
            pltpu.SMEM((3 * GATHER_STREAMS + 1, ), jnp.int32))


def out_shape(pool, ranks, slots):
    """An arena group's ``out``: every rank's ``slots`` page slots (the standalone gather's)."""
    return (ranks * slots, *pool.shape[1:])


class PageRing:
    """The ring of each arena group g's ``outs[g]`` (``out_shape``) from each
    rank's ``pool`` pages ``ids[g, 1:1 + counts[g, rank]]`` (``ids`` ``[groups,
    slots]`` and ``counts`` ``[groups, ranks]`` in SMEM, the ring ``tables``
    too); ``refs`` as :func:`scratch_shapes`. Inside a kernel with a
    ``collective_id``."""

    def __init__(self, tables, counts, ids, pool, outs, refs):
        self.counts, self.ids, self.pool, self.outs = counts, ids, pool, tuple(outs)
        self.local_sem, self.send_sems, self.recv_sems, self.done, self.state = refs
        self.groups, self.ranks = counts.shape
        self.slots = ids.shape[1]
        self.tables = tables
        self.rank = lax.axis_index("k3_sp")
        units = 1
        for size in pool.shape[1:]:
            units *= size
        self.page_units = units * pool.dtype.itemsize // 32  # a DMA semaphore counts 32-byte units
        self.run_bits = (-(-(self.slots - 1) // GATHER_STREAMS)).bit_length()  # a share's largest run
        self.streams = []
        for stream in range(GATHER_STREAMS):
            family, direction = stream // 2 % 3, (-1 if stream % 2 == 0 else 1)
            position = tables[family, 0, self.rank]
            self.streams.append((stream, family, direction, position, self._ring(family, position + direction)))

    # state: per stream its step and group (the next chunks it takes), their arrival threshold; streams left
    def _step(self, stream):
        return self.state.at[stream]

    def _group(self, stream):
        return self.state.at[GATHER_STREAMS + stream]

    def _need(self, stream):
        return self.state.at[2 * GATHER_STREAMS + stream]

    def _live(self):
        return self.state.at[3 * GATHER_STREAMS]

    def _ring(self, family, position):
        return self.tables[family, 1, position % self.ranks]

    def _owner(self, stream, step):
        _, family, direction, position, _ = self.streams[stream]
        return self._ring(family, position - direction * step)

    def _share(self, group, owner, stream):
        """``(first, pages)``: the stream's contiguous share of the owner's pages (the earlier streams one more
        where they do not divide evenly)."""
        total = self.counts[group, owner]
        each, extra = total // GATHER_STREAMS, total % GATHER_STREAMS
        return stream * each + jnp.minimum(stream, extra), each + (stream < extra).astype(jnp.int32)

    def _runs(self, group, owner, stream):  # group: static
        """The share as power-of-two runs of pages, largest first: ``(run, taken)`` of each size, the owner's
        ``out`` slots and whether the share has that run."""
        first, pages = self._share(group, owner, stream)
        runs = []
        for bit in reversed(range(self.run_bits)):
            taken = (pages >> bit) % 2 == 1
            runs.append((self.outs[group].at[pl.ds(owner * self.slots + 1 + first, 1 << bit)], taken))
            first = first + jnp.where(taken, 1 << bit, 0)
        return runs

    def _remote(self, src, dst, stream, group, step, peer):
        return pltpu.make_async_remote_copy(src, dst, self.send_sems.at[stream],
                                            self.recv_sems.at[group, stream, step], device_id=(peer, ),
                                            device_id_type=pl.DeviceIdType.MESH)

    def _page(self, group, owner, q):  # group: static
        return self.outs[group].at[owner * self.slots + 1 + q]

    def _local(self, group, q):
        return pltpu.make_async_copy(self.pool.at[self.ids[group, 1 + q]],
                                     self._page(group, self.rank, q), self.local_sem)

    def _set_need(self, stream, step, group):
        need = self._share(group, self._owner(stream, step), stream)[1] * self.page_units
        self._need(stream)[...] = jnp.where(step < self.ranks, need, DONE)

    def start(self):
        """Copy this rank's own pages, meet the neighbours (their ``out`` exists) and send every group's pages
        downstream, a stream's share page by page (the pool holds them apart)."""
        for group in range(self.groups):
            @pl.loop(0, self.counts[group, self.rank])
            def start_local(q, group=group):
                self._local(group, q).start()

        barrier = pltpu.get_barrier_semaphore()
        for _, _, _, _, peer in self.streams:
            pl.semaphore_signal(barrier, 1, device_id=(peer, ), device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, GATHER_STREAMS)

        for stream, _, _, _, downstream in self.streams:
            for group in range(self.groups):
                first, pages = self._share(group, self.rank, stream)

                @pl.loop(first, first + pages)
                def seed(q, stream=stream, group=group, downstream=downstream):
                    self._remote(self.pool.at[self.ids[group, 1 + q]], self._page(group, self.rank, q), stream,
                                 group, 1, downstream).start()
            self._step(stream)[...] = jnp.int32(1)
            self._group(stream)[...] = jnp.int32(0)
            self._set_need(stream, jnp.int32(1), jnp.int32(0))
        self._live()[...] = jnp.int32(GATHER_STREAMS)

    def _take(self, stream):
        """Receive the stream's pages of its step and group (waiting for any not yet arrived), forward them unless
        the step is the last, and move to its next group, or step."""
        downstream = self.streams[stream][4]
        step, group = self._step(stream)[...], self._group(stream)[...]
        owner = self._owner(stream, step)

        for static in range(self.groups):
            @pl.when(group == static)
            def take_group(static=static):
                runs = self._runs(static, owner, stream)
                for run, taken in runs:
                    @pl.when(taken)
                    def receive(run=run):
                        self._remote(run, run, stream, static, step, self.rank).wait_recv()

                @pl.when(step < self.ranks - 1)
                def forward():
                    for run, taken in runs:
                        @pl.when(taken)
                        def send(run=run):
                            self._remote(run, run, stream, static, step + 1, downstream).start()

        wrap = group == self.groups - 1
        step, group = jnp.where(wrap, step + 1, step), jnp.where(wrap, 0, group + 1)
        self._step(stream)[...], self._group(stream)[...] = step, group
        self._set_need(stream, step, group)

        @pl.when(step == self.ranks)
        def finished():
            self._live()[...] = self._live()[...] - 1

    def _arrived(self, stream):
        step, group = jnp.minimum(self._step(stream)[...], self.ranks - 1), self._group(stream)[...]
        return pl.semaphore_read(self.recv_sems.at[group, stream, step]) >= self._need(stream)[...]

    def poll(self):
        """Take every stream's step whose pages have all arrived: one semaphore read a stream, and none once every
        stream is done."""
        @pl.when(self._live()[...] > 0)
        def check():
            arrived = [self._arrived(stream) for stream in range(GATHER_STREAMS)]

            @pl.when(functools.reduce(jnp.logical_or, arrived))
            def take():
                for stream in range(GATHER_STREAMS):
                    pl.when(self._arrived(stream))(functools.partial(self._take, stream))

    def finish(self):
        """Take the steps left in ring order, wait for every send and local copy, and hand off to the neighbours."""
        @pl.loop(0, (self.ranks - 1) * self.groups)
        def remaining(item):
            for stream in range(GATHER_STREAMS):
                at = (self._step(stream)[...] - 1) * self.groups + self._group(stream)[...]
                pl.when(at == item)(functools.partial(self._take, stream))

        # Every page this rank sent: its own (step 0) and owners 1..ranks-2 steps upstream. A send semaphore counts
        # bytes, so a share's runs wait for its own pages too.
        @pl.loop(0, self.ranks - 1)
        def drain(step):
            for stream, _, _, _, downstream in self.streams:
                owner = self._owner(stream, step)
                for group in range(self.groups):
                    for run, taken in self._runs(group, owner, stream):
                        @pl.when(taken)
                        def sent(run=run, stream=stream, group=group, downstream=downstream):
                            self._remote(run, run, stream, group, step + 1, downstream).wait_send()

        for group in range(self.groups):
            @pl.loop(0, self.counts[group, self.rank])
            def finish_local(q, group=group):
                self._local(group, q).wait()

        for _, _, _, _, peer in self.streams:
            pl.semaphore_signal(self.done, 1, device_id=(peer, ), device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(self.done, GATHER_STREAMS)
