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
"""GLM Loop hand-off on one PP4 column of a single TPU host."""

import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
import torch.distributed as dist
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed.pp_buffered import _MAX_RECEIVES, IciLink
from vllm_torchtpu.distributed.pp_slices import in_slice_pipeline_group
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

_ROUTE = (0, 1, 2, 1, 2, 3)
_FIELDS = ((), ("boundary_topk",), (), ("cycle_input", "beta"), ())
# Outbound sender lane per hop. Stage 1 shares one FIFO lane across hops 1 and
# 3 because both target Stage 2 over the same ICI link, so isend order matches
# Stage 2's strict irecv order without cross-thread reordering. Stage 2 uses
# separate lanes for Stage 1 (hop 2) and Stage 3 (hop 4) since peers differ.
_HOP_LANE = {0: 0, 1: 1, 3: 1, 2: 2, 4: 4, -1: -1}
_STAGE_LANES = ((0,), (1,), (2, 4), (-1,))
_LANE_CAPACITY_MULT = {0: 1, 1: 2, 2: 1, 4: 1, -1: 1}
_ENTRY_HOP = (0, 0, 1, 4)
_DEFER_TAG_BASE = 1 << 20
_DEFER_TAG_SPAN = 1 << 16


class GlmLoopHandoff:
    """Point-to-point hand-off for folded PP4 GLM Loop stages.

    At depth 1, middle stages run both visits of a microbatch synchronously via
    ``start_forward`` / ``exchange`` / ``end_forward``.

    At depth 2, middle stages can decouple Phase 0 (Cycle 0) and Phase 1
    (Cycle 1) via ``start_phase0`` / ``finish_phase0`` / ``start_phase1`` /
    ``finish_phase1`` to ping-pong two in-flight microbatches across PP1 and PP2.
    Stage 1 serializes hops 1 and 3 onto one FIFO sender lane (matching Stage
    2's strict receive order on the shared PP1->PP2 ICI link), while Stage 2
    keeps independent lanes for PP1 (hop 2) and PP3 (hop 4). Stage 1 also
    propagates its per-step defer decision to Stage 2 over the PP CPU group so
    both middle stages always execute identical Phase 0/1 schedules. All posted
    ``irecv`` tensors across a stage are strictly bounded by ``_MAX_RECEIVES``
    (7), releasing credits as soon as the consuming forward's device fence
    completes (before the outbound ``isend`` waits on its peer).
    """

    def __init__(
        self,
        device: torch.device,
        max_rows: int,
        width: int,
        topk: int,
        dtype: torch.dtype,
        depth: int = 1,
    ):
        if depth not in (1, 2):
            raise ValueError("GLM Loop hand-off depth must be 1 or 2")
        column = in_slice_pipeline_group()
        self.stage = int(column.rank_in_group)
        self.depth = depth
        self.max_rows = max_rows
        if len(column.ranks) != 4:
            raise ValueError("GLM Loop needs a four-stage column on one host")
        hidden = ((width,), dtype)
        sizes = {
            "boundary_topk": ((topk,), torch.int32),
            "cycle_input": hidden,
            "beta": ((), dtype),
        }
        self.links: dict[int, IciLink] = {}
        for hop, fields in enumerate(_FIELDS):
            src, dst = _ROUTE[hop : hop + 2]
            if self.stage in (src, dst):
                peer = dst if self.stage == src else src
                specs = (hidden, *(sizes[k] for k in fields))
                self.links[hop] = IciLink(int(column.ranks[peer]), specs, device)
        self.rows = 0
        self.generation = 0
        self.exchanged = False
        # Warmup and stage zero run directly, without announcing a step.
        self._plan: deque[int] | None = None
        # Pre-posted entry receive: (generation, rows, packet).
        self._posted: tuple[int, int, tuple[torch.Tensor, ...]] | None = None
        self._cpu_group = getattr(column, "cpu_group", None)
        self._pp1_rank = int(column.ranks[1])
        self._pp2_rank = int(column.ranks[2])
        self._defer_seq = 0
        self._pending_defer_sends: deque[tuple[Any, torch.Tensor]] = deque()
        self._senders: dict[int, ThreadPoolExecutor] = (
            {
                lane: ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=f"glm-loop-s{self.stage}-l{lane}",
                )
                for lane in _STAGE_LANES[self.stage]
            }
            if depth == 2
            else {}
        )
        self._pending_sends: dict[int, deque[Future[None]]] = {
            lane: deque() for lane in self._senders
        }
        self._recv_cv = threading.Condition()
        self._outstanding_recvs = 0
        self._max_observed_recvs = 0
        self._error: BaseException | None = None
        # Legacy coupled path receive-credit tracking.
        self._active_recv_count = 0
        # Decoupled phase0 / phase1 receive-credit tracking keyed by generation.
        self._phase0_recv_counts: dict[int, int] = {}
        self._phase1_recv_counts: dict[int, int] = {}
        # Cached zero residuals per padded row count (matching PPBuffered).
        self._zero_residuals: dict[int, torch.Tensor] = {}
        self._closed = False

    def _record_error(self, exc: BaseException) -> None:
        with self._recv_cv:
            if self._error is None:
                self._error = exc
            self._recv_cv.notify_all()

    def _raise_error_locked(self) -> None:
        if self._error is not None:
            raise self._error

    def _raise_error(self) -> None:
        with self._recv_cv:
            self._raise_error_locked()

    def _reserve_recvs(self, count: int) -> None:
        if count <= 0:
            return
        with self._recv_cv:
            while (
                self._outstanding_recvs + count > _MAX_RECEIVES and self._error is None
            ):
                self._recv_cv.wait()
            self._raise_error_locked()
            self._outstanding_recvs += count
            if self._outstanding_recvs > self._max_observed_recvs:
                self._max_observed_recvs = self._outstanding_recvs

    def _try_reserve_recvs(self, count: int) -> bool:
        if count <= 0:
            return True
        with self._recv_cv:
            self._raise_error_locked()
            if self._outstanding_recvs + count > _MAX_RECEIVES:
                return False
            self._outstanding_recvs += count
            if self._outstanding_recvs > self._max_observed_recvs:
                self._max_observed_recvs = self._outstanding_recvs
            return True

    def _release_recvs(self, count: int) -> None:
        if count <= 0:
            return
        with self._recv_cv:
            self._outstanding_recvs -= count
            assert self._outstanding_recvs >= 0, (
                f"GLM Loop stage {self.stage} receive credit underflow"
            )
            self._recv_cv.notify_all()

    def _reap_done_sends(self, lane: int) -> None:
        queue = self._pending_sends.get(lane)
        if not queue:
            return
        while queue and queue[0].done():
            queue.popleft().result()

    def _reap_done_defer_sends(self) -> None:
        while self._pending_defer_sends:
            work, _ = self._pending_defer_sends[0]
            if work is not None and not work.is_completed():
                break
            self._pending_defer_sends.popleft()

    def _next_defer_tag(self) -> int:
        self._defer_seq += 1
        return _DEFER_TAG_BASE + (self._defer_seq % _DEFER_TAG_SPAN)

    def send_defer_decision(self, defer: bool) -> None:
        """Propagate Stage 1's per-step ping-pong defer decision to Stage 2."""
        if self._closed or self.stage != 1:
            raise RuntimeError("Only GLM Loop stage 1 sends defer decisions")
        if self._cpu_group is None:
            raise RuntimeError("GLM Loop defer coordination requires a PP cpu_group")
        self._reap_done_defer_sends()
        while len(self._pending_defer_sends) >= 8:
            work, _ = self._pending_defer_sends.popleft()
            if work is not None:
                work.wait()
        buf = torch.tensor([1 if defer else 0], dtype=torch.int32, device="cpu")
        work = dist.isend(
            buf,
            dst=self._pp2_rank,
            group=self._cpu_group,
            tag=self._next_defer_tag(),
        )
        self._pending_defer_sends.append((work, buf))

    def recv_defer_decision(self) -> bool:
        """Receive Stage 1's authoritative per-step ping-pong defer decision."""
        if self._closed or self.stage != 2:
            raise RuntimeError("Only GLM Loop stage 2 receives defer decisions")
        if self._cpu_group is None:
            raise RuntimeError("GLM Loop defer coordination requires a PP cpu_group")
        buf = torch.empty((1,), dtype=torch.int32, device="cpu")
        dist.recv(
            buf,
            src=self._pp1_rank,
            group=self._cpu_group,
            tag=self._next_defer_tag(),
        )
        return bool(int(buf[0].item()))

    def post_next(self) -> None:
        """Pre-post the next planned entry receive in strict FIFO order."""
        self._post_next()

    def drain(self) -> None:
        """Wait for all queued device fences and sends, surfacing any errors."""
        first_error: BaseException | None = None
        for queue in self._pending_sends.values():
            while queue:
                try:
                    queue.popleft().result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        while self._pending_defer_sends:
            work, _ = self._pending_defer_sends.popleft()
            if work is not None:
                try:
                    work.wait()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error
        self._raise_error()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.drain()
            if (
                self.rows
                or self._plan
                or self._phase0_recv_counts
                or self._phase1_recv_counts
            ):
                raise RuntimeError("GLM Loop closed with an unfinished step")
        finally:
            self._zero_residuals.clear()
            for sender in self._senders.values():
                sender.shutdown()
            for link in self.links.values():
                link.close()

    def begin_step(self, rows: list[int]) -> None:
        if (
            self._closed
            or self.rows
            or self._plan
            or any(not 0 < n <= self.max_rows for n in rows)
        ):
            raise RuntimeError("Invalid GLM Loop step or unfinished chunk")
        for lane in self._pending_sends:
            self._reap_done_sends(lane)
        self._reap_done_defer_sends()
        self._raise_error()
        self._plan = deque(rows)
        self._post_next()

    def _post_next(self) -> None:
        if not self._senders or self.stage == 0 or not self._plan:
            return
        if self._posted is not None:
            return
        hop = _ENTRY_HOP[self.stage]
        count = len(self.links[hop].specs)
        if not self._try_reserve_recvs(count):
            return
        next_gen = self.generation + 1
        next_rows = self._plan[0]
        try:
            packet = self.links[hop].receive(
                self._tag(hop, generation=next_gen), next_rows
            )
        except BaseException:
            self._release_recvs(count)
            raise
        self._posted = (next_gen, next_rows, packet)

    def _tag(self, hop: int, *, generation: int | None = None, ahead: int = 0) -> int:
        # IciLink multiplies the transfer by the number of tensors. Reserve
        # six tags per hop (LCM of 1, 2, 3) so both 1 -> 2 packets are unique.
        stride = 6 // len(self.links[hop].specs)
        gen = ((self.generation + ahead) if generation is None else generation) % (
            1 << 24
        )
        return (gen * len(_FIELDS) + hop) * stride

    def _queue_tail(
        self,
        hop: int,
        link: IciLink | None,
        tag: int,
        packet: tuple[torch.Tensor, ...],
        *,
        release_recvs: int,
    ) -> None:
        # Flush the graph on the runner thread. Capture the tag and packet
        # before the runner advances to another generation.
        lane = _HOP_LANE[hop]
        sender = self._senders[lane]
        queue = self._pending_sends[lane]
        cap = self.depth * _LANE_CAPACITY_MULT[lane]
        self._reap_done_sends(lane)
        while len(queue) >= cap:
            queue.popleft().result()
        self._raise_error()
        synchronize_tensors(list(packet), wait=False)
        fence = torch.tpu.Event()
        fence.record()

        def finish() -> None:
            try:
                fence.synchronize()
            except BaseException as exc:
                self._record_error(exc)
                raise
            # Release ICI receive flags as soon as the consuming forward's
            # device work finishes, before blocking on the peer's irecv.
            self._release_recvs(release_recvs)
            if link is not None:
                try:
                    link.send(tag, packet)
                except BaseException as exc:
                    self._record_error(exc)
                    raise

        queue.append(sender.submit(finish))

    def _prepare_packet(
        self, hop: int, rows: int, tensors: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        summed = tensors["hidden_states"] + tensors["residual"]
        # TPU can tile a compiled [rows, 1] gate in the opposite order
        # from an irecv allocation. Materialize a vector on both ends.
        packet = (
            summed,
            *(
                fresh_buffer(tensors[k].squeeze(1)) if k == "beta" else tensors[k]
                for k in _FIELDS[hop]
            ),
        )
        link = self.links[hop]
        for x, (shape, dtype) in zip(packet, link.specs, strict=True):
            if x.shape != (rows, *shape) or x.dtype != dtype:
                raise ValueError(f"GLM Loop hop {hop}: unexpected {x.shape} {x.dtype}")
        return packet

    def _send(
        self,
        hop: int,
        tensors: dict[str, torch.Tensor],
        *,
        rows: int,
        generation: int,
        async_send: bool,
        release_recvs: int,
    ) -> None:
        packet = self._prepare_packet(hop, rows, tensors)
        link = self.links[hop]
        tag = self._tag(hop, generation=generation)
        if async_send and _HOP_LANE[hop] in self._senders:
            self._queue_tail(hop, link, tag, packet, release_recvs=release_recvs)
        else:
            synchronize_tensors(list(packet))
            self._release_recvs(release_recvs)
            link.send(tag, packet)

    def _receive(
        self, hop: int, *, generation: int, rows: int, use_posted: bool = False
    ) -> tuple[dict[str, torch.Tensor], int]:
        count = len(self.links[hop].specs)
        packet: tuple[torch.Tensor, ...] | None = None
        if use_posted and self._posted is not None:
            posted_gen, posted_rows, posted_packet = self._posted
            if posted_gen == generation and posted_rows == rows:
                packet = posted_packet
                self._posted = None
            else:
                raise RuntimeError(
                    "GLM Loop pre-posted receive "
                    f"(gen={posted_gen}, rows={posted_rows}) "
                    f"differs from expected (gen={generation}, rows={rows})"
                )
        if packet is None:
            self._reserve_recvs(count)
            try:
                packet = self.links[hop].receive(
                    self._tag(hop, generation=generation), rows
                )
            except BaseException:
                self._release_recvs(count)
                raise
        value, *extras = packet
        zero = self._zero_residuals.get(rows)
        if zero is None or zero.dtype != value.dtype or zero.device != value.device:
            zero = torch.zeros_like(value)
            self._zero_residuals[rows] = zero
        inputs = {
            "hidden_states": value,
            "residual": zero,
            **dict(zip(_FIELDS[hop], extras, strict=True)),
        }
        return inputs, count

    def _consume_plan_rows(self, rows: int) -> None:
        if self._plan is not None:
            if not self._plan or self._plan[0] != rows:
                raise RuntimeError(f"GLM Loop forward of {rows} rows differs from plan")
            self._plan.popleft()

    def start_phase0(self, rows: int) -> tuple[int, IntermediateTensors]:
        """Begin decoupled Phase 0 (Cycle 0) on a middle stage (PP1 or PP2)."""
        if (
            self._closed
            or self.stage not in (1, 2)
            or self.rows
            or not 0 < rows <= self.max_rows
        ):
            raise RuntimeError("Invalid GLM Loop phase 0 start")
        self._consume_plan_rows(rows)
        for lane in self._pending_sends:
            self._reap_done_sends(lane)
        self._reap_done_defer_sends()
        self._raise_error()
        self.generation += 1
        gen = self.generation
        hop = _ENTRY_HOP[self.stage]
        inputs, recv_count = self._receive(
            hop, generation=gen, rows=rows, use_posted=True
        )
        if self.stage == 2:
            inputs["topk_indices"] = inputs.pop("boundary_topk")
        self._phase0_recv_counts[gen] = recv_count
        return gen, IntermediateTensors(inputs)

    def finish_phase0(
        self, generation: int, rows: int, tensors: dict[str, torch.Tensor]
    ) -> None:
        """Send decoupled Phase 0 output (hop 1 on PP1, hop 2 on PP2)."""
        if self._closed or generation not in self._phase0_recv_counts:
            raise RuntimeError("Unexpected GLM Loop phase 0 completion")
        recv_count = self._phase0_recv_counts.pop(generation)
        self._send(
            self.stage,
            tensors,
            rows=rows,
            generation=generation,
            async_send=self.depth == 2,
            release_recvs=recv_count,
        )

    def start_phase1(
        self,
        generation: int,
        rows: int,
        *,
        cycle_input: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> IntermediateTensors:
        """Begin decoupled Phase 1 (Cycle 1) for a previously suspended microbatch."""
        if (
            self._closed
            or self.stage not in (1, 2)
            or generation in self._phase1_recv_counts
            or not 0 < rows <= self.max_rows
        ):
            raise RuntimeError("Invalid GLM Loop phase 1 start")
        for lane in self._pending_sends:
            self._reap_done_sends(lane)
        self._reap_done_defer_sends()
        self._raise_error()
        inputs, recv_count = self._receive(
            self.stage + 1, generation=generation, rows=rows, use_posted=False
        )
        if self.stage == 1:
            assert cycle_input is not None and beta is not None
            inputs.update(cycle_input=cycle_input, beta=beta)
        self._phase1_recv_counts[generation] = recv_count
        return IntermediateTensors(inputs)

    def finish_phase1(
        self, generation: int, rows: int, tensors: dict[str, torch.Tensor]
    ) -> None:
        """Send decoupled Phase 1 output (hop 3 on PP1, hop 4 on PP2)."""
        if self._closed or generation not in self._phase1_recv_counts:
            raise RuntimeError("Unexpected GLM Loop phase 1 completion")
        recv_count = self._phase1_recv_counts.pop(generation)
        self._send(
            self.stage + 2,
            tensors,
            rows=rows,
            generation=generation,
            async_send=self.depth == 2,
            release_recvs=recv_count,
        )

    def start_forward(self, rows: int) -> IntermediateTensors | None:
        if self._closed or self.rows or not 0 < rows <= self.max_rows:
            raise RuntimeError("Invalid GLM Loop forward or unfinished chunk")
        self._consume_plan_rows(rows)
        if self.stage in (1, 2):
            # Legacy coupled path overwrites the single working Top-K buffer.
            self.drain()
        else:
            for hop in self._pending_sends:
                self._reap_done_sends(hop)
            self._raise_error()
        self.rows = rows
        self.generation += 1
        self.exchanged = False
        if self.stage == 0:
            self._active_recv_count = 0
            return None
        inputs, recv_count = self._receive(
            _ENTRY_HOP[self.stage],
            generation=self.generation,
            rows=rows,
            use_posted=True,
        )
        self._active_recv_count = recv_count
        if self.stage == 2:
            inputs["topk_indices"] = inputs.pop("boundary_topk")
        return IntermediateTensors(inputs)

    def exchange(self, first: IntermediateTensors) -> IntermediateTensors:
        """Deliver the first cycle's result and open the return visit."""
        if self._closed or self.stage not in (1, 2) or not self.rows or self.exchanged:
            raise RuntimeError("Unexpected GLM Loop cycle transition")
        self._send(
            self.stage,
            first.tensors,
            rows=self.rows,
            generation=self.generation,
            async_send=False,
            release_recvs=self._active_recv_count,
        )
        self._active_recv_count = 0
        inputs, recv_count = self._receive(
            self.stage + 1, generation=self.generation, rows=self.rows, use_posted=False
        )
        self._active_recv_count = recv_count
        if self.stage == 1:
            inputs.update(cycle_input=first["cycle_input"], beta=first["beta"])
        self.exchanged = True
        return IntermediateTensors(inputs)

    def end_forward(
        self,
        tensors: dict[str, torch.Tensor] | None,
        rows: int,
        *,
        output: torch.Tensor | None = None,
    ) -> None:
        if (
            self._closed
            or not self.rows
            or self.rows != rows
            or self.exchanged != (self.stage in (1, 2))
        ):
            raise RuntimeError("Incomplete GLM Loop chunk")
        recv_count = self._active_recv_count
        self._active_recv_count = 0
        if self.stage != 3:
            assert tensors is not None
            hop = (0, 3, 4)[self.stage]
            self._send(
                hop,
                tensors,
                rows=rows,
                generation=self.generation,
                async_send=self.depth == 2,
                release_recvs=recv_count,
            )
        elif self.depth == 2:
            if output is None or output.shape[0] != rows:
                raise RuntimeError(
                    "GLM Loop needs the final output for its receive fence"
                )
            self._queue_tail(-1, None, 0, (output,), release_recvs=recv_count)
        else:
            self._release_recvs(recv_count)
        self.rows = 0
        self._post_next()
