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
"""Event-gated, parked Stage-3 send registration on a pipeline producer.

Gated by ``VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION`` (default off).

By default a pipeline producer's ``process_send_load`` runs, in the step after
a request finishes, ``synchronize_tensors(kv, wait=True)`` and then registers
the step's sends with the Raiden controller. The sync materializes deferred KV
writes (including the drafter's) and blocks the host until the device finishes
every program enqueued so far, leaving the device idle while the host then
registers and prepares the next forward.

With the flag on, three things change:

1. The sync enqueues the same materialization without waiting
   (``synchronize_tensors(kv, wait=False)``: graph traversal, compile, and
   enqueue still happen on the host; only the wait for the device is dropped),
   and a ``torch.tpu.Event`` is recorded behind it. The event covers every
   program enqueued before it, which includes every KV write of the finished
   requests (they are not scheduled again, and their pages stay allocated
   until the send finishes via vLLM's delay-free blocks).
2. The step's registration (its ``reqs_to_send`` and ``reqs_to_release``) is
   parked with that event instead of running immediately.
3. The next ``process_send_load`` call on the worker (made by every
   ``execute_model``, forward or ``kv_connector_no_forward``) first registers
   every parked step in FIFO order. It calls ``synchronize()`` on the step's
   event before registration: when ``query()`` already reported completion
   this returns immediately (and surfaces any deferred device error);
   otherwise the host waits there for work enqueued before the previous step's
   forward. A finish the scheduler announced while the step was parked
   (``finished_req_ids``) is applied right after its registration, matching how
   ``get_finished`` applies it to a registration made ahead of the finish.

Raiden cannot read a source before its registration, and a registration runs
only after its event has completed: the same invariant as the blocking sync.
Only the moment the host observes completion moves, by at most one
``execute_model`` call.

Host-side only: no traced program reads the flag, so it is excluded from the
compile cache key (``tpu_compiler._TPU_COMPILE_ENV_IGNORED``).
"""

from __future__ import annotations

import collections
import dataclasses
import time
from collections.abc import Callable, Iterable
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION"

# Engagement markers: one line at a worker's first park, then a counter line
# at its first drain and every REPORT_EVERY drains after it.
REPORT_EVERY = 64


def enabled() -> bool:
    return bool(envs.VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION)


@dataclasses.dataclass
class ParkedStep:
    """One step's parked registration and the event that gates it."""

    metadata: Any
    event: Any
    req_ids: frozenset[str]
    parked_at: float


class Stage3SendParking:
    """FIFO of parked send registrations on one producer worker."""

    def __init__(self, transfer_rank: int) -> None:
        self.transfer_rank = int(transfer_rank)
        self._parked: collections.deque[ParkedStep] = collections.deque()
        self._finished: set[str] = set()
        self.counts = {
            "parks": 0,
            "sends": 0,
            "drains": 0,
            "ready": 0,
            "waited": 0,
            "finishes": 0,
        }
        self.max_parked_s = 0.0

    def __len__(self) -> int:
        return len(self._parked)

    def parked_req_ids(self) -> set[str]:
        out: set[str] = set()
        for step in self._parked:
            out |= step.req_ids
        return out

    def park(self, metadata: Any, event: Any) -> None:
        """Park one step's registration behind ``event`` (recorded after the
        step's KV materialization was enqueued)."""
        req_ids = frozenset(str(r) for r in metadata.reqs_to_send)
        self._parked.append(ParkedStep(metadata, event, req_ids, time.monotonic()))
        self.counts["parks"] += 1
        self.counts["sends"] += len(req_ids)
        if self.counts["parks"] == 1:
            logger.info(
                "Stage-3 send park ENGAGED: transfer rank %d, sends %d (%s)",
                self.transfer_rank,
                len(req_ids),
                ENV,
            )

    def note_finished(self, finished_req_ids: Iterable[str]) -> None:
        """Remember the scheduler's finish of a request whose registration is
        still parked, to apply it once the registration has run."""
        if not self._parked:
            return
        parked = self.parked_req_ids()
        for req_id in finished_req_ids:
            if str(req_id) in parked:
                self._finished.add(str(req_id))

    def drain(
        self,
        register: Callable[[Any], None],
        arm_finished: Callable[[str], None],
    ) -> int:
        """Register every parked step, oldest first, each only after its event
        has completed (waiting on it if ``query()`` says it has not)."""
        drained = 0
        while self._parked:
            step = self._parked[0]
            ready = bool(step.event.query())
            # Returns immediately when ready; otherwise waits on the event.
            step.event.synchronize()
            self._parked.popleft()
            register(step.metadata)
            for req_id in sorted(step.req_ids & self._finished):
                arm_finished(req_id)
                self._finished.discard(req_id)
                self.counts["finishes"] += 1
            self.counts["ready" if ready else "waited"] += 1
            self.max_parked_s = max(
                self.max_parked_s, time.monotonic() - step.parked_at
            )
            drained += 1
        if drained:
            self.counts["drains"] += 1
            n = self.counts["drains"]
            if n == 1 or n % REPORT_EVERY == 0:
                c = self.counts
                logger.info(
                    "Stage-3 send park: transfer rank %d, parks %d, sends %d, "
                    "drained ready %d, waited %d, finishes %d, max parked %.1f ms",
                    self.transfer_rank,
                    c["parks"],
                    c["sends"],
                    c["ready"],
                    c["waited"],
                    c["finishes"],
                    self.max_parked_s * 1e3,
                )
        return drained
