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
"""Runs the engine core's in-wait hooks while it spins for a step's output.

vLLM's engine core waits for a step's model output in
``EngineCore._wait_for_output``: it spins in ``MessageQueue.spin_until_readable``
(``sched_yield`` between checks of the reply's ready flag) for up to a second
before it blocks in ``dequeue``. Only the blocking read reaches
``SpinCondition.wait``, so a decode step, which ends well within the spin, never
calls it.

VLLM_TPU_ADMIT_OFF, VLLM_TPU_DEFER_FIN, VLLM_TPU_PREPROC_IN_WAIT and
VLLM_TPU_GC_AT_WAITS move engine-core work into that wait by wrapping
``SpinCondition.wait`` and ``SpinCondition.record_read``. Once any of them has
wrapped ``SpinCondition.wait``, this patch makes the spin yield through the reply
queue's ``SpinCondition.wait`` instead of ``sched_yield``. While the reader is
busy, ``SpinCondition.wait`` yields the same way; the wrappers run their work on
every iteration, as they do in a blocking read. Inert when nothing wraps
``SpinCondition.wait``.
"""

from __future__ import annotations

import hashlib
import inspect
import time
from collections.abc import Callable, Sized
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_spin_wait_patch"

# sha256 of vLLM v0.34.0's normalized MessageQueue.spin_until_readable source,
# whose local-reader loop the replacement mirrors. A mismatch refuses install.
SOURCE_SHA256 = "ddf8a7eb1c50d07f1edfd5a2c519b3f68dda4606e8e1459af5dc1987d4504c0b"

# Socket wait per iteration once the reader has gone idle (no read for the
# SpinCondition's busy-loop period); matches vLLM's REMOTE_POLL_WAIT_MS.
IDLE_WAIT_MS = 1


def source_sha256(fn: Any) -> str:
    src = inspect.getsource(fn)
    norm = "\n".join(line.rstrip() for line in src.splitlines() if line.strip())
    return hashlib.sha256(norm.encode()).hexdigest()


def make_spin_until_readable(
    orig: Callable[..., None], memory_fence: Callable[[], None]
) -> Callable[..., None]:
    def spin_until_readable(self: Any, pending: Sized, deadline: float) -> None:
        if self._is_remote_reader:
            return orig(self, pending, deadline)
        cond = self._spin_condition
        read_flag_idx = self.local_reader_rank + 1
        monotonic = time.monotonic
        with self.buffer.get_metadata(self.current_idx) as metadata_buffer:
            while not pending and monotonic() < deadline:
                memory_fence()
                if metadata_buffer[0] and not metadata_buffer[read_flag_idx]:
                    return None
                cond.wait(timeout_ms=IDLE_WAIT_MS)
        return None

    setattr(spin_until_readable, _PATCH_FLAG, True)
    spin_until_readable.__dict__["__wrapped__"] = orig
    return spin_until_readable


def patch_spin_until_readable() -> None:
    """Install the spin replacement; a no-op unless SpinCondition.wait is wrapped."""
    from vllm.distributed.device_communicators import shm_broadcast

    queue_cls = shm_broadcast.MessageQueue
    orig = queue_cls.spin_until_readable
    if getattr(orig, _PATCH_FLAG, False):
        return
    if getattr(shm_broadcast.SpinCondition.wait, "__wrapped__", None) is None:
        return
    if source_sha256(orig) != SOURCE_SHA256:
        logger.warning(
            "In-wait hooks refused for the step-output spin: vLLM's "
            "MessageQueue.spin_until_readable changed; they run only in "
            "blocking reads"
        )
        return
    queue_cls.spin_until_readable = make_spin_until_readable(  # type: ignore[method-assign]
        orig, shm_broadcast.memory_fence
    )
    logger.info(
        "In-wait hooks run while the engine core spins for a step's output "
        "(SpinCondition.wait in MessageQueue.spin_until_readable)"
    )
