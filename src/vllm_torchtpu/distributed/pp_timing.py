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
"""Per-stage forward timing of a pipeline-parallel engine.

Each stage numbers its forwards alike (every stage runs the same sequence
of forwards), records when the host submitted forward ``m`` and, from a
device fence recorded after it, when the device finished it. A helper
thread waits on the fences and logs the records in batches::

    PPTIMING stage=<r> t0=<monotonic s> recs=<m>:<submit ms>:<done ms>:<rows>;...

with times relative to ``t0``. The stages of one engine share a host, so
their monotonic clocks agree: offline, forward ``m`` on stage ``r`` started
on the device no earlier than its submit, the stage's previous forward and
stage ``r - 1``'s forward ``m``, which gives each stage's busy time and the
pipeline's bubbles (``mm31pd ws1/pptiming.py``).

Only built for a pipeline (``pipeline_parallel_size > 1``); the cost is one
event per forward and a log line every ``interval_s``.

The same helper also logs a host-vs-device split of each step (logging only)::

    PPSPLIT stage=<r> t0=<monotonic s> recs=<m>:<label>:<host ms>:<dev ms>:<dur ms>;...

``mark(label)`` records a device fence at a point of the step (``dev ms`` is
when the device finished everything enqueued before it), and
``host_span(label)`` times a host call (``dur ms``, e.g. a blocking
synchronize). ``m`` is the stage's forward count when the record was taken.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The engine's timing helper, once built (one pipeline stage per process).
_ACTIVE: PPForwardTiming | None = None


def mark(label: str) -> None:
    """Records a device fence at this point of the step (no-op off a pipeline)."""
    if _ACTIVE is not None:
        _ACTIVE.mark(label)


def span_now(label: str) -> None:
    """Records a zero-length host event (no-op off a pipeline)."""
    if _ACTIVE is not None:
        now = time.monotonic()
        _ACTIVE.span(label, now, now)


@contextmanager
def host_span(label: str) -> Iterator[None]:
    """Times a host call of the step (no-op off a pipeline)."""
    timing = _ACTIVE
    if timing is None:
        yield
        return
    start = time.monotonic()
    try:
        yield
    finally:
        timing.span(label, start, time.monotonic())


class PPForwardTiming:
    def __init__(self, stage: int, interval_s: float = 30.0) -> None:
        self.stage = int(stage)
        self.interval_s = float(interval_s)
        self.forwards = 0
        self._submit: float | None = None
        self._queue: deque[tuple[int, float, Any, int]] = deque()
        self._done: list[tuple[int, float, float, int]] = []
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None
        self._last_flush = time.monotonic()
        # Split records: (forward, label, host t, fence or None, duration s).
        self._split: list[tuple[int, str, float, float, float]] = []
        global _ACTIVE
        _ACTIVE = self

    def _ensure_thread(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._loop, name="pp-timing", daemon=True
            )
            self._thread.start()

    def mark(self, label: str) -> None:
        from vllm_torchtpu.distributed.pp_wave import _fence

        try:
            fence = _fence()
        except Exception:  # timing must never fail the engine
            return
        self._ensure_thread()
        with self._cv:
            self._queue.append((-1, time.monotonic(), fence, (label, self.forwards)))
            self._cv.notify_all()

    def span(self, label: str, start: float, end: float) -> None:
        with self._cv:
            self._queue.append((-1, start, None, (label, self.forwards, end - start)))
            self._cv.notify_all()

    def start(self) -> None:
        """Called right before a forward is submitted."""
        self._submit = time.monotonic()

    def end(self, rows: int) -> None:
        """Called once the forward (and its hand-off) is submitted."""
        from vllm_torchtpu.distributed.pp_wave import _fence

        submit = self._submit if self._submit is not None else time.monotonic()
        self._submit = None
        fence = _fence()
        self._ensure_thread()
        with self._cv:
            self._queue.append((self.forwards, submit, fence, int(rows)))
            self._cv.notify_all()
        self.forwards += 1

    def _loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._queue), timeout=self.interval_s)
                item = self._queue.popleft() if self._queue else None
            if item is not None and item[0] < 0:
                _, host_t, fence, what = item
                if fence is None:
                    label, fwd, dur = what
                    self._split.append((fwd, label, host_t, 0.0, dur))
                else:
                    try:
                        fence.synchronize()
                    except Exception:
                        logger.exception("PPSPLIT stage=%d: fence failed", self.stage)
                        return
                    label, fwd = what
                    self._split.append((fwd, label, host_t, time.monotonic(), 0.0))
            elif item is not None:
                index, submit, fence, rows = item
                try:
                    fence.synchronize()
                except Exception:  # timing must never fail the engine
                    logger.exception("PPTIMING stage=%d: fence failed", self.stage)
                    return
                self._done.append((index, submit, time.monotonic(), rows))
            now = time.monotonic()
            if (
                self._done or self._split
            ) and now - self._last_flush >= self.interval_s:
                self._flush(now)

    def _log_dma_pacing(self) -> None:
        """PPSPLIT runs only: the raw DMA pacer's limits and in-flight / peak
        counters, to tell whether Stage-3 copies go through it."""
        if getattr(self, "_pacing_off", False):
            return
        try:
            from tpu_sync.api.torch import raw_transfer

            stats = raw_transfer.get_dma_pacing()
        except Exception:
            self._pacing_off = True
            return
        logger.info(
            "PPSPLIT dma_pacing stage=%d %s",
            self.stage,
            " ".join(f"{k}={v}" for k, v in sorted(stats.items())),
        )

    def _flush(self, now: float) -> None:
        if self._split:
            s0 = self._split[0][2]
            srecs = ";".join(
                f"{m}:{label}:{(h - s0) * 1e3:.1f}:"
                f"{(d - s0) * 1e3 if d else 0.0:.1f}:{dur * 1e3:.1f}"
                for m, label, h, d, dur in self._split
            )
            logger.info("PPSPLIT stage=%d t0=%.6f recs=%s", self.stage, s0, srecs)
            self._split = []
            self._log_dma_pacing()
        self._last_flush = now
        if not self._done:
            return
        t0 = self._done[0][1]
        recs = ";".join(
            f"{i}:{(s - t0) * 1e3:.1f}:{(d - t0) * 1e3:.1f}:{r}"
            for i, s, d, r in self._done
        )
        logger.info("PPTIMING stage=%d t0=%.6f recs=%s", self.stage, t0, recs)
        self._done = []
        self._last_flush = now
