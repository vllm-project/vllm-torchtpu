# SPDX-License-Identifier: Apache-2.0
"""Per-forward timeline of a ring pipeline stage (VLLM_TPU_PP_TIMELINE=N:W).

Every worker of a ``TPU_PP_HANDOFF=ring`` pipeline logs, for W consecutive
forwards out of every N (by ring transfer number), one ``PPTL`` line with the
moments that decide when the forward could start and when it ended:

- ``recv``: the worker began the scheduler step that holds the forward
  (``PPRing.begin_step``);
- ``post``: the posting thread posted the forward's receives (stages after
  the first);
- ``fwd0`` / ``disp``: the main thread entered the model forward call and
  reached ``end_forward`` after it, so the forward's program was submitted
  between the two;
- ``free``: an event recorded where the runner records its input-staging
  fence completed, i.e. the device finished everything submitted before the
  forward (the previous forward, its sampler and drafter on the last stage,
  this step's uploads);
- ``end``: an event recorded in ``end_forward`` completed: the forward
  finished on the device;
- ``credit`` / ``land``: the send thread's ``isend`` calls returned (the next
  stage had posted the receives) and its copies finished (stages before the
  last);
- ``reply``: the last stage's output thread had the step's sampled tokens on
  the host (the moment the engine can read the step's output).

Times are ``time.monotonic_ns() // 1000`` (microseconds). The prefill
workers of one engine share a host, so the lines of different stages join on
the transfer number into one timeline: a forward starts once ``free``, its
program and the previous stage's ``land`` are all there. The two events are
recorded next to the ones the ring and the runner record and are waited on
by one extra thread in order, so the programs, their order and what each
step computes are unchanged. Host-only and log-only; 0 (the default)
creates nothing.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_FIELDS = ("recv", "post", "fwd0", "disp", "free", "end", "credit", "land", "reply")


def now_us() -> int:
    return time.monotonic_ns() // 1000


def parse(spec: str) -> tuple[int, int]:
    """(period, window) from ``N:W`` or ``N`` (W = N, every forward); (0, 0)
    when off."""
    spec = (spec or "").strip()
    if not spec or spec == "0":
        return 0, 0
    parts = spec.split(":")
    period = int(parts[0])
    window = int(parts[1]) if len(parts) > 1 else period
    if period <= 0 or not 0 < window <= period:
        raise ValueError(
            f"VLLM_TPU_PP_TIMELINE={spec!r}: expected N or N:W with 0 < W <= N"
        )
    return period, window


class Timeline:
    """One stage's records, keyed by ring transfer number."""

    def __init__(self, rank: int, last: int, period: int, window: int):
        self.rank = rank
        self.last = last
        self.period = period
        self.window = window
        self._lock = threading.Lock()
        self._records: dict[int, dict[str, Any]] = {}
        self._events: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None
        self.logged = 0

    def sampled(self, transfer: int) -> bool:
        return transfer % self.period < self.window

    def _need(self) -> tuple[str, ...]:
        need = ["recv", "fwd0", "disp", "free", "end"]
        if self.rank > 0:
            need.append("post")
        if self.rank < self.last:
            need += ["credit", "land"]
        else:
            need.append("reply")
        return tuple(need)

    def set(self, transfer: int, field: str, value: int | None = None, **extra) -> None:
        if not self.sampled(transfer):
            return
        t = now_us() if value is None else value
        with self._lock:
            rec = self._records.setdefault(transfer, {})
            if field not in rec:
                rec[field] = t
            rec.update(extra)
            done = all(k in rec for k in self._need())
            if done:
                del self._records[transfer]
            elif len(self._records) > 4 * self.window + 64:
                # A record that can never complete (a forward without a step
                # reply, a step cut short) is dropped with the oldest.
                for key in sorted(self._records)[: len(self._records) // 2]:
                    del self._records[key]
        if done:
            self._log(transfer, rec)

    def _log(self, transfer: int, rec: dict[str, Any]) -> None:
        self.logged += 1
        logger.info(
            "PPTL r=%d k=%d rows=%s %s",
            self.rank,
            transfer,
            rec.get("rows", "-"),
            " ".join(f"{k}={rec[k]}" for k in _FIELDS if k in rec),
        )

    def watch(self, transfer: int, field: str) -> None:
        """Records an event behind everything submitted so far and has the
        timeline thread stamp ``field`` once it completes."""
        if not self.sampled(transfer):
            return
        from torch_tpu._internal.stream.streams import TpuEvent

        event = TpuEvent()
        event.record()
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._loop, name="pp-timeline", daemon=True
            )
            self._thread.start()
        with self._cv:
            self._events.append((transfer, field, event))
            self._cv.notify()

    def _loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._events))
                transfer, field, event = self._events.popleft()
            try:
                event.synchronize()
            except Exception as exc:  # noqa: BLE001 - a log never stops serving
                logger.warning(
                    "PPTL rank %d: event wait failed (%r); timeline off", self.rank, exc
                )
                self.period = 1 << 62
                self.window = 0
                return
            self.set(transfer, field)


_timeline: Timeline | None = None
_period, _window = parse(envs.VLLM_TPU_PP_TIMELINE)


def enabled() -> bool:
    return _period > 0


def get(rank: int | None = None, last: int | None = None) -> Timeline | None:
    """The process's timeline; created on the first call that names the
    stage. None with the flag off."""
    global _timeline
    if not _period:
        return None
    if _timeline is None and rank is not None and last is not None:
        _timeline = Timeline(rank, last, _period, _window)
        logger.info(
            "PPTL on: rank %d of %d, %d forwards of every %d",
            rank,
            last + 1,
            _window,
            _period,
        )
    return _timeline


def reply(first: int, last: int) -> None:
    """Stamps ``reply`` on the forwards of one last-stage step."""
    timeline = _timeline
    if timeline is not None:
        for transfer in range(first, last + 1):
            timeline.set(transfer, "reply")
