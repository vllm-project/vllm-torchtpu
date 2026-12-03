# SPDX-License-Identifier: Apache-2.0
"""Runner stage timings without synchronizing the serving thread."""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from torch_tpu._internal.stream.streams import TpuEvent


@dataclass
class _PendingTiming:
    stage: str
    start: TpuEvent
    end: TpuEvent
    end_recorded: threading.Event = field(default_factory=threading.Event)


class RunnerStageTiming:
    MAX_IN_FLIGHT_DEVICE_TIMINGS = 1024

    def __init__(self, rank: int, enabled: bool = True, sample_interval: int = 1):
        self._rank = str(rank)
        self._cpu_samples: list[tuple[str, str, float]] = []
        self._device_samples: list[tuple[str, str, float]] = []
        self._sample_interval = max(1, int(sample_interval))
        self._stage_calls: dict[str, int] = {}
        # Disabled: every stage is a no-op (no TpuEvent records, no collector
        # thread) and take_samples() stays empty. Used when nothing consumes the
        # samples, so serving pays no per-step event records or GIL wakeups.
        self._enabled = enabled
        if not enabled:
            return
        # Check Event support before serving; synchronization stays off the
        # serving thread after startup.
        event = TpuEvent()
        event.record()
        event.synchronize()
        self._pending: queue.Queue[_PendingTiming] = queue.Queue()
        # Bound in-flight device timings; a full collector keeps CPU samples only.
        self._slots = threading.BoundedSemaphore(self.MAX_IN_FLIGHT_DEVICE_TIMINGS)
        self._samples_lock = threading.Lock()
        threading.Thread(target=self._collect_device_time, daemon=True).start()

    def _collect_device_time(self) -> None:
        while True:
            pending = self._pending.get()
            pending.start.synchronize()
            start_time = time.perf_counter()
            pending.end_recorded.wait()
            pending.end.synchronize()
            seconds = time.perf_counter() - start_time
            with self._samples_lock:
                self._device_samples.append((self._rank, pending.stage, seconds))
            self._slots.release()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @contextlib.contextmanager
    def host_stage(self, stage: str) -> Iterator[None]:
        if not self._enabled:
            yield
            return
        if self._sample_interval > 1:
            call_idx = self._stage_calls.get(stage, 0) + 1
            self._stage_calls[stage] = call_idx
            if (call_idx - 1) % self._sample_interval != 0:
                yield
                return
        cpu_start = time.perf_counter()
        yield
        self._cpu_samples.append((self._rank, stage, time.perf_counter() - cpu_start))

    @contextlib.contextmanager
    def stage(self, stage: str) -> Iterator[None]:
        if not self._enabled:
            yield
            return
        if self._sample_interval > 1:
            call_idx = self._stage_calls.get(stage, 0) + 1
            self._stage_calls[stage] = call_idx
            if (call_idx - 1) % self._sample_interval != 0:
                yield
                return
        if not self._slots.acquire(blocking=False):
            cpu_start = time.perf_counter()
            yield
            self._cpu_samples.append(
                (self._rank, stage, time.perf_counter() - cpu_start)
            )
            return

        start = TpuEvent()
        end = TpuEvent()
        start.record()
        pending = _PendingTiming(stage, start, end)
        self._pending.put_nowait(pending)
        cpu_start = time.perf_counter()
        # Close the queued timing even when the stage body raises.
        try:
            yield
        finally:
            cpu_elapsed = time.perf_counter() - cpu_start
            end.record()
            pending.end_recorded.set()
            self._cpu_samples.append((self._rank, stage, cpu_elapsed))

    def take_samples(
        self,
    ) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
        cpu, self._cpu_samples = self._cpu_samples, []
        if not self._enabled:
            return cpu, []
        with self._samples_lock:
            device, self._device_samples = self._device_samples, []
        return cpu, device
