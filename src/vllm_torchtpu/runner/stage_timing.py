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
"""Runner stage timings without synchronizing the serving thread."""

from __future__ import annotations

import contextlib
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from torch_tpu._internal.stream.streams import TpuEvent

from vllm_torchtpu import envs
from vllm_torchtpu.runner.host_stage_emit import (
    _format_stage_name as _format_stage_name,
)
from vllm_torchtpu.runner.host_stage_emit import (
    emit_host_stage_span as emit_host_stage_span,
)

_NULL_CONTEXT: contextlib.AbstractContextManager[None] = contextlib.nullcontext()


@dataclass
class _PendingTiming:
    stage: str
    start: TpuEvent
    end: TpuEvent
    end_recorded: bool = False


class RunnerStageTiming:
    """Record and drain stages on the runner thread without device waits."""

    MAX_IN_FLIGHT_DEVICE_TIMINGS = 1024

    def __init__(
        self,
        rank: int,
        *,
        emit_perfetto: bool | None = None,
        rank0_only: bool | None = None,
        perfetto_sink: Callable[[str], Any] | None = None,
    ):
        self._rank = str(rank)
        self._cpu_samples: list[tuple[str, str, float]] = []
        # Includes active stages; saturation keeps CPU samples only.
        self._pending: deque[_PendingTiming] = deque()
        if emit_perfetto is None:
            only_r0 = (
                bool(envs.TPU_HOST_STAGE_PERFETTO_RANK0_ONLY)
                if rank0_only is None
                else rank0_only
            )
            self._emit_perfetto = bool(envs.TPU_HOST_STAGE_PERFETTO) and (
                not only_r0 or rank == 0
            )
        else:
            self._emit_perfetto = bool(emit_perfetto) and (
                True if rank0_only is None else (not rank0_only or rank == 0)
            )
        self._perfetto_sink: Callable[[str], Any] | None = perfetto_sink

    @property
    def rank(self) -> str:
        return self._rank

    def _emit_perfetto_span(
        self, stage: str, ts_us: int, dur_us: int, *, tid: str | None = None
    ) -> None:
        emit_host_stage_span(
            stage,
            ts_us,
            dur_us,
            self._rank,
            tid=tid,
            sink=self._perfetto_sink,
        )

    @contextlib.contextmanager
    def _perfetto_stage_cm(
        self, stage: str, *, tid: str | None = None
    ) -> Iterator[None]:
        ts_us = time.time_ns() // 1000
        t0_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            dur_us = max(0, (time.perf_counter_ns() - t0_ns) // 1000)
            self._emit_perfetto_span(stage, ts_us, dur_us, tid=tid)

    def perfetto_stage(
        self, stage: str, *, tid: str | None = None
    ) -> contextlib.AbstractContextManager[None]:
        """Record a Perfetto-only host span without TpuEvents or CPU samples."""
        if not self._emit_perfetto:
            return _NULL_CONTEXT
        return self._perfetto_stage_cm(stage, tid=tid)

    @contextlib.contextmanager
    def host_stage(self, stage: str) -> Iterator[None]:
        if not self._emit_perfetto:
            cpu_start = time.perf_counter()
            try:
                yield
            finally:
                self._cpu_samples.append(
                    (self._rank, stage, time.perf_counter() - cpu_start)
                )
            return

        ts_us = time.time_ns() // 1000
        t0_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            dur_ns = max(0, time.perf_counter_ns() - t0_ns)
            self._cpu_samples.append((self._rank, stage, dur_ns / 1e9))
            self._emit_perfetto_span(stage, ts_us, dur_ns // 1000)

    @contextlib.contextmanager
    def stage(self, stage: str) -> Iterator[None]:
        if len(self._pending) >= self.MAX_IN_FLIGHT_DEVICE_TIMINGS:
            with self.host_stage(stage):
                yield
            return

        start = TpuEvent(enable_timing=True)
        end = TpuEvent(enable_timing=True)
        start.record()
        pending = _PendingTiming(stage, start, end)
        self._pending.append(pending)
        if not self._emit_perfetto:
            cpu_start = time.perf_counter()
            # Close the timing even when the stage body raises. An active outer
            # context can remain at the queue head while a nested context drains.
            try:
                yield
            finally:
                cpu_elapsed = time.perf_counter() - cpu_start
                end.record()
                pending.end_recorded = True
                self._cpu_samples.append((self._rank, stage, cpu_elapsed))
            return

        ts_us = time.time_ns() // 1000
        t0_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            dur_ns = max(0, time.perf_counter_ns() - t0_ns)
            end.record()
            pending.end_recorded = True
            self._cpu_samples.append((self._rank, stage, dur_ns / 1e9))
            self._emit_perfetto_span(stage, ts_us, dur_ns // 1000)

    def take_samples(
        self,
    ) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
        cpu, self._cpu_samples = self._cpu_samples, []
        device = []
        while self._pending:
            pending = self._pending[0]
            if not pending.end_recorded or not pending.end.query():
                break
            self._pending.popleft()
            # TPU events report host completion timestamps in milliseconds,
            # independent of when this runner drains the completed samples.
            seconds = pending.start.elapsed_time(pending.end) / 1000
            device.append((self._rank, pending.stage, seconds))
        return cpu, device
