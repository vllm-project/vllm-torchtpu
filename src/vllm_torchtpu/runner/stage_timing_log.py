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
"""Periodic log lines for runner stage timings that no metrics sink takes.

The runner records per-stage timings on every step (runner/stage_timing.py),
but they reach Prometheus only through a TPU KV connector's stats. A run
without one (for example a prefill-only server with only the offloading
connector) drops them. With TPU_STAGE_TIMING_LOG_INTERVAL > 0, this logger sums
them per stage over a window and emits one line per window, so per-stage busy
time can be read from the server log.

A stage with a device timing also has a host (CPU) time: the host time spent
inside its timed block. That goes into separate `cpu.<stage>` fields at the end
of the line, after every `dev.` and `host.` field, so the fields before them
read as they did without it.
"""

from __future__ import annotations

from collections.abc import Iterable

Sample = tuple[str, str, float]  # (rank, stage, seconds)


class StageTimingLogger:
    """Window sums of stage timings, formatted as one log line per window."""

    def __init__(self, interval_s: float, start_time: float):
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        self._interval_s = interval_s
        self._window_start = start_time
        self._rank: str | None = None
        # stage -> [count, seconds]
        self._device: dict[str, list[float]] = {}
        self._host: dict[str, list[float]] = {}
        # CPU samples of stages that already had a device timing when the
        # samples were added (the host sums leave them out).
        self._cpu_of_device: dict[str, list[float]] = {}
        # Steps and tokens the scheduler handed this rank in the window.
        self._steps = 0
        self._tokens = 0
        # Every stage ever seen with a device timing. Device samples lag their
        # CPU samples, so once a stage has a device timing its CPU samples are
        # left out of the host sums.
        self._device_stage_names: set[str] = set()

    @staticmethod
    def _add(acc: dict[str, list[float]], samples: Iterable[Sample]) -> str | None:
        rank = None
        for rank, stage, seconds in samples:
            entry = acc.setdefault(stage, [0, 0.0])
            entry[0] += 1
            entry[1] += seconds
        return rank

    def add(
        self,
        cpu_samples: Iterable[Sample],
        device_samples: Iterable[Sample],
        now: float,
        scheduled_tokens: int = 0,
    ) -> str | None:
        """Add one drain of samples; return a log line once the window has
        elapsed, else None.

        Device samples are summed per stage. Host samples count only stages
        that have never had a device timing (host-only stages such as output
        assembly), so a stage is never counted twice. The CPU samples of
        device-timed stages are kept apart for the `cpu.` fields.
        scheduled_tokens is the
        step's scheduled token count; device samples complete a step or two
        later, so steps / tokens and the stage sums line up over a window, not
        per step.
        """
        if scheduled_tokens > 0:
            self._steps += 1
            self._tokens += int(scheduled_tokens)
        device_samples = list(device_samples)
        self._device_stage_names.update(stage for _, stage, _ in device_samples)
        rank = self._add(self._device, device_samples)
        cpu_samples = list(cpu_samples)
        rank_host = self._add(
            self._host,
            (s for s in cpu_samples if s[1] not in self._device_stage_names),
        )
        self._add(
            self._cpu_of_device,
            (s for s in cpu_samples if s[1] in self._device_stage_names),
        )
        self._rank = rank or rank_host or self._rank
        window = now - self._window_start
        if window < self._interval_s:
            return None
        line = self.format(window, now)
        self._window_start = now
        self._device = {}
        self._host = {}
        self._cpu_of_device = {}
        self._steps = 0
        self._tokens = 0
        return line

    def format(self, window: float, now: float) -> str:
        rank = self._rank if self._rank is not None else "?"
        parts = [
            f"TPU stage timing | rank={rank}",
            f"t={now:.3f}",
            f"window_s={window:.3f}",
            f"steps={self._steps}",
            f"tokens={self._tokens}",
        ]
        for stage in sorted(self._device):
            count, seconds = self._device[stage]
            parts.append(f"dev.{stage}={int(count)}:{seconds:.6f}")
        for stage in sorted(self._host):
            if stage in self._device_stage_names:
                continue
            count, seconds = self._host[stage]
            parts.append(f"host.{stage}={int(count)}:{seconds:.6f}")
        # cpu.<stage>: the host time of each device-timed stage, from its CPU
        # samples in this window, including those added before the stage's
        # first device timing (which the host fields skip). The count can exceed
        # the dev. count: a step whose device timing could not be queued keeps
        # only its CPU sample. Appended last, and its prefix contains neither
        # 'dev.' nor 'host.', so readers of those fields see the same text.
        cpu: dict[str, list[float]] = {}
        for acc in (self._host, self._cpu_of_device):
            for stage, (count, seconds) in acc.items():
                if stage in self._device_stage_names:
                    entry = cpu.setdefault(stage, [0, 0.0])
                    entry[0] += count
                    entry[1] += seconds
        for stage in sorted(cpu):
            count, seconds = cpu[stage]
            parts.append(f"cpu.{stage}={int(count)}:{seconds:.6f}")
        return " | ".join(parts)
