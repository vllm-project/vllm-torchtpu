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
"""In-process pure-Python stack sampler for the runner's host loop.

TPU_HOST_PYSAMPLE="start_step:duration_s:hz[:repeat_every_steps]" (default
"" = off: no object, no thread, no per-step cost). From the runner's
``start_step``-th ``execute_model`` call, a daemon thread reads the runner
thread's frame with ``sys._current_frames()`` at ``hz`` for ``duration_s``
seconds. Each sample is keyed by the step's tag (padded token bucket, path),
where path is ``whole`` (whole-step program launched), ``miss`` (warm-key miss,
today's path), ``split`` (spec decode on today's path) or ``plain``. The tag is
known only late in the step, so samples are keyed by a step sequence number and
joined with the step's final tag at window end. During the window the runner
also records, per tag, the host loop period (between successive
``execute_model`` entries) and the ``execute_model`` / ``sample_tokens`` wall
times. At window end it logs ("HOST_PYSAMPLE") the top functions per tag (self
and cumulative fraction), the top stacks, the histograms, and writes the full
collapsed stacks (flamegraph format, tag as root frame) to a file under
$TPU_LOG_DIR (else /tmp).

GIL bias: the sampler thread needs the GIL to read frames, so a sample lands
where the runner thread released the GIL (blocking C calls, device waits) or at
an eval-loop switch point (every sys.getswitchinterval(), 5 ms by default).
Pure-Python hot loops are under-resolved at that granularity; time inside
GIL-releasing C calls is attributed to the Python caller. This module does not
change sys.setswitchinterval.

No ptrace, no signals, no prctl: a plain thread. Overhead while sampling is
one frame walk (~20-50 us at ~40 frames) per sample, taken while holding the
GIL, so ~1% of the runner thread at 250 Hz; zero outside windows.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

TOP_N = 30
TOP_STACKS = 10


@dataclass(frozen=True)
class SampleConfig:
    start_step: int
    duration_s: float
    hz: float
    repeat_every: int = 0


def parse(setting: str) -> SampleConfig | None:
    """Parse TPU_HOST_PYSAMPLE; "" means off. Raises ValueError if malformed."""
    setting = (setting or "").strip()
    if not setting:
        return None
    parts = setting.split(":")
    if len(parts) not in (3, 4):
        raise ValueError(
            "TPU_HOST_PYSAMPLE must be start_step:duration_s:hz[:repeat_every_steps]"
            f", got {setting!r}"
        )
    cfg = SampleConfig(
        int(parts[0]),
        float(parts[1]),
        float(parts[2]),
        int(parts[3]) if len(parts) == 4 else 0,
    )
    if cfg.start_step < 0 or cfg.duration_s <= 0 or cfg.hz <= 0 or cfg.repeat_every < 0:
        raise ValueError(f"TPU_HOST_PYSAMPLE out of range: {setting!r}")
    return cfg


def _short(filename: str) -> str:
    for marker in ("site-packages/", "/src/", "/lib/python"):
        i = filename.rfind(marker)
        if i >= 0:
            return filename[i + len(marker) :]
    return os.path.basename(filename)


def collapse(frame) -> tuple[str, ...]:
    """Root-first ("file:func:line", ...) of a frame chain."""
    out = []
    while frame is not None:
        code = frame.f_code
        out.append(f"{_short(code.co_filename)}:{code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    out.reverse()
    return tuple(out)


def _func(entry: str) -> str:
    """Drop the line number: "file:func:line" -> "file:func"."""
    return entry.rsplit(":", 1)[0]


def _hist(values: list[float]) -> str:
    if not values:
        return "n=0"
    v = sorted(values)
    n = len(v)
    mean = sum(v) / n
    return (
        f"n={n} mean={mean * 1e3:.3f}ms p50={v[n // 2] * 1e3:.3f}ms "
        f"p90={v[min(n - 1, int(n * 0.9))] * 1e3:.3f}ms max={v[-1] * 1e3:.3f}ms"
    )


def format_report(
    samples: dict[tuple, Counter], hists: dict[tuple, dict[str, list[float]]]
) -> list[str]:
    """Log lines for one window. ``samples``: tag -> Counter(stack tuple)."""
    lines = []
    tags = sorted(
        set(samples) | set(hists),
        key=lambda t: -sum(samples.get(t, Counter()).values()),
    )
    for tag in tags:
        stacks = samples.get(tag, Counter())
        total = sum(stacks.values())
        h = hists.get(tag, {})
        lines.append(
            f"HOST_PYSAMPLE tag={tag} samples={total} "
            + " ".join(f"{k}[{_hist(v)}]" for k, v in sorted(h.items()))
        )
        if not total:
            continue
        self_c: Counter = Counter()
        cum_c: Counter = Counter()
        for stack, c in stacks.items():
            if not stack:
                continue
            self_c[_func(stack[-1])] += c
            for f in {_func(e) for e in stack}:
                cum_c[f] += c
        for f, c in cum_c.most_common(TOP_N):
            lines.append(
                f"HOST_PYSAMPLE tag={tag} self={self_c[f] / total:6.1%} "
                f"cum={c / total:6.1%} {f}"
            )
        for stack, c in stacks.most_common(TOP_STACKS):
            leaf = ";".join(stack[-8:])
            lines.append(f"HOST_PYSAMPLE tag={tag} stack {c / total:6.1%} ...;{leaf}")
    return lines


def write_collapsed(samples: dict[tuple, Counter], path: str) -> None:
    with open(path, "w") as f:
        for tag, stacks in samples.items():
            root = f"tag_{tag[0]}_{tag[1]}"
            for stack, c in stacks.items():
                f.write(";".join((root,) + stack) + f" {c}\n")


class HostSampler:
    """Owned by the runner thread; spawns one daemon sampler thread per window."""

    def __init__(self, cfg: SampleConfig, name: str = "runner") -> None:
        self.cfg = cfg
        self.name = name
        self._step = 0  # execute_model calls seen
        self._next_start = cfg.start_step
        self._active = False
        self._thread: threading.Thread | None = None
        self._windows = 0
        self._last_entry: float | None = None
        self._last_tag: tuple | None = None
        self._bucket: object = "?"
        self._path = "plain"
        # Window state: step seq -> tag; raw (seq, stack) samples; histograms.
        self._step_tags: dict[int, tuple] = {}
        self._raw: list[tuple[int, tuple[str, ...]]] = []
        self._hists: dict[tuple, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )

    # ---- runner thread hooks ----
    def tag_bucket(self, bucket: int, spec: bool) -> None:
        self._bucket = bucket
        self._path = "split" if spec else "plain"

    def tag_path(self, path: str) -> None:
        self._path = path

    def _tag(self) -> tuple:
        return (self._bucket, self._path)

    def step_begin(self) -> float:
        now = time.perf_counter()
        if self._active:
            tag = self._tag()
            self._step_tags[self._step] = tag
            if self._last_entry is not None:
                self._hists[tag]["period"].append(now - self._last_entry)
        self._step += 1
        self._bucket, self._path = "?", "plain"
        self._last_entry = now
        if not self._active and self._step >= self._next_start:
            self._start_window()
        return now

    def record(self, kind: str, t0: float) -> None:
        if self._active:
            self._hists[self._tag()][kind].append(time.perf_counter() - t0)

    def wrap(self, kind: str, fn, begin: bool):
        def wrapped(*args, **kwargs):
            t0 = self.step_begin() if begin else time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.record(kind, t0)

        wrapped.__wrapped__ = fn
        return wrapped

    # ---- window ----
    def _start_window(self) -> None:
        self._step_tags = {}
        self._raw = []
        self._hists = defaultdict(lambda: defaultdict(list))
        self._active = True
        self._thread = threading.Thread(
            target=self._run,
            args=(threading.get_ident(), self._step),
            name=f"host-pysample-{self.name}",
            daemon=True,
        )
        self._thread.start()

    def _run(self, target: int, first_step: int) -> None:
        interval = 1.0 / self.cfg.hz
        end = time.perf_counter() + self.cfg.duration_s
        nxt = time.perf_counter()
        raw = self._raw
        while True:
            now = time.perf_counter()
            if now >= end:
                break
            frame = sys._current_frames().get(target)
            if frame is not None:
                raw.append((self._step, collapse(frame)))
            del frame
            nxt += interval
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.perf_counter()
        self._active = False
        try:
            self._finish(first_step)
        except Exception:  # never take down the runner
            logger.exception("HOST_PYSAMPLE: report failed")

    def _finish(self, first_step: int) -> None:
        step_tags = dict(self._step_tags)
        samples: dict[tuple, Counter] = defaultdict(Counter)
        for seq, stack in self._raw:
            samples[step_tags.get(seq, ("?", "open"))][stack] += 1
        hists = {t: dict(h) for t, h in self._hists.items()}
        self._windows += 1
        last_step = self._step
        if self.cfg.repeat_every > 0:
            nxt = self.cfg.start_step + self._windows * self.cfg.repeat_every
            while nxt <= self._step:
                nxt += self.cfg.repeat_every
            self._next_start = nxt
        else:
            self._next_start = sys.maxsize
        logger.info(
            "HOST_PYSAMPLE %s window %d: steps %d..%d, %d samples at %.0f Hz "
            "over %.1f s (GIL-biased: samples land at GIL release/switch points)",
            self.name,
            self._windows,
            first_step,
            last_step,
            len(self._raw),
            self.cfg.hz,
            self.cfg.duration_s,
        )
        for line in format_report(samples, hists):
            logger.info("%s", line)
        log_dir = os.environ.get("TPU_LOG_DIR") or "/tmp"
        path = os.path.join(
            log_dir,
            f"host_pysample_{self.name}_pid{os.getpid()}_w{self._windows}.collapsed",
        )
        try:
            os.makedirs(log_dir, exist_ok=True)
            write_collapsed(samples, path)
            logger.info("HOST_PYSAMPLE collapsed stacks: %s", path)
        except OSError as e:
            logger.warning("HOST_PYSAMPLE: could not write %s: %s", path, e)


def install(runner, enabled: bool) -> HostSampler | None:
    """Return a sampler and wrap ``runner.execute_model`` / ``sample_tokens``
    (instance attributes) if TPU_HOST_PYSAMPLE is set and ``enabled`` (profiler
    rank 0); else None, with nothing wrapped."""
    from vllm_torchtpu import envs

    cfg = parse(envs.TPU_HOST_PYSAMPLE)
    if cfg is None or not enabled:
        return None
    sampler = HostSampler(cfg)
    runner.execute_model = sampler.wrap("execute_model", runner.execute_model, True)
    if hasattr(runner, "sample_tokens"):
        runner.sample_tokens = sampler.wrap(
            "sample_tokens", runner.sample_tokens, False
        )
    logger.info("HOST_PYSAMPLE: on (%s)", cfg)
    return sampler
