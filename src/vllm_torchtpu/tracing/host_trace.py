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
"""Host-side trace spans as one-line ``trace-event`` log records.

Each closed span is written as one line::

    trace-event: name=<n> ts=<epoch us> dur=<us> pid=<p> tid=<t>

which is the format CDK's job trace generator turns into Perfetto slices.
Timestamps use the epoch clock (``time.time_ns() // 1000``), the same clock
as the PJRT ``ExecutablesStart/Complete`` device timeline, so host spans and
device launches line up in one trace.

Activation is ``--additional-config '{"host_trace": {...}}'`` (see
``HostTraceConfig``). Without that key nothing is installed: no wrapper,
no clock read, no branch on the hot path. With it, the hooks in
``host_trace_hooks`` wrap engine, scheduler, runner and KV connector methods;
each wrapper checks ``active()`` (one clock read and a modulo) and calls
straight through outside the duty-cycle window.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
import threading
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

HOST_TRACE_KEY = "host_trace"

_NAME_BAD = re.compile(r"[^A-Za-z0-9_.:\-]+")


@dataclass(frozen=True)
class HostTraceConfig:
    """``additional_config["host_trace"]``; ``true`` means all defaults.

    enabled: master switch (a dict without ``enabled`` counts as on).
    label: pid prefix, e.g. ``P``/``D``; default from ``kv_role``
        (kv_producer -> P, kv_consumer -> D, else E).
    ranks: worker ranks that emit (``"all"`` or a list); default ``[0]``.
        Other ranks install nothing.
    engine: emit from the EngineCore process (loop, scheduler, requests).
    period_s / on_s: duty cycle, on for ``on_s`` at the start of every
        ``period_s`` epoch-aligned window (so every process and both pods
        share the same windows). ``period_s <= 0`` or ``on_s >= period_s``
        traces the whole run.
    delay_s: no spans for this many seconds after install (skips warmup).
    requests: request lifecycle instants: ``"always"`` (ignore the duty
        cycle; low volume), ``"window"`` or ``"off"``.
    stats_hz: max rate of the scheduler queue-count instants (0 = off).
    min_dur_us: drop spans shorter than this (instants are kept).
    exclude: span-name prefixes (without the label) not to wrap at all.
    max_lines_per_s: hard per-process cap; lines past it are dropped.
    fd: file descriptor the lines go to (2 = stderr).
    gc: one ``gc.g<gen>`` span per garbage collection (``gc.callbacks``),
        tid ``gc``, in the EngineCore and in every emitting worker rank.
    """

    enabled: bool = False
    label: str | None = None
    ranks: tuple[int, ...] | None = (0,)
    engine: bool = True
    period_s: float = 60.0
    on_s: float = 10.0
    delay_s: float = 0.0
    requests: str = "always"
    stats_hz: float = 1.0
    min_dur_us: int = 20
    exclude: tuple[str, ...] = field(default_factory=tuple)
    max_lines_per_s: int = 5000
    fd: int = 2
    gc: bool = False

    @property
    def whole_run(self) -> bool:
        return self.period_s <= 0 or self.on_s >= self.period_s

    def rank_enabled(self, rank: int) -> bool:
        return self.ranks is None or rank in self.ranks

    def excluded(self, name: str) -> bool:
        return any(name.startswith(p) for p in self.exclude)


def parse_config(additional_config: Mapping | None) -> HostTraceConfig | None:
    """Return the config when tracing is on, else None."""
    if not additional_config:
        return None
    raw = additional_config.get(HOST_TRACE_KEY)
    if raw is None or raw is False:
        return None
    if raw is True:
        return HostTraceConfig(enabled=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{HOST_TRACE_KEY} must be a bool or a dict, got {raw!r}")
    known = set(HostTraceConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown {HOST_TRACE_KEY} keys: {sorted(unknown)}")
    kw: dict[str, Any] = dict(raw)
    kw.setdefault("enabled", True)
    if not kw["enabled"]:
        return None
    ranks = kw.get("ranks", (0,))
    if ranks == "all" or ranks is None:
        kw["ranks"] = None
    elif isinstance(ranks, int):
        kw["ranks"] = (ranks,)
    else:
        kw["ranks"] = tuple(int(r) for r in ranks)
    if "exclude" in kw:
        ex = kw["exclude"]
        kw["exclude"] = (ex,) if isinstance(ex, str) else tuple(ex)
    if kw.get("requests", "always") not in ("always", "window", "off"):
        raise ValueError(f"{HOST_TRACE_KEY}.requests: always|window|off")
    if kw.get("label") is not None:
        kw["label"] = sanitize(str(kw["label"]))
    for k in ("period_s", "on_s", "delay_s", "stats_hz"):
        if k in kw:
            kw[k] = float(kw[k])
    for k in ("min_dur_us", "max_lines_per_s", "fd"):
        if k in kw:
            kw[k] = int(kw[k])
    return HostTraceConfig(**kw)


def role_label(vllm_config: Any) -> str:
    kv = getattr(vllm_config, "kv_transfer_config", None)
    role = getattr(kv, "kv_role", None)
    return {"kv_producer": "P", "kv_consumer": "D"}.get(role, "E")


def sanitize(s: str) -> str:
    """Names and ids must match ``\\S+``; keep them short and plain."""
    return _NAME_BAD.sub("_", s).strip("_") or "x"


def req_tag(req_id: str) -> str:
    """4-hex hash of a request id, the suffix of request-lifecycle names."""
    return format(zlib.crc32(req_id.encode()) & 0xFFFF, "04x")


def pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


class HostTracer:
    """Per-process emitter. Not thread-safe for counters by design: a lost
    increment in the rate cap is harmless, a lock on the hot path is not."""

    def __init__(
        self,
        cfg: HostTraceConfig,
        pid: str,
        main_tid: str = "main",
        clock: Callable[[], int] = time.time_ns,
        write: Callable[[int, bytes], Any] = os.write,
    ) -> None:
        self.cfg = cfg
        self.pid = sanitize(pid)
        self.label = sanitize(cfg.label or self.pid.split("-", 1)[0])
        self._clock = clock
        self._write = write
        self._fd = cfg.fd
        self._start_us = clock() // 1000 + int(cfg.delay_s * 1e6)
        self._period_us = int(cfg.period_s * 1e6)
        self._on_us = int(cfg.on_s * 1e6)
        self._whole = cfg.whole_run
        self._min_dur = cfg.min_dur_us
        self._cap = cfg.max_lines_per_s
        self._sec = 0
        self._lines_in_sec = 0
        self.dropped = 0
        self._main_ident = threading.main_thread().ident
        self._main_tid = main_tid
        self._tids: dict[int, str] = {}

    # Window ---------------------------------------------------------------
    def active_at(self, now_us: int) -> bool:
        if now_us < self._start_us:
            return False
        if self._whole:
            return True
        return now_us % self._period_us < self._on_us

    def active(self) -> bool:
        return self.active_at(self._clock() // 1000)

    def started(self) -> bool:
        return self._clock() // 1000 >= self._start_us

    def now_us(self) -> int:
        return self._clock() // 1000

    # Thread role ------------------------------------------------------------
    def tid(self) -> str:
        ident = threading.get_ident()
        t = self._tids.get(ident)
        if t is None:
            if ident == self._main_ident:
                t = self._main_tid
            else:
                name = threading.current_thread().name
                m = re.search(r"\(([^)]*)\)", name)
                t = sanitize((m.group(1) if m else name).lstrip("_"))[:24]
            self._tids[ident] = t
        return t

    # Output -----------------------------------------------------------------
    def name(self, suffix: str) -> str:
        return f"{self.label}.{suffix}"

    def emit(self, name: str, ts_us: int, dur_us: int, tid: str) -> None:
        sec = ts_us // 1_000_000
        if sec != self._sec:
            self._sec = sec
            self._lines_in_sec = 0
        self._lines_in_sec += 1
        if self._lines_in_sec > self._cap:
            self.dropped += 1
            return
        line = (
            f"trace-event: name={name} ts={ts_us} dur={max(dur_us, 1)} "
            f"pid={self.pid} tid={tid}\n"
        )
        with contextlib.suppress(OSError):
            self._write(self._fd, line.encode())

    def span_end(self, name: str, ts_us: int, tid: str | None = None) -> None:
        dur = self._clock() // 1000 - ts_us
        if dur >= self._min_dur:
            self.emit(name, ts_us, dur, tid or self.tid())

    def instant(self, name: str, tid: str | None = None) -> None:
        self.emit(name, self._clock() // 1000, 1, tid or self.tid())


# Process-wide tracer; None (the default) means every wrapper is absent.
_TRACER: HostTracer | None = None


def get_tracer() -> HostTracer | None:
    return _TRACER


def set_tracer(tracer: HostTracer | None) -> None:
    global _TRACER
    _TRACER = tracer


class _Span:
    """Context manager for an explicit span; inactive -> no line."""

    __slots__ = ("_t", "_name", "_tid", "_ts")

    def __init__(self, t: HostTracer | None, name: str, tid: str | None) -> None:
        self._t = t if (t is not None and t.active()) else None
        self._name = name
        self._tid = tid
        self._ts = 0

    def __enter__(self) -> _Span:
        if self._t is not None:
            self._ts = self._t.now_us()
        return self

    def __exit__(self, *exc: object) -> bool:
        if self._t is not None:
            self._t.span_end(self._name, self._ts, self._tid)
        return False


def span(suffix: str, tid: str | None = None) -> _Span:
    t = _TRACER
    return _Span(t, t.name(suffix) if t is not None else suffix, tid)


def traced(
    fn: Callable,
    suffix: str,
    tid: str | None = None,
    name_fn: Callable[..., str | None] | None = None,
    skip_fn: Callable[..., bool] | None = None,
) -> Callable:
    """Wrap ``fn`` so each active call emits one span.

    name_fn(*args, **kwargs) may return a suffix to append (low cardinality)
    computed before the call; skip_fn(*args, **kwargs) True -> no span.
    """
    if getattr(fn, "_host_trace_wrapped", False):
        return fn
    t0 = _TRACER
    full = t0.name(suffix) if t0 is not None else suffix

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t = _TRACER
        if t is None or not t.active():
            return fn(*args, **kwargs)
        if skip_fn is not None and skip_fn(*args, **kwargs):
            return fn(*args, **kwargs)
        name = full
        if name_fn is not None:
            try:
                extra = name_fn(*args, **kwargs)
            except Exception:
                extra = None
            if extra:
                name = f"{full}.{extra}"
        ts = t.now_us()
        try:
            return fn(*args, **kwargs)
        finally:
            t.span_end(name, ts, tid)

    wrapper._host_trace_wrapped = True  # type: ignore[attr-defined]
    wrapper._host_trace_orig = fn  # type: ignore[attr-defined]
    return wrapper


def wrap_attr(
    owner: Any, attr: str, suffix: str, installed: list[str] | None = None, **kw: Any
) -> bool:
    """Replace ``owner.attr`` (class or instance) with a traced wrapper.

    Missing attributes are skipped, so the hooks survive upstream renames;
    excluded names are not wrapped at all.
    """
    t = _TRACER
    if t is not None and t.cfg.excluded(suffix):
        return False
    fn = getattr(owner, attr, None)
    if fn is None or not callable(fn):
        return False
    if isinstance(owner, type):
        raw = owner.__dict__.get(attr)
        if isinstance(raw, (staticmethod, classmethod)):
            return False
    setattr(owner, attr, traced(fn, suffix, **kw))
    if installed is not None:
        installed.append(suffix)
    return True


class RateLimiter:
    """At most ``hz`` events per second (``hz <= 0``: never)."""

    __slots__ = ("_gap_us", "_next")

    def __init__(self, hz: float) -> None:
        self._gap_us = int(1e6 / hz) if hz > 0 else -1
        self._next = 0

    def ready(self, now_us: int) -> bool:
        if self._gap_us < 0 or now_us < self._next:
            return False
        self._next = now_us + self._gap_us
        return True
