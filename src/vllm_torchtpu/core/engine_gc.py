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
"""EngineCore garbage-collector control: ``additional_config["engine_gc"]``.

vLLM freezes the startup heap once (``freeze_gc_heap``), but the objects
created while serving (block and host-pool metadata, requests) stay in the
collected generations. With millions of them a gen-2 collection stops the
EngineCore thread for seconds, and with PP that drains the pipeline.

Keys (all optional; without the key nothing is installed):

    freeze_after_s: first ``gc.freeze()`` this many seconds after install
        (0 = no one-shot freeze unless ``freeze_every_s`` is set).
    freeze_every_s: then freeze again every this many seconds (0 = never).
        Each freeze first collects gens 0-1, so short-lived garbage is not
        frozen. Frozen objects are still freed by refcount; only cyclic
        garbage among them is kept.
    gen2_threshold: ``gc.set_threshold(t0, t1, gen2_threshold)`` (0 = keep).
    untrack_tokens: once ``EngineCore.preprocess_add_request`` has prepared a
        request, take its prompt and all-token int lists out of the cyclic
        GC (``PyObject_GC_UnTrack``), so no collection ever traverses them.
        A list of ints cannot be part of a reference cycle, and CPython does
        not re-track a list; reference counting still frees them.
    log_s: one summary line every this many seconds (0 = off): collections
        and pause time per generation, process RSS. No frozen count:
        ``gc.get_freeze_count()`` walks the whole frozen generation while
        holding the GIL.
"""

from __future__ import annotations

import ctypes
import functools
import gc
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.utils import ENGINE_GC_KEY

logger = init_logger(__name__)

_INSTALLED = False


@dataclass(frozen=True)
class EngineGCConfig:
    freeze_after_s: float = 0.0
    freeze_every_s: float = 0.0
    gen2_threshold: int = 0
    log_s: float = 60.0
    untrack_tokens: bool = False

    @property
    def freezes(self) -> bool:
        return self.freeze_after_s > 0 or self.freeze_every_s > 0


def _parse_nonneg_float(raw: Mapping[str, Any], key: str, default: float) -> float:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"{ENGINE_GC_KEY}.{key} must be a finite non-negative number, got {val!r}"
        )
    out = float(val)
    if not math.isfinite(out) or out < 0:
        raise ValueError(
            f"{ENGINE_GC_KEY}.{key} must be a finite non-negative number, got {val!r}"
        )
    return out


def _parse_nonneg_int(raw: Mapping[str, Any], key: str, default: int) -> int:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(
            f"{ENGINE_GC_KEY}.{key} must be a non-negative int, got {val!r}"
        )
    return val


def parse_config(additional_config: Any) -> EngineGCConfig | None:
    if not isinstance(additional_config, Mapping):
        return None
    raw = additional_config.get(ENGINE_GC_KEY)
    if raw is None or raw is False:
        return None
    if raw is True:
        return EngineGCConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{ENGINE_GC_KEY} must be a bool or a dict, got {raw!r}")
    unknown = set(raw) - set(EngineGCConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown {ENGINE_GC_KEY} keys: {sorted(unknown)}")
    untrack = raw.get("untrack_tokens", False)
    if not isinstance(untrack, bool):
        raise ValueError(f"{ENGINE_GC_KEY}.untrack_tokens must be a bool")
    return EngineGCConfig(
        freeze_after_s=_parse_nonneg_float(raw, "freeze_after_s", 0.0),
        freeze_every_s=_parse_nonneg_float(raw, "freeze_every_s", 0.0),
        gen2_threshold=_parse_nonneg_int(raw, "gen2_threshold", 0),
        log_s=_parse_nonneg_float(raw, "log_s", 60.0),
        untrack_tokens=untrack,
    )


def _rss_gib() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError, IndexError):
        return -1.0


def _empty_buckets() -> tuple[list[int], list[float], list[float]]:
    return ([0, 0, 0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])


class GCStats:
    """Per-generation collection count, total and max pause (gc.callbacks)."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._t0: float | None = None
        # RLock + pre-allocated bucket swap guarantees zero allocations while
        # holding the lock, preventing torn reads and same-thread GC deadlocks.
        self._lock = threading.RLock()
        self._cur = _empty_buckets()

    @property
    def n(self) -> list[int]:
        return self._cur[0]

    @property
    def total(self) -> list[float]:
        return self._cur[1]

    @property
    def max(self) -> list[float]:
        return self._cur[2]

    def callback(self, phase: str, info: dict) -> None:
        with self._lock:
            if phase == "start":
                self._t0 = self._clock()
                return
            if self._t0 is None:
                return
            g = max(0, min(int(info.get("generation", 0)), 2))
            d = self._clock() - self._t0
            self._t0 = None
            n, tot, mx = self._cur
            n[g] += 1
            tot[g] += d
            if d > mx[g]:
                mx[g] = d

    def take(self) -> tuple[list[int], list[float], list[float]]:
        fresh = _empty_buckets()
        with self._lock:
            out = self._cur
            self._cur = fresh
        return out


def format_line(period_s: float, stats, freezes: int) -> str:
    n, tot, mx = stats
    gens = " | ".join(
        f"gen{g} {n[g]} ({tot[g]:.2f} s, max {mx[g]:.2f} s)" for g in (2, 1, 0)
    )
    return (
        f"EngineCore gc ({period_s:.0f} s): {gens} | freezes {freezes} "
        f"| counts {gc.get_count()} thresholds {gc.get_threshold()} "
        f"| rss {_rss_gib():.2f} GiB"
    )


def freeze_now() -> None:
    gc.collect(1)
    gc.freeze()


_pydll = ctypes.PyDLL(None)
_gc_untrack = _pydll.PyObject_GC_UnTrack  # holds the GIL (PyDLL)
_gc_untrack.argtypes = [ctypes.py_object]
_gc_untrack.restype = None


def untrack_token_lists(req) -> None:
    """Hides ``req``'s prompt and all-token lists (ints only) from the cyclic GC."""
    for tokens in (req.prompt_token_ids, req._all_token_ids):
        if type(tokens) is list and gc.is_tracked(tokens):
            _gc_untrack(tokens)


def _install_untrack_tokens() -> None:
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_untrack_tokens", False):
        return
    preprocess_add_request = EngineCore.preprocess_add_request

    @functools.wraps(preprocess_add_request)
    def wrapped(engine_core, request):
        req, wave = preprocess_add_request(engine_core, request)
        untrack_token_lists(req)
        return req, wave

    EngineCore.preprocess_add_request = wrapped  # type: ignore[method-assign]
    EngineCore._tpu_untrack_tokens = True  # type: ignore[attr-defined]


class _Runner:
    def __init__(
        self,
        cfg: EngineGCConfig,
        stats: GCStats | None,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        freeze_fn: Callable[[], None] = freeze_now,
    ) -> None:
        self.cfg = cfg
        self.stats = stats
        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self._sleep = sleep
        self._freeze_fn = freeze_fn
        self.freezes = 0

    def run(self, max_ticks: int | None = None) -> None:
        cfg = self.cfg
        start = self._monotonic()
        next_freeze = (
            start + (cfg.freeze_after_s or cfg.freeze_every_s) if cfg.freezes else None
        )
        next_log = (
            start + cfg.log_s if cfg.log_s > 0 and self.stats is not None else None
        )
        last_log = start
        ticks = 0
        while next_freeze is not None or next_log is not None:
            if max_ticks is not None and ticks >= max_ticks:
                break
            wake = min(t for t in (next_freeze, next_log) if t is not None)
            self._sleep(max(0.0, wake - self._monotonic()))
            now = self._monotonic()
            if next_freeze is not None and now >= next_freeze:
                t = self._perf_counter()
                self._freeze_fn()
                self.freezes += 1
                logger.info(
                    "EngineCore gc: freeze #%d (%.3f s), rss %.2f GiB",
                    self.freezes,
                    self._perf_counter() - t,
                    _rss_gib(),
                )
                done = self._monotonic()
                next_freeze = (
                    done + cfg.freeze_every_s if cfg.freeze_every_s > 0 else None
                )
                now = done
            if next_log is not None and now >= next_log and self.stats is not None:
                logger.info(
                    format_line(now - last_log, self.stats.take(), self.freezes)
                )
                last_log = now
                next_log = now + cfg.log_s
            ticks += 1


def install(vllm_config: Any) -> EngineGCConfig | None:
    """Install EngineCore GC control once per process; no-op unless configured."""
    global _INSTALLED
    additional_config = (
        vllm_config.additional_config if vllm_config is not None else None
    )
    cfg = parse_config(additional_config)
    if cfg is None or _INSTALLED:
        return None
    _INSTALLED = True
    if cfg.gen2_threshold:
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, cfg.gen2_threshold)
    stats: GCStats | None = None
    if cfg.log_s > 0:
        stats = GCStats()
        gc.callbacks.append(stats.callback)
    if cfg.untrack_tokens:
        _install_untrack_tokens()
    if cfg.freezes or cfg.log_s > 0:
        threading.Thread(
            target=_Runner(cfg, stats).run, name="engine-gc", daemon=True
        ).start()
    logger.info(
        "EngineCore gc control installed: %s, thresholds %s", cfg, gc.get_threshold()
    )
    return cfg


def patch_engine_core_for_engine_gc(vllm_config: Any) -> EngineGCConfig | None:
    """Validate ``additional_config["engine_gc"]`` up front and arm it after
    ``EngineCore.__init__`` finishes (post-worker-spawn, post-warmup)."""
    additional_config = (
        vllm_config.additional_config if vllm_config is not None else None
    )
    cfg = parse_config(additional_config)
    if cfg is None:
        return None
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_engine_gc_patch", False):
        return cfg
    orig_init = EngineCore.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        install(self.vllm_config)

    EngineCore.__init__ = __init__  # type: ignore[method-assign]
    EngineCore._tpu_engine_gc_patch = True  # type: ignore[attr-defined]
    return cfg
