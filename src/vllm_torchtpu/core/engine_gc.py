# SPDX-License-Identifier: Apache-2.0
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
import gc
import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("vllm." + __name__)

ENGINE_GC_KEY = "engine_gc"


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


def parse_config(additional_config: Mapping | None) -> EngineGCConfig | None:
    if not additional_config:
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
    cfg = EngineGCConfig(
        freeze_after_s=float(raw.get("freeze_after_s", 0.0)),
        freeze_every_s=float(raw.get("freeze_every_s", 0.0)),
        gen2_threshold=int(raw.get("gen2_threshold", 0)),
        log_s=float(raw.get("log_s", 60.0)),
        untrack_tokens=raw.get("untrack_tokens", False),
    )
    if not isinstance(cfg.untrack_tokens, bool):
        raise ValueError(f"{ENGINE_GC_KEY}.untrack_tokens must be a bool")
    if min(cfg.freeze_after_s, cfg.freeze_every_s, cfg.log_s) < 0 or cfg.gen2_threshold < 0:
        raise ValueError(f"{ENGINE_GC_KEY} values must be >= 0")
    return cfg


def _rss_gib() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError, IndexError):
        return -1.0


class GCStats:
    """Per-generation collection count, total and max pause (gc.callbacks)."""

    def __init__(self, clock=time.perf_counter) -> None:
        self._clock = clock
        self._t0 = 0.0
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.n = [0, 0, 0]
        self.total = [0.0, 0.0, 0.0]
        self.max = [0.0, 0.0, 0.0]

    def callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t0 = self._clock()
            return
        g = min(int(info.get("generation", 0)), 2)
        d = self._clock() - self._t0
        self.n[g] += 1
        self.total[g] += d
        self.max[g] = max(self.max[g], d)

    def take(self) -> tuple[list[int], list[float], list[float]]:
        with self.lock:
            out = (self.n, self.total, self.max)
            self.reset()
        return out


def format_line(period_s: float, stats, freezes: int) -> str:
    n, tot, mx = stats
    gens = " | ".join(f"gen{g} {n[g]} ({tot[g]:.2f} s, max {mx[g]:.2f} s)" for g in (2, 1, 0))
    return (
        f"EngineCore gc ({period_s:.0f} s): {gens} | freezes {freezes} "
        f"| counts {gc.get_count()} thresholds {gc.get_threshold()} "
        f"| rss {_rss_gib():.2f} GiB"
    )


def freeze_now() -> None:
    gc.collect(1)
    gc.freeze()


_gc_untrack = ctypes.pythonapi.PyObject_GC_UnTrack  # holds the GIL (PyDLL)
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

    def wrapped(engine_core, request):
        req, wave = preprocess_add_request(engine_core, request)
        untrack_token_lists(req)
        return req, wave

    EngineCore.preprocess_add_request = wrapped
    EngineCore._tpu_untrack_tokens = True


class _Runner:
    def __init__(self, cfg: EngineGCConfig, stats: GCStats) -> None:
        self.cfg = cfg
        self.stats = stats
        self.freezes = 0

    def run(self) -> None:
        cfg = self.cfg
        start = time.monotonic()
        next_freeze = start + (cfg.freeze_after_s or cfg.freeze_every_s) if cfg.freezes else None
        next_log = start + cfg.log_s if cfg.log_s > 0 else None
        last_log = start
        while next_freeze is not None or next_log is not None:
            wake = min(t for t in (next_freeze, next_log) if t is not None)
            time.sleep(max(0.0, wake - time.monotonic()))
            now = time.monotonic()
            if next_freeze is not None and now >= next_freeze:
                t = time.perf_counter()
                freeze_now()
                self.freezes += 1
                logger.info(
                    "EngineCore gc: freeze #%d (%.3f s), rss %.2f GiB",
                    self.freezes, time.perf_counter() - t, _rss_gib(),
                )
                next_freeze = now + cfg.freeze_every_s if cfg.freeze_every_s > 0 else None
            if next_log is not None and now >= next_log:
                logger.info(format_line(now - last_log, self.stats.take(), self.freezes))
                last_log = now
                next_log = now + cfg.log_s


def install(vllm_config: Any) -> EngineGCConfig | None:
    """EngineCore-process entry; no-op unless additional_config["engine_gc"]."""
    cfg = parse_config(getattr(vllm_config, "additional_config", None))
    if cfg is None:
        return None
    if cfg.gen2_threshold:
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, cfg.gen2_threshold)
    stats = GCStats()
    gc.callbacks.append(stats.callback)
    if cfg.untrack_tokens:
        _install_untrack_tokens()
    if cfg.freezes or cfg.log_s > 0:
        threading.Thread(target=_Runner(cfg, stats).run, name="engine-gc", daemon=True).start()
    logger.info("EngineCore gc control installed: %s, thresholds %s", cfg, gc.get_threshold())
    return cfg
