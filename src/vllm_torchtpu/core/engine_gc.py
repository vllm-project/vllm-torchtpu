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
"""EngineCore & Worker garbage-collector control: ``additional_config["engine_gc"]``
and ``additional_config["worker_gc"]``.

vLLM freezes the startup heap once (``freeze_gc_heap``), but the objects
created while serving (block and host-pool metadata, requests) stay in the
collected generations. With millions of them a gen-2 collection stops the
EngineCore thread for seconds, and with PP that drains the pipeline.

Keeping CPython's default ``(700, 10)`` gen0/gen1 thresholds also causes
frequent gen0/gen1 pauses under active request/block heaps. When ``engine_gc``
is active with ``freezes`` or ``gen2_threshold > 0``, this module raises
gen0/gen1 thresholds to serving defaults (overridable via
``gen0_threshold``/``gen1_threshold``), avoids calling ``gc.get_freeze_count()``
unless ``count_frozen`` is explicitly enabled, and applies the tuned thresholds
(or full periodic ``worker_gc`` control) to TPUWorker processes via
``install_worker()``.

Keys (all optional; without the key nothing is installed):

    freeze_after_s: first ``gc.freeze()`` this many seconds after install
        (0 = no one-shot freeze unless ``freeze_every_s`` is set).
    freeze_every_s: then freeze again every this many seconds (0 = never).
        By default each freeze collects gens 0-1 first so short-lived cyclic
        garbage is not frozen; set ``freeze_collect_gen`` or
        ``re_freeze_collect_gen`` to ``-1`` (skip ``gc.collect`` for O(1)
        ``gc.freeze()``) or ``0`` (gen 0 only). Frozen objects are still freed
        by refcount; only cyclic garbage among them is kept.
    freeze_collect_gen: generation passed to ``gc.collect()`` before the first
        (and by default every) ``gc.freeze()``: ``-1`` skips ``gc.collect()``,
        ``0`` collects gen 0, ``1`` (default) collects gens 0-1, ``2`` collects
        all generations.
    re_freeze_collect_gen: optional generation override for subsequent periodic
        freezes (freeze #2, #3, ...). ``None`` (default) reuses
        ``freeze_collect_gen``.
    gen0_threshold: ``gc.set_threshold(gen0_threshold, ...)`` (0 = auto-raise
        to ``DEFAULT_GEN0_THRESHOLD`` when ``freezes`` or ``gen2_threshold > 0``,
        otherwise keep current).
    gen1_threshold: ``gc.set_threshold(..., gen1_threshold, ...)`` (0 =
        auto-raise to ``DEFAULT_GEN1_THRESHOLD`` when ``freezes`` or
        ``gen2_threshold > 0``, otherwise keep current).
    gen2_threshold: ``gc.set_threshold(t0, t1, gen2_threshold)`` (0 = keep).
    untrack_tokens: once ``EngineCore.preprocess_add_request`` has prepared a
        request, take its prompt and all-token int lists out of the cyclic
        GC (``PyObject_GC_UnTrack``), so no collection ever traverses them.
    log_s: one summary line every this many seconds (0 = off): collections
        and pause time per generation, process RSS.
    count_frozen: if True, include ``gc.get_freeze_count()`` in periodic logs
        (default False because traversing frozen objects holds the GIL).
    apply_to_workers: if True (default), ``install_worker()`` applies the
        computed ``(t0, t1, t2)`` thresholds to worker processes right after
        ``freeze_gc_heap()`` without spawning worker threads or callbacks.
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
from vllm_torchtpu.runner.utils import ENGINE_GC_KEY, WORKER_GC_KEY

logger = init_logger(__name__)

DEFAULT_GEN0_THRESHOLD = 50_000
DEFAULT_GEN1_THRESHOLD = 50
_INSTALLED = False


@dataclass(frozen=True)
class EngineGCConfig:
    freeze_after_s: float = 0.0
    freeze_every_s: float = 0.0
    freeze_collect_gen: int = 1
    re_freeze_collect_gen: int | None = None
    gen0_threshold: int = 0
    gen1_threshold: int = 0
    gen2_threshold: int = 0
    log_s: float = 60.0
    count_frozen: bool = False
    apply_to_workers: bool = True
    untrack_tokens: bool = False

    @property
    def freezes(self) -> bool:
        return self.freeze_after_s > 0 or self.freeze_every_s > 0


def _parse_nonneg_float(
    raw: Mapping[str, Any], key: str, default: float, section: str = ENGINE_GC_KEY
) -> float:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"{section}.{key} must be a finite non-negative number, got {val!r}"
        )
    out = float(val)
    if not math.isfinite(out) or out < 0:
        raise ValueError(
            f"{section}.{key} must be a finite non-negative number, got {val!r}"
        )
    return out


def _parse_nonneg_int(
    raw: Mapping[str, Any], key: str, default: int, section: str = ENGINE_GC_KEY
) -> int:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{section}.{key} must be a non-negative int, got {val!r}")
    return val


def _parse_collect_gen(
    raw: Mapping[str, Any],
    key: str,
    default: int | None,
    section: str = ENGINE_GC_KEY,
) -> int | None:
    val = raw.get(key, default)
    if val is None and default is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val not in (-1, 0, 1, 2):
        raise ValueError(
            f"{section}.{key} must be an int in {{-1, 0, 1, 2}}, got {val!r}"
        )
    return val


def _parse_bool(
    raw: Mapping[str, Any], key: str, default: bool, section: str = ENGINE_GC_KEY
) -> bool:
    val = raw.get(key, default)
    if not isinstance(val, bool):
        raise ValueError(f"{section}.{key} must be a bool, got {val!r}")
    return val


def parse_config(
    additional_config: Any, key: str = ENGINE_GC_KEY
) -> EngineGCConfig | None:
    if not isinstance(additional_config, Mapping):
        return None
    raw = additional_config.get(key)
    if raw is None or raw is False:
        return None
    if raw is True:
        return EngineGCConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{key} must be a bool or a dict, got {raw!r}")
    allowed = set(EngineGCConfig.__dataclass_fields__)
    if key == WORKER_GC_KEY:
        allowed.discard("untrack_tokens")
        allowed.discard("apply_to_workers")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {key} keys: {sorted(unknown)}")
    freeze_collect_gen = _parse_collect_gen(raw, "freeze_collect_gen", 1, section=key)
    assert freeze_collect_gen is not None
    return EngineGCConfig(
        freeze_after_s=_parse_nonneg_float(raw, "freeze_after_s", 0.0, section=key),
        freeze_every_s=_parse_nonneg_float(raw, "freeze_every_s", 0.0, section=key),
        freeze_collect_gen=freeze_collect_gen,
        re_freeze_collect_gen=_parse_collect_gen(
            raw, "re_freeze_collect_gen", None, section=key
        ),
        gen0_threshold=_parse_nonneg_int(raw, "gen0_threshold", 0, section=key),
        gen1_threshold=_parse_nonneg_int(raw, "gen1_threshold", 0, section=key),
        gen2_threshold=_parse_nonneg_int(raw, "gen2_threshold", 0, section=key),
        log_s=_parse_nonneg_float(raw, "log_s", 60.0, section=key),
        count_frozen=_parse_bool(raw, "count_frozen", False, section=key),
        apply_to_workers=_parse_bool(raw, "apply_to_workers", True, section=key),
        untrack_tokens=_parse_bool(raw, "untrack_tokens", False, section=key),
    )


def effective_thresholds(
    cfg: EngineGCConfig, current: tuple[int, int, int] | None = None
) -> tuple[int, int, int]:
    """Compute target ``(t0, t1, t2)`` GC thresholds for ``cfg``."""
    t0, t1, t2 = gc.get_threshold() if current is None else current
    auto_raise = cfg.freezes or cfg.gen2_threshold > 0
    if cfg.gen0_threshold > 0:
        new_t0 = cfg.gen0_threshold
    elif auto_raise:
        new_t0 = max(t0, DEFAULT_GEN0_THRESHOLD)
    else:
        new_t0 = t0

    if cfg.gen1_threshold > 0:
        new_t1 = cfg.gen1_threshold
    elif auto_raise:
        new_t1 = max(t1, DEFAULT_GEN1_THRESHOLD)
    else:
        new_t1 = t1

    new_t2 = cfg.gen2_threshold if cfg.gen2_threshold > 0 else t2
    return (new_t0, new_t1, new_t2)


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


def format_line(
    period_s: float,
    stats,
    freezes: int,
    who: str = "EngineCore",
    *,
    frozen: int | None = None,
) -> str:
    n, tot, mx = stats
    gens = " | ".join(
        f"gen{g} {n[g]} ({tot[g]:.2f} s, max {mx[g]:.2f} s)" for g in (2, 1, 0)
    )
    frozen_part = (
        f"frozen {frozen} (freezes {freezes})"
        if frozen is not None
        else f"freezes {freezes}"
    )
    return (
        f"{who} gc ({period_s:.0f} s): {gens} | {frozen_part} "
        f"| counts {gc.get_count()} thresholds {gc.get_threshold()} "
        f"| rss {_rss_gib():.2f} GiB"
    )


def freeze_now(collect_gen: int = 1) -> None:
    if isinstance(collect_gen, bool) or collect_gen not in (-1, 0, 1, 2):
        raise ValueError(
            f"collect_gen must be an int in {{-1, 0, 1, 2}}, got {collect_gen!r}"
        )
    if collect_gen >= 0:
        gc.collect(collect_gen)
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
        who: str = "EngineCore",
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        freeze_fn: Callable[..., None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.stats = stats
        self.who = who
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
                collect_gen = (
                    cfg.freeze_collect_gen
                    if self.freezes == 0 or cfg.re_freeze_collect_gen is None
                    else cfg.re_freeze_collect_gen
                )
                counts_before = gc.get_count()
                t = self._perf_counter()
                if self._freeze_fn is not None:
                    self._freeze_fn()
                else:
                    freeze_now(collect_gen=collect_gen)
                self.freezes += 1
                elapsed = self._perf_counter() - t
                if cfg.count_frozen:
                    logger.info(
                        "%s gc: freeze #%d (%.3f s, collect_gen=%d), "
                        "frozen %d, counts_before %s, rss %.2f GiB",
                        self.who,
                        self.freezes,
                        elapsed,
                        collect_gen,
                        gc.get_freeze_count(),
                        counts_before,
                        _rss_gib(),
                    )
                else:
                    logger.info(
                        "%s gc: freeze #%d (%.3f s, collect_gen=%d), "
                        "counts_before %s, rss %.2f GiB",
                        self.who,
                        self.freezes,
                        elapsed,
                        collect_gen,
                        counts_before,
                        _rss_gib(),
                    )
                done = self._monotonic()
                next_freeze = (
                    done + cfg.freeze_every_s if cfg.freeze_every_s > 0 else None
                )
                now = done
            if next_log is not None and now >= next_log and self.stats is not None:
                frozen = gc.get_freeze_count() if cfg.count_frozen else None
                logger.info(
                    format_line(
                        now - last_log,
                        self.stats.take(),
                        self.freezes,
                        self.who,
                        frozen=frozen,
                    )
                )
                last_log = now
                next_log = now + cfg.log_s
            ticks += 1


def _start(cfg: EngineGCConfig, who: str, thread_name: str) -> None:
    before = gc.get_threshold()
    target = effective_thresholds(cfg, before)
    if target != before:
        gc.set_threshold(*target)
    stats: GCStats | None = None
    if cfg.log_s > 0:
        stats = GCStats()
        gc.callbacks.append(stats.callback)
    if cfg.freezes or cfg.log_s > 0:
        threading.Thread(
            target=_Runner(cfg, stats, who=who).run,
            name=thread_name,
            daemon=True,
        ).start()
    logger.info(
        "%s gc control installed: %s, thresholds %s", who, cfg, gc.get_threshold()
    )


def install(vllm_config: Any) -> EngineGCConfig | None:
    """Install EngineCore GC control once per process; no-op unless configured."""
    global _INSTALLED
    additional_config = (
        vllm_config.additional_config if vllm_config is not None else None
    )
    cfg = parse_config(additional_config)
    if cfg is None:
        return None
    if cfg.untrack_tokens:
        _install_untrack_tokens()
    if _INSTALLED:
        return None
    _INSTALLED = True
    _start(cfg, "EngineCore", "engine-gc")
    return cfg


def install_worker(vllm_config: Any, rank: int | None = None) -> EngineGCConfig | None:
    """TPUWorker-process entry after freeze_gc_heap.

    If ``additional_config["worker_gc"]`` is set, installs periodic worker
    freeze/logging GC control on this rank. Otherwise falls back to applying
    ``engine_gc`` tuned thresholds when ``apply_to_workers=True`` without
    spawning a thread.
    """
    global _INSTALLED
    additional_config = (
        vllm_config.additional_config if vllm_config is not None else None
    )
    worker_cfg = parse_config(additional_config, WORKER_GC_KEY)
    if worker_cfg is not None:
        if _INSTALLED:
            return None
        _INSTALLED = True
        who = f"Worker {rank}" if rank is not None else "Worker"
        _start(worker_cfg, who, "worker-gc")
        return worker_cfg
    cfg = parse_config(additional_config, ENGINE_GC_KEY)
    if cfg is None or not cfg.apply_to_workers:
        return None
    before = gc.get_threshold()
    target = effective_thresholds(cfg, before)
    if target != before:
        gc.set_threshold(*target)
    logger.info(
        "Worker gc thresholds updated: %s -> %s (engine_gc=%s)",
        before,
        gc.get_threshold(),
        cfg,
    )
    return cfg


def patch_engine_core_for_engine_gc(vllm_config: Any) -> EngineGCConfig | None:
    """Validate ``additional_config["engine_gc"]`` up front and arm it after
    ``EngineCore.__init__`` finishes (post-worker-spawn, post-warmup)."""
    additional_config = (
        vllm_config.additional_config if vllm_config is not None else None
    )
    # Validate worker_gc upfront so invalid config fails fast before compilation.
    parse_config(additional_config, WORKER_GC_KEY)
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
