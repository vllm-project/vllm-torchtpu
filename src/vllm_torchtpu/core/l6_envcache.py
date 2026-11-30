# SPDX-License-Identifier: Apache-2.0
"""Wave 20 pure-host L6 lever ``envcache`` (VLLM_TPU_L6_ENVS_CACHE): memoize
``vllm_torchtpu.envs`` reads in the worker.

vLLM caches its own ``vllm.envs`` lookups in every worker after init
(``multiproc_executor.py`` calls ``enable_envs_cache()``), but nothing calls
``vllm_torchtpu.envs.enable_envs_cache()``, so every ``envs.VLLM_TPU_*`` read
on the per-step host path re-runs its parser over ``os.environ``. This lever
swaps the plugin env module's ``__getattr__`` for a memoising copy while on
and restores the raw hook when off (clearing the cache).

``VLLM_TPU_L6_ENVS_CACHE_CHECK=N`` re-reads every cached name through the raw
parser every N steps, counts mismatches, and clears the cache on any mismatch.
"""

from __future__ import annotations

import os

from vllm_torchtpu import envs as _envs
from vllm_torchtpu.logger import init_logger

from . import l6_ab

logger = init_logger(__name__)

LEVER = "envcache"
_RAW = _envs.__dict__["__getattr__"]
_cache: dict[str, object] = {}
_CHECK: list[int | None] = [None]
_state: dict = {"cached": False, "applied": False, "check_steps": 0, "checked": 0, "mismatch": 0}


def _check_every() -> int:
    v = _CHECK[0]
    if v is None:
        raw = os.environ.get("VLLM_TPU_L6_ENVS_CACHE_CHECK", "").strip()
        v = int(raw) if raw else 0
        if v < 0:
            raise ValueError(f"VLLM_TPU_L6_ENVS_CACHE_CHECK must be >= 0, got {v}")
        _CHECK[0] = v
    return v if l6_ab.check_allowed() else 0


def _CACHED(name: str):
    try:
        return _cache[name]
    except KeyError:
        value = _RAW(name)
        _cache[name] = value
        return value


def check_now() -> int:
    """Re-read every cached name through the raw parser; on any difference
    drop the whole cache. Returns the number of mismatching names."""
    bad = [k for k, v in list(_cache.items()) if _RAW(k) != v]
    _state["checked"] += len(_cache)
    if bad:
        _state["mismatch"] += len(bad)
        logger.warning(
            "q38 L6 envcache CHECK mismatch on %s; cache cleared",
            ",".join(sorted(bad)[:8]),
        )
        _cache.clear()
    return len(bad)


def apply(cached: bool) -> None:
    """Switch the plugin env module between cached and raw lookups."""
    if _state["applied"] and _state["cached"] == cached:
        return
    if not cached:
        _cache.clear()
    _envs.__getattr__ = _CACHED if cached else _RAW
    if cached != _state["cached"] or not _state["applied"]:
        logger.info(
            "q38 L6 envcache: plugin env reads %s (pid %d)",
            "cached" if cached else "uncached",
            os.getpid(),
        )
    _state["cached"] = cached
    _state["applied"] = True


def on_step() -> None:
    """Per-step hook from the worker's execute_model, after l6_ab.begin_step()."""
    if not (l6_ab.ACTIVE or _state["applied"]):
        return
    want = l6_ab.on(LEVER)
    apply(want)
    if want:
        l6_ab.note(LEVER, "steps")
        every = _check_every()
        if every > 0:
            _state["check_steps"] += 1
            if _state["check_steps"] >= every:
                _state["check_steps"] = 0
                l6_ab.note(LEVER, "checked", len(_cache))
                l6_ab.note(LEVER, "mismatch", check_now())


def restore() -> None:
    """Put the module's original hook back and reset state (for tests)."""
    _cache.clear()
    _envs.__getattr__ = _RAW
    _CHECK[0] = None
    _state.update(cached=False, applied=False, check_steps=0, checked=0, mismatch=0)
