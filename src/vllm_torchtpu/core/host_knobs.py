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
"""q38 D1e (RBPAR port): the decode loop's gen-0 GC knob (default off).

The GC part of the private branch's ``core/host_knobs.py`` (a port of IX's
track-3 host trims, Qwen3.5 lane, credited). It changes no device work; it
only changes how often CPython's cyclic collector runs, which shows up as
random 1-2.5 ms host stalls on one rank (levers/decode.md D1e).

* ``VLLM_TPU_HOST_GC=threshold``: after ``VLLM_TPU_HOST_GC_AFTER`` steps (500),
  raise the gen-0 threshold to ``VLLM_TPU_HOST_GC_GEN0`` (50000). Gens 1 and 2
  keep their thresholds, so this composes with ``VLLM_TPU_GC_WORKER`` (which
  sets gen 2) and ``VLLM_TPU_GC_AT_WAITS``.
* ``VLLM_TPU_HOST_GC=freeze``: the same, after a one-shot
  ``gc.collect(); gc.freeze()``.

Not ported: the private ``VLLM_TPU_HOST_SWITCH_US`` (this tree's
``VLLM_TPU_GIL_SWITCH_INTERVAL_US`` is the same ``sys.setswitchinterval``) and
the in-process A/B windows (``VLLM_TPU_HOST_AB_PERIOD_MS``, measurement only).

Applied per step from both runners' ``execute_model`` (worker) and from the
engine core's ``schedule``; each process counts its own steps. Each process
logs its GC pauses per generation every 20 s on a ``Host knobs GC (q38 D1e)``
line. Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Read at import; tests set the module globals and call _resolve().
GC_MODE = (envs.VLLM_TPU_HOST_GC or "").strip().lower()
GC_AFTER = int(envs.VLLM_TPU_HOST_GC_AFTER)
GC_GEN0 = int(envs.VLLM_TPU_HOST_GC_GEN0)
MODES = ("freeze", "threshold")
_OFF = ("", "0", "off", "false", "none")
ENABLED = False


def _resolve() -> None:
    global ENABLED
    if GC_MODE not in MODES and GC_MODE not in _OFF:
        raise ValueError(
            f"VLLM_TPU_HOST_GC={GC_MODE!r}: expected one of {MODES}, or unset / 0"
        )
    ENABLED = GC_MODE in MODES


_resolve()

_state: dict[str, Any] = {}
_gc = {"t0": 0, "ms": [0.0, 0.0, 0.0], "n": [0, 0, 0], "hooked": False}
_GC_LOG_NS = 20_000_000_000


def _reset_for_tests() -> None:
    _state.clear()
    _state.update(n=0, applied=False, gc_ready=False, steps=0, gc_log_t=None)
    _gc.update(ms=[0.0, 0.0, 0.0], n=[0, 0, 0])


_reset_for_tests()


def _gc_cb(phase: str, info: dict) -> None:
    if phase == "start":
        _gc["t0"] = time.perf_counter_ns()
    elif _gc["t0"]:
        g = min(int(info.get("generation", 0)), 2)
        _gc["ms"][g] += (time.perf_counter_ns() - _gc["t0"]) / 1e6
        _gc["n"][g] += 1
        _gc["t0"] = 0


def on_step(role: str) -> None:
    """Cheap per-step hook; callers guard it with ``ENABLED``."""
    _state["n"] += 1
    _state["steps"] += 1
    if not _state["applied"]:
        _state["applied"] = True
        if not _gc["hooked"]:
            gc.callbacks.append(_gc_cb)
            _gc["hooked"] = True
        logger.info(
            "Host knobs (q38 D1e): role=%s gc=%s after=%d gen0=%d (pid %d)",
            role, GC_MODE, GC_AFTER, GC_GEN0, os.getpid(),
        )
    if not _state["gc_ready"] and _state["n"] >= GC_AFTER:
        if GC_MODE == "freeze":
            gc.collect()
            gc.freeze()
            logger.info(
                "Host knobs (q38 D1e): role=%s gc.freeze froze %d objects after %d steps",
                role, gc.get_freeze_count(), _state["n"],
            )
        _, g1, g2 = gc.get_threshold()
        gc.set_threshold(GC_GEN0, g1, g2)
        _state["gc_ready"] = True
        logger.info(
            "Host knobs (q38 D1e): role=%s gen-0 threshold %d after %d steps "
            "(thresholds now %s)",
            role, GC_GEN0, _state["n"], gc.get_threshold(),
        )
    _gc_line(role)


def _gc_line(role: str) -> None:
    """This process's GC pauses per generation, every 20 s."""
    now = time.time_ns()
    if _state["gc_log_t"] is None:
        _state["gc_log_t"] = now
        return
    if now - _state["gc_log_t"] < _GC_LOG_NS:
        return
    logger.info(
        "Host knobs GC (q38 D1e): role=%s steps=%d secs=%.1f gc_ms=%s gc_n=%s",
        role, _state["steps"], (now - _state["gc_log_t"]) / 1e9,
        [round(x, 3) for x in _gc["ms"]], list(_gc["n"]),
    )
    _state["gc_log_t"], _state["steps"] = now, 0
    _gc.update(ms=[0.0, 0.0, 0.0], n=[0, 0, 0])


def install_engine_core(core: Any) -> bool:
    """Wrap one engine core's ``scheduler.schedule`` (instance attribute only)."""
    sched = getattr(core, "scheduler", None)
    if sched is None or getattr(sched.schedule, "_q38_host_knobs", False):
        return False
    orig = sched.schedule

    def schedule(*args, **kwargs):
        on_step("engine_core")
        return orig(*args, **kwargs)

    schedule._q38_host_knobs = True  # type: ignore[attr-defined]
    schedule.__wrapped__ = orig  # type: ignore[attr-defined]
    sched.schedule = schedule
    return True


def patch_engine_core_for_host_knobs() -> None:
    """Install the engine-core hook when each engine core finishes __init__.
    Registered for the engine_core stage (patch_registry.py); idempotent; a
    no-op unless VLLM_TPU_HOST_GC is set."""
    if not ENABLED:
        return
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_q38_host_knobs_patch", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            install_engine_core(self)
        except Exception:  # an optimisation must never stop the engine
            logger.exception(
                "Host knobs: engine-core install failed; continuing without them"
            )

    __init__.__wrapped__ = orig_init  # type: ignore[attr-defined]
    EngineCore.__init__ = __init__
    EngineCore._q38_host_knobs_patch = True
