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
"""Engine-core stall probe and serving-time GC freeze (host only).

``VLLM_TPU_EC_STALL_LOG_MS=<ms>`` times the engine core's busy-loop pieces:
``schedule`` (scheduler.schedule), ``dispatch`` (execute_model /
sample_tokens calls), ``update`` (scheduler.update_from_output: output
processing, spec bookkeeping), ``kv_offload`` (the scheduler's KV connector
hooks, inside schedule / update), ``input`` (client requests: add / abort,
block hashing), ``post_step``, ``step_wait`` (the rest of a step: waiting on
the workers' result), ``loop_gap`` (time between steps outside them) and
``gc<N>`` (each collection of generation N, via ``gc.callbacks``). One log
line per event above the threshold, and every 60 s a summary of every cause
(calls, total ms, events above the threshold, max ms).

``VLLM_TPU_EC_GC_FREEZE=1``: the engine core re-freezes its heap every
``VLLM_TPU_EC_GC_REFREEZE_S`` seconds of serving (a young-generation
collection, then ``gc.freeze()``), so the full collections no longer scan
the request / block-hash objects that serving keeps alive. vLLM already
freezes the startup heap of the engine core (``EngineCore.__init__``) and of
the workers (``compile_or_warm_up_model``). ``VLLM_TPU_EC_GC_THRESHOLD``
(``"g0,g1,g2"``) optionally sets ``gc.set_threshold`` in the engine core.
"""

import collections
import functools
import gc
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_SUMMARY_S = 60.0


class StallProbe:
    """Per-cause timers; logs events above `threshold_ms` and a periodic summary."""

    def __init__(self, threshold_ms: float, clock=time.perf_counter, log=None):
        self.threshold_ms = threshold_ms
        self.clock = clock
        self.log = log or logger.info
        self.calls: collections.Counter = collections.Counter()
        self.total_ms: collections.Counter = collections.Counter()
        self.slow: collections.Counter = collections.Counter()
        self.max_ms: dict[str, float] = {}
        self.depth = 0
        self.last_summary = clock()
        self.gc_start: float | None = None

    def record(self, cause: str, ms: float, detail: str = "") -> None:
        self.calls[cause] += 1
        self.total_ms[cause] += ms
        if ms > self.max_ms.get(cause, 0.0):
            self.max_ms[cause] = ms
        if ms >= self.threshold_ms:
            self.slow[cause] += 1
            self.log("EC_STALL cause=%s ms=%.1f%s", cause, ms, detail)

    def maybe_summary(self) -> None:
        now = self.clock()
        if now - self.last_summary < _SUMMARY_S:
            return
        span = now - self.last_summary
        self.last_summary = now
        parts = [
            f"{c}:n={self.calls[c]},ms={self.total_ms[c]:.0f},slow={self.slow[c]},max={self.max_ms.get(c, 0.0):.1f}"
            for c in sorted(self.total_ms, key=lambda k: -self.total_ms[k])
        ]
        self.log("EC_STALL_SUMMARY %.0fs %s", span, " ".join(parts))
        self.calls.clear()
        self.total_ms.clear()
        self.slow.clear()
        self.max_ms.clear()

    def wrap(self, cause: str, fn):
        """`fn` timed as `cause` (nested wrapped calls are timed too)."""

        @functools.wraps(fn)
        def timed(*args, **kwargs):
            t0 = self.clock()
            try:
                return fn(*args, **kwargs)
            finally:
                self.record(cause, (self.clock() - t0) * 1e3)

        timed._ec_stall_wrapped = True  # type: ignore[attr-defined]
        return timed

    def gc_callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self.gc_start = self.clock()
        elif phase == "stop" and self.gc_start is not None:
            ms = (self.clock() - self.gc_start) * 1e3
            self.gc_start = None
            self.record(
                f"gc{info.get('generation', '?')}",
                ms,
                f" collected={info.get('collected', '?')}",
            )


class GcRefreezer:
    """Re-freezes the heap every `period_s` seconds (young collection first)."""

    def __init__(self, period_s: float, clock=time.monotonic):
        self.period_s = period_s
        self.clock = clock
        self.last = clock()
        self.count = 0

    def maybe_refreeze(self) -> bool:
        now = self.clock()
        if self.period_s <= 0 or now - self.last < self.period_s:
            return False
        self.last = now
        gc.collect(1)
        gc.freeze()
        self.count += 1
        if self.count == 1 or self.count % 20 == 0:
            logger.info(
                "VLLM_TPU_EC_GC_FREEZE: refreeze #%d, %d objects frozen.",
                self.count,
                gc.get_freeze_count(),
            )
        return True


def parse_threshold(spec: str) -> tuple[int, ...] | None:
    if not spec:
        return None
    vals = tuple(int(x) for x in spec.replace("+", ",").split(",") if x.strip())
    if not 1 <= len(vals) <= 3 or any(v < 0 for v in vals):
        raise ValueError(f"VLLM_TPU_EC_GC_THRESHOLD: want 'g0[,g1[,g2]]', got {spec!r}")
    return vals


def _wrap_attr(obj: Any, name: str, probe: StallProbe, cause: str) -> None:
    fn = getattr(obj, name, None)
    if fn is None or getattr(fn, "_ec_stall_wrapped", False):
        return
    setattr(obj, name, probe.wrap(cause, fn))


def _instrument_instance(core: Any, probe: StallProbe) -> None:
    sched = getattr(core, "scheduler", None)
    if sched is not None:
        _wrap_attr(sched, "schedule", probe, "schedule")
        _wrap_attr(sched, "update_from_output", probe, "update")
        conn = getattr(sched, "connector", None)
        if conn is not None:
            for name in ("build_connector_meta", "update_connector_output", "request_finished"):
                _wrap_attr(conn, name, probe, "kv_offload")
    ex = getattr(core, "model_executor", None)
    if ex is not None:
        _wrap_attr(ex, "execute_model", probe, "dispatch")
        _wrap_attr(ex, "sample_tokens", probe, "dispatch")


def patch_engine_core_for_stall_probe(vllm_config: Any = None) -> bool:
    """Install the probe / GC refreeze on EngineCoreProc (engine-core process only)."""
    threshold = envs.VLLM_TPU_EC_STALL_LOG_MS
    freeze = envs.VLLM_TPU_EC_GC_FREEZE
    gc_threshold = parse_threshold(envs.VLLM_TPU_EC_GC_THRESHOLD)
    if not threshold and not freeze and gc_threshold is None:
        return False
    from vllm.v1.engine.core import EngineCoreProc

    if getattr(EngineCoreProc, "_tpu_ec_stall_patched", False):
        return True
    EngineCoreProc._tpu_ec_stall_patched = True
    probe = StallProbe(threshold) if threshold else None
    refreezer = GcRefreezer(envs.VLLM_TPU_EC_GC_REFREEZE_S) if freeze else None
    if gc_threshold is not None:
        gc.set_threshold(*gc_threshold)
        logger.info("VLLM_TPU_EC_GC_THRESHOLD: gc thresholds %s.", gc.get_threshold())
    if probe is not None:
        gc.callbacks.append(probe.gc_callback)
        logger.info(
            "VLLM_TPU_EC_STALL_LOG_MS=%s: engine-core stall probe on (EC_STALL lines).",
            threshold,
        )
    if refreezer is not None:
        logger.info(
            "VLLM_TPU_EC_GC_FREEZE=1: engine-core heap refrozen every %.0f s.",
            refreezer.period_s,
        )

    orig_step = EngineCoreProc._process_engine_step
    orig_input = EngineCoreProc._handle_client_request
    orig_post = EngineCoreProc.post_step
    state = {"last_end": None, "inst": False}

    def _process_engine_step(self):
        if probe is None:
            out = orig_step(self)
            if refreezer is not None:
                refreezer.maybe_refreeze()
            return out
        if not state["inst"]:
            state["inst"] = True
            _instrument_instance(self, probe)
        t0 = probe.clock()
        if state["last_end"] is not None:
            probe.record("loop_gap", (t0 - state["last_end"]) * 1e3)
        before = sum(probe.total_ms[c] for c in ("schedule", "dispatch", "update", "post_step"))
        out = orig_step(self)
        t1 = probe.clock()
        inner = sum(probe.total_ms[c] for c in ("schedule", "dispatch", "update", "post_step")) - before
        probe.record("step_wait", max(0.0, (t1 - t0) * 1e3 - inner))
        if refreezer is not None:
            t2 = probe.clock()
            if refreezer.maybe_refreeze():
                probe.record("refreeze", (probe.clock() - t2) * 1e3)
        probe.maybe_summary()
        state["last_end"] = probe.clock()
        return out

    EngineCoreProc._process_engine_step = _process_engine_step
    if probe is not None:
        EngineCoreProc._handle_client_request = probe.wrap("input", orig_input)
        EngineCoreProc.post_step = probe.wrap("post_step", orig_post)
    return True
