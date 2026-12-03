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
"""Gates new-request preprocessing into the engine core's token waits.

Controlled by ``VLLM_TPU_PREPROC_IN_WAIT=<ms>`` (0 = off, default: nothing
patched).

The engine core's input thread builds every new ``Request`` via
``EngineCore.preprocess_add_request``, hashing long prompts into prefix-cache
block hashes while holding the GIL. When that overlaps with the main thread's
``update_from_output`` / ``schedule`` path, main-thread step latency grows.

With this flag enabled:

* ``WINDOW`` opens once the main thread's message-queue wait has lasted
  ``OPEN_AFTER_NS`` or while it blocks on an empty input queue, and closes when
  the read returns (``SpinCondition.record_read``) or the queue yields an item.
* ``preprocess_add_request`` on the input thread waits for ``WINDOW`` and runs
  ``request_block_hasher`` in slices of ``CHUNK_TOKENS`` tokens, yielding the
  GIL for ``YIELD_S`` between slices and pausing if ``WINDOW`` closes.
* Total wait time per request is bounded by ``VLLM_TPU_PREPROC_IN_WAIT`` ms so
  requests can never starve, and the main thread never waits on the input
  thread so nothing can deadlock.

The finished ``Request`` holds the exact same block hashes and retains the
original ``_block_hasher``. Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# A message-queue wait opens the window once it has lasted this long.
OPEN_AFTER_NS = 500_000
# Prompt tokens hashed between two window checks.
CHUNK_TOKENS = 2048
# Sleep between slices to hand the GIL back to a waking main thread.
YIELD_S = 50e-6
LOG_EVERY = 500

_PATCH_FLAG = "_tpu_preproc_in_wait_patch"
_WAIT_START = "_tpu_preproc_wait_start_ns"
_MAIN = threading.main_thread()
WINDOW = threading.Event()

stats: dict[str, int] = {
    "requests": 0,
    "gated": 0,
    "waits": 0,
    "deferred_ns": 0,
    "budget_out": 0,
    "slices": 0,
}


def max_defer_ms() -> int:
    return envs.VLLM_TPU_PREPROC_IN_WAIT


def enabled() -> bool:
    return max_defer_ms() > 0


# --- main thread: the window -------------------------------------------------


def note_wait(cond: Any) -> None:
    """Open ``WINDOW`` once the main thread's wait has lasted ``OPEN_AFTER_NS``."""
    if threading.current_thread() is not _MAIN:
        return
    now = time.monotonic_ns()
    start = getattr(cond, _WAIT_START, 0)
    if not start:
        setattr(cond, _WAIT_START, now)
    elif now - start >= OPEN_AFTER_NS and not WINDOW.is_set():
        WINDOW.set()


def note_read(cond: Any) -> None:
    """Close ``WINDOW`` when the main thread's read completes."""
    if threading.current_thread() is not _MAIN:
        return
    setattr(cond, _WAIT_START, 0)
    WINDOW.clear()


def wrap_input_queue(q: Any) -> None:
    """Open ``WINDOW`` while the main thread blocks on an empty input queue."""
    if getattr(q.get, _PATCH_FLAG, False):
        return
    orig_get = q.get

    def get(block: bool = True, timeout: float | None = None) -> Any:
        if block and threading.current_thread() is _MAIN:
            WINDOW.set()
            try:
                return orig_get(block, timeout)
            finally:
                WINDOW.clear()
        return orig_get(block, timeout)

    setattr(get, _PATCH_FLAG, True)
    get.__dict__["__wrapped__"] = orig_get
    q.get = get


# --- input thread: the gated build -------------------------------------------


class Gate:
    """Per-request wait budget for ``WINDOW``."""

    def __init__(self, budget_ns: int) -> None:
        self.left = budget_ns
        self.waited = 0
        self.waits = 0

    def wait(self) -> None:
        if WINDOW.is_set() or self.left <= 0:
            return
        t0 = time.monotonic_ns()
        WINDOW.wait(self.left / 1e9)
        dt = time.monotonic_ns() - t0
        self.left -= dt
        self.waited += dt
        self.waits += 1

    def between_slices(self) -> None:
        time.sleep(YIELD_S)
        self.wait()


class _Capped:
    """Proxy exposing only ``num_tokens`` and accumulated ``block_hashes``."""

    __slots__ = ("_r", "block_hashes", "num_tokens")

    def __init__(self, request: Any, block_hashes: list[Any], num_tokens: int) -> None:
        object.__setattr__(self, "_r", request)
        object.__setattr__(self, "block_hashes", block_hashes)
        object.__setattr__(self, "num_tokens", num_tokens)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._r, name)


def sliced_hashes(real: Any, request: Any, gate: Gate) -> list[Any]:
    """Compute ``real(request)`` incrementally in ``CHUNK_TOKENS`` slices."""
    total = request.num_tokens
    out = list(request.block_hashes)
    cap = 0
    while cap < total:
        if cap:
            gate.between_slices()
        cap = min(total, cap + CHUNK_TOKENS)
        out.extend(real(_Capped(request, out, cap)))
        stats["slices"] += 1
    gate.between_slices()
    return out[len(request.block_hashes) :]


class _GatedHasher:
    def __init__(self, real: Any, gate: Gate) -> None:
        self.real = real
        self.gate = gate

    def __call__(self, request: Any) -> list[Any]:
        return sliced_hashes(self.real, request, self.gate)


class _EngineView:
    """Proxy passing a gated block hasher to ``preprocess_add_request``."""

    __slots__ = ("_engine", "request_block_hasher")

    def __init__(self, engine: Any, hasher: Any) -> None:
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "request_block_hasher", hasher)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._engine, name, value)


def make_preprocess(orig: Any) -> Any:
    def preprocess_add_request(self: Any, request: Any) -> Any:
        real = self.request_block_hasher
        if real is None or threading.current_thread() is _MAIN:
            return orig(self, request)
        gate = Gate(max_defer_ms() * 1_000_000)
        gate.wait()
        req, wave = orig(_EngineView(self, _GatedHasher(real, gate)), request)
        req._block_hasher = real
        stats["requests"] += 1
        stats["gated"] += 1
        stats["waits"] += gate.waits
        stats["deferred_ns"] += gate.waited
        stats["budget_out"] += int(gate.left <= 0)
        if stats["gated"] % LOG_EVERY == 0:
            logger.info(
                "PREPROC_IN_WAIT gated=%d waits=%d deferred_ms_mean=%.3f "
                "budget_out=%d slices=%d",
                stats["gated"],
                stats["waits"],
                stats["deferred_ns"] / 1e6 / max(1, stats["gated"]),
                stats["budget_out"],
                stats["slices"],
            )
        return req, wave

    setattr(preprocess_add_request, _PATCH_FLAG, True)
    preprocess_add_request.__dict__["__wrapped__"] = orig
    return preprocess_add_request


def patch_preproc_in_wait() -> None:
    """Install the engine_core patch; a no-op unless VLLM_TPU_PREPROC_IN_WAIT > 0."""
    if not enabled():
        return
    from vllm.distributed.device_communicators import shm_broadcast
    from vllm.distributed.device_communicators.shm_broadcast import SpinCondition
    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    if getattr(EngineCore.preprocess_add_request, _PATCH_FLAG, False):
        return
    if getattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False):
        logger.warning(
            "VLLM_TPU_PREPROC_IN_WAIT refused: VLLM_USE_SPINLOOP_EXT is on; "
            "requests are built as before"
        )
        return
    EngineCore.preprocess_add_request = make_preprocess(  # type: ignore[method-assign]
        EngineCore.preprocess_add_request
    )

    orig_wait = SpinCondition.wait
    orig_record_read = SpinCondition.record_read

    def wait(self: Any, timeout_ms: Any = None) -> Any:
        note_wait(self)
        return orig_wait(self, timeout_ms)

    def record_read(self: Any) -> Any:
        note_read(self)
        return orig_record_read(self)

    for fn, orig in ((wait, orig_wait), (record_read, orig_record_read)):
        setattr(fn, _PATCH_FLAG, True)
        fn.__dict__["__wrapped__"] = orig
    SpinCondition.wait = wait  # type: ignore[method-assign]
    SpinCondition.record_read = record_read  # type: ignore[method-assign]

    init = EngineCoreProc.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        wrap_input_queue(self.input_queue)

    setattr(__init__, _PATCH_FLAG, True)
    __init__.__dict__["__wrapped__"] = init
    EngineCoreProc.__init__ = __init__  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_PREPROC_IN_WAIT=%d ms: new requests are built in the engine "
        "core's waits (slices of %d tokens, window after %.1f ms)",
        max_defer_ms(),
        CHUNK_TOKENS,
        OPEN_AFTER_NS / 1e6,
    )
