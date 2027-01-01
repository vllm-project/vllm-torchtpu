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
"""VLLM_TPU_ENGINE_INTAKE_GATE: prepare arriving requests while the busy loop waits.

The engine core's input thread turns each arriving request into a vLLM
`Request`: one msgpack decode of the prompt, its block hashes and, with
TPU_COMPACT_NEW_REQ_TOKENS, an int32 copy (~120 ns per prompt token, ~12 ms
at 100K tokens). The busy loop needs the same GIL, and between a step's
result and the next step's dispatch its work is on the device's critical
path. Waiting for the GIL does not get it back within the switch interval:
the decode and the int32 copy are single calls that hold it throughout, and
during the hashing pass each sha256 call releases it for a few microseconds,
which wakes the waiter and restarts its switch-interval timer while the
hasher takes the GIL back first. A step whose result arrives during an
intake waits for most of it, with the device idle.

With the gate on:
- the busy loop closes the gate when a worker future's ``result()`` returns
  and opens it when it calls ``result()`` again (``watch``), so the gate is
  open exactly while the loop waits on the workers;
- the input thread checks the gate at every block hash and every slice of
  the prompt compaction. While the gate is closed it waits, at most
  ``_MAX_CLOSED_S`` after the gate closed (a loop with nothing to run does
  not hold intake back), and after each wait it runs for at least one
  switch interval, so intake still advances when the loop finds its results
  already done and the gate opens only for an instant. While it is open it
  hands the GIL over once per switch interval, so the waiting loop sees its
  result when it arrives;
- a large request's decode starts when its expected time fits in what is
  left of the loop's usual wait, or at the start of a wait if it never fits.

Requests, prompt arrays and block hashes are unchanged; a request reaches the
scheduler later by the loop's busy share of its intake. Off: nothing is
patched.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Longest the input thread waits on a closed gate, counted from the close.
# A heuristic meant to sit above a busy loop's work per step (p99 ~10 ms on
# MiniMax-M3 decode), so that in practice only a loop that went idle after its
# last step lets intake through closed.
_MAX_CLOSED_S = 0.02
# Decodes smaller than this (~14K prompt tokens) run without waiting.
_MIN_DECODE_BYTES = 64 * 1024
# Starting estimates (MiniMax-M3 decode: ~20-ms waits, msgpack ~10 ns per
# byte), then exponential moving averages (weight _EMA).
_WAIT_S = 0.02
_DECODE_S_PER_BYTE = 10e-9
_EMA = 0.1
# A decode starts only if it ends within this share of the usual wait.
_FIT = 0.9


class IntakeGate:
    """Open while the busy loop waits on the workers; see the module doc."""

    def __init__(self, hand_over_s: float) -> None:
        self._hand_over_s = hand_over_s
        self._open = threading.Event()
        self._open.set()
        self._wait_started = threading.Event()
        self._loop_thread: int | None = None
        self._opened_at = time.monotonic()
        self._closed_at = self._opened_at
        self._handed_at = self._opened_at
        self._free_until = self._opened_at
        self._wait_s = _WAIT_S
        self._decode_s_per_byte = _DECODE_S_PER_BYTE

    # Busy loop.
    def loop_waits(self) -> None:
        self._opened_at = time.monotonic()
        self._open.set()
        self._wait_started.set()

    def loop_runs(self) -> None:
        now = time.monotonic()
        sample = min(max(0.0, now - self._opened_at), 0.25)
        self._wait_s += _EMA * (sample - self._wait_s)
        self._closed_at = now
        self._loop_thread = threading.get_ident()
        self._open.clear()

    # Input thread.
    def checkpoint(self) -> None:
        if threading.get_ident() == self._loop_thread:
            return
        now = time.monotonic()
        if self._open.is_set():
            if now - self._handed_at >= self._hand_over_s:
                time.sleep(0)
                self._handed_at = time.monotonic()
            return
        if now < self._free_until:
            return
        left = _MAX_CLOSED_S - (now - self._closed_at)
        if left > 0:
            self._open.wait(left)
        self._handed_at = time.monotonic()
        self._free_until = self._handed_at + self._hand_over_s

    def _decode_fits(self, now: float, est: float) -> bool:
        if not self._open.is_set():
            # A loop that has not waited for _MAX_CLOSED_S is idle.
            return now - self._closed_at >= _MAX_CLOSED_S
        into = now - self._opened_at
        if est > _FIT * self._wait_s:
            return into < (1 - _FIT) * self._wait_s
        return into + est <= _FIT * self._wait_s

    def before_decode(self, nbytes: int) -> None:
        """Waits (at most one step) for a wait the decode fits in."""
        if self._loop_thread in (None, threading.get_ident()):
            # No step has run in this process (or this is the loop itself).
            return
        est = nbytes * self._decode_s_per_byte
        deadline = time.monotonic() + self._wait_s + _MAX_CLOSED_S
        while True:
            self._wait_started.clear()
            now = time.monotonic()
            if now >= deadline or self._decode_fits(now, est):
                return
            wait_s = deadline - now
            if not self._open.is_set():
                wait_s = min(wait_s, max(0.0, _MAX_CLOSED_S - (now - self._closed_at)))
            else:
                wait_s = min(wait_s, _MAX_CLOSED_S)
            self._wait_started.wait(wait_s)

    def after_decode(self, nbytes: int, seconds: float) -> None:
        self._decode_s_per_byte += _EMA * (seconds / nbytes - self._decode_s_per_byte)


class _GatedFuture(Future):
    """A worker future whose ``result()`` opens the gate while it waits."""

    def __init__(self, inner: Future, gate: IntakeGate) -> None:
        super().__init__()
        self._inner = inner
        self._gate = gate

    def result(self, timeout=None):
        self._gate.loop_waits()
        try:
            return self._inner.result(timeout)
        finally:
            self._gate.loop_runs()

    def exception(self, timeout=None):
        return self._inner.exception(timeout)

    def done(self):
        return self._inner.done()

    def running(self):
        return self._inner.running()

    def cancelled(self):
        return self._inner.cancelled()

    def cancel(self):
        return self._inner.cancel()

    def add_done_callback(self, fn):
        self._inner.add_done_callback(lambda _: fn(self))


_gate: IntakeGate | None = None


def watch(future: Any) -> Any:
    """`future` with the gate opened around its ``result()``; unchanged when off."""
    if _gate is None or not isinstance(future, Future):
        return future
    return _GatedFuture(future, _gate)


def gated_block_hasher(
    hash_block_size: int, hash_fn: Callable[[Any], bytes]
) -> Callable[[Any], list]:
    """vLLM's request block hasher with a gate check before every block."""
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher

    gate = _gate
    assert gate is not None

    def gated_hash(obj: Any) -> bytes:
        gate.checkpoint()
        return hash_fn(obj)

    return get_request_block_hasher(hash_block_size, gated_hash)


def _payload_bytes(bufs: Any) -> int:
    from vllm.v1.serial_utils import bytestr

    # As MsgpackDecoder.decode: one buffer, or the main one first.
    buf = bufs if isinstance(bufs, bytestr) else (bufs[0] if bufs else b"")
    return memoryview(buf).nbytes


def install_engine_core() -> None:
    """Engine-core process entry; no-op unless VLLM_TPU_ENGINE_INTAKE_GATE."""
    global _gate
    if not envs.VLLM_TPU_ENGINE_INTAKE_GATE or _gate is not None:
        return
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.serial_utils import MsgpackDecoder

    from vllm_torchtpu.core import compact_prompt_tokens

    gate = _gate = IntakeGate(sys.getswitchinterval())

    orig_init = EngineCore.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if self.request_block_hasher is not None:
            self.request_block_hasher = gated_block_hasher(
                self.scheduler.hash_block_size,
                get_hash_fn_by_name(
                    self.vllm_config.cache_config.prefix_caching_hash_algo
                ),
            )
        # Logged here, not at install: INFO lines from the engine-core
        # patch stage do not reach the served log.
        logger.info(
            "VLLM_TPU_ENGINE_INTAKE_GATE: request intake runs while the busy "
            "loop waits on the workers (hand-over every %.0f us, gated block "
            "hasher %s).",
            gate._hand_over_s * 1e6,
            "on" if self.request_block_hasher is not None else "off",
        )

    EngineCore.__init__ = __init__  # type: ignore[method-assign]

    orig_decode = MsgpackDecoder.decode

    @functools.wraps(orig_decode)
    def decode(self, bufs):
        nbytes = _payload_bytes(bufs)
        if nbytes < _MIN_DECODE_BYTES:
            return orig_decode(self, bufs)
        gate.before_decode(nbytes)
        start = time.monotonic()
        out = orig_decode(self, bufs)
        gate.after_decode(nbytes, time.monotonic() - start)
        return out

    MsgpackDecoder.decode = decode  # type: ignore[method-assign]
    compact_prompt_tokens.between_slices = gate.checkpoint
