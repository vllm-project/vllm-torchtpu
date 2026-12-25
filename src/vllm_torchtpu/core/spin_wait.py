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
"""Shared engine-core wait-hook registry and step-output spin bridge.

Centralizes ``SpinCondition.wait``/``record_read``, ``EngineCoreProc.__init__``,
and ``MessageQueue.spin_until_readable`` wrapping so wait-overlap features
register callbacks instead of duplicating monkey-patches. Inert unless a
feature registers hooks for a ``MultiprocExecutor`` engine core.
"""

from __future__ import annotations

import hashlib
import inspect
import threading
import time
from collections.abc import Callable, Sized
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TODO(https://github.com/vllm-project/vllm/pull/77240): Remove this module
# (wrapping SpinCondition.wait/record_read, MessageQueue.spin_until_readable,
# EngineCoreProc.__init__, and input_queue.get) once vLLM provides native
# SpinCondition wait/read hooks and EngineCoreProc init/idle hooks.

_PATCH_FLAG = "_tpu_spin_wait_patch"
_MAIN = threading.main_thread()

# sha256 of vLLM v0.34.0's normalized MessageQueue.spin_until_readable source.
SOURCE_SHA256 = "ddf8a7eb1c50d07f1edfd5a2c519b3f68dda4606e8e1459af5dc1987d4504c0b"

# Socket wait per iteration once idle; matches vLLM's REMOTE_POLL_WAIT_MS.
IDLE_WAIT_MS = 1

_WAIT_HOOKS: list[Callable[[Any], None]] = []
_READ_HOOKS: list[Callable[[Any], None]] = []
_INIT_HOOKS: list[Callable[[Any], None]] = []
_IDLE_HOOKS: list[Callable[[Any], None]] = []
# Wait/read hooks registered with spin_until_readable=False; they run via
# SpinCondition.wait/record_read without causing patch_spin_until_readable()
# to wrap MessageQueue.spin_until_readable.
_CONDITION_ONLY_HOOKS: set[Callable[[Any], None]] = set()


def source_sha256(fn: Any) -> str:
    """Return sha256 hex digest of normalized (non-blank, rstripped) source."""
    src = inspect.getsource(fn)
    norm = "\n".join(line.rstrip() for line in src.splitlines() if line.strip())
    return hashlib.sha256(norm.encode()).hexdigest()


def spinloop_ext_enabled() -> bool:
    """Return whether vLLM's native spinloop extension is enabled."""
    from vllm.distributed.device_communicators import shm_broadcast

    return bool(getattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False))


def is_multiproc_engine(engine: Any) -> bool:
    """Return whether ``engine`` uses ``MultiprocExecutor`` (calls SpinCondition)."""
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    return isinstance(engine.model_executor, MultiprocExecutor)


def register_wait_hooks(
    *,
    on_wait: Callable[[Any], None] | None = None,
    on_read: Callable[[Any], None] | None = None,
    on_engine_init: Callable[[Any], None] | None = None,
    on_idle: Callable[[Any], None] | None = None,
    spin_until_readable: bool = True,
) -> None:
    """Register callbacks for engine-core wait iterations, reads, init, or idle.

    Set ``spin_until_readable=False`` for hooks that only need
    ``SpinCondition.wait``/``record_read`` and should not trigger wrapping
    ``MessageQueue.spin_until_readable`` when ``patch_spin_until_readable()``
    runs.
    """
    for hook, bucket in (
        (on_wait, _WAIT_HOOKS),
        (on_read, _READ_HOOKS),
        (on_engine_init, _INIT_HOOKS),
        (on_idle, _IDLE_HOOKS),
    ):
        if hook is not None and hook not in bucket:
            bucket.append(hook)
    for hook in (on_wait, on_read):
        if hook is None:
            continue
        if spin_until_readable:
            _CONDITION_ONLY_HOOKS.discard(hook)
        else:
            _CONDITION_ONLY_HOOKS.add(hook)


def unregister_wait_hooks(
    *,
    on_wait: Callable[[Any], None] | None = None,
    on_read: Callable[[Any], None] | None = None,
    on_engine_init: Callable[[Any], None] | None = None,
    on_idle: Callable[[Any], None] | None = None,
) -> None:
    """Unregister previously registered wait/read/init/idle callbacks."""
    for hook, bucket in (
        (on_wait, _WAIT_HOOKS),
        (on_read, _READ_HOOKS),
        (on_engine_init, _INIT_HOOKS),
        (on_idle, _IDLE_HOOKS),
    ):
        if hook is not None and hook in bucket:
            bucket.remove(hook)
    for hook in (on_wait, on_read):
        if hook is not None:
            _CONDITION_ONLY_HOOKS.discard(hook)


def wrap_input_queue(engine: Any) -> None:
    """Run ``_IDLE_HOOKS`` before the main thread blocks on an empty input queue."""
    q = engine.input_queue
    if getattr(q.get, _PATCH_FLAG, False):
        return
    orig_get = q.get

    def get(block: bool = True, timeout: float | None = None) -> Any:
        if block and threading.current_thread() is _MAIN and _IDLE_HOOKS and q.empty():
            for hook in list(_IDLE_HOOKS):
                hook(engine)
        return orig_get(block, timeout)

    setattr(get, _PATCH_FLAG, True)
    get.__dict__["__wrapped__"] = orig_get
    q.get = get


def make_spin_until_readable(
    orig: Callable[..., None], memory_fence: Callable[[], None]
) -> Callable[..., None]:
    def spin_until_readable(self: Any, pending: Sized, deadline: float) -> None:
        if self._is_remote_reader:
            return orig(self, pending, deadline)
        cond = self._spin_condition
        read_flag_idx = self.local_reader_rank + 1
        monotonic = time.monotonic
        with self.buffer.get_metadata(self.current_idx) as metadata_buffer:
            while not pending and monotonic() < deadline:
                memory_fence()
                if metadata_buffer[0] and not metadata_buffer[read_flag_idx]:
                    return None
                cond.wait(timeout_ms=IDLE_WAIT_MS)
        return None

    setattr(spin_until_readable, _PATCH_FLAG, True)
    spin_until_readable.__dict__["__wrapped__"] = orig
    return spin_until_readable


def ensure_spin_condition_installed() -> bool:
    """Wrap ``SpinCondition.wait`` and ``record_read`` once to dispatch hooks.

    Returns False if refused (e.g. ``SPINLOOP_EXT_ENABLED`` is on).
    """
    from vllm.distributed.device_communicators import shm_broadcast

    if spinloop_ext_enabled():
        logger.warning(
            "In-wait hooks refused: VLLM_USE_SPINLOOP_EXT is on; "
            "engine-core waits run as before"
        )
        return False

    cond_cls = shm_broadcast.SpinCondition
    if not getattr(cond_cls.wait, _PATCH_FLAG, False):
        orig_wait = cond_cls.wait
        orig_record_read = cond_cls.record_read

        def wait(self: Any, timeout_ms: Any = None) -> Any:
            for hook in _WAIT_HOOKS:
                hook(self)
            return orig_wait(self, timeout_ms)

        def record_read(self: Any) -> Any:
            for hook in _READ_HOOKS:
                hook(self)
            return orig_record_read(self)

        for fn, orig in ((wait, orig_wait), (record_read, orig_record_read)):
            setattr(fn, _PATCH_FLAG, True)
            fn.__dict__["__wrapped__"] = orig
        cond_cls.wait = wait  # type: ignore[method-assign]
        cond_cls.record_read = record_read  # type: ignore[method-assign]
    return True


def ensure_spin_wait_installed() -> bool:
    """Wrap ``SpinCondition`` and ``MessageQueue.spin_until_readable`` once.

    Returns False if refused (e.g. ``SPINLOOP_EXT_ENABLED`` is on).
    """
    if not ensure_spin_condition_installed():
        return False

    from vllm.distributed.device_communicators import shm_broadcast

    queue_cls = shm_broadcast.MessageQueue
    orig_spin = queue_cls.spin_until_readable
    if not getattr(orig_spin, _PATCH_FLAG, False):
        if source_sha256(orig_spin) != SOURCE_SHA256:
            logger.warning(
                "In-wait hooks refused for the step-output spin: vLLM's "
                "MessageQueue.spin_until_readable changed; they run only in "
                "blocking reads"
            )
        else:
            wrapped_spin = make_spin_until_readable(
                orig_spin, shm_broadcast.memory_fence
            )
            queue_cls.spin_until_readable = wrapped_spin  # type: ignore[method-assign]
            logger.info(
                "In-wait hooks run while the engine core spins for a step's "
                "output (SpinCondition.wait in MessageQueue.spin_until_readable)"
            )
    return True


def patch_spin_until_readable() -> None:
    """Install ``EngineCoreProc.__init__`` hook dispatcher; inert if no hooks."""
    from vllm.v1.engine.core import EngineCoreProc

    init = EngineCoreProc.__init__
    if getattr(init, _PATCH_FLAG, False):
        return

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        for hook in list(_INIT_HOOKS):
            hook(self)
        if _IDLE_HOOKS:
            wrap_input_queue(self)

    setattr(__init__, _PATCH_FLAG, True)
    __init__.__dict__["__wrapped__"] = init
    EngineCoreProc.__init__ = __init__  # type: ignore[method-assign]
    if any(hook not in _CONDITION_ONLY_HOOKS for hook in (*_WAIT_HOOKS, *_READ_HOOKS)):
        ensure_spin_wait_installed()
