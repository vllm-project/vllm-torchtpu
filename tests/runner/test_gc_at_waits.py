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
"""Due young-generation collections run at waits, on the main thread only.

See `vllm_torchtpu.runner.gc_at_waits`.
"""

import gc
import threading
from collections import deque
from types import SimpleNamespace

import pytest
from vllm.distributed.device_communicators.shm_broadcast import (
    MessageQueue,
    SpinCondition,
)
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.multiproc_executor import FutureWrapper

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.core import spin_wait
from vllm_torchtpu.runner import gc_at_waits
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


@pytest.fixture
def thresholds():
    old = gc.get_threshold()
    gc.collect()
    gc.set_threshold(700, 10, 10)
    yield
    gc.set_threshold(*old)


def _allocate(n: int) -> list:
    return [[] for _ in range(n)]


def test_collects_when_half_the_threshold_is_reached(thresholds, monkeypatch):
    calls = []
    monkeypatch.setattr(gc_at_waits.gc, "collect", lambda g: calls.append(g))
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (349, 0, 0))
    gc_at_waits.collect_due()
    assert calls == []
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 8, 0))
    gc_at_waits.collect_due()
    assert calls == [0]
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 9, 3))
    gc_at_waits.collect_due()
    assert calls == [0, 1]


def test_yields_to_cpython_when_gen2_is_due(thresholds, monkeypatch):
    calls = []
    monkeypatch.setattr(gc_at_waits.gc, "collect", lambda g: calls.append(g))
    # With t2=10 and c2=9, c1+1 == max(t1, 1) yields once to CPython's
    # automatic gen-2 heuristic instead of starving gen-2.
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 9, 9))
    gc_at_waits.collect_due()
    assert calls == []
    # If CPython defers gen-2 (e.g. after freeze_gc_heap()), c1 advances past
    # t1-1 and the next wait still runs gen-1 instead of falling back forever.
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 10, 11))
    gc_at_waits.collect_due()
    assert calls == [1]
    # In CPython 3.12, t2=0 triggers gen-2 when c2 > 0 (not disabled), so
    # c1+1 == max(t1, 1) still yields once and then runs gen-1 at waits.
    calls.clear()
    monkeypatch.setattr(gc_at_waits.gc, "get_threshold", lambda: (700, 10, 0))
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 9, 0))
    gc_at_waits.collect_due()
    assert calls == []
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 10, 0))
    gc_at_waits.collect_due()
    assert calls == [1]
    # Likewise t1=0 triggers gen-1 on every gen-0, yielding once when gen-2
    # is also due.
    calls.clear()
    monkeypatch.setattr(gc_at_waits.gc, "get_threshold", lambda: (700, 0, 10))
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 0, 3))
    gc_at_waits.collect_due()
    assert calls == [1]
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 0, 9))
    gc_at_waits.collect_due()
    assert calls == [1]
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 1, 9))
    gc_at_waits.collect_due()
    assert calls == [1, 1]


def test_runs_real_collections_and_resets_the_count(thresholds):
    keep = _allocate(500)
    assert gc.get_count()[0] >= 350
    gc_at_waits.collect_due()
    assert gc.get_count()[0] < 350
    del keep


def test_other_threads_never_collect(thresholds, monkeypatch):
    calls = []
    monkeypatch.setattr(gc_at_waits.gc, "collect", lambda g: calls.append(g))
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 0, 0))
    gc_at_waits.collect_due()
    assert calls == [0]
    calls.clear()
    t = threading.Thread(target=gc_at_waits.collect_due)
    t.start()
    t.join()
    assert calls == []


def test_disabled_gc_threshold_never_collects(monkeypatch):
    calls = []
    monkeypatch.setattr(gc_at_waits.gc, "collect", lambda g: calls.append(g))
    monkeypatch.setattr(gc_at_waits.gc, "get_threshold", lambda: (0, 10, 10))
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (10_000, 0, 0))
    gc_at_waits.collect_due()
    assert calls == []


def test_disabled_gc_never_collects(thresholds, monkeypatch):
    calls = []
    monkeypatch.setattr(gc_at_waits.gc, "collect", lambda g: calls.append(g))
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (10_000, 9, 0))
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        gc_at_waits.collect_due()
    finally:
        if was_enabled:
            gc.enable()
    assert calls == []


def test_spin_condition_and_future_wrapper_wait_collect_first(monkeypatch):
    seen = []
    monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
    monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
    monkeypatch.setattr(spin_wait, "_CONDITION_ONLY_HOOKS", set())
    monkeypatch.setattr(spin_wait, "spinloop_ext_enabled", lambda: False)
    monkeypatch.setattr(
        SpinCondition,
        "wait",
        lambda self, timeout_ms=None: seen.append(("spin_wait", timeout_ms)),
    )
    monkeypatch.setattr(
        SpinCondition,
        "record_read",
        lambda self: seen.append("record_read"),
    )
    orig_spin_until_readable = MessageQueue.spin_until_readable
    monkeypatch.setattr(MessageQueue, "spin_until_readable", orig_spin_until_readable)
    monkeypatch.setattr(EngineCoreProc, "__init__", EngineCoreProc.__init__)
    monkeypatch.setattr(
        FutureWrapper,
        "wait_briefly",
        FutureWrapper.wait_briefly,
    )
    monkeypatch.setattr(gc_at_waits, "ENABLED", False)
    monkeypatch.setattr(gc_at_waits, "collect_due", lambda: seen.append("collect"))

    cfg = SimpleNamespace(
        additional_config={additional_config_flags.GC_AT_WAITS_KEY: True}
    )
    gc_at_waits.patch_gc_at_waits(vllm_config=cfg)
    assert gc_at_waits.ENABLED is True
    # ensure_spin_condition_installed() leaves MessageQueue.spin_until_readable
    # unwrapped, and a subsequent patch_spin_until_readable() (e.g. forked or
    # in-process engine_core) also keeps it unwrapped for condition-only hooks.
    assert MessageQueue.spin_until_readable is orig_spin_until_readable
    spin_wait.patch_spin_until_readable()
    assert MessageQueue.spin_until_readable is orig_spin_until_readable

    SpinCondition.wait(object(), 5)
    assert seen == ["collect", ("spin_wait", 5)]

    # Calling spin_wait.ensure_spin_condition_installed() or patch_gc_at_waits()
    # again must not double-wrap SpinCondition.wait or duplicate the hook.
    patched_spin = SpinCondition.wait
    patched_future = FutureWrapper.wait_briefly
    assert spin_wait.ensure_spin_condition_installed() is True
    gc_at_waits.patch_gc_at_waits(vllm_config=cfg)
    assert SpinCondition.wait is patched_spin
    assert FutureWrapper.wait_briefly is patched_future
    seen.clear()
    SpinCondition.wait(object(), 7)
    assert seen == ["collect", ("spin_wait", 7)]

    seen.clear()
    future = FutureWrapper(
        futures_queue=deque(),
        get_response=lambda: None,
        wait_for_response=lambda pending, deadline: seen.append(
            ("future_wait", len(pending), deadline)
        ),
    )
    future.wait_briefly([1, 2], 12.5)
    assert seen == ["collect", ("future_wait", 2, 12.5)]


def test_spinloop_ext_enabled_still_wraps_future_wrapper_only(monkeypatch):
    seen = []
    monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
    monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
    monkeypatch.setattr(spin_wait, "_CONDITION_ONLY_HOOKS", set())
    monkeypatch.setattr(spin_wait, "spinloop_ext_enabled", lambda: True)

    def orig_spin_wait(self, timeout_ms=None):
        seen.append(("spin_wait", timeout_ms))

    orig_spin_until_readable = MessageQueue.spin_until_readable
    monkeypatch.setattr(SpinCondition, "wait", orig_spin_wait)
    monkeypatch.setattr(MessageQueue, "spin_until_readable", orig_spin_until_readable)
    monkeypatch.setattr(FutureWrapper, "wait_briefly", FutureWrapper.wait_briefly)
    monkeypatch.setattr(gc_at_waits, "ENABLED", False)
    monkeypatch.setattr(gc_at_waits, "collect_due", lambda: seen.append("collect"))

    cfg = SimpleNamespace(
        additional_config={additional_config_flags.GC_AT_WAITS_KEY: True}
    )
    gc_at_waits.patch_gc_at_waits(vllm_config=cfg)
    assert SpinCondition.wait is orig_spin_wait
    assert MessageQueue.spin_until_readable is orig_spin_until_readable

    future = FutureWrapper(
        futures_queue=deque(),
        get_response=lambda: None,
        wait_for_response=lambda pending, deadline: seen.append(
            ("future_wait", len(pending), deadline)
        ),
    )
    future.wait_briefly([1], 3.0)
    assert seen == ["collect", ("future_wait", 1, 3.0)]


def test_flag_off_installs_nothing(monkeypatch):
    before_spin = SpinCondition.wait
    before_future = FutureWrapper.wait_briefly
    monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
    monkeypatch.setattr(gc_at_waits, "ENABLED", False)
    assert (
        gc_at_waits.patch_gc_at_waits(vllm_config=SimpleNamespace(additional_config={}))
        is False
    )
    assert SpinCondition.wait is before_spin
    assert FutureWrapper.wait_briefly is before_future
    assert gc_at_waits._on_spin_wait not in spin_wait._WAIT_HOOKS
    assert gc_at_waits.ENABLED is False


def test_sequential_configs_toggle_enabled_both_directions(monkeypatch):
    from vllm_torchtpu import patch_registry

    seen = []
    monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
    monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
    monkeypatch.setattr(spin_wait, "_CONDITION_ONLY_HOOKS", set())
    monkeypatch.setattr(spin_wait, "spinloop_ext_enabled", lambda: False)
    monkeypatch.setattr(
        SpinCondition,
        "wait",
        lambda self, timeout_ms=None: seen.append(("spin_wait", timeout_ms)),
    )
    monkeypatch.setattr(
        SpinCondition,
        "record_read",
        lambda self: seen.append("record_read"),
    )
    monkeypatch.setattr(FutureWrapper, "wait_briefly", FutureWrapper.wait_briefly)
    monkeypatch.setattr(gc_at_waits, "ENABLED", False)
    monkeypatch.setattr(gc_at_waits, "collect_due", lambda: seen.append("collect"))
    target = "vllm_torchtpu.runner.gc_at_waits:patch_gc_at_waits"
    patch_entry = next(p for p in patch_registry.PATCHES if p.target == target)
    monkeypatch.setattr(patch_registry, "PATCHES", (patch_entry,))
    monkeypatch.setattr(patch_registry, "_applied", set())

    off_cfg = SimpleNamespace(additional_config={})
    on_cfg = SimpleNamespace(
        additional_config={additional_config_flags.GC_AT_WAITS_KEY: True}
    )

    # Off -> On: second config installs and enables hooks.
    patch_registry.apply("engine_core", vllm_config=off_cfg)
    assert gc_at_waits.ENABLED is False
    assert target not in patch_registry._applied

    patch_registry.apply("engine_core", vllm_config=on_cfg)
    assert gc_at_waits.ENABLED is True
    assert target not in patch_registry._applied

    future = FutureWrapper(
        futures_queue=deque(),
        get_response=lambda: None,
        wait_for_response=lambda pending, deadline: seen.append("future_wait"),
    )
    SpinCondition.wait(object(), 1)
    future.wait_briefly([1], 2.0)
    assert seen == ["collect", ("spin_wait", 1), "collect", "future_wait"]

    # On -> Off: third config clears ENABLED and suppresses both hooks.
    seen.clear()
    patch_registry.apply("engine_core", vllm_config=off_cfg)
    assert gc_at_waits.ENABLED is False
    SpinCondition.wait(object(), 1)
    future.wait_briefly([1], 2.0)
    assert seen == [("spin_wait", 1), "future_wait"]


def test_wrap_method_raises_on_missing_attr():
    class _Target:
        pass

    with pytest.raises(AttributeError):
        gc_at_waits._wrap_method(_Target, "missing", lambda orig: orig)


def test_additional_config_flag_validation_and_hash_ignored():
    assert (
        additional_config_flags.GC_AT_WAITS_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    )
    assert additional_config_flags.gc_at_waits_enabled(None) is False
    assert (
        additional_config_flags.gc_at_waits_enabled(
            SimpleNamespace(additional_config={})
        )
        is False
    )
    assert (
        additional_config_flags.gc_at_waits_enabled(
            SimpleNamespace(
                additional_config={additional_config_flags.GC_AT_WAITS_KEY: True}
            )
        )
        is True
    )
    with pytest.raises(ValueError, match="must be a bool"):
        additional_config_flags.gc_at_waits_enabled(
            SimpleNamespace(
                additional_config={additional_config_flags.GC_AT_WAITS_KEY: "yes"}
            )
        )


class _Event:
    def __init__(self, done=None, raises=False):
        self.done, self.raises = done, raises

    def query(self):
        if self.raises:
            raise RuntimeError("no query")
        return self.done


def test_event_pending():
    assert gc_at_waits.event_pending(_Event(done=False))
    assert not gc_at_waits.event_pending(_Event(done=True))
    with pytest.raises(RuntimeError, match="no query"):
        gc_at_waits.event_pending(_Event(raises=True))


def test_copy_wait_collects_only_while_pending(thresholds, monkeypatch):
    from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

    seen = []

    class _SyncEvent(_Event):
        def query(self):
            seen.append("query")
            return super().query()

        def synchronize(self):
            seen.append("sync")

    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 0, 0))
    monkeypatch.setattr(gc_at_waits, "collect_due", lambda: seen.append("collect"))
    for enabled, done, expect in (
        (True, False, ["query", "collect", "sync"]),
        (True, True, ["query", "sync"]),
        (False, False, ["sync"]),
    ):
        seen.clear()
        monkeypatch.setattr(gc_at_waits, "ENABLED", enabled)
        state = AsyncTPUCopyState(
            chunks_cpu=[], chunk_real_lens=[], copy_ready_event=_SyncEvent(done=done)
        )
        state.wait()
        assert seen == expect and state.completed

    # When not due or on a non-main thread, event.query() is skipped.
    seen.clear()
    monkeypatch.setattr(gc_at_waits, "ENABLED", True)
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (100, 0, 0))
    AsyncTPUCopyState(
        chunks_cpu=[], chunk_real_lens=[], copy_ready_event=_SyncEvent(done=False)
    ).wait()
    assert seen == ["sync"]

    seen.clear()
    monkeypatch.setattr(gc_at_waits.gc, "get_count", lambda: (350, 0, 0))
    state = AsyncTPUCopyState(
        chunks_cpu=[], chunk_real_lens=[], copy_ready_event=_SyncEvent(done=False)
    )
    t = threading.Thread(target=state.wait)
    t.start()
    t.join()
    assert seen == ["sync"]


def test_worker_init_forwards_vllm_config_to_patch_registry(monkeypatch):
    from vllm_torchtpu import model_features, patch_registry, tpu_info
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    class _Stop(Exception):
        pass

    seen = []
    monkeypatch.setattr(model_features, "configure", lambda cfg: None)
    monkeypatch.setattr(tpu_info, "configure_num_chips", lambda cfg: None)

    def _apply(stage, **kwargs):
        seen.append((stage, kwargs))
        raise _Stop

    monkeypatch.setattr(patch_registry, "apply", _apply)
    cfg = SimpleNamespace(
        additional_config={additional_config_flags.GC_AT_WAITS_KEY: True}
    )
    with pytest.raises(_Stop):
        TPUWorker(cfg, local_rank=0, rank=0, distributed_init_method="")
    assert seen == [("worker_init", {"vllm_config": cfg})]
