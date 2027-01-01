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
"""CPU unit tests for the shared engine-core spin-wait hook registry."""

from __future__ import annotations

import contextlib
import inspect
import queue
import threading
import time
from types import SimpleNamespace

import pytest
from vllm.distributed.device_communicators import shm_broadcast
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_torchtpu.core import spin_wait


class TestSpinWait:
    """The step-output spin yields through SpinCondition.wait when hooks register."""

    @staticmethod
    def _reader(written_after_waits: int):
        metadata = [0, 0]
        waits: list[int | None] = []

        class _Cond:
            def wait(self, timeout_ms=None):
                waits.append(timeout_ms)
                if len(waits) >= written_after_waits:
                    metadata[0] = 1

        @contextlib.contextmanager
        def get_metadata(idx):
            assert idx == 3
            yield metadata

        reader = SimpleNamespace(
            _is_remote_reader=False,
            _spin_condition=_Cond(),
            local_reader_rank=0,
            current_idx=3,
            buffer=SimpleNamespace(get_metadata=get_metadata),
        )
        return reader, waits

    @staticmethod
    def _spin(orig=None):
        return spin_wait.make_spin_until_readable(orig, memory_fence=lambda: None)

    def test_vllm_spin_until_readable_sha256_matches(self):
        stock = inspect.unwrap(shm_broadcast.MessageQueue.spin_until_readable)
        assert spin_wait.source_sha256(stock) == spin_wait.SOURCE_SHA256

    def test_spin_waits_through_condition_until_reply_is_written(self):
        reader, waits = self._reader(written_after_waits=3)
        self._spin()(reader, [], time.monotonic() + 10)
        assert waits == [spin_wait.IDLE_WAIT_MS] * 3

    def test_spin_checks_rank_read_flag_memory_fence_and_already_readable(self):
        # Non-zero local_reader_rank=2 checks metadata[3]: must keep waiting
        # while metadata[0]==1 and metadata[3]==1, calling memory_fence before
        # every check.
        metadata = [1, 0, 0, 1]
        events: list[str] = []

        class _Cond:
            def wait(self, timeout_ms=None):
                events.append(f"wait:{timeout_ms}")
                if events.count(f"wait:{spin_wait.IDLE_WAIT_MS}") == 2:
                    metadata[3] = 0

        @contextlib.contextmanager
        def get_metadata(idx):
            assert idx == 5
            yield metadata

        reader = SimpleNamespace(
            _is_remote_reader=False,
            _spin_condition=_Cond(),
            local_reader_rank=2,
            current_idx=5,
            buffer=SimpleNamespace(get_metadata=get_metadata),
        )
        spin = spin_wait.make_spin_until_readable(
            None, memory_fence=lambda: events.append("fence")
        )
        spin(reader, [], time.monotonic() + 10)
        assert events == [
            "fence",
            f"wait:{spin_wait.IDLE_WAIT_MS}",
            "fence",
            f"wait:{spin_wait.IDLE_WAIT_MS}",
            "fence",
        ]

        # Already-readable slot returns immediately with one fence and 0 waits.
        events.clear()
        spin(reader, [], time.monotonic() + 10)
        assert events == ["fence"]

    def test_spin_returns_without_waiting_on_input_or_deadline(self):
        reader, waits = self._reader(written_after_waits=1)
        self._spin()(reader, ["input"], time.monotonic() + 10)
        self._spin()(reader, [], time.monotonic() - 1)
        assert waits == []

    def test_remote_reader_keeps_vllm_spin(self):
        calls = []
        reader, waits = self._reader(written_after_waits=1)
        reader._is_remote_reader = True
        self._spin(orig=lambda *args: calls.append(args))(reader, [], 1.0)
        assert calls == [(reader, [], 1.0)]
        assert waits == []

    def test_ensure_spin_wait_installed_and_hook_dispatch(self, monkeypatch):
        queue_cls, cond_cls = shm_broadcast.MessageQueue, shm_broadcast.SpinCondition
        stock_spin = inspect.unwrap(queue_cls.spin_until_readable)
        orig_calls: list[str] = []

        def fake_wait(self, timeout_ms=None):
            orig_calls.append(f"orig_wait:{timeout_ms}")

        def fake_read(self):
            orig_calls.append("orig_read")

        monkeypatch.setattr(queue_cls, "spin_until_readable", stock_spin)
        monkeypatch.setattr(cond_cls, "wait", fake_wait)
        monkeypatch.setattr(cond_cls, "record_read", fake_read)
        monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", True, raising=False)

        assert spin_wait.ensure_spin_wait_installed() is False
        assert queue_cls.spin_until_readable is stock_spin

        monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False, raising=False)
        events: list[str] = []

        def on_wait(_c):
            events.append("wait")

        def on_read(_c):
            events.append("read")

        spin_wait.register_wait_hooks(on_wait=on_wait, on_read=on_read)
        try:
            # SHA mismatch still wraps SpinCondition and returns True, while
            # leaving MessageQueue.spin_until_readable unwrapped.
            def modified_spin(self, pending, deadline):
                return None

            monkeypatch.setattr(queue_cls, "spin_until_readable", modified_spin)
            assert spin_wait.ensure_spin_wait_installed() is True
            assert spin_wait.ensure_spin_wait_installed(require_spin=True) is False
            assert queue_cls.spin_until_readable is modified_spin
            assert getattr(cond_cls.wait, spin_wait._PATCH_FLAG, False)
            assert getattr(cond_cls.record_read, spin_wait._PATCH_FLAG, False)

            # Restoring stock spin installs the spin wrapper too.
            monkeypatch.setattr(queue_cls, "spin_until_readable", stock_spin)
            assert spin_wait.ensure_spin_wait_installed(require_spin=True) is True
            wrapped_wait = cond_cls.wait
            wrapped_read = cond_cls.record_read
            wrapped_spin = queue_cls.spin_until_readable
            assert getattr(wrapped_spin, spin_wait._PATCH_FLAG, False)
            assert getattr(wrapped_wait, spin_wait._PATCH_FLAG, False)
            assert getattr(wrapped_read, spin_wait._PATCH_FLAG, False)

            # Second install is idempotent and does not stack wrappers.
            assert spin_wait.ensure_spin_wait_installed() is True
            assert cond_cls.wait is wrapped_wait
            assert cond_cls.record_read is wrapped_read
            assert queue_cls.spin_until_readable is wrapped_spin

            fake_cond = SimpleNamespace()
            cond_cls.wait(fake_cond, 0)
            cond_cls.record_read(fake_cond)
            assert events == ["wait", "read"]
            assert orig_calls == ["orig_wait:0", "orig_read"]
        finally:
            spin_wait.unregister_wait_hooks(on_wait=on_wait, on_read=on_read)

    def test_patch_spin_until_readable_init_idle_and_idempotence(self, monkeypatch):
        install_calls: list[bool] = []
        monkeypatch.setattr(
            spin_wait,
            "ensure_spin_wait_installed",
            lambda: install_calls.append(True) or True,
        )
        monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_INIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_IDLE_HOOKS", [])

        def fake_init(self):
            self.input_queue = queue.Queue()

        monkeypatch.setattr(EngineCoreProc, "__init__", fake_init)
        init_hits: list[object] = []
        spin_wait.register_wait_hooks(on_engine_init=init_hits.append)

        # Calling twice does not stack EngineCoreProc.__init__, and without
        # wait/read hooks ensure_spin_wait_installed is not called.
        spin_wait.patch_spin_until_readable()
        first_wrapped = EngineCoreProc.__init__
        spin_wait.patch_spin_until_readable()
        assert EngineCoreProc.__init__ is first_wrapped
        assert install_calls == []

        # Without _IDLE_HOOKS, input_queue.get stays unwrapped.
        proc1 = object.__new__(EngineCoreProc)
        EngineCoreProc.__init__(proc1)
        assert init_hits == [proc1]
        assert not getattr(proc1.input_queue.get, spin_wait._PATCH_FLAG, False)

        # With _IDLE_HOOKS, input_queue.get is wrapped and invokes the hook.
        idle_hits: list[object] = []
        spin_wait.register_wait_hooks(on_idle=idle_hits.append)
        proc2 = object.__new__(EngineCoreProc)
        EngineCoreProc.__init__(proc2)
        assert init_hits == [proc1, proc2]
        assert getattr(proc2.input_queue.get, spin_wait._PATCH_FLAG, False)
        with pytest.raises(queue.Empty):
            proc2.input_queue.get(block=True, timeout=0.001)
        assert idle_hits == [proc2]

        # When a wait hook is already registered, patch_spin_until_readable
        # calls ensure_spin_wait_installed().
        monkeypatch.setattr(EngineCoreProc, "__init__", fake_init)
        spin_wait.register_wait_hooks(on_wait=lambda _c: None)
        spin_wait.patch_spin_until_readable()
        assert install_calls == [True]

    def test_wrap_input_queue_runs_idle_hooks_and_multiproc_check(self):
        idle_calls: list[object] = []

        def on_idle(eng):
            idle_calls.append(eng)

        spin_wait.register_wait_hooks(on_idle=on_idle)
        try:
            q: queue.Queue = queue.Queue()
            eng = SimpleNamespace(
                input_queue=q,
                model_executor=object.__new__(MultiprocExecutor),
            )
            assert spin_wait.is_multiproc_engine(eng) is True
            ray_exec = object.__new__(MultiprocExecutor)
            ray_exec.uses_ray = True
            assert (
                spin_wait.is_multiproc_engine(SimpleNamespace(model_executor=ray_exec))
                is False
            )
            assert (
                spin_wait.is_multiproc_engine(SimpleNamespace(model_executor=object()))
                is False
            )
            spin_wait.wrap_input_queue(eng)
            wrapped_get = q.get
            # Second wrap is idempotent (no stacked wrapper).
            spin_wait.wrap_input_queue(eng)
            assert q.get is wrapped_get

            # Non-blocking get on empty queue does not trigger idle hooks.
            with pytest.raises(queue.Empty):
                q.get(block=False)
            assert idle_calls == []

            # Non-empty queue does not trigger idle hooks.
            q.put("item")
            assert q.get(block=True, timeout=0.001) == "item"
            assert idle_calls == []

            # Background thread blocking on empty queue does not trigger hooks.
            def _bg():
                with pytest.raises(queue.Empty):
                    q.get(block=True, timeout=0.001)

            t = threading.Thread(target=_bg, daemon=True)
            t.start()
            t.join(timeout=2.0)
            assert not t.is_alive()
            assert idle_calls == []

            # Main thread blocking on empty queue triggers idle hook.
            with pytest.raises(queue.Empty):
                q.get(block=True, timeout=0.001)
            assert idle_calls == [eng]
        finally:
            spin_wait.unregister_wait_hooks(on_idle=on_idle)

    def test_gated_wait_hooks_respect_spin_only_min_wait_and_main_thread(
        self, monkeypatch
    ):
        monkeypatch.setattr(spin_wait, "_WAIT_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_WAIT_HOOK_OPTS", {})
        monkeypatch.setattr(spin_wait, "_READ_HOOKS", [])
        monkeypatch.setattr(spin_wait, "_in_spin_wait", False)

        now_ns = [10_000_000]
        monkeypatch.setattr(spin_wait.time, "monotonic_ns", lambda: now_ns[0])

        hits: list[str] = []
        spin_wait.register_wait_hooks(
            on_wait=lambda _c: hits.append("gated"),
            min_wait_ns=2_000_000,
            spin_only=True,
        )
        cond = SimpleNamespace()

        # Outside spin_until_readable (e.g. collective_rpc), hook does not fire.
        spin_wait._dispatch_wait_hooks(cond)
        now_ns[0] += 5_000_000
        spin_wait._dispatch_wait_hooks(cond)
        assert hits == []

        # Inside spin_until_readable, fires only after min_wait_ns on main thread.
        reader, _waits = self._reader(written_after_waits=3)
        orig_wait = reader._spin_condition.wait

        def hooked_wait(timeout_ms=None):
            spin_wait._dispatch_wait_hooks(cond)
            now_ns[0] += 1_500_000
            return orig_wait(timeout_ms)

        reader._spin_condition.wait = hooked_wait
        self._spin()(reader, [], time.monotonic() + 10)
        # Iter 1 sets start; iter 2 is at +1.5ms (<2ms); iter 3 is +3.0ms (>=2ms).
        assert hits == ["gated"]
        assert spin_wait._in_spin_wait is False

        # record_read resets wait start.
        spin_wait._dispatch_read_hooks(cond)
        assert getattr(cond, spin_wait._WAIT_START) == 0

        # Background thread does not fire gated hook even if _in_spin_wait were True.
        monkeypatch.setattr(spin_wait, "_in_spin_wait", True)
        setattr(cond, spin_wait._WAIT_START, 1)
        t = threading.Thread(target=spin_wait._dispatch_wait_hooks, args=(cond,))
        t.start()
        t.join(timeout=2.0)
        assert hits == ["gated"]
