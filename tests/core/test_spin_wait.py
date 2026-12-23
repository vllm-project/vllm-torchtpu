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
import time
from types import SimpleNamespace

import pytest
from vllm.distributed.device_communicators import shm_broadcast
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
        stock_wait = inspect.unwrap(cond_cls.wait)
        stock_read = inspect.unwrap(cond_cls.record_read)
        monkeypatch.setattr(queue_cls, "spin_until_readable", stock_spin)
        monkeypatch.setattr(cond_cls, "wait", stock_wait)
        monkeypatch.setattr(cond_cls, "record_read", stock_read)
        monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", True, raising=False)

        assert spin_wait.ensure_spin_wait_installed() is False
        assert queue_cls.spin_until_readable is stock_spin

        monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False, raising=False)
        events: list[str] = []
        on_wait = lambda _c: events.append("wait")
        on_read = lambda _c: events.append("read")
        spin_wait.register_wait_hooks(on_wait=on_wait, on_read=on_read)
        try:
            assert spin_wait.ensure_spin_wait_installed() is True
            assert getattr(queue_cls.spin_until_readable, spin_wait._PATCH_FLAG, False)
            assert getattr(cond_cls.wait, spin_wait._PATCH_FLAG, False)
            assert getattr(cond_cls.record_read, spin_wait._PATCH_FLAG, False)
        finally:
            spin_wait.unregister_wait_hooks(on_wait=on_wait, on_read=on_read)

    def test_wrap_input_queue_runs_idle_hooks_and_multiproc_check(self):
        idle_calls: list[object] = []
        on_idle = lambda eng: idle_calls.append(eng)
        spin_wait.register_wait_hooks(on_idle=on_idle)
        try:
            q: queue.Queue = queue.Queue()
            eng = SimpleNamespace(
                input_queue=q,
                model_executor=object.__new__(MultiprocExecutor),
            )
            assert spin_wait.is_multiproc_engine(eng) is True
            assert (
                spin_wait.is_multiproc_engine(SimpleNamespace(model_executor=object()))
                is False
            )
            spin_wait.wrap_input_queue(eng)
            with pytest.raises(queue.Empty):
                q.get(block=True, timeout=0.001)
            assert idle_calls == [eng]
        finally:
            spin_wait.unregister_wait_hooks(on_idle=on_idle)
