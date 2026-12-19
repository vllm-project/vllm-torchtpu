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
import threading
from types import SimpleNamespace

import pytest

from vllm_torchtpu.runner import kvl_inwait
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState


class _FakeStaging:
    def __init__(self, *, quarantine: int = 1, shared=None) -> None:
        self._quarantine_steps = quarantine
        self.shared = shared
        self.calls: list[tuple] = []

    def plan_repack_ahead(self, uuid, tables, num_tokens):
        self.calls.append((uuid, tables, num_tokens))
        return f"plan:{uuid}:{num_tokens}"


class _FakeWorker:
    def __init__(self, *, sync_repack: bool = True, staging=None, tp_rank: int = 0):
        self._sync_repack = sync_repack
        self._staging = staging
        self.tp_rank = tp_rank
        self._pending_repacks: dict = {}


@pytest.fixture(autouse=True)
def _reset_kvl_inwait(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", False)
    monkeypatch.setattr(kvl_inwait, "ACTIVE", False)
    monkeypatch.setattr(kvl_inwait, "_S", kvl_inwait._State())
    yield


def test_engage_off_returns_none():
    w = _FakeWorker(staging=_FakeStaging())
    assert kvl_inwait.engage(w) is None
    assert not kvl_inwait.ACTIVE


def test_engage_without_staging_is_inactive(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    w = _FakeWorker(staging=None)
    line = kvl_inwait.engage(w)
    assert line is not None and "engaged=0" in line
    assert not kvl_inwait.ACTIVE


def test_engage_refuses_invalid_configs(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    with pytest.raises(ValueError, match="SYNC_REPACK"):
        kvl_inwait.engage(_FakeWorker(sync_repack=False, staging=_FakeStaging()))
    with pytest.raises(ValueError, match="QUARANTINE"):
        kvl_inwait.engage(_FakeWorker(staging=_FakeStaging(quarantine=0)))
    with pytest.raises(ValueError, match="SHARED_COMPRESSED"):
        kvl_inwait.engage(_FakeWorker(staging=_FakeStaging(shared=object())))


def test_plan_prioritize_take_and_stale(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    monkeypatch.setattr(kvl_inwait, "install_mq_hook", lambda: None)
    staging = _FakeStaging()
    w = _FakeWorker(staging=staging)
    line = kvl_inwait.engage(w)
    assert line is not None and "engaged=1" in line
    assert kvl_inwait.ACTIVE

    p1 = (101, [[0, 1]], 16)
    p2 = (102, [[2, 3]], 32)
    w._pending_repacks["r1"] = p1
    w._pending_repacks["r2"] = p2
    kvl_inwait.enqueue("r1")
    kvl_inwait.enqueue("r2")
    kvl_inwait.prioritize(["r2"])

    hook = kvl_inwait.admission_wait_hook()
    assert hook is not None
    assert hook() is True
    assert staging.calls == [(102, [[2, 3]], 32)]
    assert kvl_inwait.take("r2", p2) == "plan:102:32"

    # Non-main thread must not plan.
    res = []
    t = threading.Thread(target=lambda: res.append(kvl_inwait.run_units(None, "mq")))
    t.start()
    t.join()
    assert res == [0]

    # Plan r1, then replace its pending entry -> take sees stale.
    assert kvl_inwait.run_units(None, "mq", limit=1) == 1
    new_p1 = (101, [[0, 1]], 16)
    assert kvl_inwait.take("r1", new_p1) is None
    assert kvl_inwait._S.stale == 1
    assert kvl_inwait.take("missing", p1) is None
    assert kvl_inwait._S.inline == 1


def test_at_copy_wait_plans_while_event_pending(monkeypatch):
    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    monkeypatch.setattr(kvl_inwait, "install_mq_hook", lambda: None)
    staging = _FakeStaging()
    w = _FakeWorker(staging=staging)
    kvl_inwait.engage(w)

    p1 = (1, [[0]], 8)
    p2 = (2, [[1]], 8)
    w._pending_repacks["a"] = p1
    w._pending_repacks["b"] = p2
    kvl_inwait.enqueue("a")
    kvl_inwait.enqueue("b")

    # Event stays pending for first check, then completes after first unit.
    states = iter([False, True])
    synced = []
    fake_event = SimpleNamespace(
        query=lambda: next(states, True),
        synchronize=lambda: synced.append(True),
    )
    copy_state = AsyncTPUCopyState(
        chunks_cpu=[],
        chunk_real_lens=[],
        copy_ready_event=fake_event,
    )
    copy_state._wait()
    assert synced == [True]
    assert staging.calls == [(1, [[0]], 8)]
    assert kvl_inwait._S.planned["copy"] == 1
    assert kvl_inwait._S.overrun["copy"] == 1
    assert kvl_inwait.take("a", p1) == "plan:1:8"


def test_engage_reads_experimental_pd_env_flags(monkeypatch):
    import sys
    import types

    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    monkeypatch.setattr(kvl_inwait, "install_mq_hook", lambda: None)
    fake_exp_envs = types.ModuleType("vllm_torchtpu.models.qwen4_exp.experimental.envs")
    fake_exp_envs.QWEN4_EXP_PD_BATCHED_ADMISSION = True
    fake_exp_envs.QWEN4_EXP_PD_LANDX_DEFER_REPACK = True
    fake_exp_envs.QWEN4_EXP_PD_DEFER_LOAD_SUBMIT = True
    monkeypatch.setitem(
        sys.modules,
        "vllm_torchtpu.models.qwen4_exp.experimental.envs",
        fake_exp_envs,
    )
    line = kvl_inwait.engage(_FakeWorker(staging=_FakeStaging()))
    assert line is not None
    assert "batched_admission=1 landx=1 defer_submit=1" in line


def test_install_mq_hook_real_spin_condition_and_step_stats(monkeypatch):
    import time

    from vllm.distributed.device_communicators.shm_broadcast import SpinCondition

    orig_wait = SpinCondition.wait
    monkeypatch.setattr(SpinCondition, "wait", orig_wait)

    # Disabled by default: install_mq_hook() is a no-op.
    kvl_inwait.install_mq_hook()
    assert SpinCondition.wait is orig_wait

    monkeypatch.setattr(kvl_inwait, "ENABLED", True)
    kvl_inwait.install_mq_hook()
    patched_wait = SpinCondition.wait
    assert getattr(patched_wait, kvl_inwait._PATCH_FLAG, False) is True
    # Second call is idempotent (does not double-wrap).
    kvl_inwait.install_mq_hook()
    assert SpinCondition.wait is patched_wait

    staging = _FakeStaging()
    w = _FakeWorker(staging=staging)
    kvl_inwait.engage(w)
    assert SpinCondition.wait is patched_wait

    p1 = (7, [[0]], 16)
    p2 = (8, [[1]], 16)
    w._pending_repacks["r1"] = p1
    w._pending_repacks["r2"] = p2
    kvl_inwait.enqueue("r1")
    kvl_inwait.enqueue("r2")

    cond = object.__new__(SpinCondition)
    cond.is_reader = True
    cond.last_read = time.monotonic()
    cond.busy_loop_s = 10.0
    cond.wait(timeout_ms=0)
    assert staging.calls == [(7, [[0]], 16)]
    assert kvl_inwait._S.planned["mq"] == 1
    assert kvl_inwait.run_units(None, "mq", limit=1) == 1

    # step() prunes stale plans on 64-step boundaries while keeping live ones.
    del w._pending_repacks["r1"]
    kvl_inwait._S.steps = 63
    kvl_inwait.step()
    assert list(kvl_inwait._S.plans) == ["r2"]
    kvl_inwait.note_submit_first()
    stats_line = kvl_inwait.log_stats()
    assert "submit_first=1" in stats_line
    assert kvl_inwait.event_pending(None) is False
