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
"""CPU unit tests for engine-side wave push/settle scheduling in pp_push."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed import pp_push


class _FakeExecutor:
    """Minimal stand-in for MultiprocExecutor recording collective_rpc calls."""

    def __init__(self, stages: int):
        self.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=stages)
        )
        self.output_rank = stages - 1
        self.rpcs: list[tuple[str, bool]] = []

    def execute_model(self, scheduler_output, non_block: bool = False):
        f: Future = Future()
        f.set_result(("exec", scheduler_output))
        return f if non_block else f.result()

    def sample_tokens(self, grammar_output, non_block: bool = False):
        f: Future = Future()
        f.set_result(("sample", grammar_output))
        return f if non_block else f.result()

    def collective_rpc(self, method, *args, non_block: bool = False, **kwargs):
        self.rpcs.append((str(method), non_block))
        f: Future = Future()
        f.set_result(method)
        return f if non_block else f.result()


def _install_wave_patch(monkeypatch, cls):
    monkeypatch.setenv("TPU_PP_HANDOFF", "wave")
    monkeypatch.setattr(pp_push, "_widen_rpc_ring", lambda *_a: None)
    monkeypatch.setattr(pp_push, "_raise_steps_in_flight", lambda *_a: None)
    monkeypatch.setattr(pp_push, "_install_take_draft_token_ids", lambda *_a: None)
    import vllm.v1.executor.multiproc_executor as mp_exec

    monkeypatch.setattr(mp_exec, "MultiprocExecutor", cls)
    pp_push.patch_executor_for_pp_wave(
        SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
    )


def _so(name: str):
    return SimpleNamespace(name=name, total_num_scheduled_tokens=1)


@pytest.mark.parametrize("stages,expected_pushes", [(2, 0), (3, 0), (4, 1)])
def test_wave_pushes_for_older_step_and_settles_once_on_newest(
    monkeypatch, stages, expected_pushes
):
    class Exec(_FakeExecutor):
        pass

    _install_wave_patch(monkeypatch, Exec)
    ex = Exec(stages)

    # Dispatch two steps in flight; wait on step 1 (older), then step 2 (newest).
    so1, so2 = _so("s1"), _so("s2")
    f1 = ex.execute_model(so1, non_block=True)
    s1 = ex.sample_tokens("g1", non_block=True)
    f2 = ex.execute_model(so2, non_block=True)
    s2 = ex.sample_tokens("g2", non_block=True)

    assert f1.result() == ("exec", so1)
    pushes = [m for m, _ in ex.rpcs if m == "pp_push"]
    settles = [m for m, _ in ex.rpcs if m == "pp_settle"]
    assert len(pushes) == expected_pushes
    assert len(settles) == 0

    # Waiting on sample_tokens for step 1 sends no extra pushes.
    assert s1.result() == ("sample", "g1")
    assert len([m for m, _ in ex.rpcs if m == "pp_push"]) == expected_pushes

    # Waiting on step 2 (the newest step) sends pp_settle once per burst.
    assert f2.result() == ("exec", so2)
    assert s2.result() == ("sample", "g2")
    assert [m for m, _ in ex.rpcs if m == "pp_settle"] == ["pp_settle"]


def test_blocking_non_step_collective_rpc_settles_first(monkeypatch):
    class Exec(_FakeExecutor):
        pass

    _install_wave_patch(monkeypatch, Exec)
    ex = Exec(stages=4)

    ex.execute_model(_so("s1"), non_block=True)
    assert ex.collective_rpc("start_profile") == "start_profile"
    assert ex.rpcs == [("pp_settle", True), ("start_profile", False)]


def test_push_future_exception_triggers_before_waiting(monkeypatch):
    class Exec(_FakeExecutor):
        def execute_model(self, scheduler_output, non_block: bool = False):
            f: Future = Future()
            f.set_exception(RuntimeError("boom"))
            return f

    _install_wave_patch(monkeypatch, Exec)
    ex = Exec(stages=3)
    fut = ex.execute_model(_so("s1"), non_block=True)
    exc = fut.exception()
    assert isinstance(exc, RuntimeError)
    assert [m for m, _ in ex.rpcs] == ["pp_settle"]
