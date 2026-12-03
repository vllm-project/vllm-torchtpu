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
"""CPU unit tests for TPU_PP_LAZY_PUSH (core/pp_lazy_step.py)."""

import contextlib
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

from vllm_torchtpu.core import pp_lazy_step
from vllm_torchtpu.core.pp_lazy_step import (
    LazyPushStepper,
    _carries_state,
    _lazy_push_blocker,
    patch_engine_core_for_lazy_push,
)
from vllm_torchtpu.distributed import pp_push


def _empty_scheduler_output(**overrides) -> SchedulerOutput:
    kwargs = dict(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    if "num_common_prefix_blocks" in SchedulerOutput.__dataclass_fields__:
        kwargs["num_common_prefix_blocks"] = []
    kwargs.update(overrides)
    return SchedulerOutput(**kwargs)


def test_carries_state_distinguishes_empty_and_stateful_scheduler_outputs():
    assert _carries_state(_empty_scheduler_output()) is False
    assert _carries_state(_empty_scheduler_output(finished_req_ids={"r0"})) is True
    cached = CachedRequestData.make_empty()
    cached.req_ids.append("r1")
    assert _carries_state(_empty_scheduler_output(scheduled_cached_reqs=cached)) is True


class _FakeSocket:
    def __init__(self):
        self.ready = True

    def poll(self, _timeout: int) -> int:
        return 1 if self.ready else 0


class _FakeFuture(Future):
    def __init__(self, result_value):
        super().__init__()
        self._result_value = result_value
        self._tpu_last_stage_reply = True

    def _wait_for_response(self):
        if not self.done():
            self.set_result(self._result_value)


class _FakeExecutor:
    def __init__(self, stages: int):
        self.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=stages)
        )
        self.output_rank = stages - 1
        self.socket = _FakeSocket()
        self.response_mqs = {
            self.output_rank: SimpleNamespace(
                remote_socket=self.socket, _is_remote_reader=True
            )
        }
        self.futures_queue: deque = deque()
        self.kv_output_aggregator = None
        self.ec_output_aggregator = None
        self.rpcs: list[str] = []
        self._drains = [True] * stages
        self.wave = pp_push.wave_state(self)
        self.wave.lazy = True

    def execute_model(self, scheduler_output, non_block: bool = False):
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.wave.dispatched()
        fut = _FakeFuture(("exec", scheduler_output))
        self.futures_queue.appendleft(fut)
        return fut

    def sample_tokens(self, grammar_output, non_block: bool = False):
        fut = _FakeFuture(("sample", grammar_output))
        self.futures_queue.appendleft(fut)
        return fut

    def collective_rpc(self, method, *args, non_block: bool = False, **kwargs):
        self.rpcs.append(str(method))
        if method == "pp_drains_before_handoff":
            return list(self._drains)
        fut = _FakeFuture(method)
        if non_block:
            self.futures_queue.appendleft(fut)
            return fut
        return method


class _FakeScheduler:
    def __init__(self, outputs):
        self._outputs = deque(outputs)
        self.updated = []

    def has_requests(self) -> bool:
        return bool(self._outputs)

    def schedule(self, _throttle: bool = False):
        return self._outputs.popleft()

    def get_grammar_bitmask(self, _so):
        return None

    def update_from_output(self, so, model_output):
        self.updated.append((so, model_output))
        return {0: model_output}


def _make_core(stages: int, scheduled_outputs):
    executor = _FakeExecutor(stages)
    scheduler = _FakeScheduler(scheduled_outputs)
    return SimpleNamespace(
        model_executor=executor,
        scheduler=scheduler,
        is_pooling_model=False,
        async_scheduling=False,
        batch_queue=deque(),
        _should_throttle_prefills=lambda: False,
        capture_iteration_details=lambda _so: contextlib.nullcontext(None),
        log_error_detail=lambda _so: contextlib.nullcontext(),
        _process_aborts_queue=lambda: None,
        _attach_iteration_details=lambda _out, _details: None,
    )


def test_lazy_push_stepper_lone_request_pushes_then_settles_and_drops_empty():
    so_real = _empty_scheduler_output(
        total_num_scheduled_tokens=4, num_scheduled_tokens={"r0": 4}
    )
    so_empty = _empty_scheduler_output()
    so_finish = _empty_scheduler_output(finished_req_ids={"r0"})
    core = _make_core(stages=4, scheduled_outputs=[so_real, so_empty, so_finish])
    stepper = LazyPushStepper(core)

    # Step 1: dispatches so_real.
    core.model_executor.socket.ready = False
    outputs, active = stepper.step()
    assert outputs is None and active is True

    # Step 2: so_empty is dropped without sending.
    stepper.step()
    assert stepper.dropped == 1

    # Step 3: so_finish carries state, so it is dispatched.
    stepper.step()
    assert len(stepper.in_flight) == 2

    # Allow replies to drain: lone real request on 4 stages needs 2 pushes
    # (stages - 2) and then 1 settle once in_flight empties.
    core.model_executor.socket.ready = True
    for _ in range(10):
        stepper.step()
        if not stepper.in_flight and not stepper.wave.open:
            break

    assert core.model_executor.rpcs.count("pp_push") == 2
    assert core.model_executor.rpcs.count("pp_settle") == 1
    assert len(core.scheduler.updated) == 2


def test_lazy_push_stepper_slot_trimming_advances_first_slot():
    # Burst of 6 real steps on 4 stages advances first_slot past 0.
    outputs_list = [
        _empty_scheduler_output(
            total_num_scheduled_tokens=4, num_scheduled_tokens={f"r{i}": 4}
        )
        for i in range(6)
    ]
    core = _make_core(stages=4, scheduled_outputs=outputs_list)
    stepper = LazyPushStepper(core)
    core.model_executor.socket.ready = True

    for _ in range(25):
        stepper.step()
        if not core.scheduler.has_requests() and not stepper.in_flight:
            break

    assert stepper.first_slot > 0
    assert len(stepper.slots) <= 4
    assert stepper._others(stepper.first_slot + len(stepper.slots)) >= 0.0
    assert core.model_executor.rpcs.count("pp_settle") == 1


@pytest.mark.parametrize(
    "handoff,pp_size,should_patch",
    [
        ("wave", 3, True),
        ("ring", 3, False),
        ("buffered", 3, False),
        ("wave", 2, False),
    ],
)
def test_patch_engine_core_for_lazy_push_guards(
    monkeypatch, handoff, pp_size, should_patch
):
    import vllm.v1.engine.core as engine_core_mod

    class FakeEngineCore:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(engine_core_mod, "EngineCore", FakeEngineCore)
    monkeypatch.setenv("TPU_PP_LAZY_PUSH", "1")
    monkeypatch.setenv("TPU_PP_HANDOFF", handoff)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size)
    )

    patch_engine_core_for_lazy_push(cfg)
    assert getattr(FakeEngineCore, "_tpu_pp_lazy_patch", False) is should_patch


def test_lazy_push_blocker_checks_and_non_step_rpc_settles(monkeypatch):
    import vllm.v1.executor.multiproc_executor as mp_exec

    class FakeMPExec(_FakeExecutor):
        _tpu_pp_wave_patch = True

    monkeypatch.setattr(mp_exec, "MultiprocExecutor", FakeMPExec)
    core = _make_core(stages=4, scheduled_outputs=[])
    core.model_executor = FakeMPExec(4)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4, data_parallel_size=1, enable_fault_tolerance=False
        ),
        speculative_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
    )
    assert _lazy_push_blocker(core, cfg) is None

    cfg.parallel_config.data_parallel_size = 2
    assert _lazy_push_blocker(core, cfg) == "data parallelism"
    cfg.parallel_config.data_parallel_size = 1

    core.model_executor._drains = [True, False, True, True]
    assert (
        _lazy_push_blocker(core, cfg)
        == "stages that hand off without draining the slice"
    )

    # _patch_collective_rpc settles before non-step RPCs when wave.lazy is True.
    pp_lazy_step._patch_collective_rpc()
    core.model_executor.wave.dispatched()
    core.model_executor.collective_rpc("start_profile")
    assert core.model_executor.rpcs[-2:] == ["pp_settle", "start_profile"]
