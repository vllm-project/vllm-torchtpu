# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_STEPS_IN_FLIGHT deepens the batch queue under async scheduling."""

import contextlib
from collections import deque
from types import SimpleNamespace

import pytest
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.engine.core import DPEngineCoreProc

from vllm_torchtpu.core import steps_in_flight
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


@pytest.mark.parametrize(
    ("steps", "async_scheduling", "expected"),
    [("2", True, 2), ("3", True, 3), ("3", False, 1)],
)
def test_depth(monkeypatch, steps, async_scheduling, expected):
    monkeypatch.setenv("VLLM_TPU_STEPS_IN_FLIGHT", steps)
    # Restores the stock property after the test.
    monkeypatch.setattr(
        VllmConfig, "max_concurrent_batches", VllmConfig.max_concurrent_batches
    )
    for name in ("step_with_batch_queue", "execute_dummy_batch"):
        monkeypatch.setattr(
            DPEngineCoreProc, name, getattr(DPEngineCoreProc, name), raising=False
        )
    steps_in_flight.install_if_enabled()
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        use_v2_model_runner=False,
    )
    assert VllmConfig.max_concurrent_batches.fget(config) == expected


@pytest.mark.parametrize(
    ("steps", "max_tokens", "refused"),
    [("3", 8, True), ("3", 1, False), ("2", 8, False)],
)
def test_a_grammar_needs_the_step_before(monkeypatch, steps, max_tokens, refused):
    monkeypatch.setenv("VLLM_TPU_STEPS_IN_FLIGHT", steps)
    params = SamplingParams(
        max_tokens=max_tokens, structured_outputs=StructuredOutputsParams(regex="a+")
    )
    with (
        pytest.raises(ValueError, match="VLLM_TPU_STEPS_IN_FLIGHT")
        if refused
        else contextlib.nullcontext()
    ):
        TpuPlatform.validate_request(None, params)


class _Worker:
    """An executor whose replies arrive in order, as MultiprocExecutor's do."""

    output_rank = 0
    is_sleeping = False

    def __init__(self):
        self.log = []  # "send 0", "wait 0", ...
        self.unread = deque()

    def _send(self, name):
        self.log.append(f"send {name}")
        self.unread.append(name)

        def result():
            while name in self.unread:
                self.log.append(f"wait {self.unread.popleft()}")
            return SimpleNamespace()

        return SimpleNamespace(result=result)

    def execute_model(self, scheduler_output, non_block=False):
        tokens = scheduler_output.total_num_scheduled_tokens
        return self._send(f"step{scheduler_output.n}" if tokens else "empty")

    def execute_dummy_batch(self):
        self.collective_rpc("execute_dummy_batch")

    def collective_rpc(self, method, non_block=False, unique_reply_rank=None):
        assert method == "execute_dummy_batch"
        reply = self._send("dummy")
        return reply if non_block else reply.result()


@pytest.mark.parametrize("requests_wait", [True, False])
def test_rank_without_work_sends_its_dummy_before_it_waits(monkeypatch, requests_wait):
    """Lockstep peers wait for the dummy, so it may not wait for a device step."""
    for name in ("step_with_batch_queue", "execute_dummy_batch"):
        monkeypatch.setattr(
            DPEngineCoreProc, name, getattr(DPEngineCoreProc, name), raising=False
        )
    steps_in_flight._send_dummies_ahead()
    worker = _Worker()
    engine = DPEngineCoreProc.__new__(DPEngineCoreProc)
    steps = iter(range(100))

    def schedule(throttle):
        n = next(steps)
        return SimpleNamespace(
            n=n,
            total_num_scheduled_tokens=2048 if n < 3 else 0,
            pending_structured_output_tokens=False,
        )

    n_done = [0]
    vars(engine).update(
        batch_queue=deque(maxlen=3),
        batch_queue_size=3,
        engines_running=True,
        model_executor=worker,
        is_mm_encoder_only=False,
        is_pooling_model=True,  # one future per step: no separate sampling call
        scheduler=SimpleNamespace(
            has_requests=lambda: requests_wait or n_done[0] < 3,
            schedule=schedule,
            update_from_output=lambda *_: {},
        ),
    )
    monkeypatch.setattr(engine, "_should_throttle_prefills", lambda: False)
    monkeypatch.setattr(engine, "_process_aborts_queue", lambda: None)
    monkeypatch.setattr(engine, "_attach_iteration_details", lambda *_: None)
    monkeypatch.setattr(engine, "capture_iteration_details", contextlib.nullcontext)
    monkeypatch.setattr(engine, "log_error_detail", contextlib.nullcontext)
    contributed = []
    for _ in range(9):
        sent = len(worker.log)
        _, executed = engine.step_with_batch_queue()
        n_done[0] += executed
        if not executed:  # as run_busy_loop does
            engine.execute_dummy_batch()
        new = [e for e in worker.log[sent:] if e != "send empty"]
        contributed.append([e for e in new if e.startswith("send")])
        if not executed and len(contributed) == 4:
            assert new[0] == "send dummy"  # before any "wait"
    # One lockstep step per iteration, and never more than the depth ahead.
    with_tokens = [["send step0"], ["send step1"], ["send step2"]]
    assert contributed == with_tokens + [["send dummy"]] * 6
    assert sum(name != "empty" for name in worker.unread) <= 3
