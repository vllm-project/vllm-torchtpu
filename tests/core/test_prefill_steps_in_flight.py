# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PREFILL_STEPS_IN_FLIGHT deepens the batch queue of prefill servers only."""

import contextlib
from collections import deque
from types import SimpleNamespace

import pytest
from vllm.config import VllmConfig
from vllm.v1.engine.core import DPEngineCoreProc

from vllm_torchtpu.core import prefill_steps_in_flight


@pytest.mark.parametrize(
    ("steps", "async_scheduling", "role", "expected"),
    [
        ("2", True, "kv_producer", 2),
        ("3", True, "kv_producer", 3),
        ("3", False, "kv_producer", 1),
        ("3", True, "kv_consumer", 2),
        ("3", True, "kv_both", 2),
        ("3", True, None, 2),
    ],
)
def test_depth(monkeypatch, steps, async_scheduling, role, expected):
    monkeypatch.setenv("VLLM_TPU_PREFILL_STEPS_IN_FLIGHT", steps)
    # Restores the stock property after the test.
    monkeypatch.setattr(
        VllmConfig, "max_concurrent_batches", VllmConfig.max_concurrent_batches
    )
    for name in ("step_with_batch_queue", "execute_dummy_batch"):
        monkeypatch.setattr(
            DPEngineCoreProc, name, getattr(DPEngineCoreProc, name), raising=False
        )
    prefill_steps_in_flight.install_if_enabled()
    kv = role and SimpleNamespace(
        is_kv_producer=role != "kv_consumer", is_kv_consumer=role != "kv_producer"
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        use_v2_model_runner=False,
        kv_transfer_config=kv,
    )
    assert VllmConfig.max_concurrent_batches.fget(config) == expected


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
    prefill_steps_in_flight._send_dummies_ahead()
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
    assert contributed == [["send step0"], ["send step1"], ["send step2"]] + [["send dummy"]] * 6
    assert sum(name != "empty" for name in worker.unread) <= 3
