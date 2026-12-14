# SPDX-License-Identifier: Apache-2.0
"""TPU_PROFILE_GATE_MIN_REQS: the worker profiler starts only once a step
schedules enough requests, and runs TPU_PROFILE_GATE_DURATION_S seconds."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.worker.test_tpu_worker import _build_worker, _make_vllm_config


def _so(n):
    return SimpleNamespace(num_scheduled_tokens={f"r{i}": 8 for i in range(n)})


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.delenv("USE_PHASED_PROFILER", raising=False)
    w = _build_worker(_make_vllm_config(profiler_torch_dir="/tmp/unused"))
    w.model_runner = MagicMock()
    w._profile_start = MagicMock()
    w._profile_stop = MagicMock()
    return w


def test_gate_off_start_and_stop_are_immediate(worker, monkeypatch):
    monkeypatch.delenv("TPU_PROFILE_GATE_MIN_REQS", raising=False)
    worker.profile(is_start=True, profile_prefix="p")
    worker._profile_start.assert_called_once_with("p", None)
    worker.execute_model(_so(1))
    worker.profile(is_start=False)
    worker._profile_stop.assert_called_once_with()
    assert worker.profile_gate is None and worker.profile_gate_t0 is None


def test_start_only_arms_until_enough_requests(worker, monkeypatch):
    monkeypatch.setenv("TPU_PROFILE_GATE_MIN_REQS", "3")
    worker.profile(is_start=True, profile_prefix="p", profiler_kwargs={"k": 1})
    worker._profile_start.assert_not_called()
    assert worker.profile_gate == ("p", {"k": 1})
    worker.execute_model(_so(1))
    worker.execute_model(_so(2))
    worker._profile_start.assert_not_called()
    with patch("vllm_torchtpu.worker.tpu_worker.time.monotonic", return_value=100.0):
        worker.execute_model(_so(3))
    worker._profile_start.assert_called_once_with("p", {"k": 1})
    assert worker.profile_gate is None and worker.profile_gate_t0 == 100.0
    # the model step still runs on every call
    assert worker.model_runner.execute_model.call_count == 3


def test_trace_stops_itself_after_duration_and_defers_early_stop(worker, monkeypatch):
    monkeypatch.setenv("TPU_PROFILE_GATE_MIN_REQS", "2")
    monkeypatch.setenv("TPU_PROFILE_GATE_DURATION_S", "8")
    worker.profile(is_start=True)
    mono = "vllm_torchtpu.worker.tpu_worker.time.monotonic"
    with patch(mono, return_value=10.0):
        worker.execute_model(_so(2))
    worker.profile(is_start=False)  # the recipe's stop arrives early
    worker._profile_stop.assert_not_called()
    with patch(mono, return_value=17.9):
        worker.execute_model(_so(1))  # fewer requests later do not stop it early
    worker._profile_stop.assert_not_called()
    with patch(mono, return_value=18.0):
        worker.execute_model(_so(1))
    worker._profile_stop.assert_called_once_with()
    assert worker.profile_gate is None and worker.profile_gate_t0 is None
    with patch(mono, return_value=30.0):
        worker.execute_model(_so(5))  # no re-arm without a new start request
    worker._profile_start.assert_called_once()


def test_stop_before_gate_opens_keeps_it_armed(worker, monkeypatch):
    monkeypatch.setenv("TPU_PROFILE_GATE_MIN_REQS", "4")
    worker.profile(is_start=True)
    worker.profile(is_start=False)
    worker._profile_stop.assert_not_called()
    assert worker.profile_gate is not None
    worker.execute_model(_so(4))
    worker._profile_start.assert_called_once()


def test_second_start_while_armed_is_ignored(worker, monkeypatch):
    monkeypatch.setenv("TPU_PROFILE_GATE_MIN_REQS", "2")
    worker.profile(is_start=True, profile_prefix="a")
    worker.profile(is_start=True, profile_prefix="b")
    assert worker.profile_gate == ("a", None)


def test_envs_defaults(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_PROFILE_GATE_MIN_REQS", raising=False)
    monkeypatch.delenv("TPU_PROFILE_GATE_DURATION_S", raising=False)
    assert envs.TPU_PROFILE_GATE_MIN_REQS == 0
    assert envs.TPU_PROFILE_GATE_DURATION_S == 8.0
