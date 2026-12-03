# SPDX-License-Identifier: Apache-2.0
"""TPU_STAGE_TIMING_WITH_CONNECTOR_ONLY: no device events without a KV connector."""

import contextlib
from types import SimpleNamespace

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.runner import stage_timing, tpu_runner
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming, UnreadStageTiming

pytestmark = pytest.mark.cpu_test

STAGES = ("main_forward", "sample", "sampled_token_d2h", "draft_context_update")


@pytest.fixture
def events(monkeypatch):
    """Counts the device events the timer creates and records."""
    counts = {"created": 0, "recorded": 0}

    class FakeEvent:
        def __init__(self):
            counts["created"] += 1

        def record(self):
            counts["recorded"] += 1

        def synchronize(self):
            pass

    monkeypatch.setattr(stage_timing, "TpuEvent", FakeEvent)
    return counts


def _runner(monkeypatch, switch_on, connector):
    monkeypatch.setenv(
        "TPU_STAGE_TIMING_WITH_CONNECTOR_ONLY", "1" if switch_on else "0"
    )
    monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(
        tpu_runner, "set_current_vllm_config", lambda config: contextlib.nullcontext()
    )
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.vllm_config = None
    runner.kv_cache_manager = SimpleNamespace(initialize_kv_cache=lambda config: None)
    runner._profiler_rank = 3
    runner._init_stage_timing(runner._profiler_rank)
    return runner


def test_unread_timer_runs_the_stage_and_keeps_nothing(events):
    timing = UnreadStageTiming()
    ran = []
    with timing.stage("main_forward"):
        ran.append("stage")
    with timing.host_stage("output_assembly"):
        ran.append("host")
    with pytest.raises(ValueError), timing.stage("sample"):
        raise ValueError
    assert ran == ["stage", "host"]
    assert timing.take_samples() == ([], [])
    assert events == {"created": 0, "recorded": 0}


def test_timer_records_2_events_per_stage(events):
    timing = RunnerStageTiming(0)
    before = events["recorded"]
    for name in STAGES:
        with timing.stage(name):
            pass
    assert events["recorded"] - before == 2 * len(STAGES)
    cpu, _ = timing.take_samples()
    assert tuple(sample[1] for sample in cpu) == STAGES


def test_switch_on_without_connector_records_no_event(monkeypatch, events):
    runner = _runner(monkeypatch, switch_on=True, connector=False)
    runner.initialize_kv_cache(None)
    assert isinstance(runner._stage_timing, UnreadStageTiming)
    for name in STAGES:
        with runner._stage_timing.stage(name):
            pass
    assert events == {"created": 0, "recorded": 0}


def test_switch_on_with_connector_times_the_stages(monkeypatch, events):
    runner = _runner(monkeypatch, switch_on=True, connector=True)
    assert isinstance(runner._stage_timing, UnreadStageTiming)
    runner.initialize_kv_cache(None)
    assert isinstance(runner._stage_timing, RunnerStageTiming)
    assert runner._stage_timing._rank == "3"


@pytest.mark.parametrize("connector", [False, True])
def test_switch_off_keeps_the_timer(monkeypatch, events, connector):
    runner = _runner(monkeypatch, switch_on=False, connector=connector)
    timing = runner._stage_timing
    runner.initialize_kv_cache(None)
    assert isinstance(timing, RunnerStageTiming)
    assert runner._stage_timing is timing


def test_no_connector_step_takes_empty_samples(monkeypatch, events):
    runner = _runner(monkeypatch, switch_on=True, connector=False)
    assert envs.TPU_STAGE_TIMING_WITH_CONNECTOR_ONLY
    assert runner.get_finished_kv_transfers(None) == (
        None,
        None,
        None,
        set(),
        None,
        None,
    )
