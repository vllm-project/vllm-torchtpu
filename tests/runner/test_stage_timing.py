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
"""Stage metrics must retain event time without waiting on the serving thread."""

import contextlib
import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_torchtpu.runner import stage_timing


@pytest.fixture
def events(monkeypatch):
    created = []

    def make_event(*, enable_timing):
        assert enable_timing
        event = MagicMock(spec=["record", "query", "elapsed_time", "synchronize"])
        event.query.return_value = False
        event.synchronize.side_effect = AssertionError("Timing must not synchronize")
        created.append(event)
        return event

    factory = MagicMock(side_effect=make_event)
    factory.events = created
    monkeypatch.setattr(stage_timing, "TpuEvent", factory)
    return factory


@pytest.mark.parametrize("milliseconds", [0.0, 12.5])
def test_completed_event_time_does_not_depend_on_collection_delay(
    events, monkeypatch, milliseconds
):
    clock = iter([100.0, 100.25])
    monkeypatch.setattr(
        stage_timing, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    timing = stage_timing.RunnerStageTiming(3)
    events.assert_not_called()
    with timing.stage("main_forward"):
        pass
    # Each stage owns two events; collecting reads their recorded interval,
    # without taking another host clock reading or synchronizing either event.
    start, end = events.events
    end.query.return_value = True
    start.elapsed_time.return_value = milliseconds
    assert timing.take_samples() == (
        [("3", "main_forward", 0.25)],
        [("3", "main_forward", milliseconds / 1000)],
    )
    start.elapsed_time.assert_called_once_with(end)
    assert timing.take_samples() == ([], [])


def test_incomplete_event_is_retained_without_waiting(events):
    timing = stage_timing.RunnerStageTiming(0)
    with timing.stage("sample"):
        pass
    start, end = events.events
    cpu, device = timing.take_samples()
    assert [sample[:2] for sample in cpu] == [("0", "sample")]
    assert device == []
    start.elapsed_time.assert_not_called()
    end.query.return_value = True
    start.elapsed_time.return_value = 2.0
    assert timing.take_samples() == ([], [("0", "sample", 0.002)])


def test_active_nested_stage_counts_toward_capacity(events, monkeypatch):
    monkeypatch.setattr(
        stage_timing.RunnerStageTiming, "MAX_IN_FLIGHT_DEVICE_TIMINGS", 1
    )
    timing = stage_timing.RunnerStageTiming(0)
    with timing.stage("main_forward"):
        with timing.stage("sample"):
            pass
        cpu, device = timing.take_samples()
        assert [sample[:2] for sample in cpu] == [("0", "sample")]
        assert device == []
        events.events[1].query.assert_not_called()
    # The queued outer stage still occupies the slot after its context closes.
    with timing.stage("draft_propose"):
        pass
    assert events.call_count == 2
    start, end = events.events
    start.elapsed_time.return_value = 3.0
    end.query.return_value = True
    cpu, device = timing.take_samples()
    assert [sample[:2] for sample in cpu] == [
        ("0", "main_forward"),
        ("0", "draft_propose"),
    ]
    assert device == [("0", "main_forward", 0.003)]
    with timing.stage("sample"):
        pass
    assert events.call_count == 4


def test_stage_exception_still_records_end_event(events):
    timing = stage_timing.RunnerStageTiming(0)
    with (
        pytest.raises(ValueError, match="stage body"),
        timing.stage("main_forward"),
    ):
        raise ValueError("stage body")
    start, end = events.events
    end.record.assert_called_once_with()
    end.query.return_value = True
    start.elapsed_time.return_value = 4.0
    cpu, device = timing.take_samples()
    assert [sample[:2] for sample in cpu] == [("0", "main_forward")]
    assert device == [("0", "main_forward", 0.004)]


def test_completed_stages_are_drained_in_record_order(events):
    timing = stage_timing.RunnerStageTiming(0)
    for stage in ("main_forward", "sample"):
        with timing.stage(stage):
            pass
    first_start, first_end, second_start, second_end = events.events
    second_end.query.return_value = True
    assert timing.take_samples()[1] == []
    first_end.query.return_value = True
    first_start.elapsed_time.return_value = 1.0
    second_start.elapsed_time.return_value = 2.0
    assert timing.take_samples() == (
        [],
        [("0", "main_forward", 0.001), ("0", "sample", 0.002)],
    )


@pytest.mark.parametrize("env_value", [None, "0", "false"])
def test_perfetto_disabled_emits_nothing_and_skips_ns_clocks(
    events, monkeypatch, env_value
):
    if env_value is None:
        monkeypatch.delenv("TPU_HOST_STAGE_PERFETTO", raising=False)
    else:
        monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", env_value)
    clock = iter([10.0, 10.5, 20.0, 20.25])
    # Deliberately omit time_ns / perf_counter_ns to prove the disabled fast
    # path never touches them.
    monkeypatch.setattr(
        stage_timing, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(3, perfetto_sink=lines.append)

    with timing.stage("main_forward"):
        pass
    with timing.host_stage("output_assembly"):
        pass
    ctx = timing.perfetto_stage("prepare_inputs")
    assert ctx is stage_timing._NULL_CONTEXT
    with ctx:
        pass

    assert lines == []
    cpu, device = timing.take_samples()
    assert cpu == [("3", "main_forward", 0.5), ("3", "output_assembly", 0.25)]
    assert device == []


@pytest.mark.parametrize("env_value", ["1", "true"])
def test_perfetto_enabled_emits_utc_ts_and_monotonic_dur(
    events, monkeypatch, env_value
):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", env_value)
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", "0")
    wall_ns = iter(
        [
            1_700_000_000_123_456_999,
            1_700_000_000_200_000_000,
            1_700_000_000_300_000_500,
        ]
    )
    mono_ns = iter([1_000_000, 1_450_900, 2_000_000, 2_125_000, 3_000_000, 3_080_400])
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: next(wall_ns),
            perf_counter_ns=lambda: next(mono_ns),
        ),
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(7, perfetto_sink=lines.append)

    with timing.stage("main_forward"):
        pass
    with timing.host_stage("output_assembly"):
        pass
    with timing.perfetto_stage("prepare_inputs"):
        pass

    assert lines == [
        "host-stage: name=main_forward ts=1700000000123456 dur=450 rank=7\n",
        "host-stage: name=output_assembly ts=1700000000200000 dur=125 rank=7\n",
        "host-stage: name=prepare_inputs ts=1700000000300000 dur=80 rank=7\n",
    ]
    # perfetto_stage must not pollute RunnerStageTiming.take_samples().
    start, end = events.events
    end.query.return_value = True
    start.elapsed_time.return_value = 5.0
    cpu, device = timing.take_samples()
    assert cpu == [
        ("7", "main_forward", 450_900 / 1e9),
        ("7", "output_assembly", 125_000 / 1e9),
    ]
    assert device == [("7", "main_forward", 0.005)]


def test_perfetto_saturation_fallback_emits_once(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", "0")
    monkeypatch.setattr(
        stage_timing.RunnerStageTiming, "MAX_IN_FLIGHT_DEVICE_TIMINGS", 1
    )
    wall_ns = iter([10_000_000, 20_000_000])
    mono_ns = iter([1_000, 2_000, 5_000, 9_000])
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: next(wall_ns),
            perf_counter_ns=lambda: next(mono_ns),
        ),
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(1, perfetto_sink=lines.append)

    with timing.stage("main_forward"), timing.stage("sample"):
        pass

    assert lines == [
        "host-stage: name=sample ts=20000 dur=3 rank=1\n",
        "host-stage: name=main_forward ts=10000 dur=8 rank=1\n",
    ]


def test_perfetto_emits_span_when_stage_body_raises(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    wall_ns = iter([1_000_000, 2_000_000, 3_000_000])
    mono_ns = iter([0, 10_000, 0, 20_000, 0, 30_000])
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: next(wall_ns),
            perf_counter_ns=lambda: next(mono_ns),
        ),
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(0, perfetto_sink=lines.append)

    for ctx_fn, name in (
        (timing.stage, "main_forward"),
        (timing.host_stage, "output_assembly"),
        (timing.perfetto_stage, "prepare_inputs"),
    ):
        with pytest.raises(RuntimeError, match="boom"), ctx_fn(name):
            raise RuntimeError("boom")

    assert lines == [
        "host-stage: name=main_forward ts=1000 dur=10 rank=0\n",
        "host-stage: name=output_assembly ts=2000 dur=20 rank=0\n",
        "host-stage: name=prepare_inputs ts=3000 dur=30 rank=0\n",
    ]
    events.events[1].record.assert_called_once_with()


def test_perfetto_clamps_negative_monotonic_delta_to_zero(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", "0")
    wall_ns = iter([5_000_000, 6_000_000, 7_000_000])
    mono_ns = iter([5_000, 1_000, 5_000, 1_000, 5_000, 1_000])
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: next(wall_ns),
            perf_counter_ns=lambda: next(mono_ns),
        ),
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(4, perfetto_sink=lines.append)

    with timing.stage("main_forward"):
        pass
    with timing.host_stage("output_assembly"):
        pass
    with timing.perfetto_stage("dp_coord"):
        pass

    assert lines == [
        "host-stage: name=main_forward ts=5000 dur=0 rank=4\n",
        "host-stage: name=output_assembly ts=6000 dur=0 rank=4\n",
        "host-stage: name=dp_coord ts=7000 dur=0 rank=4\n",
    ]


def test_perfetto_default_sink_writes_to_stderr_dynamically(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", "0")
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: 9_000_000,
            perf_counter_ns=iter([10_000, 25_000]).__next__,
        ),
    )
    # Construct before redirect_stderr so the test proves sys.stderr.write is
    # resolved dynamically at emit time rather than captured in __init__.
    timing = stage_timing.RunnerStageTiming(2)
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf), timing.perfetto_stage("update_states"):
        pass

    assert buf.getvalue() == "host-stage: name=update_states ts=9000 dur=15 rank=2\n"


def test_perfetto_constructor_override_takes_precedence_over_env(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    lines_off: list[str] = []
    timing_off = stage_timing.RunnerStageTiming(
        0, emit_perfetto=False, perfetto_sink=lines_off.append
    )
    assert timing_off.perfetto_stage("prepare_inputs") is stage_timing._NULL_CONTEXT
    with timing_off.host_stage("output_assembly"):
        pass
    assert lines_off == []

    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "0")
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: 12_000_000,
            perf_counter_ns=iter([100_000, 145_000]).__next__,
        ),
    )
    lines_on: list[str] = []
    timing_on = stage_timing.RunnerStageTiming(
        5, emit_perfetto=True, perfetto_sink=lines_on.append
    )
    with timing_on.perfetto_stage("dp_coord"):
        pass
    assert lines_on == ["host-stage: name=dp_coord ts=12000 dur=45 rank=5\n"]


@pytest.mark.parametrize(
    "raw_name, formatted_name",
    [
        ("prepare_inputs", "prepare_inputs"),
        ("my stage", '"my stage"'),
        ('quote"stage', '"quote\\"stage"'),
        ("line1\nline2", '"line1\\nline2"'),
        ("back\\slash", '"back\\\\slash"'),
        ("", '""'),
    ],
)
def test_perfetto_quotes_stage_names_with_whitespace_or_special_chars(
    events, monkeypatch, raw_name, formatted_name
):
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: 1_000_000,
            perf_counter_ns=iter([0, 5_000]).__next__,
        ),
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(
        0, emit_perfetto=True, perfetto_sink=lines.append
    )
    with timing.perfetto_stage(raw_name):
        pass
    assert lines == [f"host-stage: name={formatted_name} ts=1000 dur=5 rank=0\n"]


def test_host_stage_disabled_records_cpu_sample_when_body_raises(events, monkeypatch):
    monkeypatch.delenv("TPU_HOST_STAGE_PERFETTO", raising=False)
    clock = iter([5.0, 5.75])
    monkeypatch.setattr(
        stage_timing, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    timing = stage_timing.RunnerStageTiming(1)
    with pytest.raises(ValueError, match="host boom"), timing.host_stage(
        "output_assembly"
    ):
        raise ValueError("host boom")
    assert timing.take_samples() == ([("1", "output_assembly", 0.75)], [])


def test_perfetto_rank0_only_default_suppresses_nonzero_ranks(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    monkeypatch.delenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", raising=False)

    # Rank 1 must stay on the disabled fast path (no time_ns / perf_counter_ns).
    clock = iter([1.0, 1.5])
    monkeypatch.setattr(
        stage_timing, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    rank1_lines: list[str] = []
    timing_r1 = stage_timing.RunnerStageTiming(1, perfetto_sink=rank1_lines.append)
    assert timing_r1.perfetto_stage("prepare_inputs") is stage_timing._NULL_CONTEXT
    with timing_r1.host_stage("output_assembly"):
        pass
    assert rank1_lines == []

    # Rank 0 emits normally under default RANK0_ONLY=True.
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: 50_000_000,
            perf_counter_ns=iter([10_000, 35_000]).__next__,
        ),
    )
    rank0_lines: list[str] = []
    timing_r0 = stage_timing.RunnerStageTiming(0, perfetto_sink=rank0_lines.append)
    with timing_r0.perfetto_stage("prepare_inputs"):
        pass
    assert rank0_lines == ["host-stage: name=prepare_inputs ts=50000 dur=25 rank=0\n"]


def test_perfetto_rank0_only_false_emits_all_ranks(events, monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", "0")
    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=iter([10_000_000, 20_000_000]).__next__,
            perf_counter_ns=iter([0, 4_000, 0, 9_000]).__next__,
        ),
    )
    lines: list[str] = []
    t0 = stage_timing.RunnerStageTiming(0, perfetto_sink=lines.append)
    t3 = stage_timing.RunnerStageTiming(3, perfetto_sink=lines.append)
    with t0.perfetto_stage("dp_coord"):
        pass
    with t3.perfetto_stage("dp_coord"):
        pass
    assert lines == [
        "host-stage: name=dp_coord ts=10000 dur=4 rank=0\n",
        "host-stage: name=dp_coord ts=20000 dur=9 rank=3\n",
    ]


def test_emit_host_stage_span_optional_pid_and_tid():
    lines: list[str] = []
    stage_timing.emit_host_stage_span(
        "sched_schedule", 1000, 50, "core", tid="EngineCore-42", sink=lines.append
    )
    stage_timing.emit_host_stage_span(
        "custom",
        2000,
        75,
        "frontend",
        pid="vllm:host",
        tid="AsyncLLM thread",
        sink=lines.append,
    )
    assert lines == [
        "host-stage: name=sched_schedule ts=1000 dur=50 rank=core tid=EngineCore-42\n",
        (
            "host-stage: name=custom ts=2000 dur=75 rank=frontend "
            'pid=vllm:host tid="AsyncLLM thread"\n'
        ),
    ]


def test_async_output_emits_async_get_output_span(events, monkeypatch):
    from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

    monkeypatch.setattr(
        stage_timing,
        "time",
        SimpleNamespace(
            time_ns=lambda: 77_000_000,
            perf_counter_ns=iter([1_000, 19_000]).__next__,
        ),
    )
    lines: list[str] = []
    timing = stage_timing.RunnerStageTiming(
        0, emit_perfetto=True, perfetto_sink=lines.append
    )
    out_obj = SimpleNamespace(sampled_token_ids=[])
    async_out = AsyncTPUModelRunnerOutput(
        model_runner_output=out_obj,
        copy_state=None,
        discard_sampled_tokens_req_indices=[],
        stage_timing=timing,
    )
    assert async_out.get_output() is out_obj
    assert lines == [
        "host-stage: name=async_get_output ts=77000 dur=18 "
        "rank=0 tid=host-stage-rank-0-async-output\n"
    ]

    # Without stage_timing (e.g. sync mode / existing callers), nothing emits.
    plain_out = AsyncTPUModelRunnerOutput(
        model_runner_output=out_obj,
        copy_state=None,
        discard_sampled_tokens_req_indices=[],
    )
    assert plain_out.get_output() is out_obj
    assert len(lines) == 1

    # Disabled RunnerStageTiming returns _NULL_CONTEXT even with explicit tid.
    disabled = stage_timing.RunnerStageTiming(
        0, emit_perfetto=False, perfetto_sink=lines.append
    )
    assert (
        disabled.perfetto_stage(
            "async_get_output", tid="host-stage-rank-0-async-output"
        )
        is stage_timing._NULL_CONTEXT
    )
