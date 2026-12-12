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
"""Stage timings no TPU KV connector exports must reach the optional log."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.stage_timing_log import StageTimingLogger


def _fields(line):
    return dict(part.split("=", 1) for part in line.split(" | ")[1:])


def test_rejects_non_positive_interval():
    with pytest.raises(ValueError):
        StageTimingLogger(0.0, 0.0)


def test_sums_a_window_then_resets():
    log = StageTimingLogger(1.0, 100.0)
    assert log.add([], [("3", "main_forward", 0.09)], 100.2, 4096) is None
    line = log.add([], [("3", "main_forward", 0.08)], 101.1, 512)
    assert line.startswith("TPU stage timing | rank=3")
    fields = _fields(line)
    assert fields["window_s"] == "1.100"
    assert fields["steps"] == "2"
    assert fields["tokens"] == "4608"
    assert fields["dev.main_forward"] == "2:0.170000"

    line = log.add([], [("3", "main_forward", 0.05)], 102.2, 0)
    fields = _fields(line)
    assert fields["steps"] == "0"
    assert fields["tokens"] == "0"
    assert fields["dev.main_forward"] == "1:0.050000"


def test_host_only_stages_are_kept_and_device_stages_not_double_counted():
    log = StageTimingLogger(1.0, 0.0)
    # The device sample for main_forward lags its CPU sample by a drain.
    log.add([("0", "main_forward", 0.01), ("0", "output_assembly", 0.002)], [], 0.2)
    log.add([("0", "main_forward", 0.01)], [("0", "main_forward", 0.09)], 0.5)
    line = log.add([("0", "output_assembly", 0.003)], [], 1.0)
    fields = _fields(line)
    assert fields["dev.main_forward"] == "1:0.090000"
    assert fields["host.output_assembly"] == "2:0.005000"
    assert "host.main_forward" not in fields


def test_cpu_fields_come_last_and_leave_the_rest_of_the_line_as_it_was():
    log = StageTimingLogger(1.0, 0.0)
    log.add([("0", "main_forward", 0.01), ("0", "output_assembly", 0.002)], [], 0.2)
    log.add([("0", "main_forward", 0.01)], [("0", "main_forward", 0.09)], 0.5)
    line = log.add([("0", "output_assembly", 0.003)], [], 1.0)
    # Everything before the cpu. field is the line this logger wrote before it
    # had cpu. fields; cpu.main_forward counts both CPU samples, including the
    # one added before main_forward's first device timing.
    assert line == (
        "TPU stage timing | rank=0 | t=1.000 | window_s=1.000 | steps=0 | "
        "tokens=0 | dev.main_forward=1:0.090000 | host.output_assembly=2:0.005000"
        " | cpu.main_forward=2:0.020000"
    )


def test_cpu_fields_count_every_cpu_sample_and_reset_per_window():
    log = StageTimingLogger(1.0, 0.0)
    log.add([], [("5", "main_forward", 0.1), ("5", "draft_propose", 0.02)], 0.1)
    # A step whose device timing could not be queued keeps only its CPU sample,
    # so cpu. can count more samples than dev.
    log.add(
        [
            ("5", "main_forward", 0.004),
            ("5", "main_forward", 0.006),
            ("5", "main_forward", 0.002),
            ("5", "draft_propose", 0.001),
        ],
        [("5", "main_forward", 0.1)],
        0.6,
    )
    fields = _fields(log.add([], [], 1.0))
    assert fields["dev.main_forward"] == "2:0.200000"
    assert fields["cpu.main_forward"] == "3:0.012000"
    assert fields["cpu.draft_propose"] == "1:0.001000"
    assert list(fields)[-2:] == ["cpu.draft_propose", "cpu.main_forward"]

    fields = _fields(log.add([("5", "main_forward", 0.003)], [], 2.0))
    assert fields["cpu.main_forward"] == "1:0.003000"
    assert "cpu.draft_propose" not in fields
    assert "dev.main_forward" not in fields


def test_no_cpu_fields_without_device_timings():
    log = StageTimingLogger(1.0, 0.0)
    line = log.add([("1", "output_assembly", 0.002)], [], 1.0)
    assert line == (
        "TPU stage timing | rank=1 | t=1.000 | window_s=1.000 | steps=0 | "
        "tokens=0 | host.output_assembly=1:0.002000"
    )


def test_runner_logs_only_when_enabled(monkeypatch):
    info = MagicMock()
    monkeypatch.setattr(tpu_runner.logger, "info", info)
    samples = ([], [("1", "main_forward", 0.2)])
    step = SimpleNamespace(total_num_scheduled_tokens=2048)

    tpu_runner._log_unexported_stage_timings(None, step, samples)
    assert not info.called

    log = StageTimingLogger(1e-9, 0.0)
    tpu_runner._log_unexported_stage_timings(log, step, samples)
    (line,), _ = info.call_args
    fields = _fields(line)
    assert fields["tokens"] == "2048"
    assert fields["dev.main_forward"] == "1:0.200000"


def test_no_connector_path_drains_and_logs(monkeypatch):
    info = MagicMock()
    monkeypatch.setattr(tpu_runner.logger, "info", info)
    monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: False)
    timing = MagicMock()
    timing.take_samples.return_value = ([], [("2", "main_forward", 0.1)])
    runner = SimpleNamespace(
        _stage_timing=timing, _stage_timing_log=StageTimingLogger(1e-9, 0.0)
    )
    step = SimpleNamespace(total_num_scheduled_tokens=1024)

    result = tpu_runner.TPUModelRunner.get_finished_kv_transfers(runner, step)

    assert result == (None, None, None, set(), None, None)
    timing.take_samples.assert_called_once_with()
    (line,), _ = info.call_args
    assert _fields(line)["dev.main_forward"] == "1:0.100000"


def test_connector_without_tpu_stats_logs(monkeypatch):
    # The prefill-only case: only the offloading connector, whose stats are
    # not TpuKVConnectorStats, so nothing else exports the timings.
    info = MagicMock()
    monkeypatch.setattr(tpu_runner.logger, "info", info)
    connector = MagicMock()
    connector.get_finished.return_value = (set(), set())
    connector.get_block_ids_with_load_errors.return_value = set()
    connector.get_kv_connector_stats.return_value = object()
    monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(tpu_runner, "get_kv_transfer_group", lambda: connector)
    timing = MagicMock()
    timing.take_samples.return_value = ([], [("5", "main_forward", 0.3)])
    runner = SimpleNamespace(
        _stage_timing=timing,
        _stage_timing_log=StageTimingLogger(1e-9, 0.0),
        _submit_held_kv_loads=lambda kv_connector: None,
    )
    step = SimpleNamespace(finished_req_ids=set(), total_num_scheduled_tokens=512)

    tpu_runner.TPUModelRunner.get_finished_kv_transfers(runner, step)

    (line,), _ = info.call_args
    fields = _fields(line)
    assert fields["tokens"] == "512"
    assert fields["dev.main_forward"] == "1:0.300000"
    connector.clear_connector_metadata.assert_called_once_with()


@pytest.mark.parametrize(
    "only_with_consumer,interval,has_kv_config,expected",
    [
        ("1", "0", False, False),
        ("1", "0", True, True),
        ("1", "10", False, True),
        ("0", "0", False, True),
    ],
)
def test_the_log_is_a_stage_timing_consumer(
    monkeypatch, only_with_consumer, interval, has_kv_config, expected
):
    """TPU_STAGE_TIMING_ONLY_WITH_CONSUMER keeps timings on for the log."""
    monkeypatch.setenv("TPU_STAGE_TIMING_ONLY_WITH_CONSUMER", only_with_consumer)
    monkeypatch.setenv("TPU_STAGE_TIMING_LOG_INTERVAL", interval)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=object() if has_kv_config else None
        )
    )
    assert tpu_runner.TPUModelRunner._stage_timing_has_consumer(runner) is expected
