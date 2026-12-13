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
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from . import tpu_test_utils
from .tpu_test_utils import (
    IN_CHECK_MARKER,
    TPU_READY_MARKER,
    RankRecord,
    init_failed_ranks,
    prepare_tpu_environment,
    read_rank_records,
    should_retry_launch,
    torchrun_worker_env,
)


def test_prepare_tpu_environment(monkeypatch):
    """Verify prepare_tpu_environment dispatches to
    torch.tpu.distributed.set_tpu_launch_env.
    """
    mock_set_tpu_launch_env = MagicMock()
    mock_dist = SimpleNamespace(set_tpu_launch_env=mock_set_tpu_launch_env)
    mock_tpu = SimpleNamespace(distributed=mock_dist)

    monkeypatch.setattr(torch, "tpu", mock_tpu, raising=False)

    prepare_tpu_environment(world_size=8)
    mock_set_tpu_launch_env.assert_called_once_with(nproc_per_node=8)


def test_torchrun_worker_env_skips_without_torch_tpu(monkeypatch):
    """A missing TorchTPU skips the test instead of failing it."""
    # A None entry makes `import torch_tpu` raise ImportError.
    monkeypatch.setitem(sys.modules, "torch_tpu", None)

    with pytest.raises(pytest.skip.Exception, match="TorchTPU is unavailable"):
        torchrun_worker_env(world_size=8)


def _records(*stages: str) -> list[RankRecord]:
    """One record per rank: "none" (never brought up its TPU), "ready" or
    "check"."""
    return [
        RankRecord(rank, tpu_ready=stage != "none", reached_check=stage == "check")
        for rank, stage in enumerate(stages)
    ]


@pytest.mark.parametrize(
    ("stages", "attempt", "retry", "failed"),
    [
        # Every rank reached check: the result is the test's own.
        (("check",) * 4, 1, False, []),
        # One rank never brought up its TPU: relaunch.
        (("ready", "ready", "none", "ready"), 1, True, [2]),
        # A rank failed inside check: never retried, even if another rank
        # had not initialized yet.
        (("check", "check", "none", "check"), 1, False, []),
        # A second bring-up failure: no attempts left.
        (("ready", "none", "ready", "ready"), 2, False, [1]),
        # All ranks up but none reached check (vLLM init failed): not retried.
        (("ready",) * 4, 1, False, []),
    ],
)
def test_should_retry_launch(stages, attempt, retry, failed):
    records = _records(*stages)
    assert init_failed_ranks(records) == failed
    assert should_retry_launch(records, attempt=attempt, max_attempts=2) is retry


def test_read_rank_records_from_markers(tmp_path):
    (tmp_path / TPU_READY_MARKER.format(0)).touch()
    (tmp_path / IN_CHECK_MARKER.format(0)).touch()
    (tmp_path / TPU_READY_MARKER.format(1)).touch()
    assert read_rank_records(tmp_path, 3) == [
        RankRecord(0, tpu_ready=True, reached_check=True),
        RankRecord(1, tpu_ready=True, reached_check=False),
        RankRecord(2, tpu_ready=False, reached_check=False),
    ]


def _fake_attempts(monkeypatch, tmp_path, outcomes):
    """Replace the real launch with `outcomes`: per attempt, the ranks that
    bring up their TPU and whether they reach check."""
    calls = []

    def run_once(command, result_dir, *, world_size, log_path, **kwargs):
        ready, reach_check = outcomes[len(calls)]
        calls.append(sorted(p.name for p in result_dir.glob("rank_*")))
        for rank in ready:
            (result_dir / TPU_READY_MARKER.format(rank)).touch()
            if reach_check:
                (result_dir / IN_CHECK_MARKER.format(rank)).touch()
        log_path.write_text(f"attempt {len(calls)}\n")
        return (0 if reach_check else 1), False

    monkeypatch.setattr(tpu_test_utils, "_run_torchrun_once", run_once)
    monkeypatch.setattr(tpu_test_utils, "tpu_device_holders", lambda **_: [])
    return calls


def _launch(tmp_path):
    return tpu_test_utils.launch_torchrun_workers(
        "script.py",
        tmp_path,
        world_size=2,
        env={},
        cwd=tmp_path,
        timeout=600,
        init_timeout=60,
        retry_wait=0,
    )


def test_launch_relaunches_once_after_bring_up_failure(monkeypatch, tmp_path):
    calls = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([0, 1], True)])
    completed = _launch(tmp_path)
    assert completed.returncode == 0
    # The second attempt starts from a clean result directory.
    assert calls == [[], []]
    assert "TPU bring-up failed on ranks [1]" in completed.stdout
    assert "processes holding TPU devices: none" in completed.stdout


def test_launch_gives_up_after_second_bring_up_failure(monkeypatch, tmp_path):
    calls = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([1], False)])
    completed = _launch(tmp_path)
    assert completed.returncode == 1
    assert len(calls) == 2


def test_launch_does_not_retry_check_failures(monkeypatch, tmp_path):
    calls = _fake_attempts(monkeypatch, tmp_path, [([0, 1], True)])
    _launch(tmp_path)
    assert len(calls) == 1


def test_run_once_ends_a_hung_bring_up_at_the_init_deadline(tmp_path):
    """A group whose ranks never bring up their TPU is killed at
    `init_timeout`, well before the launch timeout."""
    import time

    start = time.monotonic()
    returncode, init_timed_out = tpu_test_utils._run_torchrun_once(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        tmp_path,
        world_size=2,
        env=None,
        cwd=tmp_path,
        timeout=120,
        init_timeout=1,
        log_path=tmp_path / "attempt.log",
    )
    assert init_timed_out
    assert returncode is not None and returncode != 0
    assert time.monotonic() - start < 30


@pytest.mark.parametrize("worker", [True, False])
def test_torchrun_worker_main_runs_check_only_as_worker(monkeypatch, tmp_path, worker):
    calls = []
    monkeypatch.setattr(
        tpu_test_utils,
        "run_torchrun_worker",
        lambda result_dir, check: calls.append((result_dir, check)),
    )
    argv = ["test_x.py", "--result-dir", str(tmp_path)] + (
        ["--worker"] if worker else []
    )
    monkeypatch.setattr(sys, "argv", argv)
    tpu_test_utils.torchrun_worker_main(print)
    assert calls == ([(tmp_path, print)] if worker else [])
