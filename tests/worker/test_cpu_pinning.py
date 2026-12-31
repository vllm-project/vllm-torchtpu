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
"""Unit tests for worker CPU pinning and CPU exclusion lists."""

import os
from unittest.mock import patch

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.worker import cpu_pinning


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", set()),
        ("   ", set()),
        ("0", {0}),
        ("0-3,8,10-11", {0, 1, 2, 3, 8, 10, 11}),
        ("0-2;112-114", {0, 1, 2, 112, 113, 114}),
        (" 0-2 , 112-114 ", {0, 1, 2, 112, 113, 114}),
    ],
)
def test_parse_exclude_cpulist_valid(raw: str, expected: set[int]):
    assert cpu_pinning.parse_exclude_cpulist(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "-1",
        "5-2",
        "0-1-2",
        "0,,2",
        "0;;2",
        "0-",
        "-3",
        "abc",
        "0-a",
    ],
)
def test_parse_exclude_cpulist_invalid(raw: str):
    with pytest.raises(ValueError):
        cpu_pinning.parse_exclude_cpulist(raw)


def test_env_var_reads_exclude_cpus(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_CPU_PIN_EXCLUDE_CPUS", raising=False)
    assert envs.VLLM_TPU_CPU_PIN_EXCLUDE_CPUS == ""
    monkeypatch.setenv("VLLM_TPU_CPU_PIN_EXCLUDE_CPUS", " 0-15;112-127 ")
    assert envs.VLLM_TPU_CPU_PIN_EXCLUDE_CPUS == "0-15;112-127"


def _node_cores(node: int) -> list[tuple[int, ...]]:
    """Fake 2-node 224-CPU topology matching 56 physical cores/node with SMT."""
    if node == 0:
        return [(c, c + 112) for c in range(56)]
    if node == 1:
        return [(c, c + 112) for c in range(56, 112)]
    raise ValueError(node)


def test_engine_processes_identified_by_executable_and_safe_on_proc_errors(monkeypatch):
    """vLLM retitles EngineCore, overwriting cmdline; exe identifies it while
    /proc errors or exited external PIDs degrade cleanly instead of crashing."""
    files = {
        "/proc/10/cmdline": "VLLM::EngineCore",
        "/proc/10/stat": "10 (VLLM::EngineCore) S 20 10",
        "/proc/20/cmdline": "vllm serve",
        "/proc/20/stat": "20 (vllm) S 1 20",
    }
    monkeypatch.setattr(os, "getppid", lambda: 10)
    monkeypatch.setattr(os, "readlink", lambda _path: "/usr/bin/python3.12")
    monkeypatch.setattr(cpu_pinning, "_read", files.__getitem__)
    assert cpu_pinning._engine_processes() == [10, 20]

    # PermissionError on exe falls back to cmdline (non-python title -> stops).
    def _denied(path: str) -> str:
        raise PermissionError(path)

    monkeypatch.setattr(os, "readlink", _denied)
    assert cpu_pinning._engine_processes() == []

    # PermissionError on exe with readable python cmdline still succeeds.
    files_py = {
        **files,
        "/proc/10/cmdline": "/usr/bin/python3\x00-m\x00vllm",
        "/proc/20/cmdline": "/usr/bin/python3\x00-m\x00vllm",
        "/proc/20/stat": "",
    }
    monkeypatch.setattr(cpu_pinning, "_read", files_py.__getitem__)
    assert cpu_pinning._engine_processes() == [10]

    # Exited external PID in _pin_threads returns 0 instead of raising.
    def _missing_tasks(pid: int | str) -> list[int]:
        raise FileNotFoundError(f"/proc/{pid}/task")

    monkeypatch.setattr(cpu_pinning, "_thread_ids", _missing_tasks)
    assert cpu_pinning._pin_threads(999999, {0, 1}) == 0
    with pytest.raises(FileNotFoundError):
        cpu_pinning._pin_threads("self", {0, 1})


def test_apply_numa_excludes_cpus_for_node0_and_engine_processes():
    pin_calls: list[tuple[int | str, set[int]]] = []

    def fake_pin(pid: int | str, cpus: set[int]) -> int:
        pin_calls.append((pid, set(cpus)))
        return 4

    with (
        patch.object(
            cpu_pinning, "my_chip_devices", return_value=[(0, "0000:01:00.0")]
        ),
        patch.object(cpu_pinning, "physical_cores", side_effect=_node_cores),
        patch.object(cpu_pinning, "_pin_threads", side_effect=fake_pin),
        patch.object(cpu_pinning, "_engine_processes", return_value=[1200, 1201]),
        patch("os.sched_getaffinity", return_value=set(range(224))),
        patch("os.cpu_count", return_value=224),
    ):
        cpu_pinning.apply("numa", rank=0, exclude_cpus="0-15,112-127")

    expected_node0 = set(range(16, 56)) | set(range(128, 168))
    expected_engine = set(range(16, 112)) | set(range(128, 224))
    assert pin_calls == [
        ("self", expected_node0),
        (1200, expected_engine),
        (1201, expected_engine),
    ]


def test_apply_numa_nonzero_rank_skips_engine_repin_and_node1_unchanged():
    pin_calls: list[tuple[int | str, set[int]]] = []

    def fake_pin(pid: int | str, cpus: set[int]) -> int:
        pin_calls.append((pid, set(cpus)))
        return 4

    with (
        patch.object(
            cpu_pinning, "my_chip_devices", return_value=[(1, "0000:81:00.0")]
        ),
        patch.object(cpu_pinning, "physical_cores", side_effect=_node_cores),
        patch.object(cpu_pinning, "_pin_threads", side_effect=fake_pin),
        patch.object(cpu_pinning, "_engine_processes", return_value=[1200]),
        patch("os.sched_getaffinity", return_value=set(range(224))),
        patch("os.cpu_count", return_value=224),
    ):
        cpu_pinning.apply("numa", rank=4, exclude_cpus="0-15,112-127")

    expected_node1 = set(range(56, 112)) | set(range(168, 224))
    assert pin_calls == [("self", expected_node1)]


def test_apply_numa_default_empty_exclude_keeps_full_node_and_skips_engine():
    pin_calls: list[tuple[int | str, set[int]]] = []

    def fake_pin(pid: int | str, cpus: set[int]) -> int:
        pin_calls.append((pid, set(cpus)))
        return 4

    with (
        patch.object(
            cpu_pinning, "my_chip_devices", return_value=[(0, "0000:01:00.0")]
        ),
        patch.object(cpu_pinning, "physical_cores", side_effect=_node_cores),
        patch.object(cpu_pinning, "_pin_threads", side_effect=fake_pin),
        patch.object(cpu_pinning, "_engine_processes", return_value=[1200]),
        patch("os.sched_getaffinity", return_value=set(range(224))),
        patch("os.cpu_count", return_value=224),
    ):
        cpu_pinning.apply("numa", rank=0)

    expected_full_node0 = set(range(56)) | set(range(112, 168))
    assert pin_calls == [("self", expected_full_node0)]


def test_apply_numa_exclude_all_node_cpus_falls_back_to_node_cpuset():
    pin_calls: list[tuple[int | str, set[int]]] = []

    def fake_pin(pid: int | str, cpus: set[int]) -> int:
        pin_calls.append((pid, set(cpus)))
        return 4

    with (
        patch.object(
            cpu_pinning, "my_chip_devices", return_value=[(0, "0000:01:00.0")]
        ),
        patch.object(cpu_pinning, "physical_cores", side_effect=_node_cores),
        patch.object(cpu_pinning, "_pin_threads", side_effect=fake_pin),
        patch("os.sched_getaffinity", return_value=set(range(224))),
    ):
        cpu_pinning.apply("numa", rank=1, exclude_cpus="0-55,112-167")

    expected_full_node0 = set(range(56)) | set(range(112, 168))
    assert pin_calls == [("self", expected_full_node0)]


@pytest.mark.parametrize(
    ("exclude_cpus", "expected_step", "expect_others_clean"),
    [
        # Excludes only primary CPUs 0-15 (no siblings listed): `any` must still
        # drop all 16 physical cores so slot 0 picks (17, 129).
        ("0-15", 17, True),
        # Excludes 0-51 + 112-163 -> exactly 4 usable cores (52..55) for 4 slots:
        # slot 0 gets 52; remaining `others` falls back to unfiltered remainder.
        ("0-51;112-163", 52, False),
        # Excludes 0-52 + 112-164 -> only 3 usable cores (< 4 slots): falls back
        # to unfiltered cores, so slot 0 picks core 1.
        ("0-52;112-164", 1, True),
    ],
)
def test_apply_core_exclude_boundaries_and_watcher(
    exclude_cpus: str,
    expected_step: int,
    expect_others_clean: bool,
):
    pin_calls: list[tuple[int | str, set[int]]] = []
    setaff_calls: list[tuple[int, set[int]]] = []
    watcher_calls: list[tuple[int, set[int]]] = []
    per_node = {
        0: [(0, f"0000:0{i}:00.0") for i in range(4)],
        1: [(1, f"0000:8{i}:00.0") for i in range(4)],
    }

    def fake_pin(pid: int | str, cpus: set[int]) -> int:
        pin_calls.append((pid, set(cpus)))
        return 4

    def fake_setaff(pid: int, cpus: set[int]) -> None:
        setaff_calls.append((pid, set(cpus)))

    def fake_watcher(step_tid: int, others: set[int]) -> None:
        watcher_calls.append((step_tid, set(others)))

    with (
        patch.object(cpu_pinning, "my_chip_devices", return_value=[per_node[0][0]]),
        patch.object(cpu_pinning, "_workers_per_node", return_value=per_node),
        patch.object(cpu_pinning, "physical_cores", side_effect=_node_cores),
        patch.object(cpu_pinning, "_pin_threads", side_effect=fake_pin),
        patch.object(cpu_pinning, "_start_repin_watcher", side_effect=fake_watcher),
        patch.object(cpu_pinning, "_engine_processes", return_value=[1200]),
        patch("os.sched_getaffinity", return_value=set(range(224))),
        patch("os.sched_setaffinity", side_effect=fake_setaff),
        patch("os.cpu_count", return_value=224),
    ):
        cpu_pinning.apply("core", rank=0, exclude_cpus=exclude_cpus)

    assert setaff_calls == [(0, {expected_step})]
    assert len(watcher_calls) == 1
    assert pin_calls[0][0] == "self"
    assert watcher_calls[0][1] == pin_calls[0][1]
    excluded = cpu_pinning.parse_exclude_cpulist(exclude_cpus)
    if expect_others_clean:
        assert not (pin_calls[0][1] & excluded)
    else:
        assert pin_calls[0][1]
    assert expected_step not in pin_calls[0][1]
    assert pin_calls[1][0] == 1200
    assert not (pin_calls[1][1] & excluded)
    assert expected_step not in pin_calls[1][1]


def test_apply_off_ignores_exclude_cpus():
    with patch.object(cpu_pinning, "my_chip_devices") as mock_devs:
        cpu_pinning.apply("off", rank=0, exclude_cpus="0-15,112-127")
    mock_devs.assert_not_called()
