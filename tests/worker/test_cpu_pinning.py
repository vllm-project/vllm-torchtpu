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
"""VLLM_TPU_CPU_PIN on a fake two-node host (no TPU, no sysfs)."""

import pytest

from vllm_torchtpu.worker import cpu_pinning

# Two nodes of 8 physical cores; CPU c and c + 16 are SMT siblings.
NODES = {
    0: list(range(0, 8)) + list(range(16, 24)),
    1: list(range(8, 16)) + list(range(24, 32)),
}
DEVICES = [
    (0, "0000:01:00.0"),
    (0, "0000:02:00.0"),
    (1, "0000:81:00.0"),
    (1, "0000:82:00.0"),
]


def _cores(node):
    return [(c, c + 16) for c in NODES[node] if c < 16]


@pytest.fixture
def host(monkeypatch):
    """Fake host; returns the affinity calls as {tid: cpus}."""
    calls: dict[int, set[int]] = {}
    allowed = set(range(32))
    monkeypatch.setattr(cpu_pinning, "physical_cores", _cores)
    monkeypatch.setattr(cpu_pinning, "all_chip_devices", lambda: list(DEVICES))
    monkeypatch.setattr(cpu_pinning, "_thread_ids", lambda pid: [100, 101, 102])
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda tid: set(allowed))
    monkeypatch.setattr(
        cpu_pinning.os,
        "sched_setaffinity",
        lambda tid, cpus: calls.__setitem__(tid, set(cpus)),
    )
    monkeypatch.setattr(cpu_pinning.threading, "get_native_id", lambda: 100)
    monkeypatch.setattr(cpu_pinning, "_start_repin_watcher", lambda *args: None)
    return calls


def test_parse_cpulist():
    assert cpu_pinning.parse_cpulist("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert cpu_pinning.parse_cpulist("5") == [5]


def test_step_cores_skip_core_zero_when_spare():
    cores = _cores(0)
    assert cpu_pinning.step_cores(cores, 2) == [(1, 17), (2, 18)]
    assert cpu_pinning.step_cores(cores[:2], 2) == [(0, 16), (1, 17)]
    with pytest.raises(ValueError):
        cpu_pinning.step_cores(cores[:1], 2)


def test_off_pins_nothing(host):
    cpu_pinning.apply("off", rank=0)
    assert host == {}


def test_numa_limits_every_thread_to_the_chip_node(host, monkeypatch):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [DEVICES[2]])
    cpu_pinning.apply("numa", rank=2)
    assert host == {tid: set(NODES[1]) for tid in (100, 101, 102)}


def test_core_gives_the_step_thread_its_own_core(host, monkeypatch):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [DEVICES[1]])
    cpu_pinning.apply("core", rank=1)
    step_cpus = {1, 17, 2, 18, 9, 25, 10, 26}  # cores 1..2 of each node
    others = set(NODES[0]) - step_cpus
    # Slot 1 on node 0: core (2, 18); the sibling 18 is left to nothing.
    assert host.pop(0) == {2}
    assert host == {tid: others for tid in (100, 101, 102)}


def test_a_device_without_node_is_left_unpinned(host, monkeypatch):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [(-1, "0000:01:00.0")])
    cpu_pinning.apply("numa", rank=0)
    assert host == {}


def test_core_outside_the_allowed_set_is_left_unpinned(host, monkeypatch):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [DEVICES[1]])
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda tid: {0, 16})
    cpu_pinning.apply("core", rank=1)
    assert host == {}


def test_core_with_too_few_cores_is_left_unpinned(host, monkeypatch):
    monkeypatch.setattr(cpu_pinning, "my_chip_devices", lambda: [DEVICES[1]])
    monkeypatch.setattr(cpu_pinning, "physical_cores", lambda node: _cores(node)[:1])
    cpu_pinning.apply("core", rank=1)
    assert host == {}


def test_repin_moves_threads_that_inherited_the_step_cpu(monkeypatch):
    masks = {100: {2}, 101: {2}, 102: {5, 6}, 103: {3, 4}}
    seen = iter([[100], [100, 101, 102, 103]])
    monkeypatch.setattr(cpu_pinning, "_thread_ids", lambda pid: next(seen))
    monkeypatch.setattr(cpu_pinning.os, "sched_getaffinity", lambda tid: masks[tid])
    monkeypatch.setattr(
        cpu_pinning.os, "sched_setaffinity", lambda tid, cpus: masks.update({tid: cpus})
    )

    def stop(_):
        if len(stop.calls) == 1:
            raise StopIteration
        stop.calls.append(1)

    stop.calls = []
    monkeypatch.setattr(cpu_pinning.time, "sleep", stop)
    with pytest.raises(StopIteration):
        cpu_pinning._repin_new_threads(100, 2, {3, 4, 5}, 10.0)
    # The step thread keeps its core; only the inheriting thread moves.
    assert masks == {100: {2}, 101: {3, 4, 5}, 102: {5, 6}, 103: {3, 4}}
