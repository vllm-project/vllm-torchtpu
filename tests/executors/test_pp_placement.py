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

import pytest

from vllm_torchtpu.executors.pp_placement import StageHosts, plan_stage_hosts

# Eight hosts of four devices (two chips of two cores), in worker-id order.
HOSTS = [f"10.0.0.{i}" for i in range(8)]
FOUR_EACH = dict.fromkeys(HOSTS, 4)
# Rows of the 4x4x1 slice: the hosts whose chips together make a 4x1x1 box.
# Worker ids follow the pods, not the rows.
ROWS = {
    "10.0.0.0": "row-a",
    "10.0.0.5": "row-a",
    "10.0.0.1": "row-b",
    "10.0.0.6": "row-b",
    "10.0.0.2": "row-c",
    "10.0.0.3": "row-c",
    "10.0.0.4": "row-d",
    "10.0.0.7": "row-d",
}


def _plan(pp, devices, groups=None, first="10.0.0.0", hosts=None, sizes=None):
    return plan_stage_hosts(
        pp_size=pp,
        devices_per_stage=devices,
        host_order=hosts or HOSTS,
        devices_per_host=sizes or FOUR_EACH,
        host_groups=groups or {},
        first_host=first,
    )


def test_eight_device_stages_take_one_row_each():
    stages = _plan(4, 8, ROWS)
    assert stages == [
        StageHosts(("10.0.0.0", "10.0.0.5"), True),
        StageHosts(("10.0.0.1", "10.0.0.6"), True),
        StageHosts(("10.0.0.2", "10.0.0.3"), True),
        StageHosts(("10.0.0.4", "10.0.0.7"), True),
    ]


def test_the_engines_host_leads_stage_zero():
    stages = _plan(4, 8, ROWS, first="10.0.0.6")
    assert stages[0] == StageHosts(("10.0.0.6", "10.0.0.1"), True)
    assert sorted(ip for stage in stages for ip in stage.hosts) == sorted(HOSTS)


def test_without_labels_stages_take_hosts_in_worker_id_order():
    stages = _plan(4, 8)
    assert [stage.hosts for stage in stages] == [
        ("10.0.0.0", "10.0.0.1"),
        ("10.0.0.2", "10.0.0.3"),
        ("10.0.0.4", "10.0.0.5"),
        ("10.0.0.6", "10.0.0.7"),
    ]
    assert not any(stage.one_group for stage in stages)


def test_groups_smaller_than_a_stage_are_pooled():
    # Two-host rows cannot hold a sixteen-device stage on their own.
    stages = _plan(2, 16, ROWS)
    assert [stage.hosts for stage in stages] == [
        ("10.0.0.0", "10.0.0.5", "10.0.0.1", "10.0.0.6"),
        ("10.0.0.2", "10.0.0.3", "10.0.0.4", "10.0.0.7"),
    ]
    assert not any(stage.one_group for stage in stages)


def test_stages_inside_a_group_come_before_the_pooled_ones():
    groups = {"10.0.0.1": "row-b", "10.0.0.6": "row-b"}
    stages = _plan(4, 8, groups)
    assert stages[0] == StageHosts(("10.0.0.0", "10.0.0.2"), False)
    assert stages[1] == StageHosts(("10.0.0.1", "10.0.0.6"), True)
    assert [stage.hosts for stage in stages[2:]] == [
        ("10.0.0.3", "10.0.0.4"),
        ("10.0.0.5", "10.0.0.7"),
    ]


def test_fewer_stages_than_hosts_allow():
    stages = _plan(2, 8, ROWS, first="10.0.0.3")
    assert stages == [
        StageHosts(("10.0.0.3", "10.0.0.2"), True),
        StageHosts(("10.0.0.0", "10.0.0.5"), True),
    ]


def test_tpu7x_hosts_of_eight_devices():
    # 2x2x4 v7x: four hosts of four two-core chips.
    hosts = [f"10.1.0.{i}" for i in range(4)]
    stages = _plan(2, 16, first=hosts[0], hosts=hosts, sizes=dict.fromkeys(hosts, 8))
    assert [stage.hosts for stage in stages] == [tuple(hosts[:2]), tuple(hosts[2:])]


def test_rejects_hosts_of_different_sizes():
    with pytest.raises(ValueError, match="different device counts"):
        _plan(4, 8, sizes={**FOUR_EACH, "10.0.0.7": 2})


def test_rejects_a_stage_that_is_not_whole_hosts():
    with pytest.raises(ValueError, match="not a whole number of hosts"):
        _plan(4, 6)


def test_rejects_too_few_hosts():
    with pytest.raises(ValueError, match="need 16 hosts"):
        _plan(8, 8)


def test_rejects_an_engine_host_outside_the_slice():
    with pytest.raises(ValueError, match="not among the slice's hosts"):
        _plan(4, 8, first="10.9.9.9")
