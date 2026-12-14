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

from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed import pp_stage_check
from vllm_torchtpu.distributed.pp_stage_check import (
    check_pipeline_stages,
    describe_devices,
    device_chip,
    fills_chip_box,
    parse_topology,
    probe_rounds,
)

SLICE = (4, 4, 1, 2)  # TORCH_TPU_TOPOLOGY of a 4x4x1 slice of two-core chips


def test_parse_topology():
    assert parse_topology("4,4,1,2") == SLICE
    assert parse_topology("2,2,1") == (2, 2, 1, 1)
    assert parse_topology("") is None
    assert parse_topology("4x4x1") is None
    assert parse_topology("4,4,0,2") is None


def test_device_chip_runs_over_cores_first():
    assert device_chip(0, SLICE) == (0, 0, 0, 0)
    assert device_chip(1, SLICE) == (0, 0, 0, 1)
    assert device_chip(2, SLICE) == (1, 0, 0, 0)
    assert device_chip(20, SLICE) == (2, 2, 0, 0)
    assert device_chip(31, SLICE) == (3, 3, 0, 1)


def test_a_host_fills_a_box():
    # A host of two chips holds ids 4h..4h+3: the chips side by side, both cores.
    assert fills_chip_box([20, 21, 22, 23], SLICE)
    # Two hosts of one row: a 4x1x1 box.
    assert fills_chip_box(list(range(16, 24)), SLICE)


def test_groups_that_fill_no_box():
    # One core of each of two chips.
    assert not fills_chip_box([16, 18], SLICE)
    # Two hosts of different rows that are not adjacent.
    assert not fills_chip_box([0, 1, 2, 3, 16, 17, 18, 19], SLICE)
    # One device is a box only on a one-core chip.
    assert not fills_chip_box([5], SLICE)
    assert fills_chip_box([5], (4, 4, 1, 1))


def test_describe_devices():
    assert describe_devices([20, 21, 22, 23], SLICE) == (
        "devices [20, 21, 22, 23] on chips [(2, 2, 0), (3, 2, 0)] (a box of chips)"
    )
    assert describe_devices([3, 7], None) == "devices [3, 7]"


def test_stages_launch_uneven_collective_counts():
    assert [probe_rounds(stage) for stage in range(4)] == [1, 2, 3, 4]


def _parallel(pp, tp=1, pcp=1):
    return SimpleNamespace(
        pipeline_parallel_size=pp,
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        world_size=pp * tp * pcp,
    )


@pytest.mark.parametrize("parallel", [_parallel(1, tp=8), _parallel(8), _parallel(1)])
def test_skips_single_stage_and_single_device_stages(monkeypatch, parallel):
    def unexpected(*args):
        raise AssertionError("touched the devices")

    monkeypatch.setattr(pp_stage_check, "_log_stage_devices", unexpected)
    monkeypatch.setattr(pp_stage_check, "_probe", unexpected)
    check_pipeline_stages(parallel)


def test_context_parallel_stages_are_logged_but_not_probed(monkeypatch):
    logged = []
    monkeypatch.setattr(
        pp_stage_check, "_log_stage_devices", lambda *args: logged.append(args)
    )

    def unexpected(*args):
        raise AssertionError("probed a stage without tensor parallelism")

    monkeypatch.setattr(pp_stage_check, "_probe", unexpected)
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "4,4,1,2")
    check_pipeline_stages(_parallel(4, pcp=8))
    assert logged == [(8, SLICE)]


def test_the_probe_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(pp_stage_check, "_log_stage_devices", lambda *args: None)

    def unexpected(*args):
        raise AssertionError("probed with TPU_PP_STAGE_PROBE=0")

    monkeypatch.setattr(pp_stage_check, "_probe", unexpected)
    monkeypatch.setenv("TPU_PP_STAGE_PROBE", "0")
    check_pipeline_stages(_parallel(4, tp=4, pcp=2))


class _Watchdog:
    def __init__(self):
        self.calls = []

    def dump_traceback_later(self, timeout, exit=False):
        self.calls.append(("arm", timeout, exit))

    def cancel_dump_traceback_later(self):
        self.calls.append(("cancel",))


@pytest.fixture
def stage_two_of_four(monkeypatch):
    """Rank state of stage 2 of a TP4 x PCP2 x PP4 engine, devices untouched."""
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    groups = {
        "tp": SimpleNamespace(world_size=4, name="tp"),
        "pcp": SimpleNamespace(world_size=2, name="pcp"),
    }
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: groups["tp"])
    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: groups["pcp"])
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=2)
    )
    monkeypatch.setattr(
        parallel_state, "get_world_group", lambda: SimpleNamespace(cpu_group="cpu")
    )
    barriers = []
    monkeypatch.setattr(dist, "barrier", lambda group: barriers.append(group))
    monkeypatch.setattr(pp_stage_check, "_log_stage_devices", lambda *args: None)
    watchdog = _Watchdog()
    monkeypatch.setattr(pp_stage_check, "faulthandler", watchdog)
    monkeypatch.setenv("TPU_PP_STAGE_PROBE_TIMEOUT_S", "120")
    return SimpleNamespace(barriers=barriers, watchdog=watchdog)


def test_the_probe_runs_under_a_watchdog(monkeypatch, stage_two_of_four):
    probed = []
    monkeypatch.setattr(
        pp_stage_check,
        "_probe",
        lambda groups, rounds: probed.append(([g.name for _, g in groups], rounds)),
    )
    check_pipeline_stages(_parallel(4, tp=4, pcp=2))
    assert probed == [(["tp", "pcp"], 3)]
    assert stage_two_of_four.watchdog.calls == [("arm", 120, True), ("cancel",)]
    assert stage_two_of_four.barriers == ["cpu"]


def test_the_subslice_refusal_names_the_torch_tpu_fix(monkeypatch, stage_two_of_four):
    def refuse(groups, rounds):
        raise RuntimeError(
            "failed to compile MLIR module -- the XLA compiler failed with: "
            "subslice with chips_per_host_bounds 1,1,1 and host_bounds 2,1,1 is "
            "not a supported slice topology"
        )

    monkeypatch.setattr(pp_stage_check, "_probe", refuse)
    with pytest.raises(RuntimeError, match="733369db4"):
        check_pipeline_stages(_parallel(4, tp=4, pcp=2))
    assert stage_two_of_four.watchdog.calls[-1] == ("cancel",)
    assert stage_two_of_four.barriers == []


def test_other_probe_errors_pass_through(monkeypatch, stage_two_of_four):
    def fail(groups, rounds):
        raise RuntimeError("something else")

    monkeypatch.setattr(pp_stage_check, "_probe", fail)
    with pytest.raises(RuntimeError, match="something else"):
        check_pipeline_stages(_parallel(4, tp=4))
