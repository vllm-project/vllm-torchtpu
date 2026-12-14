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
"""The pipeline hand-off's devices on a 4x4x1 slice of two-core chips.

Device id ``core + 2 * (x + 4 * y)``; a host holds four consecutive ids (two
chips in x). Ranks follow vLLM's ``arange(world).reshape(pp, pcp, tp)``, so a
pipeline group is ``{j + s * stage_size}``. The tables below are where stage
placements put each rank's device.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.distributed.pp_stage_world import P800_DEVICE_IDS, FakeDevice
from vllm_torchtpu.distributed import pp_shift

LOCATIONS = {
    core + 2 * (x + 4 * y): ((x, y, 0), core)
    for y in range(4)
    for x in range(4)
    for core in range(2)
}


def _row(y, hosts_swapped=False):
    ids = list(range(8 * y, 8 * y + 8))
    return tuple(ids[4:] + ids[:4] if hosts_swapped else ids)


# p800 = PP4 x PCP2 x TP4: each stage a row of two hosts, rows 3, 2, 0, 1,
# hosts in order.
P800 = tuple(d for y in (3, 2, 0, 1) for d in _row(y))
# The same layout as another placement put it: three stages with their hosts
# swapped.
P800_SWAPPED = P800_DEVICE_IDS
# PP4 x TP8 as one placement put it: rows 3, 1, 2, 0, the last with its hosts
# swapped.
PP4TP8 = _row(3) + _row(1) + _row(2) + _row(0, True)
PP4TP8_IN_ORDER = _row(3) + _row(1) + _row(2) + _row(0)
# PP8 x TP4: one host per stage, in any order.
PP8TP4 = tuple(d for h in (5, 3, 2, 6, 0, 1, 4, 7) for d in range(4 * h, 4 * h + 4))
PP8TP4_IN_ORDER = tuple(range(32))
# PP4 x PCP8 (TP 1): a stage per row, hosts in order.
PP4PCP8 = P800


def _groups(pp, world):
    stage = world // pp
    return [tuple(j + s * stage for s in range(pp)) for j in range(stage)]


def _plan(pp, device_ids, rank):
    groups = _groups(pp, len(device_ids))
    own = next(g for g in groups if rank in g)
    rank_to_device = dict(enumerate(device_ids))
    return pp_shift.plan_handoff(own, groups, rank_to_device, LOCATIONS)


def _deliveries(plan, device_ids, pp):
    """Which rank each rank receives from, by simulating the ppermute over the
    plan's mesh (position p gets the block of the position sending to it)."""
    device_of_pos = plan.device_ids
    rank_of_device = {d: r for r, d in enumerate(device_ids)}
    got = {}
    for src, dst in pp_shift.permute_pairs(plan.cycles):
        got[rank_of_device[device_of_pos[dst]]] = rank_of_device[device_of_pos[src]]
    return got


@pytest.mark.parametrize(
    "devices",
    [P800[8 * s : 8 * s + 8] for s in range(4)] + [PP4TP8_IN_ORDER[16:24]],
)
def test_a_one_core_box_of_several_chips_is_refused(devices):
    # Columns of a stage whose rows keep their hosts in order: one core of
    # each chip of a 1x4x1 box (p800's rank 6: [6, 14, 22, 30]).
    columns = [[devices[k] % 8 + 8 * y for y in range(4)] for k in range(8)]
    for column in columns:
        assert pp_shift.is_partial_chip_box(column, LOCATIONS)


@pytest.mark.parametrize(
    "devices, refused",
    [
        ([5, 9, 17, 25], False),  # pp4tp8's served column: no box
        ([2, 6, 10, 14, 18, 22, 26, 30], False),  # pp8tp4's column: x1 and x3
        ([6, 15, 21, 28], False),  # chips of a 2x4 box, four of them
        ([6, 7], False),  # one chip
        ([12, 13, 14, 15], False),  # a whole host
        (list(range(8, 16)), False),  # a whole row of chips
        (list(range(32)), False),  # the slice
        ([6, 7, 14, 15, 22, 23, 30, 31], False),  # every core of a 1x4 box
        ([6, 14, 22, 30], True),
        ([1, 9, 17, 25], True),  # holds the first chip: counted all the same
        ([8, 10, 12, 14], True),  # a row, one core
        ([4, 6], True),  # one host, one core
    ],
)
def test_partial_chip_box(devices, refused):
    assert pp_shift.is_partial_chip_box(devices, LOCATIONS) is refused


@pytest.mark.parametrize("rank", [0, 6, 13, 31])
def test_p800_hands_off_over_the_whole_slice(rank):
    plan = _plan(4, P800, rank)
    assert plan.device_ids == tuple(range(32))
    assert len(plan.cycles) == 8
    assert sorted(p for c in plan.cycles for p in c) == list(range(32))
    # The first refused group is p800's column 0: x0 core0 on rows 3, 2, 0, 1.
    assert plan.refused_groups[0] == (0, 8, 16, 24)
    assert len(plan.refused_groups) == 8
    # This device's own cycle is among them, in pipeline-rank order.
    own = next(g for g in _groups(4, 32) if rank in g)
    assert plan.positions == tuple(P800[r] for r in own)
    assert plan.positions in plan.cycles


def test_p800_every_rank_receives_from_its_own_group_previous_stage():
    plan = _plan(4, P800, 0)
    got = _deliveries(plan, P800, 4)
    assert len(got) == 32
    for rank in range(32):
        assert got[rank] == (rank - 8) % 32


def test_every_rank_of_p800_builds_the_same_op():
    plans = {(p.device_ids, p.cycles) for p in (_plan(4, P800, r) for r in range(32))}
    assert len(plans) == 1


def test_the_column_of_p800_rank_6():
    # The hand-off mesh a run logged for it: rank6->pos3/dev30,
    # rank14->pos2/dev22, rank22->pos0/dev6, rank30->pos1/dev14.
    own = (6, 14, 22, 30)
    assert tuple(P800[r] for r in own) == (30, 22, 6, 14)
    assert pp_shift.is_partial_chip_box([30, 22, 6, 14], LOCATIONS)
    plan = _plan(4, P800, 6)
    assert plan.positions == (30, 22, 6, 14)


@pytest.mark.parametrize(
    "pp, devices",
    [(4, P800_SWAPPED), (4, PP4TP8), (8, PP8TP4), (8, PP8TP4_IN_ORDER)],
)
def test_placements_whose_columns_compile_keep_their_op(pp, devices):
    if devices is P800_SWAPPED:
        assert devices == (
            tuple(range(16, 24)) + _row(3, True) + _row(0, True) + _row(1, True)
        )
    for rank in range(32):
        plan = _plan(pp, devices, rank)
        own = next(g for g in _groups(pp, 32) if rank in g)
        own_ids = [devices[r] for r in own]
        assert plan.refused_groups == ()
        assert plan.device_ids == tuple(sorted(own_ids))
        # The op as it was: the group's devices in id order, one cycle in
        # pipeline-rank order.
        assert plan.positions == tuple(sorted(own_ids).index(d) for d in own_ids)
        assert plan.cycles == (plan.positions,)


@pytest.mark.parametrize("pp, devices", [(4, PP4TP8_IN_ORDER), (4, PP4PCP8)])
def test_other_layouts_with_one_core_columns_hand_off_over_the_slice(pp, devices):
    plan = _plan(pp, devices, 3)
    assert plan.device_ids == tuple(range(32))
    got = _deliveries(plan, devices, pp)
    stage = 32 // pp
    assert all(got[r] == (r - stage) % 32 for r in range(32))


def test_without_the_layout_the_op_keeps_to_its_group():
    own = (6, 14, 22, 30)
    rank_to_device = {r: P800[r] for r in own}
    for groups, locations in [(None, LOCATIONS), (_groups(4, 32), None)]:
        plan = pp_shift.plan_handoff(own, groups, rank_to_device, locations)
        assert plan.device_ids == (6, 14, 22, 30)
        assert plan.cycles == ((3, 2, 0, 1),)


def test_pure_pipeline_on_whole_chips_keeps_its_group():
    # PP4 with one device a stage on the four cores of two chips: every core
    # of a 2x1 box, which torch_tpu compiles for its subslice.
    plan = pp_shift.plan_handoff(
        (0, 1, 2, 3), [(0, 1, 2, 3)], {r: r for r in range(4)}, LOCATIONS
    )
    assert plan.refused_groups == ()
    assert plan.cycles == ((0, 1, 2, 3),)


@pytest.mark.parametrize("pp, devices, size", [(4, P800, 32), (4, PP4TP8, 4)])
def test_the_op_is_built_over_the_planned_mesh(monkeypatch, pp, devices, size):
    rank = 6
    groups = _groups(pp, 32)
    own = next(g for g in groups if rank in g)
    fake_devices = [FakeDevice(i, i) for i in range(32)]
    built = {}

    def fake_jax_op(name, fn, mesh, input_partition_specs, output_partition_specs):
        built.update(name=name, mesh=mesh, specs=input_partition_specs)
        return fn

    monkeypatch.setattr(pp_shift, "_MESH", None)
    monkeypatch.setattr(pp_shift, "_PLAN", None)
    monkeypatch.setattr(pp_shift, "_OPS", {})
    monkeypatch.setattr(pp_shift.jax, "devices", lambda: fake_devices)
    monkeypatch.setattr(pp_shift, "_device_locations", lambda: LOCATIONS)
    monkeypatch.setattr(
        pp_shift,
        "_gather_pipeline_layout",
        lambda: (dict(enumerate(devices)), groups),
    )
    monkeypatch.setattr(pp_shift, "jax_op", fake_jax_op)
    from vllm.distributed import parallel_state

    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(ranks=list(own))
    )
    mesh = pp_shift.get_or_create_pp_mesh()
    ids = [d.id for d in np.asarray(mesh.devices).flat]
    assert len(ids) == size and ids == sorted(ids)
    assert set(devices[r] for r in own) <= set(ids)
    op = pp_shift.pp_permute_op(mesh, num_tensors=2)
    assert built["name"] == "vllm_torchtpu::pp_permute2"
    assert built["mesh"] is mesh
    assert pp_shift.pp_permute_op(mesh, num_tensors=2) is op
    assert pp_shift.pp_positions() == tuple(ids.index(devices[r]) for r in own)


def _install_world(monkeypatch, rank, devices, pp, world_size=None):
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pcp

    groups = _groups(pp, len(devices))
    own = next(g for g in groups if rank in g)
    stage = len(devices) // pp
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(ranks=list(own), world_size=pp, cpu_group=("pp", own)),
    )
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=stage)
    )
    monkeypatch.setattr(pcp, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(
            world_size=world_size or len(devices), cpu_group="world"
        ),
    )
    monkeypatch.setattr(pp_shift, "_get_current_global_rank", lambda: rank)
    monkeypatch.setattr(pp_shift, "_get_tpu_global_device_id", lambda: devices[rank])

    def all_gather_object(out, obj, group):
        assert group == "world" and obj == (rank, devices[rank], own)
        for r in range(len(devices)):
            out[r] = (r, devices[r], next(g for g in groups if r in g))

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    return groups, own


def test_the_layout_is_gathered_over_the_world_of_one_pipeline(monkeypatch):
    groups, _ = _install_world(monkeypatch, 13, P800, 4)
    rank_to_device, pp_groups = pp_shift._gather_pipeline_layout()
    assert rank_to_device == dict(enumerate(P800))
    assert pp_groups == groups


def test_a_world_of_several_pipelines_keeps_to_the_group(monkeypatch):
    _, own = _install_world(monkeypatch, 13, P800, 4, world_size=64)
    seen = {}

    def collect(group, rank, device):
        seen["group"] = group.cpu_group
        return {r: P800[r] for r in own}

    monkeypatch.setattr(pp_shift, "_collect_rank_to_device_id", collect)
    rank_to_device, pp_groups = pp_shift._gather_pipeline_layout()
    assert seen["group"] == ("pp", own)
    assert rank_to_device == {r: P800[r] for r in own}
    assert pp_groups is None
