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
"""Stage meshes of pipeline stages with context and tensor parallelism."""

import numpy as np
import pytest

from tests.distributed.pp_stage_world import P800_DEVICE_IDS, FakeWorld, mesh_ids
from vllm_torchtpu.distributed import ep_mesh, mesh_utils, pcp
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    vllm_adapter as pcp_rpa_adapter,
)


def _p800(**kwargs) -> FakeWorld:
    return FakeWorld(pp=4, pcp=2, tp=4, device_ids=P800_DEVICE_IDS, **kwargs)


@pytest.mark.parametrize("rank", range(32))
def test_p800_stage_mesh_is_the_stage_as_pcp_by_tp(monkeypatch, rank):
    world = _p800()
    world.install(monkeypatch, rank)
    stage = world.stage_ranks(rank)
    pcp_rank, tp_rank = divmod(rank - stage[0], 4)

    mesh = pcp.get_or_create_pcp_mesh("pcp", tp_axis_name="tp")

    assert mesh.axis_names == ("pcp", "tp")
    assert dict(mesh.shape) == {"pcp": 2, "tp": 4}
    expected = np.array([P800_DEVICE_IDS[r] for r in stage]).reshape(2, 4)
    np.testing.assert_array_equal(mesh_ids(mesh), expected)
    # Partition p * TP + t is stage rank p * TP + t.
    assert [d.process_index for d in mesh.devices.flat] == list(range(8))
    pcp_group = world.group("pcp", rank)
    tp_group = world.group("tp", rank)
    assert tuple(mesh_ids(mesh)[:, tp_rank]) == tuple(
        P800_DEVICE_IDS[r] for r in pcp_group.ranks
    )
    assert tuple(mesh_ids(mesh)[pcp_rank, :]) == tuple(
        P800_DEVICE_IDS[r] for r in tp_group.ranks
    )
    # Built over the stage's process group: the EP group of a MoE model.
    (call,) = world.pallas_calls
    assert call["mesh_shape"] == (2, 4)
    assert call["process_group"] is world.groups["ep"].device_group
    assert pcp.get_or_create_pcp_mesh("pcp", tp_axis_name="tp") is mesh


@pytest.mark.parametrize("rank", [0, 9, 22, 31])
def test_p800_stage_kernels_share_one_device_assignment(monkeypatch, rank):
    """The GDN, PCP attention and EP MoE kernels of one stage program list the
    same devices in the same order, which torch_tpu requires of every Pallas
    kernel in a program."""
    world = _p800()
    world.install(monkeypatch, rank)

    gdn = pcp.get_or_create_pcp_mesh("gdn_pcp", tp_axis_name="gdn_tp")
    attention = pcp_rpa_adapter.get_pcp_streaming_mesh()
    moe = ep_mesh.build_ep_mesh()

    stage_ids = [P800_DEVICE_IDS[r] for r in world.stage_ranks(rank)]
    assert list(mesh_ids(gdn).flat) == stage_ids
    assert list(mesh_ids(attention).flat) == stage_ids
    assert list(mesh_ids(moe).flat) == stage_ids
    assert ep_mesh.ep_mesh_index() == rank % 8


def test_pcp_only_stage_mesh_is_built_over_the_pcp_group(monkeypatch):
    """PP4 x PCP8: the PCP group is the stage, and the mesh is built from it
    exactly as before."""
    world = FakeWorld(pp=4, pcp=8, tp=1, device_ids=P800_DEVICE_IDS)
    world.install(monkeypatch, 13)

    mesh = pcp.get_or_create_pcp_mesh("pcp", tp_axis_name="tp")

    np.testing.assert_array_equal(
        mesh_ids(mesh), np.array(P800_DEVICE_IDS[8:16]).reshape(8, 1)
    )
    (call,) = world.pallas_calls
    assert call == {
        "axis_names": ("pcp", "tp"),
        "mesh_shape": (8, 1),
        "process_group": world.groups["pcp"].device_group,
    }


def test_tp_only_stage_keeps_its_ep_mesh(monkeypatch):
    """PP8 x TP4: no PCP mesh is asked for; the EP mesh is the stage in device
    id order, as before."""
    world = FakeWorld(pp=8, pcp=1, tp=4, device_ids=P800_DEVICE_IDS)
    world.install(monkeypatch, 10)

    moe = ep_mesh.build_ep_mesh()

    assert list(mesh_ids(moe).flat) == sorted(P800_DEVICE_IDS[8:12])
    (call,) = world.pallas_calls
    assert call["mesh_shape"] == (4,)


def test_pp1_pcp_tp_mesh_spans_the_world_without_a_group(monkeypatch):
    world = FakeWorld(pp=1, pcp=2, tp=4, device_ids=P800_DEVICE_IDS[8:16])
    world.install(monkeypatch, 5)

    mesh = pcp.get_or_create_pcp_mesh("pcp", tp_axis_name="tp")

    np.testing.assert_array_equal(
        mesh_ids(mesh), np.array(P800_DEVICE_IDS[8:16]).reshape(2, 4)
    )
    (call,) = world.pallas_calls
    assert call == {
        "axis_names": ("pcp", "tp"),
        "mesh_shape": (2, 4),
        "process_group": None,
    }


def test_dense_model_stage_with_pcp_and_tp_is_refused(monkeypatch):
    world = _p800(moe=False)
    world.install(monkeypatch, 12)

    with pytest.raises(NotImplementedError, match="expert-parallel group"):
        pcp.get_or_create_pcp_mesh("pcp", tp_axis_name="tp")
    assert world.pallas_calls == []
    assert pcp._MESH_CACHE == {}


def test_stage_mesh_rejects_a_pcp_ring_off_its_column(monkeypatch):
    """The PCP group's own device gather and the stage's must agree."""
    world = _p800()
    world.install(monkeypatch, 12)
    real_collect = mesh_utils._collect_rank_to_device_id

    def collect(group, global_rank, device_id):
        mapping = real_collect(group, global_rank, device_id)
        if len(group.ranks) == 2:
            mapping = {r: mapping[r] + 100 for r in mapping}
        return mapping

    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", collect)

    with pytest.raises(RuntimeError, match="PCP column"):
        pcp.get_or_create_pcp_mesh("pcp", tp_axis_name="tp")
    assert pcp._MESH_CACHE == {}


def test_stage_group_prefers_an_existing_group(monkeypatch):
    world = _p800()
    world.install(monkeypatch, 3)

    assert mesh_utils.get_stage_group(tuple(range(8))).ranks == list(range(8))
    with pytest.raises(NotImplementedError):
        mesh_utils.get_stage_group(tuple(range(8, 16)))
