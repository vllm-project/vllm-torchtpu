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
from unittest.mock import Mock

import jax
import numpy as np
import pytest
import torch
from vllm.distributed import parallel_state

from vllm_torchtpu.distributed import ep_mesh as ep
from vllm_torchtpu.distributed import mesh_utils


@pytest.fixture(autouse=True)
def mesh_cache(monkeypatch):
    monkeypatch.setattr(ep, "_MESH_CACHE", {})
    monkeypatch.setattr(ep, "_SINGLE_RANK_MESH_CACHE", {})
    monkeypatch.setattr(ep, "_TOKEN_GROUP_CACHE", {})
    monkeypatch.setattr(mesh_utils, "_LAYOUT_CACHE", {})
    monkeypatch.setattr(ep, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(ep, "get_dcp_world_size", lambda: 1)


# Each CP axis whose rank-ordered mesh pins the EP mesh to rank order, with a
# size that turns it on. DCP=4 is the case that conflicts on tpu7x: TP4/DCP4
# DCP groups are devices [0, 1, 4, 5] and [6, 7, 2, 3], not contiguous tiles
# of the sorted EP mesh [0..7].
_RANK_ORDERED_CP = pytest.mark.parametrize(
    ("cp_size_fn", "cp_size"),
    [("get_pcp_world_size", 2), ("get_dcp_world_size", 4)],
    ids=["pcp", "dcp"],
)


@pytest.mark.parametrize(
    "group", [None, SimpleNamespace(world_size=1), SimpleNamespace(world_size=4)]
)
def test_ep_group_requires_multiple_ranks(monkeypatch, group):
    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: group)
    assert ep.get_ep_group() is (group if group and group.world_size > 1 else None)


@pytest.mark.parametrize("error", [AssertionError, AttributeError, RuntimeError])
def test_uninitialized_ep_group(monkeypatch, error):
    monkeypatch.setattr(parallel_state, "get_ep_group", Mock(side_effect=error))
    assert ep.get_ep_group() is None


def test_disabled_ep_helpers(monkeypatch):
    monkeypatch.setattr(ep, "get_ep_group", lambda: None)
    assert ep.ep_device_ids() is None
    assert ep.ep_rank_order() is None
    assert ep.ep_mesh_index() is None
    assert ep.build_ep_mesh() is None
    assert ep.ep_device_placement_key() == ()


@pytest.fixture
def group(monkeypatch):
    group = SimpleNamespace(world_size=4, ranks=[2, 4, 6, 8], rank_in_group=2)
    monkeypatch.setattr(ep, "get_ep_group", lambda: group)
    monkeypatch.setattr(ep, "_get_current_global_rank", lambda: 6)
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 6)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 10)
    return group


def test_ep_rank_mapping_and_mesh_index(monkeypatch, group):
    """The mesh is in ascending device-id order, so mesh index i holds the
    EP rank whose device sorts i-th, and this rank's index is where its own
    device sorts. The device ids are gathered once and reused."""
    gather = Mock(return_value={8: 30, 2: 40, 6: 10, 4: 20})
    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", gather)
    assert ep.ep_device_ids() == (40, 20, 10, 30)
    # Devices 10, 20, 30, 40 belong to EP ranks 2, 1, 3, 0.
    assert ep.ep_rank_order() == (2, 1, 3, 0)
    assert ep.ep_mesh_index() == 0
    gather.assert_called_once_with(group, 6, 10)


def test_device_placement_key_holds_the_gathered_device_ids(monkeypatch, group):
    monkeypatch.setattr(
        mesh_utils,
        "_collect_rank_to_device_id",
        lambda *a: {2: 40, 4: 20, 6: 10, 8: 30},
    )
    ep.ep_device_ids()
    assert ep.ep_device_placement_key() == (((2, 4, 6, 8), (40, 20, 10, 30)),)


def test_placement_gathered_after_the_key_raises(monkeypatch, group):
    """Gathering the same placement again is fine; a new one would be missing
    from a compile cache key already in use."""
    placement = {2: 40, 4: 20, 6: 10, 8: 30}
    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", lambda *a: placement)
    ep.ep_device_ids()
    ep.ep_device_placement_key()
    assert ep.ep_device_ids() == (40, 20, 10, 30)
    placement = {2: 10, 4: 20, 6: 30, 8: 40}
    mesh_utils._LAYOUT_CACHE.clear()
    with pytest.raises(RuntimeError, match="after the compile cache key"):
        ep.ep_device_ids()


def test_first_placement_gathered_after_the_key_raises(monkeypatch, group):
    """The key was read before this group's placement was gathered, so the
    key in use does not cover it."""
    monkeypatch.setattr(
        mesh_utils,
        "_collect_rank_to_device_id",
        lambda *a: {2: 40, 4: 20, 6: 10, 8: 30},
    )
    assert ep.ep_device_placement_key() == ()
    with pytest.raises(RuntimeError, match="after the compile cache key"):
        ep.ep_device_ids()


@_RANK_ORDERED_CP
def test_cp_keeps_rank_order(monkeypatch, group, cp_size_fn, cp_size):
    """With PCP or DCP > 1 the mesh stays in rank order: both CP meshes are
    rank-ordered (the PCP kernels index token shards and state by PCP rank),
    and torch_tpu rejects two Pallas kernels with different DeviceAssignments
    in one compiled module. So mesh index i is EP rank i and this rank's index
    is its EP rank, even though the same device ids reorder the mesh with both
    off."""
    monkeypatch.setattr(ep, cp_size_fn, lambda: cp_size)
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (40, 20, 10, 30))
    assert ep.ep_rank_order() == (0, 1, 2, 3)
    # Global rank 6 is EP rank 2 of [2, 4, 6, 8].
    assert ep.ep_mesh_index() == 2


def test_missing_rank_mapping(monkeypatch, group):
    monkeypatch.setattr(
        mesh_utils, "_collect_rank_to_device_id", lambda *args: {2: 40, 4: 20, 8: 30}
    )
    with pytest.raises(RuntimeError, match=r"missing=\[6\]"):
        ep.ep_device_ids()


def test_rank_order_rejects_duplicate_device_ids(monkeypatch, group):
    """Sorting by device id is ambiguous when two ranks report one device."""
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (40, 20, 20, 30))
    with pytest.raises(RuntimeError, match="same TPU global device id"):
        ep.ep_rank_order()


@pytest.mark.parametrize(
    "orders, reason",
    [
        pytest.param((), None, id="no_ep_mesh"),
        pytest.param(((0, 1, 4, 5),), None, id="same_order"),
        pytest.param(
            ((0, 1, 4, 5), (0, 1, 5, 4)),
            "an EP mesh orders the devices (0, 1, 5, 4), not (0, 1, 4, 5)",
            id="one_of_two_differs",
        ),
    ],
)
def test_ep_mesh_order_reason(monkeypatch, orders, reason):
    """None when every built EP mesh orders the devices as given, else the
    first mesh that does not; the EP placement is recorded either way."""
    recorded = []
    monkeypatch.setattr(ep, "ep_device_ids", lambda: recorded.append(1))
    mesh_cache = {(f"axis{i}", order): object() for i, order in enumerate(orders)}
    monkeypatch.setattr(ep, "_MESH_CACHE", mesh_cache)
    assert ep.ep_mesh_order_reason([0, 1, 4, 5]) == reason
    assert recorded == [1]


def _pallas_devices(rank_device_ids):
    return [
        SimpleNamespace(id=device_id, process_index=rank)
        for rank, device_id in enumerate(rank_device_ids)
    ]


def _fake_mesh(devices, axis_names):
    return SimpleNamespace(
        devices=np.asarray(devices, dtype=object),
        axis_names=axis_names,
    )


@pytest.mark.tpu_test
def test_mesh_sorts_pallas_devices_by_id_and_caches_by_axis_and_ids(monkeypatch):
    """The devices are Torchtpu's (jax.devices() is never consulted), but the
    mesh orders them by device id rather than keeping get_pallas_mesh's rank
    order: that order is the kernel's DeviceAssignment, and the fused MoE's
    all-gathers are slower over the rank-ordered one."""
    import torch.distributed as dist

    monkeypatch.setattr(
        jax,
        "devices",
        Mock(side_effect=AssertionError("build_ep_mesh must not read jax.devices()")),
    )
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 4)
    rank_device_ids = (40, 20, 10, 30)
    made = Mock(
        side_effect=lambda axis_names: _fake_mesh(
            _pallas_devices(rank_device_ids), axis_names
        )
    )
    monkeypatch.setattr(torch.tpu.pallas, "get_pallas_mesh", made)
    monkeypatch.setattr(jax.sharding, "Mesh", _fake_mesh)
    monkeypatch.setattr(ep, "ep_device_ids", lambda: rank_device_ids)

    first = ep.build_ep_mesh()
    assert made.call_args.kwargs == {"axis_names": ("d",)}
    assert first.axis_names == ("d",)
    assert [d.id for d in first.devices.flat] == [10, 20, 30, 40]
    # Each device keeps the rank Torchtpu gave it; only the order changes.
    assert [d.process_index for d in first.devices.flat] == [2, 1, 3, 0]
    assert ep.build_ep_mesh() is first
    # Same devices in a different rank order is the same mesh: the key is the
    # mesh's device order, and both sort to it.
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (10, 20, 30, 40))
    assert ep.build_ep_mesh() is first
    assert ep.build_ep_mesh("experts") is not first
    assert made.call_args.kwargs == {"axis_names": ("experts",)}
    assert made.call_count == 2


@pytest.mark.tpu_test
@_RANK_ORDERED_CP
def test_mesh_keeps_pallas_rank_order_under_cp(monkeypatch, cp_size_fn, cp_size):
    """With PCP or DCP > 1 the EP mesh must share the CP mesh's
    DeviceAssignment, which is rank order -- on tpu7x, devices
    [0, 1, 4, 5, 6, 7, 2, 3]. Sorting them here is what failed to compile with
    "Disjoint or conflicting device assignments" on PCP + fused EP."""
    import torch.distributed as dist

    monkeypatch.setattr(ep, cp_size_fn, lambda: cp_size)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 8)
    rank_device_ids = (0, 1, 4, 5, 6, 7, 2, 3)
    monkeypatch.setattr(
        torch.tpu.pallas,
        "get_pallas_mesh",
        lambda axis_names: _fake_mesh(_pallas_devices(rank_device_ids), axis_names),
    )
    monkeypatch.setattr(jax.sharding, "Mesh", _fake_mesh)
    monkeypatch.setattr(ep, "ep_device_ids", lambda: rank_device_ids)

    mesh = ep.build_ep_mesh()
    assert [d.id for d in mesh.devices.flat] == list(rank_device_ids)
    assert [d.process_index for d in mesh.devices.flat] == list(range(8))


@pytest.mark.tpu_test
def test_mesh_rejects_pallas_ids_that_are_not_the_groups(monkeypatch):
    """The mesh's ids become the DeviceAssignment and ep_rank_order indexes
    them as the gathered device ids, so any other set must fail at startup."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 4)
    monkeypatch.setattr(
        torch.tpu.pallas,
        "get_pallas_mesh",
        lambda axis_names: _fake_mesh(_pallas_devices((0, 1, 2, 3)), axis_names),
    )
    monkeypatch.setattr(jax.sharding, "Mesh", _fake_mesh)
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (40, 20, 10, 30))
    with pytest.raises(RuntimeError, match="do not match"):
        ep.build_ep_mesh()
    assert ep._MESH_CACHE == {}


@pytest.mark.tpu_test
def test_mesh_covers_the_stage_under_pipeline_parallelism(monkeypatch):
    """An EP group that is one pipeline stage gets a mesh of its own devices,
    built from its process group."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 8)
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=4, rank_in_group=3),
    )
    group = SimpleNamespace(world_size=2, ranks=[6, 7], device_group=object())
    monkeypatch.setattr(ep, "get_ep_group", lambda: group)
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (2, 3))
    mesh = SimpleNamespace(
        devices=SimpleNamespace(flat=[SimpleNamespace(id=2), SimpleNamespace(id=3)])
    )
    made = Mock(return_value=mesh)
    monkeypatch.setattr(torch.tpu.pallas, "get_pallas_mesh", made)
    monkeypatch.setattr(jax.sharding, "Mesh", _fake_mesh)

    assert [d.id for d in ep.build_ep_mesh().devices.flat] == [2, 3]
    made.assert_called_once_with(
        axis_names=("d",), mesh_shape=(2,), process_group=group.device_group
    )


@pytest.mark.tpu_test
def test_mesh_rejects_a_group_smaller_than_the_world(monkeypatch):
    """get_pallas_mesh spans the whole torch.distributed world and cannot
    describe a sub-group, so a smaller EP group has to fail rather than build
    a mesh of the wrong size."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 8)
    made = Mock()
    monkeypatch.setattr(torch.tpu.pallas, "get_pallas_mesh", made)
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (10, 20))
    with pytest.raises(NotImplementedError, match="spans 2 devices"):
        ep.build_ep_mesh()
    made.assert_not_called()
    assert ep._MESH_CACHE == {}


def test_missing_native_ep_symbol(monkeypatch):
    monkeypatch.delattr(parallel_state, "get_ep_group")
    assert ep.get_ep_group() is None


@pytest.mark.parametrize(
    ("sequence_parallel", "rank_ordered_cp", "expected"),
    [
        (False, None, ((0, 3), (2, 1))),
        (True, None, ((0,), (1,), (2,), (3,))),
        # Rank order under PCP/DCP: mesh index i is EP rank i, i.e. global 2*i+2.
        (False, "get_pcp_world_size", ((2, 0), (3, 1))),
        (True, "get_pcp_world_size", ((0,), (1,), (2,), (3,))),
        (False, "get_dcp_world_size", ((2, 0), (3, 1))),
        (True, "get_dcp_world_size", ((0,), (1,), (2,), (3,))),
    ],
)
def test_token_groups_use_native_membership_and_mesh_order(
    monkeypatch, group, sequence_parallel, rank_ordered_cp, expected
):
    if rank_ordered_cp is not None:
        monkeypatch.setattr(ep, rank_ordered_cp, lambda: 2)
    group.cpu_group = object()
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (40, 20, 10, 30))
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(ranks=[6, 2])
    )
    reports = (
        [(r, (r,)) for r in group.ranks]
        if sequence_parallel
        else [(2, (6, 2)), (4, (8, 4)), (6, (6, 2)), (8, (8, 4))]
    )

    def gather(output, value, *, group):
        assert group is not None
        assert value == (6, (6,) if sequence_parallel else (6, 2))
        output[:] = reports

    collect = Mock(side_effect=gather)
    monkeypatch.setattr(ep.torch.distributed, "all_gather_object", collect)
    assert (
        ep.ep_token_replica_groups(is_sequence_parallel=sequence_parallel) == expected
    )
    assert (
        ep.ep_token_replica_groups(is_sequence_parallel=sequence_parallel) == expected
    )
    assert collect.call_count == 1


@pytest.mark.parametrize(
    "reports",
    [
        [None] * 4,
        [(2, (2, 6)), (4, (4, 8)), (6, (6, 2)), (8, (4, 8))],
        [(2, (2, 6)), (4, (4, 8)), (6, (2, 6)), (8, (8, 10))],
        [(2, (2,)), (4, (4, 8)), (6, (6,)), (8, (4, 8))],
    ],
)
def test_token_groups_reject_inconsistent_membership(monkeypatch, group, reports):
    group.cpu_group = object()
    monkeypatch.setattr(ep, "ep_device_ids", lambda: (40, 20, 10, 30))
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(ranks=[6, 2])
    )

    def gather(output, value, *, group):
        output[:] = reports

    monkeypatch.setattr(ep.torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="replica"):
        ep.ep_token_replica_groups()


@pytest.mark.parametrize("global_dev_id", [0, 1])
def test_build_single_rank_mesh_aligns_device_id(monkeypatch, global_dev_id):
    """Odd TPU v7x TensorCores report PJRT device id 1 while get_pallas_mesh()
    hardcodes id 0 for world_size=1; build_single_rank_mesh re-wraps when they
    differ, keeps the mesh as-is when they match, preserves process_index, and
    caches per (axis_name, dev0_id, dev_id, device_kind)."""
    from jax.sharding import Mesh
    from torch_tpu._internal.distributed import tpu_distributed
    from torch_tpu._internal.pallas.pallas import _PallasDevice

    ranked_by_axis: dict[tuple[str, ...], Mesh] = {}

    def fake_get_pallas_mesh(axis_names):
        mesh = Mesh(
            np.array(
                [_PallasDevice(id=0, process_index=3, device_kind="TPU7x")],
                dtype=object,
            ),
            axis_names=axis_names,
        )
        ranked_by_axis[axis_names] = mesh
        return mesh

    monkeypatch.setattr(torch.tpu.pallas, "get_pallas_mesh", fake_get_pallas_mesh)
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(tpu_distributed, "global_device_id", lambda: global_dev_id)

    mesh = ep.build_single_rank_mesh()
    assert mesh is not None
    assert mesh.shape == {ep.EP_AXIS_NAME: 1}
    dev = mesh.devices.flat[0]
    assert isinstance(dev, _PallasDevice)
    assert int(dev.id) == global_dev_id
    assert dev.process_index == 3
    assert dev.device_kind == "TPU7x"
    if global_dev_id == 0:
        assert mesh is ranked_by_axis[(ep.EP_AXIS_NAME,)]
    # Subsequent calls reuse the cached Mesh object so _OPS hits its id(mesh) key.
    assert ep.build_single_rank_mesh() is mesh
    # Distinct axis names get distinct cached meshes.
    other = ep.build_single_rank_mesh("experts")
    assert other is not None and other is not mesh
    assert other.shape == {"experts": 1}
    assert int(other.devices.flat[0].id) == global_dev_id
    assert ep.build_single_rank_mesh("experts") is other
    # Local PJRT device id is recorded in ep_device_placement_key() so even (0)
    # and odd (1) TPU v7x cores sharing VLLM_CACHE_ROOT get distinct cache keys,
    # and repeat calls after the key is read succeed with the same device id.
    assert ep.ep_device_placement_key() == (((0,), (global_dev_id,)),)
    assert ep.build_single_rank_mesh() is mesh


def test_build_single_rank_mesh_after_placement_key_raises(monkeypatch):
    """First single-rank mesh build after the compile cache key is read raises
    so an uncovered odd/even device id cannot silently pollute a shared cache."""
    from jax.sharding import Mesh
    from torch_tpu._internal.distributed import tpu_distributed
    from torch_tpu._internal.pallas.pallas import _PallasDevice

    monkeypatch.setattr(
        torch.tpu.pallas,
        "get_pallas_mesh",
        lambda axis_names: Mesh(
            np.array(
                [_PallasDevice(id=0, process_index=0, device_kind="TPU7x")],
                dtype=object,
            ),
            axis_names=axis_names,
        ),
    )
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(tpu_distributed, "global_device_id", lambda: 1)

    assert ep.ep_device_placement_key() == ()
    with pytest.raises(RuntimeError, match="after the compile cache key"):
        ep.build_single_rank_mesh()


def test_build_single_rank_mesh_propagates_device_id_error(monkeypatch):
    """If TorchTPU's global_device_id() fails, build_single_rank_mesh() lets
    the error propagate instead of silently falling back to device id 0, and
    leaves placement keys and the mesh cache untouched."""
    from torch_tpu._internal.distributed import tpu_distributed

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        tpu_distributed,
        "global_device_id",
        Mock(side_effect=RuntimeError("PJRT not initialized")),
    )

    with pytest.raises(RuntimeError, match="PJRT not initialized"):
        ep.build_single_rank_mesh()
    assert ep.ep_device_placement_key() == ()
    assert ep._SINGLE_RANK_MESH_CACHE == {}


@pytest.mark.parametrize(
    "dist_init, world_size, tp_size",
    [(False, 1, None), (True, 2, 1), (True, 1, 2), (True, 1, AssertionError)],
)
def test_build_single_rank_mesh_declines_non_single_rank(
    monkeypatch, dist_init, world_size, tp_size
):
    """Non-single-rank or uninitialized distributed worlds return None without
    calling get_tensor_model_parallel_world_size() before dist init."""
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: dist_init)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    if tp_size is None:
        tp_mock = Mock(side_effect=AssertionError("TP group queried before dist init"))
        monkeypatch.setattr(
            parallel_state, "get_tensor_model_parallel_world_size", tp_mock
        )
        assert ep.build_single_rank_mesh() is None
        tp_mock.assert_not_called()
    elif tp_size is AssertionError:
        monkeypatch.setattr(
            parallel_state,
            "get_tensor_model_parallel_world_size",
            Mock(side_effect=AssertionError("TP group not initialized")),
        )
        assert ep.build_single_rank_mesh() is None
    else:
        monkeypatch.setattr(
            parallel_state, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        assert ep.build_single_rank_mesh() is None


def test_ensure_gathered_device_coords_always_gathers_and_caches(monkeypatch):
    """When TPU_PALLAS_3D_REAL_COORDS=1, every rank enters all_gather_object."""
    from torch_tpu._internal.distributed import tpu_distributed

    monkeypatch.setattr(ep, "_GATHERED_DEVICE_COORDS", {})
    gda_mock = Mock(return_value=[])
    monkeypatch.setattr(tpu_distributed, "global_device_attributes", gda_mock)
    monkeypatch.setattr(tpu_distributed, "global_device_id", lambda: 10)
    monkeypatch.setattr(tpu_distributed, "local_device_coords", lambda: (0, 1, 0))

    gather_calls = []

    def _fake_all_gather(dst, item, group=None):
        gather_calls.append((item, group))
        dst[0] = (10, (0, 1, 0))
        dst[1] = (20, (1, 1, 0))

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather)
    fake_group = SimpleNamespace(world_size=2, cpu_group="cpu_grp")

    # Disabled: does not gather and leaves cache empty (canonical fallback).
    monkeypatch.setenv("TPU_PALLAS_3D_REAL_COORDS", "0")
    ep._ensure_gathered_device_coords(fake_group, (10, 20))
    assert gather_calls == []
    assert ep.get_gathered_device_coords() == {}

    # Enabled: enters all_gather_object unconditionally and populates cache.
    monkeypatch.setenv("TPU_PALLAS_3D_REAL_COORDS", "1")
    ep._ensure_gathered_device_coords(fake_group, (10, 20))
    assert gather_calls == [((10, (0, 1, 0)), "cpu_grp")]
    assert ep.get_gathered_device_coords() == {10: (0, 1, 0), 20: (1, 1, 0)}
    gda_mock.assert_not_called()


@pytest.mark.tpu_test
def test_lookup_global_device_coords_real_tpu():
    """Verify pinned torch_tpu exposes 3D coords for every local JAX TPU id."""
    devs = jax.devices("tpu")
    ids = [int(d.id) for d in devs]
    coords = ep.lookup_global_device_coords(ids)
    assert set(coords) == set(ids)
    assert all(len(c) == 3 for c in coords.values())
