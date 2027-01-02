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

import builtins
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import jax
import pytest
import torch
from vllm.distributed import parallel_state

from vllm_torchtpu.distributed import mesh_utils, pcp

# The real function, captured before any test patches it, so the fakes below
# reject a call that its signature would reject.
_REAL_GET_PALLAS_MESH = torch.tpu.pallas.get_pallas_mesh


@pytest.fixture(autouse=True)
def isolated_caches(monkeypatch):
    monkeypatch.setattr(mesh_utils, "_LAYOUT_CACHE", {})
    # Each axis keeps its own mesh cache; mesh_utils holds only the layout.
    monkeypatch.setattr(pcp, "_MESH_CACHE", {})
    monkeypatch.setattr(pcp, "_WHOLE_STEP_PCP_ARCHS", set())


@pytest.mark.parametrize(
    "group",
    [
        None,
        SimpleNamespace(world_size=1, rank_in_group=0),
        SimpleNamespace(world_size=4, rank_in_group=2),
    ],
)
def test_native_group_accessors(monkeypatch, group):
    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: group)
    assert pcp.get_pcp_group() is group
    assert pcp.get_pcp_rank() == (group.rank_in_group if group else 0)
    assert pcp.get_pcp_world_size() == (group.world_size if group else 1)


def test_get_pcp_group_returns_none_when_native_symbol_is_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.distributed.parallel_state":
            raise ImportError("native PCP group is unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert pcp.get_pcp_group() is None


def test_uninitialized_native_group(monkeypatch):
    monkeypatch.setattr(
        parallel_state, "get_pcp_group", Mock(side_effect=AssertionError)
    )
    assert pcp.get_pcp_group() is None


@pytest.mark.parametrize("group", [None, SimpleNamespace(world_size=1)])
def test_single_rank_collectives_preserve_tensor(monkeypatch, group):
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: group)
    tensor = torch.ones(2, 3).t()
    assert pcp.all_gather_equal_tokens(tensor) is tensor
    assert pcp.all_reduce_sum(tensor) is tensor


@pytest.mark.parametrize(
    "dim,as_list,contiguous",
    [
        (0, False, False),
        (1, False, False),
        (1, False, True),
        (1, True, False),
        (1, True, True),
    ],
)
def test_all_gather_equal_tokens_materializes_contiguous_input(
    monkeypatch, dim, as_list, contiguous
):
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    if contiguous:
        tensor = tensor.contiguous()
    group = Mock(world_size=2)

    def gather(value, dim):
        assert value.is_contiguous()
        torch.testing.assert_close(value, tensor)
        parts = [value, value + 10]
        return parts if as_list else torch.cat(parts, dim=dim)

    group.all_gather.side_effect = gather
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: group)
    torch.testing.assert_close(
        pcp.all_gather_equal_tokens(tensor, dim=dim),
        torch.cat([tensor, tensor + 10], dim=dim),
    )
    group.all_gather.assert_called_once()
    assert group.all_gather.call_args.kwargs == {"dim": dim}


@pytest.mark.parametrize("contiguous", [True, False])
def test_reduce_materializes_input(monkeypatch, contiguous):
    tensor = torch.arange(6).reshape(2, 3)
    if not contiguous:
        tensor = tensor.t()
    group = Mock(world_size=2)
    group.all_reduce.side_effect = lambda value: value * 2
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: group)
    torch.testing.assert_close(pcp.all_reduce_sum(tensor), tensor * 2)
    value = group.all_reduce.call_args.args[0]
    assert value.is_contiguous()
    if contiguous:
        assert value is tensor


@pytest.mark.parametrize(
    "available,initialized,expected",
    [(False, False, 0), (True, False, 0), (True, True, 7)],
)
def test_global_rank_probe(monkeypatch, available, initialized, expected):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: available)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: initialized)
    get_rank = Mock(return_value=7)
    monkeypatch.setattr(torch.distributed, "get_rank", get_rank)
    assert mesh_utils._get_current_global_rank() == expected
    assert get_rank.call_count == int(available and initialized)


@pytest.fixture
def runtime():
    from torch_tpu._internal.distributed import tpu_distributed

    return tpu_distributed


def test_native_device_id(monkeypatch, runtime):
    monkeypatch.setattr(runtime, "global_device_id", lambda: 9)
    assert mesh_utils._get_tpu_global_device_id() == 9


@pytest.mark.parametrize("devices", [[], [SimpleNamespace(id=17)], [SimpleNamespace()]])
def test_device_id_fallback(monkeypatch, runtime, devices):
    monkeypatch.setattr(runtime, "global_device_id", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(jax, "local_devices", lambda: devices)
    assert mesh_utils._get_tpu_global_device_id() == (
        17 if devices and hasattr(devices[0], "id") else 0
    )


def test_device_id_without_runtime(monkeypatch, runtime):
    monkeypatch.setattr(runtime, "global_device_id", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(jax, "local_devices", Mock(side_effect=RuntimeError))
    assert mesh_utils._get_tpu_global_device_id() == 0


@pytest.mark.parametrize("missing", [False, True])
def test_rank_device_collective(monkeypatch, missing):
    cpu_group = object()
    group = SimpleNamespace(world_size=2, cpu_group=cpu_group)

    def gather(output, value, *, group):
        assert group is cpu_group
        assert value == (6, 20)
        assert output == [None, None]
        output[:] = [(6, 20), None if missing else (2, 40)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if missing:
        with pytest.raises(RuntimeError, match="empty entry"):
            mesh_utils._collect_rank_to_device_id(group, 6, 20)
    else:
        assert mesh_utils._collect_rank_to_device_id(group, 6, 20) == {6: 20, 2: 40}


def test_group_layout_orders_mapping_and_scopes_cache(monkeypatch):
    group = SimpleNamespace(world_size=4, ranks=[2, 4, 6, 8], rank_in_group=2)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: group)
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 6)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 10)
    gather = Mock(return_value={8: 30, 6: 10, 4: 20, 2: 40})
    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", gather)
    layout = pcp.get_pcp_group_layout()
    assert layout == pcp.PcpGroupLayout((2, 4, 6, 8), (40, 20, 10, 30), 2, 4)
    assert (layout.device_id, layout.prev_rank_in_group, layout.next_rank_in_group) == (
        10,
        1,
        3,
    )
    assert pcp.get_pcp_group_layout() is layout
    gather.assert_called_once_with(group, 6, 10)
    group.ranks = [8, 6, 4, 2]
    group.rank_in_group = 1
    assert pcp.get_pcp_group_layout().device_ids == (30, 10, 20, 40)
    assert gather.call_count == 2


@pytest.mark.parametrize("rank,prev,next_rank", [(0, 3, 1), (3, 2, 0)])
def test_ring_wraparound(rank, prev, next_rank):
    layout = pcp.PcpGroupLayout((0, 1, 2, 3), (10, 11, 12, 13), rank, 4)
    assert layout.prev_rank_in_group == prev
    assert layout.next_rank_in_group == next_rank


def test_single_rank_layout(monkeypatch):
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: None)
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 6)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 10)
    layout = pcp.get_pcp_group_layout()
    assert layout == pcp.PcpGroupLayout((6,), (10,), 0, 1)
    assert layout.prev_rank_in_group == layout.next_rank_in_group == 0


def test_layout_missing_rank_is_not_cached(monkeypatch):
    group = SimpleNamespace(world_size=2, ranks=[2, 6], rank_in_group=0)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: group)
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 2)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 10)
    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", lambda *args: {2: 10})
    with pytest.raises(RuntimeError, match=r"missing=\[6\]"):
        pcp.get_pcp_group_layout()
    assert mesh_utils._LAYOUT_CACHE == {}


def _pcp_mesh_environment(monkeypatch, layout_holder, world_size=2):
    """Everything ``get_or_create_pcp_mesh`` reads, except Torchtpu itself.

    ``get_cp_group_layout`` is patched on ``pcp`` rather than on
    ``mesh_utils``: PCP builds its own mesh, so the name that gets called is
    the one bound in ``pcp``'s namespace by its ``from ... import``.
    """
    monkeypatch.setattr(pcp, "get_cp_group_layout", lambda group: layout_holder[0])
    monkeypatch.setattr(
        parallel_state,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=world_size, rank_in_group=0),
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: world_size)
    # A mesh ordered by device id would disagree with the host's
    # rank_in_group split on any machine where the two orders differ, so the
    # point of the change is that this list is never consulted.
    monkeypatch.setattr(
        jax,
        "devices",
        Mock(
            side_effect=AssertionError(
                "get_or_create_pcp_mesh must not look at jax.devices()"
            )
        ),
    )
    get_pallas_mesh = create_autospec(
        _REAL_GET_PALLAS_MESH, side_effect=lambda **kwargs: object()
    )
    monkeypatch.setattr(torch.tpu.pallas, "get_pallas_mesh", get_pallas_mesh)
    return get_pallas_mesh


@pytest.mark.tpu_test
def test_mesh_comes_from_pallas_and_caches_by_axis_and_devices(monkeypatch):
    holder = [pcp.PcpGroupLayout((0, 1), (30, 10), 0, 2)]
    get_pallas_mesh = _pcp_mesh_environment(monkeypatch, holder)

    first = pcp.get_or_create_pcp_mesh()
    # Only the axis name: get_pallas_mesh numbers positions by PyTorch rank,
    # which is the binding torch_tpu#3522 guarantees, so there is no device
    # array to hand it.
    assert get_pallas_mesh.call_args.kwargs == {"axis_names": ("pcp",)}
    assert pcp.get_or_create_pcp_mesh() is first
    assert pcp.get_or_create_pcp_mesh("ring") is not first
    holder[0] = pcp.PcpGroupLayout((0, 1), (10, 30), 1, 2)
    assert pcp.get_or_create_pcp_mesh() is not first
    assert get_pallas_mesh.call_count == 3


@pytest.mark.tpu_test
def test_mesh_rejects_a_pcp_group_smaller_than_the_world(monkeypatch):
    holder = [pcp.PcpGroupLayout((0, 1), (30, 10), 0, 2)]
    get_pallas_mesh = _pcp_mesh_environment(monkeypatch, holder, world_size=2)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 4)

    with pytest.raises(NotImplementedError, match="world_size=2"):
        pcp.get_or_create_pcp_mesh()
    get_pallas_mesh.assert_not_called()
    assert pcp._MESH_CACHE == {}


def _stage_mesh_environment(monkeypatch, holder, mesh_device_ids):
    """A slice of four pipeline stages of two devices, seen from stage 1."""
    _pcp_mesh_environment(monkeypatch, holder, world_size=2)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 8)
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=4, rank_in_group=1),
    )
    group = SimpleNamespace(
        world_size=2, rank_in_group=0, ranks=[2, 3], device_group=object()
    )
    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: group)

    mesh = SimpleNamespace(
        devices=SimpleNamespace(
            flat=[SimpleNamespace(id=device_id) for device_id in mesh_device_ids]
        )
    )
    get_pallas_mesh = create_autospec(_REAL_GET_PALLAS_MESH, return_value=mesh)
    monkeypatch.setattr(torch.tpu.pallas, "get_pallas_mesh", get_pallas_mesh)
    return group, mesh, get_pallas_mesh


@pytest.mark.tpu_test
def test_mesh_covers_the_stage_under_pipeline_parallelism(monkeypatch):
    holder = [pcp.PcpGroupLayout((2, 3), (4, 5), 0, 2)]
    group, mesh, get_pallas_mesh = _stage_mesh_environment(monkeypatch, holder, (4, 5))

    assert pcp.get_or_create_pcp_mesh() is mesh
    get_pallas_mesh.assert_called_once_with(
        axis_names=("pcp",), mesh_shape=(2,), process_group=group.device_group
    )


@pytest.mark.tpu_test
def test_stage_mesh_rejects_devices_other_than_the_stage(monkeypatch):
    holder = [pcp.PcpGroupLayout((2, 3), (4, 5), 0, 2)]
    _stage_mesh_environment(monkeypatch, holder, (0, 1))

    with pytest.raises(RuntimeError, match="stage's devices"):
        pcp.get_or_create_pcp_mesh()
    assert pcp._MESH_CACHE == {}


@pytest.mark.tpu_test
def test_stage_mesh_rejects_ranks_outside_the_stage(monkeypatch):
    holder = [pcp.PcpGroupLayout((0, 1), (0, 1), 0, 2)]
    _, _, get_pallas_mesh = _stage_mesh_environment(monkeypatch, holder, (0, 1))

    with pytest.raises(RuntimeError, match=r"ranks 0\.\.N-1"):
        pcp.get_or_create_pcp_mesh()
    get_pallas_mesh.assert_not_called()


@pytest.mark.tpu_test
def test_mesh_rejects_a_permuted_pcp_group(monkeypatch):
    monkeypatch.setattr(pcp, "_MESH_CACHE", {})
    # rank_in_group 0 is PyTorch rank 2, but the kernel's partition 0 is
    # PyTorch rank 0, so the host's split and the kernel's view disagree.
    holder = [pcp.PcpGroupLayout((2, 6), (30, 10), 0, 2)]
    _pcp_mesh_environment(monkeypatch, holder)

    with pytest.raises(RuntimeError, match=r"ranks 0\.\.N-1"):
        pcp.get_or_create_pcp_mesh()
    assert pcp._MESH_CACHE == {}


@pytest.mark.tpu_test
@pytest.mark.parametrize("pcp_size,tp_size", [(4, 2), (8, 1), (1, 8), (16, 2)])
def test_pcp_tp_mesh_uses_runtime_rank_factorization(monkeypatch, pcp_size, tp_size):
    for rank in range(pcp_size * tp_size):
        pcp_rank, tp_rank = divmod(rank, tp_size)
        ranks = tuple(range(tp_rank, pcp_size * tp_size, tp_size))
        # Deliberately unrelated device IDs: logical order comes from ranks.
        holder = [
            pcp.PcpGroupLayout(ranks, tuple(100 - r for r in ranks), pcp_rank, pcp_size)
        ]
        native = _pcp_mesh_environment(monkeypatch, holder, pcp_size * tp_size)
        tp_group = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=tp_rank,
            ranks=list(range(pcp_rank * tp_size, (pcp_rank + 1) * tp_size)),
        )
        monkeypatch.setattr(
            parallel_state, "get_tp_group", lambda tp_group=tp_group: tp_group
        )
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
        mesh = pcp.get_or_create_pcp_mesh(tp_axis_name="tp")
        native.assert_called_once_with(
            axis_names=("pcp", "tp"), mesh_shape=(pcp_size, tp_size)
        )
        assert pcp.get_or_create_pcp_mesh(tp_axis_name="tp") is mesh
        pcp._MESH_CACHE.clear()


@pytest.mark.tpu_test
def test_pcp_tp_mesh_rejects_wrong_tp_rank_order(monkeypatch):
    holder = [pcp.PcpGroupLayout((0, 2, 4, 6), (0, 4, 6, 2), 0, 4)]
    native = _pcp_mesh_environment(monkeypatch, holder, 8)
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0, ranks=[1, 0]),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    with pytest.raises(RuntimeError, match="TP group coordinates"):
        pcp.get_or_create_pcp_mesh(tp_axis_name="tp")
    native.assert_not_called()


def test_whole_step_pcp_registry_controls_pcp_splits_tokens():
    whole_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="WholeStepTestArch")
    )
    other_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="StandardTestArch")
    )
    no_model_cfg = SimpleNamespace(model_config=None)
    assert pcp.pcp_splits_tokens(whole_cfg) is True
    assert pcp.pcp_splits_tokens(other_cfg) is True
    assert pcp.pcp_splits_tokens(no_model_cfg) is True

    pcp.register_whole_step_pcp_architectures("WholeStepTestArch")
    assert pcp.pcp_splits_tokens(whole_cfg) is False
    assert pcp.pcp_splits_tokens(other_cfg) is True
    assert pcp.pcp_splits_tokens(no_model_cfg) is True


@pytest.mark.parametrize(
    ("args", "exc_type"),
    [
        ((), ValueError),
        (("",), ValueError),
        (("WholeStepTestArch", ""), ValueError),
        ((("WholeStepTestArch",),), TypeError),
    ],
    ids=["empty_call", "empty_str", "partial_empty_str", "tuple_arg"],
)
def test_register_whole_step_pcp_architectures_validates_inputs(args, exc_type):
    with pytest.raises(exc_type):
        pcp.register_whole_step_pcp_architectures(*args)
    assert not pcp._WHOLE_STEP_PCP_ARCHS
