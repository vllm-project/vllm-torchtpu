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
"""Tests for arming TPU_MOE_DEVICE_ORDER_DISPATCH and routing the MoE's
collectives to the device-id ordered group.

The collectives run over real ranks in test_moe_device_order_multichip.py.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import hier_reduce_scatter as hrs
from vllm_torchtpu.distributed import moe_device_order as mdo

RANKS = tuple(range(8))
HIDDEN = 512


class _Group:
    def __init__(self, ranks=RANKS):
        self.ranks = list(ranks)
        self.world_size = len(self.ranks)
        self.calls = 0

    def reduce_scatter(self, x, dim):
        assert dim == 0
        self.calls += 1
        return x[: x.shape[0] // self.world_size]


class _Op:
    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x[: x.shape[0] // 8]


@pytest.fixture
def armed(monkeypatch):
    pg = object()
    monkeypatch.setattr(mdo, "_ARMED", mdo._Armed(ranks=RANKS, process_group=pg))
    return pg


def test_view_is_the_group_when_not_armed(monkeypatch):
    monkeypatch.setattr(mdo, "_ARMED", None)
    group = _Group()
    assert mdo.device_order_view(group) is group
    assert mdo.device_order_view(None) is None


def test_view_is_the_group_for_other_ranks(armed):
    group = _Group(ranks=range(8, 16))
    assert mdo.device_order_view(group) is group


def test_view_reorders_the_ep_group(armed):
    view = mdo.device_order_view(_Group())
    assert mdo.device_ordered(view)
    assert list(view.ranks) == list(RANKS) and view.world_size == 8
    assert view.process_group is armed


def test_view_collectives_run_over_the_sorted_group(armed, monkeypatch):
    from torch.distributed import _functional_collectives as funcol

    seen = []

    def all_gather_tensor(x, dim, group):
        seen.append(("all_gather", dim, group))
        return torch.cat([x] * 8)

    def reduce_scatter_tensor(x, op, dim, group):
        seen.append(("reduce_scatter", op, dim, group))
        return x[: x.shape[0] // 8]

    monkeypatch.setattr(funcol, "all_gather_tensor", all_gather_tensor)
    monkeypatch.setattr(funcol, "reduce_scatter_tensor", reduce_scatter_tensor)
    monkeypatch.setattr(funcol, "wait_tensor", lambda t: t)
    view = mdo.device_order_view(_Group())
    x = torch.zeros(16, 4)
    assert view.all_gather(x, dim=0).shape == (128, 4)
    assert view.reduce_scatter(x, dim=0).shape == (2, 4)
    assert seen == [("all_gather", 0, armed), ("reduce_scatter", "sum", 0, armed)]
    with pytest.raises(NotImplementedError):
        view.all_gather(x, dim=1)


def test_combine_takes_the_op_of_its_block_order(armed, monkeypatch):
    op, device_order_op = _Op(), _Op()
    monkeypatch.setattr(
        hrs,
        "_ARMED",
        hrs._Armed(op=op, ranks=RANKS, device_order_op=device_order_op),
    )
    x = torch.zeros(64, HIDDEN, dtype=torch.bfloat16)
    group = _Group()
    hrs.moe_combine_reduce_scatter(group, x)
    hrs.moe_combine_reduce_scatter(mdo.device_order_view(group), x)
    assert (op.calls, device_order_op.calls, group.calls) == (1, 1, 0)


def test_device_ordered_combine_without_its_op_uses_the_sorted_group(
    armed, monkeypatch
):
    monkeypatch.setattr(hrs, "_ARMED", hrs._Armed(op=_Op(), ranks=RANKS))
    view = mdo.device_order_view(_Group())
    calls = []
    monkeypatch.setattr(
        view, "reduce_scatter", lambda x, dim: calls.append(dim) or x[:8]
    )
    hrs.moe_combine_reduce_scatter(view, torch.zeros(64, HIDDEN, dtype=torch.bfloat16))
    assert calls == [0]
    assert not hrs.splits_moe_combine(view, 64, 2, HIDDEN, torch.bfloat16)


_SUPPORTED = dict(
    ep=SimpleNamespace(world_size=8, ranks=list(RANKS)),
    world_size=8,
    dp_ranks=list(RANKS),
    device_ids=(0, 1, 4, 5, 6, 7, 2, 3),
    pcp=1,
    dcp=1,
    sorted_gather=False,
)


@pytest.fixture
def world(monkeypatch):
    """A supported world (one tpu7x 2x2x1 host, EP = DP = world = 8); tests
    change its entries."""
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import dcp, ep_mesh, pcp

    state = dict(_SUPPORTED)
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: state["ep"])
    monkeypatch.setattr(dist, "get_world_size", lambda: state["world_size"])
    monkeypatch.setattr(
        parallel_state, "get_dp_group", lambda: SimpleNamespace(ranks=state["dp_ranks"])
    )
    monkeypatch.setattr(ep_mesh, "ep_device_ids", lambda: state["device_ids"])
    monkeypatch.setattr(pcp, "get_pcp_world_size", lambda: state["pcp"])
    monkeypatch.setattr(dcp, "get_dcp_world_size", lambda: state["dcp"])
    monkeypatch.setattr(mdo.envs, "MOE_FUSED_EP_SORTED_GATHER", False, raising=False)
    return state


def test_reason_accepts_supported_world(world):
    assert mdo._unsupported_reason() is None


@pytest.mark.parametrize(
    "overrides, reason",
    [
        pytest.param(dict(ep=None), "expert parallelism is off", id="no_ep"),
        pytest.param(dict(world_size=16), "whole torch.distributed", id="ep_not_world"),
        pytest.param(
            dict(dp_ranks=[0, 1, 2, 3]), "DP group's ranks differ", id="dp_not_ep"
        ),
        pytest.param(dict(pcp=2), "PCP or DCP", id="pcp"),
        pytest.param(dict(dcp=2), "PCP or DCP", id="dcp"),
        pytest.param(dict(device_ids=None), "not distinct", id="no_ids"),
        pytest.param(
            dict(device_ids=(0, 0, 1, 2, 3, 4, 5, 6)), "not distinct", id="dup_ids"
        ),
    ],
)
def test_reason_refuses(world, overrides, reason):
    world.update(overrides)
    got = mdo._unsupported_reason()
    assert got is not None and reason in got


def test_reason_refuses_rank_ordered_fused_ep_mesh(world, monkeypatch):
    monkeypatch.setattr(mdo.envs, "MOE_FUSED_EP_SORTED_GATHER", True, raising=False)
    assert "rank order" in mdo._unsupported_reason()


@pytest.fixture
def arming(monkeypatch):
    from vllm_torchtpu.distributed import ep_mesh

    monkeypatch.setattr(mdo, "_ARMED", None)
    monkeypatch.setattr(mdo, "_REFUSED", None)
    monkeypatch.setattr(mdo.envs, "TPU_MOE_DEVICE_ORDER_DISPATCH", True, raising=False)
    monkeypatch.setattr(mdo, "_unsupported_reason", lambda: None)
    monkeypatch.setattr(hrs, "_gather_reasons", lambda reason: [reason])
    state = SimpleNamespace(pg=object(), groups=0)

    def sorted_gather():
        state.groups += 1
        return state.pg, (0, 1, 6, 7, 2, 3, 4, 5)

    monkeypatch.setattr(ep_mesh, "ep_sorted_gather_group", sorted_gather)
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: _Group())
    return state


def test_arming_is_a_noop_when_off(monkeypatch):
    monkeypatch.setattr(mdo, "_ARMED", None)
    monkeypatch.setattr(mdo, "_REFUSED", None)
    monkeypatch.setattr(mdo.envs, "TPU_MOE_DEVICE_ORDER_DISPATCH", False, raising=False)
    monkeypatch.setattr(
        mdo, "_unsupported_reason", lambda: pytest.fail("must not inspect the world")
    )
    assert mdo.arm_device_order_dispatch() is False


def test_arming_builds_the_group_once(arming):
    assert mdo.arm_device_order_dispatch() is True
    assert mdo.arm_device_order_dispatch() is True
    assert arming.groups == 1
    assert mdo._ARMED is not None
    assert mdo._ARMED.ranks == RANKS and mdo._ARMED.process_group is arming.pg


def test_arming_refuses_on_every_rank_if_one_refuses(arming, monkeypatch):
    monkeypatch.setattr(
        hrs, "_gather_reasons", lambda reason: [reason, "PCP or DCP is on"]
    )
    assert mdo.arm_device_order_dispatch() is False
    assert arming.groups == 0 and mdo._REFUSED is not None
    assert mdo.arm_device_order_dispatch() is False


def test_hier_rs_builds_an_identity_ordered_op_when_device_ordered(arming, monkeypatch):
    from vllm_torchtpu.distributed import ep_mesh

    monkeypatch.setattr(hrs, "_ARMED", None)
    monkeypatch.setattr(hrs, "_REFUSED", None)
    monkeypatch.setattr(hrs.envs, "TPU_MOE_EP_HIER_RS", "bf16", raising=False)
    monkeypatch.setattr(hrs, "_unsupported_world_reason", lambda draft_model: None)
    monkeypatch.setattr(
        ep_mesh,
        "build_ep_mesh",
        lambda axis_name: SimpleNamespace(
            devices=__import__("numpy").asarray(
                [SimpleNamespace(id=i) for i in range(8)], dtype=object
            )
        ),
    )
    monkeypatch.setattr(ep_mesh, "ep_rank_order", lambda: (0, 1, 6, 7, 2, 3, 4, 5))
    builds = []

    def build(mesh, order, axis_name, **kwargs):
        builds.append((order, kwargs.get("op_name", hrs.OP_NAME)))
        return _Op()

    monkeypatch.setattr(hrs, "_build_op", build)
    assert hrs.prebuild_hier_reduce_scatter() is True
    assert builds == [
        ((0, 1, 6, 7, 2, 3, 4, 5), hrs.OP_NAME),
        (tuple(range(8)), f"{hrs.OP_NAME}_device_order"),
    ]
    assert hrs._ARMED.device_order_op is not None
