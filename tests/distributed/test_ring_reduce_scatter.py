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
"""Tests for the TP reduce-scatter's ring order, its arming and dispatch."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import ep_mesh, hier_reduce_scatter, mesh_utils
from vllm_torchtpu.distributed import ring_reduce_scatter as rrs

N = 32
RANKS = tuple(range(N))
# Chip order inside a host as the served 2x2x4 runs enumerate it.
SNAKE = ((0, 0), (0, 1), (1, 1), (1, 0))
RASTER = ((0, 0), (1, 0), (0, 1), (1, 1))


def _chips(planes, plane=SNAKE):
    """(x, y, z) of each TensorCore, two per chip, hosts in `planes` order."""
    return [(x, y, z) for z in planes for x, y in plane for _ in range(2)]


# bf16 [2048, 8192] reduce-scatter, us per call, over each device order on a
# 2x2x4 tpu7x slice (SparseCore offload): the orders the model calls
# ring friendly ran 180-188 us, the others 354-368 us.
@pytest.mark.parametrize(
    "chips, friendly",
    [
        pytest.param(_chips([3, 0, 2, 1]), False, id="z3021_359us"),
        pytest.param(_chips([0, 3, 2, 1]), True, id="z0321_187us"),
        pytest.param(_chips([0, 1, 2, 3]), True, id="z0123_186us"),
        pytest.param(_chips([3, 2, 1, 0]), True, id="z3210_186us"),
        pytest.param(_chips([3, 0, 1, 2]), True, id="z3012_188us"),
        pytest.param(_chips([1, 2, 3, 0]), True, id="z1230_189us"),
        pytest.param(_chips([0, 2, 1, 3]), False, id="z0213_364us"),
        pytest.param(_chips([0, 1, 3, 2]), True, id="z0132_180us"),
        pytest.param(_chips([0, 1, 2, 3], RASTER), False, id="raster_z0123_354us"),
        pytest.param(_chips([3, 0, 2, 1], RASTER), False, id="raster_z3021_357us"),
    ],
)
def test_link_load_separates_the_measured_orders(chips, friendly):
    assert (rrs.ring_link_load(chips) <= 1) == friendly


def test_a_friendly_order_is_kept():
    assert rrs.ring_friendly_order(_chips([0, 3, 2, 1])) == RANKS


def test_hosts_are_reordered_whole():
    chips = _chips([3, 0, 2, 1])
    order = rrs.ring_friendly_order(chips)
    assert order is not None and sorted(order) == list(RANKS)
    assert rrs.ring_link_load([chips[i] for i in order]) <= 1
    assert order[:8] == RANKS[:8]
    hosts = [order[k : k + 8] for k in range(0, N, 8)]
    assert all(h == tuple(range(h[0], h[0] + 8)) and h[0] % 8 == 0 for h in hosts)


def test_no_host_order_fixes_a_bad_order_inside_hosts():
    assert rrs.ring_friendly_order(_chips([0, 1, 2, 3], RASTER)) is None


def _armed(order=None, group="ring"):
    if order is None:
        order = rrs.ring_friendly_order(_chips([3, 0, 2, 1]))
    return rrs._Armed(ranks=RANKS, group=group, order=order)


def test_every_rank_gets_its_own_rows():
    """Emulates the reduce-scatter over the ring-ordered group: ring position
    k gets the sum of every rank's row block k."""
    armed = _armed()
    rows, hidden = 4, 3
    parts = torch.randn(N, N * rows, hidden)
    sent = []

    def fake_reduce_scatter(out, x, group):
        assert group == "ring" and out.shape == (rows, hidden)
        sent.append(x)

    with patch.object(torch.distributed, "reduce_scatter_tensor", fake_reduce_scatter):
        for r in RANKS:
            rrs._ring_reduce_scatter(armed, parts[r])
    blocks = torch.stack(sent).sum(0).unflatten(0, (N, rows))
    expected = parts.sum(0).unflatten(0, (N, rows))
    for k, r in enumerate(armed.order):
        torch.testing.assert_close(blocks[k], expected[r])


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(rrs, "_ARMED", _armed())
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    calls = []
    monkeypatch.setattr(
        rrs, "_ring_reduce_scatter", lambda armed, x: calls.append(x) or x[:1]
    )
    return calls


def _big(rows=2048):
    return torch.zeros(rows, 8192, dtype=torch.bfloat16)


def test_armed_serves_its_group(served):
    x = _big()
    assert rrs.ring_reduce_scatter(RANKS, x, 0) is not None
    assert rrs.ring_reduce_scatter(RANKS, x, -2) is not None
    assert len(served) == 2


@pytest.mark.parametrize(
    "ranks, x, dim",
    [
        pytest.param(tuple(range(8)), _big(), 0, id="other_group"),
        pytest.param(RANKS, _big(), 1, id="not_dim0"),
        pytest.param(RANKS, _big(rows=128), 0, id="small"),
        pytest.param(RANKS, _big(rows=2047), 0, id="not_split"),
    ],
)
def test_ineligible_calls_decline(served, ranks, x, dim):
    assert rrs.ring_reduce_scatter(ranks, x, dim) is None
    assert not served


def test_a_trace_that_cannot_branch_declines(served, monkeypatch):
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: False)
    assert rrs.ring_reduce_scatter(RANKS, _big(), 0) is None


def test_not_armed_declines(monkeypatch):
    monkeypatch.setattr(rrs, "_ARMED", None)
    assert rrs.ring_reduce_scatter(RANKS, _big(), 0) is None


def _arm(
    *, planes=(3, 0, 2, 1), flag=True, world_reason=None, selftest=True, coords=True
):
    """prebuild_ring_reduce_scatter with the groups and devices stubbed;
    returns (armed, groups built)."""
    chips = _chips(planes)
    devices = [
        SimpleNamespace(id=i, coords=c if coords else None) for i, c in enumerate(chips)
    ]
    layout = SimpleNamespace(ranks=RANKS, device_ids=RANKS)
    tp = SimpleNamespace(ranks=list(RANKS), world_size=N, rank_in_group=5)
    built = []
    with (
        patch.object(rrs, "_DONE", False),
        patch.object(rrs, "_ARMED", None),
        patch.object(envs, "TPU_RING_ORDERED_REDUCE_SCATTER", flag),
        patch.object(rrs, "_unsupported_world_reason", return_value=world_reason),
        patch.object(hier_reduce_scatter, "_gather_reasons", side_effect=lambda r: [r]),
        patch.object(mesh_utils, "get_cp_group_layout", return_value=layout),
        patch.object(ep_mesh, "record_device_placement"),
        patch.object(ep_mesh, "device_attributes", return_value=devices),
        patch.object(
            torch.distributed,
            "new_group",
            side_effect=lambda ranks, sort_ranks: built.append(ranks) or "g",
        ),
        patch.object(rrs, "_selftest", return_value=selftest),
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp),
    ):
        return rrs.prebuild_ring_reduce_scatter(torch.device("cpu"), 8192), built


def test_arms_when_the_tp_order_loads_a_link_twice():
    armed, built = _arm()
    assert armed and len(built) == 1
    chips = _chips((3, 0, 2, 1))
    assert rrs.ring_link_load([chips[r] for r in built[0]]) <= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dict(planes=(0, 3, 2, 1)), id="already_friendly"),
        pytest.param(dict(flag=False), id="flag_off"),
        pytest.param(dict(world_reason="not the world"), id="world"),
        pytest.param(dict(coords=False), id="no_coords"),
        pytest.param(dict(planes=(0, 2, 1, 3, 4, 5)), id="longer_than_4"),
    ],
)
def test_declines(kwargs):
    armed, built = _arm(**kwargs)
    assert not armed and not built


def test_a_failed_selftest_raises():
    with pytest.raises(RuntimeError, match="self-test failed"):
        _arm(selftest=False)
