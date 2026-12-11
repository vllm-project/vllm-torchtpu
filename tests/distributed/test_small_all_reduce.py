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
"""Tests for arming and dispatching the small TP all-reduce.

The kernel itself runs on real collectives in
tests/kernels/collectives/small_all_reduce_test.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import small_all_reduce as sar
from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel_sar

RANKS = tuple(range(8))
HIDDEN = 4096


class _Op:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, rank):
        self.calls += 1
        return x * (rank + 8).to(x.dtype)


def _group_all_reduce(x):
    return x * 4


@pytest.fixture
def armed(monkeypatch):
    op = _Op()
    monkeypatch.setattr(sar.envs, "TPU_SMALL_ALL_REDUCE_MAX_BYTES", 64 * HIDDEN * 2)
    monkeypatch.setattr(
        sar,
        "_ARMED",
        sar._Armed(op=op, ranks=RANKS, n=8, rank=torch.zeros(1, dtype=torch.int32)),
    )
    return op


def test_not_armed_returns_none(monkeypatch):
    monkeypatch.setattr(sar, "_ARMED", None)
    x = torch.ones(16, HIDDEN, dtype=torch.bfloat16)
    assert sar.maybe_small_all_reduce(list(RANKS), x, _group_all_reduce) is None


def test_armed_and_eligible_uses_op(armed):
    x = torch.ones(16, HIDDEN, dtype=torch.bfloat16)
    out = sar.maybe_small_all_reduce(list(RANKS), x, _group_all_reduce)
    assert armed.calls == 1
    assert out is not None and torch.equal(out, x * 8)


@pytest.mark.parametrize("rows", [1, 16, 24, 64])
def test_row_counts_up_to_the_cap_go_to_the_op(armed, rows):
    x = torch.ones(rows, HIDDEN, dtype=torch.bfloat16)
    assert sar.maybe_small_all_reduce(list(RANKS), x, _group_all_reduce) is not None
    assert armed.calls == 1


def test_above_the_cap_keeps_the_group_all_reduce(armed):
    x = torch.ones(65, HIDDEN, dtype=torch.bfloat16)
    out = sar.maybe_small_all_reduce(list(RANKS), x, _group_all_reduce)
    assert out is not None and torch.equal(out, x * 4)
    assert armed.calls == 0


def test_both_paths_lift_the_rank_buffer(armed, monkeypatch):
    """shape_variants hands buckets between traces only when they lift the
    same graph inputs, so the group path reads the op's rank buffer too."""
    lifted = {}

    def capture(rows):
        def backend(gm, example_inputs):
            lifted[rows] = shape_variants.graph_signature(gm)
            return gm.forward

        return backend

    monkeypatch.setattr(sar, "_log_dispatch", lambda hidden: None)
    # As in a backbone warmup, where each bucket group gets its own trace.
    monkeypatch.setattr(sar.shape_variants, "can_branch_on_token_count", lambda: True)
    for rows in (16, 128):
        torch._dynamo.reset()
        x = torch.ones(rows, HIDDEN, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        torch.compile(
            lambda t: sar.maybe_small_all_reduce(list(RANKS), t, _group_all_reduce),
            backend=capture(rows),
            fullgraph=True,
        )(x)
    assert lifted[16] == lifted[128]
    assert ("torch.int32", (1,)) in lifted[16]


def test_above_the_cap_goes_to_the_op_when_the_trace_cannot_branch(armed, monkeypatch):
    # One trace serves every bucket: the op picks kernel or psum from the
    # static shape itself.
    monkeypatch.setattr(sar.shape_variants, "can_branch_on_token_count", lambda: False)
    x = torch.ones(4096, HIDDEN, dtype=torch.bfloat16)
    assert sar.maybe_small_all_reduce(list(RANKS), x, _group_all_reduce) is not None
    assert armed.calls == 1


@pytest.mark.parametrize(
    "x, ranks",
    [
        pytest.param(torch.zeros(16, HIDDEN), RANKS, id="not_bf16"),
        pytest.param(
            torch.zeros(2, 8, HIDDEN, dtype=torch.bfloat16), RANKS, id="not_2d"
        ),
        pytest.param(
            torch.zeros(16, 1000, dtype=torch.bfloat16), RANKS, id="hidden_not_split"
        ),
        pytest.param(
            torch.zeros(16, HIDDEN, dtype=torch.bfloat16),
            tuple(range(8, 16)),
            id="other_group",
        ),
    ],
)
def test_ineligible_returns_none(armed, x, ranks):
    assert sar.maybe_small_all_reduce(list(ranks), x, _group_all_reduce) is None
    assert armed.calls == 0


def test_communicator_falls_back_when_not_dispatched(monkeypatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    from vllm_torchtpu.distributed import tpu_communicator

    calls = []
    monkeypatch.setattr(
        DeviceCommunicatorBase, "all_reduce", lambda self, x: calls.append(x) or x
    )
    monkeypatch.setattr(
        tpu_communicator, "maybe_small_all_reduce", lambda r, x, g: None
    )
    comm = object.__new__(tpu_communicator.TpuDeviceCommunicator)
    comm.ranks = list(RANKS)
    x = torch.ones(16, HIDDEN, dtype=torch.bfloat16)
    assert comm.all_reduce(x) is x and len(calls) == 1


def test_communicator_uses_small_all_reduce(monkeypatch):
    from vllm_torchtpu.distributed import tpu_communicator

    sentinel = torch.zeros(1)
    monkeypatch.setattr(
        tpu_communicator, "maybe_small_all_reduce", lambda r, x, g: sentinel
    )
    comm = object.__new__(tpu_communicator.TpuDeviceCommunicator)
    comm.ranks = list(RANKS)
    assert comm.all_reduce(torch.ones(16, HIDDEN, dtype=torch.bfloat16)) is sentinel


def test_mesh_chips_reads_the_coordinates_of_the_mesh_devices(monkeypatch):
    """get_pallas_mesh's devices carry ids only: the chips come from
    torch_tpu's attributes of each id, in mesh order."""
    from torch_tpu._internal.distributed import tpu_distributed

    # Two TensorCores per chip, the job's devices listed out of id order.
    attrs = [SimpleNamespace(id=i, coords=[i // 2 % 2, i // 4, 0]) for i in range(8)]
    monkeypatch.setattr(
        tpu_distributed, "global_device_attributes", lambda: attrs[::-1]
    )
    ids = [0, 1, 4, 5, 2, 3, 6, 7]
    mesh = SimpleNamespace(
        devices=np.array([SimpleNamespace(id=i) for i in ids], dtype=object),
        shape={"ep": 8},
    )
    chips = sar._mesh_chips(mesh, "ep")
    assert chips == (0, 0, 1, 1, 2, 2, 3, 3)
    assert kernel_sar.chip_routes(chips) is not None

    # An id torch_tpu does not report (get_pallas_mesh numbers the devices
    # by rank when it has no device assignment): the gather stays direct.
    mesh.devices[0] = SimpleNamespace(id=8)
    assert sar._mesh_chips(mesh, "ep") is None


def test_selftest_sums_are_exact_in_bf16():
    x = sar.selftest_inputs(8, 32, HIDDEN)
    total = x.sum(0)
    as_bf16 = torch.from_numpy(total).to(torch.bfloat16).to(torch.float32).numpy()
    assert np.array_equal(total, as_bf16)
    # Different rows, column chunks and ranks hold different values, so a
    # misplaced chunk changes the sum.
    assert not np.array_equal(x[0], x[1])
    assert not np.array_equal(total[0], total[1])
    assert not np.array_equal(total[:, :512], total[:, 512:1024])


def test_agreed_reason(monkeypatch):
    monkeypatch.setattr(sar, "_gather", lambda r: [None] * 8)
    assert sar._agreed_reason(None) is None
    monkeypatch.setattr(sar, "_gather", lambda r: ["x"] * 8)
    assert sar._agreed_reason("x") == "x"
    monkeypatch.setattr(sar, "_gather", lambda r: ["x"] + [None] * 7)
    got = sar._agreed_reason(None)
    assert got is not None and "disagree" in got


def test_prebuild_off_by_default(monkeypatch):
    monkeypatch.setattr(sar, "_ARMED", None)
    monkeypatch.setattr(sar, "_REFUSED", None)
    monkeypatch.setattr(sar.envs, "TPU_SMALL_ALL_REDUCE_MAX_BYTES", 0)
    assert sar.prebuild_small_all_reduce(torch.device("cpu"), (HIDDEN,)) is False
    assert sar._ARMED is None and sar._REFUSED is None


def _set_world(monkeypatch, tp_ranks=RANKS, ep_ranks=RANKS, world_size=8, dcp=1, pcp=1):
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.distributed import ep_mesh
    from vllm_torchtpu.distributed import pcp as pcp_mod

    monkeypatch.setattr(dcp_mod, "get_dcp_world_size", lambda: dcp)
    monkeypatch.setattr(pcp_mod, "get_pcp_world_size", lambda: pcp)

    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=len(tp_ranks), ranks=list(tp_ranks)),
    )
    monkeypatch.setattr(
        ep_mesh,
        "get_ep_group",
        lambda: None
        if ep_ranks is None
        else SimpleNamespace(world_size=len(ep_ranks), ranks=list(ep_ranks)),
    )
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="tp_eq_ep_eq_world"),
        pytest.param(dict(ep_ranks=None), id="no_ep_tp_eq_world"),
        pytest.param(dict(dcp=2), id="ep_with_dcp"),
    ],
)
def test_world_reason_accepts(monkeypatch, kwargs):
    _set_world(monkeypatch, **kwargs)
    assert sar._unsupported_world_reason() is None


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        pytest.param(dict(tp_ranks=(0,), ep_ranks=(0,)), "one device", id="tp1"),
        pytest.param(dict(ep_ranks=None, dcp=2), "context parallelism", id="no_ep_dcp"),
        pytest.param(dict(ep_ranks=None, pcp=2), "context parallelism", id="no_ep_pcp"),
        pytest.param(
            dict(ep_ranks=None, world_size=16), "whole torch", id="no_ep_not_world"
        ),
        pytest.param(dict(ep_ranks=(0, 1, 2, 3)), "not the EP ranks", id="tp_ne_ep"),
        pytest.param(dict(world_size=16), "whole torch.distributed", id="not_world"),
    ],
)
def test_world_reason_refuses(monkeypatch, kwargs, reason):
    _set_world(monkeypatch, **kwargs)
    got = sar._unsupported_world_reason()
    assert got is not None and reason in got


def test_prebuild_arms_on_the_tp_group_mesh_without_ep(monkeypatch):
    from vllm_torchtpu.distributed import ep_mesh

    _set_world(monkeypatch, ep_ranks=None)
    monkeypatch.setattr(sar, "_ARMED", None)
    monkeypatch.setattr(sar, "_REFUSED", None)
    monkeypatch.setattr(sar.envs, "TPU_SMALL_ALL_REDUCE_MAX_BYTES", 64 * HIDDEN * 2)
    monkeypatch.setattr(sar, "_gather", lambda obj: [obj] * 8)
    mesh = SimpleNamespace(shape={ep_mesh.EP_AXIS_NAME: 8})
    built = []
    monkeypatch.setattr(
        ep_mesh, "build_group_mesh", lambda g, axis: built.append(g) or (mesh, 3)
    )
    monkeypatch.setattr(
        ep_mesh, "build_ep_mesh", lambda **kw: pytest.fail("EP mesh built")
    )
    monkeypatch.setattr(sar, "_build_op", lambda m, axis, max_bytes: _Op())
    monkeypatch.setattr(sar, "_selftest", lambda armed, idx, dev, hs: [])
    assert sar.prebuild_small_all_reduce(torch.device("cpu"), (HIDDEN,)) is True
    assert len(built) == 1 and tuple(built[0].ranks) == RANKS
    assert sar._ARMED is not None and int(sar._ARMED.rank[0]) == 3
