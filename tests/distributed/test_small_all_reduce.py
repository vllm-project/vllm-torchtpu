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

from vllm_torchtpu.distributed import small_all_reduce as sar

RANKS = tuple(range(8))
HIDDEN = 4096


class _Op:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, rank):
        self.calls += 1
        return x * 8


@pytest.fixture
def armed(monkeypatch):
    op = _Op()
    monkeypatch.setattr(
        sar,
        "_ARMED",
        sar._Armed(op=op, ranks=RANKS, n=8, rank=torch.zeros(1, dtype=torch.int32)),
    )
    return op


def test_not_armed_returns_none(monkeypatch):
    monkeypatch.setattr(sar, "_ARMED", None)
    x = torch.ones(16, HIDDEN, dtype=torch.bfloat16)
    assert sar.maybe_small_all_reduce(list(RANKS), x) is None


def test_armed_and_eligible_uses_op(armed):
    x = torch.ones(16, HIDDEN, dtype=torch.bfloat16)
    out = sar.maybe_small_all_reduce(list(RANKS), x)
    assert armed.calls == 1
    assert out is not None and torch.equal(out, x * 8)


@pytest.mark.parametrize("rows", [1, 16, 24, 4096])
def test_any_row_count_goes_to_the_op(armed, rows):
    # The op picks kernel or psum from the static shape itself.
    x = torch.ones(rows, HIDDEN, dtype=torch.bfloat16)
    assert sar.maybe_small_all_reduce(list(RANKS), x) is not None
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
    assert sar.maybe_small_all_reduce(list(ranks), x) is None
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
    monkeypatch.setattr(tpu_communicator, "maybe_small_all_reduce", lambda r, x: None)
    comm = object.__new__(tpu_communicator.TpuDeviceCommunicator)
    comm.ranks = list(RANKS)
    x = torch.ones(16, HIDDEN, dtype=torch.bfloat16)
    assert comm.all_reduce(x) is x and len(calls) == 1


def test_communicator_uses_small_all_reduce(monkeypatch):
    from vllm_torchtpu.distributed import tpu_communicator

    sentinel = torch.zeros(1)
    monkeypatch.setattr(
        tpu_communicator, "maybe_small_all_reduce", lambda r, x: sentinel
    )
    comm = object.__new__(tpu_communicator.TpuDeviceCommunicator)
    comm.ranks = list(RANKS)
    assert comm.all_reduce(torch.ones(16, HIDDEN, dtype=torch.bfloat16)) is sentinel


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
    monkeypatch.setattr(sar.envs, "TPU_HYPERCUBE_ALL_REDUCE_MAX_BYTES", 0)
    assert sar.prebuild_small_all_reduce(torch.device("cpu"), (HIDDEN,)) is False
    assert sar._ARMED is None and sar._REFUSED is None


def _set_world(monkeypatch, tp_ranks=RANKS, ep_ranks=RANKS, world_size=8):
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh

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


def test_world_reason_accepts_tp_equal_ep_equal_world(monkeypatch):
    _set_world(monkeypatch)
    assert sar._unsupported_world_reason() is None


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        pytest.param(dict(tp_ranks=(0,), ep_ranks=(0,)), "one device", id="tp1"),
        pytest.param(dict(ep_ranks=None), "expert parallelism is off", id="no_ep"),
        pytest.param(dict(ep_ranks=(0, 1, 2, 3)), "not the EP ranks", id="tp_ne_ep"),
        pytest.param(dict(world_size=16), "whole torch.distributed", id="not_world"),
    ],
)
def test_world_reason_refuses(monkeypatch, kwargs, reason):
    _set_world(monkeypatch, **kwargs)
    got = sar._unsupported_world_reason()
    assert got is not None and reason in got


def test_selftest_rows_cover_every_path(monkeypatch):
    from vllm_torchtpu.kernels.collectives import small_all_reduce as kernel

    monkeypatch.setattr(kernel, "tile_rows", lambda: 16)
    # 64 rows of 4096 for the kernel, up to 1024 for the hypercube kernel.
    rows = sar.selftest_rows(64 * HIDDEN * 2, HIDDEN, 1024 * HIDDEN * 2)
    assert {16, 8, 64, 65, 80, 1024, 1025} <= set(rows)
    assert sar.selftest_rows(64 * HIDDEN * 2, HIDDEN) == [8, 16, 64, 65]


def _hc_world(monkeypatch, chip="7x", topology=(4, 2)):
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.distributed import chip_topology

    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(chip_version=pltpu.ChipVersion(chip)),
    )
    monkeypatch.setattr(
        chip_topology,
        "get_chip_topology",
        lambda: None
        if topology is None
        else SimpleNamespace(num_chips=topology[0], cores_per_chip=topology[1]),
    )


def _mesh(ids):
    return SimpleNamespace(
        devices=np.asarray([SimpleNamespace(id=i) for i in ids], dtype=object)
    )


def test_hypercube_reason_accepts_tpu7x_host(monkeypatch):
    _hc_world(monkeypatch)
    assert sar._hypercube_reason(_mesh(range(8))) is None


@pytest.mark.parametrize(
    "kwargs, ids, reason",
    [
        pytest.param(dict(chip="v6e"), range(8), "not a tpu7x", id="chip"),
        pytest.param(dict(topology=(8, 1)), range(8), "4 chips", id="topology"),
        pytest.param(dict(topology=None), range(8), "4 chips", id="no_topology"),
        pytest.param({}, (0, 1, 6, 7, 2, 3, 4, 5), "ascending", id="order"),
    ],
)
def test_hypercube_reason_refuses(monkeypatch, kwargs, ids, reason):
    _hc_world(monkeypatch, **kwargs)
    got = sar._hypercube_reason(_mesh(ids))
    assert got is not None and reason in got
