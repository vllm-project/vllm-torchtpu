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

The kernel itself is tested on devices in
tests/kernels/collectives/small_all_reduce_test.py.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import small_all_reduce as sar
from vllm_torchtpu.distributed import tpu_communicator as comm

RANKS = (0, 1, 2, 3)


class _Op:
    def __init__(self):
        self.calls = []

    def __call__(self, x, rank):
        self.calls.append((tuple(x.shape), rank))
        return x + 1


@pytest.fixture
def armed(monkeypatch):
    op = _Op()
    rank = torch.zeros(1, 1, dtype=torch.int32)
    monkeypatch.setattr(sar, "_ARMED", sar._Armed(op=op, ranks=RANKS, rank=rank))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    return op


def test_not_armed_declines(monkeypatch):
    monkeypatch.setattr(sar, "_ARMED", None)
    x = torch.zeros(16, 2048, dtype=torch.bfloat16)
    assert sar.small_all_reduce_or_none(RANKS, x) is None


def test_armed_and_eligible_uses_op(armed):
    x = torch.zeros(16, 2048, dtype=torch.bfloat16)
    out = sar.small_all_reduce_or_none(list(RANKS), x)
    assert torch.equal(out, x + 1)
    assert armed.calls == [((16, 2048), sar._ARMED.rank)]


@pytest.mark.parametrize(
    "ranks, x",
    [
        ((0, 2), torch.zeros(16, 2048, dtype=torch.bfloat16)),  # another group
        (RANKS, torch.zeros(16, 2048, dtype=torch.float32)),
        (RANKS, torch.zeros(2, 16, 2048, dtype=torch.bfloat16)),
        (RANKS, torch.zeros(16, 2000, dtype=torch.bfloat16)),
    ],
)
def test_ineligible_declines(armed, ranks, x):
    assert sar.small_all_reduce_or_none(ranks, x) is None
    assert armed.calls == []


def test_eager_declines(armed, monkeypatch):
    # Outside a compiled graph the op would export a program per call.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    x = torch.zeros(16, 2048, dtype=torch.bfloat16)
    assert sar.small_all_reduce_or_none(RANKS, x) is None


def test_disabled_does_not_arm(monkeypatch):
    monkeypatch.setattr(sar, "_ARMED", None)
    monkeypatch.setattr(sar, "_REFUSED", None)
    monkeypatch.setattr(sar.envs, "TPU_SMALL_ALL_REDUCE", False)
    assert not sar.prebuild_small_all_reduce(torch.device("cpu"))
    assert sar._ARMED is None


def _groups(monkeypatch, tp, ep, world):
    import torch.distributed as dist
    from jax.experimental.pallas import tpu as pltpu
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh

    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=list(tp), world_size=len(tp)),
    )
    monkeypatch.setattr(
        ep_mesh,
        "get_ep_group",
        lambda: None if ep is None else SimpleNamespace(ranks=list(ep)),
    )
    monkeypatch.setattr(dist, "get_world_size", lambda: world)
    monkeypatch.setattr(sar, "_chip_version", lambda: pltpu.ChipVersion.TPU_7X)


@pytest.mark.parametrize(
    "tp, ep, world, refused",
    [
        (RANKS, RANKS, 4, None),
        ((0,), None, 1, "tensor parallelism is off"),
        (RANKS, None, 4, "no expert-parallel group"),
        (RANKS, (0, 1, 2, 3, 4, 5, 6, 7), 8, "are not the EP ranks"),
        (RANKS, RANKS, 8, "whole torch.distributed world"),
        ((0, 1, 2), (0, 1, 2), 3, "power-of-two"),
    ],
)
def test_world_reason(monkeypatch, tp, ep, world, refused):
    _groups(monkeypatch, tp, ep, world)
    reason = sar._unsupported_world_reason()
    if refused is None:
        assert reason is None
    else:
        assert refused in reason


def test_refuses_other_chips(monkeypatch):
    _groups(monkeypatch, RANKS, RANKS, 4)
    monkeypatch.setattr(sar, "_chip_version", lambda: "TPU_6E")
    assert "tpu7x" in sar._unsupported_world_reason()


def test_destroy_forgets_the_op(monkeypatch, armed):
    def init(instance, *args, **kwargs):
        instance.use_all2all = False

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "__init__", init)
    monkeypatch.setattr(comm.DeviceCommunicatorBase, "destroy", lambda s: None)
    comm.TpuDeviceCommunicator().destroy()
    assert sar._ARMED is None and sar._REFUSED is None


def test_communicator_order(monkeypatch, armed):
    """A model's own all-reduce first, then the small kernel, then vLLM's."""

    def init(instance, *args, **kwargs):
        instance.use_all2all = False

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "__init__", init)
    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_reduce", lambda s, x: x * 2)
    monkeypatch.setattr(comm, "_model_all_reduce", None)
    communicator = comm.TpuDeviceCommunicator()
    communicator.ranks = list(RANKS)
    x = torch.ones(16, 2048, dtype=torch.bfloat16)
    assert torch.equal(communicator.all_reduce(x), x + 1)
    assert torch.equal(communicator.all_reduce(x.float()), x.float() * 2)
    own = SimpleNamespace(all_reduce=lambda ranks, t: t - 1)
    monkeypatch.setattr(comm, "_model_all_reduce", comm._Installed(own, RANKS))
    assert torch.equal(communicator.all_reduce(x), x - 1)
    assert len(armed.calls) == 1
