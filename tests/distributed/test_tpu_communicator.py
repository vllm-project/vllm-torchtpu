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

from unittest.mock import Mock

import pytest
import torch

from vllm_torchtpu.distributed import tpu_communicator as comm


@pytest.fixture
def communicator(monkeypatch):
    def init(instance, *args, **kwargs):
        instance.use_all2all = False

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "__init__", init)
    return comm.TpuDeviceCommunicator()


@pytest.mark.parametrize("use_all2all", [False, True])
def test_all2all_probe_manager(monkeypatch, use_all2all):
    cpu_group = object()

    def init(instance, *args, **kwargs):
        instance.use_all2all = use_all2all
        instance.cpu_group = cpu_group

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "__init__", init)
    manager = Mock()
    monkeypatch.setattr(comm, "TpuNullAll2AllManager", manager)
    result = comm.TpuDeviceCommunicator()
    if use_all2all:
        manager.assert_called_once_with(cpu_group)
        assert result.all2all_manager is manager.return_value
    else:
        manager.assert_not_called()


@pytest.mark.parametrize(
    "method,count", [("dispatch", 3), ("dispatch_router_logits", 2), ("combine", 1)]
)
@pytest.mark.parametrize("dp_size", [1, 2])
def test_dispatch_and_combine_use_dp_group(
    monkeypatch, communicator, method, count, dp_size
):
    group = Mock(world_size=dp_size)
    monkeypatch.setattr(comm, "get_dp_group", lambda: group)
    tensors = [torch.tensor([[i, i + 1]]) for i in range(count)]
    group.all_gather.side_effect = lambda x, dim: torch.cat([x, x + 10], dim=dim)
    group.reduce_scatter.return_value = torch.tensor([[11, 12]])
    result = getattr(communicator, method)(*tensors)
    if method == "combine":
        if dp_size == 1:
            assert result is tensors[0]
            group.reduce_scatter.assert_not_called()
        else:
            group.reduce_scatter.assert_called_once_with(tensors[0], dim=0)
            assert result is group.reduce_scatter.return_value
        group.all_gather.assert_not_called()
    elif dp_size == 1:
        assert len(result) == count
        assert all(actual is expected for actual, expected in zip(result, tensors))
        group.all_gather.assert_not_called()
    else:
        assert len(result) == count
        for actual, expected, invocation in zip(
            result, tensors, group.all_gather.call_args_list
        ):
            torch.testing.assert_close(actual, torch.cat([expected, expected + 10]))
            assert invocation.args[0] is expected
            assert invocation.kwargs == {"dim": 0}
        assert group.all_gather.call_count == count
        group.reduce_scatter.assert_not_called()


@pytest.mark.parametrize(
    "method,count", [("dispatch", 3), ("dispatch_router_logits", 2)]
)
def test_extra_tensors_rejected_before_collectives(
    monkeypatch, communicator, method, count
):
    get_group = Mock()
    monkeypatch.setattr(comm, "get_dp_group", get_group)
    with pytest.raises(NotImplementedError, match="extra_tensors"):
        getattr(communicator, method)(*[torch.ones(1)] * count, extra_tensors=[])
    get_group.assert_not_called()


def test_moe_group_with_sequence_parallel(monkeypatch):
    ep_group = Mock(world_size=8)
    dp_group = Mock(world_size=1)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(comm, "get_dp_group", lambda: dp_group)
    assert comm.moe_collective_group(is_sequence_parallel=True) is ep_group


def test_moe_group_without_sequence_parallel(monkeypatch):
    dp_group_1 = Mock(world_size=1)
    monkeypatch.setattr(comm, "get_dp_group", lambda: dp_group_1)
    assert comm.moe_collective_group(is_sequence_parallel=False) is None

    dp_group_4 = Mock(world_size=4)
    monkeypatch.setattr(comm, "get_dp_group", lambda: dp_group_4)
    assert comm.moe_collective_group(is_sequence_parallel=False) is dp_group_4


@pytest.mark.parametrize(
    "method,count", [("dispatch", 3), ("dispatch_router_logits", 2), ("combine", 1)]
)
def test_dispatch_and_combine_with_sequence_parallel(
    monkeypatch, communicator, method, count
):
    ep_group = Mock(world_size=8)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep_group)
    # The runner marks a step at or above the row threshold as sliced.
    monkeypatch.setattr(comm.sequence_parallel, "_ACTIVE", True)
    tensors = [torch.tensor([[i, i + 1]]) for i in range(count)]
    ep_group.all_gather.side_effect = lambda x, dim: torch.cat([x, x + 10], dim=dim)
    ep_group.reduce_scatter.return_value = torch.tensor([[11, 12]])

    result = getattr(communicator, method)(*tensors, is_sequence_parallel=True)
    if method == "combine":
        ep_group.reduce_scatter.assert_called_once_with(tensors[0], dim=0)
        assert result is ep_group.reduce_scatter.return_value
        ep_group.all_gather.assert_not_called()
    else:
        assert len(result) == count
        for actual, expected, invocation in zip(
            result, tensors, ep_group.all_gather.call_args_list
        ):
            torch.testing.assert_close(actual, torch.cat([expected, expected + 10]))
            assert invocation.args[0] is expected
            assert invocation.kwargs == {"dim": 0}
        assert ep_group.all_gather.call_count == count
        ep_group.reduce_scatter.assert_not_called()


@pytest.mark.parametrize(
    "method,count", [("dispatch", 3), ("dispatch_router_logits", 2), ("combine", 1)]
)
def test_dispatch_and_combine_with_replicated_sequence_parallel_rows(
    monkeypatch, communicator, method, count
):
    # A step below the row threshold: every rank holds every row, so dispatch
    # passes through and combine all-reduces over EP.
    ep_group = Mock(world_size=8)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(comm, "get_dp_group", lambda: Mock(world_size=1))
    monkeypatch.setattr(comm.sequence_parallel, "_ACTIVE", False)
    tensors = [torch.tensor([[i, i + 1]]) for i in range(count)]
    ep_group.all_reduce.return_value = torch.tensor([[11, 12]])

    result = getattr(communicator, method)(*tensors, is_sequence_parallel=True)
    if method == "combine":
        ep_group.all_reduce.assert_called_once_with(tensors[0])
        assert result is ep_group.all_reduce.return_value
    else:
        assert all(actual is expected for actual, expected in zip(result, tensors))
        ep_group.all_reduce.assert_not_called()
    ep_group.all_gather.assert_not_called()
    ep_group.reduce_scatter.assert_not_called()


@pytest.mark.parametrize(
    "method,count", [("dispatch", 3), ("dispatch_router_logits", 2), ("combine", 1)]
)
def test_replicated_sequence_parallel_rows_under_data_parallelism(
    monkeypatch, communicator, method, count
):
    # DP4 x TP2: a step below the row threshold holds only this engine's rows
    # (replicated over its TP pair). Dispatch must gather the other engines'
    # rows over DP, and combine must return this engine's rows summed over
    # every EP rank: DP reduce-scatter, then TP all-reduce. An EP all-reduce
    # would add other engines' rows into this engine's.
    ep_group = Mock(world_size=8)
    dp_group = Mock(world_size=4)
    tp_group = Mock(world_size=2)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(comm, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(comm, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(comm.sequence_parallel, "_ACTIVE", False)

    def dp_combine_or(x, fallback):
        # It arms only for a DP group that is the whole mesh (TP = 1).
        raise AssertionError("a replicated sequence-parallel step has TP > 1")

    monkeypatch.setattr(comm.small_all_reduce_op, "dp_combine_or", dp_combine_or)
    tensors = [torch.tensor([[i, i + 1]]) for i in range(count)]
    dp_group.all_gather.side_effect = lambda x, dim: torch.cat([x, x + 10], dim=dim)
    dp_group.reduce_scatter.return_value = torch.tensor([[11, 12]])
    tp_group.all_reduce.return_value = torch.tensor([[22, 24]])

    result = getattr(communicator, method)(*tensors, is_sequence_parallel=True)
    if method == "combine":
        dp_group.reduce_scatter.assert_called_once_with(tensors[0], dim=0)
        tp_group.all_reduce.assert_called_once_with(
            dp_group.reduce_scatter.return_value
        )
        assert result is tp_group.all_reduce.return_value
        dp_group.all_gather.assert_not_called()
    else:
        assert len(result) == count
        for actual, expected in zip(result, tensors):
            torch.testing.assert_close(actual, torch.cat([expected, expected + 10]))
        # Hidden rows and router logits of one dtype travel in one packed
        # gather under DP > 1 (lossless; see the packed-gather tests).
        packed = method == "dispatch_router_logits"
        assert dp_group.all_gather.call_count == (1 if packed else count)
        dp_group.reduce_scatter.assert_not_called()
        tp_group.all_reduce.assert_not_called()
    ep_group.all_reduce.assert_not_called()
    ep_group.all_gather.assert_not_called()
    ep_group.reduce_scatter.assert_not_called()


@pytest.mark.parametrize(
    "method,count", [("dispatch", 3), ("dispatch_router_logits", 2), ("combine", 1)]
)
def test_a_replicated_sequence_parallel_step_refuses_prefill_context_parallelism(
    monkeypatch, communicator, method, count
):
    # PCP2: each PCP rank holds its own tokens, which the replicated form's
    # DP gather and combine do not cover. Refused before any collective.
    groups = [Mock(world_size=8), Mock(world_size=4), Mock(world_size=2)]
    monkeypatch.setattr(comm, "get_ep_group", lambda: groups[0])
    monkeypatch.setattr(comm, "get_dp_group", lambda: groups[1])
    monkeypatch.setattr(comm, "get_tp_group", lambda: groups[2])
    monkeypatch.setattr(comm, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(comm.sequence_parallel, "_ACTIVE", False)
    tensors = [torch.tensor([[i, i + 1]]) for i in range(count)]

    with pytest.raises(NotImplementedError, match="prefill context parallelism"):
        getattr(communicator, method)(*tensors, is_sequence_parallel=True)
    for group in groups:
        group.all_gather.assert_not_called()
        group.all_reduce.assert_not_called()
        group.reduce_scatter.assert_not_called()


def test_all_reduce_goes_through_the_small_collective_bridge(monkeypatch, communicator):
    base = Mock(return_value=torch.tensor([7.0]))
    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_reduce", base)
    bridge = Mock(side_effect=lambda x, ranks, fallback: fallback(x))
    monkeypatch.setattr(comm.small_all_reduce_op, "all_reduce_or", bridge)
    communicator.ranks = [0, 1]
    x = torch.ones(2, 4)
    assert communicator.all_reduce(x) is base.return_value
    (block, ranks, _), _ = bridge.call_args
    assert block is x and ranks == [0, 1]
    base.assert_called_once_with(x)


def test_all_reduce_unarmed_is_the_base_all_reduce(monkeypatch, communicator):
    base = Mock(return_value=torch.tensor([7.0]))
    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_reduce", base)
    monkeypatch.setattr(comm.small_all_reduce_op, "_AR_OP", None)
    communicator.ranks = [0, 1]
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    assert communicator.all_reduce(x) is base.return_value
    base.assert_called_once_with(x)


def test_combine_goes_through_the_small_collective_bridge(monkeypatch, communicator):
    group = Mock(world_size=2)
    group.reduce_scatter.return_value = torch.tensor([[11.0, 12.0]])
    monkeypatch.setattr(comm, "get_dp_group", lambda: group)
    bridge = Mock(side_effect=lambda x, fallback: fallback(x))
    monkeypatch.setattr(comm.small_all_reduce_op, "dp_combine_or", bridge)
    x = torch.ones(2, 2)
    assert communicator.combine(x) is group.reduce_scatter.return_value
    assert bridge.call_args.args[0] is x
    group.reduce_scatter.assert_called_once_with(x, dim=0)


def _replicated_dp4(monkeypatch):
    ep_group = Mock(world_size=8)
    dp_group = Mock(world_size=4)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(comm, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(comm, "get_tp_group", lambda: Mock(world_size=2))
    monkeypatch.setattr(comm.sequence_parallel, "_ACTIVE", False)
    # Four engines: engine k holds its rows scaled by k + 1 (elementwise, so a
    # packed and an unpacked gather see the same per-engine values).
    dp_group.all_gather.side_effect = lambda x, dim: torch.cat(
        [x * (k + 1) for k in range(4)], dim=dim
    )
    return dp_group


@pytest.mark.parametrize("rows", [16, 28])
def test_packed_router_gather_is_one_all_gather_with_identical_values(
    monkeypatch, communicator, rows
):
    # DP4 x TP2 replicated step (B 64: 16 rows per engine x 4 MTP rows): the
    # hidden rows and router logits go in one DP all-gather, and the split
    # returns the tensors two gathers would (the reference, packing off).
    gen = torch.Generator().manual_seed(rows)
    hidden = torch.randn(rows * 4, 4096, generator=gen).to(torch.bfloat16)
    logits = torch.randn(rows * 4, 512, generator=gen).to(torch.bfloat16)

    with monkeypatch.context() as unpacked:
        unpacked.setattr(comm, "_packs_router_gather", lambda h, lg: False)
        dp_group = _replicated_dp4(monkeypatch)
        ref_h, ref_l = communicator.dispatch_router_logits(
            hidden, logits, is_sequence_parallel=True
        )
        assert dp_group.all_gather.call_count == 2

    dp_group = _replicated_dp4(monkeypatch)
    got_h, got_l = communicator.dispatch_router_logits(
        hidden, logits, is_sequence_parallel=True
    )
    assert dp_group.all_gather.call_count == 1
    (packed_in,), kwargs = dp_group.all_gather.call_args
    assert kwargs == {"dim": 0}
    assert packed_in.shape == (rows * 4, 4096 + 512)
    assert got_h.shape == ref_h.shape == (rows * 16, 4096)
    assert got_l.shape == ref_l.shape == (rows * 16, 512)
    assert got_h.dtype == got_l.dtype == torch.bfloat16
    assert torch.equal(got_h, ref_h)
    assert torch.equal(got_l, ref_l)


@pytest.mark.parametrize(
    "logits_dtype,dp_size,active",
    [(torch.float32, 4, False), (torch.bfloat16, 1, False), (torch.bfloat16, 4, True)],
)
def test_packed_router_gather_only_on_replicated_dp_same_dtype(
    monkeypatch, communicator, logits_dtype, dp_size, active
):
    # Mixed dtypes keep two gathers; a single engine and a sliced (SP-active)
    # step never take the packed path.
    dp_group = _replicated_dp4(monkeypatch)
    dp_group.world_size = dp_size
    ep_group = Mock(world_size=8)
    ep_group.all_gather.side_effect = lambda x, dim: torch.cat([x, x], dim=dim)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(comm.sequence_parallel, "_ACTIVE", active)
    hidden = torch.ones(8, 16, dtype=torch.bfloat16)
    logits = torch.ones(8, 4, dtype=logits_dtype)
    h, lg = communicator.dispatch_router_logits(
        hidden, logits, is_sequence_parallel=True
    )
    assert lg.dtype == logits_dtype and lg.shape[-1] == 4 and h.shape[-1] == 16
    if active:
        assert ep_group.all_gather.call_count == 2
    elif dp_size == 1:
        assert h is hidden and lg is logits
        dp_group.all_gather.assert_not_called()
    else:
        assert dp_group.all_gather.call_count == 2


class _FakeAllReduce:
    """Serves the group of ranks (0, 1), bf16 only."""

    def __init__(self, ranks=(0, 1)):
        self.ranks = ranks
        self.setups = []
        self.calls = []

    def setup(self, model, vllm_config, device):
        self.setups.append((model, vllm_config, device))
        return self.ranks

    def all_reduce(self, ranks, x):
        self.calls.append((tuple(ranks), tuple(x.shape)))
        if x.dtype != torch.bfloat16:
            return None
        return x + 1


class _Model(torch.nn.Module):
    """A top-level model that supplies its own all-reduce."""

    def __init__(self, impl):
        super().__init__()
        self.impl = impl

    def get_model_all_reduce(self):
        return self.impl


class _ModuleAllReduce(torch.nn.Module, _FakeAllReduce):
    """An implementation that is itself an `nn.Module` (a submodule)."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        _FakeAllReduce.__init__(self)


@pytest.fixture
def base_all_reduce(monkeypatch):
    calls = []

    def all_reduce(instance, x):
        calls.append(tuple(x.shape))
        return x * 2

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_reduce", all_reduce)
    monkeypatch.setattr(comm, "_model_all_reduce", None)
    return calls


def test_model_all_reduce_off_by_default(communicator, base_all_reduce):
    communicator.ranks = [0, 1]
    assert not comm.install_model_all_reduce(Mock(spec=[]), None, "cpu")
    # A module without the capability, and one that declares no implementation.
    plain = torch.nn.Linear(1, 1)
    assert not isinstance(plain, comm.SupportsModelAllReduce)
    assert not comm.install_model_all_reduce(plain, None, "cpu")
    declines = _Model(None)
    assert isinstance(declines, comm.SupportsModelAllReduce)
    assert not comm.install_model_all_reduce(declines, None, "cpu")
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    assert torch.equal(communicator.all_reduce(x), x * 2)
    assert base_all_reduce == [(8, 128)]


def test_model_all_reduce_dispatch(communicator, base_all_reduce):
    impl = _FakeAllReduce()
    model = _Model(impl)
    assert comm.install_model_all_reduce(model, "cfg", "dev")
    assert impl.setups == [(model, "cfg", "dev")]
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    communicator.ranks = [0, 1]
    assert torch.equal(communicator.all_reduce(x), x + 1)
    # The implementation declines: vLLM's all-reduce.
    assert torch.equal(communicator.all_reduce(x.float()), x.float() * 2)
    # Another group (e.g. PCP): never offered to the implementation.
    communicator.ranks = [0, 2]
    assert torch.equal(communicator.all_reduce(x), x * 2)
    assert impl.calls == [((0, 1), (8, 128))] * 2
    assert base_all_reduce == [(8, 128)] * 2


def test_model_all_reduce_module_implementation(communicator, base_all_reduce):
    """An implementation that is an `nn.Module` is found through the method."""
    impl = _ModuleAllReduce()
    assert comm.install_model_all_reduce(_Model(impl), None, "cpu")
    communicator.ranks = [0, 1]
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    assert torch.equal(communicator.all_reduce(x), x + 1)


def test_model_all_reduce_not_installed_when_setup_declines(
    communicator, base_all_reduce
):
    impl = _FakeAllReduce(ranks=None)
    assert not comm.install_model_all_reduce(_Model(impl), None, "cpu")
    communicator.ranks = [0, 1]
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    assert torch.equal(communicator.all_reduce(x), x * 2)
    assert impl.calls == []


def test_model_all_reduce_needs_every_rank(monkeypatch, base_all_reduce):
    """If another rank declines, this rank does not install either."""
    from vllm_torchtpu.distributed import hier_reduce_scatter as hrs

    monkeypatch.setattr(
        hrs, "_gather_reasons", lambda reason: [reason, "setup() declined"]
    )
    assert not comm.install_model_all_reduce(_Model(_FakeAllReduce()), None, "cpu")
    assert comm._model_all_reduce is None


def test_model_all_reduce_reinstall_clears_previous(base_all_reduce):
    assert comm.install_model_all_reduce(_Model(_FakeAllReduce()), None, "cpu")
    assert not comm.install_model_all_reduce(Mock(spec=[]), None, "cpu")
    assert comm._model_all_reduce is None


def test_model_all_reduce_cleared_on_destroy(communicator, base_all_reduce):
    assert comm.install_model_all_reduce(_Model(_FakeAllReduce()), None, "cpu")
    communicator.destroy()
    assert comm._model_all_reduce is None
    communicator.ranks = [0, 1]
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    assert torch.equal(communicator.all_reduce(x), x * 2)


def test_model_all_reduce_compiles_without_a_graph_break(communicator, base_all_reduce):
    impl = _FakeAllReduce()
    assert comm.install_model_all_reduce(_Model(impl), None, "cpu")
    communicator.ranks = [0, 1]
    fn = torch.compile(communicator.all_reduce, backend="eager", fullgraph=True)
    x = torch.ones(8, 128, dtype=torch.bfloat16)
    assert torch.equal(fn(x), x + 1)
    assert impl.calls == [((0, 1), (8, 128))]


def test_load_model_installs_through_the_runner(monkeypatch):
    import inspect

    from vllm_torchtpu.runner import tpu_runner

    runner_cls = tpu_runner.TPUModelRunner
    assert "self._install_model_all_reduce()" in inspect.getsource(
        runner_cls.load_model
    )
    seen = []
    monkeypatch.setattr(
        comm,
        "install_model_all_reduce",
        lambda model, vllm_config, device: seen.append((model, vllm_config, device)),
    )
    runner = object.__new__(runner_cls)
    runner.model, runner.vllm_config, runner.device = "model", "cfg", "dev"
    runner._install_model_all_reduce()
    assert seen == [("model", "cfg", "dev")]


def _other_rank(x):
    # What the second rank contributes: distinct values, same shape.
    return x * 3 + 1


@pytest.mark.parametrize("is_sequence_parallel", [False, True])
@pytest.mark.parametrize("world_size", [1, 2])
def test_packed_dispatch_matches_two_gathers(
    monkeypatch, communicator, world_size, is_sequence_parallel
):
    group = Mock(world_size=world_size)
    getter = "get_ep_group" if is_sequence_parallel else "get_dp_group"
    monkeypatch.setattr(comm, getter, lambda: group)
    group.all_gather.side_effect = lambda x, dim: torch.cat(
        [x, _other_rank(x)], dim=dim
    )
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(3, 16, generator=generator).to(torch.bfloat16)
    logits = torch.randn(3, 5, generator=generator).to(torch.bfloat16)

    monkeypatch.setenv("TPU_MOE_PACKED_DISPATCH", "0")
    expected = communicator.dispatch_router_logits(
        hidden, logits, is_sequence_parallel=is_sequence_parallel
    )
    unpacked_calls = group.all_gather.call_count
    group.all_gather.reset_mock()
    monkeypatch.setenv("TPU_MOE_PACKED_DISPATCH", "1")
    result = communicator.dispatch_router_logits(
        hidden, logits, is_sequence_parallel=is_sequence_parallel
    )

    assert group.all_gather.call_count == (0 if world_size == 1 else 1)
    assert unpacked_calls == (0 if world_size == 1 else 2)
    for actual, reference in zip(result, expected):
        assert actual.dtype == reference.dtype
        assert torch.equal(actual, reference)
        assert actual.is_contiguous()
    if world_size == 2:
        (packed,), kwargs = group.all_gather.call_args
        assert kwargs == {"dim": 0}
        assert packed.shape == (3, 21)


@pytest.mark.parametrize(
    "hidden_shape, logits_shape, logits_dtype, reason",
    [
        pytest.param(
            (2, 4),
            (2, 3),
            torch.float32,
            "hidden states are torch.bfloat16 and router logits torch.float32",
            id="mixed_dtypes",
        ),
        pytest.param(
            (2, 2, 4),
            (2, 2, 3),
            torch.bfloat16,
            "hidden states have 3 dims and router logits 3, not 2 each",
            id="3d",
        ),
    ],
)
def test_packed_dispatch_keeps_two_gathers(
    monkeypatch, communicator, hidden_shape, logits_shape, logits_dtype, reason
):
    group = Mock(world_size=2)
    monkeypatch.setattr(comm, "get_dp_group", lambda: group)
    group.all_gather.side_effect = lambda x, dim: torch.cat(
        [x, _other_rank(x)], dim=dim
    )
    monkeypatch.setenv("TPU_MOE_PACKED_DISPATCH", "1")
    logs = []
    monkeypatch.setattr(
        comm.logger, "info_once", lambda msg, *args: logs.append(msg % args)
    )
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(hidden_shape, generator=generator).to(torch.bfloat16)
    logits = torch.randn(logits_shape, generator=generator).to(logits_dtype)

    result = communicator.dispatch_router_logits(hidden, logits)

    assert group.all_gather.call_count == 2
    expected = [torch.cat([x, _other_rank(x)]) for x in (hidden, logits)]
    for actual, reference in zip(result, expected):
        assert actual.dtype == reference.dtype
        assert torch.equal(actual, reference)
    assert logs == [
        f"TPU_MOE_PACKED_DISPATCH: the MoE dispatch keeps two all-gathers: {reason}."
    ]


class _TwoRankGroup:
    """A two-rank group dynamo can trace: the all-gather appends the second
    rank's rows."""

    world_size = 2

    def __init__(self):
        self.calls = 0

    def all_gather(self, x, dim):
        self.calls += 1
        return torch.cat([x, _other_rank(x)], dim=dim)


@pytest.mark.parametrize(
    "logits_dtype, gathers",
    [
        pytest.param(torch.bfloat16, 1, id="packed"),
        pytest.param(torch.float32, 2, id="mixed_dtypes"),
    ],
)
def test_packed_dispatch_compiles_without_a_graph_break(
    monkeypatch, communicator, logits_dtype, gathers
):
    """The real flag read and fallback log, traced as vLLM compiles the
    dispatch."""
    group = _TwoRankGroup()
    monkeypatch.setattr(comm, "get_dp_group", lambda: group)
    monkeypatch.setenv("TPU_MOE_PACKED_DISPATCH", "1")
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(3, 16, generator=generator).to(torch.bfloat16)
    logits = torch.randn(3, 5, generator=generator).to(logits_dtype)

    torch._dynamo.reset()
    try:
        fn = torch.compile(
            communicator.dispatch_router_logits, backend="eager", fullgraph=True
        )
        result = fn(hidden, logits)
    finally:
        torch._dynamo.reset()

    assert group.calls == gathers
    expected = [torch.cat([x, _other_rank(x)]) for x in (hidden, logits)]
    for actual, reference in zip(result, expected):
        assert actual.dtype == reference.dtype
        assert torch.equal(actual, reference)
