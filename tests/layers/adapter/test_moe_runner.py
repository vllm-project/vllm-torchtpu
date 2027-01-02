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

import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.runner import moe_runner as moe_runner_mod
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)
from vllm_torchtpu.layers.adapter import moe_routing, moe_routing_counts, moe_tp_decode
from vllm_torchtpu.layers.adapter.custom_ops import moe_runner as tpu_moe_runner
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.fused_moe_ep import FUSED_MOE_EP_OP_ATTR
from vllm_torchtpu.layers.adapter.routing_moe import ROUTING_MOE_OP_ATTR


class _QuantMethod:
    """Stands in for a TPU MoE method whose inherited hook reads unset state.

    VllmCompressedTensorsW4A16MoEMethod inherits an upstream
    get_fused_moe_quant_config that reads self.wna16_backend, which only the
    upstream __init__ it skips sets.
    """

    moe_quant_config = None

    def __init__(self, *, is_monolithic):
        self.is_monolithic = is_monolithic
        self.hook_calls = 0

    def get_fused_moe_quant_config(self, layer):
        self.hook_calls += 1
        if self.is_monolithic:
            raise AttributeError("'_QuantMethod' has no attribute 'wna16_backend'")
        return "built-config"


class _RoutedExperts:
    # The real upstream method, so the test fails if upstream stops routing
    # quant-config init through the quant method's hook.
    _ensure_moe_quant_config_init = RoutedExperts._ensure_moe_quant_config_init

    def __init__(self, quant_method):
        self.quant_method = quant_method


def _runner(quant_method):
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = _RoutedExperts(quant_method)
    runner._take_over_moe_quant_config_init()
    return runner


def test_upstream_constructs_the_tpu_runner():
    """Every layer built as MoERunner(...) gets VllmMoERunner."""
    assert isinstance(MoERunner.__new__(MoERunner), VllmMoERunner)


def test_upstream_hook_crashes_without_the_runner():
    """Pins the failure the takeover exists to prevent."""
    experts = _RoutedExperts(_QuantMethod(is_monolithic=True))
    with pytest.raises(AttributeError, match="wna16_backend"):
        experts._ensure_moe_quant_config_init()


def test_monolithic_method_hook_is_never_called():
    quant_method = _QuantMethod(is_monolithic=True)
    runner = _runner(quant_method)

    runner.routed_experts._ensure_moe_quant_config_init()

    assert quant_method.hook_calls == 0
    assert quant_method.moe_quant_config is None


def test_non_monolithic_method_still_builds_its_config():
    quant_method = _QuantMethod(is_monolithic=False)
    runner = _runner(quant_method)

    runner.routed_experts._ensure_moe_quant_config_init()

    assert quant_method.hook_calls == 1
    assert quant_method.moe_quant_config == "built-config"


def test_follows_a_replaced_quant_method():
    """Upstream can swap the quant method after construction."""
    runner = _runner(_QuantMethod(is_monolithic=False))
    replacement = _QuantMethod(is_monolithic=True)
    runner.routed_experts.quant_method = replacement

    runner.routed_experts._ensure_moe_quant_config_init()

    assert replacement.hook_calls == 0


def test_direct_forward_entry():
    """Upstream picks the direct entry only when is_tpu(), False under OOT."""
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)

    runner._shared_experts = None
    assert runner._select_forward() is moe_runner_mod._moe_forward

    runner._shared_experts = SimpleNamespace()
    assert runner._select_forward() is moe_runner_mod._moe_forward_shared


@pytest.mark.parametrize(
    ("kernel_flag", "op_attr"),
    [
        ("USE_MOE_FUSED_EP_KERNEL", FUSED_MOE_EP_OP_ATTR),
        ("TPU_USE_ROUTING_MOE", ROUTING_MOE_OP_ATTR),
    ],
)
@pytest.mark.parametrize(
    ("flag_on", "armed", "expected"),
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
# None: no MoE exchange module; False / True: the exchange's owner combine is
# off / armed on the layer.
@pytest.mark.parametrize("owner_combine", [None, False, True])
def test_fused_output_is_reduced_under_torch_compile(
    monkeypatch, kernel_flag, op_attr, flag_on, armed, expected, owner_combine
):
    """The MoE forward is traced by dynamo with fullgraph=True, as vLLM
    compiles it. Read through super(), the upstream answer compiles to a
    truthy value and skips the routed output's TP all-reduce; eager tests,
    and a non-fullgraph compile that falls back to eager, cannot see that.
    A layer whose owner combine a model directory's MoE exchange armed
    returns the final sum, whatever the fused kernels say.
    """
    quant_method = SimpleNamespace(moe_kernel=None)
    if armed:
        setattr(quant_method, op_attr, "op")
    exchange = None
    if owner_combine is not None:
        exchange = types.ModuleType("_owner_combine_exchange_stub")
        exchange.owner_combine_armed = lambda routed_experts: (
            routed_experts.owner_combine
        )
    monkeypatch.setattr(tpu_moe_runner, "_moe_exchange", exchange)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(
        quant_method=quant_method, owner_combine=bool(owner_combine)
    )
    runner.moe_config = SimpleNamespace(skip_final_all_reduce=False)
    expected = expected or owner_combine is True

    def reduce_unless_reduced(x):
        return x if runner._fused_output_is_reduced else x * 2

    x = torch.ones(2)
    with patch.object(envs, kernel_flag, flag_on):
        torch._dynamo.reset()
        compiled = torch.compile(reduce_unless_reduced, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), x if expected else x * 2)


@pytest.mark.parametrize("eligible", [True, False], ids=["v3_armed", "v3_refused"])
def test_a_v3_armed_layer_reads_as_reduced_under_torch_compile(monkeypatch, eligible):
    """Fused EP v3 returns this rank's rows combined over every expert and TP
    rank (below its gate, through the EP combine), so an armed layer must read
    as reduced; a layer v3 refused keeps upstream's answer and its all-reduce.
    Traced as the fullgraph forward is."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep_v3

    monkeypatch.setattr(fused_moe_ep_v3, "_OP", object())
    quant_method = SimpleNamespace(moe_kernel=None, _tpu_fused_ep_eligible=eligible)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(quant_method=quant_method)
    runner.moe_config = SimpleNamespace(skip_final_all_reduce=False)

    def reduce_unless_reduced(x):
        return x if runner._fused_output_is_reduced else x * 2

    x = torch.ones(2)
    with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", True):
        torch._dynamo.reset()
        compiled = torch.compile(reduce_unless_reduced, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), x if eligible else x * 2)


@pytest.mark.parametrize(
    ("armed_attr", "expected"),
    [
        (None, True),
        (FUSED_MOE_EP_OP_ATTR, False),
        (adaptive_moe.FUSED_MOE_EP_OP_ATTR, False),
        (moe_tp_decode._OP_ATTR, False),
        # Fused EP v3 picks the experts of the steps at or above its gate.
        ("_tpu_fused_ep_eligible", False),
        # The few-token kernel's scores entry routes inside its op.
        ("_moe_lowtok_scores_op", False),
        # Routing MoE takes the shared router's top-k.
        (ROUTING_MOE_OP_ATTR, True),
    ],
)
def test_picks_experts_in_route_unless_a_fused_kernel_is_armed(
    monkeypatch, armed_attr, expected
):
    from vllm_torchtpu.layers.adapter import fused_moe_ep_v3

    # The v3 op exists in the process; a layer is armed only if marked.
    monkeypatch.setattr(fused_moe_ep_v3, "_OP", object())
    quant_method = SimpleNamespace()
    if armed_attr is not None:
        setattr(quant_method, armed_attr, "op")
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(quant_method=quant_method)

    assert runner.picks_experts_in_route is expected


def test_routing_simulation_keeps_real_logits_for_tpu_methods(monkeypatch):
    """The TPU MoE methods simulate routing from the real router logits, so
    vLLM's simulator must not replace (or reject) them first."""
    router = RoutingSimulatorRouter.__new__(RoutingSimulatorRouter)

    def base_init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.router = router
        self.routed_experts = SimpleNamespace(
            _ensure_moe_quant_config_init=lambda: None
        )

    monkeypatch.setattr(MoERunner, "__init__", base_init)
    runner = VllmMoERunner()
    logits = torch.randn(3, 8)
    assert runner.router.prepare_monolithic_logits(logits) is logits


def _built_runner(monkeypatch):
    """A runner built through VllmMoERunner.__init__, monolithic quant method."""

    def base_init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.router = None
        self.routed_experts = _RoutedExperts(_QuantMethod(is_monolithic=True))
        self.layer_name = "model.layers.7.mlp.experts"
        self.moe_config = SimpleNamespace(pcp_size=1, skip_final_all_reduce=False)
        self._shared_experts = None

    monkeypatch.setattr(MoERunner, "__init__", base_init)
    return VllmMoERunner()


@pytest.fixture
def capture_runner(monkeypatch):
    """A runner built through VllmMoERunner.__init__, monolithic quant method."""
    return _built_runner(monkeypatch)


@pytest.mark.parametrize("named", [True, False])
def test_building_a_runner_binds_the_router_topk_module(monkeypatch, named):
    """A runner binds the router top-k module a model directory names
    (`SharedFeatures.moe_router_topk_module`) for `select_experts`; without
    one, `select_experts` scores every layer itself."""
    stub = types.ModuleType("_moe_router_topk_stub")
    stub.softmax_select = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    if named:
        turn_on(monkeypatch, moe_router_topk_module=stub.__name__)
    else:
        # An earlier runner's binding, which this one replaces.
        moe_routing._softmax_select = stub.softmax_select
    _built_runner(monkeypatch)
    assert moe_routing._softmax_select is (stub.softmax_select if named else None)


def test_binder_hooks_the_layer_route_reads(capture_runner):
    """vLLM's binder reaches the layer `moe_routing.route` reads.

    The quant method is monolithic with no `moe_kernel`, so a binder that
    missed the runner's `capture_fn` would raise instead.
    """
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        bind_routed_experts_capturer,
    )

    assert capture_runner.routed_experts.capture_fn is None
    calls = []
    capturer = SimpleNamespace(
        capture=lambda layer_id, ids: calls.append((layer_id, ids))
    )

    bind_routed_experts_capturer(capture_runner, capturer)
    ids = torch.zeros(3, 2, dtype=torch.int32)
    capture_runner.routed_experts.capture_fn(ids)

    assert len(calls) == 1
    assert calls[0][0] == 7 and calls[0][1] is ids


def test_routing_counts_are_declared_unset(capture_runner):
    """`route()` reads every layer's counts; a layer the runner builds counts
    nothing until `moe_routing_counts.setup` fills them."""
    layer = capture_runner.routed_experts
    assert moe_routing_counts.routing_counts(layer) is None
    assert getattr(layer, moe_routing_counts.DP_RANK_ATTR) is None
    # Returns before any tensor op.
    moe_routing_counts.count(layer, object())


# The arguments upstream `MoERunner._forward_impl` passes the quant-method
# call, by keyword.
_APPLY_KWARGS = dict(
    hidden_states="hidden",
    router_logits="logits",
    shared_experts_input="shared_input",
    input_ids="ids",
    shared_experts_overlapping=False,
    hidden_states_scale="scale",
)


@pytest.fixture
def upstream_paths(monkeypatch):
    """Upstream's quant-method call and combine, which record their calls."""
    calls = []

    def apply_quant_method(self, *args, **kwargs):
        calls.append(("upstream_apply", args, kwargs))
        return "upstream_apply"

    def maybe_combine(self, shared_output, hidden_states):
        calls.append(("upstream_combine", shared_output, hidden_states))
        return "upstream_combine"

    monkeypatch.setattr(MoERunner, "_apply_quant_method", apply_quant_method)
    monkeypatch.setattr(MoERunner, "_maybe_combine", maybe_combine)
    # The runner binds the exchange module process-wide; restored after.
    monkeypatch.setattr(tpu_moe_runner, "_moe_exchange", tpu_moe_runner._moe_exchange)
    return calls


def _exchange_stub(monkeypatch, *, armed):
    """A model directory's MoE exchange (`SharedFeatures.moe_exchange_module`)
    that records what the runner hands it and arms the owner combine of every
    layer when ``armed``."""
    stub = types.ModuleType("_moe_runner_exchange_stub")
    calls = []

    def apply_owner_combine(runner, *args, **kwargs):
        calls.append(("apply_owner_combine", runner, args, kwargs))
        return "owner_combine"

    stub.bind_runner = lambda runner: calls.append(("bind_runner", runner))
    stub.owner_combine_armed = lambda routed_experts: armed
    stub.apply_owner_combine = apply_owner_combine
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    turn_on(monkeypatch, moe_exchange_module=stub.__name__)
    return stub, calls


def test_without_an_exchange_the_runner_keeps_upstream_paths(
    monkeypatch, upstream_paths
):
    runner = _built_runner(monkeypatch)
    assert tpu_moe_runner._moe_exchange is None
    assert runner._owner_combine_armed() is False
    assert runner._apply_quant_method(**_APPLY_KWARGS) == "upstream_apply"
    assert runner._maybe_combine("shared", "routed") == "upstream_combine"
    assert upstream_paths == [
        ("upstream_apply", (), _APPLY_KWARGS),
        ("upstream_combine", "shared", "routed"),
    ]


def test_the_runner_binds_itself_to_the_exchange_when_built(
    monkeypatch, upstream_paths
):
    stub, calls = _exchange_stub(monkeypatch, armed=False)
    runner = _built_runner(monkeypatch)
    assert tpu_moe_runner._moe_exchange is stub
    assert calls == [("bind_runner", runner)]


def test_a_layer_the_exchange_did_not_arm_keeps_upstream_paths(
    monkeypatch, upstream_paths
):
    _, calls = _exchange_stub(monkeypatch, armed=False)
    runner = _built_runner(monkeypatch)
    assert runner._owner_combine_armed() is False
    assert runner._apply_quant_method(**_APPLY_KWARGS) == "upstream_apply"
    assert runner._maybe_combine("shared", "routed") == "upstream_combine"
    assert [call[0] for call in calls] == ["bind_runner"]
    assert [call[0] for call in upstream_paths] == [
        "upstream_apply",
        "upstream_combine",
    ]


@pytest.mark.parametrize("with_shared", [False, True])
def test_an_owner_combine_layer_runs_through_the_exchange(
    monkeypatch, upstream_paths, with_shared
):
    """The routed op returns the final sum, shared expert included: no TP
    all-reduce, no separate shared output, and the exchange runs the
    quant method's step."""
    _, calls = _exchange_stub(monkeypatch, armed=True)
    runner = _built_runner(monkeypatch)
    if with_shared:
        runner._shared_experts = object()
    assert runner._owner_combine_armed() is True
    assert runner._fused_output_is_reduced is True
    assert runner._apply_quant_method(**_APPLY_KWARGS) == "owner_combine"
    assert calls[-1] == ("apply_owner_combine", runner, (), _APPLY_KWARGS)
    combined = runner._maybe_combine("shared", "routed")
    assert combined == ((None, "routed") if with_shared else "routed")
    assert upstream_paths == []


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("by_keyword", [False, True])
def test_quant_method_arguments_pass_through_unchanged(
    monkeypatch, upstream_paths, armed, by_keyword
):
    """Upstream's quant-method call, or the exchange's owner combine, gets
    the arguments as the runner got them, by position or by keyword."""
    _, calls = _exchange_stub(monkeypatch, armed=armed)
    runner = _built_runner(monkeypatch)
    args, kwargs = (
        ((), _APPLY_KWARGS) if by_keyword else (tuple(_APPLY_KWARGS.values()), {})
    )
    runner._apply_quant_method(*args, **kwargs)
    if armed:
        assert calls[-1] == ("apply_owner_combine", runner, args, kwargs)
        assert upstream_paths == []
    else:
        assert upstream_paths == [("upstream_apply", args, kwargs)]


class _ExchangeLayer(torch.nn.Module):
    """A MoE layer whose quant method a model directory's exchange armed."""

    def __init__(self):
        super().__init__()
        self.quant_method = SimpleNamespace(_moe_exchange_forward=lambda *a: None)


def test_one_ep_exchange_owner_passes_the_exchange_alone():
    """The exchange alone, or another kernel alone on a layer the exchange did
    not arm: one owner each."""
    routing_only = torch.nn.Module()
    routing_only.quant_method = SimpleNamespace(**{ROUTING_MOE_OP_ATTR: object()})
    model = torch.nn.Sequential(_ExchangeLayer(), routing_only, torch.nn.Linear(1, 1))
    tpu_moe_runner.check_one_ep_exchange_owner(model, None)


@pytest.mark.parametrize(
    ("armed_attr", "switch"),
    [
        (ROUTING_MOE_OP_ATTR, "TPU_USE_ROUTING_MOE"),
        (FUSED_MOE_EP_OP_ATTR, "USE_MOE_FUSED_EP_KERNEL"),
        (adaptive_moe.FUSED_MOE_EP_OP_ATTR, "MOE_FUSED_EP_KERNEL_IMPL=adaptive"),
    ],
)
def test_one_ep_exchange_owner_refuses_a_second_owner(armed_attr, switch):
    """A layer the exchange armed that another kernel armed too is refused,
    whichever armed first."""
    layer = _ExchangeLayer()
    setattr(layer.quant_method, armed_attr, object())
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), layer)
    with pytest.raises(
        NotImplementedError, match=f"{switch} both own the EP exchange of 1"
    ):
        tpu_moe_runner.check_one_ep_exchange_owner(model)


def test_one_ep_exchange_owner_checks_a_shared_module_once(monkeypatch):
    """Every model's layers are checked, and a layer the target and draft
    models share is checked once."""
    asked = []
    monkeypatch.setattr(
        tpu_moe_runner,
        "_EP_EXCHANGE_KERNELS",
        (("SWITCH", lambda quant_method: asked.append(quant_method) or False),),
    )
    shared = _ExchangeLayer()
    target = torch.nn.Sequential(shared, _ExchangeLayer())
    draft = torch.nn.Sequential(shared, _ExchangeLayer())
    tpu_moe_runner.check_one_ep_exchange_owner(target, draft)
    assert asked == [
        shared.quant_method,
        target[1].quant_method,
        draft[1].quant_method,
    ]
