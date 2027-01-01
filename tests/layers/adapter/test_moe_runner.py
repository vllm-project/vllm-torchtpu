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
from unittest.mock import patch

import pytest
import torch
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
from vllm_torchtpu.layers.adapter import moe_routing_counts, moe_tp_decode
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
def test_fused_output_is_reduced_under_torch_compile(
    kernel_flag, op_attr, flag_on, armed, expected
):
    """The MoE forward is traced by dynamo with fullgraph=True, as vLLM
    compiles it. Read through super(), the upstream answer compiles to a
    truthy value and skips the routed output's TP all-reduce; eager tests,
    and a non-fullgraph compile that falls back to eager, cannot see that.
    """
    quant_method = SimpleNamespace(moe_kernel=None)
    if armed:
        setattr(quant_method, op_attr, "op")
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(quant_method=quant_method)
    runner.moe_config = SimpleNamespace(skip_final_all_reduce=False)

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


@pytest.fixture
def capture_runner(monkeypatch):
    """A runner built through VllmMoERunner.__init__, monolithic quant method."""

    def base_init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.router = None
        self.routed_experts = _RoutedExperts(_QuantMethod(is_monolithic=True))
        self.layer_name = "model.layers.7.mlp.experts"

    monkeypatch.setattr(MoERunner, "__init__", base_init)
    return VllmMoERunner()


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
