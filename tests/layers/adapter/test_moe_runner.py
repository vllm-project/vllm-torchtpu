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
from vllm_torchtpu.layers.adapter import moe_tp_decode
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


@pytest.mark.parametrize(
    ("armed_attr", "expected"),
    [
        (None, True),
        (FUSED_MOE_EP_OP_ATTR, False),
        (adaptive_moe.FUSED_MOE_EP_OP_ATTR, False),
        (moe_tp_decode._OP_ATTR, False),
        # Routing MoE takes the shared router's top-k.
        (ROUTING_MOE_OP_ATTR, True),
    ],
)
def test_picks_experts_in_route_unless_a_fused_kernel_is_armed(armed_attr, expected):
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


def _tail_runner(*, router_flipped=True, gate_shape=(1, 64), gate_flipped=False):
    """What VllmMoERunner._tail_refusal reads: a router and a shared expert
    gate as the TPU linear methods store them (the router flipped [H, E];
    the gate unquantized [1, H] by vLLM's own method, or flipped [H, 1])."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    def linear(shape, flipped):
        lin = SimpleNamespace(
            weight=torch.zeros(shape, dtype=torch.bfloat16), bias=None
        )
        setattr(lin, WEIGHT_FLIPPED_ATTR, flipped)
        return lin

    return SimpleNamespace(
        _shared_expert_armed=True,
        _shared_experts=SimpleNamespace(
            _layer=SimpleNamespace(expert_gate=linear(gate_shape, gate_flipped))
        ),
        gate=linear((64, 16), router_flipped),
        moe_config=SimpleNamespace(hidden_dim=64),
        routed_experts=SimpleNamespace(global_num_experts=16),
    )


@pytest.mark.parametrize(
    "kwargs, refused",
    [
        ({}, False),
        ({"gate_shape": (64, 1), "gate_flipped": True}, False),
        ({"gate_shape": (64, 1)}, True),  # unflipped but stored K-major: no
        ({"router_flipped": False}, True),
    ],
    ids=["gate_vllm_layout", "gate_k_major", "gate_wrong_layout", "router_n_major"],
)
def test_post_attention_tail_takes_either_shared_gate_layout(kwargs, refused):
    reason = VllmMoERunner._tail_refusal(_tail_runner(**kwargs))
    assert (reason is not None) is refused, reason


def test_arm_post_attention_tails_hands_each_layer_the_next_norm(monkeypatch):
    """Each MoE layer is armed with its post-attention norm's epsilon and the
    next layer's input norm's (the final norm's after the last layer), none
    after a layer that scales its MoE output or before a norm that is not a
    Gemma RMS norm."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

    from vllm_torchtpu.layers.adapter.custom_ops import moe_runner

    calls = []
    monkeypatch.setattr(
        VllmMoERunner,
        "arm_post_attention_tail",
        lambda self, eps, next_eps=None: calls.append((eps, next_eps)),
    )

    def norm(cls, eps):
        # Only the type and the epsilon are read: no CustomOp set-up.
        n = cls.__new__(cls)
        torch.nn.Module.__init__(n)
        n.variance_epsilon = eps
        return n

    def layer(eps, layer_scale=False):
        m = torch.nn.Module()
        m.input_layernorm = norm(GemmaRMSNorm, eps + 1e-5)
        m.post_attention_layernorm = norm(GemmaRMSNorm, eps)
        m.mlp = torch.nn.Module()
        runner = VllmMoERunner.__new__(VllmMoERunner)
        torch.nn.Module.__init__(runner)
        m.mlp.experts = runner
        m.layer_scale = layer_scale
        return m

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(
        [layer(1e-6), layer(2e-6, layer_scale=True), layer(3e-6)]
    )
    model.norm = norm(GemmaRMSNorm, 7e-6)
    assert moe_runner.arm_post_attention_tails(model) == 3
    assert calls == [(1e-6, 2e-6 + 1e-5), (2e-6, None), (3e-6, 7e-6)]
    calls.clear()
    model.norm = norm(RMSNorm, 7e-6)
    moe_runner.arm_post_attention_tails(model)
    assert calls[-1] == (3e-6, None)
