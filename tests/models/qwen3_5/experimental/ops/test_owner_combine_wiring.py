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
"""One owner-combine decision per layer, shared by the MoE runner (which
skips the TP all-reduce of a layer whose op already summed over TP) and the
ragged all-to-all op."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

from vllm_torchtpu.layers.adapter.custom_ops import moe_runner
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    ragged_a2a_adapter as ragged_a2a,
)


def _runner(monkeypatch, **config):
    """A runner built through its own ``__init__`` over a stand-in base; the
    runner and its routed experts share one config, as upstream's do."""
    fields = dict(
        is_sequence_parallel=False,
        pcp_size=1,
        skip_final_all_reduce=False,
        experts_per_token=2,
    ) | config.pop("moe_config", {})
    scaling = config.pop("scaling", 1.0)
    transform = config.pop("transform", None)
    router = config.pop("router", None)

    def base_init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.moe_config = SimpleNamespace(**fields)
        self.router = object() if router is None else router
        self.routed_output_transform = transform
        self.routed_scaling_factor = scaling
        self.routed_experts = SimpleNamespace(
            _ensure_moe_quant_config_init=lambda: None,
            quant_method=SimpleNamespace(is_monolithic=True),
            moe_config=self.moe_config,
            w13_weight=torch.empty(2, 1, 1),
        )

    monkeypatch.setattr(MoERunner, "__init__", base_init)
    # The runner binds the exchange module process-wide; restored after.
    monkeypatch.setattr(moe_runner, "_moe_exchange", moe_runner._moe_exchange)
    return VllmMoERunner()


@pytest.fixture
def ragged_owner_line(monkeypatch):
    turn_on(monkeypatch, moe_exchange_module=exchange.__name__)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")


@pytest.mark.parametrize(
    "kwargs,armed",
    [
        ({}, True),
        ({"scaling": 2.0}, False),
        ({"transform": torch.nn.Identity()}, False),
        ({"moe_config": {"pcp_size": 2}}, False),
        ({"moe_config": {"is_sequence_parallel": True}}, False),
        ({"moe_config": {"skip_final_all_reduce": True}}, False),
        ({"router": object.__new__(ZeroExpertRouter)}, False),
    ],
)
def test_runner_and_op_agree_for_every_layer(
    monkeypatch, ragged_owner_line, kwargs, armed
):
    runner = _runner(monkeypatch, **kwargs)
    layer = runner.routed_experts
    # Before weight load nothing is armed.
    assert runner._owner_combine_armed() is False
    # The quant method decides once, at weight load, when it builds the op.
    built = []
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: built.append(kw))
    ragged_a2a.prebuild_ragged_a2a_moe(layer, SimpleNamespace(), activation="silu")
    assert getattr(layer, decode_switches.OWNER_COMBINE_ATTR) is armed
    assert runner._owner_combine_armed() is armed
    if armed:
        assert runner._fused_output_is_reduced is True
    # The op the layer calls is built with the runner's answer, and with the
    # shared-expert variant only where the runner passes the shared output.
    assert [(dict(kw["exchange"])["owner_combine"], kw["shared"]) for kw in built] == (
        [(True, False), (True, True)] if armed else [(False, False)]
    )


def test_the_decision_reads_the_config_at_weight_load(monkeypatch, ragged_owner_line):
    """A model patch that asks for skip_final_all_reduce after the runner is
    built (the Qwen3.5 attention/MoE overlap) reduces the output itself, so
    the owner combine stands down for that layer."""
    runner = _runner(monkeypatch)
    runner.moe_config.skip_final_all_reduce = True
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: None)
    ragged_a2a.prebuild_ragged_a2a_moe(
        runner.routed_experts, SimpleNamespace(), activation="silu"
    )
    assert runner._owner_combine_armed() is False


def test_a_layer_without_the_exchange_is_never_armed(monkeypatch):
    monkeypatch.delenv("TPU_MOE_RAGGED_A2A", raising=False)
    runner = _runner(monkeypatch)
    switches = decode_switches.get(None)
    assert decode_switches.arm_owner_combine(runner.routed_experts, switches) is False
    assert runner._owner_combine_armed() is False


def test_a_layer_is_not_armed_with_the_owner_combine_path_off(
    monkeypatch, ragged_owner_line
):
    """The off list comes from the config vLLM sets while it loads weights."""
    section = {"off": ["a2a_owner_combine"]}
    cfg = SimpleNamespace(additional_config={decode_switches.SECTION: section})
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: None)
    runner = _runner(monkeypatch)
    ragged_a2a.prebuild_ragged_a2a_moe(
        runner.routed_experts, SimpleNamespace(), activation="silu"
    )
    assert runner._owner_combine_armed() is False


def test_the_op_refuses_a_shared_output_the_layer_does_not_sum(monkeypatch):
    with pytest.raises(ValueError, match="shared_output needs the owner combine"):
        ragged_a2a.ragged_a2a_fused_moe_gmm(
            torch.zeros(4, 8),
            torch.zeros(2, 8, 8),
            torch.zeros(2, 4, 8),
            torch.zeros(2, 1, 8),
            torch.zeros(2, 1, 8),
            torch.zeros(4, 2),
            torch.zeros(4, 2, dtype=torch.int32),
            torch.zeros((), dtype=torch.int32),
            topk=2,
            activation="silu",
            exchange=(("owner_combine", False),),
            shared_output=torch.zeros(4, 8),
            owner_combine=False,
        )


class _SharedExperts:
    """Stands in for upstream SharedExperts: 3 * x, run when called."""

    def __init__(self):
        self.calls = 0
        self._output = None

    def maybe_forward_async(self, shared_experts_input):
        return False

    def __call__(self, shared_experts_input, order):
        self.calls += 1
        self._output = shared_experts_input * 3.0

    @property
    def output(self):
        output, self._output = self._output, None
        return output


class _RoutedExperts:
    """Routed experts whose op returns 2 * x plus the shared partial the
    runner hands it (the owner combine's final sum)."""

    def __init__(self, owner_combine):
        self.quant_method = SimpleNamespace(
            is_monolithic=True, supports_internal_mk=True
        )
        self.seen = []
        self.fail = False
        setattr(self, decode_switches.OWNER_COMBINE_ATTR, owner_combine)
        setattr(self, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR, None)

    def _ensure_moe_quant_config_init(self):
        pass

    def forward_monolithic(self, *, x, router_logits, input_ids=None, x_scale=None):
        shared = getattr(self, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR)
        self.seen.append(shared)
        if self.fail:
            raise RuntimeError("expert op failed")
        return x * 2.0 if shared is None else x * 2.0 + shared


def _forward_runner(monkeypatch, owner_combine):
    """A runner with shared experts whose forward-path methods are the real
    upstream ones plus VllmMoERunner's overrides, bound to the exchange."""
    monkeypatch.setattr(moe_runner, "_moe_exchange", exchange)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = SimpleNamespace(
        pcp_size=1, dp_size=1, is_sequence_parallel=False
    )
    runner.router = SimpleNamespace(prepare_monolithic_logits=lambda logits: logits)
    runner.routed_experts = _RoutedExperts(owner_combine)
    runner._shared_experts = _SharedExperts()
    runner.gate = None
    runner._sequence_parallel_context = contextlib.nullcontext
    return runner


def test_owner_combine_adds_the_shared_expert_once(monkeypatch):
    """The shared expert runs first and its output reaches the routed op on
    the layer; the runner returns no separate shared output, so the routed
    op's sum is the layer's output with the shared expert in it once."""
    runner = _forward_runner(monkeypatch, owner_combine=True)
    x = torch.arange(6.0).reshape(2, 3)
    shared, fused = runner._forward_impl(x, torch.zeros(2, 4), x)
    assert shared is None
    torch.testing.assert_close(fused, x * 5.0)
    routed = runner.routed_experts
    (seen,) = routed.seen
    torch.testing.assert_close(seen, x * 3.0)
    assert runner._shared_experts.calls == 1
    assert getattr(routed, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR) is None


def test_owner_combine_clears_the_shared_output_when_the_op_raises(monkeypatch):
    runner = _forward_runner(monkeypatch, owner_combine=True)
    runner.routed_experts.fail = True
    x = torch.ones(2, 3)
    with pytest.raises(RuntimeError, match="expert op failed"):
        runner._forward_impl(x, torch.zeros(2, 4), x)
    assert getattr(runner.routed_experts, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR) is None


def test_without_owner_combine_the_shared_output_stays_separate(monkeypatch):
    runner = _forward_runner(monkeypatch, owner_combine=False)
    x = torch.arange(6.0).reshape(2, 3)
    shared, fused = runner._forward_impl(x, torch.zeros(2, 4), x)
    torch.testing.assert_close(shared, x * 3.0)
    torch.testing.assert_close(fused, x * 2.0)
    assert runner.routed_experts.seen == [None]


@pytest.mark.parametrize("with_shared", [True, False])
def test_owner_combine_forward_traces_as_one_graph(monkeypatch, with_shared):
    """vLLM compiles the MoE forward with fullgraph=True. The owner-combine
    forward (the shared partial set on the layer for the routed op and
    cleared after it, the combine) and the reduced-output answer that skips
    the TP all-reduce trace without a graph break, with and without shared
    experts, and give the eager sums."""
    runner = _forward_runner(monkeypatch, owner_combine=True)
    if not with_shared:
        runner._shared_experts = None

    def forward(x, logits):
        out = runner._forward_impl(x, logits, x if with_shared else None)
        shared, fused = out if with_shared else (None, out)
        # x2 stands for the TP all-reduce of an output that is not reduced.
        return shared, fused if runner._fused_output_is_reduced else fused * 2

    x = torch.arange(6.0).reshape(2, 3)
    torch._dynamo.reset()
    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    shared, fused = compiled(x, torch.zeros(2, 4))
    assert shared is None
    torch.testing.assert_close(fused, x * 5.0 if with_shared else x * 2.0)
    routed = runner.routed_experts
    (seen,) = routed.seen
    if with_shared:
        torch.testing.assert_close(seen, x * 3.0)
    else:
        assert seen is None
    assert getattr(routed, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR) is None
