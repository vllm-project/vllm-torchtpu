# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The shared latent MoE, in a configuration Kimi K3 does not use.

Kimi K3's tests (tests/models/vllm/test_kimi_k3.py) cover sigmoid routing
with a score-correction bias and a latent norm; these cover softmax routing
without either, as OLMo 3.5 routes.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_torchtpu.layers.adapter import expert_placement, latent_moe
from vllm_torchtpu.layers.adapter.latent_moe import LatentMoE, RoutedOutputTransform

pytestmark = pytest.mark.usefixtures("cpu_model_tests")


@pytest.fixture(autouse=True)
def _no_outer_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each `LatentMoE` names its gate to expert placement: keep those
    names to the test that made them."""
    monkeypatch.setattr(expert_placement, "_OUTER_GATES", {})


def _replicated(i: int, o: int, **kwargs) -> nn.Module:
    """A bias-free replicated projection: one that commutes with the
    all-reduce."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    del kwargs
    return ReplicatedLinear(i, o, bias=False)


def test_routed_output_transform_leaves_reduction_to_vllm_runner() -> None:
    class SquareNorm(nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states.square()

    class IdentityLinear(nn.Module):
        def forward(self, hidden_states: torch.Tensor):
            return hidden_states, None

    transform = RoutedOutputTransform(SquareNorm(), IdentityLinear())
    hidden_states = torch.tensor([[2.0, 3.0]])

    # vLLM v0.27 reduces the routed latent output before invoking this
    # nonlinear transform. Reducing again here underweights it at TP > 1.
    torch.testing.assert_close(transform(hidden_states), hidden_states.square())


@pytest.mark.parametrize(
    ("norm", "bias", "commutative"),
    [(False, False, True), (True, False, False), (False, True, False)],
    ids=["linear", "norm", "bias"],
)
@pytest.mark.usefixtures("tensor_parallel_group", "vllm_config_context")
def test_routed_output_transform_commutes_only_when_linear(
    norm: bool, bias: bool, commutative: bool
) -> None:
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import ReplicatedLinear

    up_proj = ReplicatedLinear(4, 8, bias=bias)
    transform = RoutedOutputTransform(RMSNorm(4) if norm else None, up_proj)

    # `caller_combines` needs a transform that commutes with the TP sum.
    assert transform.commutes_with_all_reduce is commutative
    # vLLM's runner skips its latent all-reduce for a transform that
    # declares `reduce_commutative`. None does, so a latent MoE without
    # `caller_combines` keeps its all-reduces.
    assert not getattr(transform, "reduce_commutative", False)


class _Recorder(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.args = args
        self.kwargs = kwargs


def test_softmax_latent_moe_without_bias_or_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a score-correction bias the router has none and the runner
    gets none; without a norm epsilon the latent output goes straight to the
    up projection. The experts run at the latent width, next to the caller's
    shared experts."""
    fused_moe_args = {}

    def fake_fused_moe(**kwargs):
        fused_moe_args.update(kwargs)
        return SimpleNamespace(routed_experts=None)

    monkeypatch.setattr(latent_moe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(latent_moe, "GateLinear", _Recorder)
    monkeypatch.setattr(latent_moe, "make_latent_projection", _Recorder)
    monkeypatch.setattr(latent_moe, "FusedMoEFactory", fake_fused_moe)
    shared_experts = nn.Identity()

    layer = LatentMoE(
        hidden_size=16,
        num_experts=8,
        top_k=2,
        intermediate_size=128,
        hidden_act="silu",
        quant_config=None,
        prefix="model.layers.1.moe",
        shared_experts=shared_experts,
        scoring_func="softmax",
        renormalize=True,
        routed_scaling_factor=1.0,
        use_score_correction_bias=False,
        latent_size=4,
    )

    assert not hasattr(layer.gate, "e_score_correction_bias")
    assert layer.routed_expert_norm is None
    assert layer.routed_expert_down_proj.args[:2] == (16, 4)
    assert layer.routed_expert_up_proj.args[:2] == (4, 16)
    assert fused_moe_args["hidden_size"] == 4
    assert fused_moe_args["e_score_correction_bias"] is None
    assert fused_moe_args["scoring_func"] == "softmax"
    assert fused_moe_args["shared_experts"] is shared_experts
    assert fused_moe_args["routed_input_transform"] is layer.routed_expert_down_proj
    output_transform = fused_moe_args["routed_output_transform"]
    assert output_transform.norm is None
    assert output_transform.up_proj is layer.routed_expert_up_proj


@pytest.mark.parametrize("caller_combines", [False, True])
@pytest.mark.usefixtures("tensor_parallel_group", "vllm_config_context")
def test_caller_combines_takes_the_shared_experts_up_projection_and_reduce(
    monkeypatch: pytest.MonkeyPatch, caller_combines: bool
) -> None:
    """With `caller_combines` the runner gets neither the shared experts nor
    the up projection and reduces nothing: the caller adds and reduces."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    fused_moe_args = {}

    def fake_fused_moe(**kwargs):
        fused_moe_args.update(kwargs)
        # vLLM skips its final all-reduce without all2all kernels,
        # sequence-parallel MoE or zero experts.
        skip = not kwargs["reduce_results"]
        return SimpleNamespace(
            routed_experts=None,
            moe_config=SimpleNamespace(skip_final_all_reduce=skip),
        )

    monkeypatch.setattr(latent_moe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(latent_moe, "GateLinear", _Recorder)
    monkeypatch.setattr(
        latent_moe,
        "make_latent_projection",
        lambda i, o, **kwargs: ReplicatedLinear(i, o, bias=False),
    )
    monkeypatch.setattr(latent_moe, "FusedMoEFactory", fake_fused_moe)
    shared_experts = nn.Identity()

    layer = LatentMoE(
        hidden_size=16,
        num_experts=8,
        top_k=2,
        intermediate_size=128,
        hidden_act="silu",
        quant_config=None,
        prefix="model.layers.1.moe",
        shared_experts=shared_experts,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        use_score_correction_bias=False,
        latent_size=4,
        caller_combines=caller_combines,
    )

    assert layer.shared_experts is shared_experts
    assert fused_moe_args["reduce_results"] is not caller_combines
    if caller_combines:
        assert fused_moe_args["shared_experts"] is None
        assert fused_moe_args["routed_output_transform"] is None
    else:
        assert fused_moe_args["shared_experts"] is shared_experts
        output_transform = fused_moe_args["routed_output_transform"]
        assert output_transform.up_proj is layer.routed_expert_up_proj


@pytest.mark.usefixtures("tensor_parallel_group", "vllm_config_context")
def test_caller_combines_refuses_a_runner_that_still_reduces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear

    monkeypatch.setattr(latent_moe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(latent_moe, "GateLinear", _Recorder)
    monkeypatch.setattr(
        latent_moe,
        "make_latent_projection",
        lambda i, o, **kwargs: ReplicatedLinear(i, o, bias=False),
    )
    # As with sequence-parallel MoE: vLLM reduces whatever `reduce_results`.
    monkeypatch.setattr(
        latent_moe,
        "FusedMoEFactory",
        lambda **kwargs: SimpleNamespace(
            routed_experts=None,
            moe_config=SimpleNamespace(skip_final_all_reduce=False),
        ),
    )
    with pytest.raises(NotImplementedError, match="reduces its output itself"):
        LatentMoE(
            hidden_size=16,
            num_experts=8,
            top_k=2,
            intermediate_size=128,
            hidden_act="silu",
            quant_config=None,
            prefix="model.layers.1.moe",
            shared_experts=nn.Identity(),
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=1.0,
            use_score_correction_bias=False,
            latent_size=4,
            caller_combines=True,
        )


@pytest.mark.usefixtures("tensor_parallel_group", "vllm_config_context")
def test_caller_combines_refuses_a_latent_norm(monkeypatch: pytest.MonkeyPatch):
    """The up projection commutes with the all-reduce, so the norm alone
    refuses."""
    monkeypatch.setattr(latent_moe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(latent_moe, "GateLinear", _Recorder)
    monkeypatch.setattr(latent_moe, "make_latent_projection", _replicated)
    monkeypatch.setattr(latent_moe, "RMSNorm", _Recorder)
    with pytest.raises(NotImplementedError, match="commutes with the all-reduce"):
        LatentMoE(
            hidden_size=16,
            num_experts=8,
            top_k=2,
            intermediate_size=128,
            hidden_act="silu",
            quant_config=None,
            prefix="model.layers.1.moe",
            shared_experts=nn.Identity(),
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=1.0,
            use_score_correction_bias=False,
            latent_size=4,
            latent_norm_eps=1e-6,
            caller_combines=True,
        )


def _build_moe(
    monkeypatch: pytest.MonkeyPatch, fused_moe: Callable[..., object], **kwargs
) -> LatentMoE:
    """A full-width `LatentMoE` whose experts `fused_moe(**kwargs)` builds."""
    monkeypatch.setattr(latent_moe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(latent_moe, "GateLinear", _Gate)
    monkeypatch.setattr(latent_moe, "FusedMoEFactory", fused_moe)
    options = dict(
        hidden_size=4,
        num_experts=3,
        top_k=2,
        intermediate_size=128,
        hidden_act="silu",
        quant_config=None,
        prefix="model.layers.1.moe",
        shared_experts=None,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        use_score_correction_bias=False,
    )
    options.update(kwargs)
    return LatentMoE(**options)


class _Gate(nn.Module):
    """A dense router with fixed weights, standing in for vLLM's GateLinear."""

    def __init__(self, *, input_size: int, output_size: int, **kwargs) -> None:
        super().__init__()
        del kwargs
        self.input_size = input_size
        self.weight = nn.Parameter(
            torch.arange(output_size * input_size, dtype=torch.float32).view(
                output_size, input_size
            )
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        return hidden_states @ self.weight.T, None


def test_score_correction_bias_is_fp32_under_bf16_default_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The correction bias is fp32 even when the model is built under a bf16
    default dtype, so fp32 checkpoint biases load without truncation; the
    runner gets that same parameter."""
    fused_moe_args = {}

    def fake_fused_moe(**kwargs):
        fused_moe_args.update(kwargs)
        return SimpleNamespace(routed_experts=None)

    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer = _build_moe(monkeypatch, fake_fused_moe, use_score_correction_bias=True)
    finally:
        torch.set_default_dtype(default_dtype)

    bias = layer.gate.e_score_correction_bias
    assert bias.dtype == torch.float32
    assert fused_moe_args["e_score_correction_bias"] is bias
    loaded = torch.tensor([1.0 + 2**-20, -3e-4, 0.125])
    bias.data.copy_(loaded)
    torch.testing.assert_close(bias.data, loaded, rtol=0, atol=0)


def test_the_gate_is_named_to_placement_before_the_experts_are_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate scores the hidden states outside the runner, so the layer
    names it to the static placement, under its routed experts' name, before
    building them: the runner's constructor places the layer."""
    monkeypatch.setattr(expert_placement, "_OUTER_GATES", {})
    named = {}

    def fake_fused_moe(**kwargs):
        named.update(expert_placement._OUTER_GATES)
        return SimpleNamespace(routed_experts=None)

    layer = _build_moe(monkeypatch, fake_fused_moe)
    assert list(named) == ["model.layers.1.moe.experts"]
    assert named["model.layers.1.moe.experts"] is layer.gate


@pytest.mark.usefixtures("tensor_parallel_group", "vllm_config_context")
def test_caller_combines_forward_returns_the_latent_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `caller_combines` the runner returns the routed experts' latent
    output, unreduced, and `forward` returns that `[tokens, latent]` tensor
    unchanged for the caller to project and reduce."""
    latent = torch.arange(4, dtype=torch.float32).view(2, 2)

    class Experts:
        routed_experts = None
        moe_config = SimpleNamespace(skip_final_all_reduce=True)

        def __call__(self, *, hidden_states, router_logits):
            assert hidden_states.shape == (2, 4)
            return latent

    monkeypatch.setattr(latent_moe, "make_latent_projection", _replicated)
    layer = _build_moe(
        monkeypatch,
        lambda **_: Experts(),
        shared_experts=nn.Identity(),
        latent_size=2,
        caller_combines=True,
    )

    output = layer(torch.ones(2, 4))

    assert output.shape == (2, 2)
    assert torch.equal(output, latent)


@pytest.mark.parametrize("hidden_act", ["swiglustep", "gelu"])
def test_swiglu_limit_needs_silu(
    monkeypatch: pytest.MonkeyPatch, hidden_act: str
) -> None:
    """Only "silu" clamps the SwiGLU inputs on the TPU kernels:
    "swiglustep" clamps after the SiLU, and others drop the limit."""
    with pytest.raises(NotImplementedError, match="only 'silu'"):
        _build_moe(
            monkeypatch, lambda **_: None, hidden_act=hidden_act, swiglu_limit=7.0
        )


def test_forward_routes_full_width_logits_to_the_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`forward` scores the full-width tokens with the gate and hands the
    experts those tokens and the gate's logits; the experts' output comes
    back as [tokens, hidden]."""
    received = {}

    class Experts:
        def __call__(self, *, hidden_states, router_logits):
            received.update(hidden_states=hidden_states, router_logits=router_logits)
            return hidden_states * 3

    layer = _build_moe(monkeypatch, lambda **_: Experts())
    hidden_states = torch.arange(8, dtype=torch.float32).view(2, 4)

    output = layer(hidden_states)

    torch.testing.assert_close(received["hidden_states"], hidden_states)
    torch.testing.assert_close(
        received["router_logits"], hidden_states @ layer.gate.weight.detach().T
    )
    assert received["router_logits"].shape == (2, 3)
    assert output.shape == (2, 4)
    torch.testing.assert_close(output, hidden_states * 3)


def test_dummy_router_without_bias_draws_only_fan_in_weights(monkeypatch) -> None:
    """With no correction bias, the dummy router's weight is the first draw of
    the layer's generator, scaled by the fan-in."""
    config = SimpleNamespace(load_config=SimpleNamespace(load_format="dummy"))
    monkeypatch.setattr(latent_moe, "get_current_vllm_config_or_none", lambda: config)
    module = LatentMoE.__new__(LatentMoE)
    nn.Module.__init__(module)
    module.prefix = "model.layers.1.moe"
    module.use_score_correction_bias = False
    module.gate = nn.Module()
    module.gate.input_size = 128
    module.gate.weight = nn.Parameter(torch.zeros(64, 128))

    module.initialize_dummy_router()

    generator = torch.Generator(device="cpu").manual_seed(
        1234 + zlib.crc32(module.prefix.encode())
    )
    expected = torch.randn((64, 128), generator=generator) * 128**-0.5
    torch.testing.assert_close(module.gate.weight.detach(), expected, rtol=0, atol=0)
