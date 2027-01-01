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
"""Unquantized (bf16) MoE layers on the ragged all-to-all EP exchange
(the path a2a_unquantized): which layers claim the exchange, and what the
forward hands the op."""

from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on

from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import exchange_config
from vllm_torchtpu.layers.adapter import (
    moe_skip_policy,
    token_padding,
)
from vllm_torchtpu.layers.adapter.quantization import unquantized
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    ragged_a2a_adapter as ragged_a2a,
)


def _method(use_ep=True, has_bias=False):
    method = object.__new__(unquantized.VllmUnquantizedFusedMoEMethod)
    method.moe = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=use_ep), has_bias=has_bias
    )
    method._tpu_activation_str = "silu"
    return method


@pytest.mark.parametrize(
    "armed,off,use_ep,has_bias,expected",
    [
        (True, [], True, False, True),
        (True, ["a2a_unquantized"], True, False, False),
        (False, [], True, False, False),
        (True, [], False, False, False),
        # A layer with expert biases keeps vLLM's exchange.
        (True, [], True, True, False),
    ],
)
def test_layers_offer_the_exchange_only_when_on(
    monkeypatch, armed, off, use_ep, has_bias, expected
):
    """The exchange's section and the off list come from the config vLLM sets
    while it builds and loads the model."""
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    cfg = exchange_config({"off": off})
    if not armed:
        del cfg.additional_config[decode_switches.EXCHANGE]
    monkeypatch.setattr(exchange, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(
        unquantized, "enable_pipelined_collective_and_compute", lambda: False
    )
    method = _method(use_ep, has_bias)
    assert exchange.offers_unquantized(method) is expected
    # vLLM's all-gather / reduce-scatter pair goes once the layer is armed.
    assert method.supports_internal_mk is False
    method._moe_exchange_forward = exchange.forward
    assert method.supports_internal_mk is True


@pytest.mark.parametrize("case", ["on", "off", "bias", "no_exchange"])
def test_weight_load_admits_first_and_arms_after_the_experts_start(monkeypatch, case):
    """With the exchange the layer is admitted before its weights are
    replaced and armed, with the unscaled op, after its experts_start buffer
    exists; without it (no exchange section in the config, or no exchange
    module named) nothing is admitted or built, and a layer that opts out
    (expert biases) says why."""
    if case != "no_exchange":
        turn_on(monkeypatch, moe_exchange_module=exchange.__name__)
    cfg = None if case == "off" else exchange_config()
    monkeypatch.setattr(exchange, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    logged = []
    monkeypatch.setattr(
        exchange.logger,
        "info_once",
        lambda msg, *args, **kwargs: logged.append(msg % args if args else msg),
    )

    class _Experts(SimpleNamespace):
        pass

    calls = []
    monkeypatch.setattr(unquantized, "RoutedExperts", _Experts)
    monkeypatch.setattr(
        unquantized.moe_routing, "validate_linear_ep_placement", lambda *a, **k: None
    )
    monkeypatch.setattr(
        unquantized.moe_routing,
        "register_experts_start_buffer",
        lambda *a, **k: calls.append("experts_start"),
    )
    monkeypatch.setattr(unquantized, "prebuild_fused_moe_kernel", lambda **kw: None)
    checkpoint_w13 = torch.nn.Parameter(
        torch.zeros(2, 256, 128, dtype=torch.bfloat16), requires_grad=False
    )
    layer = _Experts(
        w13_weight=checkpoint_w13,
        w2_weight=torch.nn.Parameter(
            torch.zeros(2, 128, 128, dtype=torch.bfloat16), requires_grad=False
        ),
        moe_config=SimpleNamespace(
            experts_per_token=2, moe_parallel_config=SimpleNamespace(use_ep=True)
        ),
    )
    if case == "bias":
        layer.w13_bias = torch.zeros(2, 256, dtype=torch.bfloat16)
        layer.w2_bias = torch.zeros(2, 128, dtype=torch.bfloat16)

    def admit(admitted, method):
        assert admitted is layer and layer.w13_weight is checkpoint_w13
        calls.append("admit")

    monkeypatch.setattr(exchange, "admit_ragged_a2a", admit)
    monkeypatch.setattr(
        ragged_a2a, "_get_op", lambda **kw: calls.append(("op", kw["scaled"]))
    )
    method = _method(has_bias=case == "bias")
    method._skip_padded_tokens = False
    method._set_tpu_activation = lambda layer: "silu"
    method.process_weights_after_loading(layer)
    assert layer.w13_weight is not checkpoint_w13
    takes = [line for line in logged if line.startswith("Ragged A2A MoE takes ")]
    opted_out = [
        line
        for line in logged
        if line.startswith("Ragged A2A MoE") and line not in takes
    ]
    if case != "on":
        assert calls == ["experts_start"]
        assert method._moe_exchange_forward is None
        reason = {"bias": "with expert biases"}.get(case)
        assert len(opted_out) == (reason is not None)
        assert reason is None or reason in opted_out[0]
        return
    assert opted_out == []
    assert len(takes) == 1 and takes[0].endswith("torch.bfloat16 experts, unscaled")
    assert calls == ["admit", "experts_start", ("op", False)]
    assert method._moe_exchange_forward is exchange.forward
    assert method.supports_internal_mk is True


@pytest.mark.parametrize("takes_exchange", [True, False])
def test_skip_fallback_is_logged_unless_the_layer_takes_the_exchange(
    monkeypatch, takes_exchange
):
    """When the runner turns TPU_MOE_SKIP_PADDED_TOKENS off (here: under
    speculative decoding), a layer that takes the exchange (armed at weight
    load) leaves its padded tokens unrouted itself and logs nothing, while a
    layer with expert biases keeps the stock path and logs why."""
    turn_on(monkeypatch, moe_exchange_module=exchange.__name__)
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    monkeypatch.setattr(exchange, "get_current_vllm_config_or_none", exchange_config)
    monkeypatch.setattr(
        unquantized.UnquantizedFusedMoEMethod,
        "__init__",
        lambda self, moe: setattr(self, "moe", moe),
    )
    warned = []
    monkeypatch.setattr(
        unquantized.logger,
        "warning_once",
        lambda msg, *args: warned.append(msg % args),
    )

    class _Experts(SimpleNamespace):
        pass

    monkeypatch.setattr(unquantized, "RoutedExperts", _Experts)
    monkeypatch.setattr(
        unquantized.moe_routing, "validate_linear_ep_placement", lambda *a, **k: None
    )
    monkeypatch.setattr(
        unquantized.moe_routing, "register_experts_start_buffer", lambda *a, **k: None
    )
    monkeypatch.setattr(unquantized, "prebuild_fused_moe_kernel", lambda **kw: None)
    monkeypatch.setattr(exchange, "admit_ragged_a2a", lambda *a: None)
    monkeypatch.setattr(exchange, "prebuild_ragged_a2a_moe", lambda *a, **k: None)
    moe_config = SimpleNamespace(
        experts_per_token=2,
        has_bias=not takes_exchange,
        moe_parallel_config=SimpleNamespace(use_ep=True),
    )
    layer = _Experts(
        w13_weight=torch.nn.Parameter(
            torch.zeros(2, 256, 128, dtype=torch.bfloat16), requires_grad=False
        ),
        w2_weight=torch.nn.Parameter(
            torch.zeros(2, 128, 128, dtype=torch.bfloat16), requires_grad=False
        ),
        moe_config=moe_config,
    )
    if not takes_exchange:
        layer.w13_bias = torch.zeros(2, 256, dtype=torch.bfloat16)
        layer.w2_bias = torch.zeros(2, 128, dtype=torch.bfloat16)
    policy = moe_skip_policy.Bf16MoeSkipPolicy(
        enabled=False, fallback_reason="speculative decoding"
    )
    # The runner builds and loads the model inside its policy scope.
    with moe_skip_policy.bf16_policy_scope(policy):
        method = unquantized.VllmUnquantizedFusedMoEMethod(moe_config)
        method._set_tpu_activation = lambda layer: "silu"
        method.process_weights_after_loading(layer)
    assert (method._moe_exchange_forward is exchange.forward) is takes_exchange
    if takes_exchange:
        assert warned == []
    else:
        (line,) = warned
        assert "TPU_MOE_SKIP_PADDED_TOKENS is not applied" in line
        assert "speculative decoding" in line


def test_weight_load_refuses_before_replacing_the_weights(monkeypatch):
    """A layer the exchange cannot serve (here: sequence-parallel MoE under EP)
    refuses at weight load, naming the reason, while the checkpoint weights
    are still in place."""
    turn_on(monkeypatch, moe_exchange_module=exchange.__name__)
    monkeypatch.setattr(exchange, "get_current_vllm_config_or_none", exchange_config)
    # EP rank 3 of 8, over every rank in rank order, on one pipeline stage.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    monkeypatch.setattr(ragged_a2a, "get_pipeline_stage", lambda: (0, 1))

    class _Experts(SimpleNamespace):
        pass

    monkeypatch.setattr(unquantized, "RoutedExperts", _Experts)
    checkpoint_w13 = torch.nn.Parameter(
        torch.zeros(2, 256, 128, dtype=torch.bfloat16), requires_grad=False
    )
    # One config for the layer and its method, as in vLLM.
    moe_config = SimpleNamespace(
        experts_per_token=2,
        num_experts=16,
        num_logical_experts=16,
        has_bias=False,
        is_sequence_parallel=True,
        pcp_size=1,
        moe_parallel_config=SimpleNamespace(
            use_ep=True, tp_size=1, ep_size=8, ep_rank=3, enable_eplb=False
        ),
    )
    layer = _Experts(
        expert_map_manager=SimpleNamespace(
            num_fused_shared_experts=0, expert_mask=None
        ),
        w13_weight=checkpoint_w13,
        w2_weight=torch.nn.Parameter(
            torch.zeros(2, 128, 128, dtype=torch.bfloat16), requires_grad=False
        ),
        moe_config=moe_config,
    )
    method = _method()
    method.moe = moe_config
    method._skip_padded_tokens = False
    method._set_tpu_activation = lambda layer: "silu"
    with pytest.raises(NotImplementedError, match="not sequence-parallel MoE"):
        method.process_weights_after_loading(layer)
    assert layer.w13_weight is checkpoint_w13
    assert method._moe_exchange_forward is None


@pytest.mark.parametrize("skip_padded", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("placed", [False, True])
def test_forward_hands_unscaled_experts_to_the_ragged_op(
    monkeypatch, shared, skip_padded, placed
):
    """With skip_padded_tokens recorded on the layer the op gets this rank's
    padded rows routed nowhere (id -1, weight 0); without it the routing
    passes as is, whatever TPU_MOE_SKIP_PADDED_TOKENS says."""
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0" if skip_padded else "1")
    x = torch.zeros(4, 8)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75]] * 4)
    monkeypatch.setattr(
        unquantized.moe_routing,
        "route",
        lambda layer, x, logits, **kwargs: (weights, ids),
    )
    seen = {}

    def ragged(**kwargs):
        seen.update(kwargs)
        return "ragged"

    monkeypatch.setattr(exchange, "ragged_a2a_fused_moe_gmm", ragged)
    monkeypatch.setattr(
        unquantized, "fused_moe_gmm", lambda **kwargs: pytest.fail("default path")
    )
    shared_output = torch.ones(4, 8) if shared else None
    layer = SimpleNamespace(
        w13_weight=torch.zeros(2, 8, 16),
        w2_weight=torch.zeros(2, 8, 8),
        _experts_start=torch.zeros((), dtype=torch.int32),
        moe_config=SimpleNamespace(experts_per_token=2),
    )
    setattr(layer, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR, shared_output)
    setattr(layer, decode_switches.OWNER_COMBINE_ATTR, shared)
    exchange_paths = (("owner_combine", shared), ("streamed_combine", True))
    setattr(layer, ragged_a2a.EXCHANGE_ATTR, exchange_paths)
    setattr(layer, ragged_a2a.PLACED_ATTR, placed)
    setattr(layer, ragged_a2a.DROP_PADDED_ATTR, skip_padded)
    method = _method()
    method._moe_exchange_forward = exchange.forward
    # The last two of the four rows are padding.
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool)
    )
    state.update(2, 4)
    token_padding.set_padding_state(state)
    try:
        out = method._forward_monolithic_tpu(layer, x, torch.zeros(4, 2))
    finally:
        token_padding.set_padding_state(None)
    assert out == "ragged"
    assert seen["w1_scale"] is None and seen["w2_scale"] is None
    assert seen["hidden_states"] is x
    if skip_padded:
        assert seen["topk_ids"].tolist() == [[0, 1], [1, 0], [-1, -1], [-1, -1]]
        assert seen["topk_weights"].tolist() == [[0.25, 0.75]] * 2 + [[0, 0]] * 2
    else:
        assert seen["topk_ids"] is ids and seen["topk_weights"] is weights
    # The ragged op never skips routes by weight and takes no such argument.
    assert "skip_padded_tokens" not in seen
    assert seen["owner_combine"] is shared
    assert seen["shared_output"] is shared_output
    assert seen["exchange"] is exchange_paths
    assert seen["placed"] is placed


@pytest.mark.parametrize("shared", [False, True])
def test_unscaled_op_takes_no_scale_operands(monkeypatch, shared):
    monkeypatch.setattr(ragged_a2a, "_OPS", {})
    monkeypatch.setattr(
        ragged_a2a, "get_dp_tp_mesh", lambda: SimpleNamespace(shape={"dp": 2, "tp": 4})
    )
    monkeypatch.setattr(ragged_a2a, "_log_capacity", lambda *args, **kwargs: None)
    monkeypatch.setattr(ragged_a2a, "_routed_rows_per_decode_step", lambda topk: 0)
    calls = []

    def _ragged_a2a_moe(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(ragged_a2a, "ragged_a2a_moe", _ragged_a2a_moe)
    built = {}

    class _Op:
        def register_fake(self, fn):
            pass

    def _jax_op(name, fn, **kwargs):
        built.update(kwargs)
        fn(*range(len(kwargs["input_partition_specs"])))
        return _Op()

    monkeypatch.setattr(ragged_a2a.pallas, "jax_op", _jax_op)
    ragged_a2a._get_op(
        topk=10,
        activation="silu",
        rhs_quant_dtype=None,
        local_num_experts=16,
        shared=shared,
        scaled=False,
        exchange=ragged_a2a.layer_exchange(
            decode_switches.get(None),
            decode_switches.MoeExchange(),
            owner_combine=shared,
        ),
    )
    assert len(built["input_partition_specs"]) == 6 + shared
    ((args, kwargs),) = calls
    # x, w1, w2, then None scales, then routing and experts_start.
    assert args == (0, 1, 2, None, None, 3, 4, 5)
    assert kwargs.get("shared") == (6 if shared else None)
