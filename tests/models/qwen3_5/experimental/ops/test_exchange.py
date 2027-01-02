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
"""The exchange's entry points for the shared MoE call sites (`ops/exchange.py`,
the module of `SharedFeatures.moe_exchange_module`): the NVFP4 method's
admission and arming, the FP8 method's decline, the forward's padded routes
and op arguments."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.model_executor.layers.fused_moe import RoutedExperts

import vllm_torchtpu.envs as envs
from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import exchange_config
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    ragged_a2a_adapter as ragged_a2a_moe,
)


class FakeActivation:
    """Mimics MoEActivation enum or object with a value attribute."""

    def __init__(self, value: str):
        self.value = value


class FakeRoutedExperts(RoutedExperts):
    """Subclass RoutedExperts for isolated unit tests without full vLLM setup."""

    def __init__(
        self,
        num_experts: int = 4,
        experts_per_token: int = 2,
        activation: str = "silu",
        use_ep: bool = False,
    ):
        torch.nn.Module.__init__(self)
        self.moe_config = MagicMock()
        self.moe_config.num_experts = num_experts
        self.moe_config.experts_per_token = experts_per_token
        self.moe_config.ep_size = 1
        self.moe_config.ep_rank = 0
        self.moe_config.swiglu_alpha = 1.702
        self.moe_config.swiglu_limit = 7.0
        self.moe_config.swiglu_beta = 1.0
        self.moe_config.moe_parallel_config = MagicMock()
        self.moe_config.moe_parallel_config.use_ep = use_ep
        self.global_num_experts = num_experts
        self.expert_placement_strategy = "linear"
        self.activation = FakeActivation(activation)
        self.use_grouped_topk = False
        # Set by VllmMoERunner; moe_routing.route reads them.
        self.capture_fn = None
        self._tpu_routing_counts = None


@pytest.mark.parametrize(
    "refusal",
    [None, "adaptive", "fused_ep", "model_runs_experts", "module_unnamed"],
)
def test_process_weights_ragged_a2a_wiring(monkeypatch, refusal):
    """With the exchange module named the layer is admitted before its
    weights are replaced and armed, with the scaled op, after its
    experts_start buffer exists; a fused EP kernel that also claims the layer
    refuses before any weight is replaced; a layer whose model runs the
    experts itself, and every layer without the module named, is left out."""
    if refusal != "module_unnamed":
        turn_on(monkeypatch, moe_exchange_module=exchange.__name__)
    monkeypatch.setattr(
        ragged_a2a_moe, "get_current_vllm_config_or_none", exchange_config
    )
    if refusal == "adaptive":
        monkeypatch.setattr(envs, "MOE_FUSED_EP_KERNEL_IMPL", "adaptive", raising=False)
    layer = FakeRoutedExperts(use_ep=True)
    E, two_i, H, group_size = 2, 32, 64, 16
    inter = two_i // 2
    layer.w13_weight = torch.nn.Parameter(
        torch.empty(E, two_i, H // 2, dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.empty(E, H, inter // 2, dtype=torch.uint8), requires_grad=False
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.ones(E, two_i, H // group_size), requires_grad=False
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.ones(E, H, inter // group_size), requires_grad=False
    )
    layer.w13_weight_scale_2 = torch.nn.Parameter(torch.ones(E, 2), requires_grad=False)
    layer.w2_weight_scale_2 = torch.nn.Parameter(torch.ones(E), requires_grad=False)
    checkpoint_w13 = layer.w13_weight
    method = VllmNvfp4MoEMethod(
        MagicMock(group_size=group_size),
        MagicMock(has_bias=False, is_act_and_mul=True),
    )
    if refusal == "model_runs_experts":
        method.allow_fused_ep = False
    calls = []

    def admit(admitted, quant_method):
        assert admitted is layer and quant_method is method
        assert layer.w13_weight is checkpoint_w13
        calls.append("admit")

    monkeypatch.setattr(exchange, "admit_ragged_a2a", admit)
    monkeypatch.setattr(
        ragged_a2a_moe,
        "_get_op",
        lambda **kw: calls.append(("op", kw["topk"], kw["scaled"])),
    )
    if refusal == "fused_ep":
        # A fused EP op admitted for the layer.
        monkeypatch.setattr(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4._prebuild_w4a8",
            lambda *args: (object(), 32),
        )
    with (
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4",
            side_effect=lambda t: t,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.validate_linear_ep_placement"
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer",
            side_effect=lambda *a, **k: calls.append("experts_start"),
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
        ),
    ):
        if refusal in ("model_runs_experts", "module_unnamed"):
            method.process_weights_after_loading(layer)
            assert calls == ["experts_start"]
            assert layer.w13_weight is not checkpoint_w13
            assert method._moe_exchange_forward is None
            assert not method.supports_internal_mk
            return
        if refusal is not None:
            match = {
                "adaptive": "MOE_FUSED_EP_KERNEL_IMPL=adaptive",
                "fused_ep": "USE_MOE_FUSED_EP_KERNEL",
            }[refusal]
            with pytest.raises(NotImplementedError, match=match):
                method.process_weights_after_loading(layer)
            assert layer.w13_weight is checkpoint_w13
            assert method._moe_exchange_forward is None
            return
        method.process_weights_after_loading(layer)
    assert calls == ["admit", "experts_start", ("op", 2, True)]
    assert layer.w13_weight is not checkpoint_w13
    assert method._moe_exchange_forward is exchange.forward
    assert method.supports_internal_mk


def test_exchange_declines_fp8_layers(make_fp8_experts, monkeypatch):
    """With the exchange module named, the FP8 MoE method offers each layer
    and the exchange declines it (logged once), so the layer keeps its main
    path (here vLLM's all-gather and reduce-scatter)."""
    turn_on(monkeypatch, moe_exchange_module=exchange.__name__)
    monkeypatch.setattr(
        exchange, "admit_ragged_a2a", lambda *a: pytest.fail("FP8 layer admitted")
    )
    logged = []
    monkeypatch.setattr(
        exchange.logger, "info_once", lambda msg, *args: logged.append(msg % args)
    )
    monkeypatch.setattr(
        fp8_mod.moe_routing, "register_experts_start_buffer", lambda *a, **k: None
    )
    monkeypatch.setattr(fp8_mod, "prebuild_fused_moe_kernel", lambda **kw: None)
    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]),
        256,
        tp_size=1,
        tp_rank=0,
    )
    for name in ("w13_weight", "w2_weight"):
        param = getattr(layer, name)
        param.data = torch.ones(param.shape).to(param.dtype)
    for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
        getattr(layer, name).data.fill_(1.0)
    method = layer.quant_method
    checkpoint_w13 = layer.w13_weight

    method.process_weights_after_loading(layer)
    assert layer.w13_weight is not checkpoint_w13
    assert logged == [
        "Ragged A2A MoE: declines FP8 MoE layers; they keep their current MoE path"
    ]
    assert method._moe_exchange_forward is None
    assert not method.supports_internal_mk


@pytest.mark.parametrize("owner_combine", [False, True])
@pytest.mark.parametrize("skip_padded", [False, True])
@pytest.mark.parametrize("placed", [False, True])
def test_apply_monolithic_ragged_a2a_drops_padded_routes(
    monkeypatch, skip_padded, owner_combine, placed
):
    """With skip_padded_tokens recorded on the layer at weight load
    (``DROP_PADDED_ATTR``) the ragged all-to-all op gets this rank's padded
    rows routed nowhere (id -1, weight 0), from the local mask; without it the
    routing passes unchanged, whatever TPU_MOE_SKIP_PADDED_TOKENS says. The
    layer's owner combine, the shared-expert partial the runner left on it and
    the placement recorded on the layer reach the op."""
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0" if skip_padded else "1")
    layer = FakeRoutedExperts()
    setattr(layer, ragged_a2a_moe.DROP_PADDED_ATTR, skip_padded)
    layer._experts_start = torch.zeros(4)
    layer.w13_weight = torch.empty(0)
    layer.w2_weight = torch.empty(0)
    layer.w13_weight_scale = torch.empty(0)
    layer.w2_weight_scale = torch.empty(0)
    shared = torch.randn(4, 64) if owner_combine else None
    setattr(layer, decode_switches.OWNER_COMBINE_ATTR, owner_combine)
    setattr(layer, ragged_a2a_moe.OWNER_SHARED_OUTPUT_ATTR, shared)
    setattr(layer, ragged_a2a_moe.PLACED_ATTR, placed)
    topk_weights = torch.full((4, 2), 0.5)
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32)
    method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
    method._tpu_activation_str = "silu"
    method._moe_exchange_forward = exchange.forward
    exchange_paths = (("owner_combine", owner_combine), ("streamed_combine", True))
    setattr(layer, ragged_a2a_moe.EXCHANGE_ATTR, exchange_paths)
    assert method.supports_internal_mk
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool)
    )
    state.update(2, 4)
    token_padding.set_padding_state(state)

    def no_gather():
        raise AssertionError("local routing needs no DP gather")

    try:
        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch.object(exchange, "ragged_a2a_fused_moe_gmm") as mock_a2a,
            patch(
                "vllm.distributed.parallel_state.get_dp_group",
                side_effect=no_gather,
            ),
        ):
            mock_a2a.return_value = torch.ones(4, 64)
            method.apply_monolithic(layer, torch.randn(4, 64), torch.randn(4, 4))
    finally:
        token_padding.set_padding_state(None)
    kwargs = mock_a2a.call_args.kwargs
    assert kwargs["w1"] is layer.w13_weight
    assert kwargs["w2"] is layer.w2_weight
    assert kwargs["w1_scale"] is layer.w13_weight_scale
    assert kwargs["w2_scale"] is layer.w2_weight_scale
    assert kwargs["experts_start"] is layer._experts_start
    assert kwargs["topk"] == layer.moe_config.experts_per_token
    assert kwargs["activation"] == "silu"
    assert kwargs["exchange"] is exchange_paths
    assert kwargs["owner_combine"] is owner_combine
    assert kwargs["shared_output"] is shared
    assert kwargs["placed"] is placed
    if not skip_padded:
        assert torch.equal(kwargs["topk_ids"], topk_ids)
        assert torch.equal(kwargs["topk_weights"], topk_weights)
        return
    assert kwargs["topk_ids"].tolist() == [[0, 1], [1, 2], [-1, -1], [-1, -1]]
    assert kwargs["topk_weights"].tolist() == [[0.5, 0.5]] * 2 + [[0.0, 0.0]] * 2


def test_drop_padded_routes_sends_padded_rows_nowhere(monkeypatch):
    provider = TokenPaddingState(local_padding_mask=torch.zeros(6, dtype=torch.bool))
    token_padding.set_padding_state(provider)

    class _FakeGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            raise AssertionError("local rows need no all_gather")

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeGroup()
    )
    ids = torch.arange(12, dtype=torch.int32).reshape(6, 2)
    weights = torch.tensor([[0.25, 0.75]] * 6, dtype=torch.bfloat16)
    ids0, weights0 = ids.clone(), weights.clone()
    try:
        provider.update(3, 6)
        ids2, w2 = exchange.drop_padded_routes(ids, weights)
        assert ids2.dtype == ids.dtype and w2.dtype == weights.dtype
        assert ids2[:3].tolist() == [[0, 1], [2, 3], [4, 5]]
        assert w2[:3].tolist() == [[0.25, 0.75]] * 3
        # Padded rows: unrouted, no weight.
        assert ids2[3:].tolist() == [[-1, -1]] * 3
        assert float(w2[3:].abs().sum()) == 0.0
        # The caller's routing is left as it was.
        assert torch.equal(ids, ids0) and torch.equal(weights, weights0)
    finally:
        token_padding.set_padding_state(None)
    ids3, w3 = exchange.drop_padded_routes(ids, weights)
    assert ids3 is ids and w3 is weights


@pytest.mark.parametrize(
    "target_drops, draft_drops, needed",
    [
        (None, None, False),
        (False, None, False),
        (True, None, True),
        (False, True, True),
    ],
)
def test_padding_mask_needed_asks_the_armed_layers(target_drops, draft_drops, needed):
    """The runner keeps the padding mask where an armed layer of the target or
    the draft (None: no draft, or no layer armed) leaves padded tokens
    unrouted (``DROP_PADDED_ATTR``)."""

    def model(drops):
        layers = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(2)])
        if drops is not None:
            setattr(layers[1], exchange.DROP_PADDED_ATTR, drops)
        return torch.nn.Sequential(layers)

    draft = None if draft_drops is None else model(draft_drops)
    assert exchange.padding_mask_needed(model(target_drops), draft) is needed
    assert exchange.padding_mask_needed(None) is False
