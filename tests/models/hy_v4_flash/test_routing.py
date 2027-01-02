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
"""Hy4-Flash's expert routing on the sigmoid routing kernel: which layers
take it, the bias stack it passes, and its experts and weights against the
TPU `select_experts`."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

EXPERTS, TOPK = 512, 16


def _experts(**overrides):
    fields = dict(
        custom_routing_function=None,
        scoring_func="sigmoid",
        e_score_correction_bias=torch.zeros(EXPERTS),
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        hash_indices_table=None,
        top_k=TOPK,
        renormalize=True,
        routed_scaling_factor=2.5,
    )
    return SimpleNamespace(**(fields | overrides))


def test_routing_kernel_takes_only_ungrouped_sigmoid_bias_routing():
    from vllm_torchtpu.models.hy_v4_flash.model import use_routing_kernel

    plain = _experts()
    assert use_routing_kernel(plain)
    assert plain.custom_routing_function is not None
    for experts in (
        _experts(scoring_func="softmax"),
        _experts(e_score_correction_bias=None),
        _experts(num_expert_group=8, topk_group=4),
        _experts(hash_indices_table=torch.zeros(4, TOPK)),
        _experts(custom_routing_function=print),
    ):
        routing = experts.custom_routing_function
        assert not use_routing_kernel(experts)
        assert experts.custom_routing_function is routing


@pytest.mark.tpu_test
def test_routing_kernel_matches_select_experts():
    from vllm_torchtpu.layers.adapter.moe_routing import select_experts
    from vllm_torchtpu.models.hy_v4_flash.model import use_routing_kernel

    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(40, EXPERTS, generator=gen)
    bias = torch.randn(EXPERTS, generator=gen) * 0.1
    hidden = torch.zeros(40, 8, dtype=torch.bfloat16)
    experts = _experts(e_score_correction_bias=bias.to("tpu"))

    want_weights, want_ids = select_experts(
        hidden.to("tpu"),
        logits.to("tpu"),
        topk=TOPK,
        renormalize=True,
        scoring_fn="sigmoid",
        layer=experts,
        topk_weights_float32=True,
    )
    assert use_routing_kernel(experts)
    weights, ids = experts.custom_routing_function(
        hidden_states=hidden.to("tpu"),
        gating_output=logits.to("tpu"),
        topk=TOPK,
        renormalize=True,
    )

    torch.testing.assert_close(ids.cpu(), want_ids.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), want_weights.cpu(), rtol=1e-6, atol=0)


def test_routing_passes_the_banked_bias_stack_and_the_layers_row():
    from vllm_torchtpu.models.hy_v4_flash.model import _route_with_kernel
    from vllm_torchtpu.models.hy_v4_flash.param_bank import bank_small_tensors

    class Experts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e_score_correction_bias = nn.Parameter(
                torch.randn(EXPERTS), requires_grad=False
            )
            self.top_k, self.renormalize = TOPK, True

    root = nn.Module()
    root.layers = nn.ModuleList(nn.Module() for _ in range(3))
    for layer in root.layers:
        layer.experts = Experts()
    want = root.layers[1].experts.e_score_correction_bias.clone()
    bank_small_tensors(root)

    calls = []
    _route_with_kernel(
        root.layers[1].experts,
        lambda *args: calls.append(args),
        hidden_states=torch.zeros(4, 8),
        gating_output=torch.zeros(4, EXPERTS),
        topk=TOPK,
        renormalize=True,
    )
    ((_, stack, index),) = calls
    assert stack.shape == (3, EXPERTS)
    assert index.dtype == torch.int32 and index.shape == (1,)
    assert torch.equal(stack[index[0]], want)


def test_experts_take_the_routing_gathered_with_their_rows(monkeypatch):
    from vllm_torchtpu.models.hy_v4_flash import model

    gathered = (torch.rand(1024, TOPK), torch.zeros(1024, TOPK, dtype=torch.int32))
    monkeypatch.setattr(model, "_gathered_routing", gathered)
    calls = []
    got = model._route_with_kernel(
        _experts(),
        lambda *args: calls.append(args),
        hidden_states=torch.zeros(1024, 8),
        gating_output=torch.empty(1024, EXPERTS),
        topk=TOPK,
        renormalize=True,
    )
    assert got is gathered and not calls
