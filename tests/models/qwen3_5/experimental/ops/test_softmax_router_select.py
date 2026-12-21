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
"""The Qwen3.8 decode profile's softmax router top-k (`ops/router_topk.py`,
the module of `SharedFeatures.moe_router_topk_module`) as
`moe_routing.select_experts` takes it."""

from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.models.qwen3_5.experimental.ops import router_topk


def _routing_layer(topk=10, routed_scaling_factor=1.0, e_score_correction_bias=None):
    return SimpleNamespace(
        use_grouped_topk=False,
        num_expert_group=None,
        topk_group=None,
        renormalize=True,
        scoring_func="softmax",
        custom_routing_function=None,
        e_score_correction_bias=e_score_correction_bias,
        routed_scaling_factor=routed_scaling_factor,
        moe_config=SimpleNamespace(experts_per_token=topk),
        capture_fn=None,
        _tpu_routing_counts=None,
    )


@pytest.fixture
def bound(monkeypatch):
    """The profile's router top-k module, bound as a MoE runner binds it."""
    turn_on(monkeypatch, moe_router_topk_module=router_topk.__name__)
    monkeypatch.setattr(moe_routing, "_router_topk", None)
    moe_routing.bind_router_topk()
    assert moe_routing._router_topk is router_topk


def test_router_softmax_topk_env_defaults_off(monkeypatch):
    """The logit top-k changes routing where softmax scores tie: opt-in."""
    import vllm_torchtpu.envs as envs

    monkeypatch.delenv("TPU_MOE_ROUTER_SOFTMAX_TOPK", raising=False)
    assert envs.environment_variables["TPU_MOE_ROUTER_SOFTMAX_TOPK"]() is False


def test_router_softmax_topk_op_is_registered_at_import():
    assert router_topk._softmax_op is not None
    assert hasattr(torch.ops.pallas, "qwen3_5_moe_router_softmax_topk")


@pytest.mark.parametrize(
    "change,fused",
    [
        ({}, True),
        ({"_ROUTER_SOFTMAX_TOPK": False}, False),
        ({"_ROUTER_TOPK": "sort"}, False),
        ({"scoring_fn": "sigmoid"}, False),
        ({"renormalize": False}, False),
        ({"e_score_correction_bias": True}, False),
        ({"routed_scaling_factor": 2.5}, True),
    ],
)
def test_select_experts_selects_on_logits_only_where_exact(
    monkeypatch, bound, change, fused
):
    """The logit top-k (asked for with TPU_MOE_ROUTER_SOFTMAX_TOPK) names the
    softmax's experts and gives their renormalized weights only with softmax
    scoring, renormalization and no selection bias; a routed scaling factor
    still applies after it."""
    calls = []
    real = router_topk.softmax_rowmax_select

    def spy(logits, topk):
        calls.append(topk)
        return real(logits, topk)

    monkeypatch.setattr(router_topk, "softmax_rowmax_select", spy)
    impl = change.get("_ROUTER_TOPK", "rowmax")
    monkeypatch.setattr(router_topk, "_ROUTER_TOPK", impl)
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", impl)
    monkeypatch.setattr(
        router_topk,
        "_ROUTER_SOFTMAX_TOPK",
        change.get("_ROUTER_SOFTMAX_TOPK", True),
    )
    layer = _routing_layer(topk=4)
    if change.get("e_score_correction_bias"):
        layer.e_score_correction_bias = torch.zeros(16)
    layer.routed_scaling_factor = change.get("routed_scaling_factor", 1.0)
    logits = torch.randn(8, 16)
    weights, ids = moe_routing.select_experts(
        hidden_states=torch.ones(8, 4),
        router_logits=logits,
        topk=4,
        renormalize=change.get("renormalize", True),
        scoring_fn=change.get("scoring_fn", "softmax"),
        layer=layer,
    )
    assert calls == ([4] if fused else [])
    assert ids.dtype == torch.int32 and ids.shape == (8, 4)
    if fused:
        ref_w, ref_i = torch.topk(logits.softmax(dim=-1), 4, dim=-1)
        ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
        assert torch.equal(ids, ref_i.to(torch.int32))
        torch.testing.assert_close(weights, ref_w * layer.routed_scaling_factor)


@pytest.mark.tpu_test
def test_softmax_routing_path_compiles_fullgraph(monkeypatch, bound):
    """No graph break, no Dynamo error, on the path vLLM compiles with the
    logit top-k kernel; the compiled call runs the kernel's op and returns
    the softmax's top-k experts with their renormalized weights.

    The tensors have to be on device: torch_tpu owns the default compile
    backend, so CPU inputs abort the compile before the router is reached.
    """
    torch._dynamo.reset()
    monkeypatch.setattr(router_topk, "_ROUTER_TOPK", "rowmax")
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "rowmax")
    monkeypatch.setattr(router_topk, "_ROUTER_SOFTMAX_TOPK", True)
    calls = []
    real_op = router_topk._softmax_op

    def spy(logits, topk):
        calls.append(topk)
        return real_op(logits, topk)

    monkeypatch.setattr(router_topk, "_softmax_op", spy)
    layer = _routing_layer()
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(16, 8, generator=generator).to(torch.bfloat16).to("tpu")
    cpu_logits = torch.randn(16, 512, generator=generator)
    logits = cpu_logits.to("tpu")

    def run(h, r):
        return moe_routing.select_experts(
            hidden_states=h,
            router_logits=r,
            topk=10,
            renormalize=True,
            scoring_fn="softmax",
            layer=layer,
        )

    # backend="eager": the Python path must trace without a graph break.
    compiled = torch.compile(run, fullgraph=True, backend="eager", dynamic=False)
    got_w, got_i = compiled(hidden, logits)
    assert calls == [10]
    ref_w, ref_i = torch.topk(cpu_logits.softmax(dim=-1), 10, dim=-1)
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
    assert torch.equal(got_i.cpu(), ref_i.to(torch.int32))
    # select_experts returns the weights in the hidden states' dtype.
    torch.testing.assert_close(got_w.cpu(), ref_w.to(torch.bfloat16))


@pytest.mark.tpu_test
def test_the_kernel_refuses_logits_that_are_not_rows_by_experts():
    logits = torch.randn(2, 8, 512).to("tpu")
    with pytest.raises(ValueError, match=r"expects \[rows, experts\]"):
        router_topk.softmax_rowmax_select(logits, 10)
