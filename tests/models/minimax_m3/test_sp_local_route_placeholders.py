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
"""SP local routing (TPU_MINIMAX_M3_SP_LOCAL_ROUTE) reads the MoE's parameters
in the served order.

shape_variants hands a compile range between traces only when the subgraph
inputs match in first-use order. Every MoE path reads the router weight, the
shared expert's gate_up and down operands, then the routing correction bias
(test_mega_moe_placeholders.py lists the served decode order). The c48 stack
run j-1256c9a6 failed warmup on artifact_compile_range_16_16_subgraph_0: the
local-route trace read the correction bias (f32[128]) where the others read
the shared gate_up weight (f8[6144, 768]). This checks the local-route MoE
calls against the shared-in-combine path on the gathered rows, with the
eager decision of the pre-fix code as the negative control.
"""

import pytest
import torch

from tests.utils.placeholder_signature import assert_same_placeholders
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MoE

H, E, F = 16, 4, 8


def _p(*shape):
    return torch.nn.Parameter(torch.ones(*shape), requires_grad=False)


class _Gate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = _p(E, H)

    def forward(self, x):
        return x.float() @ self.weight.t(), None


class _Linear(torch.nn.Module):
    def __init__(self, n, k):
        super().__init__()
        self.weight, self.weight_scale = _p(k, n), _p(n)


class _Shared(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj, self.down_proj = _Linear(2 * F, H), _Linear(H, F)

    def activation(self, rows):
        q, scale = rows
        gu = self.gate_up_proj
        h = (q.float() * scale) @ gu.weight * gu.weight_scale
        return torch.nn.functional.silu(h[:, :F]) * h[:, F:]


class _RoutedMethod:
    """route_select reads the correction bias, apply_monolithic_shared the
    routed weights, as the NVFP4 method does."""

    def __init__(self, bias):
        self.bias = bias

    def route_select(self, layer, x, router_logits):
        scores = torch.sigmoid(router_logits) + self.bias
        weights, ids = torch.topk(scores, 2, dim=-1)
        return weights.to(torch.bfloat16), ids.to(torch.int32), True

    def apply_monolithic_shared(
        self,
        layer,
        x,
        router_logits,
        act,
        shared_w,
        shared_scale,
        rows=None,
        routing=None,
    ):
        if routing is None:
            routing = self.route_select(layer, x, router_logits)
        weights, ids, _ = routing
        routed = (x.float() @ layer.w13_weight).sum(-1, keepdim=True)
        gate = (weights.float() * (ids.float() + layer.w2_weight[0])).sum(
            -1, keepdim=True
        )
        return (act @ shared_w) * shared_scale + routed * gate


def _moe():
    moe = object.__new__(MiniMaxM3MoE)
    torch.nn.Module.__init__(moe)
    moe.gate = _Gate()
    moe.e_score_correction_bias = _p(E)
    moe.shared_experts = _Shared()
    moe.experts = torch.nn.Module()
    routed = torch.nn.Module()
    routed.w13_weight, routed.w2_weight = _p(H, 2), _p(2)
    routed.quant_method = _RoutedMethod(moe.e_score_correction_bias)
    moe.experts.routed_experts = routed
    return moe


def _rows(t):
    return torch.ones(t, H, dtype=torch.float8_e4m3fn), torch.ones(t, 1)


@pytest.fixture
def moe(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(MiniMaxM3MoE, "_shared_in_combine", lambda self, n: True)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_E4M3_SHARED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SP_E4M3_LHS", False, raising=False)
    return _moe()


def _served(moe):
    return lambda q, scale: moe((q, scale))


def _local_route(moe):
    def fn(q, scale):
        decide = moe.route_rows((q, scale))
        return moe((q, scale), routing=decide)

    return fn


def test_local_route_reads_parameters_in_served_order(moe):
    assert_same_placeholders(
        {"served": _served(moe), "local_route": _local_route(moe)}, _rows
    )


def test_eager_decision_is_caught(moe):
    def eager(q, scale):
        decided = moe.route_rows((q, scale))()
        return moe((q, scale), routing=lambda: decided)

    with pytest.raises(AssertionError, match="placeholder lists differ"):
        assert_same_placeholders({"served": _served(moe), "eager": eager}, _rows)
