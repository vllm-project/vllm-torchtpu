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
"""MiniMax-M3 SP local routing (TPU_MINIMAX_M3_SP_LOCAL_ROUTE), on CPU.

Runs the threaded TP harness of test_sp_mode.py with MoE layers on the
TensorCore-combine path (a stand-in for the combine and the routed experts'
routing methods). Each rank routes its own shard and all-gathers the
routing; routing is row-local, so the step must give the gathered-rows
routing's result bit for bit.
"""

import types

import pytest
import torch

pytest.importorskip("torch_tpu")

from tests.models.minimax_m3 import test_sp_mode as base  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce  # noqa: E402
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MoE  # noqa: E402

TOPK = 2


class _Gate:
    """GateLinear's call and buffers: f32 router logits."""

    def __init__(self, seed):
        self._buffers: dict = {}
        self.w = base._randn((base.H, 8), (*seed, "router"), base.H**-0.5)

    def __call__(self, x):
        return x.float() @ self.w, None


class _RoutedMethod:
    """The routed experts' split routing: biased sigmoid top-k, then the
    physical ids (a fixed permutation of the logical ones)."""

    def __init__(self, seed):
        self.bias = base._randn(8, (*seed, "bias"), 0.1)
        self.rows_routed: list[int] = []

    def route_select(self, layer, x, router_logits):
        self.rows_routed.append(x.shape[0])
        scores = torch.sigmoid(router_logits.float())
        _, ids = torch.topk(scores + self.bias, TOPK, dim=-1)
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True)
        return weights.to(torch.bfloat16), ids.to(torch.int32), False

    def route_physical(self, layer, weights, ids, padding_done):
        return weights, (ids * 3 + 1) % 8, ids


def _combine(self, hidden_states, router_logits, rows=None, routed_rows=None,
             routing=None):
    """Stand-in for the TensorCore combine: the rank's routed partial from
    the routing (made here from the logits unless given)."""
    qm = self.experts.routed_experts.quant_method
    routing = (
        qm.route_select(None, hidden_states, router_logits)
        if routing is None
        else routing()
    )
    weights, ids, _ = qm.route_physical(None, *routing)
    gate = (weights.float() * (ids.float() + 1.0)).sum(-1, keepdim=True)
    e = self.experts
    return (torch.tanh(hidden_states @ e.a).float() * gate).to(torch.bfloat16) @ e.b


def _moe(seed, rank, tp):
    moe = object.__new__(MiniMaxM3MoE)
    torch.nn.Module.__init__(moe)
    moe.gate = _Gate(seed)
    moe.experts = base._Experts(seed, rank, tp)
    moe.experts.routed_experts = types.SimpleNamespace(quant_method=_RoutedMethod(seed))
    return moe


@pytest.fixture(name="tp")
def tp_fixture(monkeypatch):
    monkeypatch.setattr(base, "_moe", _moe)
    monkeypatch.setattr(MiniMaxM3MoE, "_shared_in_combine", lambda self, n: True)
    monkeypatch.setattr(MiniMaxM3MoE, "_forward_shared_in_combine", _combine)
    tp = base._install_tp(monkeypatch)
    monkeypatch.setattr(pallas_all_reduce, "tp_all_gather", tp.all_gather)
    return tp


def _run(tp, monkeypatch, local_route):
    base._set_env(monkeypatch, **base._TARGET)
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_SP_LOCAL_ROUTE", local_route, raising=False
    )
    tp.calls.clear()
    outs, models = base._forward(tp, monkeypatch, "full")
    routed = [
        n
        for layer in models[0].layers
        if layer.is_moe_layer
        for n in layer.block_sparse_moe.experts.routed_experts.quant_method.rows_routed
    ]
    return outs, list(tp.calls), routed


def test_local_route_same_bits(tp, monkeypatch):
    want, calls_off, routed_off = _run(tp, monkeypatch, False)
    got, calls_on, routed_on = _run(tp, monkeypatch, True)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=0, atol=0)
    # Two MoE layers: the gathered rows routed once each, or each rank's shard.
    assert routed_off == [base.T] * 2
    assert routed_on == [base.T // base.TP] * 2
    # Per MoE layer, the routing weights and ids are all-gathered beside the rows.
    extra = [c for c in calls_on if c in ("ag:torch.bfloat16", "ag:torch.int32")]
    base_extra = [c for c in calls_off if c in ("ag:torch.bfloat16", "ag:torch.int32")]
    assert extra.count("ag:torch.int32") - base_extra.count("ag:torch.int32") == 2
    assert extra.count("ag:torch.bfloat16") - base_extra.count("ag:torch.bfloat16") == 2


def test_local_route_off_without_combine_path(tp, monkeypatch):
    # Not the TensorCore-combine path: the MoE routes the gathered rows itself.
    monkeypatch.setattr(MiniMaxM3MoE, "_shared_in_combine", lambda self, n: False)
    want, calls_off, _ = _run(tp, monkeypatch, False)
    got, calls_on, routed = _run(tp, monkeypatch, True)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=0, atol=0)
    assert routed == [] and calls_on == calls_off
