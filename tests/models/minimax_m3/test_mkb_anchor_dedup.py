# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_ANCHOR_DEDUP: the MoE layers share one _experts_start tensor (one graph input instead of one
per layer) and the anchor leaves out the f32 router weight of a layer whose bf16 router copy every trace reads."""

import pytest
import torch

from tests.models.minimax_m3.test_mkb_plans import _Layer, _site
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16


class _Gate(torch.nn.Module):
    def __init__(self, bf16):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(8, 4), requires_grad=False)
        if bf16:
            self.register_buffer(ROUTER_BF16, self.weight.detach().to(torch.bfloat16), persistent=False)


class _MoeLayer(_Layer):
    def __init__(self, bf16, start=16):
        super().__init__()
        moe = torch.nn.Module()
        moe.gate = _Gate(bf16)
        moe.experts = torch.nn.Module()
        moe.experts.routed_experts = torch.nn.Module()
        moe.experts.routed_experts.register_buffer("_experts_start", torch.tensor(start, dtype=torch.int32),
                                                   persistent=False)
        self.block_sparse_moe = moe


class _Group:
    ranks = [0]


_GROUP = _Group()


@pytest.fixture
def model(monkeypatch):
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: _GROUP)
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: None)
    monkeypatch.setattr(mkb_layout, "_STACKS", {})
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", raising=False)
    layers = [_MoeLayer(bf16=i < 2) for i in range(5)]  # 2 "Kernel A" layers with the bf16 router copy, 3 EP
    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList(layers)
    plan = mb.Plan(first=0, sites=[_site(i, ly) for i, ly in enumerate(layers)], mesh=None, axis="x", n=8,
                   mode="full", stack=())
    m.__dict__[mb.PLAN_ATTR] = plan
    return m, plan, layers


def _starts(layers):
    return [ly.block_sparse_moe.experts.routed_experts._experts_start for ly in layers]


def test_share_experts_start_same_values_one_object(model):
    m, plan, layers = model
    before = [t.clone() for t in _starts(layers)]
    assert mb.share_experts_start(layers) == 5
    after = _starts(layers)
    assert all(t is after[0] for t in after)
    assert all(torch.equal(a, b) for a, b in zip(after, before))
    assert mb.share_experts_start(layers) == 5  # idempotent


def test_share_keeps_a_different_value(model):
    m, plan, layers = model
    odd = _MoeLayer(bf16=False, start=32)
    mb.share_experts_start(layers + [odd])
    assert _starts([odd])[0] is not _starts(layers)[0] and int(_starts([odd])[0]) == 32


def _ids(ts):
    return [id(t) for t in ts]


def test_anchor_drops_only_unread_f32_router_and_dedups_start(model, monkeypatch):
    m, plan, layers = model
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_ANCHOR_DEDUP", raising=False)
    full = mb._anchor_operands(m, plan)
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_ANCHOR_DEDUP", "1")
    mb.share_experts_start(layers)
    ops = mb._anchor_operands(m, plan)
    gates = [ly.block_sparse_moe.gate.weight for ly in layers]
    assert id(gates[0]) not in _ids(ops) and id(gates[1]) not in _ids(ops)  # bf16 copy read instead
    assert all(id(g) in _ids(ops) for g in gates[2:])  # EP layers: the served router reads f32
    assert all(id(getattr(ly.block_sparse_moe.gate, ROUTER_BF16)) in _ids(ops) for ly in layers[:2])
    # 2 router weights left out, 5 starts -> 1
    assert len(full) - len(ops) == 2 + 4
    # deterministic (every trace builds the same list)
    assert _ids(mb._anchor_operands(m, plan)) == _ids(ops)


def test_anchor_dedup_traces_under_dynamo(model, monkeypatch):
    m, plan, layers = model
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_ANCHOR_DEDUP", "1")
    mb.share_experts_start(layers)
    eager = len(mb._anchor_operands(m, plan))
    torch._dynamo.reset()
    f = torch.compile(lambda x: x + len(mb._anchor_operands(m, plan)), backend="eager", fullgraph=True,
                      dynamic=False)
    assert int(f(torch.zeros(1)).item()) == eager


def test_dynamo_lifts_a_shared_buffer_once():
    """Why sharing the object is enough: one placeholder for a tensor reached through several modules."""
    t = torch.ones((), dtype=torch.int32)
    mods = torch.nn.ModuleList(torch.nn.Module() for _ in range(3))
    for md in mods:
        md.register_buffer("_experts_start", t, persistent=False)
    seen = []

    def backend(gm, ex):
        seen.append(sum(1 for n in gm.graph.nodes if n.op == "placeholder"))
        return gm.forward

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mods = mods

        def forward(self, x):
            return x + sum(md._experts_start for md in self.mods)

    torch._dynamo.reset()
    torch.compile(_M(), backend=backend, fullgraph=True)(torch.zeros(1))
    assert seen == [2]  # x + the one shared buffer
