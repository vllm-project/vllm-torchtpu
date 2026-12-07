# SPDX-License-Identifier: Apache-2.0
"""A router-ordered expert layout: DeepseekV41MoE loads its router rows in slot
order (expert_placement.router_order), so the router scores slot ids."""

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_torchtpu.layers.adapter.quantization.deepseek_v41 import (
    permute_router_at_load,
)

pytestmark = pytest.mark.cpu_test

ORDER = (7, 0, 5, 2, 1, 6, 3, 4)


def _param(t):
    return torch.nn.Parameter(t, requires_grad=False)


def _gate(experts=8, hidden=16, hash_rows=0, bias_vl=False):
    gate = torch.nn.Module()
    gate.weight = _param(torch.zeros(experts, hidden))
    gate.e_score_correction_bias = _param(torch.zeros(experts))
    gate.bias_vl = _param(torch.zeros(experts)) if bias_vl else None
    gate.tid2eid = (
        _param(torch.zeros(hash_rows, 2, dtype=torch.int32)) if hash_rows else None
    )
    return gate


def _load(param, value):
    getattr(param, "weight_loader", default_weight_loader)(param, value)


def test_router_rows_load_in_slot_order_and_pick_the_same_experts():
    gate = _gate(bias_vl=True)
    permute_router_at_load(gate, ORDER)
    w, b, vl = torch.randn(8, 16), torch.randn(8), torch.randn(8)
    _load(gate.weight, w)
    _load(gate.e_score_correction_bias, b)
    _load(gate.bias_vl, vl)
    assert torch.equal(gate.weight.data, w[list(ORDER)])
    assert torch.equal(gate.bias_vl.data, vl[list(ORDER)])
    x = torch.randn(32, 16)
    scores = torch.sqrt(F.softplus(x @ w.T)) + b
    slot_scores = (
        torch.sqrt(F.softplus(x @ gate.weight.data.T)) + gate.e_score_correction_bias
    )
    ids, slots = scores.topk(6), slot_scores.topk(6)
    # Same scores in the same order; each slot holds the expert picked there.
    assert torch.equal(slots.values, ids.values)
    assert torch.equal(torch.tensor(ORDER)[slots.indices], ids.indices)


def test_hash_table_ids_become_the_slots_holding_them():
    gate = _gate(hash_rows=3)
    permute_router_at_load(gate, ORDER)
    ids = torch.tensor([[7, 0], [5, 2], [1, 6]], dtype=torch.int32)
    _load(gate.tid2eid, ids)
    assert gate.tid2eid.dtype == torch.int32
    assert torch.equal(torch.tensor(ORDER)[gate.tid2eid.data.long()], ids.long())


def test_an_order_that_is_not_a_permutation_is_refused():
    with pytest.raises(ValueError, match="exactly once"):
        permute_router_at_load(_gate(), (0, 0, 1, 2, 3, 4, 5, 6))
