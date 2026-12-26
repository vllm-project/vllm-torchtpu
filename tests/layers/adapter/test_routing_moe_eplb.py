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
"""Host planning of routing_moe_eplb: swaps and their rounds."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter import routing_moe_eplb as eplb
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.routing_moe_eplb import (
    ROW_ATTR,
    STREAMS_ATTR,
    counted_operands,
    keep_counts,
    new_counts,
    permute_router,
    register_counts,
    router_expert_axis,
    schedule,
    swap_plan,
)

GROUPS, PER = 16, 32
MASKS = tuple(range(1, GROUPS))


def _run_rounds(slot_expert, slots, active):
    """What the device swap does: in round r group g takes the slot its
    partner g ^ mask sends, into the slot it sent."""
    se = slot_expert.copy()
    for r in range(len(slots)):
        mask = MASKS[r % len(MASKS)]
        new = se.copy()
        for g in range(GROUPS):
            p = g ^ mask
            assert active[r][g] == active[r][p]
            if active[r][g]:
                new[g * PER + slots[r][g]] = se[p * PER + slots[r][p]]
        se = new
    return se


@pytest.mark.parametrize("seed", range(20))
def test_rounds_apply_the_swaps_in_order(seed):
    rng = np.random.default_rng(seed)
    load = rng.gamma(0.4, 1.0, GROUPS * PER)
    swaps = swap_plan(load, GROUPS, max_swaps=48)
    slots, active = schedule(swaps, GROUPS, PER, MASKS)
    expect = np.arange(GROUPS * PER)
    for k1, k2 in swaps:
        expect[k1], expect[k2] = expect[k2], expect[k1]
    np.testing.assert_array_equal(
        _run_rounds(np.arange(GROUPS * PER), slots, active), expect
    )


def test_swaps_even_out_the_groups():
    rng = np.random.default_rng(0)
    load = rng.gamma(0.4, 1.0, GROUPS * PER)
    swaps = swap_plan(load, GROUPS, max_swaps=64)
    for k1, k2 in swaps:
        assert k1 // PER != k2 // PER
        load[k1], load[k2] = load[k2], load[k1]
    groups = load.reshape(GROUPS, PER).sum(1)
    assert groups.max() / groups.mean() <= 1.02


def test_swaps_even_out_both_kinds_of_step():
    rng = np.random.default_rng(1)
    # Comparable totals of slices streamed, as at AgentX's decode and prefill.
    load = np.stack(
        [rng.gamma(0.4, 1.0, GROUPS * PER), 2 * rng.gamma(0.2, 1.0, GROUPS * PER)]
    )
    swaps = swap_plan(load, GROUPS, max_swaps=400)
    for k1, k2 in swaps:
        load[:, [k1, k2]] = load[:, [k2, k1]]
    groups = load.reshape(2, GROUPS, PER).sum(2)
    ratio = groups.max(1) / groups.mean(1)
    assert (ratio < 1.1).all(), ratio


def test_balanced_load_needs_no_swap():
    assert swap_plan(np.ones(GROUPS * PER), GROUPS, max_swaps=8) == []
    slots, active = schedule([], GROUPS, PER, MASKS)
    assert slots.shape == (0, GROUPS) and active.shape == (0, GROUPS)


class _Gate(torch.nn.Module):
    def __init__(self, weight, flipped=False, bias=False):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        if flipped:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)

    def logits(self, x):
        flipped = getattr(self, WEIGHT_FLIPPED_ATTR, False)
        return x @ self.weight if flipped else x @ self.weight.T


@pytest.mark.parametrize("flipped", [False, True])
def test_router_logit_k_scores_the_expert_in_slot_k(flipped):
    experts, hidden = 8, 4
    weight = torch.randn(experts, hidden)
    gate = _Gate(weight.T.contiguous() if flipped else weight, flipped)
    x = torch.randn(3, hidden)
    before = gate.logits(x)
    order = torch.tensor([3, 1, 2, 0, 4, 7, 6, 5], dtype=torch.int32)
    axis = router_expert_axis(gate, experts)
    assert axis == (1 if flipped else 0)
    permute_router(gate, axis, order)
    torch.testing.assert_close(gate.logits(x), before[:, order.long()])


def test_router_with_a_bias_is_refused():
    with pytest.raises(ValueError, match="bias"):
        router_expert_axis(_Gate(torch.randn(4, 4), bias=True), 4)


def test_router_without_an_expert_axis_is_refused():
    # A flipped [hidden, experts] weight read as [experts, hidden].
    with pytest.raises(ValueError, match="no axis 0 of 8 experts"):
        router_expert_axis(_Gate(torch.randn(4, 8)), 8)


@pytest.mark.parametrize("rows", [1, 2])
def test_counts_round_trip_through_the_op(rows):
    """A balanced layer hands its counts and its first row in them to the op
    and stores what the op returns after its rows; any other layer passes
    nothing through."""
    layer = torch.nn.Module()
    layer.global_num_experts = 256
    assert counted_operands(layer) == ()
    out = torch.ones(3)
    assert keep_counts(layer, out) is out
    register_counts(layer, new_counts(256, "cpu"), 0)
    counts, row = counted_operands(layer)
    assert counts is getattr(layer, STREAMS_ATTR)
    assert row.dtype == torch.int32 and row.tolist() == [0]
    results = tuple(torch.full((3,), float(i)) for i in range(rows))
    got = keep_counts(layer, (*results, counts + 1))
    assert torch.equal(
        getattr(layer, STREAMS_ATTR), torch.ones(4, 128, dtype=torch.int32)
    )
    if rows == 1:
        assert got is results[0]
    else:
        assert got == results


def _entries(experts, models):
    """A balanced layer of `experts` per entry of `models` (its model)."""
    entries = []
    for model in models:
        layer = torch.nn.Module()
        layer.global_num_experts = experts
        layer.w13_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        register_counts(layer, new_counts(experts, "cpu"), 0)
        entries.append(
            eplb._Layer(
                layer=layer,
                gate=None,
                gate_axis=0,
                model=model,
                row=0,
                slot_expert=np.arange(experts),
                load=np.zeros((2, experts)),
                last_counts=np.zeros((2, experts), np.int64),
            )
        )
    return entries


def test_a_models_layers_share_one_counts_buffer(monkeypatch):
    """The ops thread one buffer through a model's forward: every balanced
    layer of a model counts in its own rows of the model's buffer."""
    entries = _entries(256, (0, 0, 0, 1))
    monkeypatch.setattr(eplb, "_layers", entries)
    eplb._share_counts()
    counts = [getattr(e.layer, STREAMS_ATTR) for e in entries]
    assert counts[0] is counts[1] is counts[2] and counts[3] is not counts[0]
    assert tuple(counts[0].shape) == (12, 128) and tuple(counts[3].shape) == (4, 128)
    assert [e.row for e in entries] == [0, 4, 8, 0]
    assert [int(getattr(e.layer, ROW_ATTR)) for e in entries] == [0, 4, 8, 0]


def test_counts_follow_their_experts_and_read_per_layer(monkeypatch):
    """_permute_counts renumbers only the moved layer's rows, both kinds;
    _read_counts reads each layer's [2, experts] from its rows."""
    experts = 256
    entries = _entries(experts, (0, 0, 0))
    monkeypatch.setattr(eplb, "_layers", entries)
    monkeypatch.setattr(eplb, "synchronize_tensors", lambda *a, **k: None)
    eplb._share_counts()
    counts = getattr(entries[0].layer, STREAMS_ATTR)
    counts.copy_(torch.arange(counts.numel(), dtype=torch.int32).view(counts.shape))
    before = eplb._read_counts()
    assert before.shape == (3, 2, experts)
    np.testing.assert_array_equal(before.reshape(-1), np.arange(counts.numel()))
    order = np.random.default_rng(3).permutation(experts)
    eplb._permute_counts([(entries[1], order)])
    after = eplb._read_counts()
    np.testing.assert_array_equal(after[[0, 2]], before[[0, 2]])
    np.testing.assert_array_equal(after[1], before[1][:, order])


def test_counts_rows_past_the_buffer_are_refused():
    layer = torch.nn.Module()
    layer.global_num_experts = 256
    register_counts(layer, new_counts(256, "cpu", layers=2), 4)
    for row in (6, 2):
        with pytest.raises(ValueError, match="buffer of 8 rows"):
            register_counts(layer, new_counts(256, "cpu", layers=2), row)
