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
"""Half-expert units: the table checks, the unit slot map, the checkpoint
halves each rank loads, and the routing chain's native unit map."""

import json
import os
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter import moe_half_experts as mhe

E, EP, SLOTS = 128, 8, 2
L = E // EP


def _entry(seed=0):
    rng = np.random.default_rng(seed)
    while True:
        b = rng.permutation(E)
        if all(b[p] // L != p // L for p in range(E)):
            break
    rep = []
    for r in range(EP):
        cand = [u for u in range(2 * E) if u // (2 * L) != r and u not in rep]
        rep += [int(u) for u in rng.choice(cand, 2 * SLOTS, replace=False)]
    return {"b": b.tolist(), "rep": rep}


def test_units_cover_every_half_once():
    half = mhe.build_plan(_entry(), E, EP, SLOTS)
    expert = half.unit_expert()
    assert sorted(expert) == sorted(list(range(E)) * 2)
    for p in range(E):
        assert half.a_unit(p) // (2 * L) == p // L
        assert half.b_unit(p) // (2 * L) != p // L
        natives = [
            r
            for r in range(EP)
            for h in (0, 1)
            for s in half.local_slots(r, p, h)
            if s < 2 * L
        ]
        assert sorted(natives) == sorted([p // L, half.b[p] // L])


def test_bad_tables_raise():
    entry = _entry()
    same_rank = dict(entry, b=list(range(E)))
    with pytest.raises(ValueError, match="own rank"):
        mhe.build_plan(same_rank, E, EP, SLOTS)
    home = dict(entry, rep=[0] + entry["rep"][1:])  # unit 0 copied onto rank 0
    with pytest.raises(ValueError):
        mhe.build_plan(home, E, EP, SLOTS)


def test_half_of_slices_intermediate_columns():
    w1 = torch.arange(8 * 3).view(8, 3)  # [I, K/2]
    w2 = torch.arange(3 * 8).view(3, 8)  # [K, I/2]
    assert torch.equal(mhe.half_of(w1, "w1", 1), w1[4:])
    assert torch.equal(mhe.half_of(w1, "w3", 0), w1[:4])
    assert torch.equal(mhe.half_of(w2, "w2", 1), w2[:, 4:])
    scalar = torch.tensor(2.0)
    assert mhe.half_of(scalar, "w1", 1) is scalar


def _loaded_slots(half, rank):
    """Slots and values the wrapped loader writes on ``rank``, per expert."""
    calls = []
    param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    layer = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(ep_rank=rank),
        named_parameters=lambda recurse=False: [("w13_weight", param)],
    )

    def orig(param, w, name, shard_id, expert_id, return_success=False):
        slot = layer._map_global_expert_id_to_local_expert_id(0)
        calls.append((slot, float(w[0, 0])))
        return True

    param.weight_loader = orig
    layer.__dict__["_half_plan"] = half
    assert mhe.wrap_weight_loaders(layer)
    out = {}
    for p in range(E):
        w = torch.full((16, 4), float(p))
        w[8:] += 0.5  # second half of the intermediate rows
        calls.clear()
        param.weight_loader(param, w, "w13_weight", "w1", p)
        out[p] = set(calls)
    return out


def test_loader_writes_each_half_to_its_slots():
    half = mhe.build_plan(_entry(1), E, EP, SLOTS)
    for rank in (0, 5):
        written = {}
        for p, got in _loaded_slots(half, rank).items():
            exp = {
                (s, p + 0.5 * h) for h in (0, 1) for s in half.local_slots(rank, p, h)
            }
            assert got == exp
            for s, _ in exp:
                written[s] = written.get(s, 0) + 1
        # every local unit slot is written exactly once
        assert sorted(written) == list(range(half.units.slots_total))
        assert set(written.values()) == {1}


def test_native_units_map():
    half = mhe.build_plan(_entry(2), E, EP, SLOTS)
    layer = types.SimpleNamespace(_rx_moves=mhe.moves_table(half))
    layer.__dict__["_half_plan"] = half
    ids = torch.tensor([[3, 77, -1, 120]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.25, 0.0, 0.25]])
    phys, w2 = mhe.to_native_units(layer, ids, w)
    plan = half.units
    for k, p in enumerate(ids[0].tolist()):
        if p < 0:
            assert phys[0, k] == -1 and phys[0, k + 4] == -1
            continue
        for h, col in ((0, k), (1, k + 4)):
            u = half.unit(p, h)
            assert phys[0, col] == u // plan.local_native * plan.slots_total + u % (
                plan.local_native
            )
    assert torch.equal(w2, torch.cat([w, w], 1))


def test_builtin_table_matches_redundant_copies():
    d = os.path.join(os.path.dirname(mhe.__file__), "moe_placements")
    with open(os.path.join(d, "minimax_m31_agentx_perm_r6_h2.json")) as f:
        table = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    with open(os.path.join(d, "minimax_m31_agentx_perm_r6_rx2.json")) as f:
        whole = json.load(f)
    assert len(table) == 57
    for key, entry in table.items():
        half = mhe.build_plan(entry, E, EP, SLOTS)
        expert = half.unit_expert()
        for i, u in enumerate(half.units.rep_logical):
            r, j = divmod(i, 2 * SLOTS)
            assert expert[u] == whole[key]["rep"][r * SLOTS + j // 2]
