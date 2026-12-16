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
"""sp_local_shared.prepare(): every rank's shard of the shared expert's
weights replicated in the layout the local shared expert reads (its math:
test_sp_local_shared_math.py)."""

import types

import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.models.minimax_m3 import sp_local_shared, sp_o_proj

TP = 8


def _linear(w: torch.Tensor, scale: torch.Tensor, kind: str) -> nn.Module:
    layer = nn.Module()
    layer.weight = nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale = nn.Parameter(scale.clone(), requires_grad=False)
    setattr(layer, WEIGHT_FLIPPED_ATTR, True)
    setattr(layer, sp_local_shared.PREPARE_ATTR, kind)
    return layer


def _prepare_on(rank, shards, kind, monkeypatch):
    """prepare() of rank ``rank``'s shard, with the TP host gather replaced by
    the stack of every rank's tensor (in prepare's call order)."""
    group = types.SimpleNamespace(rank_in_group=rank)
    monkeypatch.setattr(sp_local_shared, "get_tp_group", lambda: group)
    weights = [w for w, _ in shards]
    scales = [s for _, s in shards]
    if kind == "row":
        common = torch.stack([s.float() for s in scales]).amax(dim=0)
        weights = [(w.float() * (s.float() / common)).to(w.dtype) for w, s in shards]
    calls = iter(
        [
            torch.stack([s.float() for s in scales]),
            torch.stack([w.view(torch.int32) for w in weights]),
        ]
    )
    monkeypatch.setattr(sp_o_proj, "_all_gather_cpu", lambda t: next(calls))
    layer = _linear(*shards[rank], kind)
    sp_local_shared.prepare(layer)
    return layer


@pytest.mark.parametrize("rank", [0, 5])
def test_prepare_rotates_blocks_to_this_rank(rank, monkeypatch):
    rng = np.random.default_rng(rank)
    shards = [
        (
            torch.tensor(rng.standard_normal((32, 16)) * 50).to(torch.float8_e4m3fn),
            torch.tensor(2.0 ** rng.integers(-12, -8, (16,))).to(torch.bfloat16),
        )
        for _ in range(TP)
    ]
    order = [(rank + j) % TP for j in range(TP)]

    gate_up = _prepare_on(rank, shards, "column", monkeypatch)
    assert gate_up.weight.shape == (TP, 32, 16)
    assert gate_up.weight_scale.shape == (TP, 16)
    for j, o in enumerate(order):
        assert torch.equal(
            gate_up.weight[j].view(torch.uint8), shards[o][0].view(torch.uint8)
        )
        assert torch.equal(gate_up.weight_scale[j], shards[o][1])
    # Every other path reads this rank's own shard and scale.
    assert torch.equal(
        sp_o_proj.local_weight(gate_up).view(torch.uint8),
        shards[rank][0].view(torch.uint8),
    )
    assert torch.equal(sp_local_shared.local_scale(gate_up), shards[rank][1])

    down = _prepare_on(rank, shards, "row", monkeypatch)
    common = torch.stack([s.float() for _, s in shards]).amax(dim=0)
    assert down.weight.shape == (TP, 32, 16) and down.weight_scale.shape == (16,)
    assert torch.equal(down.weight_scale.float(), common)
    for j, o in enumerate(order):
        w, s = shards[o]
        np.testing.assert_array_equal(
            down.weight[j].float().numpy() * common.numpy(),
            (w.float() * (s.float() / common)).to(w.dtype).float().numpy()
            * common.numpy(),
        )
