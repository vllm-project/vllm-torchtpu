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
"""Routed-expert placement: which slot each checkpoint expert loads into.

Expert parallelism gives rank r the contiguous slots [r * E / EP, (r + 1) *
E / EP). A placement relabels the experts of a layer: checkpoint expert e
loads into slot ``placement[layer][e]``, and the layer's gate rows and
routing bias are permuted the same way, so the router picks the same experts
(as slot ids) and the layer computes the same sum. Only which rank holds
which expert changes: a placement built from measured routing counts can
even out the ranks' per-layer load, which every layer's expert-parallel
combine waits on.
"""

import json

import torch

from vllm_torchtpu.models.minimax_m3.expert_placements import PLACEMENTS


def load(spec: str, num_experts: int) -> dict[int, list[int]]:
    """``{layer index: slot of each checkpoint expert}`` for `spec`: the name
    of a shipped placement (expert_placements.PLACEMENTS) or the path of a
    JSON file ``{"layers": {"<layer>": [slots]}}``; {} for ""."""
    if not spec:
        return {}
    if spec in PLACEMENTS:
        layers = PLACEMENTS[spec]
    else:
        with open(spec) as f:
            layers = json.load(f)["layers"]
    out = {}
    for layer, slots in layers.items():
        if sorted(slots) != list(range(num_experts)):
            raise ValueError(
                f"expert placement {spec}: layer {layer} is not a permutation"
            )
        out[int(layer)] = list(slots)
    return out


def permute_rows(param: torch.Tensor, slots: list[int]) -> None:
    """Row ``slots[e]`` of `param` takes checkpoint expert e's row, in place."""
    order = torch.empty(len(slots), dtype=torch.long)
    order[torch.tensor(slots)] = torch.arange(len(slots))
    param.data.copy_(param.data[order.to(param.device)])
