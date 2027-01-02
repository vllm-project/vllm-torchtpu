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
"""The MSA layers' DCP rank and DCP-group buffers
(TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS) trace the same graph on every
rank: at TP8 / DCP2, TP0 (rank 0, group 0) and TP3 (rank 1, group 1) must not
lift the two buffers as one graph input."""

import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental.attention import (
    _dcp_lane_tensor,
    _dcp_rank_tensor,
)

TP, DCP = 8, 2


class _Layer(torch.nn.Module):
    def __init__(self, rank: int, lane: int) -> None:
        super().__init__()
        # As MiniMaxM3Attention registers them (one shared object per value).
        self.register_buffer("dcp_rank", _dcp_rank_tensor(rank, "cpu"), False)
        self.register_buffer("dcp_lane", _dcp_lane_tensor(lane, "cpu"), False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ops/msa.py consumes dcp_lane on every step the same way.
        return x + (self.dcp_rank + self.dcp_lane * 0)


class _Model(torch.nn.Module):
    def __init__(self, rank: int, lane: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer(rank, lane) for _ in range(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _placeholders(rank: int, lane: int) -> list[str]:
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm

    torch._dynamo.reset()
    model = _Model(rank, lane)
    out = torch.compile(model, backend=backend, dynamic=False)(
        torch.zeros(4, dtype=torch.int32)
    )
    assert torch.equal(out, torch.full((4,), 3 * rank, dtype=torch.int32))
    assert len(graphs) == 1
    return [n.name for n in graphs[0].graph.nodes if n.op == "placeholder"]


def test_lane_never_aliases_rank():
    for v in range(4):
        assert _dcp_lane_tensor(v, "cpu") is not _dcp_rank_tensor(v, "cpu")
        assert _dcp_lane_tensor(v, "cpu") is _dcp_lane_tensor(v, "cpu")


@pytest.mark.parametrize("tp_rank", range(TP))
def test_every_rank_traces_the_same_inputs(tp_rank):
    expected = _placeholders(1, 0)  # TP1: rank 1, group 0
    got = _placeholders(tp_rank % DCP, tp_rank // DCP)
    assert got == expected
    assert len(got) == 3  # dcp_rank, dcp_lane, x (shared across layers)
