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
"""TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS: the DCP-lane buffer is never the
DCP-rank buffer, so every TP rank traces the same graph inputs.

Both buffers are shared per value across the MSA layers. With one cache for
both, the lane of a rank whose lane equals its DCP rank (TP ranks 0 and 3 at
TP 8 / DCP 2) was the rank tensor itself; Dynamo lifts one tensor as one
graph input, so those ranks traced one input fewer than the others.
"""

import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import attention


@pytest.mark.parametrize("tp,dcp", [(8, 2), (8, 4)])
def test_lane_never_aliases_rank(tp, dcp):
    for tp_rank in range(tp):
        rank = attention._dcp_rank_tensor(tp_rank % dcp, "cpu")
        lane = attention._dcp_lane_tensor(tp_rank // dcp, "cpu")
        assert lane is not rank
        assert int(rank) == tp_rank % dcp and int(lane) == tp_rank // dcp
    # Still one tensor per value across layers (one graph input each).
    assert attention._dcp_lane_tensor(1, "cpu") is attention._dcp_lane_tensor(1, "cpu")


def _graph_inputs(rank: torch.Tensor, lane: torch.Tensor) -> int:
    """Placeholders Dynamo lifts for a module holding both buffers, used as
    the MSA op uses them (`dcp_rank + dcp_lane * 0`)."""

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("dcp_rank", rank, persistent=False)
            self.register_buffer("dcp_lane", lane, persistent=False)

        def forward(self, x):
            return x + (self.dcp_rank + self.dcp_lane * 0)

    seen = []

    def backend(gm, example_inputs):
        seen.append(sum(1 for n in gm.graph.nodes if n.op == "placeholder"))
        return gm

    torch._dynamo.reset()
    torch.compile(Layer(), backend=backend, fullgraph=True)(torch.zeros(1, dtype=torch.int32))
    return seen[0]


def test_every_rank_traces_the_same_inputs():
    # Lane 1 == DCP rank 1 (TP rank 3 at DCP 2) vs lane 0 != DCP rank 1 (TP rank 1).
    aliased = attention._dcp_rank_tensor(1, "cpu")
    assert _graph_inputs(aliased, aliased) == 2  # the old lane: one input fewer
    tp3 = _graph_inputs(attention._dcp_rank_tensor(1, "cpu"), attention._dcp_lane_tensor(1, "cpu"))
    tp1 = _graph_inputs(attention._dcp_rank_tensor(1, "cpu"), attention._dcp_lane_tensor(0, "cpu"))
    assert tp3 == tp1 == 3
