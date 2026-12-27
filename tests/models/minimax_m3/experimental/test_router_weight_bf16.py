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
"""router_weight_bf16: the MoE gate weight stored in bf16."""

import pytest
import torch
from torch import nn

from vllm_torchtpu.models.minimax_m3.experimental.moe import MiniMaxM3MoE


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


class _Gate(nn.Module):
    """GateLinear's contract: f32 logits of bf16 rows, as (logits, bias)."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return nn.functional.linear(x.float(), self.weight.float()), None


def _moe(weight: torch.Tensor) -> MiniMaxM3MoE:
    moe = MiniMaxM3MoE.__new__(MiniMaxM3MoE)
    nn.Module.__init__(moe)
    moe.gate = _Gate(weight)
    return moe


def test_bf16_router_weight_gives_the_bf16_rounded_logits():
    torch.manual_seed(0)
    weight = 0.05 * torch.randn(16, 256)
    x = torch.randn(24, 256).to(torch.bfloat16)
    moe = _moe(weight.clone())
    moe.gate.weight.weight_loader = loader = object()
    moe.store_router_weight_bf16()
    assert moe.gate.weight.dtype == torch.bfloat16
    assert moe.gate.weight.weight_loader is loader
    logits = moe.router_logits(x)
    assert logits.dtype == torch.float32
    # The bf16-rounded weight, widened (on TPU, the logits the default-precision
    # dot gives the f32 weight; this CPU test does not check that part).
    expected = nn.functional.linear(x.float(), weight.to(torch.bfloat16).float())
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_f32_router_weight_takes_the_gate():
    weight = torch.randn(16, 256)
    x = torch.randn(4, 256).to(torch.bfloat16)
    moe = _moe(weight.clone())
    torch.testing.assert_close(moe.router_logits(x), moe.gate(x)[0], rtol=0, atol=0)
