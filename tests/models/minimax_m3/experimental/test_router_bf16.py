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
"""MiniMaxM3MoE._router_logits with and without the bf16 router copy (mega_moe_opts=gate_bf16).

On TPU the f32 matmul at default precision rounds both operands to bf16, so the copy keeps the served bits (checked
on TPU by the Kernel A microbench, router_bits.py). On CPU the f32 matmul is exact, so the bitwise check here holds
for a weight that is bf16-representable, and a perturbed copy is the fault it must catch."""

import pytest
import torch

moe_mod = pytest.importorskip("vllm_torchtpu.models.minimax_m3.experimental.moe")
mega_moe = pytest.importorskip("vllm_torchtpu.models.minimax_m3.experimental.mega_moe")

H, E = 256, 16


class _Gate(torch.nn.Module):
    """GateLinear tier 6 on CPU: x in f32, F.linear, (out, None)."""

    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return torch.nn.functional.linear(x.to(torch.float32), self.weight), None


class _Moe:
    _router_logits = moe_mod.MiniMaxM3MoE._router_logits

    def __init__(self, w):
        self.gate = _Gate(w)


def _w(exact=True):
    w = torch.randn(E, H, generator=torch.Generator().manual_seed(0)) / H**0.5
    return w.to(torch.bfloat16).to(torch.float32) if exact else w


def test_no_copy_is_the_gate_call():
    m = _Moe(_w())
    x = torch.randn(8, H).to(torch.bfloat16)
    assert torch.equal(m._router_logits(x), m.gate(x)[0])
    assert m.gate.calls == 2  # the flag-off path is GateLinear itself


def test_copy_keeps_the_bits():
    m = _Moe(_w())
    x = torch.randn(24, H).to(torch.bfloat16)
    want = m.gate(x)[0]
    mega_moe.persist_bf16_router(m)
    assert m.gate._buffers[moe_mod.ROUTER_BF16].dtype == torch.bfloat16
    calls = m.gate.calls
    got = m._router_logits(x)
    assert m.gate.calls == calls  # the copy path does not read the f32 weight
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert mega_moe.router_weight(m) is m.gate._buffers[moe_mod.ROUTER_BF16]


def test_perturbed_copy_is_caught():
    m = _Moe(_w())
    x = torch.randn(8, H).to(torch.bfloat16)
    want = m.gate(x)[0]
    mega_moe.persist_bf16_router(m)
    buf = m.gate._buffers[moe_mod.ROUTER_BF16]
    buf[3, 5] = buf[3, 5] * 2 + 0.5
    assert not torch.equal(m._router_logits(x), want)
