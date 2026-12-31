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
"""Hy4-Flash parameter banks: fewer forward inputs, the same forward."""

import torch
from torch import nn

from vllm_torchtpu.models.hy_v4_flash.param_bank import bank_small_tensors, stacked


class _Norm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim).normal_(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class _Layer(nn.Module):
    def __init__(self, dim: int, gate: int) -> None:
        super().__init__()
        self.norm = _Norm(dim)
        self.gate = nn.Parameter(torch.empty(gate).normal_(), requires_grad=False)
        self.register_buffer("freq", torch.rand(8), persistent=False)
        self.bias = nn.Parameter(torch.empty(256).normal_(), requires_grad=False)
        self.proj = nn.Parameter(torch.empty(dim, 300).normal_(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x) * self.gate.sum() + self.freq.mean() + self.bias.mean()
        return (x @ self.proj)[:, : x.shape[1]]


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Layer 2's gate has its own shape: it keeps its parameter.
        self.layers = nn.ModuleList(_Layer(64, 3 if i == 2 else 4) for i in range(5))
        self.final = _Norm(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.final(x)


def _inputs_and_output(model: nn.Module, x: torch.Tensor):
    counts = []

    def backend(gm, example_inputs):
        counts.append(sum(node.op == "placeholder" for node in gm.graph.nodes))
        return gm

    torch._dynamo.reset()
    with torch.no_grad():
        out = torch.compile(model, backend=backend, fullgraph=True)(x)
    return counts[0], out


def _seeded_model(seed: int) -> _Model:
    # Seed only the CPU generator the parameters draw from.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return _Model()


def test_banks_cut_the_inputs_and_keep_the_output():
    gen = torch.Generator().manual_seed(0)
    model = _seeded_model(0)
    x = torch.randn(3, 64, generator=gen)
    before, want = _inputs_and_output(model, x)

    # Norm weights, freqs and biases (5 each) and the four same-shape gates.
    assert bank_small_tensors(model) == 19
    after, got = _inputs_and_output(model, x)

    assert torch.equal(got, want)
    # 19 tensors become 4 stacks.
    assert before - after == 19 - 4
    assert "weight" in model.final._parameters
    assert "gate" in model.layers[2]._parameters
    assert "gate" not in model.layers[0]._parameters
    assert all("proj" in layer._parameters for layer in model.layers)


def test_other_instances_of_a_banked_class_keep_their_tensors():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        model = _Model()
        bank_small_tensors(model)
        fresh = _Norm(64)
    assert type(model.layers[0].norm) is not _Norm
    assert type(fresh) is _Norm
    assert "weight" in fresh._parameters
    x = torch.ones(2, 64)
    torch.testing.assert_close(fresh(x), x * fresh.weight)


def test_stacked_gives_each_tensor_its_stack_and_index():
    model = _seeded_model(2)

    def entries(model):
        for layer in model.layers:
            yield from (
                (layer.norm, "weight"),
                (layer, "gate"),
                (layer, "freq"),
                (layer, "bias"),
            )

    want = [getattr(module, name).clone() for module, name in entries(model)]
    bank_small_tensors(model)
    for (module, name), tensor in zip(entries(model), want):
        stack, index = stacked(module, name)
        if module is model.layers[2] and name == "gate":
            # Its own shape: a stack of one column.
            assert (stack.shape, index) == ((3, 1), 0)
            assert torch.equal(stack[:, 0], tensor)
        elif tensor.numel() < 128:
            # Short vectors (norm weights of 64, gates, freqs) stack as columns.
            assert stack.shape == (len(tensor), 4 if name == "gate" else 5)
            assert torch.equal(stack[:, index], tensor), (name, index)
        else:
            assert stack.shape == (5, len(tensor))
            assert torch.equal(stack[index], tensor), (name, index)
    # An unbanked longer vector is a stack of one row.
    model.final.weight = nn.Parameter(torch.ones(256), requires_grad=False)
    stack, index = stacked(model.final, "weight")
    assert (stack.shape, index) == ((1, 256), 0)
