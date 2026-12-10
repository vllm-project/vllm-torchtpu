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
"""TPU_MINIMAX_M3_NORM_STACK (`norm_hoist.stack`): the hoisted Gemma norm
weights and q/k tables read from one stacked tensor per shape give the same
bits as the per-module buffers; the forward really reads the stack (a row
change is seen, a buffer change is not); and a compiled region lifts the
stack as one input, in the same position at every token count."""

import pytest
import torch
from torch import nn

from tests.utils.placeholder_signature import assert_same_placeholders, trace_placeholders


@pytest.fixture
def cpu_config():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


@pytest.fixture
def stack_on(monkeypatch):
    import vllm_torchtpu.envs as envs
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_STACK", True)
    monkeypatch.setattr(norm_hoist, "_STACKS", {})
    return norm_hoist


def _norm(hidden, seed):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    norm = GemmaRMSNorm(hidden, eps=1e-6)
    g = torch.Generator().manual_seed(seed)
    norm.weight.data = (torch.randn(hidden, generator=g) * 0.3).to(torch.bfloat16)
    return norm


def _root(seeds, hidden=256):
    root = nn.Module()
    root.norms = nn.ModuleList([_norm(hidden, s) for s in seeds])
    return root


def _bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("rows", [8, 96])
def test_stacked_norms_bitwise(cpu_config, stack_on, rows):
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)

    norm_hoist = stack_on
    seeds = (1, 2, 3)
    ref = _root(seeds)
    hot = _root(seeds)
    hot.odd = _norm(128, 9)  # a shape of its own: a stack of one is not made
    assert norm_hoist.hoist(hot) == 4
    assert len(norm_hoist._STACKS) == 1
    (key,) = norm_hoist._STACKS
    assert norm_hoist._STACKS[key].shape == (3, 256)
    assert norm_hoist._ROW not in hot.odd.__dict__
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, 256, generator=g).to(torch.bfloat16) * 3
    r = torch.randn(rows, 256, generator=g).to(torch.bfloat16)
    for a, b in zip(ref.norms, hot.norms):
        assert torch.equal(_bits(a(x)), _bits(b(x)))
        (o1, s1), (o2, s2) = a(x, r), b(x, r)
        assert torch.equal(_bits(o1), _bits(o2))
        assert torch.equal(_bits(s1), _bits(s2))
        assert torch.equal(norm_hoist.gemma_weight(b), a.weight.float() + 1.0)


def test_forward_reads_the_stack_not_the_buffer(cpu_config, stack_on):
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401

    norm_hoist = stack_on
    hot = _root((1, 2, 3))
    norm_hoist.hoist(hot)
    x = torch.randn(8, 256).to(torch.bfloat16)
    before = hot.norms[1](x)
    # Negative control: the per-module buffer is no longer read.
    hot.norms[1]._buffers[norm_hoist._WEIGHT].mul_(2.0)
    assert torch.equal(_bits(hot.norms[1](x)), _bits(before))
    # Positive control: its row of the stack is.
    (key,) = norm_hoist._STACKS
    norm_hoist._STACKS[key][1].mul_(2.0)
    assert not torch.equal(_bits(hot.norms[1](x)), _bits(before))
    # The other rows are untouched.
    assert torch.equal(norm_hoist._STACKS[key][0], hot.norms[0]._buffers[norm_hoist._WEIGHT])


def test_flag_off_keeps_buffers(cpu_config, monkeypatch):
    import vllm_torchtpu.envs as envs
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_STACK", False)
    monkeypatch.setattr(norm_hoist, "_STACKS", {})
    hot = _root((1, 2))
    norm_hoist.hoist(hot)
    assert norm_hoist._STACKS == {}
    assert norm_hoist.hoisted_weight(hot.norms[0]) is hot.norms[0]._buffers[norm_hoist._WEIGHT]


def test_qk_tables_stacked(stack_on):
    norm_hoist = stack_on
    root = nn.Module()
    root.attn = nn.ModuleList()
    tables = [torch.randn(11, 128) for _ in range(3)]
    for t in tables:
        m = nn.Module()
        m.register_buffer(norm_hoist.QK_TABLE, t.clone(), persistent=False)
        root.attn.append(m)
    assert norm_hoist.stack(root) == 3
    for m, t in zip(root.attn, tables):
        assert torch.equal(norm_hoist.qk_table(m), t)
    assert norm_hoist._STACKS[next(iter(norm_hoist._STACKS))].shape == (3, 11, 128)


def _forward(root):
    def fn(x):
        for n in root.norms:
            x = n(x)
        return x

    return fn


def test_stack_is_one_graph_input(cpu_config, monkeypatch):
    import vllm_torchtpu.envs as envs
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    def make_args(t):
        return (torch.randn(t, 256).to(torch.bfloat16),)

    counts = {}
    for on in (False, True):
        monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_STACK", on)
        monkeypatch.setattr(norm_hoist, "_STACKS", {})
        root = _root((1, 2, 3, 4))
        norm_hoist.hoist(root)
        (trace,) = trace_placeholders(_forward(root), make_args, (4,))
        counts[on] = sum(len(s) for s in trace.subgraphs)
        if on:  # same inputs, same order, at every bucket
            assert_same_placeholders({"stacked": _forward(root)}, make_args, (4, 8, 16))
    # 4 per-norm buffers -> one stack (other inputs unchanged).
    assert counts[False] - counts[True] == 3, counts
