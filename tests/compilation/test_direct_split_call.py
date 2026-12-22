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
"""The direct call of a single-partition split executable passes the same
arguments to the partition's runner and returns the same objects as
torch_tpu's own path."""

import operator

import pytest
import torch
from torch.fx._lazy_graph_module import _LazyGraphModule
from torch_tpu._internal.compile import split_compiler as sc
from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
    TorchTpuCompiledExecutable,
)

from vllm_torchtpu.compilation import direct_split_call


def _executable(num_args, call_args, outputs, unwrap=False, lazy=False):
    """A split executable over one partition: `call_args` are the placeholder
    indices the partition takes, `outputs` the split graph's outputs as
    ("r", i) result items, ("a", j) placeholders or "x" the whole result."""
    calls = []

    def runner(args):
        calls.append(args)
        result = tuple(torch.full((1,), float(len(calls) * 10 + i)) for i in range(3))
        return (result,) if unwrap else result

    exe = TorchTpuCompiledExecutable.__new__(TorchTpuCompiledExecutable)
    exe._fast_runner = runner
    root = torch.nn.Module()
    root.submod_0 = sc._WrapperModule(exe, unwrap)
    graph = torch.fx.Graph()
    placeholders = [graph.placeholder(f"arg{i}") for i in range(num_args)]
    call = graph.call_module("submod_0", tuple(placeholders[i] for i in call_args))
    nodes = []
    for out in outputs:
        if out == "x":
            nodes.append(call)
        elif out[0] == "r":
            nodes.append(graph.call_function(operator.getitem, (call, out[1])))
        else:
            nodes.append(placeholders[out[1]])
    graph.output(nodes[0] if len(nodes) == 1 else tuple(nodes))
    gm = torch.fx.GraphModule(root, graph)
    if lazy:
        # What split_module builds: call machinery made at the first recompile.
        gm = _LazyGraphModule.from_graphmodule(gm)
    return sc._SplitCompiledExecutable(gm), calls


@pytest.fixture
def installed(monkeypatch):
    orig = sc._SplitCompiledExecutable.__call__
    monkeypatch.setattr(direct_split_call, "_INSTALLED", [False])
    direct_split_call.install()
    yield
    sc._SplitCompiledExecutable.__call__ = orig


@pytest.mark.parametrize(
    "num_args, call_args, outputs, unwrap",
    [
        (4, [0, 1, 2, 3], [("r", 0), ("r", 1), ("r", 2)], False),
        (4, [2, 0], [("r", 1), ("a", 3), ("r", 0)], False),
        (3, [0, 1, 2], [("r", 2)], False),
        (3, [0, 1, 2], ["x"], False),
        (3, [0, 1, 2], [("r", 0), ("r", 2)], True),
    ],
)
def test_direct_call_matches_torch_tpu_path(
    installed, num_args, call_args, outputs, unwrap
):
    split, calls = _executable(num_args, call_args, outputs, unwrap)
    args = [torch.full((1,), float(i)) for i in range(num_args)]
    stock = sc._SplitCompiledExecutable.__call__.__wrapped__
    # First call: torch_tpu's path, checked against the plan.
    first = split(args)
    plan = split.__dict__[direct_split_call._PLAN_ATTR]
    assert isinstance(plan, direct_split_call._Plan) and plan.checked
    assert len(calls) == 1
    # Later calls: the direct path, the same objects as torch_tpu's path.
    direct = split(args)
    assert len(calls) == 2
    assert calls[1] == tuple(args[i] for i in call_args)
    assert all(a is b for a, b in zip(calls[1], tuple(args[i] for i in call_args)))
    again = stock(split, args)
    assert len(calls) == 3
    shape = type(first)
    assert type(direct) is shape and type(again) is shape
    if shape is tuple and outputs != ["x"]:
        for d, s, o in zip(direct, again, outputs):
            if o[0] == "a":
                assert d is args[o[1]] and s is args[o[1]]
            else:
                assert torch.equal(d, torch.full((1,), 20.0 + o[1]))
                assert torch.equal(s, torch.full((1,), 30.0 + o[1]))


def test_a_lazy_split_graph_gets_a_plan(installed):
    split, calls = _executable(2, [0, 1], [("r", 0)], lazy=True)
    args = [torch.ones(1), torch.ones(1)]
    split(args)
    split(args)
    assert isinstance(
        split.__dict__[direct_split_call._PLAN_ATTR], direct_split_call._Plan
    )
    assert len(calls) == 2


def test_two_partitions_keep_torch_tpu_path(installed):
    split, calls = _executable(2, [0, 1], [("r", 0)])
    graph = split._split_gm.graph
    out = next(n for n in graph.nodes if n.op == "output")
    with graph.inserting_before(out):
        second = graph.call_module("submod_0", (next(iter(graph.nodes)),))
    out.args = ((out.args[0], second),)
    split._split_gm.recompile()
    split([torch.ones(1), torch.ones(1)])
    plan = split.__dict__[direct_split_call._PLAN_ATTR]
    assert plan == "2 partitions"


def test_a_forward_hook_takes_torch_tpu_path(installed):
    split, calls = _executable(2, [0, 1], [("r", 0)])
    args = [torch.ones(1), torch.ones(1)]
    split(args)
    split(args)
    seen = []
    handle = split._split_gm.submod_0.register_forward_hook(lambda *a: seen.append(1))
    try:
        split(args)
    finally:
        handle.remove()
    assert seen == [1]
    assert len(calls) == 3


def test_install_refuses_other_torch_tpu_sources(monkeypatch):
    monkeypatch.setattr(direct_split_call, "_INSTALLED", [False])
    monkeypatch.setitem(
        direct_split_call._SOURCES, "_WrapperModule.forward", "0000000000000000"
    )
    orig = sc._SplitCompiledExecutable.__call__
    with pytest.raises(RuntimeError, match="_WrapperModule.forward"):
        direct_split_call.install()
    assert sc._SplitCompiledExecutable.__call__ is orig


def test_a_failed_first_call_check_raises(installed, monkeypatch):
    split, calls = _executable(2, [0, 1], [("r", 0)])
    args = [torch.ones(1), torch.ones(1)]
    monkeypatch.setattr(direct_split_call, "_output", lambda *a: object())
    with pytest.raises(RuntimeError, match="outputs differ"):
        split(args)


def test_the_registry_entry_follows_the_option(monkeypatch):
    from types import SimpleNamespace

    installs = []
    monkeypatch.setattr(direct_split_call, "install", lambda: installs.append(1))

    def config(**section):
        return SimpleNamespace(additional_config={"tpu_compile": section})

    assert direct_split_call.install_if_enabled(None) is False
    assert direct_split_call.install_if_enabled(config()) is False
    assert direct_split_call.install_if_enabled(config(direct_split_call=True))
    assert installs == [1]
