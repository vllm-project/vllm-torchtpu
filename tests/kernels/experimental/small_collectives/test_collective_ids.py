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
"""The small collectives' barrier ids are their own.

A Pallas kernel's ``collective_id`` picks its barrier semaphore, and kernels
compiled with the same id in one program share it, so one kernel's barrier
could count another's signals. The small all-reduce and reduce-scatter stand
in for the communicator's collectives in a MoE model's forward, beside
whichever MoE kernel that forward runs, so their ids must differ from each
other and from every barrier id written anywhere else in the package.
"""

import ast
import functools
from pathlib import Path

import pytest

import vllm_torchtpu
from vllm_torchtpu.kernels.experimental.small_collectives import (
    all_reduce,
    reduce_scatter,
)

pytestmark = pytest.mark.cpu_test

SRC = Path(vllm_torchtpu.__file__).parent
SMALL_COLLECTIVES = SRC / "kernels" / "experimental" / "small_collectives"


def _int_literals(node):
    """The integers ``node`` can evaluate to: a literal, or either side of a
    conditional expression."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _int_literals(node.body) + _int_literals(node.orelse)
    return []


def _ids_in(tree):
    """(id, line) for each integer barrier id in ``tree``: a constant whose
    name contains ``COLLECTIVE_ID``, a ``collective_id=`` argument, or a
    ``collective_id`` parameter's default."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if node.value is not None and any("COLLECTIVE_ID" in n for n in names):
                yield from ((v, node.lineno) for v in _int_literals(node.value))
        elif isinstance(node, ast.keyword) and node.arg == "collective_id":
            yield from ((v, node.value.lineno) for v in _int_literals(node.value))
        elif isinstance(node, ast.arguments):
            positional = node.posonlyargs + node.args
            pairs = list(
                zip(positional[len(positional) - len(node.defaults) :], node.defaults)
            )
            pairs += [(a, d) for a, d in zip(node.kwonlyargs, node.kw_defaults) if d]
            for arg, default in pairs:
                if arg.arg == "collective_id":
                    yield from ((v, default.lineno) for v in _int_literals(default))


@functools.cache
def _ids_elsewhere():
    """{id: [file:line, ...]} for the barrier ids outside the small
    collectives."""
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        if SMALL_COLLECTIVES in path.parents:
            continue
        for value, line in _ids_in(ast.parse(path.read_text(), str(path))):
            found.setdefault(value, []).append(f"{path.relative_to(SRC)}:{line}")
    return found


def test_the_scan_sees_the_moe_kernels_ids():
    """Positive control: the ids of fused MoE v2's kernel and route plan."""
    from vllm_torchtpu.kernels.fused_moe.v2 import kernel, route_plan

    found = _ids_elsewhere()
    assert kernel.COLLECTIVE_ID in found
    assert route_plan.ROUTE_PLAN_COLLECTIVE_ID in found


@pytest.mark.parametrize(
    "module", [all_reduce, reduce_scatter], ids=["all_reduce", "reduce_scatter"]
)
def test_a_small_collective_shares_no_barrier_id(module):
    found = _ids_elsewhere()
    assert module.COLLECTIVE_ID not in found, found.get(module.COLLECTIVE_ID)


def test_the_small_collectives_hold_different_ids():
    assert all_reduce.COLLECTIVE_ID != reduce_scatter.COLLECTIVE_ID
