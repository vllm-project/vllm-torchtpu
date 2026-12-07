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
"""Every possibly non-blocking host-to-device upload of the Qwen3.8 runner and
adapter counts for FENCE_SKIP (runner/l6_fskip.py).

An unmarked upload from a staging tensor could let the fence that protects it
be skipped while the copy is in flight. The scan requires a
``_l6_fskip.S.n += 1`` statement before each upload in an enclosing block (a
preceding sibling statement that contains one also counts).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import vllm_torchtpu

SRC = Path(vllm_torchtpu.__file__).resolve().parent
FILES = (
    "models/qwen4_exp/experimental/runner/runner.py",
    "models/qwen4_exp/experimental/inputs.py",
)


def _is_mark(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Attribute)
        and node.target.attr == "n"
        and ast.unparse(node.target.value) == "_l6_fskip.S"
    )


def _contains_mark(node: ast.AST) -> bool:
    return any(_is_mark(n) for n in ast.walk(node))


def _is_upload(call: ast.Call) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in ("to", "copy_"):
        return False
    nb = next((k for k in call.keywords if k.arg == "non_blocking"), None)
    if nb is None or (isinstance(nb.value, ast.Constant) and nb.value.value is False):
        return False
    if call.func.attr == "to":
        dev = call.args[0] if call.args else None
        if isinstance(dev, ast.Constant) and dev.value == "cpu":
            return False  # device-to-host
    return True


def _unmarked(path: Path) -> list[int]:
    tree = ast.parse(path.read_text())
    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    bad = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _is_upload(node)):
            continue
        marked = False
        cur: ast.AST = node
        while cur in parent and not marked:
            up = parent[cur]
            for field in ("body", "orelse", "finalbody"):
                stmts = getattr(up, field, None)
                if isinstance(stmts, list) and cur in stmts:
                    i = stmts.index(cur)
                    marked = any(_contains_mark(s) for s in stmts[:i])
                    break
            if isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef)):
                break
            cur = up
        if not marked:
            bad.append(node.lineno)
    return bad


@pytest.mark.parametrize("rel", FILES)
def test_every_upload_is_marked(rel):
    assert _unmarked(SRC / rel) == []


def test_scan_finds_an_unmarked_upload(tmp_path):
    f = tmp_path / "m.py"
    f.write_text(
        "def ok(x, d):\n"
        "    _l6_fskip.S.n += 1\n"
        "    return x.to(d, non_blocking=True)\n"
        "def d2h(x):\n"
        "    return x.to('cpu', non_blocking=True)\n"
        "def bad(x, d):\n"
        "    y = x.to(d, non_blocking=True)\n"
        "    _l6_fskip.S.n += 1\n"
        "    return y\n"
    )
    assert _unmarked(f) == [7]
