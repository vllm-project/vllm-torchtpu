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
"""Unit tests for the minimal qwen4_exp AST linter rules (Q4L001-Q4L006)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "qwen4_exp_lint_under_test", Path(__file__).with_name("lint.py")
)
assert _SPEC is not None
assert _SPEC.loader is not None
_LINT = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _LINT
_SPEC.loader.exec_module(_LINT)


def _lint_src(tmp_path: Path, rel_path: str, code: str) -> list[str]:
    file_path = tmp_path / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(code, encoding="utf-8")
    return [f.code for f in _LINT.lint_source_file(file_path, tmp_path)]


def _lint_test(tmp_path: Path, rel_path: str, code: str) -> list[str]:
    file_path = tmp_path / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(code, encoding="utf-8")
    return [f.code for f in _LINT.lint_test_file(file_path)]


def test_q4l001_jax_op_location_and_hashed_name(tmp_path: Path) -> None:
    valid = (
        '@pallas.jax_op(hashed_op_name("pallas::qwen4_exp_demo", kernel))\n'
        "def _op(x: object) -> object:\n"
        "    return x\n"
    )
    assert _lint_src(tmp_path, "adapter/ok.py", valid) == []
    assert _lint_src(tmp_path, "ops/bad_tier.py", valid) == ["Q4L001"]

    var_valid = (
        '_NAME = hashed_op_name("pallas::qwen4_exp_demo", kernel)\n'
        "@pallas.jax_op(_NAME)\n"
        "def _op(x: object) -> object:\n"
        "    return x\n"
    )
    assert _lint_src(tmp_path, "adapter/var_ok.py", var_valid) == []

    literal = '@pallas.jax_op("pallas::qwen4_exp_demo")\ndef _op() -> None:\n    pass\n'
    assert _lint_src(tmp_path, "adapter/lit.py", literal) == ["Q4L001"]

    bad_prefix = (
        '@pallas.jax_op(hashed_op_name("pallas::other", kernel))\n'
        "def _op() -> None:\n"
        "    pass\n"
    )
    assert _lint_src(tmp_path, "adapter/prefix.py", bad_prefix) == ["Q4L001"]


def test_q4l002_blocks_try_except(tmp_path: Path) -> None:
    code = (
        "def f() -> None:\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert _lint_src(tmp_path, "ops/try_bad.py", code) == ["Q4L002"]


def test_q4l003_blocks_hasattr_and_default_getattr(tmp_path: Path) -> None:
    code = (
        "def f(x: object) -> object:\n"
        '    _ = hasattr(x, "a")\n'
        '    return getattr(x, "a", None)\n'
    )
    assert _lint_src(tmp_path, "ops/probe.py", code) == ["Q4L003", "Q4L003"]
    assert _lint_src(tmp_path, "ops/ok.py", 'getattr(object(), "a")\n') == []


def test_q4l004_keeps_ops_stateless(tmp_path: Path) -> None:
    code = (
        "class Bad(nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        self.p = Parameter(None)\n"
        "        self.register_buffer('b', None)\n"
    )
    assert _lint_src(tmp_path, "ops/bad.py", code) == ["Q4L004", "Q4L004", "Q4L004"]
    assert _lint_src(tmp_path, "layers/ok.py", code) == []


@pytest.mark.parametrize("method", ["item", "tolist", "cpu", "numpy"])
def test_q4l005_blocks_host_sync_in_forward(tmp_path: Path, method: str) -> None:
    bad = (
        "class L:\n"
        "    def forward(self, x: object) -> object:\n"
        f"        return x.{method}()\n"
    )
    assert _lint_src(tmp_path, "layers/a.py", bad) == ["Q4L005"]
    assert _lint_src(tmp_path, "model.py", bad) == ["Q4L005"]

    ok = (
        "class L:\n"
        "    def load_weights(self, x: object) -> object:\n"
        f"        return x.{method}()\n"
    )
    assert _lint_src(tmp_path, "layers/b.py", ok) == []


def test_q4l006_bare_pyrefly_ignore_and_rationale(tmp_path: Path) -> None:
    bare = "x = 1  # pyrefly: ignore\n"
    assert _lint_src(tmp_path, "ops/bare.py", bare) == ["Q4L006"]
    assert _lint_test(tmp_path, "test_bare.py", bare) == ["Q4L006"]

    no_reason = "x = 1  # noqa: SLF001\ny = 2  # pyrefly: ignore[missing-attribute]\n"
    assert _lint_src(tmp_path, "ops/no_reason.py", no_reason) == ["Q4L006", "Q4L006"]
    assert _lint_test(tmp_path, "test_ok.py", no_reason) == []

    with_reason = (
        "x = 1  # noqa: SLF001 -- upstream exposes private buffer\n"
        "# Upstream exposes KV scales on private buffers.\n"
        "a = 1  # noqa: SLF001\n"
        "b = 2  # noqa: SLF001\n"
    )
    assert _lint_src(tmp_path, "ops/reason_ok.py", with_reason) == []


def test_check_types_excludes_experimental_and_alibaba(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    def fake_run(
        name: str, args: list[str], cwd: Path, env: dict[str, str] | None = None
    ) -> int:
        del cwd, env
        assert name == "pyrefly"
        seen.append(args)
        return 0

    monkeypatch.setattr(_LINT, "_run_tool", fake_run)
    assert _LINT.main(["--check-types"]) == 0
    assert len(seen) == 1
    assert not any("/experimental/" in arg or "/alibaba/" in arg for arg in seen[0])
    assert any(arg.endswith("/model.py") for arg in seen[0])
