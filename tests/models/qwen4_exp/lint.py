#!/usr/bin/env python3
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
"""Minimal AST, import-contract, and strict-type linter for core qwen4_exp.

Checks only the six invariants Ruff, import-linter, and Pyrefly cannot express:
  Q4L001  jax_op lives in adapter/ and uses hashed_op_name("pallas::qwen4_exp_...").
  Q4L002  No try/except in core src/.
  Q4L003  No hasattr() or 3-arg getattr() in core src/.
  Q4L004  ops/ stays stateless (no nn.Module or Parameter/buffer calls).
  Q4L005  No .item()/.tolist()/.cpu()/.numpy() in model/mtp/layers forward().
  Q4L006  No bare '# pyrefly: ignore' and require rationale on src/ ignores.
"""

from __future__ import annotations

import argparse
import ast
import io
import os
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

_EXCLUDED = frozenset({"experimental", "alibaba", "__pycache__"})
_SRC_REL = Path("src/vllm_torchtpu/models/qwen4_exp")
_TESTS_REL = Path("tests/models/qwen4_exp")
_OP_PREFIX = "pallas::qwen4_exp_"
_STATE_CALLS = frozenset({"Parameter", "register_buffer", "register_parameter"})
_HOST_SYNC_ATTRS = frozenset({"item", "tolist", "cpu", "numpy"})
_BARE_PYREFLY_RE = re.compile(r"#\s*pyrefly:\s*ignore\b(?!\[[^\]]+\])")
_SUPPRESS_RE = re.compile(
    r"#\s*(?:noqa\s*:\s*[A-Z0-9,\s]+|pyrefly:\s*ignore\[[^\]]+\])(.*)$"
)


@dataclass(frozen=True)
class Finding:
    """Single lint violation anchored to a file and line."""

    path: Path
    line: int
    code: str
    message: str


def find_repo_root(start: Path | None = None) -> Path:
    """Locates the repository root containing ``pyproject.toml``."""
    cur = (start or Path(__file__)).resolve()
    cur = cur.parent if cur.is_file() else cur
    for root in (cur, *cur.parents):
        if (root / "pyproject.toml").is_file() and (root / _SRC_REL).is_dir():
            return root
    msg = f"Could not locate vllm-torchtpu repo root from {cur}"
    raise FileNotFoundError(msg)


def _iter_py(root: Path) -> list[Path]:
    return [
        p
        for p in sorted(root.rglob("*.py"))
        if not any(part in _EXCLUDED for part in p.relative_to(root).parts)
    ]


def _call_name(node: ast.expr) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    return (
        fn.id
        if isinstance(fn, ast.Name)
        else fn.attr
        if isinstance(fn, ast.Attribute)
        else None
    )


def _base_str(call: ast.Call) -> str | None:
    expr = next((kw.value for kw in call.keywords if kw.arg == "base"), None)
    expr = call.args[0] if expr is None and call.args else expr
    return (
        expr.value
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str)
        else None
    )


def _check_jax_op(path: Path, rel: Path, tree: ast.Module) -> list[Finding]:
    hashed = {
        n.targets[0].id: n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Call)
        and _call_name(n.value) == "hashed_op_name"
    }
    out: list[Finding] = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or _call_name(n) != "jax_op":
            continue
        if rel.parts[0] != "adapter":
            out.append(Finding(path, n.lineno, "Q4L001", "jax_op belongs in adapter/."))
        arg = (
            n.args[0]
            if n.args
            else next((kw.value for kw in n.keywords if kw.arg == "name"), None)
        )
        hcall = (
            arg
            if isinstance(arg, ast.Call) and _call_name(arg) == "hashed_op_name"
            else hashed.get(arg.id)
            if isinstance(arg, ast.Name)
            else None
        )
        if hcall is None:
            out.append(
                Finding(path, n.lineno, "Q4L001", "jax_op must use hashed_op_name().")
            )
        elif not (_base_str(hcall) or "").startswith(_OP_PREFIX):
            out.append(
                Finding(path, n.lineno, "Q4L001", f"base must start with {_OP_PREFIX}.")
            )
    return out


def _check_try_and_probing(path: Path, tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Try, ast.TryStar)):
            out.append(Finding(path, n.lineno, "Q4L002", "try/except is disallowed."))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "hasattr":
                out.append(Finding(path, n.lineno, "Q4L003", "Avoid hasattr()."))
            elif n.func.id == "getattr" and (
                len(n.args) >= 3 or any(kw.arg == "default" for kw in n.keywords)
            ):
                out.append(
                    Finding(path, n.lineno, "Q4L003", "Avoid getattr() with default.")
                )
    return out


def _check_ops_stateless(path: Path, rel: Path, tree: ast.Module) -> list[Finding]:
    if rel.parts[0] != "ops":
        return []
    out: list[Finding] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef):
            out.extend(
                Finding(path, n.lineno, "Q4L004", f"Module '{n.name}' -> layers/.")
                for b in n.bases
                if (isinstance(b, ast.Name) and b.id == "Module")
                or (isinstance(b, ast.Attribute) and b.attr == "Module")
            )
        elif isinstance(n, ast.Call) and (name := _call_name(n)) in _STATE_CALLS:
            out.append(Finding(path, n.lineno, "Q4L004", f"'{name}' -> layers/."))
    return out


def _check_forward_host_sync(path: Path, rel: Path, tree: ast.Module) -> list[Finding]:
    if rel not in (Path("model.py"), Path("mtp.py")) and rel.parts[0] != "layers":
        return []
    return [
        Finding(path, c.lineno, "Q4L005", f".{c.func.attr}() in forward() syncs host.")
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
        for m in cls.body
        if isinstance(m, ast.FunctionDef) and m.name == "forward"
        for c in ast.walk(m)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and c.func.attr in _HOST_SYNC_ATTRS
    ]


def _has_reason_above(lines: list[str], lineno: int) -> bool:
    for idx in range(lineno - 2, -1, -1):
        s = lines[idx].strip()
        if s.startswith("#"):
            return True
        if not _SUPPRESS_RE.search(s):
            return False
    return False


def _check_suppressions(
    path: Path, source: str, *, require_rationale: bool
) -> list[Finding]:
    out: list[Finding] = []
    lines = source.splitlines()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        lineno, text = tok.start[0], tok.string
        if _BARE_PYREFLY_RE.search(text):
            out.append(
                Finding(path, lineno, "Q4L006", "Use '# pyrefly: ignore[code]'.")
            )
        if not require_rationale:
            continue
        m = _SUPPRESS_RE.search(text)
        if m and not m.group(1).strip(" -:#") and not _has_reason_above(lines, lineno):
            out.append(Finding(path, lineno, "Q4L006", "Suppression needs a reason."))
    return out


def lint_source_file(path: Path, src_root: Path) -> list[Finding]:
    """Runs core ``qwen4_exp`` AST checks on a single source file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    rel = path.relative_to(src_root)
    return [
        *_check_jax_op(path, rel, tree),
        *_check_try_and_probing(path, tree),
        *_check_ops_stateless(path, rel, tree),
        *_check_forward_host_sync(path, rel, tree),
        *_check_suppressions(path, source, require_rationale=True),
    ]


def lint_test_file(path: Path) -> list[Finding]:
    """Runs bare-pyrefly-ignore checks on a core ``qwen4_exp`` test file."""
    src = path.read_text(encoding="utf-8")
    return _check_suppressions(path, src, require_rationale=False)


def _run_tool(
    name: str, args: list[str], cwd: Path, env: dict[str, str] | None = None
) -> int:
    exe = Path(sys.executable).with_name(name)
    if not exe.is_file():
        msg = f"{name} not found at {exe}; run via pre-commit."
        raise FileNotFoundError(msg)
    return subprocess.run([str(exe), *args], cwd=cwd, env=env, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on clean pass and 1 on any violation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--check-types", action="store_true")
    args = parser.parse_args(argv)
    root = find_repo_root()
    src_root = root / _SRC_REL
    findings = [
        *(f for p in _iter_py(src_root) for f in lint_source_file(p, src_root)),
        *(f for p in _iter_py(root / _TESTS_REL) for f in lint_test_file(p)),
    ]
    for f in sorted(findings, key=lambda x: (str(x.path), x.line, x.code)):
        print(f"{f.path.relative_to(root)}:{f.line}: {f.code} {f.message}")

    rc = int(bool(findings))
    if args.check_imports:
        src_str, prev = str(root / "src"), os.environ.get("PYTHONPATH")
        env = {
            **os.environ,
            "PYTHONPATH": f"{src_str}{os.pathsep}{prev}" if prev else src_str,
        }
        il_args = ["--no-cache", "--no-logo", str(src_root / ".importlinter")]
        rc |= _run_tool("lint-imports", il_args, root, env=env)
    if args.check_types:
        pf_args = [
            "check",
            f"--config={src_root / 'pyrefly.toml'}",
            "--output-format=min-text",
            # Explicit paths override pyrefly.toml's project-excludes, so list
            # the core files (same scope as the AST checks) instead of the dir.
            *(str(p.relative_to(root)) for p in _iter_py(src_root)),
            str(_TESTS_REL / "lint.py"),
        ]
        rc |= _run_tool("pyrefly", pf_args, root)
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
