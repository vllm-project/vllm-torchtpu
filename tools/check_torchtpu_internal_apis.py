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
"""Fail when new internal or deprecated TorchTPU APIs or env vars are added.

This is a ratchet, not a wall. ``tools/torchtpu_internal_apis_baseline.txt``
records the usages that already existed, so existing ones stay put until
migrated, while any newly added usage fails the hook. Migrating a usage means
shrinking the baseline; the hook checks for stale entries too, so the baseline
cannot drift upward silently.

It checks four categories across code, comments, docstrings, scripts, and docs
so internal TorchTPU symbols are not exposed anywhere in the repository:

1. ``torch_tpu._internal`` references (AST imports + text mentions in comments,
   docstrings, string mocks, and docs).
2. Private ``torch.tpu._*`` attribute accesses, imports, and text mentions
   (ignoring dunder attributes like ``__name__`` or ``__file__``).
3. Deprecated ``torch.tpu.*`` aliases superseded by ``torch.accelerator.*``
   or ``torch.tpu.distributed.*`` (e.g. ``synchronize``, ``current_device``,
   ``set_device``, ``empty_cache``, ``device_count``, ``is_available``).
4. ``TORCH_TPU_INTERNAL_*`` environment variable references (across code,
   comments, docstrings, shell scripts, YAML manifests, and Markdown docs).

Run directly to see the current state:

    tools/check_torchtpu_internal_apis.py            # check
    tools/check_torchtpu_internal_apis.py --update   # rewrite the baseline
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import os
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE_PATH = REPO_ROOT / "tools" / "torchtpu_internal_apis_baseline.txt"

EXCLUDES = frozenset(
    {
        ".pyrefly-baseline.json",
        ".pyrefly-baseline-full.json",
        "tests/tools/test_check_torchtpu_internal_apis.py",
        "tools/check_torchtpu_internal_apis.py",
        "tools/torchtpu_internal_apis_baseline.txt",
    }
)
SKIP_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
    }
)

_INTERNAL_PREFIX = "torch_tpu._internal"
_INTERNAL_ENV_RE = re.compile(r"\bTORCH_TPU_INTERNAL_[A-Z0-9_]+\b")
_INTERNAL_MOD_RE = re.compile(r"\btorch_tpu\._internal(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_TORCH_TPU_ATTR_RE = re.compile(r"\btorch\.tpu\.([A-Za-z_][A-Za-z0-9_]*)")

# Deprecated torch.tpu.* aliases superseded by torch.accelerator.* (or
# torch.tpu.distributed.*) in torch_tpu >= 0.2.0.
DEPRECATED_TORCH_TPU_ATTRS = frozenset(
    {
        "current_device",
        "current_stream",
        "device",
        "device_count",
        "empty_cache",
        "get_rng_state",
        "initial_seed",
        "is_available",
        "set_device",
        "set_stream",
        "synchronize",
        "topology_aware_mesh",
    }
)


def _is_private_non_dunder(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _is_disallowed_torch_tpu_attr(name: str) -> bool:
    return _is_private_non_dunder(name) or name in DEPRECATED_TORCH_TPU_ATTRS


def _attr_path(node: ast.AST) -> tuple[str, ...]:
    """Return dotted attribute chain for ``a.b.c`` as ``("a", "b", "c")``."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    else:
        return ()
    return tuple(reversed(parts))


def _scan_python_ast(source: str, filename: str) -> set[str]:
    """Extract internal/deprecated TorchTPU symbols from Python AST."""
    tree = ast.parse(source, filename=filename)
    found: set[str] = set()

    torch_aliases: set[str] = set()
    tpu_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                bound = alias.asname or name.split(".", 1)[0]
                if name == "torch":
                    torch_aliases.add(bound)
                elif name == "torch.tpu" and alias.asname:
                    tpu_aliases.add(alias.asname)
                elif name == "torch.tpu":
                    torch_aliases.add("torch")

                if name == _INTERNAL_PREFIX or name.startswith(f"{_INTERNAL_PREFIX}."):
                    found.add(name)

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch":
                for alias in node.names:
                    if alias.name == "tpu":
                        tpu_aliases.add(alias.asname or "tpu")
            elif mod == "torch_tpu":
                for alias in node.names:
                    if alias.name == "_internal":
                        found.add(_INTERNAL_PREFIX)
            elif mod == _INTERNAL_PREFIX or mod.startswith(f"{_INTERNAL_PREFIX}."):
                for alias in node.names:
                    found.add(f"{mod}.{alias.name}")
            elif mod == "torch.tpu":
                for alias in node.names:
                    if _is_disallowed_torch_tpu_attr(alias.name):
                        found.add(f"{mod}.{alias.name}")
            elif mod.startswith("torch.tpu."):
                for alias in node.names:
                    if _is_private_non_dunder(alias.name):
                        found.add(f"{mod}.{alias.name}")

    if torch_aliases or tpu_aliases:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            path = _attr_path(node)
            if (
                len(path) == 3
                and path[0] in torch_aliases
                and path[1] == "tpu"
                and _is_disallowed_torch_tpu_attr(path[2])
            ):
                found.add(f"torch.tpu.{path[2]}")
            elif (
                len(path) == 2
                and path[0] in tpu_aliases
                and _is_disallowed_torch_tpu_attr(path[1])
            ):
                found.add(f"torch.tpu.{path[1]}")

    return found


def _scan_text(source: str, existing: set[str]) -> set[str]:
    """Scan raw text (including comments/docstrings/docs) for internal symbols."""
    found: set[str] = set()
    found.update(_INTERNAL_ENV_RE.findall(source))
    for attr in _TORCH_TPU_ATTR_RE.findall(source):
        if _is_disallowed_torch_tpu_attr(attr):
            found.add(f"torch.tpu.{attr}")
    for mod in _INTERNAL_MOD_RE.findall(source):
        # Avoid duplicating a prefix already captured more specifically by AST
        # (e.g. `from torch_tpu._internal.pallas import jax_op`).
        prefix = f"{mod}."
        if not any(s == mod or s.startswith(prefix) for s in existing):
            found.add(mod)
    return found


def find_usages(root: pathlib.Path | None = None) -> list[str]:
    """Return sorted ``relpath:symbol`` entries across the entire repo."""
    repo_root = (root or REPO_ROOT).resolve()
    baseline_resolved = BASELINE_PATH.resolve()
    found: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in filenames:
            path = pathlib.Path(dirpath) / filename
            rel_posix = path.relative_to(repo_root).as_posix()
            if rel_posix in EXCLUDES or path.resolve() == baseline_resolved:
                continue

            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            symbols: set[str] = set()
            if path.suffix == ".py":
                with contextlib.suppress(SyntaxError):
                    symbols.update(_scan_python_ast(text, str(path)))
            symbols.update(_scan_text(text, symbols))

            for symbol in symbols:
                found.add(f"{rel_posix}:{symbol}")

    return sorted(found)


def load_baseline() -> list[str]:
    if not BASELINE_PATH.exists():
        return []
    return sorted(
        line.strip()
        for line in BASELINE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def write_baseline(entries: list[str]) -> None:
    header = (
        "# Internal/deprecated TorchTPU API and env var usages, "
        "as of the last update.\n"
        "# Generated by tools/check_torchtpu_internal_apis.py --update.\n"
        "# Shrink this file as usages are migrated to public torch.tpu / "
        "torch.accelerator APIs; never grow it.\n"
    )
    body = "\n".join(entries) + ("\n" if entries else "")
    BASELINE_PATH.write_text(header + body, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help="rewrite the baseline from the current tree",
    )
    # pre-commit passes the staged filenames; this hook always scans the
    # configured repo paths, so accept and ignore them.
    parser.add_argument("filenames", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    found = find_usages()
    if args.update:
        write_baseline(found)
        print(f"baseline updated: {len(found)} entries")
        return 0

    baseline = load_baseline()
    added = sorted(set(found) - set(baseline))
    removed = sorted(set(baseline) - set(found))

    if added:
        print("New internal or deprecated TorchTPU API or env var usages found:\n")
        for entry in added:
            path, _, symbol = entry.rpartition(":")
            print(f"  {path}  uses {symbol}")
        print(
            "\nUse the public `torch.tpu` / `torch.accelerator` API or public "
            "env var name instead.\n"
            "If no public equivalent exists yet, run "
            "`tools/check_torchtpu_internal_apis.py --update` and explain why "
            "in the PR description."
        )
        return 1

    if removed:
        print("These baseline entries no longer exist (nice):\n")
        for entry in removed:
            print(f"  {entry}")
        print(
            "\nRun `tools/check_torchtpu_internal_apis.py --update` to shrink "
            "the baseline, and commit it."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
