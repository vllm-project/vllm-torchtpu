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
"""Fail when new internal TorchTPU APIs or env vars are introduced.

This is a lightweight, zero-dependency ratchet designed for pre-commit CI
across TorchTPU downstream repos (e.g. vllm-torchtpu, sglang-torchtpu).
It checks three high-precision categories:

1. ``torch_tpu._internal`` imports (AST on ``.py`` files):
   ``import torch_tpu._internal...``, ``from torch_tpu._internal... import X``,
   and ``from torch_tpu import _internal``.
2. Private ``torch.tpu._*`` attribute accesses and imports (AST on ``.py``
   files), ignoring dunder attributes like ``__name__`` or ``__file__``.
3. ``TORCH_TPU_INTERNAL_*`` environment variable references (regex on
   configured text/code extensions, skipping ``#`` comment lines).

Existing usages live in a sorted ``relpath:symbol`` baseline file (no line
numbers, so unrelated edits do not cause churn). Adding a new usage fails;
removing a migrated usage prompts running ``--update`` to shrink the baseline.

Examples:
    tools/check_torchtpu_internal_apis.py            # check
    tools/check_torchtpu_internal_apis.py --update   # rewrite the baseline
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fnmatch
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE_PATH = REPO_ROOT / "tools" / "torchtpu_internal_apis_baseline.txt"

# Repo-specific defaults (override via --paths / --exclude or edit these two
# tuples when porting to another downstream repo such as sglang-torchtpu).
DEFAULT_SCAN_PATHS = (
    "src",
    "tests",
    "tests_omni",
    "scripts",
    "examples",
)
DEFAULT_EXCLUDES = ("tests/tools/test_check_torchtpu_internal_apis.py",)
DEFAULT_ENV_EXTS = (".py", ".sh", ".yaml", ".yml")
DEFAULT_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)

_INTERNAL_PREFIX = "torch_tpu._internal"
_INTERNAL_ENV_RE = re.compile(r"\bTORCH_TPU_INTERNAL_[A-Z0-9_]+\b")


def _is_private_non_dunder(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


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
    """Extract internal TorchTPU symbols imported or accessed in Python AST."""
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
            elif mod == "torch.tpu" or mod.startswith("torch.tpu."):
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
                and _is_private_non_dunder(path[2])
            ):
                found.add(f"torch.tpu.{path[2]}")
            elif (
                len(path) == 2
                and path[0] in tpu_aliases
                and _is_private_non_dunder(path[1])
            ):
                found.add(f"torch.tpu.{path[1]}")

    return found


def _scan_internal_envs(source: str) -> set[str]:
    """Find ``TORCH_TPU_INTERNAL_*`` names outside ``#`` comment lines."""
    found: set[str] = set()
    for line in source.splitlines():
        if line.lstrip().startswith("#"):
            continue
        found.update(_INTERNAL_ENV_RE.findall(line))
    return found


def _is_excluded(rel_posix: str, excludes: tuple[str, ...]) -> bool:
    for pattern in excludes:
        if rel_posix == pattern or fnmatch.fnmatch(rel_posix, pattern):
            return True
    return False


def _iter_files(
    root: pathlib.Path,
    scan_paths: tuple[str, ...],
    excludes: tuple[str, ...],
    allowed_exts: frozenset[str],
    skip_resolved: frozenset[pathlib.Path],
) -> list[pathlib.Path]:
    targets = [root / p for p in scan_paths] if scan_paths else [root]
    files: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()

    for target in targets:
        if not target.exists():
            continue
        candidates = [target] if target.is_file() else target.rglob("*")
        for path in candidates:
            if not path.is_file():
                continue
            if path.suffix not in allowed_exts:
                continue
            resolved = path.resolve()
            if resolved in skip_resolved or resolved in seen:
                continue
            try:
                rel = path.relative_to(root)
            except ValueError:
                continue
            if any(part in DEFAULT_SKIP_DIRS for part in rel.parts[:-1]):
                continue
            if _is_excluded(rel.as_posix(), excludes):
                continue
            seen.add(resolved)
            files.append(path)

    return sorted(files)


def find_usages(
    root: pathlib.Path,
    scan_paths: tuple[str, ...] = (),
    excludes: tuple[str, ...] = (),
    env_exts: tuple[str, ...] = DEFAULT_ENV_EXTS,
    skip_resolved: frozenset[pathlib.Path] = frozenset(),
) -> list[str]:
    """Return sorted ``relpath:symbol`` entries across ``scan_paths``."""
    allowed_exts = frozenset({".py", *env_exts})
    env_ext_set = frozenset(env_exts)
    found: set[str] = set()

    for path in _iter_files(root, scan_paths, excludes, allowed_exts, skip_resolved):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        symbols: set[str] = set()
        if path.suffix == ".py":
            with contextlib.suppress(SyntaxError):
                symbols.update(_scan_python_ast(text, str(path)))
        if path.suffix in env_ext_set:
            symbols.update(_scan_internal_envs(text))

        for symbol in symbols:
            found.add(f"{rel}:{symbol}")

    return sorted(found)


def load_baseline(baseline_path: pathlib.Path) -> list[str]:
    if not baseline_path.exists():
        return []
    return sorted(
        line.strip()
        for line in baseline_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def write_baseline(baseline_path: pathlib.Path, entries: list[str]) -> None:
    header = (
        "# Internal TorchTPU API and env var usages, as of the last update.\n"
        "# Generated by tools/check_torchtpu_internal_apis.py --update.\n"
        "# Shrink this file as usages are migrated to public torch.tpu APIs; "
        "never grow it.\n"
    )
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(entries) + ("\n" if entries else "")
    baseline_path.write_text(header + body, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to parent of tools/).",
    )
    parser.add_argument(
        "--baseline",
        type=pathlib.Path,
        default=BASELINE_PATH,
        help="Baseline file path (relative to --root or absolute).",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        default=None,
        help="Paths relative to --root to scan (defaults to DEFAULT_SCAN_PATHS).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Relative path or glob pattern to exclude (repeatable).",
    )
    parser.add_argument(
        "--env-exts",
        default=",".join(DEFAULT_ENV_EXTS),
        help="Comma-separated file extensions to scan for TORCH_TPU_INTERNAL_*.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Rewrite the baseline file from the current tree.",
    )
    # pre-commit may pass filenames; this hook always scans the configured paths.
    parser.add_argument("filenames", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    baseline_path = (
        args.baseline if args.baseline.is_absolute() else (root / args.baseline)
    )
    scan_paths = tuple(args.paths) if args.paths is not None else DEFAULT_SCAN_PATHS
    excludes = tuple(args.exclude) if args.exclude is not None else DEFAULT_EXCLUDES
    env_exts = tuple(ext.strip() for ext in args.env_exts.split(",") if ext.strip())
    skip_resolved = frozenset(
        {pathlib.Path(__file__).resolve(), baseline_path.resolve()}
    )

    found = find_usages(
        root=root,
        scan_paths=scan_paths,
        excludes=excludes,
        env_exts=env_exts,
        skip_resolved=skip_resolved,
    )

    if args.update:
        write_baseline(baseline_path, found)
        print(f"baseline updated: {len(found)} entries -> {baseline_path}")
        return 0

    baseline = load_baseline(baseline_path)
    added = sorted(set(found) - set(baseline))
    removed = sorted(set(baseline) - set(found))

    if added:
        print("New internal TorchTPU API or env var usages found:\n")
        for entry in added:
            path, _, symbol = entry.rpartition(":")
            print(f"  {path}  uses {symbol}")
        print(
            "\nUse the public `torch.tpu` / `torch.accelerator` API or public "
            "env var name instead.\n"
            "If no public equivalent exists yet, update the baseline with "
            "`--update` and explain why in the PR description."
        )
        return 1

    if removed:
        print("These baseline entries no longer exist (nice):\n")
        for entry in removed:
            print(f"  {entry}")
        print("\nRe-run with `--update` to shrink the baseline, and commit it.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
