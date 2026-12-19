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
"""Fail when two pytest test files under ``tests/`` share the same basename.

Pytest imports test modules by basename when directories lack ``__init__.py``,
so two files with the same name (such as ``test_gqa.py`` in two directories)
trigger ``import file mismatch`` collection errors in multi-directory CI runs.
To keep the check simple and resilient to directory refactors, this script
enforces unique test basenames across all of ``tests/`` regardless of
``__init__.py``.

This is a ratchet, not a wall: ``tools/pytest_basenames_baseline.txt`` lists
pre-existing duplicate paths so new collisions fail immediately while existing
entries can only shrink.

Run directly:

    tools/check_pytest_basenames.py            # check
    tools/check_pytest_basenames.py --update   # rewrite the baseline
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "tests"
BASELINE_PATH = REPO_ROOT / "tools" / "pytest_basenames_baseline.txt"

_BASELINE_HEADER = (
    "# Pre-existing duplicate pytest basenames under tests/.\n"
    "# New collisions are rejected by tools/check_pytest_basenames.py;\n"
    "# remove entries as files are renamed so this list only shrinks.\n"
)


def is_pytest_file(path: pathlib.Path) -> bool:
    """Returns True when ``path`` matches pytest's test module naming."""
    name = path.name
    return name.endswith(".py") and (
        name.startswith("test_") or name.endswith("_test.py")
    )


def find_duplicate_test_paths(tests_dir: pathlib.Path, repo_root: pathlib.Path) -> set[str]:
    """Returns repo-relative POSIX paths of all test files sharing a basename."""
    by_name: dict[str, list[str]] = collections.defaultdict(list)
    if not tests_dir.is_dir():
        return set()
    for path in sorted(tests_dir.rglob("*.py")):
        if is_pytest_file(path):
            rel = path.relative_to(repo_root).as_posix()
            by_name[path.name].append(rel)
    duplicates: set[str] = set()
    for paths in by_name.values():
        if len(paths) > 1:
            duplicates.update(paths)
    return duplicates


def read_baseline(baseline_path: pathlib.Path) -> set[str]:
    """Reads non-empty, non-comment relative paths from ``baseline_path``."""
    if not baseline_path.is_file():
        return set()
    entries: set[str] = set()
    for raw in baseline_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            entries.add(line)
    return entries


def write_baseline(baseline_path: pathlib.Path, paths: set[str]) -> None:
    """Writes sorted baseline paths with the standard header."""
    lines = [_BASELINE_HEADER]
    if paths:
        lines.append("\n".join(sorted(paths)) + "\n")
    baseline_path.write_text("".join(lines), encoding="utf-8")


def check(
    tests_dir: pathlib.Path = TESTS_DIR,
    repo_root: pathlib.Path = REPO_ROOT,
    baseline_path: pathlib.Path = BASELINE_PATH,
) -> tuple[list[str], list[str]]:
    """Compares current duplicate test paths against the ratchet baseline."""
    current = find_duplicate_test_paths(tests_dir, repo_root)
    baseline = read_baseline(baseline_path)
    added = sorted(current - baseline)
    stale = sorted(baseline - current)
    return added, stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reject new duplicate pytest basenames under tests/."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Rewrite tools/pytest_basenames_baseline.txt to match tests/.",
    )
    args = parser.parse_args(argv)

    if args.update:
        write_baseline(BASELINE_PATH, find_duplicate_test_paths(TESTS_DIR, REPO_ROOT))
        return 0

    added, stale = check(TESTS_DIR, REPO_ROOT, BASELINE_PATH)
    if added:
        print(
            "Duplicate pytest basenames detected under tests/ "
            "(rename the new file to a unique basename):",
            file=sys.stderr,
        )
        for path in added:
            print(f"  + {path}", file=sys.stderr)
    if stale:
        print(
            "Stale entries in tools/pytest_basenames_baseline.txt "
            "(run tools/check_pytest_basenames.py --update):",
            file=sys.stderr,
        )
        for path in stale:
            print(f"  - {path}", file=sys.stderr)
    return 1 if (added or stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
