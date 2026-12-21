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
"""Run check_regression.py --mode update on changed baseline JSON files.

Usage:
    check_baseline_updates.py [--base-ref <ref>] [--head-ref <ref>] [--repo-root <dir>]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

BASELINES_PREFIX = "scripts/vllm/benchmarking/baselines/"
BASELINE_SUFFIX = ".baseline.json"
CHECK_REGRESSION_SCRIPT = Path(__file__).resolve().parent / "check_regression.py"


class BaselineChange(NamedTuple):
    """One baseline file change to verify via check_regression.py --mode update."""

    path: str
    status: str
    old_path: str | None
    new_path: str | None


def is_baseline_path(path: str) -> bool:
    """Return True when `path` is a tracked benchmark baseline JSON file."""
    return path.startswith(BASELINES_PREFIX) and path.endswith(BASELINE_SUFFIX)


def _run_git(
    repo_root: Path, args: list[str], *, text: bool = True
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=text,
        check=False,
    )


def _resolve_repo_root(repo_root: Path | None) -> Path:
    if repo_root is not None:
        return repo_root.resolve()
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        detail = proc.stderr.strip() or "not a git repository"
        raise RuntimeError(f"cannot determine git repository root: {detail}")
    return Path(proc.stdout.strip())


def parse_diff_name_status_z(output: str) -> list[BaselineChange]:
    """Parse `git diff --name-status -z --find-renames` output into changes.

    Renames are split into deleting the old path and adding the new path so
    renaming a frozen baseline cannot bypass the freeze policy.
    """
    if not output:
        return []
    tokens = output.split("\0")
    if tokens and tokens[-1] == "":
        tokens.pop()

    changes: list[BaselineChange] = []
    idx = 0
    while idx < len(tokens):
        status = tokens[idx]
        idx += 1
        if not status:
            raise ValueError("malformed git diff output: empty status token")
        code = status[0]
        if code in ("R", "C"):
            if idx + 1 >= len(tokens):
                raise ValueError(f"malformed git diff output for status {status!r}")
            old_path, new_path = tokens[idx], tokens[idx + 1]
            idx += 2
            if code == "R" and is_baseline_path(old_path):
                changes.append(BaselineChange(old_path, "D", old_path, None))
            if is_baseline_path(new_path):
                changes.append(BaselineChange(new_path, "A", None, new_path))
            continue

        if idx >= len(tokens):
            raise ValueError(f"malformed git diff output for status {status!r}")
        path = tokens[idx]
        idx += 1
        if not is_baseline_path(path):
            continue
        if code == "A":
            changes.append(BaselineChange(path, "A", None, path))
        elif code == "D":
            changes.append(BaselineChange(path, "D", path, None))
        elif code in ("M", "T"):
            changes.append(BaselineChange(path, "M", path, path))
        else:
            raise ValueError(f"unsupported git diff status {status!r} for {path}")
    return changes


def list_changed_baselines(
    repo_root: Path, base_ref: str, head_ref: str | None
) -> list[BaselineChange]:
    """Return baseline changes between `base_ref` and `head_ref` (or working tree)."""
    cmd = ["diff", "--name-status", "-z", "--find-renames", "--no-ext-diff", base_ref]
    if head_ref is not None:
        cmd.append(head_ref)
    cmd.append("--")
    proc = _run_git(repo_root, cmd, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"git {' '.join(cmd)} failed: {detail}")
    return parse_diff_name_status_z(proc.stdout)


def _materialize_git_blob(repo_root: Path, ref: str, rel_path: str, dest: Path) -> Path:
    proc = _run_git(repo_root, ["show", f"{ref}:{rel_path}"], text=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git show {ref}:{rel_path} failed: {detail}")
    out_path = dest / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(proc.stdout)
    return out_path


def _check_one(
    repo_root: Path,
    base_ref: str,
    head_ref: str | None,
    change: BaselineChange,
    tmp_dir: Path,
) -> tuple[int, str]:
    cmd = [sys.executable, str(CHECK_REGRESSION_SCRIPT), "--mode", "update"]
    if change.old_path is not None:
        old_file = _materialize_git_blob(
            repo_root, base_ref, change.old_path, tmp_dir / "old"
        )
        cmd.extend(["--previous-baseline", str(old_file)])
    if change.new_path is not None:
        if head_ref is not None:
            new_file = _materialize_git_blob(
                repo_root, head_ref, change.new_path, tmp_dir / "new"
            )
        else:
            new_file = repo_root / change.new_path
        cmd.extend(["--baseline", str(new_file)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    detail = (proc.stderr if proc.returncode != 0 else proc.stdout).strip()
    return proc.returncode, detail


def check_baseline_updates(repo_root: Path, base_ref: str, head_ref: str | None) -> int:
    """Check all changed baselines; return 0 on pass, 1 on policy fail, 2 on error."""
    try:
        changes = list_changed_baselines(repo_root, base_ref, head_ref)
    except (RuntimeError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if not changes:
        print("PASS: no baseline files changed.")
        return 0

    exit_code = 0
    with tempfile.TemporaryDirectory(prefix="baseline-freeze-") as tmp:
        tmp_dir = Path(tmp)
        for change in changes:
            try:
                rc, detail = _check_one(repo_root, base_ref, head_ref, change, tmp_dir)
            except RuntimeError as e:
                print(
                    f"ERROR [{change.status}] {change.path}: {e}",
                    file=sys.stderr,
                )
                exit_code = 2
                continue
            if rc == 0:
                print(f"PASS [{change.status}] {change.path}")
            elif rc == 1:
                print(
                    f"FAIL [{change.status}] {change.path}: {detail}", file=sys.stderr
                )
                if exit_code == 0:
                    exit_code = 1
            else:
                print(
                    f"ERROR [{change.status}] {change.path}: {detail}", file=sys.stderr
                )
                exit_code = 2

    if exit_code == 0:
        print(
            f"PASS: all {len(changes)} changed baseline file(s) follow freeze policy."
        )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref",
        default="HEAD~1",
        help="Git ref for the state before the change (default: HEAD~1).",
    )
    parser.add_argument(
        "--head-ref",
        default=None,
        help="Git ref for the state after the change. Omit to check the working tree.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Git repository root (default: auto-detected via git rev-parse).",
    )
    args = parser.parse_args(argv)
    try:
        repo_root = _resolve_repo_root(args.repo_root)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return check_baseline_updates(repo_root, args.base_ref, args.head_ref)


if __name__ == "__main__":
    sys.exit(main())
