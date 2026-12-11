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
"""Tests for tools/check_pytest_basenames.py."""

import importlib.util
import pathlib

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools"
    / "check_pytest_basenames.py"
)
_spec = importlib.util.spec_from_file_location("check_pytest_basenames", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check_pytest_basenames = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_pytest_basenames)


def _touch(root: pathlib.Path, rel: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_unique_basenames_and_non_test_helpers_pass(tmp_path: pathlib.Path):
    _touch(tmp_path, "tests/a/test_alpha.py")
    _touch(tmp_path, "tests/b/test_beta.py")
    # Non-test helpers with matching basenames must not trigger collisions.
    _touch(tmp_path, "tests/a/conftest.py")
    _touch(tmp_path, "tests/b/conftest.py")
    _touch(tmp_path, "tests/a/utils.py")
    _touch(tmp_path, "tests/b/utils.py")
    baseline = tmp_path / "baseline.txt"

    added, stale = check_pytest_basenames.check(
        tmp_path / "tests", tmp_path, baseline
    )
    assert added == []
    assert stale == []


def test_new_duplicate_basename_is_reported(tmp_path: pathlib.Path):
    _touch(tmp_path, "tests/a/test_gqa.py")
    _touch(tmp_path, "tests/b/test_gqa.py")
    baseline = tmp_path / "baseline.txt"

    added, stale = check_pytest_basenames.check(
        tmp_path / "tests", tmp_path, baseline
    )
    assert added == ["tests/a/test_gqa.py", "tests/b/test_gqa.py"]
    assert stale == []


def test_baselined_duplicate_passes_and_resolved_entry_flags_stale(
    tmp_path: pathlib.Path,
):
    _touch(tmp_path, "tests/a/test_dup.py")
    _touch(tmp_path, "tests/b/test_dup.py")
    baseline = tmp_path / "baseline.txt"
    check_pytest_basenames.write_baseline(
        baseline, {"tests/a/test_dup.py", "tests/b/test_dup.py"}
    )

    added, stale = check_pytest_basenames.check(
        tmp_path / "tests", tmp_path, baseline
    )
    assert added == []
    assert stale == []

    # Removing one copy resolves the collision and should flag stale entries.
    (tmp_path / "tests/b/test_dup.py").unlink()
    added, stale = check_pytest_basenames.check(
        tmp_path / "tests", tmp_path, baseline
    )
    assert added == []
    assert stale == ["tests/a/test_dup.py", "tests/b/test_dup.py"]
