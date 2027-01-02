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
"""Tests for scripts/vllm/benchmarking/check_baseline_updates.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_BENCH_DIR = Path(__file__).resolve().parents[2] / "scripts" / "vllm" / "benchmarking"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import check_baseline_updates  # noqa: E402

_BASELINE_REL = "scripts/vllm/benchmarking/baselines/eval/demo.mmlu_pro.baseline.json"
_RENAMED_REL = (
    "scripts/vllm/benchmarking/baselines/eval/demo_renamed.mmlu_pro.baseline.json"
)
_COLOCATED_BASELINE_REL = (
    "src/vllm_torchtpu/models/qwen3_5/validation/baselines/"
    "qwen3.5-35b-fp8-tp4-ep.mmlu_pro.baseline.json"
)
_COLOCATED_RENAMED_REL = (
    "src/vllm_torchtpu/models/qwen3_5/validation/baselines/"
    "qwen3.5-35b-fp8-tp4-ep_renamed.mmlu_pro.baseline.json"
)
_TASK = {"mmlu_pro": {"acc,none": 0.90}}
_RAISED = {"mmlu_pro": {"acc,none": 0.93}}
_FROZEN = {"state": "frozen", "owner": "alice"}


def _without_git_variables(env: dict[str, str]) -> dict[str, str]:
    """Return `env` without GIT_* variables (such as GIT_DIR under a hook)."""
    return {key: value for key, value in env.items() if not key.startswith("GIT_")}


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={
            **_without_git_variables(dict(os.environ)),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
        },
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "README.md").write_text("initial\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    return repo


def _write_and_commit(repo: Path, rel_path: str, content: str, msg: str) -> str:
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    _git(repo, "add", rel_path)
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _run_checker(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(_BENCH_DIR / "check_baseline_updates.py"),
            "--repo-root",
            str(repo),
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=_without_git_variables(dict(os.environ)),
    )


def test_no_baseline_changes_passes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    head = _write_and_commit(repo, "other.txt", "hello\n", "touch non-baseline")

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 0
    assert "no baseline files changed" in proc.stdout
    assert proc.stderr == ""


def test_add_new_baseline_passes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    head = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 0
    assert f"PASS [A] {_BASELINE_REL}" in proc.stdout
    assert proc.stderr == ""


def test_modify_unfrozen_baseline_passes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(repo, _BASELINE_REL, json.dumps(_TASK), "add dev baseline")
    head = _write_and_commit(
        repo, _BASELINE_REL, json.dumps(_RAISED), "update dev baseline"
    )

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 0
    assert f"PASS [M] {_BASELINE_REL}" in proc.stdout
    assert proc.stderr == ""


def test_modify_frozen_baseline_without_approval_fails(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )
    head = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_RAISED, "_policy": _FROZEN}),
        "update without approval",
    )

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 1
    assert f"FAIL [M] {_BASELINE_REL}" in proc.stderr
    assert "without a new _policy.approval record from owner 'alice'" in proc.stderr


def test_modify_frozen_baseline_with_normalized_owner_approval_passes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )
    approved = {
        **_RAISED,
        "_policy": {
            **_FROZEN,
            "approval": {
                "approver": "@Alice",
                "reference": "https://example.invalid/pull/42",
            },
        },
    }
    head = _write_and_commit(
        repo, _BASELINE_REL, json.dumps(approved), "approved update"
    )

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 0
    assert f"PASS [M] {_BASELINE_REL}" in proc.stdout
    assert proc.stderr == ""


def test_calibrate_style_output_stripping_policy_fails(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )
    # --calibrate writes gated metrics without _policy.
    head = _write_and_commit(
        repo, _BASELINE_REL, json.dumps(_RAISED), "overwrite with calibrate output"
    )

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 1
    assert f"FAIL [M] {_BASELINE_REL}" in proc.stderr
    assert "without a new _policy.approval record from owner 'alice'" in proc.stderr


def test_delete_frozen_baseline_fails(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )
    _git(repo, "rm", _BASELINE_REL)
    _git(repo, "commit", "-m", "delete frozen baseline")
    head = _git(repo, "rev-parse", "HEAD")

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 1
    assert f"FAIL [D] {_BASELINE_REL}" in proc.stderr
    assert "frozen baseline cannot be deleted" in proc.stderr


def test_delete_unfrozen_baseline_passes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": {"state": "development"}}),
        "add dev baseline",
    )
    _git(repo, "rm", _BASELINE_REL)
    _git(repo, "commit", "-m", "delete dev baseline")
    head = _git(repo, "rev-parse", "HEAD")

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 0
    assert f"PASS [D] {_BASELINE_REL}" in proc.stdout
    assert proc.stderr == ""


def test_rename_frozen_baseline_without_approval_fails(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )
    _git(repo, "mv", _BASELINE_REL, _RENAMED_REL)
    _git(repo, "commit", "-m", "rename frozen baseline")
    head = _git(repo, "rev-parse", "HEAD")

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 1
    assert f"FAIL [D] {_BASELINE_REL}" in proc.stderr
    assert "frozen baseline cannot be deleted" in proc.stderr


def test_malformed_baseline_json_exits_2(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    head = _write_and_commit(repo, _BASELINE_REL, "{not valid json", "add broken json")

    proc = _run_checker(repo, "--base-ref", base, "--head-ref", head)
    assert proc.returncode == 2
    assert f"ERROR [A] {_BASELINE_REL}" in proc.stderr


def test_working_tree_mode_without_head_ref(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen baseline",
    )
    # Modify working tree without committing.
    (repo / _BASELINE_REL).write_text(json.dumps({**_RAISED, "_policy": _FROZEN}))

    proc = _run_checker(repo, "--base-ref", base)
    assert proc.returncode == 1
    assert f"FAIL [M] {_BASELINE_REL}" in proc.stderr


def test_bad_git_ref_exits_2(tmp_path: Path):
    repo = _init_repo(tmp_path)
    proc = _run_checker(repo, "--base-ref", "nonexistent-ref-xyz")
    assert proc.returncode == 2
    assert "ERROR:" in proc.stderr


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            f"R100\0{_BASELINE_REL}\0{_RENAMED_REL}\0",
            [
                check_baseline_updates.BaselineChange(
                    _BASELINE_REL, "D", _BASELINE_REL, None
                ),
                check_baseline_updates.BaselineChange(
                    _RENAMED_REL, "A", None, _RENAMED_REL
                ),
            ],
        ),
        (
            f"R100\0{_BASELINE_REL}\0outside.json\0",
            [
                check_baseline_updates.BaselineChange(
                    _BASELINE_REL, "D", _BASELINE_REL, None
                )
            ],
        ),
        (
            f"R100\0outside.json\0{_BASELINE_REL}\0",
            [
                check_baseline_updates.BaselineChange(
                    _BASELINE_REL, "A", None, _BASELINE_REL
                )
            ],
        ),
        (
            f"R100\0{_COLOCATED_BASELINE_REL}\0{_COLOCATED_RENAMED_REL}\0",
            [
                check_baseline_updates.BaselineChange(
                    _COLOCATED_BASELINE_REL, "D", _COLOCATED_BASELINE_REL, None
                ),
                check_baseline_updates.BaselineChange(
                    _COLOCATED_RENAMED_REL, "A", None, _COLOCATED_RENAMED_REL
                ),
            ],
        ),
    ],
)
def test_parse_diff_name_status_z_renames(raw: str, expected: list):
    assert check_baseline_updates.parse_diff_name_status_z(raw) == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (_BASELINE_REL, True),
        (_COLOCATED_BASELINE_REL, True),
        (
            "scripts/vllm/benchmarking/upstream/llama-3/validation/baselines/"
            "llama-3-8b.baseline.json",
            True,
        ),
        ("anywhere/custom.baseline.json", True),
        (".baseline.json", False),
        ("src/vllm_torchtpu/models/qwen3_5/validation/baselines/.baseline.json", False),
        ("src/vllm_torchtpu/models/qwen3_5/validation/plan_snapshot.json", False),
    ],
)
def test_is_baseline_path_matches_any_baseline_json(path: str, expected: bool):
    assert check_baseline_updates.is_baseline_path(path) is expected


def test_colocated_frozen_baseline_modify_delete_and_rename(tmp_path: Path):
    repo = _init_repo(tmp_path)
    base = _write_and_commit(
        repo,
        _COLOCATED_BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN}),
        "add frozen co-located baseline",
    )

    # Unapproved modify fails.
    mod_head = _write_and_commit(
        repo,
        _COLOCATED_BASELINE_REL,
        json.dumps({**_RAISED, "_policy": _FROZEN}),
        "modify co-located frozen baseline without approval",
    )
    proc_mod = _run_checker(repo, "--base-ref", base, "--head-ref", mod_head)
    assert proc_mod.returncode == 1
    assert f"FAIL [M] {_COLOCATED_BASELINE_REL}" in proc_mod.stderr

    # Rename of frozen co-located baseline fails as an unapproved delete.
    _git(repo, "checkout", "-q", base)
    _git(repo, "mv", _COLOCATED_BASELINE_REL, _COLOCATED_RENAMED_REL)
    _git(repo, "commit", "-m", "rename co-located frozen baseline")
    rename_head = _git(repo, "rev-parse", "HEAD")
    proc_rename = _run_checker(repo, "--base-ref", base, "--head-ref", rename_head)
    assert proc_rename.returncode == 1
    assert f"FAIL [D] {_COLOCATED_BASELINE_REL}" in proc_rename.stderr
    assert "frozen baseline cannot be deleted" in proc_rename.stderr

    # Delete of frozen co-located baseline fails.
    _git(repo, "checkout", "-q", base)
    _git(repo, "rm", _COLOCATED_BASELINE_REL)
    _git(repo, "commit", "-m", "delete co-located frozen baseline")
    del_head = _git(repo, "rev-parse", "HEAD")
    proc_del = _run_checker(repo, "--base-ref", base, "--head-ref", del_head)
    assert proc_del.returncode == 1
    assert f"FAIL [D] {_COLOCATED_BASELINE_REL}" in proc_del.stderr
    assert "frozen baseline cannot be deleted" in proc_del.stderr


def test_modify_frozen_baseline_meta_requires_owner_approval(tmp_path: Path):
    repo = _init_repo(tmp_path)
    meta_v1 = {
        "schema_version": 1,
        "engine": "demo",
        "load": "mmlu_pro",
        "params": {"limit": 100},
    }
    meta_v2 = {
        "schema_version": 1,
        "engine": "demo",
        "load": "mmlu_pro",
        "params": {"limit": 50},
    }
    base = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN, "_meta": meta_v1}),
        "add frozen baseline with _meta",
    )
    unapproved = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps({**_TASK, "_policy": _FROZEN, "_meta": meta_v2}),
        "change _meta.params without approval",
    )
    proc_fail = _run_checker(repo, "--base-ref", base, "--head-ref", unapproved)
    assert proc_fail.returncode == 1
    assert f"FAIL [M] {_BASELINE_REL}" in proc_fail.stderr

    approved = _write_and_commit(
        repo,
        _BASELINE_REL,
        json.dumps(
            {
                **_TASK,
                "_policy": {
                    **_FROZEN,
                    "approval": {
                        "approver": "alice",
                        "reference": "https://example.invalid/pull/99",
                    },
                },
                "_meta": meta_v2,
            }
        ),
        "change _meta.params with owner approval",
    )
    proc_pass = _run_checker(repo, "--base-ref", base, "--head-ref", approved)
    assert proc_pass.returncode == 0
    assert f"PASS [M] {_BASELINE_REL}" in proc_pass.stdout
