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
"""Opt-in routing tests for the megakernel 8-CPU isolation plugin."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.megakernel import conftest as mk_conftest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MK_CONFTEST = Path(__file__).resolve().with_name("conftest.py")


def _probe_test_source(name: str, record_path: Path) -> str:
    return (
        "import json, os\n"
        "import jax\n"
        f"def test_{name}():\n"
        f"    with open({str(record_path)!r}, 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps({\n"
        f"            'name': {name!r},\n"
        "            'pid': os.getpid(),\n"
        "            'subproc': os.environ.get('_VLLM_MK_SUBPROC_ACTIVE'),\n"
        "            'cpu_count': len(jax.devices('cpu')),\n"
        "        }) + '\\n')\n"
    )


def _setup_sandbox(tmp_path: Path) -> tuple[Path, Path]:
    """Build a minimal `tests/` tree copying `tests/megakernel/conftest.py`."""
    records = tmp_path / "records.jsonl"
    parent_pid = tmp_path / "parent_pid.txt"

    tests_dir = tmp_path / "tests"
    mk_dir = tests_dir / "megakernel"
    unopted_dir = tests_dir / "models" / "unopted" / "megakernel"
    opted_dir = tests_dir / "models" / "opted" / "megakernel"
    for d in (mk_dir, unopted_dir, opted_dir):
        d.mkdir(parents=True)

    shutil.copy2(_MK_CONFTEST, mk_dir / "conftest.py")
    (tests_dir / "conftest.py").write_text(
        "import os\n"
        "def pytest_configure(config):\n"
        "    if os.environ.get('_VLLM_MK_SUBPROC_ACTIVE') != '1':\n"
        f"        with open({str(parent_pid)!r}, 'w', encoding='utf-8') as f:\n"
        "            f.write(str(os.getpid()))\n",
        encoding="utf-8",
    )
    (opted_dir / "conftest.py").write_text(
        "from pathlib import Path\n"
        "from tests.megakernel.conftest import register_megakernel_cpu_plugin\n"
        "def pytest_configure(config):\n"
        "    register_megakernel_cpu_plugin(config, root=Path(__file__).parent)\n",
        encoding="utf-8",
    )
    (tests_dir / "test_plain.py").write_text(
        _probe_test_source("plain", records), encoding="utf-8"
    )
    (mk_dir / "test_mk_anchor.py").write_text(
        _probe_test_source("mk_anchor", records), encoding="utf-8"
    )
    (unopted_dir / "test_unopted.py").write_text(
        _probe_test_source("unopted", records), encoding="utf-8"
    )
    (opted_dir / "test_opted.py").write_text(
        _probe_test_source("opted", records), encoding="utf-8"
    )
    return records, parent_pid


def _run_sandbox(
    tmp_path: Path, records: Path, parent_pid: Path, *targets: str
) -> tuple[int, dict[str, dict[str, Any]]]:
    records.unlink(missing_ok=True)
    parent_pid.unlink(missing_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "XLA_FLAGS" and not k.startswith("_VLLM_MK_SUBPROC_")
    }
    env["JAX_PLATFORMS"] = "cpu"
    extra_py = [str(tmp_path), str(_REPO_ROOT / "src"), str(_REPO_ROOT)]
    existing = env.get("PYTHONPATH")
    if existing:
        extra_py.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(extra_py)

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-q",
        f"--rootdir={tmp_path}",
        f"--confcutdir={tmp_path}",
        *targets,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pid = int(parent_pid.read_text(encoding="utf-8").strip())
    parsed = {
        row["name"]: row
        for line in records.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }
    return pid, parsed


def test_unopted_model_megakernel_runs_in_process_while_opted_in_uses_child(
    tmp_path: Path,
) -> None:
    """Only opted-in model megakernel folders route to the 8-CPU subprocess."""
    records, parent_pid = _setup_sandbox(tmp_path)

    # Full mixed shard: plain + megakernel core + unopted model + opted-in model.
    pid, seen = _run_sandbox(
        tmp_path,
        records,
        parent_pid,
        "tests/test_plain.py",
        "tests/megakernel/test_mk_anchor.py",
        "tests/models/unopted/megakernel/test_unopted.py",
        "tests/models/opted/megakernel/test_opted.py",
    )
    assert seen["plain"] == {
        "name": "plain",
        "pid": pid,
        "subproc": None,
        "cpu_count": 1,
    }
    assert seen["unopted"] == {
        "name": "unopted",
        "pid": pid,
        "subproc": None,
        "cpu_count": 1,
    }
    assert seen["mk_anchor"]["subproc"] == "1"
    assert seen["mk_anchor"]["pid"] != pid
    assert seen["mk_anchor"]["cpu_count"] >= 8
    assert seen["opted"]["subproc"] == "1"
    assert seen["opted"]["pid"] != pid
    assert seen["opted"]["cpu_count"] >= 8

    # Two-target mixed run (megakernel + unopted model megakernel): parent must
    # stay at 1 CPU so the unopted folder still runs in-process with 1 CPU.
    pid2, seen2 = _run_sandbox(
        tmp_path,
        records,
        parent_pid,
        "tests/megakernel/test_mk_anchor.py",
        "tests/models/unopted/megakernel/test_unopted.py",
    )
    assert seen2["unopted"] == {
        "name": "unopted",
        "pid": pid2,
        "subproc": None,
        "cpu_count": 1,
    }
    assert seen2["mk_anchor"]["subproc"] == "1"
    assert seen2["mk_anchor"]["pid"] != pid2
    assert seen2["mk_anchor"]["cpu_count"] >= 8


def test_opted_in_model_parent_target_runs_in_process_with_8_cpus(
    tmp_path: Path,
) -> None:
    """`pytest tests/models/<model>` keeps `_targets_only_megakernel` accurate."""
    records, parent_pid = _setup_sandbox(tmp_path)

    # Parent folder holding only an opted-in `megakernel/` subdir runs in-process
    # with 8 CPU devices (mirrors `pytest tests/models/qwen3_5`).
    pid, seen = _run_sandbox(tmp_path, records, parent_pid, "tests/models/opted")
    assert seen["opted"]["pid"] == pid
    assert seen["opted"]["subproc"] is None
    assert seen["opted"]["cpu_count"] >= 8

    # Combined core + opted-in model parent also stays in-process with 8 CPUs.
    pid2, seen2 = _run_sandbox(
        tmp_path, records, parent_pid, "tests/megakernel", "tests/models/opted"
    )
    for name in ("mk_anchor", "opted"):
        assert seen2[name]["pid"] == pid2
        assert seen2[name]["subproc"] is None
        assert seen2[name]["cpu_count"] >= 8

    # Adding a non-megakernel test under `tests/models/opted` turns it into a
    # mixed run: the sibling stays at 1 CPU in-process, `megakernel/` uses child.
    (tmp_path / "tests" / "models" / "opted" / "test_sibling.py").write_text(
        _probe_test_source("sibling", records), encoding="utf-8"
    )
    pid3, seen3 = _run_sandbox(tmp_path, records, parent_pid, "tests/models/opted")
    assert seen3["sibling"] == {
        "name": "sibling",
        "pid": pid3,
        "subproc": None,
        "cpu_count": 1,
    }
    assert seen3["opted"]["subproc"] == "1"
    assert seen3["opted"]["pid"] != pid3
    assert seen3["opted"]["cpu_count"] >= 8


def test_repo_unopted_model_megakernel_dirs_are_not_mk_paths(
    pytestconfig: pytest.Config,
) -> None:
    """Model `megakernel/` dirs without opt-in conftests are not megakernel roots."""
    models_dir = _REPO_ROOT / "tests" / "models"
    if not models_dir.is_dir():
        return
    roots = mk_conftest._mk_roots(pytestconfig)
    for mk_dir in sorted(models_dir.glob("*/megakernel")):
        cf = mk_dir / "conftest.py"
        opted_in = cf.is_file() and "register_megakernel_cpu_plugin" in cf.read_text(
            encoding="utf-8"
        )
        if not opted_in:
            assert mk_dir.resolve() not in roots
            assert not mk_conftest._is_mk_path(mk_dir, pytestconfig)
