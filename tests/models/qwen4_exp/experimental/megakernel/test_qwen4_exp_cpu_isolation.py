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
"""Unit tests for the megakernel CPU isolation plugin and malloc tuning."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.models.qwen4_exp.experimental.megakernel import (
    cpu_isolation as ci,
)
from tests.models.qwen4_exp.experimental.megakernel import (
    cpu_malloc as cm,
)

_REPO_ROOT = Path(__file__).resolve().parents[5]


def _run_mixed_pytest(
    tmp_path: Path,
    mk_test_src: str,
    extra_env: dict[str, str] | None = None,
    recycle_rss_mib: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run pytest with a dummy non-megakernel test + a synthetic megakernel module,
    patching `_mk_roots` (and optionally the internal recycle threshold) inside
    the child pytest session via a local conftest."""
    mk_dir = tmp_path / "mk_suite"
    other_dir = tmp_path / "other_suite"
    mk_dir.mkdir()
    other_dir.mkdir()

    (other_dir / "test_other.py").write_text(
        "def test_other_ok():\n    assert True\n", encoding="utf-8"
    )
    (mk_dir / "conftest.py").write_text(
        "from pathlib import Path\n"
        "from tests.models.qwen4_exp.experimental.megakernel import cpu_isolation as ci\n"
        "ci._mk_roots = lambda: (Path(__file__).resolve().parent,)\n"
        + (
            f"ci._SUBPROC_RECYCLE_RSS_MIB = {recycle_rss_mib}\n"
            if recycle_rss_mib is not None
            else ""
        )
        + "def pytest_configure(config):\n"
        "    ci.register_cpu_isolation(config)\n",
        encoding="utf-8",
    )
    mk_file = mk_dir / "test_sample.py"
    mk_file.write_text(mk_test_src, encoding="utf-8")

    env = dict(os.environ)
    env["SHAPE"] = "cpu"
    env["JAX_PLATFORMS"] = "cpu"
    # Force single-device parent so `_ParentIsolationPlugin` spawns the 8-CPU child.
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
    env.pop(ci._ENV_ACTIVE, None)
    env.pop(ci._ENV_NODEIDS, None)
    env.pop(ci._ENV_STREAM_FD, None)
    for k in cm._CPU_MALLOC_ENV:
        env.pop(k, None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO_ROOT / "src"), str(_REPO_ROOT), env.get("PYTHONPATH", "")]
    )
    if extra_env:
        env.update(extra_env)

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            f"--rootdir={tmp_path}",
            f"--confcutdir={tmp_path}",
            "-s",
            str(other_dir / "test_other.py"),
            str(mk_file),
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("recycle_rss_mib", "expect_recycle"),
    [
        # Always above threshold: test 2 runs in a fresh child.
        (1, True),
        # Must-fail control for the RSS check: far above any child RSS.
        (1_000_000, False),
        # Recycling disabled.
        (0, False),
    ],
)
def test_recycle_subprocess_follows_rss_threshold(
    tmp_path: Path, recycle_rss_mib: int, expect_recycle: bool
) -> None:
    """The child exits after a test only when post-test RSS >= the recycle
    threshold; otherwise consecutive module tests share one child PID."""
    pid_file = tmp_path / "pids.txt"
    src = (
        "import os\n"
        f"PID_FILE = {str(pid_file)!r}\n"
        "def _record():\n"
        "    with open(PID_FILE, 'a', encoding='utf-8') as f:\n"
        "        f.write(f'{os.getpid()}\\n')\n"
        "def test_one():\n    _record()\n"
        "def test_two():\n    _record()\n"
    )
    res = _run_mixed_pytest(tmp_path, src, recycle_rss_mib=recycle_rss_mib)
    assert res.returncode == 0, res.stdout + res.stderr
    pids = pid_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(pids) == 2
    assert (pids[0] != pids[1]) == expect_recycle, (
        f"threshold={recycle_rss_mib}: expected recycle={expect_recycle}, got {pids}"
    )
    # The parent prints one line per recycle with the node id and child RSS.
    recycle_lines = [
        ln for ln in res.stdout.splitlines() if "subprocess recycled after" in ln
    ]
    if expect_recycle:
        assert len(recycle_lines) == 1, res.stdout
        assert "test_sample.py::test_one: child RSS " in recycle_lines[0]
    else:
        assert recycle_lines == [], res.stdout


def test_child_crash_reports_early_exit(tmp_path: Path) -> None:
    """Crash path: an abrupt child exit reports a failure with the child exit code,
    preserves earlier passing tests, and spawns a fresh child for later tests."""
    src = (
        "import os\n"
        "def test_ok():\n    assert True\n"
        "def test_oom_sim():\n    os._exit(137)\n"
        "def test_after_crash():\n    assert True\n"
    )
    res = _run_mixed_pytest(
        tmp_path,
        src,
        recycle_rss_mib=0,
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert "exited early (rc=137)" in res.stdout
    assert "3 passed" in res.stdout and "1 failed" in res.stdout


def test_child_env_sets_malloc_defaults_without_overriding(tmp_path: Path) -> None:
    """The 8-CPU child inherits glibc malloc tuning defaults unless caller overrides."""
    out_file = tmp_path / "env.txt"
    src = (
        "import json, os\n"
        f"OUT = {str(out_file)!r}\n"
        "def test_env():\n"
        "    keys = ('MALLOC_ARENA_MAX', 'MALLOC_MMAP_THRESHOLD_', 'MALLOC_TRIM_THRESHOLD_')\n"
        "    with open(OUT, 'w', encoding='utf-8') as f:\n"
        "        json.dump({k: os.environ.get(k) for k in keys}, f)\n"
    )
    res = _run_mixed_pytest(
        tmp_path,
        src,
        extra_env={"MALLOC_ARENA_MAX": "2"},
    )
    assert res.returncode == 0, res.stdout + res.stderr
    import json

    seen = json.loads(out_file.read_text(encoding="utf-8"))
    assert seen["MALLOC_ARENA_MAX"] == "2"
    assert (
        seen["MALLOC_MMAP_THRESHOLD_"] == cm._CPU_MALLOC_ENV["MALLOC_MMAP_THRESHOLD_"]
    )
    assert (
        seen["MALLOC_TRIM_THRESHOLD_"] == cm._CPU_MALLOC_ENV["MALLOC_TRIM_THRESHOLD_"]
    )


def test_tune_cpu_malloc_keeps_caller_env_values(monkeypatch) -> None:
    """`_tune_cpu_malloc` skips the `mallopt` call of each `_CPU_MALLOC_ENV`
    variable the caller already set (glibc applied it at startup), and calls
    `mallopt` for the others."""
    import ctypes

    calls: list[tuple[int, int]] = []

    class _FakeLibc:
        def mallopt(self, param: int, value: int) -> int:
            calls.append((param, value))
            return 1

    monkeypatch.setattr(ctypes, "CDLL", lambda name: _FakeLibc())
    monkeypatch.setattr(cm, "_MALLOC_TUNED", False)
    monkeypatch.setattr(cm, "has_tpu_vfio_devices", lambda: False)
    monkeypatch.setattr(cm.sys, "platform", "linux")
    for k in cm._CPU_MALLOC_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MALLOC_ARENA_MAX", "2")
    cm._tune_cpu_malloc()
    assert sorted(calls) == sorted([(-3, 256 * 1024), (-1, 256 * 1024)]), (
        f"M_ARENA_MAX (-8) must not override MALLOC_ARENA_MAX=2: {calls}"
    )


def test_tune_cpu_malloc_noop_on_tpu(monkeypatch) -> None:
    """Negative control: `_tune_cpu_malloc` does not call mallopt when TPU is active."""
    monkeypatch.setattr(cm, "_MALLOC_TUNED", False)
    monkeypatch.setattr(cm, "has_tpu_vfio_devices", lambda: True)
    cm._tune_cpu_malloc()
    assert cm._MALLOC_TUNED is False
