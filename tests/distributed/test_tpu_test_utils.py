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
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from . import tpu_test_utils
from .tpu_test_utils import (
    prepare_tpu_environment,
    torchrun_worker_env,
    torchrun_worker_env_in_child,
)


def test_prepare_tpu_environment(monkeypatch):
    """Verify prepare_tpu_environment dispatches to
    torch.tpu.distributed.set_tpu_launch_env.
    """
    mock_set_tpu_launch_env = MagicMock()
    mock_dist = SimpleNamespace(set_tpu_launch_env=mock_set_tpu_launch_env)
    mock_tpu = SimpleNamespace(distributed=mock_dist)

    monkeypatch.setattr(torch, "tpu", mock_tpu, raising=False)

    prepare_tpu_environment(world_size=8)
    mock_set_tpu_launch_env.assert_called_once_with(nproc_per_node=8)


def test_torchrun_worker_env_skips_without_torch_tpu(monkeypatch):
    """A missing TorchTPU skips the test instead of failing it."""
    # A None entry makes `import torch_tpu` raise ImportError.
    monkeypatch.setitem(sys.modules, "torch_tpu", None)

    with pytest.raises(pytest.skip.Exception, match="TorchTPU is unavailable"):
        torchrun_worker_env(world_size=8)


def test_torchrun_worker_env_in_child_prepares_only_in_the_child(monkeypatch, tmp_path):
    """TorchTPU reuses the first launch values a process generated, so the
    pytest process must not prepare this world size's environment itself."""
    in_child = False

    def fake_prepare(world_size=None):
        assert in_child, "the pytest process prepared the environment"
        os.environ["TORCH_TPU_TOPOLOGY"] = f"{world_size} devices"

    def fake_isolated_process(target, *, timeout):
        nonlocal in_child
        in_child = True
        try:
            target()
        finally:
            in_child = False

    monkeypatch.setattr(tpu_test_utils, "prepare_tpu_environment", fake_prepare)
    monkeypatch.setattr(
        tpu_test_utils, "run_in_isolated_process", fake_isolated_process
    )
    monkeypatch.delenv("TORCH_TPU_TOPOLOGY", raising=False)
    monkeypatch.delenv("VLLM_USE_AOT_COMPILE", raising=False)
    monkeypatch.setenv("TPU_TEST_UTILS_INHERITED", "kept")

    env = torchrun_worker_env_in_child(2, tmp_path)

    assert env["TORCH_TPU_TOPOLOGY"] == "2 devices"
    assert env["VLLM_USE_AOT_COMPILE"] == "0"
    assert env["TPU_TEST_UTILS_INHERITED"] == "kept"
    assert "TORCH_TPU_TOPOLOGY" not in os.environ
    # The child writes its changes only, not the whole environment.
    assert all("kept" not in path.read_text() for path in tmp_path.iterdir())


@pytest.mark.parametrize("fail", [False, True])
def test_isolated_test_worker_flushes_dynamo_and_gc_before_return(monkeypatch, fail):
    """_isolated_test_worker resets Dynamo and collects cycles before exit."""
    import gc
    import queue
    import weakref

    resets = []
    monkeypatch.setattr(torch._dynamo, "reset", lambda: resets.append("reset"))

    class _Node:
        pass

    ref_holder: list[weakref.ref[_Node]] = []

    def target():
        a, b = _Node(), _Node()
        a.other = b  # type: ignore[attr-defined]
        b.other = a  # type: ignore[attr-defined]
        ref_holder.append(weakref.ref(a))
        if fail:
            raise RuntimeError("boom")

    results: queue.Queue = queue.Queue()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        tpu_test_utils._isolated_test_worker(target, results)
        assert resets == ["reset"]
        assert ref_holder[0]() is None
    finally:
        if was_enabled:
            gc.enable()
    status, _ = results.get_nowait()
    assert status == ("ERROR" if fail else "OK")


def _wait_pid_gone(pid: int, timeout: float = 5.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        stat = tpu_test_utils._proc_stat(pid)
        if stat is None or stat[0] == "Z":
            return True
        time.sleep(0.02)
    return False


def test_reap_worker_session_exited_process_returns_log(monkeypatch, tmp_path):
    """An already-exited bootstrapper still waits for TPU release and returns logs."""
    import subprocess

    waits = []
    monkeypatch.setattr(
        "tests.tpu_release.wait_for_tpu_release", lambda: waits.append("waited")
    )
    log_path = tmp_path / "workers.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, "-c", "print('done')"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        proc.wait(timeout=10)

    output = tpu_test_utils.reap_worker_session(proc, log_path, grace=5)

    assert waits == ["waited"]
    assert "done" in output


def test_reap_worker_session_waits_for_group_after_bootstrap_exits(
    monkeypatch, tmp_path
):
    """When the bootstrapper exits immediately on SIGTERM, wait for its group
    (torchrun) to stop its separate-session worker before wait_for_tpu_release."""
    import subprocess
    import textwrap
    import time

    marker = tmp_path / "clean_stop.txt"
    worker_ready = tmp_path / "worker_ready.txt"
    ready = tmp_path / "ready.txt"
    worker_pid_file = tmp_path / "worker.pid"
    log_path = tmp_path / "workers.log"

    # Bootstrapper has no SIGTERM handler (exits immediately on SIGTERM). Its
    # child (same process group, like torchrun) catches SIGTERM, takes 0.3s to
    # stop a separate-session worker, writes the marker, and exits cleanly.
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        textwrap.dedent(
            f"""
            import time
            from pathlib import Path
            Path({str(worker_ready)!r}).write_text("ready")
            time.sleep(60)
            """
        ),
        encoding="utf-8",
    )
    launcher_script = tmp_path / "launcher.py"
    launcher_script.write_text(
        textwrap.dedent(
            f"""
            import signal, subprocess, sys, time
            from pathlib import Path

            worker = subprocess.Popen(
                [sys.executable, {str(worker_script)!r}],
                start_new_session=True,
            )
            worker_ready = Path({str(worker_ready)!r})
            deadline = time.monotonic() + 10
            while not worker_ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert worker_ready.exists()
            Path({str(worker_pid_file)!r}).write_text(str(worker.pid))

            def handle_term(_sig, _frame):
                time.sleep(0.3)
                worker.terminate()
                worker.wait(timeout=5)
                print("launcher clean teardown", flush=True)
                Path({str(marker)!r}).write_text("clean")
                sys.exit(0)

            signal.signal(signal.SIGTERM, handle_term)
            Path({str(ready)!r}).write_text("ready")
            while True:
                time.sleep(0.1)
            """
        ),
        encoding="utf-8",
    )
    bootstrap_script = tmp_path / "bootstrap.py"
    bootstrap_script.write_text(
        textwrap.dedent(
            f"""
            import subprocess, sys
            sys.exit(subprocess.call([sys.executable, {str(launcher_script)!r}]))
            """
        ),
        encoding="utf-8",
    )

    marker_at_release = []

    def fake_wait_for_tpu_release():
        marker_at_release.append(marker.exists())

    monkeypatch.setattr(
        "tests.tpu_release.wait_for_tpu_release", fake_wait_for_tpu_release
    )

    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, str(bootstrap_script)],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        worker_pid = int(worker_pid_file.read_text().strip())

        output = tpu_test_utils.reap_worker_session(proc, log_path, grace=5)

    assert marker_at_release == [True]
    assert "launcher clean teardown" in output
    assert _wait_pid_gone(worker_pid)


def test_reap_worker_session_kills_separate_session_worker_on_release_timeout(
    monkeypatch, tmp_path
):
    """On a TPU release timeout, SIGKILL recorded separate-session workers and
    include holder PIDs, exit code, and log tail in the error."""
    import subprocess
    import textwrap
    import time

    worker_ready = tmp_path / "worker_ready.txt"
    ready = tmp_path / "ready.txt"
    worker_pid_file = tmp_path / "worker.pid"
    log_path = tmp_path / "workers.log"

    # Separate-session worker ignores SIGTERM so only direct SIGKILL stops it.
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        textwrap.dedent(
            f"""
            import signal, time
            from pathlib import Path
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            Path({str(worker_ready)!r}).write_text("ready")
            while True:
                time.sleep(0.1)
            """
        ),
        encoding="utf-8",
    )
    bootstrap_script = tmp_path / "bootstrap.py"
    bootstrap_script.write_text(
        textwrap.dedent(
            f"""
            import subprocess, sys, time
            from pathlib import Path

            worker = subprocess.Popen(
                [sys.executable, {str(worker_script)!r}],
                start_new_session=True,
            )
            worker_ready = Path({str(worker_ready)!r})
            deadline = time.monotonic() + 10
            while not worker_ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert worker_ready.exists()
            Path({str(worker_pid_file)!r}).write_text(str(worker.pid))
            print("worker last line", flush=True)
            Path({str(ready)!r}).write_text("ready")
            time.sleep(60)
            """
        ),
        encoding="utf-8",
    )

    def fail_release():
        raise RuntimeError("TPU still held by PIDs 99999")

    monkeypatch.setattr("tests.tpu_release.wait_for_tpu_release", fail_release)

    worker_pid: int | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, str(bootstrap_script)],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists()
            worker_pid = int(worker_pid_file.read_text().strip())

            with pytest.raises(RuntimeError) as exc_info:
                tpu_test_utils.reap_worker_session(proc, log_path, grace=0.5)

        msg = str(exc_info.value)
        assert "TPU still held by PIDs 99999" in msg
        assert "bootstrap exit code" in msg
        assert "worker last line" in msg
        assert _wait_pid_gone(worker_pid)
    finally:
        if worker_pid is not None:
            import contextlib
            import signal

            with contextlib.suppress(ProcessLookupError):
                os.kill(worker_pid, signal.SIGKILL)
