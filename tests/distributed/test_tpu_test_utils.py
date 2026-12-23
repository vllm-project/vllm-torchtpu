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
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from . import tpu_test_utils
from .tpu_test_utils import (
    IN_CHECK_MARKER,
    TPU_READY_MARKER,
    RankRecord,
    init_failed_ranks,
    prepare_tpu_environment,
    read_rank_records,
    should_retry_launch,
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


def _records(*stages: str) -> list[RankRecord]:
    """One record per rank: "none" (never brought up its TPU), "ready" or
    "check"."""
    return [
        RankRecord(rank, tpu_ready=stage != "none", reached_check=stage == "check")
        for rank, stage in enumerate(stages)
    ]


@pytest.mark.parametrize(
    ("stages", "attempt", "retry", "failed"),
    [
        # Every rank reached check: the result is the test's own.
        (("check",) * 4, 1, False, []),
        # One rank never brought up its TPU: relaunch.
        (("ready", "ready", "none", "ready"), 1, True, [2]),
        # A rank failed inside check: never retried, even if another rank
        # had not initialized yet.
        (("check", "check", "none", "check"), 1, False, []),
        # A second bring-up failure: no attempts left.
        (("ready", "none", "ready", "ready"), 2, False, [1]),
        # All ranks up but none reached check (vLLM init failed): not retried.
        (("ready",) * 4, 1, False, []),
    ],
)
def test_should_retry_launch(stages, attempt, retry, failed):
    records = _records(*stages)
    assert init_failed_ranks(records) == failed
    assert should_retry_launch(records, attempt=attempt, max_attempts=2) is retry


def test_read_rank_records_from_markers(tmp_path):
    (tmp_path / TPU_READY_MARKER.format(0)).touch()
    (tmp_path / IN_CHECK_MARKER.format(0)).touch()
    (tmp_path / TPU_READY_MARKER.format(1)).touch()
    assert read_rank_records(tmp_path, 3) == [
        RankRecord(0, tpu_ready=True, reached_check=True),
        RankRecord(1, tpu_ready=True, reached_check=False),
        RankRecord(2, tpu_ready=False, reached_check=False),
    ]


def _fake_attempts(monkeypatch, tmp_path, outcomes):
    """Replace the real launch with `outcomes`: per attempt, the ranks that
    bring up their TPU, whether they reach check, and optionally the exit
    code (by default 0 if they reach check, else 1). Records each attempt's
    leftover result files and the timeout it was given."""
    calls = []
    timeouts = []

    def run_once(command, result_dir, *, world_size, log_path, timeout, **kwargs):
        ready, reach_check, *returncode = outcomes[len(calls)]
        calls.append(sorted(p.name for p in result_dir.glob("rank_*")))
        timeouts.append(timeout)
        for rank in ready:
            (result_dir / TPU_READY_MARKER.format(rank)).touch()
            if reach_check:
                (result_dir / IN_CHECK_MARKER.format(rank)).touch()
        log_path.write_text(f"attempt {len(calls)}\n")
        return (returncode[0] if returncode else 0 if reach_check else 1), False

    monkeypatch.setattr(tpu_test_utils, "_run_torchrun_once", run_once)
    monkeypatch.setattr(tpu_test_utils, "tpu_device_holders", lambda: [])
    monkeypatch.setattr(tpu_test_utils, "wait_for_tpu_release", lambda _timeout: None)
    return calls, timeouts


def _launch(tmp_path, timeout=600):
    return tpu_test_utils.launch_torchrun_workers(
        "script.py",
        tmp_path,
        world_size=2,
        env={},
        cwd=tmp_path,
        timeout=timeout,
        init_timeout=60,
    )


def test_launch_relaunches_once_after_bring_up_failure(monkeypatch, tmp_path):
    calls, _ = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([0, 1], True)])
    completed = _launch(tmp_path)
    assert completed.returncode == 0
    # The second attempt starts from a clean result directory.
    assert calls == [[], []]
    assert "TPU bring-up failed on ranks [1]" in completed.stdout
    assert "processes holding TPU devices: none" in completed.stdout


def test_launch_gives_up_after_second_bring_up_failure(monkeypatch, tmp_path):
    calls, _ = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([1], False)])
    completed = _launch(tmp_path)
    assert completed.returncode == 1
    assert len(calls) == 2


def test_launch_does_not_retry_check_failures(monkeypatch, tmp_path):
    """Every rank reached check and the group exited non-zero: the test's own
    failure, returned as is."""
    calls, _ = _fake_attempts(monkeypatch, tmp_path, [([0, 1], True, 1)])
    completed = _launch(tmp_path)
    assert completed.returncode == 1
    assert len(calls) == 1
    assert "relaunching" not in completed.stdout


def test_launch_does_not_relaunch_past_the_timeout(monkeypatch, tmp_path):
    """Both attempts share the caller's timeout: with too little of it left
    for another bring-up, the launcher does not relaunch."""
    calls, _ = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([0, 1], True)])
    completed = _launch(tmp_path, timeout=50)
    assert len(calls) == 1
    assert "no time left to relaunch" in completed.stdout
    assert completed.returncode == 1


def test_launch_waits_for_the_chips_before_relaunching(monkeypatch, tmp_path):
    """The relaunch waits until no other process holds a chip, for at most
    what the deadline leaves after the relaunch's own bring-up time."""
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    calls, _ = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([0, 1], True)])
    fake_run_once = tpu_test_utils._run_torchrun_once

    def run_once_taking_100s(*args, **kwargs):
        now[0] += 100
        return fake_run_once(*args, **kwargs)

    monkeypatch.setattr(tpu_test_utils, "_run_torchrun_once", run_once_taking_100s)
    waits = []
    monkeypatch.setattr(tpu_test_utils, "wait_for_tpu_release", waits.append)
    completed = _launch(tmp_path, timeout=600)
    assert completed.returncode == 0
    assert len(calls) == 2
    # The 100 s the first attempt took come off the wait too.
    assert waits == [600 - 100 - 60]


def test_launch_does_not_relaunch_while_a_chip_stays_held(monkeypatch, tmp_path):
    """A chip still held when the wait runs out means the relaunch would fail
    the same way: the launcher stops and says why."""
    calls, _ = _fake_attempts(monkeypatch, tmp_path, [([0], False), ([0, 1], True)])

    def still_held(_timeout):
        raise RuntimeError("TPU still held after 540s by {'/dev/vfio/0': 123}")

    monkeypatch.setattr(tpu_test_utils, "wait_for_tpu_release", still_held)
    completed = _launch(tmp_path)
    assert len(calls) == 1
    assert "not relaunching: TPU still held" in completed.stdout
    assert completed.returncode == 1


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_tpu_device_holders_names_each_holder_once(monkeypatch):
    """One line per holding process, pytest itself included and marked as
    such."""
    me = os.getpid()
    other = me + 1
    monkeypatch.setattr(
        tpu_test_utils,
        "tpu_device_owners",
        lambda *, include_self: (
            {"/dev/vfio/0": me, "/dev/vfio/1": me, "/dev/vfio/2": other}
            if include_self
            else {"/dev/vfio/2": other}
        ),
    )
    read_bytes = Path.read_bytes

    def cmdline(path):
        if str(path) == f"/proc/{other}/cmdline":
            return b"python\0hold.py\0"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", cmdline)
    holders = tpu_test_utils.tpu_device_holders()
    # Only pytest's own line is marked.
    assert f"{other} python hold.py" in holders
    (mine,) = [h for h in holders if h != f"{other} python hold.py"]
    assert mine.startswith(f"{me} (this process) ")


def test_launch_gives_the_relaunch_only_the_time_left(monkeypatch, tmp_path):
    """The relaunch gets what is left of the caller's timeout, not all of it,
    so both attempts together stay inside it."""
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    calls, timeouts = _fake_attempts(
        monkeypatch, tmp_path, [([0], False), ([0, 1], True)]
    )
    fake_run_once = tpu_test_utils._run_torchrun_once

    def run_once_taking_100s(*args, **kwargs):
        now[0] += 100
        return fake_run_once(*args, **kwargs)

    monkeypatch.setattr(tpu_test_utils, "_run_torchrun_once", run_once_taking_100s)
    completed = _launch(tmp_path, timeout=600)
    assert completed.returncode == 0
    assert len(calls) == 2
    assert timeouts == [600, 500]


def test_read_worker_results_fails_on_an_unclean_exit(tmp_path):
    """Every rank wrote its result but the group was killed (e.g. it hung in
    teardown holding the chips): the test still fails."""
    for rank in range(2):
        (tmp_path / f"rank_{rank}.json").write_text(json.dumps({"rank": rank}))
    killed = subprocess.CompletedProcess([], -15, "", "")
    with pytest.raises(AssertionError, match="worker exit=-15"):
        tpu_test_utils.read_worker_results(tmp_path, 2, killed)
    ok = subprocess.CompletedProcess([], 0, "", "")
    assert tpu_test_utils.read_worker_results(tmp_path, 2, ok) == [
        {"rank": 0},
        {"rank": 1},
    ]


def test_run_once_ends_a_hung_bring_up_at_the_init_deadline(tmp_path):
    """A group whose ranks never bring up their TPU is killed at
    `init_timeout`, well before the launch timeout."""
    returncode, init_timed_out = tpu_test_utils._run_torchrun_once(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        tmp_path,
        world_size=2,
        env={},
        cwd=tmp_path,
        timeout=120,
        init_timeout=1,
        log_path=tmp_path / "attempt.log",
    )
    assert init_timed_out
    assert returncode is not None and returncode != 0


def test_run_once_ends_a_hang_after_bring_up_at_the_launch_timeout(tmp_path):
    """A group whose ranks brought up their TPU and then hang (e.g. inside
    `check`) is killed at the launch timeout, not reported as a bring-up
    failure."""
    (tmp_path / TPU_READY_MARKER.format(0)).touch()
    returncode, init_timed_out = tpu_test_utils._run_torchrun_once(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        tmp_path,
        world_size=1,
        env={},
        cwd=tmp_path,
        timeout=1,
        # 0, so the first poll checks the bring-up records before the launch
        # timeout stops the second.
        init_timeout=0,
        log_path=tmp_path / "attempt.log",
    )
    assert not init_timed_out
    assert returncode is not None and returncode != 0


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


@pytest.mark.parametrize(
    "sigkill_delay", [0.0, 1.0, None], ids=["immediate", "delayed", "never"]
)
def test_reap_worker_session_kills_separate_session_worker_on_release_timeout(
    monkeypatch, tmp_path, sigkill_delay
):
    """On a TPU release timeout, SIGKILL recorded separate-session workers, wait
    up to a limit for them to exit, and include holder PIDs, exit code, and log
    tail in the error. Delaying or dropping the SIGKILL stands in for a worker
    still closing its device nodes after the signal is sent."""
    import contextlib
    import signal
    import subprocess
    import textwrap
    import threading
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
    if sigkill_delay is None:
        monkeypatch.setattr(tpu_test_utils, "_SIGKILL_EXIT_TIMEOUT_S", 0.5)

    real_kill = os.kill
    timers: list[threading.Timer] = []
    worker_pid: int | None = None

    def slow_kill(pid, sig):
        if pid != worker_pid or sig != signal.SIGKILL:
            real_kill(pid, sig)
        elif sigkill_delay is not None:
            timers.append(threading.Timer(sigkill_delay, real_kill, (pid, sig)))
            timers[-1].start()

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
            monkeypatch.setattr(os, "kill", slow_kill)

            with pytest.raises(RuntimeError) as exc_info:
                tpu_test_utils.reap_worker_session(proc, log_path, grace=0.5)
            worker_stat = tpu_test_utils._proc_stat(worker_pid)

        msg = str(exc_info.value)
        assert "TPU still held by PIDs 99999" in msg
        # SIGTERM stopped the handler-less bootstrapper before the release wait.
        assert "bootstrap exit code -15" in msg
        assert "worker last line" in msg
        if sigkill_delay is None:
            # The wait gave up at its limit instead of hanging.
            assert worker_stat is not None and worker_stat[0] != "Z"
        else:
            assert worker_stat is None or worker_stat[0] == "Z", worker_stat
    finally:
        for timer in timers:
            timer.cancel()
        if worker_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                real_kill(worker_pid, signal.SIGKILL)


def test_reap_worker_session_leaves_reused_pid_alone(monkeypatch, tmp_path):
    """Once the caller reaps `process`, the OS may give its PID to an unrelated
    session leader, which must not be signalled, nor its group or descendants."""
    import contextlib
    import signal
    import subprocess
    import textwrap
    import time

    child_pid_file = tmp_path / "decoy_child.pid"
    log_path = tmp_path / "workers.log"
    log_path.write_text("", encoding="utf-8")
    decoy_script = tmp_path / "decoy.py"
    decoy_script.write_text(
        textwrap.dedent(
            f"""
            import os, subprocess, sys, time
            from pathlib import Path

            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            tmp = Path({str(child_pid_file)!r} + ".tmp")
            tmp.write_text(str(child.pid))
            os.replace(tmp, {str(child_pid_file)!r})
            time.sleep(60)
            """
        ),
        encoding="utf-8",
    )
    # A session leader like `process`, so `killpg(decoy.pid)` would reach it;
    # its child has a session of its own, which only the descendant walk finds.
    decoy = subprocess.Popen(
        [sys.executable, str(decoy_script)], start_new_session=True
    )
    decoy_child_pid: int | None = None
    try:
        deadline = time.monotonic() + 10
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        decoy_child_pid = int(child_pid_file.read_text())
        child_start = tpu_test_utils._proc_stat(decoy_child_pid)[2]

        proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        proc.wait(timeout=10)
        # The OS gave the reaped PID to the decoy.
        proc.pid = decoy.pid
        monkeypatch.setattr("tests.tpu_release.wait_for_tpu_release", lambda: None)

        tpu_test_utils.reap_worker_session(proc, log_path, grace=5)

        # A signal is delivered asynchronously, so give it time to land.
        with pytest.raises(subprocess.TimeoutExpired):
            decoy.wait(timeout=1)
        stat = tpu_test_utils._proc_stat(decoy_child_pid)
        assert stat is not None and stat[0] != "Z" and stat[2] == child_start, stat
    finally:
        if decoy_child_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(decoy_child_pid, signal.SIGKILL)
        decoy.kill()
        decoy.wait()


def test_reap_worker_session_holds_the_pid_until_the_group_kill(monkeypatch, tmp_path):
    """`process` stays unreaped through the TPU release wait and the final group
    SIGKILL, so its PID, which is also the group's PGID, cannot be reused before
    that SIGKILL."""
    import signal
    import subprocess

    log_path = tmp_path / "workers.log"
    log_path.write_text("", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )

    def state():
        stat = tpu_test_utils._proc_stat(proc.pid)
        return proc.returncode, stat and stat[0]

    at_release = []
    at_group_kill = []
    real_killpg = os.killpg

    def recording_killpg(pgid, sig):
        if pgid == proc.pid and sig == signal.SIGKILL:
            at_group_kill.append(state())
        real_killpg(pgid, sig)

    monkeypatch.setattr(
        "tests.tpu_release.wait_for_tpu_release", lambda: at_release.append(state())
    )
    monkeypatch.setattr(os, "killpg", recording_killpg)
    try:
        tpu_test_utils.reap_worker_session(proc, log_path, grace=5)
    finally:
        if proc.returncode is None:
            proc.kill()
            proc.wait()

    # SIGTERM stopped it; it was still an unreaped zombie at both points.
    assert at_release == [(None, "Z")]
    assert at_group_kill == [(None, "Z")]
    assert proc.returncode == -15
