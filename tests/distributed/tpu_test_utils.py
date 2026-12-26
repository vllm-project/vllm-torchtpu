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
"""Helpers for tests that must not retain TPU runtime state in pytest."""

import gc
import multiprocessing
import queue
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from tests.tpu_release import tpu_device_owners, wait_for_tpu_release


def _isolated_test_worker(target: Callable[[], None], result_queue: Any) -> None:
    try:
        target()
    except pytest.skip.Exception as exc:
        result_queue.put(("SKIP", str(exc)))
    except BaseException:
        result_queue.put(("ERROR", traceback.format_exc()))
    else:
        result_queue.put(("OK", None))
    finally:
        # TODO: Remove once torch_tpu releases TpuPinnedAllocator buffers before
        # destroying the PJRT client in `_shutdown_runtime()`. Otherwise
        # `Py_FinalizeEx` GC can free pinned CPU tensors (for example from
        # `.to("cpu", non_blocking=True)`) after PJRT teardown and segfault in
        # `DeallocatePremapped`.
        try:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and hasattr(torch_mod, "_dynamo"):
                torch_mod._dynamo.reset()
        finally:
            gc.collect()


def run_in_isolated_process(
    target: Callable[[], None], *, timeout: float = 600
) -> None:
    """Run a TPU test in a spawned process and propagate its result.

    PJRT keeps TPU device handles alive for the lifetime of its process. Running
    device tests in a child prevents those handles from blocking later tests
    that start their own engine processes.
    """
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(target=_isolated_test_worker, args=(target, result_queue))
    try:
        process.start()
        process.join(timeout)
        if process.is_alive():
            process.terminate()
            process.join()
            raise AssertionError(f"Isolated TPU test timed out after {timeout} seconds")
        try:
            status, payload = result_queue.get(timeout=5)
        except queue.Empty as exc:
            raise AssertionError(
                "Isolated TPU test exited without reporting a result "
                f"(exitcode={process.exitcode})"
            ) from exc
    finally:
        result_queue.close()

    if status == "SKIP":
        pytest.skip(payload)
    if status == "ERROR":
        raise AssertionError(f"Isolated TPU test failed:\n{payload}")
    if process.exitcode != 0:
        raise AssertionError(f"Isolated TPU test crashed (exitcode={process.exitcode})")


def prepare_tpu_environment(world_size: int | None = None) -> None:
    """Prepare single-host TPU environment variables."""
    import torch
    import torch_tpu  # noqa: F401

    torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=world_size)


# Multichip tests that launch one worker per device with torchrun. The test
# file runs as the worker script: `<file> --worker --result-dir DIR`.

_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_XPROF_SESSION_ID",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_TOPOLOGY",
)


def torchrun_worker_env(world_size: int) -> dict[str, str]:
    """The environment for `world_size` single-host TPU workers; skips the test
    when TorchTPU or the devices are unavailable."""
    import os

    saved = {k: os.environ.get(k) for k in _LAUNCH_ENV_KEYS}
    try:
        for k in _LAUNCH_ENV_KEYS:
            os.environ.pop(k, None)
        prepare_tpu_environment(world_size=world_size)
        env = os.environ.copy()
    except ImportError as exc:
        pytest.skip(f"TorchTPU is unavailable: {exc}")
    except ValueError as exc:
        pytest.skip(f"{world_size} TPU devices are unavailable: {exc}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    env.setdefault("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "false")
    env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    env.setdefault("VLLM_USE_AOT_COMPILE", "0")
    return env


def _write_worker_env_changes(world_size: int, path: Any) -> None:
    """Runs in the child: writes what `torchrun_worker_env` adds to this
    process's environment."""
    import json
    import os

    env = torchrun_worker_env(world_size)
    changes = {k: v for k, v in env.items() if os.environ.get(k) != v}
    path.write_text(json.dumps(changes))


def torchrun_worker_env_in_child(world_size: int, scratch_dir: Any) -> dict[str, str]:
    """`torchrun_worker_env(world_size)` as a child process prepares it.

    TorchTPU reuses the first launch values it generated in a process, so a
    test whose `world_size` is not that of its lane's other tests would give
    them its topology, or get theirs. With the child, the pytest process keeps
    no memory of this topology.
    """
    import functools
    import json
    import os

    path = scratch_dir / "torchrun_worker_env.json"
    # With a 480 s launch, under the TPU lanes' pytest --timeout=600.
    run_in_isolated_process(
        functools.partial(_write_worker_env_changes, world_size, path), timeout=100
    )
    return {**os.environ, **json.loads(path.read_text())}


# A rank writes these as it starts up, so that the parent can tell how far a
# rank got even when it died before writing its result.
TPU_READY_MARKER = "rank_{}.tpu_ready"
IN_CHECK_MARKER = "rank_{}.in_check"
# Per-attempt limit for every rank to bring up its TPU. A healthy group takes
# well under a minute; a rank stuck in START_SESSION gives up after ~8 min.
INIT_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class RankRecord:
    """How far one rank got in a launch attempt."""

    rank: int
    tpu_ready: bool
    reached_check: bool


def read_rank_records(result_dir: Any, world_size: int) -> list[RankRecord]:
    return [
        RankRecord(
            rank=rank,
            tpu_ready=(result_dir / TPU_READY_MARKER.format(rank)).exists(),
            reached_check=(result_dir / IN_CHECK_MARKER.format(rank)).exists(),
        )
        for rank in range(world_size)
    ]


def init_failed_ranks(records: list[RankRecord]) -> list[int]:
    """Ranks that never brought up their TPU, if the attempt failed during
    TPU bring-up; empty when a rank reached `check`, whose failures are the
    test's own result. That includes a rank still stuck in bring-up while
    another rank is in `check`: the group did come up, so it is not retried."""
    if any(r.reached_check for r in records):
        return []
    return [r.rank for r in records if not r.tpu_ready]


def should_retry_launch(
    records: list[RankRecord], *, attempt: int, max_attempts: int
) -> bool:
    """Relaunch only when TPU bring-up failed and attempts are left."""
    return attempt < max_attempts and bool(init_failed_ranks(records))


def tpu_device_holders() -> list[str]:
    """`pid cmdline` of every process with a TPU device file open (as `fuser`
    on /dev/vfio/* would report), to tell a chip that an earlier test did not
    release from a runtime failure. The calling process is listed too, marked
    as such: a pytest process that brought up the TPU in an earlier test holds
    the chips the workers need."""
    import os
    from pathlib import Path

    holders = []
    for pid in sorted(set(tpu_device_owners(include_self=True).values())):
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue  # The process exited after the scan found it.
        cmd = cmdline.replace(b"\0", b" ").decode(errors="replace").strip()
        own = " (this process)" if pid == os.getpid() else ""
        holders.append(f"{pid}{own} {cmd[:120]}")
    return holders


def _clear_attempt_files(result_dir: Any, world_size: int) -> None:
    for rank in range(world_size):
        for name in (
            f"rank_{rank}.json",
            TPU_READY_MARKER.format(rank),
            IN_CHECK_MARKER.format(rank),
        ):
            (result_dir / name).unlink(missing_ok=True)


def _run_torchrun_once(
    command: list[str],
    result_dir: Any,
    *,
    world_size: int,
    env: dict[str, str],
    cwd: Any,
    timeout: float,
    init_timeout: float,
    log_path: Any,
) -> tuple[int | None, bool]:
    """One launch; returns (exit code, whether TPU bring-up timed out)."""
    import contextlib
    import os
    import signal
    import subprocess
    import time

    start = time.monotonic()
    init_timed_out = False
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed >= timeout:
                    break
                if elapsed >= init_timeout:
                    records = read_rank_records(result_dir, world_size)
                    if init_failed_ranks(records):
                        init_timed_out = True
                        break
                time.sleep(1)
        finally:
            # Also on pytest's own timeout, which raises out of the loop: the
            # workers run in their own session and would keep holding the chips.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return process.returncode, init_timed_out


def launch_torchrun_workers(
    script: Any,
    result_dir: Any,
    *,
    world_size: int,
    env: dict[str, str],
    cwd: Any,
    timeout: float,
    init_timeout: float = INIT_TIMEOUT_SECONDS,
    max_attempts: int = 2,
) -> Any:
    """Runs `script --worker` on `world_size` ranks; returns the completed
    process. Keep `timeout` under pytest's, so that this, not pytest, ends a
    hung launch and the workers are reaped. All attempts share `timeout`.

    If some rank never brings up its TPU (an error, or no TPU within
    `init_timeout`) and no rank reached `check`, the group is relaunched
    once. `script --worker` must call `run_torchrun_worker`, which writes the
    markers this reads: a group in which some rank has not written its
    `tpu_ready` marker after `init_timeout` is stopped as a failed TPU
    bring-up and started again."""
    import subprocess
    import sys
    import time

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={world_size}",
        str(script),
        "--worker",
        "--result-dir",
        str(result_dir),
    ]
    deadline = time.monotonic() + timeout
    outputs: list[str] = []
    returncode: int | None = None
    # TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4270): remove
    # the relaunch once the cause of the failed TPU bring-up is found and
    # fixed, and multichip launches no longer print "relaunching".
    for attempt in range(1, max_attempts + 1):
        _clear_attempt_files(result_dir, world_size)
        remaining = deadline - time.monotonic()
        log_path = result_dir / f"torchrun_attempt_{attempt}.log"
        returncode, init_timed_out = _run_torchrun_once(
            command,
            result_dir,
            world_size=world_size,
            env=env,
            cwd=cwd,
            timeout=remaining,
            init_timeout=min(init_timeout, remaining),
            log_path=log_path,
        )
        outputs.append(log_path.read_text(encoding="utf-8", errors="replace"))
        records = read_rank_records(result_dir, world_size)
        if not should_retry_launch(records, attempt=attempt, max_attempts=max_attempts):
            break
        if deadline - time.monotonic() < init_timeout:
            outputs.append(
                f"torchrun attempt {attempt} failed TPU bring-up; "
                "no time left to relaunch"
            )
            break
        how = f"timed out after {init_timeout:.0f}s" if init_timed_out else "failed"
        holders = tpu_device_holders()
        line = (
            f"torchrun attempt {attempt}/{max_attempts}: TPU bring-up {how} on "
            f"ranks {init_failed_ranks(records)}; processes holding TPU devices: "
            f"{holders or 'none'}; relaunching once they are released"
        )
        print(line, flush=True)
        outputs.append(line)
        try:
            # Leave the relaunch its bring-up time.
            wait_for_tpu_release(deadline - time.monotonic() - init_timeout)
        except RuntimeError as exc:
            outputs.append(f"not relaunching: {exc}")
            break
    return subprocess.CompletedProcess(command, returncode, "\n".join(outputs), "")


def _proc_stat(pid: int) -> tuple[str, int, str] | None:
    """Returns `(state, pgrp, starttime)` from `/proc/<pid>/stat`, or None."""
    from pathlib import Path

    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # Field 2 (comm) is wrapped in parentheses and may contain spaces or ')'.
    _, sep, rest = raw.rpartition(")")
    if not sep:
        return None
    fields = rest.split()
    if len(fields) <= 19:
        return None
    try:
        return fields[0], int(fields[2]), fields[19]
    except ValueError:
        return None


def _descendant_processes(root_pid: int) -> dict[int, str]:
    """Maps every descendant PID of `root_pid` to its `/proc/<pid>/stat` starttime."""
    from collections import deque
    from pathlib import Path

    descendants: dict[int, str] = {}
    queue: deque[int] = deque([root_pid])
    seen: set[int] = {root_pid}
    while queue:
        pid = queue.popleft()
        task_dir = Path(f"/proc/{pid}/task")
        try:
            child_files = list(task_dir.glob("*/children"))
        except OSError:
            continue
        for child_file in child_files:
            try:
                text = child_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for token in text.split():
                try:
                    child_pid = int(token)
                except ValueError:
                    continue
                if child_pid in seen:
                    continue
                seen.add(child_pid)
                stat = _proc_stat(child_pid)
                if stat is not None:
                    descendants[child_pid] = stat[2]
                    queue.append(child_pid)
    return descendants


def _process_group_alive(pgid: int) -> bool:
    """Whether any non-zombie process still belongs to process group `pgid`."""
    import os
    from pathlib import Path

    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return True
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        stat = _proc_stat(int(entry.name))
        if stat is not None and stat[1] == pgid and stat[0] != "Z":
            return True
    return False


def _kill_recorded_processes(recorded: dict[int, str]) -> dict[int, str]:
    """SIGKILLs any recorded PID that still has the same `/proc` start time
    and returns the PIDs it signalled."""
    import contextlib
    import os
    import signal

    killed: dict[int, str] = {}
    for pid, start_ticks in recorded.items():
        stat = _proc_stat(pid)
        if stat is not None and stat[2] == start_ticks:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
                killed[pid] = start_ticks
    return killed


# SIGKILL returns before the target closes its device nodes.
_SIGKILL_EXIT_TIMEOUT_S = 10.0


def _wait_killed_processes_exit(killed: dict[int, str], timeout: float) -> None:
    """Polls until every killed PID is gone or a zombie, up to `timeout`."""
    import time

    def running(pid: int, start_ticks: str) -> bool:
        stat = _proc_stat(pid)
        return stat is not None and stat[2] == start_ticks and stat[0] != "Z"

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(
        running(pid, start_ticks) for pid, start_ticks in killed.items()
    ):
        time.sleep(0.05)


def reap_worker_session(process: Any, log_path: Any, *, grace: float = 60) -> str:
    """Stops the session `process` leads, waits until no process holds a TPU
    chip and returns the workers' log. Raises if the chips stay held. If the
    caller already reaped `process`, sends nothing to its PID or group and only
    waits for the chips."""
    import contextlib
    import os
    import signal
    import time
    from pathlib import Path

    from tests.tpu_release import wait_for_tpu_release

    # Record descendants before SIGTERM: torchrun starts each worker in its own
    # session, so only torchrun stops them cleanly, and a timeout must SIGKILL
    # surviving workers directly so the next test gets the chips back.
    #
    # `process.pid` is also the group's PGID. Until `process` is reaped, its PID
    # (at worst a zombie's) cannot be reused, so `process` is reaped only after
    # the final group SIGKILL. If the caller already reaped it, the PID may name
    # an unrelated process or group, so nothing is sent to that PID or its group.
    owns_pid = process.returncode is None
    recorded = _descendant_processes(process.pid) if owns_pid else {}
    if owns_pid:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)
        # `process` is often a thin bootstrapper with no SIGTERM handler that
        # exits immediately; wait for the whole group (including torchrun) to
        # finish stopping its workers, up to `grace`. The zombie bootstrapper
        # does not count as alive.
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and _process_group_alive(process.pid):
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    release_error: RuntimeError | None = None
    try:
        wait_for_tpu_release()
    except RuntimeError as exc:
        release_error = exc
    finally:
        if owns_pid:
            recorded.update(_descendant_processes(process.pid))
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
        killed = _kill_recorded_processes(recorded)
        process.wait()
        _wait_killed_processes_exit(killed, _SIGKILL_EXIT_TIMEOUT_S)
    log_text = Path(log_path).read_text(errors="replace")
    if release_error is not None:
        raise RuntimeError(
            f"{release_error}; bootstrap exit code {process.returncode}, "
            f"log tail:\n{log_text[-4000:]}"
        ) from release_error
    return log_text


def read_worker_results(result_dir: Any, world_size: int, completed: Any) -> list:
    """Every rank's result; fails the test if a rank reported an error or the
    worker group did not exit cleanly (e.g. it hung after writing results and
    was killed at the deadline)."""
    import json

    results = []
    for rank in range(world_size):
        path = result_dir / f"rank_{rank}.json"
        results.append(
            json.loads(path.read_text())
            if path.exists()
            else {"rank": rank, "error": "missing worker result"}
        )
    errors = [r for r in results if "error" in r]
    assert completed.returncode == 0 and not errors, (
        f"worker exit={completed.returncode}",
        errors,
        (completed.stdout or "")[-4000:],
    )
    return results


def run_torchrun_worker(result_dir: Any, check: Callable[[int], dict]) -> None:
    """Worker side: joins torch.distributed and vLLM's world, runs
    `check(rank)` and writes the rank's result for read_worker_results."""
    import json
    import os

    import torch
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    result: dict[str, object] = {"rank": rank, "world": world}
    initialized = False
    try:
        dist.init_process_group(backend="tpu_dist")
        initialized = True
        torch.empty((1,), device="tpu").cpu()
        (result_dir / TPU_READY_MARKER.format(rank)).touch()
        from vllm.distributed.parallel_state import init_distributed_environment

        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=int(os.environ["LOCAL_RANK"]),
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        (result_dir / IN_CHECK_MARKER.format(rank)).touch()
        result["check"] = check(rank)
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        traceback.print_exc()
        result["error"] = repr(exc)
    finally:
        (result_dir / f"rank_{rank}.json").write_text(json.dumps(result, indent=2))
        if rank == 0:
            print("RESULT rank0", json.dumps(result), flush=True)
        if initialized:
            try:
                dist.destroy_process_group()
            except Exception:
                traceback.print_exc()
    if "error" in result:
        raise SystemExit(1)
