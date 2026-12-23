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

import contextlib
import gc
import multiprocessing
import os
import queue
import sys
import traceback
from collections.abc import Callable, Iterator
from typing import Any

import pytest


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

_TPU_LAUNCH_ENV_KEYS = _LAUNCH_ENV_KEYS + (
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)


@contextlib.contextmanager
def isolated_tpu_launch_env() -> Iterator[None]:
    """Save, clear, and restore TPU bootstrap env vars around an engine run.

    ``TpuPlatform`` writes ``TORCH_TPU_TOPOLOGY`` and
    ``TORCH_TPU_SLICEBUILDER_ADDRESSES`` for the engine's world size and keeps
    an existing ``TORCH_TPU_TOPOLOGY`` (for multi-host DP children), so a test
    at one TP size breaks a later test at another TP size in the same process.
    """
    saved = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    try:
        for k in _TPU_LAUNCH_ENV_KEYS:
            os.environ.pop(k, None)
        yield
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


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


def launch_torchrun_workers(
    script: Any,
    result_dir: Any,
    *,
    world_size: int,
    env: dict[str, str],
    cwd: Any,
    timeout: float,
) -> Any:
    """Runs `script --worker` on `world_size` ranks; returns the completed
    process. Keep `timeout` under pytest's, so that this, not pytest, ends a
    hung launch and the workers are reaped."""
    import os
    import signal
    import subprocess
    import sys

    process = subprocess.Popen(
        [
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
        ],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    output = ""
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.output or ""
    finally:
        # Also on pytest's own timeout, which raises out of communicate(): the
        # workers run in their own session and would keep holding the chips.
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=60)
    return subprocess.CompletedProcess(process.args, process.returncode, output, "")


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
    """Every rank's result; fails the test if a rank reported an error."""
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
    assert not errors, (errors, (completed.stdout or "")[-4000:])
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
        from vllm.distributed.parallel_state import init_distributed_environment

        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=int(os.environ["LOCAL_RANK"]),
            distributed_init_method="env://",
            backend="tpu_dist",
        )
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
