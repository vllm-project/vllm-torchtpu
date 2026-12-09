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
"""Unit and multi-process tests for DPShmMaxReducer."""

from __future__ import annotations

from datetime import timedelta
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import socket
import tempfile
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout
from vllm.distributed import parallel_state

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner import dp_shm_reduce
from vllm_torchtpu.runner.dp_shm_reduce import DPShmMaxReducer, MAX_VALUES
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_workers(
    world_size: int,
    fn: Any,
    args: tuple[Any, ...],
    timeout_s: float = 60.0,
) -> list[Any]:
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=fn,
            args=(rank, world_size, port, result_queue, *args),
        )
        for rank in range(world_size)
    ]
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + timeout_s
        for p in procs:
            remaining = max(0.1, deadline - time.monotonic())
            p.join(timeout=remaining)
            if p.is_alive():
                raise TimeoutError(
                    f"Worker pid={p.pid} did not finish within {timeout_s}s"
                )
        for p in procs:
            assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
        results = [result_queue.get(timeout=5.0) for _ in range(world_size)]
        results.sort(key=lambda item: item[0])
        return [payload for _, payload in results]
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5.0)
        result_queue.close()


def _init_gloo_group(
    rank: int,
    world_size: int,
    port: int,
    *,
    cpu_timeout: timedelta | None = None,
) -> Any:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    return SimpleNamespace(
        rank_in_group=rank,
        world_size=world_size,
        cpu_group=dist.group.WORLD,
        cpu_timeout=cpu_timeout,
    )


def _worker_matches_gloo(
    rank: int,
    world_size: int,
    port: int,
    result_queue: Any,
    shm_dir: str,
    num_steps: int,
) -> None:
    os.environ["VLLM_TPU_DP_SHM_REDUCE"] = "1"
    dp_group = _init_gloo_group(
        rank, world_size, port, cpu_timeout=timedelta(seconds=12.5)
    )
    try:
        reducer = DPShmMaxReducer.try_create(dp_group, shm_dir=shm_dir)
        assert reducer is not None
        assert reducer._timeout_s == 12.5
        if rank == 0:
            # Rank 0 unlinks the backing file before try_create returns.
            assert list(Path(shm_dir).iterdir()) == []
        try:
            leftover: list[Path] = []
            for step in range(num_steps):
                if step == 0:
                    vals = [0, 0, 0, 0, 0, 0, 0]
                elif step == 1:
                    vals = [-(10**12) + rank, -rank - 1, -5, 0, rank, 10**12 + rank, 7]
                else:
                    vals = [
                        (step * 17 + rank * 31) % 2048,
                        (step + rank) % 5,
                        (step * 3 + rank) % 64,
                        int((step + rank) % 4 == 0),
                        (rank + 1) if (step % world_size == rank) else 0,
                        (world_size - rank) if (step % world_size == rank) else 0,
                        (step * 7 + rank) % 33,
                    ]
                got = reducer.all_reduce_max(vals)
                t = torch.tensor(vals, dtype=torch.int64, device="cpu")
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=dp_group.cpu_group)
                expected = t.tolist()
                assert got == expected, f"step={step}: got {got} != expected {expected}"
                if step == 0:
                    leftover = list(Path(shm_dir).iterdir())
        finally:
            reducer.close()
        result_queue.put((rank, len(leftover)))
    finally:
        dist.destroy_process_group()


def _worker_skewed_double_buffer(
    rank: int,
    world_size: int,
    port: int,
    result_queue: Any,
    shm_dir: str,
) -> None:
    os.environ["VLLM_TPU_DP_SHM_REDUCE"] = "1"
    dp_group = _init_gloo_group(rank, world_size, port)
    try:
        reducer = DPShmMaxReducer.try_create(
            dp_group,
            shm_dir=shm_dir,
            spin_timeout_s=0.0005,
            backoff_sleep_s=0.0001,
        )
        assert reducer is not None
        assert reducer._timeout_s == default_pg_timeout.total_seconds()
        try:
            for step in range(40):
                if step % world_size == rank:
                    time.sleep(0.002)
                vals = [step * 100 + rank, 1000 - step - rank, rank]
                got = reducer.all_reduce_max(vals)
                expected = [step * 100 + (world_size - 1), 1000 - step, world_size - 1]
                assert got == expected, f"step={step}: {got} != {expected}"
            assert reducer.all_reduce_max([]) == []
        finally:
            reducer.close()
        result_queue.put((rank, True))
    finally:
        dist.destroy_process_group()


def _worker_fallback_case(
    rank: int,
    world_size: int,
    port: int,
    result_queue: Any,
    shm_dir: str,
    mode: str,
) -> None:
    os.environ["VLLM_TPU_DP_SHM_REDUCE"] = "1"
    dp_group = _init_gloo_group(rank, world_size, port)
    try:
        real_open = os.open
        real_mmap = mmap.mmap
        decoy_path: str | None = None
        target_dir = shm_dir

        if mode == "rank0_oserror":
            target_dir = os.path.join(shm_dir, "does_not_exist")
        elif mode == "missing_file" and rank == 1:
            def _missing_on_remote_host(
                path: Any, flags: int, *a: Any, **kw: Any
            ) -> int:
                if str(path).startswith(shm_dir):
                    raise FileNotFoundError(path)
                return real_open(path, flags, *a, **kw)

            os.open = _missing_on_remote_host  # type: ignore[assignment]
        elif mode == "identity_mismatch" and rank == 1:
            # Create decoy outside shm_dir so rank 0's directory check cannot
            # race with rank 1's cleanup.
            with tempfile.NamedTemporaryFile(delete=False) as decoy:
                decoy_path = decoy.name
                decoy.write(b"\x00" * 64)

            def _open_decoy(path: Any, flags: int, *a: Any, **kw: Any) -> int:
                if str(path).startswith(shm_dir) and decoy_path is not None:
                    return real_open(decoy_path, flags, *a, **kw)
                return real_open(path, flags, *a, **kw)

            os.open = _open_decoy  # type: ignore[assignment]
        elif mode == "nonce_mismatch" and rank == 1:
            def _zero_mmap(_fd: int, length: int, *a: Any, **kw: Any) -> mmap.mmap:
                return real_mmap(-1, length)

            mmap.mmap = _zero_mmap  # type: ignore[assignment]

        try:
            reducer = DPShmMaxReducer.try_create(dp_group, shm_dir=target_dir)
        finally:
            os.open = real_open  # type: ignore[assignment]
            mmap.mmap = real_mmap  # type: ignore[assignment]
            if decoy_path is not None and os.path.exists(decoy_path):
                os.unlink(decoy_path)

        leftover = (
            list(Path(shm_dir).iterdir())
            if rank == 0 and os.path.isdir(shm_dir)
            else []
        )
        result_queue.put((rank, (reducer is None, len(leftover))))
    finally:
        dist.destroy_process_group()


def _worker_default_off(
    rank: int,
    world_size: int,
    port: int,
    result_queue: Any,
    shm_dir: str,
) -> None:
    os.environ.pop("VLLM_TPU_DP_SHM_REDUCE", None)
    dp_group = _init_gloo_group(rank, world_size, port)
    try:
        reducer = DPShmMaxReducer.try_create(dp_group, shm_dir=shm_dir)
        leftover = list(Path(shm_dir).iterdir()) if rank == 0 else []
        result_queue.put((rank, (reducer is None, len(leftover))))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_shm_max_reduce_matches_gloo_and_unlinks_file(
    tmp_path: Path, world_size: int
) -> None:
    if not dp_shm_reduce._is_supported_host():
        pytest.skip("DPShmMaxReducer requires Linux x86_64")
    leftovers = _run_workers(
        world_size,
        _worker_matches_gloo,
        (str(tmp_path), 100),
    )
    assert leftovers == [0] * world_size
    assert list(tmp_path.iterdir()) == []


def test_shm_double_buffering_under_rank_skew(tmp_path: Path) -> None:
    if not dp_shm_reduce._is_supported_host():
        pytest.skip("DPShmMaxReducer requires Linux x86_64")
    results = _run_workers(
        4,
        _worker_skewed_double_buffer,
        (str(tmp_path),),
    )
    assert results == [True] * 4
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "mode",
    ["missing_file", "rank0_oserror", "identity_mismatch", "nonce_mismatch"],
)
def test_try_create_fallback_paths_clean_up_and_return_none(
    tmp_path: Path, mode: str
) -> None:
    if not dp_shm_reduce._is_supported_host():
        pytest.skip("DPShmMaxReducer requires Linux x86_64")
    results = _run_workers(
        2,
        _worker_fallback_case,
        (str(tmp_path), mode),
    )
    assert results == [(True, 0), (True, 0)]
    assert list(tmp_path.iterdir()) == []


def test_default_off_disables_shm_reducer(tmp_path: Path) -> None:
    results = _run_workers(
        2,
        _worker_default_off,
        (str(tmp_path),),
    )
    assert results == [(True, 0), (True, 0)]
    assert list(tmp_path.iterdir()) == []


def test_try_create_returns_none_for_trivial_or_unsupported_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_DP_SHM_REDUCE", "1")
    assert (
        DPShmMaxReducer.try_create(
            SimpleNamespace(
                rank_in_group=0, world_size=2, cpu_group=None, cpu_timeout=None
            )
        )
        is None
    )
    assert (
        DPShmMaxReducer.try_create(
            SimpleNamespace(
                rank_in_group=0, world_size=1, cpu_group=object(), cpu_timeout=None
            )
        )
        is None
    )
    if dp_shm_reduce._is_supported_host():
        with pytest.raises(ValueError, match="timeout_s"):
            DPShmMaxReducer.try_create(
                SimpleNamespace(
                    rank_in_group=0,
                    world_size=2,
                    cpu_group=object(),
                    cpu_timeout=None,
                ),
                timeout_s=0.0,
            )
    monkeypatch.setattr(dp_shm_reduce, "_is_supported_host", lambda: False)
    assert (
        DPShmMaxReducer.try_create(
            SimpleNamespace(
                rank_in_group=0, world_size=4, cpu_group=object(), cpu_timeout=None
            )
        )
        is None
    )


def test_validation_timeout_and_close_semantics() -> None:
    total_bytes = (
        dp_shm_reduce._HEADER_INT64S
        + dp_shm_reduce._NUM_BUFFERS * 2 * dp_shm_reduce._SLOT_INT64S
    ) * dp_shm_reduce._INT64_BYTES

    with pytest.raises(ValueError, match="world_size"):
        mm_bad = mmap.mmap(-1, total_bytes)
        try:
            DPShmMaxReducer(mm_bad, rank=0, world_size=1)
        finally:
            mm_bad.close()

    with pytest.raises(ValueError, match="out of range"):
        mm_bad = mmap.mmap(-1, total_bytes)
        try:
            DPShmMaxReducer(mm_bad, rank=2, world_size=2)
        finally:
            mm_bad.close()

    with pytest.raises(ValueError, match="timeout_s"):
        mm_bad = mmap.mmap(-1, total_bytes)
        try:
            DPShmMaxReducer(mm_bad, rank=0, world_size=2, timeout_s=0.0)
        finally:
            mm_bad.close()

    mm = mmap.mmap(-1, total_bytes)
    reducer = DPShmMaxReducer(
        mm,
        rank=0,
        world_size=2,
        spin_timeout_s=0.005,
        backoff_sleep_s=0.001,
        spin_check_interval=1,
        timeout_s=0.02,
    )
    with pytest.raises(ValueError, match="at most"):
        reducer.all_reduce_max([0] * (MAX_VALUES + 1))

    with pytest.raises(TimeoutError, match="--cpu-distributed-timeout-seconds"):
        reducer.all_reduce_max([1, 2, 3])

    # Reusing a timed-out reducer is rejected because its seq was published.
    with pytest.raises(RuntimeError, match="previous timeout"):
        reducer.all_reduce_max([1, 2, 3])

    reducer.close()
    # Second close is a no-op; reducing after close raises.
    reducer.close()
    with pytest.raises(RuntimeError, match="closed"):
        reducer.all_reduce_max([1])


def test_dp_shm_env_var_is_out_of_compile_cache_key() -> None:
    assert "VLLM_TPU_DP_SHM_REDUCE" in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def test_runner_dp_coordinated_step_uses_shm_reducer_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_reducer = MagicMock(spec=DPShmMaxReducer)
    fake_reducer.all_reduce_max.return_value = [24, 2, 5, 1, 3, 2, 11]

    created_groups: list[Any] = []

    def _fake_try_create(dp_group: Any) -> DPShmMaxReducer:
        created_groups.append(dp_group)
        return fake_reducer

    monkeypatch.setattr(DPShmMaxReducer, "try_create", staticmethod(_fake_try_create))
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Gloo all_reduce must not run when SHM reducer is active")
        ),
    )

    group = SimpleNamespace(
        rank_in_group=1, world_size=4, cpu_group=object(), cpu_timeout=None
    )
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)

    runner = object.__new__(TPUModelRunner)
    runner._dp_lockstep_enabled = lambda: True  # type: ignore[method-assign]
    runner.num_tokens_paddings = [16, 32, 64]

    bucket, num_chunks = runner._dp_coordinated_step(
        local_num_tokens=10,
        local_num_chunks=1,
        local_num_reqs=3,
        has_encoder_inputs=False,
        local_any_decode=True,
        local_prompt_logprob_rows=4,
    )
    assert bucket == 32
    assert num_chunks == 2
    assert runner._dp_step_max_reqs == 5
    assert runner._dp_step_has_encoder_inputs is True
    assert runner._dp_step_prompt_logprob_rows == 11
    assert runner._dp_step_other_decode is True
    assert len(created_groups) == 1
    fake_reducer.all_reduce_max.assert_called_once_with([10, 1, 3, 0, 2, 3, 4])

    # Second step reuses the cached reducer without re-running try_create.
    runner._dp_coordinated_step(10, 1)
    assert len(created_groups) == 1
    assert fake_reducer.all_reduce_max.call_count == 2

    runner.close_dp_shm_reducer()
    fake_reducer.close.assert_called_once_with()
    assert runner._dp_shm_reducer is None


def test_runner_dp_coordinated_step_caches_none_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try_create_calls = 0
    gloo_calls = 0

    def _fake_try_create(_dp_group: Any) -> None:
        nonlocal try_create_calls
        try_create_calls += 1
        return None

    def _fake_all_reduce(t: torch.Tensor, op: Any = None, group: Any = None) -> None:
        nonlocal gloo_calls
        gloo_calls += 1

    monkeypatch.setattr(DPShmMaxReducer, "try_create", staticmethod(_fake_try_create))
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    group = SimpleNamespace(
        rank_in_group=0, world_size=4, cpu_group=object(), cpu_timeout=None
    )
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)

    runner = object.__new__(TPUModelRunner)
    runner._dp_lockstep_enabled = lambda: True  # type: ignore[method-assign]
    runner.num_tokens_paddings = [16, 32]

    assert runner._dp_coordinated_step(10, 1) == (16, 1)
    assert runner._dp_coordinated_step(20, 2) == (32, 2)
    assert try_create_calls == 1
    assert gloo_calls == 2


def test_runner_dp_coordinated_step_raises_on_missing_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_bytes = (
        dp_shm_reduce._HEADER_INT64S
        + dp_shm_reduce._NUM_BUFFERS * 2 * dp_shm_reduce._SLOT_INT64S
    ) * dp_shm_reduce._INT64_BYTES
    mm = mmap.mmap(-1, total_bytes)
    reducer = DPShmMaxReducer(
        mm,
        rank=0,
        world_size=2,
        spin_timeout_s=0.005,
        backoff_sleep_s=0.001,
        spin_check_interval=1,
        timeout_s=0.02,
    )
    monkeypatch.setattr(
        DPShmMaxReducer, "try_create", staticmethod(lambda _g: reducer)
    )
    group = SimpleNamespace(
        rank_in_group=0,
        world_size=2,
        cpu_group=object(),
        cpu_timeout=None,
    )
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)

    runner = object.__new__(TPUModelRunner)
    runner._dp_lockstep_enabled = lambda: True  # type: ignore[method-assign]
    runner.num_tokens_paddings = [16, 32]
    try:
        with pytest.raises(TimeoutError, match="--cpu-distributed-timeout-seconds"):
            runner._dp_coordinated_step(10, 1)
    finally:
        runner.close_dp_shm_reducer()
