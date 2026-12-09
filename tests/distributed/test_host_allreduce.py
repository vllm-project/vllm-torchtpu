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
"""HostMaxAllReduce against gloo's all_reduce(MAX)."""

import errno
import multiprocessing
import os
import platform
import random
import time
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.distributed.host_allreduce import HostMaxAllReduce, usable

LENGTH = 10
STEPS = 200
DEADLINE_S = 120

x86_only = pytest.mark.skipif(
    platform.machine() not in ("x86_64", "AMD64"), reason="x86-only reducer"
)


def _blocks() -> set[str]:
    return {p for p in os.listdir("/dev/shm") if p.startswith("vllm_tpu_dp_max_")}


def _run_ranks(target, world: int, init_file: str) -> None:
    """Run `target(rank, world, init_file)` in `world` spawned processes. A
    rank's exception exits it non-zero; then, or at the deadline, every rank
    still running is killed so none waits on a collective."""
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=target, args=(rank, world, init_file))
        for rank in range(world)
    ]
    for proc in procs:
        proc.start()
    deadline = time.monotonic() + DEADLINE_S
    try:
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            if any(p.exitcode not in (None, 0) for p in procs):
                break
            time.sleep(0.05)
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
            proc.join()
    assert [proc.exitcode for proc in procs] == [0] * world


def _init(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )


def _check_against_gloo(group: dist.ProcessGroup, seed: int) -> None:
    reduce = HostMaxAllReduce(group, LENGTH, timeout_s=60)
    rng = random.Random(seed)
    sent, got = [], []
    for _ in range(STEPS):
        values = torch.tensor(
            [rng.randint(-(10**12), 10**12) for _ in range(LENGTH)],
            dtype=torch.int64,
        )
        if rng.random() < 0.2:  # ranks arrive out of step
            time.sleep(rng.random() * 2e-3)
        sent.append(values)
        got.append(reduce(values))
    # Checked once at the end, so the steps above ran without a resync.
    expected = torch.stack(sent)
    dist.all_reduce(expected, op=dist.ReduceOp.MAX, group=group)
    assert torch.equal(torch.stack(got), expected)


def _whole_world_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    assert usable(group)
    _check_against_gloo(group, seed=rank)
    dist.destroy_process_group()


@x86_only
def test_host_max_allreduce_matches_gloo(tmp_path):
    before = _blocks()
    _run_ranks(_whole_world_worker, 4, str(tmp_path / "init"))
    # Only blocks this test's ranks created count: another process on the host
    # may hold its own.
    assert not _blocks() - before


def _subgroup_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    # Like the DP groups under TP=2: group [1, 3]'s rank 0 is global rank 1.
    groups = [dist.new_group([0, 2], backend="gloo")]
    groups.append(dist.new_group([1, 3], backend="gloo"))
    _check_against_gloo(groups[rank % 2], seed=rank)
    dist.destroy_process_group()


@x86_only
def test_subgroups_whose_rank_0_is_not_global_rank_0(tmp_path):
    before = _blocks()
    _run_ranks(_subgroup_worker, 4, str(tmp_path / "init"))
    assert not _blocks() - before


def _setup_failure_worker(rank: int, world: int, init_file: str) -> None:
    """Rank 0 cannot size the block, or rank 1 cannot map it (see FAILURES)."""
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    failing_rank, target = FAILURES[os.environ["HOST_ALLREDUCE_FAILURE"]]
    error = OSError(errno.ENOSPC, "No space left on device")
    fail = (
        patch(target, side_effect=error, create=True)
        if rank == failing_rank
        else nullcontext()
    )
    with fail, pytest.raises(RuntimeError, match="/dev/shm"):
        HostMaxAllReduce(group, 2, timeout_s=10)
    dist.destroy_process_group()


FAILURES = {
    "create": (0, "os.ftruncate"),
    "map": (1, "vllm_torchtpu.distributed.host_allreduce.open"),
}


@x86_only
@pytest.mark.parametrize("failure", list(FAILURES))
def test_a_failed_setup_fails_every_rank_and_leaves_no_file(
    tmp_path, monkeypatch, failure
):
    monkeypatch.setenv("HOST_ALLREDUCE_FAILURE", failure)
    before = _blocks()
    _run_ranks(_setup_failure_worker, 2, str(tmp_path / "init"))
    assert not _blocks() - before


@pytest.mark.parametrize(
    ("same_node", "machine", "expected"),
    [
        ([True, True], "x86_64", True),
        ([True, False], "x86_64", False),
        ([True, True], "aarch64", False),
    ],
)
def test_usable_needs_one_x86_host(monkeypatch, same_node, machine, expected):
    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(
        parallel_state, "in_the_same_node_as", lambda group, source_rank: same_node
    )
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert usable(None) is expected


def _timeout_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    reduce = HostMaxAllReduce(group, 2, timeout_s=0.5)
    if rank == 0:  # rank 1 never publishes its step
        with pytest.raises(TimeoutError, match="rank 1"):
            reduce(torch.zeros(2, dtype=torch.int64))
    # Rank 1 waits here for rank 0's timeout (a CPU tensor, so no accelerator).
    dist.all_reduce(torch.zeros(1), group=group)
    dist.destroy_process_group()


@x86_only
def test_a_rank_that_never_publishes_times_out(tmp_path):
    _run_ranks(_timeout_worker, 2, str(tmp_path / "init"))
