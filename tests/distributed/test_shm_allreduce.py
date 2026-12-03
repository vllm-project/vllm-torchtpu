# SPDX-License-Identifier: Apache-2.0
"""The shared-memory DP all-reduce returns gloo's MAX on every call."""

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.multiprocessing as mp

from vllm_torchtpu.distributed import shm_allreduce

pytestmark = pytest.mark.cpu_test

WORLD = 8
CALLS = 3000


def _rank_main(rank: int, init_file: str, enabled: bool, queue) -> None:
    os.environ["VLLM_TPU_SHM_DP_ALLREDUCE"] = "1" if enabled else "0"
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD
    )
    group = SimpleNamespace(
        rank_in_group=rank, world_size=WORLD, cpu_group=torch.distributed.group.WORLD
    )
    # Every rank draws every rank's values, so the expected MAX needs no gloo
    # call in the loop: ranks drift apart as far as the 2-slot table lets them.
    generators = [torch.Generator().manual_seed(r) for r in range(WORLD)]
    mismatches = 0
    for call in range(CALLS):
        # The 2 sites interleave unevenly, as decode and prefill steps do.
        site, width = ("step_start", 10) if call % 3 else ("decoder_replay", 1)
        values = [
            torch.randint(-(2**62), 2**62, (width,), generator=g) for g in generators
        ]
        t = values[rank].clone()
        shm_allreduce.dp_all_reduce_max(t, group, site)
        mismatches += int(not torch.equal(t, torch.stack(values).amax(dim=0)))
    paths = {s: r is not None for s, r in shm_allreduce._reducers.items()}
    queue.put((rank, mismatches, paths))
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("enabled", [True, False])
def test_matches_gloo_max_on_every_rank(enabled):
    with tempfile.TemporaryDirectory() as tmp:
        context = mp.get_context("spawn")
        queue = context.Queue()
        procs = [
            context.Process(target=_rank_main, args=(r, f"{tmp}/init", enabled, queue))
            for r in range(WORLD)
        ]
        for p in procs:
            p.start()
        try:
            results = sorted(queue.get(timeout=300) for _ in procs)
            for p in procs:
                p.join(timeout=60)
        finally:
            # A timeout or a failed rank must not leave the others running.
            for p in procs:
                if p.is_alive():
                    p.kill()
    assert [r[1] for r in results] == [0] * WORLD
    expected_path = {"step_start": enabled, "decoder_replay": enabled}
    assert all(r[2] == expected_path for r in results)
    assert not _tables()


def _tables() -> set[str]:
    return {f for f in os.listdir("/dev/shm") if f.startswith("vllm_tpu_dp_")}


@pytest.mark.parametrize(
    "machine, failing, shared",
    [
        ("x86_64", None, True),
        ("x86_64", "_create_table", False),
        ("x86_64", "ShmMaxAllReduce", False),
        ("aarch64", None, False),
    ],
)
def test_switch_on_falls_back_to_gloo_and_warns(monkeypatch, machine, failing, shared):
    # One rank stands in for the group: the gathers return its own object.
    monkeypatch.setenv("VLLM_TPU_SHM_DP_ALLREDUCE", "1")
    monkeypatch.setattr(shm_allreduce, "_reducers", {})
    monkeypatch.setattr(shm_allreduce.platform, "machine", lambda: machine)
    log = MagicMock()
    monkeypatch.setattr(shm_allreduce, "logger", log)
    gloo = []
    dist = torch.distributed
    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, obj, group: out.__setitem__(0, obj)
    )
    monkeypatch.setattr(dist, "barrier", lambda group: None)
    monkeypatch.setattr(dist, "all_reduce", lambda t, op, group: gloo.append(op))
    if failing is not None:  # rank 0 cannot create the file, or cannot map it

        def fail(*args):
            raise OSError(f"{failing} failed")

        monkeypatch.setattr(shm_allreduce, failing, fail)
    before = _tables()
    group = SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None)
    for _ in range(3):
        t = torch.tensor([5, -3], dtype=torch.int64)
        shm_allreduce.dp_all_reduce_max(t, group, "step_start")
        assert t.tolist() == [5, -3]
    assert (shm_allreduce._reducers["step_start"] is not None) == shared
    assert gloo == ([] if shared else [dist.ReduceOp.MAX] * 3)
    assert log.warning.called != shared
    assert _tables() == before  # rank 0 removed its table file
