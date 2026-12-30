# SPDX-License-Identifier: Apache-2.0
"""HostMaxAllReduce against gloo's all_reduce(MAX)."""

import os
import platform
import random
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_torchtpu.distributed.host_allreduce import HostMaxAllReduce, usable

WORLD = 4
LENGTH = 10
STEPS = 200


def _worker(rank: int, init_file: str, failures) -> None:
    try:
        dist.init_process_group(
            "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD
        )
        group = dist.new_group(backend="gloo")
        assert usable(group)
        reduce = HostMaxAllReduce(group, LENGTH, timeout_s=60)
        rng = random.Random(rank)
        sent, got = [], []
        for _ in range(STEPS):
            values = torch.tensor(
                [rng.randint(-(10**12), 10**12) for _ in range(LENGTH)],
                dtype=torch.int64,
            )
            if rng.random() < 0.2:  # ranks arrive out of step
                time.sleep(rng.random() * 2e-3)
            sent.append(values)
            if rng.random() < 0.5:
                got.append(reduce(values))
            else:  # post, work while peers catch up, then wait
                step = reduce.post(values)
                time.sleep(rng.random() * 1e-3)
                got.append(reduce.wait(step))
        # Checked once at the end, so the steps above ran without a resync.
        expected = torch.stack(sent)
        dist.all_reduce(expected, op=dist.ReduceOp.MAX, group=group)
        assert torch.equal(torch.stack(got), expected), rank
        dist.destroy_process_group()
    except Exception as e:  # reported to the parent, which fails the test
        failures.put(f"rank {rank}: {e!r}")


@pytest.mark.cpu_test
@pytest.mark.skipif(
    platform.machine() not in ("x86_64", "AMD64"), reason="x86-only reducer"
)
def test_host_max_allreduce_matches_gloo(tmp_path):
    failures = mp.get_context("spawn").Queue()
    init_file = os.path.join(tmp_path, "init")
    mp.start_processes(
        _worker, args=(init_file, failures), nprocs=WORLD, start_method="spawn"
    )
    assert failures.empty(), failures.get()
    assert not [p for p in os.listdir("/dev/shm") if p.startswith("vllm_tpu_dp_max_")]


@pytest.mark.cpu_test
@pytest.mark.parametrize("one_host", [True, False])
def test_max_all_reduce_sets_up_one_reducer_per_site(monkeypatch, one_host):
    from vllm_torchtpu.distributed import host_allreduce

    monkeypatch.setattr(host_allreduce, "_SITE_REDUCERS", {})
    monkeypatch.setattr(host_allreduce, "usable", lambda group: one_host)
    made = []

    class Reducer:
        def __init__(self, length):
            made.append(length)
            self.posted = []

        def post(self, values):
            self.posted.append(values + 1)
            return len(self.posted)

        def wait(self, step):
            return self.posted[step - 1]

    def make(group, length, timeout_s):
        return Reducer(length)

    def gloo(tensor, op, group):
        tensor.add_(2)

    monkeypatch.setattr(host_allreduce, "HostMaxAllReduce", make)
    monkeypatch.setattr(dist, "all_reduce", gloo)
    values = torch.tensor([3], dtype=torch.int64)
    group = object()
    for _ in range(2):
        for site in ("a", "b"):
            out = host_allreduce.max_all_reduce(values, group, site)
            assert out.tolist() == ([4] if one_host else [5])
    assert values.tolist() == [3]  # the input is left as it was
    assert made == ([1, 1] if one_host else [])
