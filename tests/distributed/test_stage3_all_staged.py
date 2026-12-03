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
"""CPU gloo and unit tests for stage3_admission (all_staged, prepare, reserve,
and expired)."""

import itertools
import os
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_torchtpu.distributed.kv_transfer import stage3_admission as adm

WORLD = 4
PATTERNS = list(itertools.product([True, False], repeat=WORLD))


def _rank(rank, init, q):
    dist.init_process_group(
        "gloo", init_method=f"file://{init}", rank=rank, world_size=WORLD
    )
    try:
        group = SimpleNamespace(world_size=WORLD, cpu_group=dist.group.WORLD)
        staged_out = [
            (
                adm.all_staged(pattern[rank], group, False),
                adm.all_staged(pattern[rank], group, True),
            )
            for pattern in PATTERNS
        ]

        # Each rank holds a different occupied page (rank + 1); page 0 is
        # reserved on all ranks. Only pages 5..7 are free on every rank.
        free = torch.ones(8, dtype=torch.int32)
        free[0] = 0
        free[rank + 1] = 0
        now = 100.0
        # req_a: parked & unexpired on all ranks; req_b: expired on rank 2 only.
        waits = {
            "req_a": ("meta_a", now + 10.0),
            "req_b": ("meta_b", now - 1.0 if rank == 2 else now + 10.0),
        }
        candidates = [("req_a", 2), ("req_b", 2), ("req_c", 2)]
        batch = adm.prepare(candidates, free, waits, budget_s=5.0, now=now, group=group)
        assert batch.collectives == 1
        assert batch.reduced_free is not None
        assert batch.reduced_free.tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
        assert batch.not_expired == {"req_a": True, "req_b": False, "req_c": True}

        def _reserve(need: int, reduced_free: torch.Tensor | None) -> bool:
            assert reduced_free is not None
            idx = torch.nonzero(reduced_free, as_tuple=False).flatten()
            if idx.numel() < need:
                return False
            reduced_free[idx[:need]] = 0
            return True

        # req_a takes 2 of the 3 common free pages; req_b cannot fit and expires;
        # req_c cannot fit and parks with deadline now + budget_s.
        assert batch.reserve("req_a", 2, _reserve, lambda need: need) is True
        assert batch.available == 1
        assert batch.reserve("req_b", 2, _reserve, lambda need: need) is False
        expired_calls: list[str] = []
        assert batch.expired("req_b", 2, waits, expired_calls.append) is True
        assert "req_b" not in waits and expired_calls == ["req_b"]
        assert batch.reserve("req_c", 2, _reserve, lambda need: need) is False
        assert batch.expired("req_c", 2, waits) is False
        assert waits["req_c"] == (2, now + 5.0)

        dist.barrier()
        q.put((rank, staged_out))
    finally:
        dist.destroy_process_group()


def test_stage3_admission_gloo_collectives():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        init = os.path.join(d, "init")
        procs = [ctx.Process(target=_rank, args=(r, init, q)) for r in range(WORLD)]
        try:
            for p in procs:
                p.start()
            res = [q.get(timeout=300) for _ in procs]
            for p in procs:
                p.join(timeout=60)
                assert p.exitcode == 0, f"rank exited with {p.exitcode}"
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=10)
    for _, out in res:
        for pattern, (gathered, reduced) in zip(PATTERNS, out):
            assert gathered == reduced == all(pattern), pattern


def test_prepare_no_group_or_empty_skips_collective():
    free = torch.tensor([0, 1, 1], dtype=torch.int32)
    waits: dict[str, tuple[object, float]] = {}
    batch = adm.prepare([("a", 1)], free, waits, budget_s=10.0, now=50.0, group=None)
    assert batch.collectives == 0
    assert "a" in batch
    assert batch.not_expired == {"a": True}
    assert batch.available == 2

    empty = adm.prepare([], free, waits, budget_s=10.0, now=50.0, group=None)
    assert empty.collectives == 0
    assert empty.not_expired == {}
