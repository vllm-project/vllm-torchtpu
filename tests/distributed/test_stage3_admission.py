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
"""CPU gloo and unit tests for stage3_admission (prepare, reserve, and
expired)."""

import os
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_torchtpu.distributed.kv_transfer import stage3_admission as adm

WORLD = 4


def _rank(rank, init, q):
    dist.init_process_group(
        "gloo", init_method=f"file://{init}", rank=rank, world_size=WORLD
    )
    try:
        group = SimpleNamespace(world_size=WORLD, cpu_group=dist.group.WORLD)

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

        # Exercise async_op=True wait_hook and local_free=None on gloo.
        hook_calls = 0

        def _wait_hook() -> bool:
            nonlocal hook_calls
            hook_calls += 1
            return hook_calls < 2

        waits_none: dict[str, tuple[object, float]] = {
            "req_x": ("meta_x", now - 1.0 if rank == 1 else now + 10.0),
        }
        batch_none = adm.prepare(
            [("req_x", 5), ("req_y", 5)],
            None,
            waits_none,
            budget_s=5.0,
            now=now,
            group=group,
            wait_hook=_wait_hook,
        )
        assert batch_none.collectives == 1
        assert batch_none.reduced_free is None
        assert batch_none.not_expired == {"req_x": False, "req_y": True}
        seen_rf: list[torch.Tensor | None] = []

        def _reserve_none(need: int, reduced_free: torch.Tensor | None) -> bool:
            seen_rf.append(reduced_free)
            return need <= 5

        assert batch_none.reserve("req_y", 5, _reserve_none, lambda need: need) is True
        assert seen_rf == [None]

        dist.barrier()
        q.put(rank)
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
            ranks = sorted(q.get(timeout=300) for _ in procs)
            for p in procs:
                p.join(timeout=60)
                assert p.exitcode == 0, f"rank exited with {p.exitcode}"
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=10)
    assert ranks == list(range(WORLD))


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


def test_prepare_wait_hook_polls_until_work_completed(monkeypatch):
    class _StubWork:
        def __init__(self):
            self.checks = 0
            self.waited = 0

        def is_completed(self):
            self.checks += 1
            return self.checks >= 3

        def wait(self):
            self.waited += 1

    work = _StubWork()
    hook_calls = 0

    def _wait_hook():
        nonlocal hook_calls
        hook_calls += 1
        return True

    def _fake_all_reduce(payload, op=None, group=None, async_op=False):
        assert op == dist.ReduceOp.MIN
        assert async_op is True
        return work

    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)
    group = SimpleNamespace(world_size=2, cpu_group=object())
    batch = adm.prepare(
        [("a", 1)],
        torch.ones(2, dtype=torch.int32),
        {},
        budget_s=10.0,
        now=50.0,
        group=group,
        wait_hook=_wait_hook,
    )
    assert batch.collectives == 1
    assert hook_calls == 2
    assert work.waited == 1
