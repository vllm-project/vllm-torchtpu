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
"""Host-tier loads under VLLM_TPU_OFFLOAD_LOAD_FENCE: a load into a block that a
request scheduled in a pass still in flight held waits for the store fence; every
other load is submitted at once.

The scheduler connector runs its real ``build_connector_meta`` and
``update_connector_output`` over a stand-in manager, on a real vLLM ``BlockPool``.
The engine is vLLM's batch queue (``EngineCore.step_with_batch_queue``) at a depth
of 12, the steps in flight on a PP8 ring prefill: a pass is built, then once 12 are
queued the oldest pass's output is taken (``Scheduler.update_from_output``, a
stand-in the fence's hook wraps). Each pass's writes reach the last stage, and its
reads see it, when its output is taken, the latest they can. A load's DMA lands
when it is submitted. Every worker acknowledges a fence with the output of the pass
after the one that carries it. Requests release blocks through
``KVCacheCoordinator.free`` and ``remove_skipped_blocks`` (stand-ins over the pool
that the fence's hooks wrap), as vLLM does."""

import time
from collections import deque
from types import SimpleNamespace as NS

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu.offload import load_fence
from vllm_torchtpu.offload import raiden_connector as rc
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    FinishedJob,
    RaidenLoadStoreSpec,
)

BS = 16
DEPTH = 12
WORKERS = 8
ENV = "VLLM_TPU_OFFLOAD_LOAD_FENCE"


@pytest.fixture(autouse=True)
def _engine_hooks(monkeypatch):
    """The engine's pass-output call, as a stand-in that lands the pass's
    last-stage writes and reads and delivers the fence acknowledgements due with
    it, and the coordinator's release calls over the pool; the fence's hooks wrap
    them when the connector enables the fence."""
    load_fence.deactivate()

    def update_from_output(self, scheduler_output, engine):
        engine.taken(scheduler_output)

    def free(self, request_id):
        self.block_pool.free_blocks(reversed(self.owned.pop(request_id)))

    def remove_skipped_blocks(self, request_id, num_skipped):
        owned = self.owned[request_id]
        skipped, owned[:] = owned[:num_skipped], owned[num_skipped:]
        self.block_pool.free_blocks(skipped)

    monkeypatch.setattr(Scheduler, "update_from_output", update_from_output)
    monkeypatch.setattr(Scheduler, "_tpu_load_fence_output", False, raising=False)
    monkeypatch.setattr(KVCacheCoordinator, "free", free)
    monkeypatch.setattr(
        KVCacheCoordinator, "remove_skipped_blocks", remove_skipped_blocks
    )
    monkeypatch.setattr(
        KVCacheCoordinator, "_tpu_load_fence_release", False, raising=False
    )
    monkeypatch.setattr(
        OffloadingConnectorScheduler,
        "build_connector_meta",
        lambda self, so: OffloadingConnectorMetadata(
            load_jobs=so.loads, store_jobs={}, jobs_to_flush=set()
        ),
    )
    monkeypatch.setattr(
        OffloadingConnectorScheduler, "update_connector_output", lambda self, out: None
    )
    yield
    load_fence.deactivate()


class _Manager:
    """The load side of the store manager. A load's bytes land on the last stage at
    submit; its terminal record is polled at the next pass."""

    def __init__(self, mem, fence_of):
        self.mem = mem
        self.fence_of = fence_of
        self.submitted = []  # (job id, passes taken at submit)
        self.records = []
        self.fail = set()

    def submit_load_job(self, job_id, keys, device_block_ids, req_id, pinned=True):
        fence = self.fence_of()
        self.submitted.append((job_id, None if fence is None else fence.done))
        ok = pinned and job_id not in self.fail
        if pinned:
            for b in device_block_ids:
                self.mem[b] = f"load{job_id}"
        self.records.append(
            FinishedJob(
                job_id=job_id,
                op=AdmissionOp.LOAD,
                success=ok,
                req_id=req_id,
                failed_device_block_ids=[] if ok else list(device_block_ids),
            )
        )

    def poll_finished_jobs(self):
        out, self.records = self.records, []
        return out

    def drain_jobs(self, job_ids):
        return []

    def is_job_launched(self, job_id):
        return False


class _Engine:
    """vLLM's batch-queue order with the last stage's writes and reads, the
    workers' fence acknowledgements and the coordinator's block ownership."""

    def __init__(self, mode, monkeypatch, depth=DEPTH, ack_parts=1):
        from vllm.v1.core.block_pool import BlockPool

        self.depth = depth
        self.ack_parts = ack_parts
        self.queue = deque()
        self.n = 0
        self.work = {}
        self.acks = {}  # pass -> {job id: count}, delivered with that pass's output
        self.mem = {}  # last stage: block id -> the write that landed last
        self.seen = {}  # (pass, block id) -> what that pass read on the last stage
        self.metas = []
        self.manager = _Manager(self.mem, load_fence.active)
        monkeypatch.setenv(ENV, mode)
        sched = object.__new__(rc.TPURaidenOffloadingScheduler)
        sched.config = NS(kv_group_configs=[NS(group_idx=0)], num_workers=WORKERS)
        sched._raiden_manager = self.manager
        sched._fence_pending = {}
        if mode != "off":
            sched._enable_load_fence(mode)
        self.sched = sched
        self.jobs = iter(range(100, 1 << 30))
        load_fence.patch_engine_core()
        self.pool = BlockPool(
            num_gpu_blocks=24, enable_caching=True, hash_block_size=BS
        )
        self.coord = NS(block_pool=self.pool, owned={})

    @property
    def fence(self):
        return self.sched.__dict__.get("_load_fence")

    def take(self, req_id, n=1):
        """``n`` new blocks for ``req_id``."""
        blocks = self.pool.get_new_blocks(n)
        self.coord.owned.setdefault(req_id, []).extend(blocks)
        return blocks

    def share(self, req_id, block):
        """``req_id`` holds ``block`` too (a prefix hit)."""
        block.ref_cnt += 1
        self.coord.owned.setdefault(req_id, []).append(block)

    def free(self, req_id):
        KVCacheCoordinator.free(self.coord, req_id)

    def load(self, req_id, block_ids, pinned=True):
        """A load job of ``req_id`` into ``block_ids`` (one key a block)."""
        job_id = next(self.jobs)
        job = TransferJob(
            req_id=req_id,
            src_spec=RaidenLoadStoreSpec([f"k{b}" for b in block_ids], pinned=pinned),
            dst_spec=GPULoadStoreSpec(
                list(block_ids), group_sizes=[len(block_ids)], block_indices=[0]
            ),
        )
        return job_id, job

    def step(self, schedule=None, scheduled=(), writes=(), reads=()):
        """One pass. ``schedule`` stands for the schedule pass's releases and
        allocations and returns its load jobs; ``scheduled`` are the requests the
        pass runs, ``writes`` the (block, tag) writes and ``reads`` the blocks its
        forward makes and reads."""
        loads = dict(schedule() or {}) if schedule is not None else {}
        so = NS(n=self.n, loads=loads, num_scheduled_tokens=dict.fromkeys(scheduled, 1))
        meta = self.sched.build_connector_meta(so)
        self.metas.append(meta)
        self.work[self.n] = (list(writes), list(reads))
        for job_id in meta.fence_job_ids:
            # Every worker records the fence after this pass; the acks come back
            # with the next pass's output, in ``ack_parts`` instalments.
            for k in range(self.ack_parts):
                due = self.acks.setdefault(self.n + 1 + k, {})
                due[job_id] = due.get(job_id, 0) + WORKERS // self.ack_parts
        self.queue.append(so)
        self.n += 1
        if len(self.queue) >= self.depth:
            Scheduler.update_from_output(None, self.queue.popleft(), self)
        return meta

    def taken(self, so):
        writes, reads = self.work.pop(so.n)
        for block_id in reads:
            self.seen[(so.n, block_id)] = self.mem.get(block_id)
        for block_id, tag in writes:
            self.mem[block_id] = tag
        acks = self.acks.pop(so.n, None)
        if acks:
            self.sched.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=rc.RaidenOffloadingWorkerMetadata(
                        fenced_jobs=acks
                    )
                )
            )

    def run(self, passes):
        for _ in range(passes):
            self.step()

    def tel(self, name):
        return self.sched.telemetry[name]


def _freer_case(eng):
    """Request X's step (pass s) writes block b; in pass s+1's schedule X is
    preempted with that step out, its hashless block goes to the head of the free
    queue, and request R takes it as a load destination. Returns (job id, b, s)."""
    (xb,) = eng.take("X")
    eng.run(eng.depth + 3)
    s = eng.n
    eng.step(scheduled=["X"], writes=[(xb.block_id, "X@s")])
    out = {}

    def schedule():
        eng.free("X")
        (rb,) = eng.take("R")
        assert rb.block_id == xb.block_id
        job_id, job = eng.load("R", [rb.block_id])
        out["job"] = job_id
        return {job_id: job}

    eng.step(schedule)
    return out["job"], xb.block_id, s


@pytest.mark.parametrize("depth", [DEPTH, 16])
def test_freer_case_waits_for_the_fence_and_lands_after_the_last_stage_write(
    monkeypatch, depth
):
    eng = _Engine("on", monkeypatch, depth=depth)
    job_id, b, s = _freer_case(eng)
    meta = eng.metas[-1]
    assert eng.fence.used_at[b] == s
    assert job_id in meta.fence_job_ids and eng.manager.submitted == []
    assert eng.tel("loads_waited") == 1 and eng.sched._parked_loads
    eng.run(depth + 2)
    # Submitted once pass s, X's step, had been taken; X's write landed first.
    ((sub, done),) = eng.manager.submitted
    assert sub == job_id and done > s + 1
    assert eng.mem[b] == f"load{job_id}"
    assert eng.tel("loads_violating") == 0
    assert not eng.sched._parked_loads and not eng.sched._fence_pending
    assert eng.tel("load_wait_us") > 0 and eng.tel("load_wait_max_us") > 0


def test_freer_case_unfenced_is_counted_and_lands_under_the_write(monkeypatch):
    """The control: with ``count`` the load is submitted at once and the last
    stage's write of pass s lands on top of the restored bytes."""
    eng = _Engine("count", monkeypatch)
    job_id, b, s = _freer_case(eng)
    assert eng.manager.submitted == [(job_id, s - DEPTH + 2)]
    assert eng.tel("loads_violating") == 1 and eng.tel("loads_waited") == 0
    eng.run(DEPTH + 2)
    assert eng.mem[b] == "X@s"


def _two_owner(eng):
    """Block b is freed by X with X's step out, taken by B, which never runs a
    step, and freed again; then R loads into it."""
    (xb,) = eng.take("X")
    eng.run(5)
    s = eng.n
    eng.step(scheduled=["X"], writes=[(xb.block_id, "X@s")])

    def x_freed_b_takes():
        eng.free("X")
        (bb,) = eng.take("B")
        assert bb.block_id == xb.block_id

    eng.step(x_freed_b_takes)
    out = {}

    def b_freed_r_loads():
        eng.free("B")
        (rb,) = eng.take("R")
        assert rb.block_id == xb.block_id
        job_id, job = eng.load("R", [rb.block_id])
        out["job"] = job_id
        return {job_id: job}

    eng.step(b_freed_r_loads)
    return out["job"], xb.block_id, s


def test_two_owner_case_waits(monkeypatch):
    """B is the last freer and never ran a step, yet X's step can still write b:
    the stamp is the last pass of any holder, kept across frees."""
    eng = _Engine("on", monkeypatch)
    job_id, b, s = _two_owner(eng)
    assert eng.fence.used_at[b] == s
    assert eng.manager.submitted == [] and eng.tel("loads_waited") == 1
    eng.run(DEPTH + 2)
    ((sub, done),) = eng.manager.submitted
    assert sub == job_id and done > s + 2
    assert eng.mem[b] == f"load{job_id}"
    assert eng.tel("loads_violating") == 0


def test_two_owner_case_unfenced_lands_under_the_write(monkeypatch):
    eng = _Engine("count", monkeypatch)
    job_id, b, s = _two_owner(eng)
    assert eng.tel("loads_violating") == 1
    eng.run(DEPTH + 2)
    assert eng.mem[b] == "X@s"


@pytest.mark.parametrize("mode", ["on", "count"])
def test_a_reader_in_flight_holds_the_load_after_the_writer_frees_last(
    monkeypatch, mode
):
    """A prefix hit: W wrote b long ago, A reads it in pass s and is preempted with
    that pass out; W frees b last. A's pass is the stamp, and A's read sees W's
    bytes, not the load's (with ``count`` it sees the load's)."""
    eng = _Engine(mode, monkeypatch)
    (wb,) = eng.take("W")
    eng.step(scheduled=["W"], writes=[(wb.block_id, "W")])
    eng.run(DEPTH + 3)
    eng.share("A", wb)
    s = eng.n
    eng.step(scheduled=["A"], reads=[wb.block_id])
    out = {}

    def schedule():
        eng.free("A")
        eng.free("W")
        (rb,) = eng.take("R")
        assert rb.block_id == wb.block_id
        job_id, job = eng.load("R", [rb.block_id])
        out["job"] = job_id
        return {job_id: job}

    eng.step(schedule)
    assert eng.fence.used_at[wb.block_id] == s
    eng.run(DEPTH + 2)
    seen = eng.seen[(s, wb.block_id)]
    assert seen == ("W" if mode == "on" else f"load{out['job']}")


def test_a_skipped_block_carries_its_requests_last_pass(monkeypatch):
    eng = _Engine("on", monkeypatch)
    xb = eng.take("X", 2)
    eng.run(5)
    s = eng.n
    eng.step(scheduled=["X"], writes=[(xb[0].block_id, "X@s")])

    def schedule():
        KVCacheCoordinator.remove_skipped_blocks(eng.coord, "X", 1)
        (rb,) = eng.take("R")
        assert rb.block_id == xb[0].block_id
        job_id, job = eng.load("R", [rb.block_id])
        return {job_id: job}

    meta = eng.step(schedule)
    assert eng.fence.used_at[xb[0].block_id] == s and meta.fence_job_ids
    assert "X" in eng.fence.last_pass  # still running: only free() forgets it


def test_a_release_no_request_is_named_for_holds_until_its_pass_is_taken(monkeypatch):
    """A copy-on-write source or a pin released outside a request's free: the
    pass being built may still read it."""
    eng = _Engine("on", monkeypatch)
    (cb,) = eng.pool.get_new_blocks(1)
    eng.run(DEPTH + 3)
    out = {}

    def schedule():
        eng.pool.free_blocks([cb])
        out["pass"] = eng.fence.built
        rb = eng.pool.get_new_blocks(1)[0]
        assert rb.block_id == cb.block_id
        job_id, job = eng.load("R", [rb.block_id])
        return {job_id: job}

    meta = eng.step(schedule)
    assert eng.fence.used_at[cb.block_id] == out["pass"] and meta.fence_job_ids


def test_a_block_whose_holders_ran_long_ago_submits_at_once_where_the_wide_rule_waits(
    monkeypatch,
):
    """Y's last pass was taken long ago; Y frees its block while 11 later passes
    are out. The wide rule (any pass out at the free) would hold the load; nothing
    in flight can touch the block, and the load lands clean."""
    eng = _Engine("on", monkeypatch)
    (yb,) = eng.take("Y")
    eng.step(scheduled=["Y"], writes=[(yb.block_id, "Y")])
    eng.run(DEPTH + 3)
    out = {}

    def schedule():
        eng.free("Y")
        (rb,) = eng.take("R")
        assert rb.block_id == yb.block_id
        job_id, job = eng.load("R", [rb.block_id])
        out["job"] = job_id
        return {job_id: job}

    meta = eng.step(schedule)
    assert not meta.fence_job_ids
    assert [j for j, _ in eng.manager.submitted] == [out["job"]]
    assert eng.fence.wide_young([yb.block_id]) == 1
    assert eng.tel("loads_wide_only") == 1 and eng.tel("loads_waited") == 0
    eng.run(DEPTH + 2)
    assert eng.mem[yb.block_id] == f"load{out['job']}"
    assert eng.tel("loads_violating") == 0


def test_never_released_destinations_submit_at_once(monkeypatch):
    eng = _Engine("on", monkeypatch)
    eng.run(DEPTH + 3)
    jobs = {}

    def r_loads():
        blocks = eng.take("R", 3)
        job_id, job = eng.load("R", [b.block_id for b in blocks])
        jobs["new"] = job_id
        return {job_id: job}

    meta = eng.step(r_loads)
    assert not meta.fence_job_ids
    assert [j for j, _ in eng.manager.submitted] == [jobs["new"]]
    assert eng.tel("loads_waited") == 0 and eng.tel("loads_wide_only") == 0


def test_partial_acknowledgements_hold_the_load(monkeypatch):
    eng = _Engine("on", monkeypatch, ack_parts=2)
    job_id, b, s = _freer_case(eng)
    eng.run(DEPTH)
    # Pass s+2's output carried half the workers' acks: not submitted yet.
    assert eng.fence.done == s + 3
    assert eng.sched._parked_loads[job_id].acks == WORKERS // 2
    assert eng.manager.submitted == []
    eng.step()
    assert [j for j, _ in eng.manager.submitted] == [job_id]


def test_cancelled_while_parked_leaves_cleanly(monkeypatch):
    """R ends (an abort) while its load is parked. vLLM keeps the blocks of a
    request in WAITING_FOR_REMOTE_KVS until its load reports finished
    (Scheduler.finish_requests' delay_free_blocks, then _free_blocks on
    finished_recving), and the manager pinned the load's entries in prepare_load
    and gives them back only through the job's terminal. So the parked load is
    not dropped: it is submitted once acknowledged, reported finished, and R's
    blocks go back to the pool after that. R never ran a step, so its free adds
    nothing to the stamp."""
    eng = _Engine("on", monkeypatch)
    job_id, b, s = _freer_case(eng)
    finished = []
    for _ in range(DEPTH + 3):
        meta = eng.step()
        finished.extend(meta.finished_load_jobs.items())
        if finished:
            break
    assert finished == [(job_id, "R")]
    assert eng.mem[b] == f"load{job_id}"
    # finished_recving reaches the scheduler, which frees the aborted request's
    # blocks.
    eng.free("R")
    assert eng.fence.used_at[b] == s and eng.fence.young([b]) == 0
    assert eng.pool.blocks[b].ref_cnt == 0
    assert not eng.sched._parked_loads and not eng.sched._fence_pending
    assert not eng.metas[-1].fence_job_ids
    assert eng.tel("loads_violating") == 0 and eng.tel("loads_waited") == 1


@pytest.mark.parametrize("how", ["unpinned", "dma"])
def test_parked_load_failure_is_reported_for_recompute(monkeypatch, how):
    """A parked load that fails, whether prepare_load lost the pin race (the
    manager fails it at submit) or its transfer fails, reports its request for
    recompute once it is submitted."""
    eng = _Engine("on", monkeypatch)
    (xb,) = eng.take("X")
    eng.run(3)
    eng.step(scheduled=["X"], writes=[(xb.block_id, "X")])
    out = {}

    def schedule():
        eng.free("X")
        blocks = eng.take("R", 2)
        job_id, job = eng.load(
            "R", [blk.block_id for blk in blocks], pinned=how != "unpinned"
        )
        if how == "dma":
            eng.manager.fail.add(job_id)
        out["job"], out["blocks"] = job_id, [blk.block_id for blk in blocks]
        return {job_id: job}

    eng.step(schedule)
    assert eng.tel("loads_waited") == 1
    failed, finished = [], []
    for _ in range(DEPTH + 3):
        meta = eng.step()
        failed.extend(meta.failed_load_req_ids)
        finished.extend(meta.finished_load_jobs)
        if finished:
            break
    assert finished == [out["job"]]
    assert failed == ["R"]
    assert eng.tel("failed_load_blocks") == 2 and eng.tel("loads_done") == 1
    assert not eng.sched._parked_loads and eng.tel("loads_violating") == 0


def test_requeued_blocks_keep_their_wide_stamp(monkeypatch):
    """The connector's own return of blocks it held at reference count 0 (an
    asynchronous victim store's release) is not a free, for either stamp."""
    eng = _Engine("on", monkeypatch)
    (xb,) = eng.take("X")
    eng.step(lambda: eng.free("X"))
    stamp = eng.fence.freed_at[xb.block_id]
    eng.run(DEPTH + 1)
    eng.pool.free_block_queue.remove(xb)
    rec = rc._ParkedVictims(eng.pool, [xb], time.perf_counter())
    stand_in = NS(count={id(eng.pool): 1}, _tel=lambda *a: None)
    rc._VictimAsync._release(stand_in, rec, True)
    assert eng.fence.freed_at[xb.block_id] == stamp
    assert eng.fence.wide_young([xb.block_id]) == 0
    assert xb.block_id not in eng.fence.used_at  # X never ran a step
    # An owner's free outside requeue() takes the wide stamp.
    (blk,) = eng.take("Z")
    eng.free("Z")
    assert eng.fence.freed_at[blk.block_id] == eng.fence.built


def test_a_later_class_free_blocks_keeps_the_stamps(monkeypatch):
    """The served engine replaces BlockPool.free_blocks after the connector is
    built (the LIFO free patch); the pool's own wrapper calls whatever the class
    holds then."""
    from vllm.v1.core.block_pool import BlockPool

    eng = _Engine("on", monkeypatch)
    calls = []
    orig = BlockPool.free_blocks

    def replaced(self, ordered_blocks):
        calls.append([b.block_id for b in ordered_blocks])
        return orig(self, ordered_blocks)

    monkeypatch.setattr(BlockPool, "free_blocks", replaced)
    (xb,) = eng.take("X")
    eng.step(scheduled=["X"])
    eng.free("X")
    assert calls == [[xb.block_id]] and eng.fence.used_at[xb.block_id] == 0


def test_telemetry_line_carries_the_counters(monkeypatch):
    eng = _Engine("on", monkeypatch)
    _freer_case(eng)
    line = eng.sched.telemetry_line()
    assert " loads_waited=1 loads_violating=0 " in line
    assert " loads_wide_only=0 " in line
    assert " loads_parked=1 load_fence=on " in line
    # Passes built and not taken: the batch queue's depth less the one taken.
    assert f" load_fence_out={DEPTH - 1} " in line


def test_off_installs_nothing(monkeypatch):
    eng = _Engine("off", monkeypatch)
    job_id, b, s = _freer_case(eng)
    assert eng.fence is None and load_fence.active() is None
    assert [j for j, _ in eng.manager.submitted] == [job_id]
    assert eng.metas[-1].fence_job_ids == set()
    # The telemetry line is the one without the fence: no fence counters.
    line = eng.sched.telemetry_line()
    assert "load_fence" not in line and "loads_waited" not in line
    assert set(eng.sched.telemetry) == set(
        rc.TPURaidenOffloadingScheduler._TELEMETRY_KEYS
    )


def test_switch_reads_and_is_not_a_compile_factor(monkeypatch):
    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv(ENV, raising=False)
    assert tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE == "off"
    assert ENV in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    base = tpu_compiler._tpu_compile_env_factors()
    for value in ("count", "on"):
        monkeypatch.setenv(ENV, value)
        assert value == tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE
        assert tpu_compiler._tpu_compile_env_factors() == base
    monkeypatch.setenv(ENV, "sometimes")
    with pytest.raises(ValueError):
        _ = tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE
