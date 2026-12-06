# SPDX-License-Identifier: Apache-2.0
"""Host-tier loads under VLLM_TPU_OFFLOAD_LOAD_FENCE: a load whose destination was
freed while a pass built before the free was still in flight waits for the store
fence; every other load is submitted at once.

The scheduler connector runs its real ``build_connector_meta`` and
``update_connector_output`` over a stand-in manager, on a real vLLM ``BlockPool``.
The engine is vLLM's batch queue (``EngineCore.step_with_batch_queue``) at a depth
of 12, the steps in flight on a PP8 ring prefill: a pass is built, then once 12 are
queued the oldest pass's output is taken (``Scheduler.update_from_output``, a
stand-in the fence's hook wraps). Each pass's writes reach the last stage when its
output is taken, the latest they can land. A load's DMA lands when it is submitted.
Every worker acknowledges a fence with the output of the pass after the one that
carries it."""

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
    """The engine's pass-output call as a stand-in that lands the pass's last-stage
    writes and delivers the fence acknowledgements due with it; the fence's hook
    wraps it when the connector enables the fence."""
    load_fence.deactivate()

    def update_from_output(self, scheduler_output, engine):
        engine.taken(scheduler_output)

    monkeypatch.setattr(Scheduler, "update_from_output", update_from_output)
    monkeypatch.setattr(Scheduler, "_q38_load_fence_output", False, raising=False)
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
    """vLLM's batch-queue order with the last stage's writes and the workers' fence
    acknowledgements."""

    def __init__(self, mode, monkeypatch, depth=DEPTH, ack_parts=1):
        self.depth = depth
        self.ack_parts = ack_parts
        self.queue = deque()
        self.n = 0
        self.writes = {}
        self.acks = {}  # pass -> {job id: count}, delivered with that pass's output
        self.mem = {}  # last stage: block id -> the write that landed last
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

    @property
    def fence(self):
        return self.sched.__dict__.get("_load_fence")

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

    def step(self, schedule=None, writes=()):
        """One pass. ``schedule`` stands for the schedule pass's frees and
        allocations and returns its load jobs; ``writes`` are the (block, tag)
        writes the pass's forward makes."""
        loads = dict(schedule() or {}) if schedule is not None else {}
        so = NS(n=self.n, loads=loads)
        meta = self.sched.build_connector_meta(so)
        self.metas.append(meta)
        self.writes[self.n] = list(writes)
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
        for block_id, tag in self.writes.pop(so.n):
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


def _pool(n=16):
    from vllm.v1.core.block_pool import BlockPool

    load_fence.patch_engine_core()
    return BlockPool(num_gpu_blocks=n, enable_caching=True, hash_block_size=BS)


def _freer_case(eng, pool):
    """Request X's step (pass s) writes block b; in pass s+1's schedule X is
    preempted with that step out, its hashless block goes to the head of the free
    queue, and request R takes it as a load destination. Returns (job id, b, s)."""
    (xb,) = pool.get_new_blocks(1)
    eng.run(eng.depth + 3)
    s = eng.n
    eng.step(writes=[(xb.block_id, "X@s")])
    out = {}

    def schedule():
        pool.free_blocks([xb])
        (rb,) = pool.get_new_blocks(1)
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
    pool = _pool()
    job_id, b, s = _freer_case(eng, pool)
    meta = eng.metas[-1]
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
    pool = _pool()
    job_id, b, s = _freer_case(eng, pool)
    assert eng.manager.submitted == [(job_id, s - DEPTH + 2)]
    assert eng.tel("loads_violating") == 1 and eng.tel("loads_waited") == 0
    eng.run(DEPTH + 2)
    assert eng.mem[b] == "X@s"


def test_two_owner_case_waits(monkeypatch):
    """Block b is freed by X with X's step out, taken by B, which never runs a step,
    and freed again; then R loads into it. B is the last freer and has nothing in
    flight, yet X's step can still write b: the rule reads positions, not freers."""
    eng = _Engine("on", monkeypatch)
    pool = _pool()
    (xb,) = pool.get_new_blocks(1)
    eng.run(5)
    s = eng.n
    eng.step(writes=[(xb.block_id, "X@s")])
    held = {}

    def x_freed_b_takes():
        pool.free_blocks([xb])
        (held["b"],) = pool.get_new_blocks(1)

    eng.step(x_freed_b_takes)
    out = {}

    def b_freed_r_loads():
        pool.free_blocks([held["b"]])
        (rb,) = pool.get_new_blocks(1)
        assert rb.block_id == xb.block_id
        job_id, job = eng.load("R", [rb.block_id])
        out["job"] = job_id
        return {job_id: job}

    eng.step(b_freed_r_loads)
    assert eng.manager.submitted == [] and eng.tel("loads_waited") == 1
    eng.run(DEPTH + 2)
    # Submitted after pass s, X's step, was taken.
    ((sub, done),) = eng.manager.submitted
    assert sub == out["job"] and done > s + 2
    assert eng.mem[xb.block_id] == f"load{out['job']}"
    assert eng.tel("loads_violating") == 0


def test_two_owner_case_unfenced_lands_under_the_write(monkeypatch):
    eng = _Engine("count", monkeypatch)
    pool = _pool()
    (xb,) = pool.get_new_blocks(1)
    eng.run(5)
    eng.step(writes=[(xb.block_id, "X@s")])
    held = {}

    def x_freed_b_takes():
        pool.free_blocks([xb])
        (held["b"],) = pool.get_new_blocks(1)

    eng.step(x_freed_b_takes)

    def b_freed_r_loads():
        pool.free_blocks([held["b"]])
        (rb,) = pool.get_new_blocks(1)
        job_id, job = eng.load("R", [rb.block_id])
        return {job_id: job}

    eng.step(b_freed_r_loads)
    assert eng.tel("loads_violating") == 1
    eng.run(DEPTH + 2)
    assert eng.mem[xb.block_id] == "X@s"


def test_old_and_never_freed_destinations_submit_at_once(monkeypatch):
    eng = _Engine("on", monkeypatch)
    pool = _pool()
    (xb,) = pool.get_new_blocks(1)
    eng.step(writes=[(xb.block_id, "X")])
    s_free = eng.n
    eng.step(lambda: pool.free_blocks([xb]))
    # Every pass built before the free has been taken once pass s_free - 1 is.
    eng.run(DEPTH)
    assert eng.fence.done >= s_free
    jobs = {}

    def r_loads():
        blocks = pool.get_new_blocks(3)
        assert xb.block_id in {b.block_id for b in blocks}
        job_id, job = eng.load("R", [b.block_id for b in blocks])
        jobs["old"] = job_id
        return {job_id: job}

    meta = eng.step(r_loads)
    assert not meta.fence_job_ids
    assert [j for j, _ in eng.manager.submitted] == [jobs["old"]]
    assert eng.tel("loads_waited") == 0 and eng.tel("loads_violating") == 0


def test_partial_acknowledgements_hold_the_load(monkeypatch):
    eng = _Engine("on", monkeypatch, ack_parts=2)
    pool = _pool()
    job_id, b, s = _freer_case(eng, pool)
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
    blocks go back to the pool after that, with a fresh stamp."""
    eng = _Engine("on", monkeypatch)
    pool = _pool()
    job_id, b, s = _freer_case(eng, pool)
    r_blocks = [pool.blocks[b]]
    # R is aborted here; the connector's state for the load does not change and
    # the engine keeps stepping (has_requests: finished requests not yet freed,
    # connector jobs pending).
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
    stamp_before = eng.fence.freed_at[b]
    pool.free_blocks(r_blocks)
    assert eng.fence.freed_at[b] == eng.fence.built > stamp_before
    assert not eng.sched._parked_loads and not eng.sched._fence_pending
    assert not eng.metas[-1].fence_job_ids
    assert eng.tel("loads_violating") == 0 and eng.tel("loads_waited") == 1
    # The block is a young destination again for the passes still out.
    assert eng.fence.young([b]) == 1


@pytest.mark.parametrize("how", ["unpinned", "dma"])
def test_parked_load_failure_is_reported_for_recompute(monkeypatch, how):
    """A parked load that fails, whether prepare_load lost the pin race (the
    manager fails it at submit) or its transfer fails, reports every destination
    for recompute once it is submitted."""
    eng = _Engine("on", monkeypatch)
    pool = _pool()
    (xb,) = pool.get_new_blocks(2)[:1]
    eng.run(3)
    eng.step(writes=[(xb.block_id, "X")])
    out = {}

    def schedule():
        pool.free_blocks([xb])
        blocks = pool.get_new_blocks(2)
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
        failed.extend(meta.failed_load_device_block_ids)
        finished.extend(meta.finished_load_jobs)
        if finished:
            break
    assert finished == [out["job"]]
    assert sorted(failed) == sorted(out["blocks"])
    assert eng.tel("failed_load_blocks") == 2 and eng.tel("loads_done") == 1
    assert not eng.sched._parked_loads and eng.tel("loads_violating") == 0


def test_requeued_blocks_keep_their_owner_stamp(monkeypatch):
    """The connector's own return of blocks it held at reference count 0 (an
    asynchronous victim store's release) is not a free."""
    eng = _Engine("on", monkeypatch)
    pool = _pool()
    (xb,) = pool.get_new_blocks(1)
    eng.step(lambda: pool.free_blocks([xb]))
    stamp = eng.fence.freed_at[xb.block_id]
    eng.run(DEPTH + 1)
    pool.free_block_queue.remove(xb)
    rec = rc._ParkedVictims(pool, [xb], time.perf_counter())
    stand_in = NS(count={id(pool): 1}, _tel=lambda *a: None)
    rc._VictimAsync._release(stand_in, rec, True)
    assert eng.fence.freed_at[xb.block_id] == stamp
    assert eng.fence.young([xb.block_id]) == 0
    # An owner's free outside requeue() stamps.
    (blk,) = pool.get_new_blocks(1)
    pool.free_blocks([blk])
    assert eng.fence.freed_at[blk.block_id] == eng.fence.built


def test_telemetry_line_carries_the_counters(monkeypatch):
    eng = _Engine("on", monkeypatch)
    pool = _pool()
    _freer_case(eng, pool)
    line = eng.sched.telemetry_line()
    assert " loads_waited=1 loads_violating=0 " in line
    assert " loads_parked=1 load_fence=on " in line
    # Passes built and not taken: the batch queue's depth less the one taken.
    assert f" load_fence_out={DEPTH - 1} " in line


def test_off_installs_nothing(monkeypatch):
    eng = _Engine("off", monkeypatch)
    pool = _pool()
    job_id, b, s = _freer_case(eng, pool)
    assert eng.fence is None and load_fence.active() is None
    assert [j for j, _ in eng.manager.submitted] == [job_id]
    assert " loads_waited=0 loads_violating=0 " in eng.sched.telemetry_line()
    assert " load_fence=off " in eng.sched.telemetry_line()


def test_switch_reads_and_is_not_a_compile_factor(monkeypatch):
    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv(ENV, raising=False)
    assert tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE == "on"
    base = tpu_compiler._tpu_compile_env_factors()
    for value in ("count", "off"):
        monkeypatch.setenv(ENV, value)
        assert value == tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE
        assert tpu_compiler._tpu_compile_env_factors() == base
    monkeypatch.setenv(ENV, "sometimes")
    with pytest.raises(ValueError):
        _ = tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE
