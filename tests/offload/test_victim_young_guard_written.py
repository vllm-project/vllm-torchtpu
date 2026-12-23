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
"""The victim policy's young-block guard under VLLM_TPU_OFFLOAD_YOUNG_GUARD=written: a
freed block is stored only after the engine has taken the model output of the pass it
was freed in, on both store paths (the allocation's victims, ``_store_victims``, and
evict-ahead, ``_VictimAsync.top_up``).

The scheduler connector runs its real ``build_connector_meta`` over a stand-in manager,
on a real vLLM ``BlockPool``. The engine is modelled as vLLM's ``step_with_batch_queue``
orders it: a pass is scheduled while the batch queue has room, and when it is full the
oldest pass's output is taken (``Scheduler.update_from_output``, here a stand-in the
guard's hook wraps)."""

import queue
import threading
from collections import deque
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.offload import raiden_connector as rc
from vllm_torchtpu.offload import victim
from vllm_torchtpu.offload.raiden_store import AdmissionOp

BS = 16  # tokens per block
PP = 8
# Steps in flight on a PP8 ring prefill (pp_push.ring_extra_steps).
RING_DEPTH = PP + PP // 2
ENV = "VLLM_TPU_OFFLOAD_YOUNG_GUARD"


@pytest.fixture(autouse=True)
def _no_leaks():
    victim.deactivate()
    yield
    victim.deactivate()
    if rc._VASYNC is not None:
        rc._VASYNC.deactivate()


@pytest.fixture
def take(monkeypatch):
    """The engine taking a pass's model output: ``Scheduler.update_from_output`` with a
    stand-in body, which the written guard's hook wraps when the scheduler connector is
    built."""
    from vllm.v1.core.sched.scheduler import Scheduler

    taken = []

    def update_from_output(self, scheduler_output, model_runner_output):
        taken.append(scheduler_output)
        return ("engine outputs", scheduler_output)

    monkeypatch.delattr(Scheduler, "_tpu_victim_output_patch", raising=False)
    monkeypatch.setattr(Scheduler, "update_from_output", update_from_output)

    def _take(scheduler_output):
        assert Scheduler.update_from_output(None, scheduler_output, None) == (
            "engine outputs",
            scheduler_output,
        )

    _take.taken = taken
    return _take


class _Manager:
    """The store manager as the victim paths use it; every store job is terminal at
    once."""

    def __init__(self):
        self.stored = []  # block ids, in store order
        self.records = []
        self.drains = 0

    def set_victim_mode(self, on):
        pass

    def prepare_victim_store(self, keys):
        return list(keys)

    def submit_store_job(self, job_id, keys, block_ids):
        self.stored.extend(block_ids)
        self.records.append(
            NS(job_id=job_id, success=True, op=AdmissionOp.STORE, req_id=None)
        )

    def drain_jobs(self, job_ids):
        self.drains += 1
        out = [r for r in self.records if r.job_id in job_ids]
        self.records = [r for r in self.records if r.job_id not in job_ids]
        return out

    def poll_finished_jobs(self):
        out, self.records = self.records, []
        return out


def _sched(monkeypatch, guard, reserve=0):
    """The scheduler connector with the victim policy (and evict-ahead when
    ``reserve``), built as ``__init__`` enables them, over the stand-in manager."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    if guard is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, guard)
    monkeypatch.setattr(
        OffloadingConnectorScheduler,
        "build_connector_meta",
        lambda self, so: OffloadingConnectorMetadata(
            load_jobs={}, store_jobs={}, jobs_to_flush=set()
        ),
    )
    sched = object.__new__(rc.TPURaidenOffloadingScheduler)
    sched.config = NS(kv_group_configs=[NS(group_idx=0)])
    sched._raiden_manager = _Manager()
    job_ids = iter(range(1, 1 << 30))
    sched._generate_job_id = lambda: next(job_ids)
    sched._fence_pending = {}
    sched._enable_victim_policy(
        NS(blocks_per_chunk=1), NS(parallel_config=NS(pipeline_parallel_size=PP))
    )
    if reserve:
        sched._enable_victim_async(reserve)
    return sched


def _request(req_id, n_tokens, seed=0):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    return Request(
        req_id,
        prompt_token_ids=[seed * 100_000 + i for i in range(n_tokens)],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
    )


def _pool(n=8):
    from vllm.v1.core.block_pool import BlockPool

    victim.patch_block_pool_victims()
    return BlockPool(num_gpu_blocks=n, enable_caching=True, hash_block_size=BS)


def _cached(pool, n_blocks, seed=0):
    """n_blocks allocated and cached in group 0 (ref 1)."""
    req = _request(f"r{seed}", n_blocks * BS, seed)
    blocks = pool.get_new_blocks(n_blocks)
    pool.cache_full_blocks(req, blocks, 0, n_blocks, BS, 0)
    return blocks


class _Engine:
    """vLLM's batch-queue order (EngineCore.step_with_batch_queue): schedule a pass and
    queue it; once the queue holds ``depth`` passes, take the oldest pass's output."""

    def __init__(self, sched, take, depth):
        self.sched, self.take, self.depth = sched, take, depth
        self.queue = deque()
        self.passes = []
        self.answered = 0  # passes whose output was taken, in pass order

    def step(self, schedule=None):
        """One pass: ``schedule`` stands for the frees and allocations of the schedule
        pass, which run before ``build_connector_meta``."""
        if schedule is not None:
            schedule()
        so = NS(name=f"pass {len(self.passes)}")
        self.sched.build_connector_meta(so)
        self.passes.append(so)
        self.queue.append(so)
        if len(self.queue) >= self.depth:
            self.take(self.queue.popleft())
            self.answered += 1
        return so


# -- the tap ---------------------------------------------------------------------------


def test_tap_counts_taken_passes_in_pass_order_and_ignores_untagged_outputs():
    tap = victim.VictimTap()
    outs = []
    for _ in range(4):
        outs.append(NS())
        tap.tag(outs[-1])
        tap.advance()
    tap.on_output(NS())  # not a pass this tap built
    assert tap.done == 0 and len(tap.outstanding) == 4
    tap.on_output(outs[0])
    assert tap.done == 1
    tap.on_output(outs[2])  # the output of pass 2 follows every write of passes 1 and 2
    assert tap.done == 3 and [n for _, n in tap.outstanding] == [3]
    tap.on_output(outs[1])  # already counted: no change, never backwards
    assert tap.done == 3


# -- empty passes ----------------------------------------------------------------------


@pytest.mark.parametrize("path", ["allocation", "evict_ahead"])
def test_empty_connector_passes_do_not_age_a_block(monkeypatch, take, path):
    """Passes the engine has not answered, empty ones included, leave a freed block
    young; under the passes guard pipeline_parallel_size + 2 of them make it old."""
    for guard in (None, "written"):
        victim.deactivate()
        if rc._VASYNC is not None:
            rc._VASYNC.deactivate()
        sched = _sched(monkeypatch, guard, reserve=4 if path == "evict_ahead" else 0)
        tap, manager = sched._victim_tap, sched._raiden_manager
        pool = _pool(
            n=2
        )  # the null block and the cached one: nothing ahead of it in the free queue
        (block,) = _cached(pool, 1)
        if path == "evict_ahead":
            sched._vasync.pools[id(pool)] = pool
        before = [NS() for _ in range(3)]
        for so in before:
            sched.build_connector_meta(so)
        for so in before:
            take(so)  # earlier passes, answered
        pool.free_blocks([block])
        freed_in = NS()
        sched.build_connector_meta(freed_in)
        for _ in range(3 * (PP + 2)):
            sched.build_connector_meta(NS())  # empty passes, none answered
        if path == "allocation":
            pool.get_new_blocks(pool.get_num_free_blocks())  # evicts the cached block
            sched.build_connector_meta(NS())
        if guard is None:
            assert manager.stored == [block.block_id]
            continue
        assert manager.stored == []
        assert tap.done == len(before)
        if path == "allocation":
            assert sched.telemetry["victim_young"] == 1
            assert sched.telemetry["victim_passes_unanswered"] == 3 * (PP + 2) + 1
            continue
        take(freed_in)  # the pass the block was freed in, answered
        sched.build_connector_meta(NS())
        assert manager.stored == [block.block_id]


# -- the reply and the stage's deferred work -------------------------------------------


class _Device:
    """A stream: an event records a snapshot of every work item dispatched before it
    (torch_tpu's Event.record materializes the stream) and synchronizes once they have
    all run."""

    def __init__(self):
        self.dispatched = []

    def dispatch(self):
        work = threading.Event()
        self.dispatched.append(work)
        return work

    def event_class(self):
        device = self

        class _Event:
            def __init__(self):
                self.covers = []

            def record(self):
                self.covers = list(device.dispatched)
                return self

            def synchronize(self):
                for work in self.covers:
                    assert work.wait(30), "device work never ran"

        return _Event


@pytest.mark.parametrize("guard", [None, "written"])
def test_a_reply_while_the_stage_deferred_work_is_pending_leaves_the_block_young(
    monkeypatch, take, guard
):
    """The last stage's reply for the pass a block was freed in leaves its output thread
    only after the copy gate, re-armed behind the drafter's deferred graph (the real
    AsyncTPUCopyState and AsyncTPUModelRunnerOutput.get_output). Replies of earlier
    passes arrive meanwhile and the forward has run, but while the deferred work is
    pending the block stays young under the written guard. The passes guard stores it
    once pipeline_parallel_size + 2 passes are built, before that work has run."""
    from vllm.v1.outputs import ModelRunnerOutput

    from vllm_torchtpu.runner.tpu_runner_async_output import (
        AsyncTPUCopyState,
        AsyncTPUModelRunnerOutput,
    )

    device = _Device()
    monkeypatch.setattr(torch, "tpu", NS(Event=device.event_class()), raising=False)
    sched = _sched(monkeypatch, guard, reserve=4)
    manager = sched._raiden_manager
    pool = _pool(n=2)
    (block,) = _cached(pool, 1)
    sched._vasync.pools[id(pool)] = pool

    earlier = [NS() for _ in range(3)]
    for so in earlier:
        sched.build_connector_meta(so)
    pool.free_blocks([block])
    freed_in = NS()
    sched.build_connector_meta(freed_in)

    # The last stage runs that pass: the forward (its GDN and PLE pool writes), the
    # token copy and its gate, the drafter's deferred graph, the gate re-armed behind
    # it; the output thread then waits on the gate.
    forward = device.dispatch()
    state = AsyncTPUCopyState.from_device_chunks(
        [torch.zeros(1, dtype=torch.int64)], [1]
    )
    drafter = device.dispatch()
    state.fence_pending_device_work()
    output = AsyncTPUModelRunnerOutput(
        ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[], logprobs=None),
        state,
        [],
    )
    replies = queue.Queue()
    output_thread = threading.Thread(
        target=lambda: replies.put(output.get_output()), daemon=True
    )
    output_thread.start()
    try:
        for so in earlier:
            take(so)  # the earlier passes' replies arrive
        forward.set()  # the forward has run; the drafter's graph has not
        for _ in range(3 * (PP + 2)):
            sched.build_connector_meta(NS())
        output_thread.join(0.2)
        assert replies.empty() and output_thread.is_alive()
        if guard is None:
            assert manager.stored == [
                block.block_id
            ]  # copied while the stage still had work to run
            return
        assert manager.stored == []
        drafter.set()
        output_thread.join(30)
        assert replies.get_nowait().sampled_token_ids == [[0]]
        take(freed_in)
        sched.build_connector_meta(NS())
        assert manager.stored == [block.block_id]
    finally:
        forward.set()
        drafter.set()
        output_thread.join(30)


# -- the ring's depth ------------------------------------------------------------------


@pytest.mark.parametrize("guard", [None, "written"])
def test_twelve_passes_in_flight_evict_ahead_waits_for_the_free_pass_output(
    monkeypatch, take, guard
):
    """A PP8 ring prefill keeps 12 passes in flight. A block freed in pass s is parked
    for its store at pass s + 10 under the passes guard, two passes before the engine
    has taken pass s's output; under the written guard at pass s + 12, the first pass
    built after it."""
    sched = _sched(monkeypatch, guard, reserve=4)
    manager = sched._raiden_manager
    pool = _pool(n=2)
    (block,) = _cached(pool, 1)
    sched._vasync.pools[id(pool)] = pool
    engine = _Engine(sched, take, RING_DEPTH)
    for _ in range(2 * RING_DEPTH):
        engine.step()
    s = len(engine.passes)
    engine.step(schedule=lambda: pool.free_blocks([block]))
    stored_at = answered_then = None
    for _ in range(2 * RING_DEPTH):
        n = len(engine.passes)
        answered = engine.answered
        engine.step()
        if manager.stored and stored_at is None:
            stored_at, answered_then = n, answered
    assert manager.stored == [block.block_id]
    if guard is None:
        assert (
            stored_at == s + PP + 2 and answered_then <= s
        )  # pass s's output not yet taken
    else:
        assert stored_at == s + RING_DEPTH and answered_then == s + 1
        assert sched.telemetry["victim_passes_unanswered"] == RING_DEPTH - 1


@pytest.mark.parametrize("offset", [PP + 2, RING_DEPTH - 1, RING_DEPTH])
@pytest.mark.parametrize("guard", [None, "written"])
def test_twelve_passes_in_flight_allocation_stores_only_after_the_free_pass_output(
    monkeypatch, take, guard, offset
):
    """The allocation path on the same ring: a block evicted ``offset`` passes after the
    pass it was freed in is stored under the written guard only once that pass's output
    has been taken."""
    sched = _sched(monkeypatch, guard)
    manager = sched._raiden_manager
    pool = _pool(n=2)
    (block,) = _cached(pool, 1)
    engine = _Engine(sched, take, RING_DEPTH)
    for _ in range(2 * RING_DEPTH):
        engine.step()
    s = len(engine.passes)
    engine.step(schedule=lambda: pool.free_blocks([block]))
    while len(engine.passes) < s + offset:
        engine.step()
    answered = engine.answered
    engine.step(schedule=lambda: pool.get_new_blocks(pool.get_num_free_blocks()))
    expect_stored = guard is None or answered > s
    assert manager.stored == ([block.block_id] if expect_stored else [])
    assert expect_stored == (guard is None or offset >= RING_DEPTH)
    if not expect_stored:
        assert sched.telemetry["victim_young"] == 1


# -- the switch off --------------------------------------------------------------------


def test_switch_off_is_the_passes_guard(monkeypatch, take):
    """Unset: no output hook, no pass tags, the guard is pipeline_parallel_size + 2
    passes built, and taking outputs changes no decision."""
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = _sched(monkeypatch, None, reserve=8)
    tap, manager = sched._victim_tap, sched._raiden_manager
    assert "_tpu_victim_output_patch" not in Scheduler.__dict__
    assert "_victim_written" not in sched.__dict__ and sched._victim_min_age == PP + 2
    pool = _pool(n=7)
    blocks = _cached(pool, 6)
    sched._vasync.pools[id(pool)] = pool
    stamps = {}
    stored_at = {}
    outs = []
    for p in range(40):
        if p in (2, 5, 9):
            freed = blocks[:2] if p == 2 else blocks[2:4] if p == 5 else blocks[4:]
            pool.free_blocks(freed)
            stamps.update({b.block_id: p for b in freed})
        assert sched._victim_ref() == tap.step == p
        before = len(manager.stored)
        outs.append(NS())
        sched.build_connector_meta(outs[-1])
        for block_id in manager.stored[before:]:
            stored_at[block_id] = p
        if p % 3 == 0:
            take(outs[-1])  # answered outputs: no effect on the passes guard
    assert not tap.outstanding and tap.done == 0
    assert "victim_passes_unanswered" not in sched.telemetry
    assert stored_at == {b: stamps[b] + PP + 2 for b in stamps}


# -- liveness --------------------------------------------------------------------------


def test_every_candidate_young_allocation_proceeds_and_nothing_waits(monkeypatch, take):
    """With the written guard and no output ever taken (a stage that stopped replying),
    evict-ahead parks nothing and an allocation of every free block returns at once: the
    young victims are counted, not stored, and no store is drained."""
    sched = _sched(monkeypatch, "written", reserve=8)
    manager = sched._raiden_manager
    pool = _pool(n=8)
    blocks = _cached(pool, 7)  # the null block is the pool's eighth
    sched._vasync.pools[id(pool)] = pool
    for _ in range(3):
        sched.build_connector_meta(NS())
    pool.free_blocks(blocks)
    for _ in range(4 * RING_DEPTH):
        sched.build_connector_meta(NS())
    assert manager.stored == [] and sched._vasync.parked == {}
    got = pool.get_new_blocks(len(blocks))
    assert len(got) == len(blocks)
    sched.build_connector_meta(NS())
    tel = sched.telemetry
    assert tel["victim_young"] == len(blocks) and tel.get("victim_stores", 0) == 0
    assert manager.stored == [] and manager.drains == 0
    assert sched._victim_tap.done == 0
