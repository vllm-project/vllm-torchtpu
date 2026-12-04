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
"""Finished Raiden offload loads completed on the scheduler at the start of a
step (TPU_RAIDEN_SCHEDULER_COMPLETION), against the fake Raiden store."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec

# The module, not its TestLazyOffload: a test class imported by name would be
# collected again here.
import tests.offload.test_raiden_store_offload as store_tests
from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _ctx,
    _key,
    make_manager,
    seed_host_entries,
    sub_hashes,
)
from vllm_torchtpu.core.raiden_scheduler_completion import (
    complete_loads_at_schedule_start,
    patch_engine_core_for_scheduler_completion,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)
from vllm_torchtpu.offload.raiden_connector import (
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    FinishedJob,
    RaidenLoadStoreSpec,
)

# Workers of a PP8 x TP1 engine: one per pipeline stage, each holding its
# stage's layers.
WORKERS = 8


class _PerWorkerStore(FakeKVCacheStore):
    """A store whose load of a block is done once every worker has copied its
    part: each stage's worker copies its own layers, and the store reports
    the block when all of them have."""

    def __init__(self, workers=WORKERS):
        super().__init__()
        self.workers = workers
        self.copied: dict[bytes, set[int]] = {}

    def complete_load_on(self, rank, block_hashes):
        for block_hash in block_hashes:
            ranks = self.copied.setdefault(block_hash, set())
            ranks.add(rank)
            if len(ranks) == self.workers:
                self.complete_load([block_hash])


class _Scheduler:
    """vLLM's Scheduler as far as the completion uses it: its requests, the
    release from WAITING_FOR_REMOTE_KVS, and a schedule() that runs the
    waiting requests whose loads are done."""

    def __init__(self, connector, req_ids=("r1",)):
        self.connector = connector
        self.requests = {req_id: object() for req_id in req_ids}
        self.finished_recving_kv_req_ids: set[str] = set()

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        for req_id in kv_connector_output.finished_recving or ():
            assert req_id in self.requests
            self.finished_recving_kv_req_ids.add(req_id)

    def schedule(self, throttle_prefills=False):
        runnable = sorted(self.finished_recving_kv_req_ids)
        self.finished_recving_kv_req_ids.clear()
        return runnable


@pytest.fixture(autouse=True)
def base_update(monkeypatch):
    """Upstream's job bookkeeping, recorded instead of run."""
    recorder = MagicMock()
    monkeypatch.setattr(
        OffloadingConnectorScheduler, "update_connector_output", recorder
    )
    return recorder


def _load_job(keys, device_block_ids, req_id="r1"):
    return TransferJob(
        req_id=req_id,
        src_spec=RaidenLoadStoreSpec(keys),
        dst_spec=GPULoadStoreSpec(
            device_block_ids, group_sizes=[len(device_block_ids)], block_indices=[0]
        ),
    )


def _build_meta(sched, load_jobs=None):
    stock = OffloadingConnectorMetadata(
        load_jobs=load_jobs or {}, store_jobs={}, jobs_to_flush=set()
    )
    with patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", return_value=stock
    ):
        return sched.build_connector_meta(MagicMock())


def _sched(manager=None, jobs=None, transfer_jobs=None):
    """The scheduler-side connector with upstream's bookkeeping for request
    r1's load jobs."""
    jobs = jobs or {3: SimpleNamespace(is_store=False)}
    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(num_workers=WORKERS)
    sched._raiden_manager = manager
    sched._fence_pending = {}
    sched._pending_failed_jobs = []
    sched._jobs = jobs
    sched._req_status = {
        "r1": SimpleNamespace(transfer_jobs=set(transfer_jobs or jobs))
    }
    return sched


def _loading(store=None):
    """Request r1 waiting for its host-tier load of one key (4 sub-blocks),
    submitted as job 3; returns the store, the connector's scheduler side and
    a vLLM scheduler whose connector is the Raiden facade."""
    store = store or FakeKVCacheStore()
    manager = make_manager(store, world_size=WORKERS)
    seed_host_entries(store, _key(0))
    manager.prepare_load([_key(0)], _ctx("r1"))
    sched = _sched(manager)
    _build_meta(sched, load_jobs={3: _load_job([_key(0)], [10])})
    facade = object.__new__(TPURaidenOffloadingConnector)
    facade.connector_scheduler = sched
    return store, sched, _Scheduler(facade)


def _completed_jobs(base_update):
    return [
        call.args[0].kv_connector_worker_meta.completed_jobs
        for call in base_update.call_args_list
    ]


def test_without_the_poll_a_finished_load_is_echoed(base_update):
    store, sched, scheduler = _loading()
    store.complete_load(sub_hashes(_key(0)))
    assert scheduler.schedule() == []
    meta = _build_meta(sched)
    assert meta.finished_load_jobs == {3: "r1"}
    assert meta.failed_load_device_block_ids == []
    assert sched._scheduler is None
    base_update.assert_not_called()


def test_a_finished_load_runs_in_the_same_step_without_an_echo(base_update):
    store, sched, scheduler = _loading()
    assert complete_loads_at_schedule_start(scheduler)
    assert scheduler.schedule() == []
    store.complete_load(sub_hashes(_key(0)))
    assert scheduler.schedule() == ["r1"]
    # completed as if every worker had echoed it, once
    assert _completed_jobs(base_update) == [{3: WORKERS}]
    meta = _build_meta(sched)
    assert meta.finished_load_jobs == {}
    assert meta.failed_load_device_block_ids == []
    assert _completed_jobs(base_update) == [{3: WORKERS}]


def test_a_load_finished_on_only_some_workers_does_not_complete(base_update):
    store, sched, scheduler = _loading(_PerWorkerStore())
    complete_loads_at_schedule_start(scheduler)
    blocks = sub_hashes(_key(0))
    for rank in range(WORKERS - 1):
        store.complete_load_on(rank, blocks)
        assert scheduler.schedule() == []
        assert _build_meta(sched).finished_load_jobs == {}
    assert scheduler.finished_recving_kv_req_ids == set()
    base_update.assert_not_called()
    store.complete_load_on(WORKERS - 1, blocks)
    assert scheduler.schedule() == ["r1"]
    assert _completed_jobs(base_update) == [{3: WORKERS}]


def test_a_load_with_a_block_still_copying_does_not_complete(base_update):
    store, sched, scheduler = _loading(_PerWorkerStore())
    complete_loads_at_schedule_start(scheduler)
    *first, last = sub_hashes(_key(0))
    for rank in range(WORKERS):
        store.complete_load_on(rank, first)
    assert scheduler.schedule() == []
    base_update.assert_not_called()
    for rank in range(WORKERS):
        store.complete_load_on(rank, [last])
    assert scheduler.schedule() == ["r1"]


def test_a_load_finished_during_the_step_completes_at_its_end(base_update):
    store, sched, scheduler = _loading()
    complete_loads_at_schedule_start(scheduler)
    assert scheduler.schedule() == []
    store.complete_load(sub_hashes(_key(0)))
    # build_connector_meta ends the same schedule() call
    meta = _build_meta(sched)
    assert meta.finished_load_jobs == {}
    assert _completed_jobs(base_update) == [{3: WORKERS}]
    assert scheduler.schedule() == ["r1"]


def test_a_failed_load_stays_on_the_echo(base_update):
    store, sched, scheduler = _loading()
    complete_loads_at_schedule_start(scheduler)
    store.complete_load(sub_hashes(_key(0)), success=False)
    assert scheduler.schedule() == []
    base_update.assert_not_called()
    meta = _build_meta(sched)
    assert meta.finished_load_jobs == {3: "r1"}
    # the destination block, reported by the workers as a load error
    assert meta.failed_load_device_block_ids == [10]
    # reported once
    meta = _build_meta(sched)
    assert meta.finished_load_jobs == {}
    assert meta.failed_load_device_block_ids == []


def test_a_request_with_another_load_in_flight_is_not_released(base_update):
    load = SimpleNamespace(is_store=False)
    sched = _sched(jobs={3: load, 4: load})
    scheduler = _Scheduler(None)
    finished = FinishedJob(job_id=3, op=AdmissionOp.LOAD, success=True, req_id="r1")
    assert sched._complete_jobs_directly(scheduler, [finished]) == 0
    assert scheduler.finished_recving_kv_req_ids == set()
    assert _completed_jobs(base_update) == [{3: WORKERS}]
    finished = FinishedJob(job_id=4, op=AdmissionOp.LOAD, success=True, req_id="r1")
    sched._jobs = {4: load}
    assert sched._complete_jobs_directly(scheduler, [finished]) == 1
    assert scheduler.finished_recving_kv_req_ids == {"r1"}


def test_the_worker_side_facade_completes_nothing():
    facade = object.__new__(TPURaidenOffloadingConnector)
    facade.connector_scheduler = None
    assert facade.poll_and_complete_transfers(_Scheduler(facade)) == 0


class _FakeEngineCore:
    def __init__(self, connector=None):
        self.scheduler = _Scheduler(connector)


@pytest.fixture
def engine_core_cls(monkeypatch):
    from vllm.v1.engine import core as engine_core

    class FakeEngineCore(_FakeEngineCore):
        pass

    monkeypatch.setattr(engine_core, "EngineCore", FakeEngineCore)
    return FakeEngineCore


def test_the_flag_off_leaves_the_engine_core_alone(monkeypatch, engine_core_cls):
    monkeypatch.delenv("TPU_RAIDEN_SCHEDULER_COMPLETION", raising=False)
    init = engine_core_cls.__init__
    patch_engine_core_for_scheduler_completion(SimpleNamespace())
    assert engine_core_cls.__init__ is init
    scheduler = engine_core_cls().scheduler
    assert scheduler.schedule.__func__ is _Scheduler.schedule


def test_the_flag_on_polls_before_every_step(monkeypatch, engine_core_cls):
    monkeypatch.setenv("TPU_RAIDEN_SCHEDULER_COMPLETION", "1")
    patch_engine_core_for_scheduler_completion(SimpleNamespace())
    connector = SimpleNamespace(poll_and_complete_transfers=MagicMock(return_value=0))
    scheduler = engine_core_cls(connector).scheduler
    assert scheduler.schedule() == []
    assert scheduler.schedule() == []
    assert connector.poll_and_complete_transfers.call_count == 2
    connector.poll_and_complete_transfers.assert_called_with(scheduler)
    init = engine_core_cls.__init__
    patch_engine_core_for_scheduler_completion(SimpleNamespace())
    assert engine_core_cls.__init__ is init


def test_a_connector_without_the_poll_keeps_the_echo(monkeypatch, engine_core_cls):
    monkeypatch.setenv("TPU_RAIDEN_SCHEDULER_COMPLETION", "1")
    patch_engine_core_for_scheduler_completion(SimpleNamespace())
    for connector in (None, object(), _multi(SimpleNamespace())):
        scheduler = engine_core_cls(connector).scheduler
        assert scheduler.schedule.__func__ is _Scheduler.schedule


def _multi(*children):
    multi = object.__new__(TPUMultiConnector)
    multi._connectors = list(children)
    return multi


def _loading_through_multi(store=None):
    """_loading on a P/D producer: the scheduler's connector is a
    TPUMultiConnector over the transfer connector, which has no poll, and
    the Raiden offloading facade."""
    store, sched, scheduler = _loading(store)
    scheduler.connector = _multi(SimpleNamespace(), scheduler.connector)
    return store, sched, scheduler


def test_a_load_completes_through_the_multi_connector_once_every_worker_has_it(
    base_update,
):
    store, sched, scheduler = _loading_through_multi(_PerWorkerStore())
    assert complete_loads_at_schedule_start(scheduler)
    blocks = sub_hashes(_key(0))
    for rank in range(WORKERS - 1):
        store.complete_load_on(rank, blocks)
        assert scheduler.schedule() == []
    base_update.assert_not_called()
    store.complete_load_on(WORKERS - 1, blocks)
    assert scheduler.schedule() == ["r1"]
    assert _completed_jobs(base_update) == [{3: WORKERS}]
    assert _build_meta(sched).finished_load_jobs == {}


def test_the_multi_connector_polls_only_children_that_complete_loads():
    poll = MagicMock(return_value=2)
    multi = _multi(SimpleNamespace(), SimpleNamespace(poll_and_complete_transfers=poll))
    scheduler = _Scheduler(multi)
    assert multi.completes_loads_on_scheduler
    assert multi.poll_and_complete_transfers(scheduler) == 2
    poll.assert_called_once_with(scheduler)


def test_a_multi_connector_without_a_polling_child_is_not_wrapped():
    multi = _multi(SimpleNamespace(), SimpleNamespace())
    assert not multi.completes_loads_on_scheduler
    scheduler = _Scheduler(multi)
    assert not complete_loads_at_schedule_start(scheduler)
    assert scheduler.schedule.__func__ is _Scheduler.schedule


def _lazy_sched():
    """The lazy offload scheduler side of the store tests, over a real free
    queue, with a vLLM scheduler attached by a first poll; returns the
    helper holding the store and the queue, and the scheduler side."""
    helper = store_tests.TestLazyOffload()
    sched = helper._make()
    sched._pending_failed_jobs = []
    assert sched.poll_and_complete_transfers(_Scheduler(None, req_ids=())) == 0
    return helper, sched


def _lazy_store_launched(fail=False):
    """A lazy offload store of one cached block in the window, fenced by
    every worker and launched."""
    helper, sched = _lazy_sched()
    helper._cache(1, b"h1", helper.TPC)
    helper._step(sched)
    (job_id,) = sched._fence_pending
    helper.store.fail_save = fail
    sched.update_connector_output(helper._worker_output(fenced=[job_id]))
    return helper, sched, job_id


def test_a_lazy_store_completes_on_the_scheduler(base_update):
    helper, sched, job_id = _lazy_store_launched()
    assert helper.manager.is_job_launched(job_id)
    helper.store.complete_save(sub_hashes(helper._okey(b"h1")))
    assert sched.poll_and_complete_transfers(_Scheduler(None, req_ids=())) == 0
    assert job_id not in sched._jobs
    assert job_id not in sched._lazy.jobs
    assert sched._block_id_to_pending_jobs == {}
    meta = helper._step(sched)
    assert meta.finished_store_job_ids == []
    # the tier holds the block now: the scan leaves it alone
    assert sched._fence_pending == {}
    assert sched._lazy.stats["stored"] == 1


def test_a_failed_lazy_store_completed_on_the_scheduler_is_not_retried(
    base_update,
):
    helper, sched, job_id = _lazy_store_launched(fail=True)
    assert sched.poll_and_complete_transfers(_Scheduler(None, req_ids=())) == 0
    assert sched._lazy.stats["failed"] == 1
    assert helper._okey(b"h1") in sched._lazy.failed_keys
    assert job_id not in sched._jobs
    # the block still waits in the window; it is not offered again
    meta = helper._step(sched)
    assert meta.finished_store_job_ids == []
    assert sched._fence_pending == {}


def test_a_lazy_store_cancelled_before_launch_completes_on_the_scheduler(
    base_update,
):
    helper, sched = _lazy_sched()
    helper._cache(1, b"h1", helper.TPC)
    helper._step(sched)
    (job_id,) = sched._fence_pending
    helper._allocate(sched, 1)
    meta = helper._step(sched)
    assert meta.finished_store_job_ids == []
    assert sched._lazy.stats["cancelled"] == 1
    assert job_id not in sched._lazy.jobs
    assert sched._jobs == {}
    assert sched._block_id_to_pending_jobs == {}
    assert helper.store.calls_named("insert") == []
