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
"""Cross-feature integration tests for the Round-3 Mega-Stack:

- E3 asymmetric P/D DRAM dedup (`allow_remote_reads`, `dedup_remote_stores`,
  batched global dedup, multi-island prefetch, per-job `remote_slices`).
- Exclusive HBM<->DRAM write-back (`TPU_RAIDEN_WB_EXCLUSIVE`: `victim`,
  `demote`, `evict`, `load_demote`, `UrgentPackSyncConnector`,
  `ExternalErasureTracker`).
- Lossless DSpark sliding-window draft KV capping
  (`TPU_RAIDEN_DRAFT_KV_SWA_CAP`, `DraftSwaSidecarDirectory`,
  `DraftSwaWorkerSidecar`, `DraftSwaPrefixGuard`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
    RequestOffloadState,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.offload.test_draft_kv_swa_cap import (
    _FakeKVCacheManager,
    _make_cpu_jax_programs,
    _minimax_unified_kv_cache_config,
)
from tests.offload.test_raiden_exclusive import (
    _DemotableFakeStore,
    _EvictableFakeStore,
)
from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _ctx,
    make_manager,
    seed_global_entries,
    seed_host_entries,
    sub_hashes,
)
from tests.offload.test_raiden_wb_blocks import _scheduler
from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
    UrgentPackSyncConnector,
    _validate_draft_kv_swa_cap_agreement,
)
from vllm_torchtpu.offload import raiden_store as rs
from vllm_torchtpu.offload.draft_swa import (
    DraftSwaSidecarDirectory,
    DraftSwaWorkerSidecar,
    attach_draft_swa_prefix_guard,
    parse_draft_kv_swa_cap,
)
from vllm_torchtpu.offload.raiden_connector import (
    RaidenOffloadingConnectorMetadata,
    RaidenOffloadingWorkerMetadata,
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
    WriteBackPolicy,
)
from vllm_torchtpu.offload.raiden_staging import (
    StagedStepOutput,
    StagedTransferScheduler,
    StagingBuffer,
)
from vllm_torchtpu.offload.raiden_store import (
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
)


def _block_hash(i: int) -> bytes:
    return b"mega_%04d" % i


def _mkey(i: int) -> OffloadKey:
    return make_offload_key(_block_hash(i), 0)


def _make_request(
    req_id: str,
    num_chunks: int,
    *,
    block_tokens: int = 1024,
    finished: bool = False,
    num_computed_tokens: int | None = None,
) -> SimpleNamespace:
    num_tokens = num_chunks * block_tokens
    hashes = [_block_hash(i) for i in range(num_chunks)]
    return SimpleNamespace(
        request_id=req_id,
        block_hashes=hashes,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        num_computed_tokens=(
            num_tokens if num_computed_tokens is None else num_computed_tokens
        ),
        skip_reading_prefix_cache=False,
        kv_transfer_params=None,
        kv_hints=None,
        status=(RequestStatus.FINISHED_STOPPED if finished else RequestStatus.RUNNING),
        is_finished=lambda: finished,
    )


def _make_full_scheduler(
    store: FakeKVCacheStore,
    *,
    num_blocks: int = 64,
    allow_remote_reads: bool = True,
    dedup_remote_stores: bool = True,
    exclusive: str = "demote",
    draft_swa_cap: bool = True,
    sidecar_capacity: int = 32,
    root_blocks: int = 2,
    staging_blocks: int = 0,
    write_back: WriteBackPolicy | None = None,
    store_chunk_range: tuple[int, int | None] = (0, None),
) -> tuple[
    TPURaidenOffloadingScheduler,
    RaidenOffloadingManager,
    BlockPool,
    _FakeKVCacheManager,
]:
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=num_blocks,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=allow_remote_reads,
        dedup_remote_stores=dedup_remote_stores,
    )
    mgr._stats = Counter()

    if write_back is None and exclusive != "off":
        write_back = WriteBackPolicy.from_extra_config(
            {
                "store_policy": {
                    "mode": "write_back",
                    "granularity": "block",
                    "exclusive": exclusive,
                }
            }
        )

    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(
        num_workers=1,
        blocks_per_chunk=1,
        tokens_per_hash=1024,
        offload_prompt_only=False,
        supports_partial_tail=False,
        alignment_tokens=None,
        retention_interval=None,
        dcp_world_size=1,
        sync_load_budget_bytes=0,
        kv_bytes_per_token=1,
        kv_group_configs=(
            SimpleNamespace(
                group_idx=0,
                tokens_per_block=1024,
                tokens_per_chunk=1024,
                hashes_per_chunk=1,
                is_eagle_group=False,
                requires_cow_source=False,
                sliding_window_size_in_chunks=None,
                load_window_size_in_chunks=lambda *_a, **_kw: None,
                kv_cache_spec=SimpleNamespace(prefix_cacheable=True),
                manager_cls=SimpleNamespace(
                    reachable_block_mask=lambda **_kw: None,
                ),
                kv_event_group_spec=None,
            ),
        ),
    )
    sched.manager = mgr
    sched._raiden_manager = mgr
    sched._connector_stats = MagicMock()
    sched._info_sent = True
    sched._full_attention_groups = (0,)
    sched._sliding_window_groups = ()
    sched._lookup_groups = (0,)
    sched._mamba_align_size = None
    sched._partial_tail_block_size = 0
    sched._eagle_proof_margins = {}
    sched._max_eagle_proof_margin = 0
    sched._cow_source_groups = frozenset()
    sched._req_status = {}
    sched._current_batch_load_jobs = {}
    sched._current_batch_sync_loads = set()
    sched._current_batch_sync_load_bytes = 0
    sched._current_batch_jobs_to_flush = set()
    sched._current_batch_allocated_block_ids = set()
    sched._chunks_being_loaded = set()
    sched._job_counter = 0
    sched._stale_job_threshold = 0
    sched._reset_fence = {}
    sched._reset_fence_since = 0.0
    sched._jobs = {}
    sched._block_id_to_pending_jobs = {}
    sched._events_tracker = MagicMock()
    sched._step_region = None
    sched._fence_pending = {}
    sched._write_back = write_back
    sched._store_chunk_min, sched._store_chunk_max = store_chunk_range
    sched._contiguous_alloc_scan_factor = 0
    sched._wb_blocks = {}
    sched._wb_owners = {}
    sched._wb_ahead_resident = set()
    sched._wb_window_stale = True
    sched._wb_step_load_blocks = 0
    sched._wb_allowed = {}
    sched._wb_urgent = set()
    sched._wb_to_release = set()
    sched._wb_last_log = 0.0
    sched.wb_counters = Counter()
    sched._lru_refresh_on_finish = False
    sched._offload_stats = False
    sched._loss_trace = False
    sched._flush_real_reuse = False
    sched._wb_drop_covered = False
    sched._staged_rescue = False
    sched._fresh_block_ids = None
    sched._step_fresh_block_ids = set()
    sched._step_out_of_range_draft_reqs = set()
    sched._step_draft_candidates = None
    sched._exclusive_restore_active = False
    if write_back is not None and write_back.exclusive_restore != "off":
        active = mgr.enable_exclusive_restore(write_back.exclusive_restore)
        sched._exclusive_restore_active = active != "off"
    if sched._exclusive_restore_active or (
        write_back is not None and write_back.victim
    ):
        mgr._lru_refresh_on_store = True

    pool = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=1024
    )
    sched.attach_block_pool(pool)
    if (
        write_back is not None
        and write_back.late_store
        and sched._fresh_block_ids is None
    ):
        sched._watch_free_queue(pool)

    if staging_blocks > 0:
        sched._staged = StagedTransferScheduler(
            mgr,
            num_rows=staging_blocks,
            num_workers=1,
            row_bytes=4096,
        )
        mgr.set_queued_remote_probe(sched._staged.is_remote_sub_hash_queued)
    else:
        sched._staged = None

    kv_mgr = _FakeKVCacheManager(block_size=1024)
    sched._draft_store_acks = {}
    if draft_swa_cap:
        sched._draft_sliding_window = 4096
        sched._draft_logical_block_tokens = 1024
        sched._draft_sidecar_dir = DraftSwaSidecarDirectory(
            capacity=sidecar_capacity,
            sliding_window=4096,
            logical_block_tokens=1024,
            root_blocks=root_blocks,
        )
        sched.attach_kv_cache_manager(kv_mgr)
    else:
        sched._draft_sliding_window = None
        sched._draft_logical_block_tokens = 0
        sched._draft_sidecar_dir = None
        sched._draft_prefix_guard = None

    return sched, mgr, pool, kv_mgr


def _register_req(
    sched: TPURaidenOffloadingScheduler,
    req: SimpleNamespace,
    block_ids: list[int],
    *,
    num_locally_computed_tokens: int = 0,
    next_stored_chunk_idx: int = 0,
) -> RequestOffloadState:
    ctx = ReqContext(req_id=req.request_id)
    offload_ctx = sched.manager.on_new_request(ctx)
    state = RequestOffloadState(
        config=sched.config,
        req=req,
        req_context=ctx,
        offloading_context=offload_ctx,
        num_locally_computed_tokens=num_locally_computed_tokens,
    )
    state.update_offload_keys()
    state.group_states[0].block_ids = list(block_ids)
    state.group_states[0].next_stored_chunk_idx = next_stored_chunk_idx
    sched._req_status[req.request_id] = state
    return state


@dataclass
class _FakeSchedOutput:
    scheduled_new_reqs: list[SimpleNamespace] = field(default_factory=list)
    scheduled_cached_reqs: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=set(),
            resumed_from_preemption=[],
        )
    )
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    finished_req_ids: set[str] = field(default_factory=set)
    preempted_req_ids: set[str] = field(default_factory=set)
    kv_cache_block_copies: list[object] | None = None
    kv_connector_block_state: object | None = None


def _sched_output(
    *,
    new_reqs: list[str] = (),
    finished: set[str] | None = None,
    num_scheduled_tokens: dict[str, int] | None = None,
    preempted: set[str] | None = None,
    new_blocks: dict[str, list[int]] | None = None,
) -> _FakeSchedOutput:
    scheduled_new = [
        SimpleNamespace(
            req_id=rid,
            block_ids=([new_blocks[rid]] if new_blocks and rid in new_blocks else [[]]),
        )
        for rid in new_reqs
    ]
    return _FakeSchedOutput(
        scheduled_new_reqs=scheduled_new,
        num_scheduled_tokens=(
            dict(num_scheduled_tokens)
            if num_scheduled_tokens is not None
            else dict.fromkeys(new_reqs, 0)
        ),
        finished_req_ids=set(finished or ()),
        preempted_req_ids=set(preempted or ()),
    )


# ---------------------------------------------------------------------------
# 1. E3-PD-Dedup x Excl-Demote / Excl-Evict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("store_cls", "mode", "has_cb"),
    [
        (_DemotableFakeStore, "demote", True),
        (_EvictableFakeStore, "evict", True),
        (_EvictableFakeStore, "evict", False),
    ],
)
def test_e3_excl_pure_remote_load_skips_local_demote_and_evict(
    monkeypatch, store_cls, mode, has_cb
):
    """Pure remote Decode-DRAM hits on Prefill must never enqueue into
    _pending_exclusive, never call local demote/evict, and never emit false
    erasure records."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = store_cls(cap=32)
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        dedup_remote_stores=True,
    )
    mgr._stats = Counter()
    if not has_cb:
        mgr._supports_eviction_callback = False
    assert mgr.enable_exclusive_restore(mode) == mode

    keys = [_mkey(i) for i in range(4)]
    for k in keys:
        seed_global_entries(store, k, device_block_size_factor=1)

    ctx = _ctx("req_remote_only")
    mgr.on_new_request(ctx)
    for k in keys:
        assert mgr.lookup(k, ctx) == LookupResult.HIT
    spec = mgr.prepare_load(keys, ctx)
    assert spec.pinned is True
    assert spec.remote_slices is not None and set(spec.remote_slices) == set(keys)

    mgr.submit_load_job(
        1,
        keys,
        [10, 11, 12, 13],
        "req_remote_only",
        pinned=True,
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )
    store.complete_remote_read(
        [h for k in keys for h in sub_hashes(k, 1)], success=True
    )
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1 and finished[0].success

    # Zero exclusive entries queued for pure-remote load!
    assert not mgr._pending_exclusive
    assert mgr._stats["exclusive_restore_deferred"] == 0

    mgr.release_pending_exclusive(["req_remote_only"])
    if mode == "demote":
        assert store.demote_calls == []
    else:
        assert store.evict_calls == []
        assert not mgr._erased_keys
        assert mgr.take_erased_block_hashes() == set()


@pytest.mark.parametrize(
    ("store_cls", "mode", "has_cb"),
    [
        (_DemotableFakeStore, "demote", True),
        (_EvictableFakeStore, "evict", True),
        (_EvictableFakeStore, "evict", False),
    ],
)
def test_e3_excl_mixed_local_and_remote_load_demotes_and_evicts_local_only(
    monkeypatch, store_cls, mode, has_cb
):
    """Mixed local + remote loads must pass ONLY local sub-hashes to
    KVCacheStore.demote()/evict(), never remote-only sub-hashes, and never
    mark remote keys as erased."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = store_cls(cap=32)
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        dedup_remote_stores=True,
    )
    mgr._stats = Counter()
    if not has_cb:
        mgr._supports_eviction_callback = False
    assert mgr.enable_exclusive_restore(mode) == mode

    local_keys = [_mkey(0), _mkey(1)]
    remote_keys = [_mkey(2), _mkey(3)]
    all_keys = local_keys + remote_keys
    for k in local_keys:
        seed_host_entries(store, k, device_block_size_factor=1)
        store._touch_mru(sub_hashes(k, 1)[0])
    for k in remote_keys:
        seed_global_entries(store, k, device_block_size_factor=1)

    ctx = _ctx("req_mixed")
    mgr.on_new_request(ctx)
    for k in all_keys:
        assert mgr.lookup(k, ctx) == LookupResult.HIT
    spec = mgr.prepare_load(all_keys, ctx)
    assert spec.pinned is True
    assert set(spec.remote_slices or ()) == set(remote_keys)

    mgr.submit_load_job(
        2,
        all_keys,
        [20, 21, 22, 23],
        "req_mixed",
        pinned=True,
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )
    local_subs = [h for k in local_keys for h in sub_hashes(k, 1)]
    remote_subs = [h for k in remote_keys for h in sub_hashes(k, 1)]
    store.complete_load(local_subs, success=True)
    store.complete_remote_read(remote_subs, success=True)
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1 and finished[0].success

    mgr.release_pending_exclusive(["req_mixed"])
    if mode == "demote":
        assert store.demote_calls == [local_subs]
    else:
        assert store.evict_calls == [local_subs]
        for k in local_keys:
            assert mgr.is_erased(k)
        for k in remote_keys:
            assert not mgr.is_erased(k)
        erased_hashes = mgr.take_erased_block_hashes()
        assert erased_hashes == {_block_hash(0), _block_hash(1)}


class _AutoSaveDemotableStore(_DemotableFakeStore):
    """Demotable fake store whose save() completes immediately for unstaged
    synchronous urgent late-store drains."""

    def save(self, block_hashes):
        ok = super().save(block_hashes)
        if ok:
            self.complete_save(block_hashes, success=True)
        return ok


def test_e3_excl_victim_late_store_dedups_remote_resident_blocks(monkeypatch):
    """Under victim=True (late_store_all_fresh=True) + dedup_remote_stores=True,
    evicted HBM blocks (both listed and unlisted fresh pops) still go through
    batched remote store dedup so Decode-resident blocks incur 0 local store."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=64)
    sched, mgr, pool, _ = _make_full_scheduler(
        store,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="demote",
        draft_swa_cap=False,
    )

    # 6-chunk finished request held in write-back; chunks 0..3 already live on
    # Decode peer DRAM, chunks 4..5 are cold (must be urgently late-stored).
    req = _make_request("r_victim", 6, finished=True)
    blocks = [1, 2, 3, 4, 5, 6]
    _register_req(sched, req, blocks)
    for i in range(4):
        seed_global_entries(store, _mkey(i), device_block_size_factor=1)

    # Register held blocks at finish.
    sched.build_connector_meta(_sched_output(finished={"r_victim"}))
    assert "r_victim" in sched._wb_blocks

    # Evict blocks 1, 2 (remote-resident) as listed reused+fresh, and blocks
    # 3 (remote-resident) + 5, 6 (cold) as UNLISTED fresh async-load targets!
    _register_req(sched, _make_request("r_other", 2), [])
    sched._fresh_block_ids = {1, 2, 3, 5, 6}
    meta = sched.build_connector_meta(
        _sched_output(new_reqs=["r_other"], new_blocks={"r_other": [1, 2]})
    )
    assert isinstance(meta, RaidenOffloadingConnectorMetadata)
    # Only cold chunks 4..5 (blocks 5, 6) should be saved!
    save_calls = store.calls_named("save")
    assert len(save_calls) == 1
    saved_hashes = set(save_calls[0].args[0])
    assert saved_hashes == {sub_hashes(_mkey(4), 1)[0], sub_hashes(_mkey(5), 1)[0]}
    assert mgr._stats["store_keys_remote_skipped"] == 3


def test_e3_excl_decode_load_demote_stays_readable_by_prefill(monkeypatch):
    """On Decode (allow_remote_reads=False, dedup_remote_stores=False,
    exclusive='load_demote'), local reloads demote entries to the LRU head
    without evicting them, keeping them published for Prefill read_remote and
    rescuable with 0 DMA on HBM eviction."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _DemotableFakeStore(cap=16)
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.2",
        allow_remote_reads=False,
        dedup_remote_stores=False,
    )
    mgr._stats = Counter()
    assert mgr.enable_exclusive_restore("demote") == "demote"
    assert mgr.remote_reads_enabled is False
    assert mgr.dedup_remote_stores_enabled is False

    k0, k1, k_other = _mkey(0), _mkey(1), _mkey(99)
    for k in (k0, k1, k_other):
        seed_host_entries(store, k, device_block_size_factor=1)
        store._touch_mru(sub_hashes(k, 1)[0])

    # Decode reloads k0, k1 from local DRAM and schedules the request.
    ctx = _ctx("d_req")
    mgr.on_new_request(ctx)
    assert mgr.lookup(k0, ctx) == LookupResult.HIT
    assert mgr.lookup(k1, ctx) == LookupResult.HIT
    spec = mgr.prepare_load([k0, k1], ctx)
    mgr.submit_load_job(
        1,
        [k0, k1],
        [5, 6],
        "d_req",
        pinned=True,
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )
    subs = [sub_hashes(k0, 1)[0], sub_hashes(k1, 1)[0]]
    store.complete_load(subs, success=True)
    assert len(mgr.poll_finished_jobs()) == 1
    mgr.release_pending_exclusive(["d_req"])

    # Demoted to LRU eviction end, yet still resident in Decode's store!
    assert store.demote_calls == [subs]
    assert list(store.lru.keys())[:2] == [subs[1], subs[0]]
    assert all(h in store.entries for h in subs)

    # When HBM later evicts k0, prepare_store skips DMA and promotes back to MRU!
    out = mgr.prepare_store([k0], _ctx("d_evict"))
    assert out is not None and out.keys_to_store == []
    assert list(store.lru.keys())[-1] == subs[0]


def test_e3_excl_unstaged_build_meta_drains_late_store_and_skips_colliding_remote(
    monkeypatch,
):
    """Unstaged build_connector_meta must satisfy BOTH invariants:
    1. Non-colliding urgent late-stores submit and drain STRICTLY BEFORE
       submit_load_job (so loads never overwrite source HBM blocks).
    2. Urgent late-stores colliding with a remote load prepared in the same
       step skip the colliding remote key (zero _hash_to_admission collision
       even after on_schedule_end cleared _step_prepared_remote)."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _DemotableFakeStore(cap=32)
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    k_remote = _mkey(10)
    k_evict = _mkey(20)
    seed_global_entries(store, k_remote, device_block_size_factor=1)

    ctx_load = _ctx("R_load")
    mgr.on_new_request(ctx_load)
    assert mgr.lookup(k_remote, ctx_load) == LookupResult.HIT
    load_spec = mgr.prepare_load([k_remote], ctx_load)
    mgr.prepare_store([k_evict, k_remote], _ctx("R_store"))

    s, _ = _scheduler(window_blocks=4)
    s._write_back = None
    s._staged = None
    s._raiden_manager = mgr
    s.manager = mgr
    s._fence_pending = {}
    s._wb_urgent = {"R_evict", "R_collide"}

    events: list[str] = []
    orig_submit_store = mgr.submit_store_job
    orig_drain = mgr.drain_jobs
    orig_submit_load = mgr.submit_load_job

    def tracked_store(job_id, keys, device_block_ids):
        events.append(f"store:{job_id}")
        orig_submit_store(job_id, keys, device_block_ids)

    def tracked_drain(job_ids):
        events.append(f"drain:{sorted(job_ids)}")
        # Complete the save during drain so drain_jobs succeeds immediately.
        store.complete_save(sub_hashes(k_evict, 1), success=True)
        return orig_drain(job_ids)

    def tracked_load(job_id, keys, device_block_ids, req_id, **kwargs):
        events.append(f"load:{job_id}")
        orig_submit_load(job_id, keys, device_block_ids, req_id, **kwargs)

    monkeypatch.setattr(mgr, "submit_store_job", tracked_store)
    monkeypatch.setattr(mgr, "drain_jobs", tracked_drain)
    monkeypatch.setattr(mgr, "submit_load_job", tracked_load)

    meta = OffloadingConnectorMetadata(
        load_jobs={
            10: SimpleNamespace(
                req_id="R_load",
                src_spec=load_spec,
                dst_spec=GPULoadStoreSpec([8], group_sizes=[1], block_indices=[0]),
            )
        },
        store_jobs={
            # Non-colliding urgent late-store reading HBM block 8 (the exact
            # destination of load job 10!) -> MUST drain before load 10.
            20: SimpleNamespace(
                req_id="R_evict",
                src_spec=GPULoadStoreSpec([8], group_sizes=[1], block_indices=[0]),
                dst_spec=RaidenLoadStoreSpec([k_evict]),
            ),
            # Colliding urgent late-store on k_remote -> MUST skip without save().
            21: SimpleNamespace(
                req_id="R_collide",
                src_spec=GPULoadStoreSpec([9], group_sizes=[1], block_indices=[0]),
                dst_spec=RaidenLoadStoreSpec([k_remote]),
            ),
        },
        jobs_to_flush=set(),
    )

    def fake_base(_self, _sched_out):
        mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))
        return meta

    sched_out = _sched_output()
    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        out = s.build_connector_meta(sched_out)

    assert events == ["store:20", "store:21", "drain:[20]", "load:10"]
    # Only k_evict saved; k_remote skipped without save(); load 10 owns admission.
    save_hashes = [h for c in store.calls_named("save") for h in c.args[0]]
    assert save_hashes == sub_hashes(k_evict, 1)
    assert set(out.finished_store_job_ids) == {20, 21}
    assert set(mgr._admissions) == {10}
    assert mgr._step_prepared_remote == set()


def test_e3_excl_staged_failed_remote_part_drops_exclusive_and_untracks_remote(
    monkeypatch,
):
    """When a staged mixed load's remote part fails after a local part landed,
    queued remote parts are abandoned cleanly without over-releasing local pins
    and pending exclusive demote for the local part is dropped."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _DemotableFakeStore(cap=32)
    sched, mgr, _, _ = _make_full_scheduler(
        store,
        allow_remote_reads=True,
        dedup_remote_stores=False,
        exclusive="demote",
        draft_swa_cap=False,
        staging_blocks=8,
    )
    assert sched._staged is not None
    # Force 4 keys per part so 12 keys split into 3 parts (local, remote, remote).
    sched._staged.max_part_rows = 4
    local_keys = [_mkey(i) for i in range(4)]
    remote_keys = [_mkey(i) for i in range(4, 12)]
    all_keys = local_keys + remote_keys
    for k in local_keys:
        seed_host_entries(store, k, device_block_size_factor=1)
        store._touch_mru(sub_hashes(k, 1)[0])
    for k in remote_keys:
        seed_global_entries(store, k, device_block_size_factor=1)

    ctx = _ctx("r_staged_fail")
    mgr.on_new_request(ctx)
    for k in all_keys:
        assert mgr.lookup(k, ctx) == LookupResult.HIT
    spec = mgr.prepare_load(all_keys, ctx)
    assert spec.pinned is True

    # Submit via staged scheduler: 8 rows fits part 0 (4 local) + part 1 (4 remote);
    # part 2 (4 remote) waits in _load_queue!
    out1 = StagedStepOutput()
    sched._staged.add_load_job(
        100,
        all_keys,
        list(range(10, 22)),
        "r_staged_fail",
        pinned=True,
        remote_slices=spec.remote_slices,
    )
    sched._staged.step(out1)
    assert all(
        sched._staged.is_remote_sub_hash_queued(sub_hashes(k, 1)[0])
        for k in remote_keys[4:]
    )

    # Part 0 (local) succeeds -> queues local exclusive; Part 1 (remote) fails!
    store.complete_load([sub_hashes(k, 1)[0] for k in local_keys], success=True)
    store.complete_remote_read(
        [sub_hashes(k, 1)[0] for k in remote_keys[:4]], success=False
    )
    out2 = StagedStepOutput()
    sched._staged.step(out2)
    assert "r_staged_fail" in out2.failed_load_req_ids
    # Queued remote part 2 was abandoned cleanly -> untracked & no false release!
    assert not any(
        sched._staged.is_remote_sub_hash_queued(sub_hashes(k, 1)[0])
        for k in remote_keys[4:]
    )
    released = {h for c in store.calls_named("release") for h in c.args[0]}
    for k in remote_keys:
        assert sub_hashes(k, 1)[0] not in released
    # Pending exclusive for local part 0 was dropped when part 1 failed!
    assert "r_staged_fail" not in (mgr._pending_exclusive or {})
    mgr.release_pending_exclusive(["r_staged_fail"])
    assert store.demote_calls == []


# ---------------------------------------------------------------------------
# 2. Excl-Demote x DSpark-SWA
# ---------------------------------------------------------------------------


def test_excl_swa_victim_unlisted_fresh_and_sidecar_restore_after_0dma_target_rescue(
    monkeypatch,
):
    """Under victim=True (demote) + draft_kv_swa_cap=True:
    1. Unlisted fresh HBM eviction rescues both target KV and tail draft KV
       via draft_urgent_stores.
    2. After loading tail blocks from sidecar + local DRAM (target demoted,
       still in local DRAM) and sidecar evicting those tail keys, a later
       unlisted HBM eviction skips target DMA (0-DMA MRU rescue) YET STILL
       urgently re-stores the evicted tail draft blocks into draft_urgent_stores
       and keeps has_pending_push_work() True until worker ack commits them."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=64)
    sched, mgr, _, _ = _make_full_scheduler(
        store,
        allow_remote_reads=False,
        dedup_remote_stores=False,
        exclusive="demote",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=1,
    )
    assert sched._draft_sidecar_dir is not None

    # 16-block request (L=16384, W=4096, B=1024 -> first_swa=12, tail=[12..15]).
    req1 = _make_request("r1", 16, finished=True)
    blocks1 = list(range(1, 17))
    _register_req(sched, req1, blocks1)
    sched.build_connector_meta(_sched_output(finished={"r1"}))
    assert "r1" in sched._wb_blocks

    # (a) Unlisted fresh pop of middle block 6 (idx 5) + tail blocks
    #     13..16 (idx 12..15).
    sched._fresh_block_ids = {6, 13, 14, 15, 16}
    meta1 = sched.build_connector_meta(_sched_output())
    assert isinstance(meta1, RaidenOffloadingConnectorMetadata)
    assert len(meta1.draft_urgent_stores) == 1
    assert meta1.draft_stores == {}
    batch1, pairs1 = next(iter(meta1.draft_urgent_stores.items()))
    # Middle block 6 (idx 5, neither root nor >= first_swa=12) MUST be excluded;
    # tail blocks 13..16 MUST be urgently stored!
    assert {b for b, _ in pairs1} == {13, 14, 15, 16}
    assert sched.has_pending_push_work() is True

    # Commit worker ack -> tail keys [12..15] become ready in sidecar!
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches={batch1: 1}
            )
        )
    )
    for i in range(12, 16):
        assert sched._draft_sidecar_dir.has_ready(_mkey(i))

    # Complete target store for [12..15] so they are resident in local DRAM.
    for i in range(12, 16):
        seed_host_entries(store, _mkey(i), device_block_size_factor=1)
        store._touch_mru(sub_hashes(_mkey(i), 1)[0])
    # Simulate demotion to LRU end (still resident in local DRAM!).
    store.demote([sub_hashes(_mkey(i), 1)[0] for i in range(12, 16)])

    # Now evict r1's tail keys [12..15] from the small draft sidecar!
    for i in range(12, 16):
        slot = sched._draft_sidecar_dir._ready_slots.pop(_mkey(i))
        sched._draft_sidecar_dir._free_slots.append(slot)
    assert not sched._draft_sidecar_dir.has_ready(_mkey(12))

    # (b) Request r2 holds the same 16 blocks (after loading from local DRAM +
    #     sidecar and finishing); HBM now evicts ALL of r2's tail blocks 23..26
    #     as UNLISTED fresh pops!
    req2 = _make_request("r2", 16, finished=True)
    blocks2 = list(range(11, 27))  # tail idx 12..15 -> blocks 23, 24, 25, 26
    _register_req(sched, req2, blocks2)
    sched.build_connector_meta(_sched_output(finished={"r2"}))
    # Remove r2's non-tail blocks from _wb_blocks so r2 is emptied and released
    # inside _wb_build_partial before build_connector_meta attaches draft meta!
    sched._wb_forget_blocks(set(blocks2[:12]))
    assert sched._wb_blocks["r2"] == {23, 24, 25, 26}

    store.calls.clear()
    sched._fresh_block_ids = {23, 24, 25, 26}
    meta2 = sched.build_connector_meta(_sched_output())
    # Target KV [12..15] is still in local DRAM -> 0 target save() DMA AND
    # r2 was released from _req_status, yet target entries moved back to MRU!
    assert store.calls_named("save") == []
    assert "r2" not in sched._req_status
    assert set(list(store.lru.keys())[-4:]) == {
        sub_hashes(_mkey(i), 1)[0] for i in range(12, 16)
    }
    # CRITICAL: draft sidecar STILL urgently rescues all 4 evicted tail blocks!
    assert len(meta2.draft_urgent_stores) == 1
    batch2, pairs2 = next(iter(meta2.draft_urgent_stores.items()))
    assert {b for b, _ in pairs2} == {23, 24, 25, 26}
    # Engine must keep stepping until draft_saved_batches acks batch2!
    assert sched.has_pending_push_work() is True

    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches={batch2: 1}
            )
        )
    )
    for i in range(12, 16):
        assert sched._draft_sidecar_dir.has_ready(_mkey(i))


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("resident", [True, False])
def test_excl_swa_victim_reallocated_missing_blocked_and_remark_kept(
    monkeypatch, resident, staged
):
    """Under victim mode + draft_kv_swa_cap:
    1. If a block B lacking draft KV (marked in guard.missing_block_ids) is
       reallocated via guarded_allocate_slots, B is removed from
       missing_block_ids and retained in reallocated_missing for this step, so
       victim draft_urgent_stores NEVER packs B's stale/garbage draft KV
       (both for locally resident 0-DMA rescue and cold target store paths).
    2. After build_connector_meta clears reallocated_missing, a fresh compute
       owner's B is clean and its valid draft KV IS urgently stored when later
       evicted.
    3. If a Stage-3 load re-marks a reallocated block in the SAME step before
       build_connector_meta, the re-mark survives clearing reallocated_missing."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=64)
    sched, _, _, kv_mgr = _make_full_scheduler(
        store,
        allow_remote_reads=False,
        dedup_remote_stores=False,
        exclusive="demote",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=2,
        staging_blocks=16 if staged else 0,
    )
    guard = sched._draft_prefix_guard
    sidecar = sched._draft_sidecar_dir
    assert guard is not None and sidecar is not None

    req1 = _make_request("r1", 16, finished=True)
    blocks1 = list(range(1, 17))
    _register_req(sched, req1, blocks1)
    # Target-only pages [0, first_swa=12) -> physical blocks 1..12 lack draft KV.
    guard.mark_draft_missing(blocks1[:12])
    if resident:
        for i in range(16):
            seed_host_entries(store, _mkey(i), device_block_size_factor=1)
    sched.build_connector_meta(_sched_output(finished={"r1"}))
    assert "r1" in sched._wb_blocks
    assert {1, 2}.issubset(guard.missing_block_ids)

    # Step A: fresh compute request r2 reallocates root block 1 via real
    # guarded_allocate_slots (NO Stage-3 re-mark).
    r2 = SimpleNamespace(request_id="r2", num_tokens=1024, kv_transfer_params=None)
    kv_mgr.next_reuse_block_ids = [1]
    kv_mgr.allocate_slots(r2, 1024)
    assert 1 not in guard.missing_block_ids
    assert 1 in guard.reallocated_missing

    sched._fresh_block_ids = {1}
    meta_a = sched.build_connector_meta(_sched_output())
    assert isinstance(meta_a, RaidenOffloadingConnectorMetadata)
    packed_urgent_a = {
        b for pairs in meta_a.draft_urgent_stores.values() for b, _ in pairs
    }
    packed_normal_a = {b for pairs in meta_a.draft_stores.values() for b, _ in pairs}
    assert 1 not in packed_urgent_a
    assert 1 not in packed_normal_a
    assert sidecar.store_skipped_missing_draft >= 1
    assert guard.reallocated_missing == set()
    assert 1 not in guard.missing_block_ids

    # Step B: Stage-3 request r3 reallocates root block 2 and re-marks block 2
    # as draft-missing in the SAME step before build_connector_meta.
    r3 = SimpleNamespace(request_id="r3", num_tokens=1024, kv_transfer_params=None)
    kv_mgr.next_reuse_block_ids = [2]
    kv_mgr.allocate_slots(r3, 1024)
    assert 2 not in guard.missing_block_ids
    assert 2 in guard.reallocated_missing
    guard.mark_draft_missing([2])
    assert 2 in guard.missing_block_ids

    sched._fresh_block_ids = {2}
    meta_b = sched.build_connector_meta(_sched_output())
    packed_urgent_b = {
        b for pairs in meta_b.draft_urgent_stores.values() for b, _ in pairs
    }
    packed_normal_b = {b for pairs in meta_b.draft_stores.values() for b, _ in pairs}
    assert 2 not in packed_urgent_b
    assert 2 not in packed_normal_b
    assert guard.reallocated_missing == set()
    # Stage-3 re-mark for r3 MUST survive clearing reallocated_missing!
    assert 2 in guard.missing_block_ids

    # Step C: r2 finishes with freshly computed valid draft KV in block 1;
    # later eviction MUST urgently pack block 1 into draft_urgent_stores!
    r2_done = _make_request("r2_done", 1, finished=True)
    r2_done.block_hashes = [_block_hash(99)]
    _register_req(sched, r2_done, [1])
    sched.build_connector_meta(_sched_output(finished={"r2_done"}))
    sched._fresh_block_ids = {1}
    meta_c = sched.build_connector_meta(_sched_output())
    packed_urgent_c = {
        b for pairs in meta_c.draft_urgent_stores.values() for b, _ in pairs
    }
    assert 1 in packed_urgent_c

    # Also cover guarded_allocate_slots' result.blocks fallback branch when
    # kv_cache_manager.get_blocks returns None.
    class _FallbackKVMgr:
        def get_blocks(self, _rid):
            return None

        def allocate_slots(self, *_a, **_kw):
            return SimpleNamespace(blocks=([SimpleNamespace(block_id=77)],))

        def get_computed_blocks(self, _r):
            return SimpleNamespace(blocks=([],)), 0, 0

        def get_computed_blocks_for_connector(self, _r):
            return SimpleNamespace(blocks=([],)), 0, 0, False

        def truncate_computed_blocks(self, blocks, _n):
            return blocks

    fallback_kv = _FallbackKVMgr()
    fallback_guard = attach_draft_swa_prefix_guard(
        fallback_kv, sliding_window=4096, logical_block_tokens=1024
    )
    fallback_guard.mark_draft_missing([77])
    fallback_kv.allocate_slots(r2, 1024)
    assert 77 not in fallback_guard.missing_block_ids
    assert 77 in fallback_guard.reallocated_missing


def test_excl_swa_multi_connector_sync_urgent_packs_and_agreement(monkeypatch):
    """TPUMultiConnector.start_load_kv must sync BOTH target staging and draft
    sidecar store_staging before sibling direct-to-HBM RDMA loads (including
    when ONLY draft_urgent_stores is non-empty), run urgent packs before
    early unpacks, and enforce draft_kv_swa_cap agreement."""
    events: list[str] = []
    synced_batches: list[list[torch.Tensor]] = []

    target_pool = torch.zeros((4, 8), dtype=torch.float32)
    draft_pool = torch.zeros((4, 8), dtype=torch.float32)
    target_staging = StagingBuffer(
        [target_pool],
        num_blocks=4,
        rows=4,
        device=torch.device("cpu"),
        programs=_make_cpu_jax_programs,
    )
    draft_sidecar = DraftSwaWorkerSidecar(
        [draft_pool],
        num_blocks=4,
        capacity=4,
        staging_rows=4,
        programs=_make_cpu_jax_programs,
    )

    offload = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    offload.connector_worker = SimpleNamespace(start_kv_transfers=lambda _m: None)
    offload._staging = target_staging
    offload._draft_sidecar = draft_sidecar
    offload._early_unpack = True
    offload._staging_ran_for = None
    offload._draft_loads_ran_for = None
    offload._draft_saved_batches = {}
    offload._pending_unpacks = []

    orig_target_pack = target_staging.pack
    orig_target_unpack = target_staging.unpack
    orig_draft_store = draft_sidecar.store_batch
    orig_draft_load = draft_sidecar.load_and_unpack

    def rec_target_pack(blocks, rows):
        events.append("target_urgent_pack")
        return orig_target_pack(blocks, rows)

    def rec_target_unpack(rows, blocks):
        events.append("target_early_unpack")
        return orig_target_unpack(rows, blocks)

    def rec_draft_store(batch_id, pairs, **kw):
        events.append("draft_urgent_store")
        return orig_draft_store(batch_id, pairs, **kw)

    def rec_draft_load(pairs):
        events.append("draft_early_unpack")
        return orig_draft_load(pairs)

    monkeypatch.setattr(target_staging, "pack", rec_target_pack)
    monkeypatch.setattr(target_staging, "unpack", rec_target_unpack)
    monkeypatch.setattr(draft_sidecar, "store_batch", rec_draft_store)
    monkeypatch.setattr(draft_sidecar, "load_and_unpack", rec_draft_load)
    monkeypatch.setattr(
        "vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes",
        lambda _ts: None,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.offload.raiden_connector._record_fence_event",
        lambda: object(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors",
        lambda tensors: (
            events.append("sync_urgent"),
            synced_batches.append(list(tensors)),
        ),
    )

    sibling = MagicMock()
    sibling._connector_metadata = TPUConnectorMetadata(
        reqs_to_load={"pd_req": SimpleNamespace()}
    )
    sibling.start_load_kv.side_effect = lambda *_a, **_kw: events.append("sibling_rdma")

    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [offload, sibling]
    assert isinstance(offload, UrgentPackSyncConnector)

    # Case A: BOTH target urgent pack and draft urgent store + early unpacks.
    offload._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        staging_urgent_packs={1: ([0], [0])},
        staging_unpacks={2: ([1], [1])},
        draft_urgent_stores={10: [(0, 0)]},
        draft_loads=[(0, 2)],
    )
    assert offload.has_urgent_packs() is True
    multi.start_load_kv(forward_context=None)
    assert events == [
        "target_urgent_pack",
        "draft_urgent_store",
        "target_early_unpack",
        "draft_early_unpack",
        "sync_urgent",
        "sibling_rdma",
    ]
    assert len(synced_batches) == 1
    assert len(synced_batches[0]) == 2
    assert synced_batches[0][0] is target_staging.tensor
    assert synced_batches[0][1] is draft_sidecar._store_stagings[0].tensor

    # Case B: ONLY draft_urgent_stores (target store skipped by demote rescue /
    # E3 remote dedup) -> ring rotated to buffer 1, so sync_urgent_packs MUST
    # sync the non-0 ring buffer tensor (_store_stagings[1].tensor)!
    events.clear()
    synced_batches.clear()
    offload._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        draft_urgent_stores={11: [(1, 1)]},
    )
    assert offload.has_urgent_packs() is True
    multi.start_load_kv(forward_context=None)
    assert events == ["draft_urgent_store", "sync_urgent", "sibling_rdma"]
    assert len(synced_batches) == 1
    assert len(synced_batches[0]) == 1
    assert synced_batches[0][0] is draft_sidecar._store_stagings[1].tensor

    # Case C: Multi-chunk urgent store (> staging_rows=4) packs across 2 ring
    # buffers (bufs 2 and 3) -> sync_urgent_packs syncs BOTH tensors!
    events.clear()
    synced_batches.clear()
    offload._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        draft_urgent_stores={12: [(0, 0), (1, 1), (2, 2), (3, 3), (0, 0)]},
    )
    multi.start_load_kv(forward_context=None)
    assert len(synced_batches) == 1
    assert len(synced_batches[0]) == 2
    assert synced_batches[0][0] is draft_sidecar._store_stagings[2].tensor
    assert synced_batches[0][1] is draft_sidecar._store_stagings[3].tensor

    # Agreement check passes when both children agree and rejects mixed config.
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "0")
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.tpu_connector._use_raiden_minimax_admission",
        lambda: True,
    )
    good_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "TPURaidenOffloadingConnector",
                        "kv_connector_extra_config": {"draft_kv_swa_cap": True},
                    },
                    {
                        "kv_connector": "TPURaidenConnector",
                        "kv_connector_extra_config": {"draft_kv_swa_cap": True},
                    },
                ]
            }
        )
    )
    _validate_draft_kv_swa_cap_agreement(good_cfg)
    bad_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "TPURaidenOffloadingConnector",
                        "kv_connector_extra_config": {"draft_kv_swa_cap": True},
                    },
                    {
                        "kv_connector": "TPURaidenConnector",
                        "kv_connector_extra_config": {"draft_kv_swa_cap": False},
                    },
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="draft_kv_swa_cap must agree"):
        _validate_draft_kv_swa_cap_agreement(bad_cfg)


# ---------------------------------------------------------------------------
# 3. E3-PD-Dedup x DSpark-SWA
# ---------------------------------------------------------------------------


def test_e3_swa_matching_prefill_decode_namespace_and_target_only_staging_row(
    monkeypatch,
):
    """Real TPURaidenStoreOffloadingSpec instances on Prefill and Decode with
    draft_kv_swa_cap=True, skip_draft_kv=False must derive the exact same
    target-only offload namespace (matching skip_draft_kv=True and differing
    from draft_kv_swa_cap=False, skip_draft_kv=False), and StagingBuffer over
    target-only pools uses target-only rows."""
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "0")
    kv_cache_config = _minimax_unified_kv_cache_config(
        num_blocks=64, block_size=128, sliding_window=4096
    )

    def _build_real_spec(extra_config: dict) -> TPURaidenStoreOffloadingSpec:
        offload_cfg = SimpleNamespace(
            extra_config=dict(extra_config),
            enable_kv_cache_events=False,
            groups=[SimpleNamespace(group_id=0, tokens_per_block=1024)],
            cache=SimpleNamespace(tokens_per_hash=1024, blocks_per_chunk=1),
            parallel=SimpleNamespace(
                tp_size=8,
                pp_size=1,
                pcp_size=1,
                dcp_size=8,
                world_size=8,
            ),
            worker_kv_bytes_per_block=45_000_000 // 8,
            engine_id="engine",
        )
        draft_hf_cfg = SimpleNamespace(
            num_hidden_layers=5,
            layer_types=["sliding_attention"] * 5,
            sliding_window=4096,
        )
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                model="MiniMax-M3",
                revision="main",
                quantization="fp8",
                is_hybrid=False,
            ),
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=draft_hf_cfg)
            ),
            parallel_config=SimpleNamespace(
                data_parallel_rank=0,
                data_parallel_rank_local=0,
                data_parallel_index=0,
                cp_kv_cache_interleave_size=128,
            ),
            kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        )
        with (
            patch.object(
                rs,
                "resolve_kernel_geometry",
                return_value=(
                    128,
                    {(128, 1, 576), (128, 1, 64)},
                    {torch.bfloat16, torch.float8_e4m3fn},
                    128,
                ),
            ),
            patch.object(rs, "resolve_block_major_contract", return_value=None),
            patch.object(rs, "all_ranks_kv_bytes_per_block", return_value=45_000_000),
            patch.object(
                rs, "all_ranks_draft_kv_bytes_per_block", return_value=5_000_000
            ),
            patch.object(rs, "check_host_pool_fits_cgroup", return_value=None),
        ):
            return TPURaidenStoreOffloadingSpec(offload_cfg, vllm_cfg, kv_cache_config)

    spec_prefill = _build_real_spec(
        {
            "cpu_bytes_to_use": 1 << 30,
            "staging_blocks": 32,
            "draft_kv_swa_cap": True,
            "skip_draft_kv": False,
            "draft_kv_swa_sidecar_blocks": 16,
            "allow_remote_reads": True,
            "dedup_remote_stores": True,
        }
    )
    spec_decode = _build_real_spec(
        {
            "cpu_bytes_to_use": 2 << 30,
            "staging_blocks": 32,
            "draft_kv_swa_cap": True,
            "skip_draft_kv": False,
            "draft_kv_swa_sidecar_blocks": 32,
            "allow_remote_reads": False,
            "dedup_remote_stores": False,
        }
    )
    spec_skip_draft = _build_real_spec(
        {
            "cpu_bytes_to_use": 1 << 30,
            "staging_blocks": 32,
            "draft_kv_swa_cap": False,
            "skip_draft_kv": True,
        }
    )
    spec_full_with_draft = _build_real_spec(
        {
            "cpu_bytes_to_use": 1 << 30,
            "staging_blocks": 32,
            "draft_kv_swa_cap": False,
            "skip_draft_kv": False,
        }
    )
    assert spec_prefill.draft_kv_swa_cap is True
    assert spec_prefill.skip_draft_kv is False
    assert spec_decode.draft_kv_swa_cap is True
    assert spec_decode.skip_draft_kv is False
    assert spec_prefill.key_namespace == spec_decode.key_namespace
    assert spec_prefill.key_namespace == spec_skip_draft.key_namespace
    assert spec_prefill.key_namespace != spec_full_with_draft.key_namespace

    # StagingBuffer built over target-only pools has exact target-only row size
    # used identically for both local load() and remote read_remote().
    target_arrays = [torch.zeros((4, 4096), dtype=torch.int8) for _ in range(3)]
    draft_arrays = [torch.zeros((4, 4096), dtype=torch.int8) for _ in range(2)]
    target_buf = StagingBuffer(
        target_arrays,
        num_blocks=4,
        rows=4,
        device=torch.device("cpu"),
        programs=_make_cpu_jax_programs,
    )
    full_buf = StagingBuffer(
        target_arrays + draft_arrays,
        num_blocks=4,
        rows=4,
        device=torch.device("cpu"),
        programs=_make_cpu_jax_programs,
    )
    assert target_buf.row_bytes < full_buf.row_bytes


def test_e3_swa_mixed_remote_branch_cap_prefix_guard_and_abandon_cleanup(monkeypatch):
    """When Prefill finds a mixed local + remote Decode-DRAM prefix under
    draft_kv_swa_cap=True:
    1. cap_host_hit_chunks caps at the first block >= first_swa missing from
       Prefill's local draft sidecar (never serves stale/uninitialized draft KV
       from a remote target-only block).
    2. ALL loaded target-only blocks < first_swa (both local AND remote!) are
       marked in DraftSwaPrefixGuard.
    3. On a sidecar eviction race in _prepare_draft_sidecar_load, abandon_load
       receives remote_slices -> releases ONLY local pins, clears
       _step_prepared_remote and _pending_remote_slices (zero livelock!)."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    sched, mgr, _, kv_mgr = _make_full_scheduler(
        store,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=0,
    )
    assert sched._draft_sidecar_dir is not None
    assert sched._draft_prefix_guard is not None

    # Local Prefill DRAM: chunks [0..6); Remote Decode DRAM: chunks [6..16).
    for i in range(6):
        seed_host_entries(store, _mkey(i), device_block_size_factor=1)
    for i in range(6, 16):
        seed_global_entries(store, _mkey(i), device_block_size_factor=1)
    # Prefill local draft sidecar holds ONLY [12, 13] (missing 14, 15!).
    reserved = sched._draft_sidecar_dir.reserve_store_batch(
        [(_mkey(12), 12), (_mkey(13), 13)]
    )
    assert reserved is not None
    sched._draft_sidecar_dir.commit_store_batch(reserved[0])

    # 16-block request (L=16384 -> first_swa=12).
    req = _make_request("p_mixed", 16)
    _register_req(sched, req, [], num_locally_computed_tokens=0)

    # (1) Prefetched lookup hits 15 chunks in target DRAM (local+remote),
    #     capped to 14 chunks because remote chunk 14 lacks local draft KV!
    matched, is_async = sched.get_num_new_matched_tokens(req, 0)
    assert matched == 14 * 1024
    assert is_async is True

    # (2) update_state_after_alloc pins [0..6) local + claims [6..14) remote,
    #     pins draft [12, 13], and marks ALL [0..12) (local + remote!) missing!
    alloc_blocks = [
        SimpleNamespace(block_id=100 + i, block_hash=None, ref_cnt=1, is_null=False)
        for i in range(14)
    ]
    sched.update_state_after_alloc(req, KVCacheBlocks((alloc_blocks,)), 14 * 1024)
    assert sched._draft_prefix_guard.missing_block_ids == set(range(100, 112))
    # Shorter 8K sibling hitting HBM [100..108) must be truncated at first_swa(8192)=4!
    safe = sched._draft_prefix_guard.safe_local_prefix_tokens(
        alloc_blocks[:8], num_tokens=8192, matched_tokens=8192
    )
    assert safe == 4 * 1024

    # Finish job cleanly via on_schedule_end & take_load_pairs before testing (3).
    job_id = next(iter(sched._current_batch_load_jobs))
    load_spec = sched._current_batch_load_jobs[job_id].src_spec
    assert isinstance(load_spec, RaidenLoadStoreSpec)
    mgr.abandon_load(load_spec.keys, remote_slices=load_spec.remote_slices)
    sched._draft_sidecar_dir.take_load_pairs(job_id)
    sched._current_batch_load_jobs.clear()
    sched._chunks_being_loaded.clear()
    mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))

    # (3) Sidecar eviction race between lookup and update_state_after_alloc:
    req2 = _make_request("p_race", 16)
    _register_req(sched, req2, [], num_locally_computed_tokens=0)
    matched2, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert matched2 == 14 * 1024

    # Evict draft key 13 BEFORE alloc! Also spy on abandon_load to prove
    # per-job remote_slices is forwarded explicitly (not relying on the legacy
    # single-step _pending_remote_slices fallback).
    slot13 = sched._draft_sidecar_dir._ready_slots.pop(_mkey(13))
    sched._draft_sidecar_dir._free_slots.append(slot13)

    abandon_kwargs: list[dict] = []
    pending_before_abandon: list[set[bytes]] = []
    orig_abandon = mgr.abandon_load

    def spy_abandon(keys, **kwargs):
        abandon_kwargs.append(dict(kwargs))
        # Capture _pending_remote_slices without mutating it so orig_abandon
        # must actually pop the abandoned remote sub-hashes itself.
        pending_before_abandon.append(set(mgr._pending_remote_slices))
        return orig_abandon(keys, **kwargs)

    monkeypatch.setattr(mgr, "abandon_load", spy_abandon)

    store.calls.clear()
    alloc_blocks2 = [
        SimpleNamespace(block_id=200 + i, block_hash=None, ref_cnt=1, is_null=False)
        for i in range(14)
    ]
    sched.update_state_after_alloc(req2, KVCacheBlocks((alloc_blocks2,)), 14 * 1024)
    job_id2 = next(iter(sched._current_batch_load_jobs))
    race_spec = sched._current_batch_load_jobs[job_id2].src_spec
    assert isinstance(race_spec, RaidenLoadStoreSpec)
    assert race_spec.pinned is False
    assert race_spec.remote_slices is None
    assert len(abandon_kwargs) == 1
    assert set(abandon_kwargs[0].get("remote_slices") or ()) == {
        _mkey(i) for i in range(6, 14)
    }
    expected_remote_subs = {sub_hashes(_mkey(i), 1)[0] for i in range(6, 14)}
    assert expected_remote_subs.issubset(pending_before_abandon[0])

    # Local pins [0..6) released; remote [6..14) NEVER passed to store.release()!
    released = {h for c in store.calls_named("release") for h in c.args[0]}
    assert released == {sub_hashes(_mkey(i), 1)[0] for i in range(6)}
    # Remote reservations & _pending_remote_slices cleared by orig_abandon ->
    # zero livelock for another request in SAME step!
    assert mgr._step_prepared_remote == set()
    for i in range(6, 14):
        assert sub_hashes(_mkey(i), 1)[0] not in mgr._pending_remote_slices
        assert mgr.lookup(_mkey(i), _ctx("p_next")) == LookupResult.HIT

    # Also verify per-job remote_slices prevents false store.release() even when
    # _pending_remote_slices is already empty (e.g., staged part abandoned in a
    # later step after on_schedule_end cleared _pending_remote_slices).
    store.calls.clear()
    orig_abandon(
        [_mkey(6)],
        remote_slices={_mkey(6): {sub_hashes(_mkey(6), 1)[0]: object()}},
    )
    assert store.calls_named("release") == []


def test_e3_swa_prefill_dedup_remote_stores_still_populates_local_draft_sidecar(
    monkeypatch,
):
    """When Prefill skips target DRAM stores via dedup_remote_stores=True
    (because Decode already holds target KV), Prefill must STILL store the
    <=5 tail draft blocks into its local draft sidecar so follow-up turns
    hit the full remote target prefix without branch-cap recomputation."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    sched, mgr, _, _ = _make_full_scheduler(
        store,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=1,
        write_back=None,
    )
    assert sched._draft_sidecar_dir is not None

    # Decode peer DRAM already holds all 16 target chunks [0..15].
    for i in range(16):
        seed_global_entries(store, _mkey(i), device_block_size_factor=1)

    # Prefill finishes request r_dedup (write-through): target prepare_store
    # skips all 16 chunks via dedup_remote_stores -> 0 target store jobs!
    req = _make_request("r_dedup", 16, finished=True)
    blocks = list(range(1, 17))
    _register_req(sched, req, blocks)
    meta = sched.build_connector_meta(_sched_output(finished={"r_dedup"}))
    assert store.calls_named("save") == []
    assert mgr._stats["store_keys_remote_skipped"] == 16
    assert meta.fence_job_ids == set()

    # CRITICAL: Prefill's draft_stores STILL captured root [0] + tail [12..15]!
    assert len(meta.draft_stores) == 1
    batch_id, pairs = next(iter(meta.draft_stores.items()))
    assert {b for b, _ in pairs} == {1, 13, 14, 15, 16}
    assert sched.has_pending_push_work() is True

    # Worker acks draft sidecar store -> commits root + tail into _ready_slots.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches={batch_id: 1}
            )
        )
    )
    assert sched.has_pending_push_work() is False

    # Follow-up turn on Prefill gets FULL 16-block remote hit (zero branch-cap)!
    req_next = _make_request("r_followup", 16)
    _register_req(sched, req_next, [], num_locally_computed_tokens=0)
    matched, is_async = sched.get_num_new_matched_tokens(req_next, 0)
    assert matched == 16 * 1024
    assert is_async is True
    assert sched._draft_sidecar_dir.branch_caps == 0


def test_e3_swa_dedup_candidate_skips_reallocated_listed_and_unlisted_fresh_blocks(
    monkeypatch,
):
    """When all target chunks of a non-urgent finished request are E3-deduped
    (no target store job for jobs_to_flush to name), _collect_draft_store_candidate
    must still skip blocks reallocated in the same step:
    (a) listed allocations in _current_batch_allocated_block_ids; and
    (b) unlisted fresh pops captured in _step_fresh_block_ids even when
        _flush_real_reuse is False (after _update_req_states clears
        _fresh_block_ids)."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")

    def _r_dedup_packed_blocks(
        sched: TPURaidenOffloadingScheduler,
        meta: RaidenOffloadingConnectorMetadata,
        other_key: OffloadKey | None = None,
    ) -> set[int]:
        assert sched._draft_sidecar_dir is not None
        out: set[int] = set()
        for batch_id, pairs in meta.draft_stores.items():
            entries = sched._draft_sidecar_dir._inflight_stores.get(batch_id, ())
            for (blk, _slot), (key, _entry_slot) in zip(pairs, entries, strict=True):
                if other_key is None or key != other_key:
                    out.add(blk)
        return out

    # (a) Listed reallocation via _current_batch_allocated_block_ids.
    store_a = FakeKVCacheStore()
    sched_a, _, _, _ = _make_full_scheduler(
        store_a,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=1,
        write_back=None,
    )
    assert sched_a._fresh_block_ids is None
    for i in range(16):
        seed_global_entries(store_a, _mkey(i), device_block_size_factor=1)
    req_dedup_a = _make_request("r_dedup", 16, finished=True)
    _register_req(sched_a, req_dedup_a, list(range(1, 17)))
    other_hash = b"other_0000"
    r_new = _make_request("r_new", 1)
    r_new.block_hashes = [other_hash]
    _register_req(sched_a, r_new, [])

    meta_a = sched_a.build_connector_meta(
        _sched_output(
            new_reqs=["r_new"],
            finished={"r_dedup"},
            new_blocks={"r_new": [16]},
        )
    )
    assert store_a.calls_named("save") == []
    # r_dedup and r_new coalesce into a single draft_stores batch!
    assert len(meta_a.draft_stores) == 1
    packed_a = _r_dedup_packed_blocks(
        sched_a, meta_a, other_key=make_offload_key(other_hash, 0)
    )
    assert packed_a == {1, 13, 14, 15}
    assert 16 not in packed_a

    # (b) Unlisted fresh pop via _step_fresh_block_ids with _flush_real_reuse=False.
    store_b = FakeKVCacheStore()
    sched_b, _, _, _ = _make_full_scheduler(
        store_b,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=1,
        write_back=None,
    )
    assert sched_b._flush_real_reuse is False
    for i in range(16):
        seed_global_entries(store_b, _mkey(i), device_block_size_factor=1)
    req_dedup_b = _make_request("r_dedup_unlisted", 16, finished=True)
    _register_req(sched_b, req_dedup_b, list(range(1, 17)))
    # Unlisted fresh pop (e.g. WAITING_FOR_REMOTE_KVS target absent from
    # scheduler_output): _current_batch_allocated_block_ids stays empty and
    # _update_req_states clears _fresh_block_ids before _build_store_jobs runs.
    sched_b._fresh_block_ids = {16}
    meta_b = sched_b.build_connector_meta(_sched_output(finished={"r_dedup_unlisted"}))
    assert store_b.calls_named("save") == []
    packed_b = _r_dedup_packed_blocks(sched_b, meta_b)
    assert packed_b == {1, 13, 14, 15}
    assert 16 not in packed_b
    # build_connector_meta's finally must clear _step_fresh_block_ids.
    assert sched_b._step_fresh_block_ids == set()
    assert sched_b._fresh_block_ids == set()


def test_e3_swa_flushed_non_urgent_req_skips_candidate_draft_stores(monkeypatch):
    """When a non-urgent finished request's target store job is in
    meta.jobs_to_flush (one of its blocks was reallocated this step),
    flushed_non_urgent_reqs must also suppress its remaining candidate tail
    blocks so the cancelled target job does not emit orphan draft_stores."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    sched, _, _, _ = _make_full_scheduler(
        store,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=1,
        write_back=None,
    )
    assert sched._draft_sidecar_dir is not None

    # All 16 target chunks are cold -> upstream creates a target store job for
    # r_flushed covering blocks 1..16. Reallocating block 1 to r_other makes
    # upstream add r_flushed's target store job to meta.jobs_to_flush, while
    # _collect_draft_store_candidate still captured un-reallocated tail 13..16.
    req_flushed = _make_request("r_flushed", 16, finished=True)
    _register_req(sched, req_flushed, list(range(1, 17)))
    other_hash = b"other_0001"
    r_other = _make_request("r_other", 1)
    r_other.block_hashes = [other_hash]
    _register_req(sched, r_other, [])

    meta = sched.build_connector_meta(
        _sched_output(
            new_reqs=["r_other"],
            finished={"r_flushed"},
            new_blocks={"r_other": [1]},
        )
    )
    other_key = make_offload_key(other_hash, 0)
    flushed_draft_keys = {
        k
        for entries in sched._draft_sidecar_dir._inflight_stores.values()
        for k, _ in entries
        if k != other_key
    }
    assert flushed_draft_keys == set()
    flushed_draft_blocks = {
        blk
        for batch_id, pairs in meta.draft_stores.items()
        if any(
            k != other_key
            for k, _ in sched._draft_sidecar_dir._inflight_stores.get(batch_id, ())
        )
        for blk, _ in pairs
    }
    assert flushed_draft_blocks == set()


def test_swa_write_through_new_owner_packs_draft_on_reallocated_missing_block(
    monkeypatch,
):
    """P1-1 regression: reallocated_missing must block only urgent stores of
    the old holder (packed before forward), NOT non-urgent stores of the new
    owner (packed in get_transfer_results after forward computes fresh draft
    KV into the reallocated block)."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    sched, _, _, kv_mgr = _make_full_scheduler(
        store,
        allow_remote_reads=False,
        dedup_remote_stores=False,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=2,
        write_back=None,
    )
    guard = sched._draft_prefix_guard
    assert guard is not None
    # Block 7 previously held target-only KV from a finished/freed request.
    guard.mark_draft_missing([7])

    # New request r2 receives block 7 via guarded allocate_slots and prefills
    # root chunk 0 in this step (write-through non-urgent store).
    r2 = _make_request("r2", 1, num_computed_tokens=0)
    r2.block_hashes = [b"fresh_0000"]
    _register_req(sched, r2, [])
    kv_mgr.next_reuse_block_ids = [7]
    kv_mgr.allocate_slots(
        SimpleNamespace(request_id="r2", num_tokens=1024, kv_transfer_params=None),
        1024,
    )
    assert 7 not in guard.missing_block_ids
    assert 7 in guard.reallocated_missing

    meta = sched.build_connector_meta(
        _sched_output(
            new_reqs=["r2"],
            num_scheduled_tokens={"r2": 1024},
            new_blocks={"r2": [7]},
        )
    )
    packed = {b for pairs in meta.draft_stores.values() for b, _ in pairs}
    assert 7 in packed
    assert meta.draft_urgent_stores == {}
    assert guard.reallocated_missing == set()


# ---------------------------------------------------------------------------
# 4. Full Triple Stack (E3 + Excl-Demote + DSpark-SWA) & Opt-In Subsets
# ---------------------------------------------------------------------------


def test_triple_stack_end_to_end_prefill_lifecycle(monkeypatch):
    """Full triple stack (E3 + Excl-Demote + DSpark-SWA + staging):
    - Turn 1 victim eviction: batched remote dedup skips Decode-resident [0..10),
      urgently stores cold [10..15] to target staging AND urgently stores tail
      [12..15] to draft sidecar.
    - Turn 2 mixed reload: loads [0..10) remote + [10..15] local + [12..15]
      sidecar, marks [0..12) in DraftSwaPrefixGuard, and on schedule demotes
      ONLY local [10..15] (zero remote hashes demoted).
    - Turn 2 eviction after sidecar eviction: target [0..10) dedup-skipped,
      target [10..15] 0-DMA MRU rescued, yet tail [12..15] STILL urgently
      re-stored to draft sidecar."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _DemotableFakeStore(cap=64)
    sched, mgr, _, _ = _make_full_scheduler(
        store,
        allow_remote_reads=True,
        dedup_remote_stores=True,
        exclusive="demote",
        draft_swa_cap=True,
        sidecar_capacity=16,
        root_blocks=0,
        staging_blocks=16,
    )
    assert sched._staged is not None
    assert sched._draft_sidecar_dir is not None
    assert sched._draft_prefix_guard is not None

    # Decode peer DRAM holds [0..10); chunks [10..15] are cold.
    for i in range(10):
        seed_global_entries(store, _mkey(i), device_block_size_factor=1)

    # Turn 1 finishes on Prefill -> registered in victim write-back.
    t1 = _make_request("t1", 16, finished=True)
    t1_blocks = list(range(1, 17))
    _register_req(sched, t1, t1_blocks)
    sched.build_connector_meta(_sched_output(finished={"t1"}))

    # Evict all 16 blocks as unlisted fresh pops!
    sched._fresh_block_ids = set(t1_blocks)
    meta_evict1 = sched.build_connector_meta(_sched_output())
    # Target staging urgently packs ONLY cold blocks [11..16] (chunks 10..15);
    # remote [0..10) skipped via dedup_remote_stores!
    urgent_target_blocks = [
        b for blks, _ in meta_evict1.staging_urgent_packs.values() for b in blks
    ]
    assert sorted(urgent_target_blocks) == [11, 12, 13, 14, 15, 16]
    assert mgr._stats["store_keys_remote_skipped"] == 10
    # Draft sidecar urgently packs tail blocks [13..16] (chunks 12..15)!
    assert len(meta_evict1.draft_urgent_stores) == 1
    draft_b1, draft_p1 = next(iter(meta_evict1.draft_urgent_stores.items()))
    assert {b for b, _ in draft_p1} == {13, 14, 15, 16}

    # Ack draft sidecar + seed local DRAM with [10..15] (simulating save finish).
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches={draft_b1: 1},
                fenced_jobs=dict.fromkeys(meta_evict1.fence_job_ids, 1),
            )
        )
    )
    for i in range(10, 16):
        sub = sub_hashes(_mkey(i), 1)[0]
        store.complete_save([sub], success=True)
    sched.build_connector_meta(_sched_output())

    # Turn 2 arrives with identical 16-block prompt -> full 16-block hit!
    t2 = _make_request("t2", 16)
    _register_req(sched, t2, [], num_locally_computed_tokens=0)
    matched, is_async = sched.get_num_new_matched_tokens(t2, 0)
    assert matched == 16 * 1024 and is_async is True

    t2_alloc = [
        SimpleNamespace(block_id=30 + i, block_hash=None, ref_cnt=1, is_null=False)
        for i in range(16)
    ]
    sched.update_state_after_alloc(t2, KVCacheBlocks((t2_alloc,)), 16 * 1024)
    # Prefix guard marks ALL 12 target-only blocks (local + remote) [30..42)!
    assert sched._draft_prefix_guard.missing_block_ids == set(range(30, 42))

    # Launch staged loads & complete both local [10..16) and remote [0..10)!
    sched.build_connector_meta(_sched_output())
    for _ in range(4):
        store.complete_load(
            [sub_hashes(_mkey(i), 1)[0] for i in range(10, 16)], success=True
        )
        store.complete_remote_read(
            [sub_hashes(_mkey(i), 1)[0] for i in range(10)], success=True
        )
        m = sched.build_connector_meta(_sched_output())
        if m.staging_unpacks:
            sched.update_connector_output(
                KVConnectorOutput(
                    kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                        unpacked_jobs=dict.fromkeys(m.staging_unpacks, 1)
                    )
                )
            )
        if m.finished_load_jobs:
            # Draft loads for tail [12, 13, 14, 15] attached on load finish!
            assert {dst for _, dst in m.draft_loads} == {42, 43, 44, 45}
            break

    # Schedule t2 -> deferred demote fires ONLY for local [10..15], NEVER [0..10)!
    sched.build_connector_meta(_sched_output(new_reqs=["t2"]))
    expected_local_demote = [sub_hashes(_mkey(i), 1)[0] for i in range(10, 16)]
    demoted_flat = [h for call in store.demote_calls for h in call]
    assert demoted_flat == expected_local_demote

    # Evict draft sidecar entries [12..15], finish t2 with block 45 appended,
    # then evict tail blocks [42..45] (where 12..14 are local-demoted and 15
    # is already local): 0 target DMA, YET draft sidecar urgently rescues [42..45]!
    for i in range(12, 16):
        slot = sched._draft_sidecar_dir._ready_slots.pop(_mkey(i))
        sched._draft_sidecar_dir._free_slots.append(slot)
    t2_done = _make_request("t2_done", 16, finished=True)
    t2_blocks = list(range(30, 46))
    _register_req(sched, t2_done, t2_blocks)
    sched.build_connector_meta(_sched_output(finished={"t2_done"}))
    sched._fresh_block_ids = {42, 43, 44, 45}
    meta_evict2 = sched.build_connector_meta(_sched_output())
    assert meta_evict2.staging_urgent_packs == {}
    assert len(meta_evict2.draft_urgent_stores) == 1
    _, pairs_evict2 = next(iter(meta_evict2.draft_urgent_stores.items()))
    assert {b for b, _ in pairs_evict2} == {42, 43, 44, 45}


def test_opt_in_feature_subsets_and_compile_cache_env_ignored(monkeypatch):
    """All 3 features stay independently opt-in with zero compile-cache drift."""
    assert "TPU_RAIDEN_WB_EXCLUSIVE" in _TPU_COMPILE_ENV_IGNORED
    assert "TPU_RAIDEN_DRAFT_KV_SWA_CAP" in _TPU_COMPILE_ENV_IGNORED

    # Default off: none of the 3 features auto-enable another.
    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "0")
    base_wb = WriteBackPolicy.from_extra_config(
        {"store_policy": {"mode": "write_back", "granularity": "block"}}
    )
    assert base_wb is not None
    assert base_wb.victim is False
    assert base_wb.exclusive_restore == "off"
    assert parse_draft_kv_swa_cap({}) is False

    # Independent env toggles: Excl-only, SWA-only, and Excl+SWA.
    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "demote")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "0")
    excl_wb = WriteBackPolicy.from_extra_config(
        {"store_policy": {"mode": "write_back", "granularity": "block"}}
    )
    assert excl_wb is not None and excl_wb.victim is True
    assert excl_wb.exclusive_restore == "demote"
    assert parse_draft_kv_swa_cap({}) is False

    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "off")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "1")
    swa_only_wb = WriteBackPolicy.from_extra_config(
        {"store_policy": {"mode": "write_back", "granularity": "block"}}
    )
    assert swa_only_wb is not None and swa_only_wb.victim is False
    assert swa_only_wb.exclusive_restore == "off"
    assert parse_draft_kv_swa_cap({}) is True


# ---------------------------------------------------------------------------
# 5. Split-Range P/D (store_chunk_index_range) x Excl-LoadDemote x DSpark-SWA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exclusive", ["load_demote", "demote"])
def test_split_range_prefill_populates_draft_sidecar_for_short_and_straddling_reqs(
    monkeypatch, exclusive
):
    """Prefill with store_chunk_index_range=[48, None), allow_remote_reads=True,
    draft_kv_swa_cap=1, and exclusive write-back (load_demote / demote):
    1. A <48-chunk request writes 0 target KV to Prefill DRAM
       (store_keys_range_skipped == 20), yet populates Prefill's draft sidecar
       with root + tail blocks so a follow-up read_remote from Decode DRAM gets
       a 100% hit with branch_caps == 0.
    2. A <48-chunk follow-up request with next_stored_chunk_idx == 20 (all
       chunks already cached/hit) still replenishes evicted tail draft entries.
    3. A straddling 50-chunk request (first_swa=46) holds only [48, 49] in
       target write-back while saving out-of-range root [0, 1] + tail [46, 47]
       to the draft sidecar on finish; later evicting [48, 49] saves [48, 49]
       to both Prefill target DRAM and draft sidecar -> 100% hit on Turn 2."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=128)
    sched, mgr, _, _ = _make_full_scheduler(
        store,
        num_blocks=128,
        allow_remote_reads=True,
        dedup_remote_stores=False,
        exclusive=exclusive,
        draft_swa_cap=True,
        sidecar_capacity=32,
        root_blocks=2,
        store_chunk_range=(48, None),
    )
    sidecar = sched._draft_sidecar_dir
    assert sidecar is not None

    # (1) 20-chunk (< 48) cold request finishes on Prefill.
    r_short = _make_request("r_short", 20, finished=True)
    _register_req(sched, r_short, list(range(1, 21)))
    meta_short = sched.build_connector_meta(_sched_output(finished={"r_short"}))
    assert store.calls_named("save") == []
    assert meta_short.fence_job_ids == set()
    assert "r_short" not in sched._wb_blocks
    assert mgr._l3_stats["store_keys_range_skipped"] == 20
    assert sched._step_out_of_range_draft_reqs == set()
    assert sched._step_draft_candidates is None

    assert len(meta_short.draft_stores) == 1
    batch_short, pairs_short = next(iter(meta_short.draft_stores.items()))
    assert {b for b, _ in pairs_short} == {1, 2, 17, 18, 19, 20}
    assert sched.has_pending_push_work() is True

    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches={batch_short: 1}
            )
        )
    )
    assert sched.has_pending_push_work() is False

    # Decode DRAM holds [0..19]; Turn 2 on Prefill reloads 100% via read_remote
    # with zero branch_caps!
    for i in range(20):
        seed_global_entries(store, _mkey(i), device_block_size_factor=1)
    r_short_t2 = _make_request("r_short_t2", 20)
    _register_req(sched, r_short_t2, [], num_locally_computed_tokens=0)
    matched, is_async = sched.get_num_new_matched_tokens(r_short_t2, 0)
    assert matched == 20 * 1024
    assert is_async is True
    assert sidecar.branch_caps == 0

    # (2) Evict tail [16..19] from sidecar; a finished <48 request with
    # next_stored_chunk_idx == 20 (upstream _build_store_jobs offers nothing)
    # still replenishes tail draft entries via _collect_out_of_range_draft_candidates.
    for i in range(16, 20):
        slot = sidecar._ready_slots.pop(_mkey(i))
        sidecar._free_slots.append(slot)
    r_hit = _make_request("r_hit", 20, finished=True)
    _register_req(sched, r_hit, list(range(21, 41)), next_stored_chunk_idx=20)
    meta_hit = sched.build_connector_meta(_sched_output(finished={"r_hit"}))
    assert store.calls_named("save") == []
    assert len(meta_hit.draft_stores) == 1
    batch_hit, pairs_hit = next(iter(meta_hit.draft_stores.items()))
    assert {b for b, _ in pairs_hit} == {37, 38, 39, 40}
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches={batch_hit: 1}
            )
        )
    )

    # (3) 50-chunk straddling request (first_swa=46: out-of-range root [0, 1] +
    # tail [46, 47], in-range tail [48, 49]).
    def _skey(idx: int) -> OffloadKey:
        return make_offload_key(b"strad_%04d" % idx, 0)

    r_strad = _make_request("r_strad", 50, finished=True)
    r_strad.block_hashes = [b"strad_%04d" % i for i in range(50)]
    strad_blocks = list(range(51, 101))  # chunk i -> block 51 + i
    _register_req(sched, r_strad, strad_blocks)
    skipped_before = mgr._l3_stats["store_keys_range_skipped"]
    meta_strad = sched.build_connector_meta(_sched_output(finished={"r_strad"}))
    assert mgr._l3_stats["store_keys_range_skipped"] == skipped_before + 48
    # Out-of-range blocks 51..98 are NEVER held in _wb_blocks or saved to DRAM!
    assert sched._wb_blocks.get("r_strad", set()).issubset({99, 100})
    saved_subs = {h for c in store.calls_named("save") for h in c.args[0]}
    for i in range(48):
        assert sub_hashes(_skey(i), 1)[0] not in saved_subs

    # Out-of-range root [0, 1] (51, 52) + tail [46, 47] (97, 98) packed now!
    packed_strad = {b for pairs in meta_strad.draft_stores.values() for b, _ in pairs}
    assert {51, 52, 97, 98}.issubset(packed_strad)
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                draft_saved_batches=dict.fromkeys(meta_strad.draft_stores, 1),
                fenced_jobs=dict.fromkeys(meta_strad.fence_job_ids, 1),
            )
        )
    )
    if exclusive == "demote":
        # Victim mode: [48, 49] (blocks 99, 100) still held until eviction.
        assert sched._wb_blocks["r_strad"] == {99, 100}
        sched._fresh_block_ids = {99, 100}
        meta_evict = sched.build_connector_meta(_sched_output())
        packed_evict = {
            b for pairs in meta_evict.draft_urgent_stores.values() for b, _ in pairs
        }
        assert packed_evict == {99, 100}
        sched.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                    draft_saved_batches=dict.fromkeys(
                        meta_evict.draft_urgent_stores, 1
                    ),
                )
            )
        )
        # Only [48, 49] stored in Prefill local DRAM!
        saved_after = {h for c in store.calls_named("save") for h in c.args[0]}
        assert saved_after == {sub_hashes(_skey(48), 1)[0], sub_hashes(_skey(49), 1)[0]}
    else:
        # load_demote window_blocks=1024 already offered [48, 49] on finish;
        # flush fenced target store so [48, 49] land in Prefill local DRAM.
        sched.build_connector_meta(_sched_output())

    # Decode DRAM holds [0..47], Prefill DRAM holds [48, 49], Prefill sidecar
    # holds [46, 47, 48, 49] -> full 50-chunk hit with branch_caps == 0!
    for i in range(48):
        seed_global_entries(store, _skey(i), device_block_size_factor=1)
    r_strad_t2 = _make_request("r_strad_t2", 50)
    r_strad_t2.block_hashes = [b"strad_%04d" % i for i in range(50)]
    _register_req(sched, r_strad_t2, [], num_locally_computed_tokens=0)
    matched_strad, is_async_strad = sched.get_num_new_matched_tokens(r_strad_t2, 0)
    assert matched_strad == 50 * 1024
    assert is_async_strad is True
    assert sidecar.branch_caps == 0


def test_split_range_prefill_oor_draft_respects_missing_reallocated_and_aborted(
    monkeypatch,
):
    """Out-of-range draft capture on Prefill must enforce every safety guard:
    1. Skips blocks in guard.missing_block_ids (with exact single counting).
    2. Skips blocks reallocated this step via _current_batch_allocated_block_ids
       or unlisted _step_fresh_block_ids (never reads post-forward overwritten
       HBM).
    3. For FINISHED_ABORTED requests, never packs uncomputed blocks beyond
       num_computed_tokens."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=64)
    sched, _, _, _ = _make_full_scheduler(
        store,
        num_blocks=64,
        allow_remote_reads=True,
        dedup_remote_stores=False,
        exclusive="load_demote",
        draft_swa_cap=True,
        sidecar_capacity=32,
        root_blocks=2,
        store_chunk_range=(48, None),
    )
    guard = sched._draft_prefix_guard
    sidecar = sched._draft_sidecar_dir
    assert guard is not None and sidecar is not None
    assert sched._flush_real_reuse is False

    # (1)+(2) 20-chunk finished request r_safe (blocks 1..20):
    # - block 1 (root chunk 0): target-only -> in guard.missing_block_ids
    # - block 20 (tail chunk 19): listed reallocation to r_new
    # - block 19 (tail chunk 18): unlisted fresh pop in _fresh_block_ids
    r_safe = _make_request("r_safe", 20, finished=True)
    _register_req(sched, r_safe, list(range(1, 21)))
    guard.mark_draft_missing([1])

    other_hash = b"other_split"
    r_new = _make_request("r_new", 1)
    r_new.block_hashes = [other_hash]
    _register_req(sched, r_new, [])
    sched._fresh_block_ids = {19}

    meta = sched.build_connector_meta(
        _sched_output(
            new_reqs=["r_new"],
            finished={"r_safe"},
            new_blocks={"r_new": [20]},
        )
    )
    other_key = make_offload_key(other_hash, 0)
    safe_batches = {
        bid
        for bid, entries in sidecar._inflight_stores.items()
        if any(k != other_key for k, _ in entries)
    }
    packed_safe = {
        blk
        for bid, pairs in meta.draft_stores.items()
        if bid in safe_batches
        for blk, _ in pairs
    }
    assert packed_safe == {2, 17, 18}
    assert 1 not in packed_safe
    assert 19 not in packed_safe
    assert 20 not in packed_safe
    # Exact 1 skip proves no duplicate candidate emission for r_safe!
    assert sidecar.store_skipped_missing_draft == 1

    # (3) FINISHED_ABORTED after 2 chunks (num_computed_tokens = 2048 < 20480):
    # only computed root blocks {31, 32} packed; uncomputed tail {47..50} skipped.
    r_abort = _make_request("r_abort", 20, finished=True, num_computed_tokens=2 * 1024)
    r_abort.status = RequestStatus.FINISHED_ABORTED
    r_abort.block_hashes = [b"abort_%04d" % i for i in range(20)]
    _register_req(sched, r_abort, list(range(31, 51)))
    meta_abort = sched.build_connector_meta(_sched_output(finished={"r_abort"}))
    packed_abort = {
        blk for pairs in meta_abort.draft_stores.values() for blk, _ in pairs
    }
    assert packed_abort == {31, 32}


@pytest.mark.parametrize("mode", ["write_through", "load_demote", "load_demote_passed"])
def test_split_range_decode_no_remote_reads_never_wastes_sidecar_on_oor_chunks(
    monkeypatch, mode
):
    """Decode with store_chunk_index_range=[0, 48) and allow_remote_reads=False
    never loads >=48 chunks from DRAM, so it must NEVER spend draft sidecar
    slots on >=48 out-of-range tail chunks in write-through or write-back."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=128)
    if mode == "write_through":
        exclusive = "off"
        wb = None
    elif mode == "load_demote":
        exclusive = "load_demote"
        wb = None
    else:
        exclusive = "off"
        wb = WriteBackPolicy(
            granularity="block",
            window_blocks=1024,
            late_store=True,
            hold_all_chunks=False,
        )
    sched, mgr, _, _ = _make_full_scheduler(
        store,
        num_blocks=128,
        allow_remote_reads=False,
        dedup_remote_stores=False,
        exclusive=exclusive,
        draft_swa_cap=True,
        sidecar_capacity=32,
        root_blocks=2,
        write_back=wb,
        store_chunk_range=(0, 48),
    )
    sidecar = sched._draft_sidecar_dir
    assert sidecar is not None

    # 60-chunk request: root [0, 1] in-range (<48), SWA tail [56..59] out-of-range!
    if mode == "write_through":
        # Check running write-through step first (num_scheduled_tokens).
        d_run = _make_request("d_run", 60, finished=False)
        _register_req(sched, d_run, list(range(1, 61)))
        meta_run = sched.build_connector_meta(
            _sched_output(num_scheduled_tokens={"d_run": 60 * 1024})
        )
        packed_run = {
            blk for pairs in meta_run.draft_stores.values() for blk, _ in pairs
        }
        assert packed_run == {1, 2}
        assert packed_run.isdisjoint({57, 58, 59, 60})
        assert mgr._l3_stats["store_keys_range_skipped"] == 12
    elif mode == "load_demote":
        d_ld = _make_request("d_ld", 60, finished=True)
        _register_req(sched, d_ld, list(range(1, 61)))
        meta_ld = sched.build_connector_meta(_sched_output(finished={"d_ld"}))
        assert sched._wb_blocks.get("d_ld", set()).issubset(set(range(1, 49)))
        assert mgr._l3_stats["store_keys_range_skipped"] == 12
        packed_ld = {
            blk
            for d in (meta_ld.draft_stores, meta_ld.draft_urgent_stores)
            for pairs in d.values()
            for blk, _ in pairs
        }
        assert packed_ld.issubset({1, 2})
        assert packed_ld.isdisjoint({57, 58, 59, 60})
    else:
        # next_stored_chunk_idx=48 with hold_all_chunks=False -> _wb_register
        # returns False (passed) and upstream offers only [48..59] to limited().
        d_pass = _make_request("d_pass", 60, finished=True)
        _register_req(sched, d_pass, list(range(1, 61)), next_stored_chunk_idx=48)
        meta_pass = sched.build_connector_meta(_sched_output(finished={"d_pass"}))
        assert store.calls_named("save") == []
        assert mgr._l3_stats["store_keys_range_skipped"] == 12
        assert meta_pass.draft_stores == {}
        assert meta_pass.draft_urgent_stores == {}
        assert sidecar._inflight_stores == {}


@pytest.mark.parametrize("remote_reads", [True, False])
def test_split_range_request_wb_flush_never_reoffers_stale_oor_draft(
    monkeypatch, remote_reads
):
    """Request-granularity write-back flush (step M > finish step N) must NEVER
    re-offer out-of-range chunks whose blocks were not held in _wb_owners and
    may have been reallocated in step N+1, while still packing in-range tail
    blocks."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "")
    policy = WriteBackPolicy.from_extra_config(
        {"store_policy": {"mode": "write_back", "window_blocks": 1}}
    )
    assert policy is not None and not policy.per_block
    store = _AutoSaveDemotableStore(cap=128)
    sched, _, _, _ = _make_full_scheduler(
        store,
        num_blocks=128,
        allow_remote_reads=remote_reads,
        dedup_remote_stores=False,
        exclusive="off",
        draft_swa_cap=True,
        sidecar_capacity=32,
        root_blocks=2,
        write_back=policy,
        store_chunk_range=(48, None),
    )
    sidecar = sched._draft_sidecar_dir
    assert sidecar is not None

    # Step N: 50-chunk request R finishes; write-back holds only [48, 49]
    # (blocks 49, 50). Out-of-range root [0, 1] + tail [46, 47] are captured
    # once at finish time when remote_reads=True.
    req = _make_request("R", 50, finished=True)
    _register_req(sched, req, list(range(1, 51)))
    monkeypatch.setattr(sched, "_wb_near_eviction", lambda: [])
    meta_n = sched.build_connector_meta(_sched_output(finished={"R"}))
    assert "R" in sched._wb_blocks and sched._wb_blocks["R"] == {49, 50}
    for batch_id in meta_n.draft_stores:
        sidecar.commit_store_batch(batch_id)
    if sidecar.has_ready(_mkey(0)):
        slot = sidecar._ready_slots.pop(_mkey(0))
        sidecar._free_slots.append(slot)

    # Step N+1: block 1 (R's unheld out-of-range root chunk 0) is reallocated
    # to r7, overwriting its HBM KV.
    r7 = _make_request("r7", 1, num_computed_tokens=0)
    r7.block_hashes = [b"r7_0000"]
    _register_req(sched, r7, [])
    sched.build_connector_meta(
        _sched_output(
            new_reqs=["r7"],
            num_scheduled_tokens={"r7": 1024},
            new_blocks={"r7": [1]},
        )
    )
    assert "R" in sched._wb_blocks

    # Step M: R flushes -> block 1 MUST NOT be packed under R's key 0, while
    # in-range tail blocks 49, 50 ARE packed cleanly!
    monkeypatch.setattr(sched, "_wb_near_eviction", lambda: ["R"])
    meta_m = sched.build_connector_meta(_sched_output())
    packed_by_key: dict[OffloadKey, int] = {}
    for bid, pairs in meta_m.draft_stores.items():
        for (blk, _), (key, _) in zip(
            pairs, sidecar._inflight_stores[bid], strict=True
        ):
            packed_by_key[key] = blk
    assert _mkey(0) not in packed_by_key
    assert packed_by_key.get(_mkey(48)) == 49
    assert packed_by_key.get(_mkey(49)) == 50


def test_draft_store_per_step_coalescing_dedup_and_urgent_precedence(monkeypatch):
    """Per-step coalescing merges multiple urgent requests into at most ONE
    draft_urgent_stores batch and multiple normal requests into at most ONE
    draft_stores batch, deduplicating shared keys (with urgent taking
    precedence) while preserving per-request urgent_missing vs missing guards."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _AutoSaveDemotableStore(cap=128)
    sched, _, _, kv_mgr = _make_full_scheduler(
        store,
        num_blocks=128,
        allow_remote_reads=False,
        dedup_remote_stores=False,
        exclusive="demote",
        draft_swa_cap=True,
        sidecar_capacity=64,
        root_blocks=2,
    )
    guard = sched._draft_prefix_guard
    sidecar = sched._draft_sidecar_dir
    assert guard is not None and sidecar is not None

    # Register two victim holders u1, u2 (each 1 chunk, sharing key k_shared
    # on u1 and distinct key k_u2 on u2, plus u2 has block 3 reallocated-missing).
    k_shared_h = b"shared_0000"
    k_u2_h = b"u2_only_000"
    k_n1_h = b"n1_only_000"
    k_n2_h = b"n2_only_000"
    k_u2_bad_h = b"u2_bad_0000"

    u1 = _make_request("u1", 1, finished=True)
    u1.block_hashes = [k_shared_h]
    _register_req(sched, u1, [1])

    u2 = _make_request("u2", 2, finished=True)
    u2.block_hashes = [k_u2_h, k_u2_bad_h]
    _register_req(sched, u2, [2, 3])
    guard.mark_draft_missing([3])

    sched.build_connector_meta(_sched_output(finished={"u1", "u2"}))

    # Reallocate block 3 to a fresh compute request r_fresh (moving 3 from
    # missing_block_ids into reallocated_missing): u2 (urgent) must skip 3,
    # while r_fresh (non-urgent) packs its freshly computed block 3!
    r_fresh = _make_request("r_fresh", 1, num_computed_tokens=0)
    r_fresh.block_hashes = [b"fresh_0000"]
    kv_mgr.next_reuse_block_ids = [3]
    kv_mgr.allocate_slots(r_fresh, 1024)
    assert 3 not in guard.missing_block_ids and 3 in guard.reallocated_missing

    # Also register 3 normal non-urgent finished requests on write-through-style
    # pass? Easier: make u1, u2 urgent via _fresh_block_ids={1, 2, 3}, and add
    # 2 normal window-flushed requests sharing k_shared_h and k_n1_h!
    n1 = _make_request("n1", 2, finished=True)
    n1.block_hashes = [k_shared_h, k_n1_h]
    _register_req(sched, n1, [10, 11])
    n2 = _make_request("n2", 2, finished=True)
    n2.block_hashes = [k_n1_h, k_n2_h]
    _register_req(sched, n2, [12, 13])
    # Put n1, n2 in _wb_blocks and inject them into _wb_window_blocks so they
    # store non-urgently in the exact same step u1, u2 store urgently!
    sched.build_connector_meta(_sched_output(finished={"n1", "n2"}))
    # Restore reallocated_missing for block 3 since the registration step cleared it.
    guard.reallocated_missing.add(3)

    monkeypatch.setattr(
        sched,
        "_wb_window_blocks",
        lambda: ({"n1": {10, 11}, "n2": {12, 13}}, {}),
    )
    sched._fresh_block_ids = {1, 2, 3}
    meta = sched.build_connector_meta(_sched_output())

    # Coalesced: AT MOST 1 urgent batch and AT MOST 1 normal batch!
    assert len(meta.draft_urgent_stores) == 1
    assert len(meta.draft_stores) == 1

    urg_bid = next(iter(meta.draft_urgent_stores))
    norm_bid = next(iter(meta.draft_stores))
    urg_keys = [k for k, _ in sidecar._inflight_stores[urg_bid]]
    norm_keys = [k for k, _ in sidecar._inflight_stores[norm_bid]]
    # Urgent batch holds k_shared + k_u2 (and skipped reallocated_missing k_u2_bad!).
    assert set(urg_keys) == {
        make_offload_key(k_shared_h, 0),
        make_offload_key(k_u2_h, 0),
    }
    assert len(urg_keys) == 2
    assert make_offload_key(k_u2_bad_h, 0) not in urg_keys
    # Normal batch deduplicated k_n1 across n1 & n2 AND skipped k_shared already
    # reserved by urgent batch!
    assert norm_keys == [make_offload_key(k_n1_h, 0), make_offload_key(k_n2_h, 0)]
    assert set(sched._draft_store_acks) == {urg_bid, norm_bid}
