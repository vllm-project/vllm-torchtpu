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
"""Raiden `flush_real_reuse` connector key: stores are flushed only for blocks
the pool hands out fresh."""

from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.block_pool import BlockPool

from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group
from vllm_torchtpu.offload.raiden_store import HostStoreTuning


def _scheduler_with_pool(flush_real_reuse=True, num_blocks=16):
    s = _bare_scheduler([_group(0)])
    s._write_back = None
    s._host_store = HostStoreTuning(flush_real_reuse=flush_real_reuse)
    s._fence_pending = {}
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    return s, pool


def test_fresh_watch_records_only_popped_blocks():
    s, pool = _scheduler_with_pool()
    blocks = pool.get_new_blocks(3)
    assert s._fresh_block_ids == {b.block_id for b in blocks}
    # Off: the pool is left alone.
    s2, pool2 = _scheduler_with_pool(flush_real_reuse=False)
    pool2.get_new_blocks(2)
    assert s2._fresh_block_ids is None


def _run_update(s, listed: set[int], pending: dict[int, set[int]]):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s._block_id_to_pending_jobs = pending

    def base_update(self, scheduler_output):
        # The base lists every block of every scheduled request (prefix hits
        # included) as allocated.
        self._current_batch_allocated_block_ids = set(listed)

    with patch.object(OffloadingConnectorScheduler, "_update_req_states", base_update):
        s._update_req_states(SimpleNamespace())


def test_prefix_hit_blocks_do_not_flush_parked_store():
    s, pool = _scheduler_with_pool()
    fresh = {b.block_id for b in pool.get_new_blocks(2)}
    hit = {b for b in range(1, 16) if b not in fresh}
    hit_block = min(hit)
    fresh_block = min(fresh)
    from vllm_torchtpu.offload.raiden_connector import _ParkedStore

    # Job 10 stores the chain the new request hits; job 11 a block reused fresh.
    s._fence_pending = {
        10: _ParkedStore(keys=[b"k0", b"k1"], device_block_ids=[hit_block, 0]),
        11: _ParkedStore(keys=[b"k2"], device_block_ids=[fresh_block]),
    }
    s._raiden_manager.is_job_launched.return_value = False
    _run_update(s, {hit_block} | fresh, {hit_block: {10}, fresh_block: {11}})
    assert s._current_batch_allocated_block_ids == fresh
    # The fresh set starts over for the next step.
    assert s._fresh_block_ids == set()


def test_fresh_block_not_listed_by_scheduler_output_still_flushes():
    s, pool = _scheduler_with_pool()
    fresh = {b.block_id for b in pool.get_new_blocks(1)}
    _run_update(s, set(), {})
    assert s._current_batch_allocated_block_ids == fresh


def test_off_keeps_base_allocated_set():
    s, _ = _scheduler_with_pool(flush_real_reuse=False)
    _run_update(s, {1, 2, 3}, {})
    assert s._current_batch_allocated_block_ids == {1, 2, 3}


def test_flush_check_end_to_end_on_base_build_connector_meta():
    """The base's own re-allocation check sees only fresh blocks."""
    s, pool = _scheduler_with_pool()
    fresh = {b.block_id for b in pool.get_new_blocks(1)}
    (fresh_block,) = fresh
    s._current_batch_jobs_to_flush = set()
    _run_update(s, {1, 2, fresh_block}, {1: {10}, fresh_block: {11}})
    s._current_batch_jobs_to_flush.update(
        jid
        for bid in s._current_batch_allocated_block_ids
        if bid in s._block_id_to_pending_jobs
        for jid in s._block_id_to_pending_jobs[bid]
    )
    assert s._current_batch_jobs_to_flush == {11}


def test_key_default_off():
    assert HostStoreTuning.from_extra_config({}).flush_real_reuse is False
    assert HostStoreTuning.from_extra_config(
        {"flush_real_reuse": True}
    ).flush_real_reuse
