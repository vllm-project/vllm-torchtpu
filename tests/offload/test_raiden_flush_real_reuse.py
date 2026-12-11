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
"""Raiden `flush_real_reuse` connector key: pending stores are flushed only
for blocks the pool hands out again, not for prefix hits. The pool's own
methods tell them apart: `get_new_blocks` resets a block's hash, `touch`
keeps it."""

from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool

from vllm_torchtpu.offload.raiden_store import HostStoreTuning

BLOCK = 16


def _scheduler(flush_real_reuse=True):
    """The connector scheduler on the real base over a real block pool of
    three usable blocks (free queue 1, 2, 3)."""
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_scheduler_args,
        make_manager,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(FakeKVCacheStore()), block_size=BLOCK
    )
    spec.extra_config = {"flush_real_reuse": True} if flush_real_reuse else {}
    s = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=BLOCK)
    s.bind_gpu_block_pool(pool)
    return s, pool


def _schedule(s, req_id, blocks, num_tokens):
    """One step that schedules new request `req_id` on `blocks`."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput

    from tests.offload.test_raiden_store_offload import _make_hashed_request

    req = _make_hashed_request(req_id, num_tokens, BLOCK)
    s.on_new_request(req)
    s.get_num_new_matched_tokens(req, 0)
    s.update_state_after_alloc(req, KVCacheBlocks(blocks=(list(blocks),)), 0)
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        SimpleNamespace(req_id=req_id, block_ids=([b.block_id for b in blocks],))
    ]
    out.num_scheduled_tokens = {req_id: num_tokens}
    s.build_connector_meta(out)
    return req


def _finish(s, pool, committed=True):
    """Request `a` computes two full blocks the pool hands out (1, 2), the
    prefix cache commits them (as `cache_blocks` does), and it finishes; the
    scheduler then frees them (free queue 3, 1, 2)."""
    from vllm.v1.request import RequestStatus

    blocks = pool.get_new_blocks(2)
    if committed:
        for block in blocks:
            block.block_hash = f"h{block.block_id}".encode()
    req = _schedule(s, "a", blocks, 2 * BLOCK + 1)
    req.num_computed_tokens = 2 * BLOCK + 1
    req.status = RequestStatus.FINISHED_STOPPED
    s.request_finished(req)
    pool.free_blocks(blocks)
    return [block.block_id for block in blocks]


def _step_with_parked_stores(s, pool, realloc_id, hit_id):
    """Parked stores of `a`'s two blocks (job 10 on the prefix-hit block,
    job 11 on the reallocated one); then a new request `b` gets `hit_id` as
    a prefix hit (`touch`) and `realloc_id` from `get_new_blocks`."""
    from vllm_torchtpu.offload.raiden_connector import _ParkedStore

    pool.get_new_blocks(1)  # block 3, out of the way
    (realloc,) = pool.get_new_blocks(1)
    assert realloc.block_id == realloc_id and realloc.block_hash is None
    hit = pool.blocks[hit_id]
    pool.touch([hit])
    s._fence_pending[10] = _ParkedStore(keys=[b"k0"], device_block_ids=[hit_id])
    s._fence_pending[11] = _ParkedStore(keys=[b"k1"], device_block_ids=[realloc_id])
    s._block_id_to_pending_jobs = {hit_id: {10}, realloc_id: {11}}
    s._raiden_manager.is_job_launched = lambda job_id: False
    _schedule(s, "b", [hit, realloc], 2 * BLOCK + 1)


def test_key_default_off():
    assert HostStoreTuning.from_extra_config({}).flush_real_reuse is False
    assert HostStoreTuning.from_extra_config(
        {"flush_real_reuse": True}
    ).flush_real_reuse


def test_prefix_hit_does_not_flush_the_parked_store():
    s, pool = _scheduler()
    realloc_id, hit_id = _finish(s, pool)
    assert s._finished_block_hashes == {realloc_id: b"h1", hit_id: b"h2"}
    _step_with_parked_stores(s, pool, realloc_id, hit_id)
    assert 10 in s._fence_pending
    assert 11 not in s._fence_pending
    # The reallocated block forgot its record; the prefix hit kept it.
    assert s._finished_block_hashes == {hit_id: b"h2"}


def test_off_flushes_on_every_listed_block():
    s, pool = _scheduler(flush_real_reuse=False)
    realloc_id, hit_id = _finish(s, pool)
    assert s._finished_block_hashes is None
    _step_with_parked_stores(s, pool, realloc_id, hit_id)
    assert 10 not in s._fence_pending
    assert 11 not in s._fence_pending


def test_block_finished_without_hash_counts_as_reused():
    # A block the prefix cache never committed cannot be a prefix hit.
    s, pool = _scheduler()
    ids = _finish(s, pool, committed=False)
    assert s._finished_block_hashes == dict.fromkeys(ids)
    assert s._really_reused(set(ids)) == set(ids)


def test_new_hash_set_in_the_same_step_counts_as_reused():
    # cache_blocks may hash the reallocated block for its new request before
    # the connector looks: a different hash is still a reallocation.
    s, pool = _scheduler()
    realloc_id, hit_id = _finish(s, pool)
    pool.blocks[realloc_id].reset_hash()
    pool.blocks[realloc_id].block_hash = b"other"
    assert s._really_reused({realloc_id, hit_id, 3}) == {realloc_id, 3}
    assert s._finished_block_hashes == {hit_id: b"h2"}

