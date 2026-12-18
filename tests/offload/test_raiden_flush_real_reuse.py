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
"""Raiden `flush_real_reuse`: the real scheduler and block pool run request
`a` over two steps (one store job per block), `a` finishes, and request `b`
reuses its blocks; only blocks `b` writes flush `a`'s stores."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.block_pool import BlockPool

from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _make_scheduler_args,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.offload.raiden_store import HostStoreTuning

BLOCK = 16
A_TOKENS = list(range(2 * BLOCK + 1))


def _request(req_id, tokens):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, 2)
    return Request(
        req_id,
        tokens,
        params,
        None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _scheduler(flush_real_reuse):
    """The connector scheduler over a real pool of three usable blocks."""
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    store = FakeKVCacheStore()
    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(store), block_size=BLOCK
    )
    spec.extra_config = {"flush_real_reuse": flush_real_reuse}
    s = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=BLOCK)
    s.bind_gpu_block_pool(pool)
    return s, pool, store


def _step(s, new=(), cached=(), tokens=None):
    """One `build_connector_meta`: `new` holds (request, blocks, local hit
    tokens), `cached` running request ids; `tokens` scheduled per request."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

    out = SchedulerOutput.make_empty()
    for req, blocks, hit in new:
        s.on_new_request(req)
        s.get_num_new_matched_tokens(req, hit)
        req.num_computed_tokens = hit
        s.update_state_after_alloc(req, KVCacheBlocks(blocks=(list(blocks),)), 0)
        out.scheduled_new_reqs.append(
            SimpleNamespace(
                req_id=req.request_id, block_ids=([b.block_id for b in blocks],)
            )
        )
    out.scheduled_cached_reqs = CachedRequestData.make_empty()
    out.scheduled_cached_reqs.req_ids = list(cached)
    out.scheduled_cached_reqs.new_block_ids = [None] * len(cached)
    out.num_scheduled_tokens = dict(tokens or {})
    s.build_connector_meta(out)


def _finished_a(s, pool, store, launched):
    """`a` computes block 1 in one step and block 2 in the next (store jobs
    j1, j2), commits both to the prefix cache and finishes; vLLM frees its
    blocks tail first. Returns the jobs and their keys."""
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingWorkerMetadata,
    )

    a = _request("a", A_TOKENS)
    blocks = pool.get_new_blocks(3)
    assert [b.block_id for b in blocks] == [1, 2, 3]
    _step(s, new=[(a, blocks, 0)], tokens={"a": BLOCK})
    a.num_computed_tokens = BLOCK
    _step(s, cached=["a"], tokens={"a": BLOCK + 1})
    a.num_computed_tokens = 2 * BLOCK + 1
    jobs = {s._fence_pending[j].device_block_ids[0]: j for j in s._fence_pending}
    assert sorted(jobs) == [1, 2]
    keys = {j: s._fence_pending[j].keys for j in jobs.values()}
    if launched:
        meta = RaidenOffloadingWorkerMetadata(
            fenced_jobs=dict.fromkeys(jobs.values(), s.config.num_workers)
        )
        s.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=meta))
        assert not s._fence_pending
    pool.cache_full_blocks(a, blocks, 0, 2, BLOCK, 0)
    a.status = RequestStatus.FINISHED_STOPPED
    s.request_finished(a)
    # The base registers the finished request's pending jobs on its blocks.
    assert s._block_id_to_pending_jobs == {1: {jobs[1]}, 2: {jobs[2]}}
    pool.free_blocks(reversed(blocks))
    return jobs, keys


def _b_reuses_a(s, pool, tokens, num_new):
    """`b` starts with `a`'s block 1, a local hit (`touch`); `get_new_blocks`
    hands out its other blocks from `a`'s freed ones, and `cache_blocks`
    hashes the new full blocks in the same step."""
    b = _request("b", tokens)
    hit = pool.blocks[1]
    pool.touch([hit])
    blocks = [hit, *pool.get_new_blocks(num_new)]
    pool.cache_full_blocks(b, blocks, 1, len(tokens) // BLOCK, BLOCK, 0)
    _step(s, new=[(b, blocks, BLOCK)], tokens={"b": len(tokens) - BLOCK})
    return [blk.block_id for blk in blocks]


# `b` shares only `a`'s first block; block 2 is handed out again.
_B_TOKENS = A_TOKENS[:BLOCK] + list(range(1000, 1000 + BLOCK + 1))


def test_key_default_off():
    assert HostStoreTuning.from_extra_config({}).flush_real_reuse is False


@pytest.mark.parametrize("flush_real_reuse", [False, True])
def test_parked_stores_flush_only_on_written_blocks(flush_real_reuse):
    s, pool, store = _scheduler(flush_real_reuse)
    jobs, keys = _finished_a(s, pool, store, launched=False)
    assert _b_reuses_a(s, pool, _B_TOKENS, 2) == [1, 3, 2]
    # Block 2 is handed out again: its parked store is cancelled. Block 1 is
    # a prefix hit: with the key its parked store stays.
    assert jobs[2] not in s._fence_pending
    assert (jobs[1] in s._fence_pending) is flush_real_reuse


@pytest.mark.parametrize("flush_real_reuse", [False, True])
def test_launched_stores_drain_only_on_written_blocks(flush_real_reuse):
    s, pool, store = _scheduler(flush_real_reuse)
    jobs, keys = _finished_a(s, pool, store, launched=True)
    manager = s._raiden_manager
    assert manager.is_job_launched(jobs[1]) and manager.is_job_launched(jobs[2])
    drained_jobs = {jobs[2]} if flush_real_reuse else {jobs[1], jobs[2]}
    for job_id in drained_jobs:
        (key,) = keys[job_id]
        store.complete_save(sub_hashes(key))
    with patch.object(manager, "drain_jobs", wraps=manager.drain_jobs) as drain:
        assert _b_reuses_a(s, pool, _B_TOKENS, 2) == [1, 3, 2]
    drain.assert_called_once_with(drained_jobs)
    assert manager.is_job_launched(jobs[1]) is flush_real_reuse
    assert not manager.is_job_launched(jobs[2])


def test_recomputed_block_with_its_old_hash_still_flushes():
    # `b` is exactly `a`'s two full blocks: the local hit stops one token
    # short, so block 2's tokens are recomputed into a block that
    # `get_new_blocks` hands out (block 2 itself, once block 3 went to
    # another request) and that `cache_blocks` gives its old hash again. The
    # forward writes it, so its store goes.
    s, pool, store = _scheduler(flush_real_reuse=True)
    jobs, keys = _finished_a(s, pool, store, launched=False)
    old_hash = pool.blocks[2].block_hash
    assert [blk.block_id for blk in pool.get_new_blocks(1)] == [3]
    assert _b_reuses_a(s, pool, A_TOKENS[: 2 * BLOCK], 1) == [1, 2]
    assert pool.blocks[2].block_hash == old_hash
    assert jobs[2] not in s._fence_pending
    assert jobs[1] in s._fence_pending
