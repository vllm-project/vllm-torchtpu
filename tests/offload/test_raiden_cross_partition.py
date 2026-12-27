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
"""Cross-partition REMOTE hits (`kv_offload_cross_partition`) on top of
partitioned offload: an owner that misses in its own store reads another
partition's copy with read_remote, at its own owner-local ids. With a
drafter the copy's rows carry the gathered draft page too
(`test_raiden_gathered_draft` checks those bytes on every rank). CPU only, on
the fake Raiden store with a fake registry shared by the partition stores."""

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.v1.kv_offload.base import LookupResult

from tests.offload import test_raiden_partitioned as tp
from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    FakeRaidenBlockId,
    _ctx,
    _key,
    make_global_manager,
    make_manager,
    seed_host_entries,
    sub_hashes,
)
from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool
from vllm_torchtpu.offload.partitioned_manager import (
    PartitionedRaidenManager,
    cross_partition_enabled,
)

P = tp.P
BPR = tp.BPR
REG = {"global_registry_address": "10.0.0.1:48600", "store_server_ip": "10.0.0.1"}
ON = {"kv_offload_cross_partition": True}


class PollOnlyStore(FakeKVCacheStore):
    """A store whose read_remote completions arrive on the load poll only
    (the intra-host probe saw ~30% of them there)."""

    def complete_remote_read(self, block_hashes, success=True):
        for h in block_hashes:
            self._remote_reading.remove(h)
            (self._load_done if success else self._load_failed).append(h)


def _setup_cross(factor=1, store_cls=FakeKVCacheStore, registry=True):
    reg = {}
    stores = [store_cls() for _ in range(P)]
    make = make_global_manager if registry else make_manager
    managers = []
    for t in stores:
        if registry:
            t.global_entries = reg
        m = make(t, device_block_size_factor=factor, num_blocks=16, world_size=1)
        # TPURaidenStoreOffloadingSpec sets this on cross-partition stores.
        m._poll_loads_with_remote = registry
        managers.append(m)
    pm = PartitionedRaidenManager(managers, BPR)
    pool = PartitionedBlockPool(P * BPR, True, 16, partitions=P)
    pm.bind_pool(pool)
    return stores, pm, pool


def _publish(store, key, factor=1, ns=b"", host_base=100):
    """`store` saved `key`: its entries are on its host and in the registry
    of its kind, naming it as the peer."""
    for i, h in enumerate(sub_hashes(key, factor, ns)):
        store.global_entries[h] = FakeRaidenBlockId(
            raiden_id=store.raiden_id, host_block_id=host_base + i, status=FakeBlockStatus.REMOTE
        )
    for h in sub_hashes(key, factor, ns):
        store.entries[h] = tp.base._Entry(status=FakeBlockStatus.HOST)


def _subs(keys, ns=b"", factor=1):
    return [h for k in keys for h in sub_hashes(k, factor, ns)]


# -- knob ------------------------------------------------------------------------------


def test_knob_off_by_default_needs_partitioned_and_excludes_tier_assign():
    part = {"kv_rank_partitions": P, "kv_offload_partitioned": True}
    assert not cross_partition_enabled(SimpleNamespace(additional_config=part))
    assert cross_partition_enabled(SimpleNamespace(additional_config={**part, **ON}))
    with pytest.raises(ValueError, match="kv_offload_partitioned"):
        cross_partition_enabled(SimpleNamespace(additional_config={"kv_rank_partitions": P, **ON}))
    with pytest.raises(ValueError, match="exclusive"):
        cross_partition_enabled(
            SimpleNamespace(additional_config={**part, **ON, "kv_offload_tier_assign": True})
        )


def test_spec_knob_off_and_registry_still_needs_the_knob():
    off = tp._partitioned_spec(draft=True)
    assert not off.cross_partition
    _, calls, _ = tp._manager_calls_and_worker(off, tp_rank=0)
    assert len(calls) == P
    for c in calls:
        assert "global_registry_address" not in c
        assert c["kv_pool_group"] == ""
        assert c["key_namespace"] == off.key_namespace
    with pytest.raises(ValueError, match="kv_offload_cross_partition"):
        tp._partitioned_spec(draft=True, extra=REG)
    with pytest.raises(ValueError, match="needs global_registry_address"):
        tp._partitioned_spec(draft=True, additional=ON)


@pytest.mark.parametrize("draft", [False, True])
def test_spec_puts_every_store_in_one_registry_group(draft):
    off = tp._partitioned_spec(draft=draft)
    spec = tp._partitioned_spec(draft=draft, extra={**REG, "kv_pool_group": "dt"}, additional=ON)
    assert spec.cross_partition
    manager, calls, worker = tp._manager_calls_and_worker(spec, tp_rank=1)
    assert len(calls) == P
    # Same stores, ports and job names as without the knob.
    _, off_calls, off_worker = tp._manager_calls_and_worker(off, tp_rank=1)
    for key in ("raiden_controller_port", "raiden_job_name", "world_size"):
        assert [c[key] for c in calls] == [c[key] for c in off_calls]
    # Workers unchanged: same node and rank (they dial store_server_ip).
    for key in ("node_id", "rank", "host_blocks_to_allocate"):
        assert worker[key] == off_worker[key]
    assert worker["controller_address"] == "10.0.0.1:27801"
    assert {c["global_registry_address"] for c in calls} == {REG["global_registry_address"]}
    assert {c["store_server_ip"] for c in calls} == {REG["store_server_ip"]}
    assert {c["kv_pool_group"] for c in calls} == {"dt"}
    assert {c["key_namespace"] for c in calls} == {off.key_namespace}
    # Without kv_pool_group: one group per engine (job name).
    plain = tp._partitioned_spec(draft=draft, extra=REG, additional=ON)
    assert plain.cross_partition_pool_group() == "vllm-offload-engine-xpart"


# -- manager: a remote hit at owner-local ids --------------------------------------------


def test_remote_hit_reads_the_peer_store_into_the_new_owner():
    t, pm, pool = _setup_cross()
    keys = [_key(1), _key(2)]
    for k in keys:
        _publish(t[0], k)
    tp._own(pool, "r", 1)
    pm.on_new_request(_ctx("r"))
    assert [pm.lookup(k, _ctx("r")) for k in keys] == [LookupResult.HIT] * 2
    spec = pm.prepare_load(keys, _ctx("r"))
    assert spec.pinned and spec.remote_keys == 2
    pm.submit_load_job(5, keys, [BPR + 3, BPR + 4], "r", pinned=True)
    (tr,) = t[1].calls_named("read_remote")
    assert tr.args[0] == _subs(keys)
    assert tr.args[2] == [3, 4]  # owner 1's local ids
    assert {s.raiden_id for s in tr.args[1]} == {t[0].raiden_id}
    assert t[1].calls_named("load") == []
    assert all(s.calls_named("read_remote") == [] for s in t if s is not t[1])
    assert pm.poll_finished_jobs() == []
    t[1].complete_remote_read(_subs(keys))
    (done,) = pm.poll_finished_jobs()
    assert (done.job_id, done.req_id, done.success) == (5, "r", True)
    # A peer read pins nothing.
    assert all(s.pinned_hashes() == {} for s in t)


def test_completion_arrives_via_the_load_poll_only():
    t, pm, pool = _setup_cross(store_cls=PollOnlyStore)
    keys = [_key(7)]
    _publish(t[3], keys[0])
    tp._own(pool, "q", 0)
    pm.on_new_request(_ctx("q"))
    assert pm.lookup(keys[0], _ctx("q")) == LookupResult.HIT
    spec = pm.prepare_load(keys, _ctx("q"))
    pm.submit_load_job(9, keys, [6], "q", pinned=spec.pinned)
    t[0].complete_remote_read(_subs(keys))
    # Nothing reported on the remote-read poll; the job still finishes.
    assert t[0].poll_remote_read_status()[0] == []
    (done,) = pm.poll_finished_jobs()
    assert (done.job_id, done.success) == (9, True)
    assert not pm.has_pending_work()
    # A failure reported on the load poll fails the job the same way.
    tp._own(pool, "q2", 0)
    pm.on_new_request(_ctx("q2"))
    assert pm.lookup(keys[0], _ctx("q2")) == LookupResult.HIT
    pm.prepare_load(keys, _ctx("q2"))
    pm.submit_load_job(10, keys, [5], "q2")
    t[0].complete_remote_read(_subs(keys), success=False)
    (done,) = pm.poll_finished_jobs()
    assert (done.job_id, done.success, done.failed_device_block_ids) == (10, False, [5])


def test_remote_read_failure_fails_the_job_and_recomputes():
    """One key carries the target and the draft (gathered rows): a failed
    read fails the whole load, so no partial (target-only) load exists."""
    t, pm, pool = _setup_cross()
    keys = [_key(1), _key(2)]
    for k in keys:
        _publish(t[2], k)
    tp._own(pool, "r", 1)
    pm.on_new_request(_ctx("r"))
    assert [pm.lookup(k, _ctx("r")) for k in keys] == [LookupResult.HIT] * 2
    assert pm.prepare_load(keys, _ctx("r")).pinned
    pm.submit_load_job(3, keys, [BPR + 1, BPR + 2], "r")
    t[1].complete_remote_read(_subs(keys)[1:])
    t[1].complete_remote_read(_subs(keys)[:1], success=False)
    (done,) = pm.poll_finished_jobs()
    assert not done.success and 1 in done.failed_device_block_ids


def _scheduler(pm, block):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.kv_offload.base import OffloadingKVEventsConfig

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    attn = FullAttentionSpec(block_size=block, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    kv_cache_config = KVCacheConfig(
        num_blocks=P * BPR, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["attn"], attn)]
    )
    spec = SimpleNamespace(
        config=SimpleNamespace(groups=[SimpleNamespace(group_id=0, tokens_per_block=block)]),
        blocks_per_chunk=1,
        tokens_per_block=[block],
        tokens_per_hash=block,
        offload_prompt_only=False,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda: pm,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None, enable_prefix_caching=True),
        speculative_config=None,
        parallel_config=SimpleNamespace(world_size=P, decode_context_parallel_size=1),
    )
    return TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)


def _request(name, prompt, block, base_token=0):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, 2)
    return Request(
        name, [base_token + i for i in range(prompt)], params, None,
        block_hasher=get_request_block_hasher(block, sha256),
    )


def test_lookup_order_own_store_then_remote_then_p():
    """Owner 2 holds chunks 1-2 in its own store; partition 0 holds 1-4; P
    holds the whole prompt. The load takes 1-2 from the own store (load),
    3-4 from partition 0 (read_remote), and P is asked for the rest only.
    The partition line splits the tokens by source."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_offload.base import make_offload_key

    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import TPUMultiConnector

    block = 16
    prompt = 6 * block + 1
    local = block
    t, pm, pool = _setup_cross(factor=4)
    sched = _scheduler(pm, block)
    sched._block_pool = pool
    req = _request("req", prompt, block)
    sched.on_new_request(req)
    tp._own(pool, "req", 2)
    pm.on_new_request(_ctx("req"))

    def key(chunk):
        return make_offload_key(req.block_hashes[chunk], 0)

    for chunk in (1, 2):
        seed_host_entries(t[2], key(chunk))
    for chunk in (1, 2, 3, 4):
        _publish(t[0], key(chunk), factor=4)

    class FakePD:
        def __init__(self):
            self.asked, self.allocated = [], []

        def get_num_new_matched_tokens(self, request, num_computed):
            self.asked.append(num_computed)
            return prompt - 1 - num_computed, True

        def update_state_after_alloc(self, request, blocks, n):
            self.allocated.append(n)

    pd = FakePD()
    offload = SimpleNamespace(
        get_num_new_matched_tokens=sched.get_num_new_matched_tokens,
        update_state_after_alloc=sched.update_state_after_alloc,
    )
    mc = SimpleNamespace(
        _composed_pair=(0, 1),
        _connectors=[offload, pd],
        _composed_loads={},
        _composed_hit_sources={},
        _requests_to_connector={},
        _composed_logical_block_tokens=block,
        _extra_async_recvs={},
        _partitioned_pool=pool,
    )
    mc._count_p_tokens = lambda r, n: TPUMultiConnector._count_p_tokens(mc, r, n)
    toks, is_async = TPUMultiConnector.get_num_new_matched_tokens(mc, req, local)
    p_toks = prompt - 1 - local - 4 * block
    assert pd.asked == [local + 4 * block]
    assert (toks, is_async) == (4 * block + p_toks, True)

    base_id = 2 * BPR
    hit = KVCacheBlock(base_id)
    hit._block_hash = b"local"
    blocks = KVCacheBlocks(blocks=([hit] + [KVCacheBlock(base_id + i) for i in range(1, 6)],))
    TPUMultiConnector.update_state_after_alloc(mc, req, blocks, toks)
    (job,) = sched._current_batch_load_jobs.values()
    assert job.src_spec.remote_keys == 2
    tp.TFF._build_meta(
        None,
        sched,
        OffloadingConnectorMetadata(
            load_jobs=dict(sched._current_batch_load_jobs), store_jobs={}, jobs_to_flush=set()
        ),
    )
    (tl,) = t[2].calls_named("load")
    assert tl.args[0] == _subs([key(1), key(2)], factor=4)
    assert tl.args[1] == list(range(4, 12))  # local 1, 2 x factor 4
    (tr,) = t[2].calls_named("read_remote")
    assert tr.args[0] == _subs([key(3), key(4)], factor=4)
    assert tr.args[2] == list(range(12, 20))  # local 3, 4
    assert {s.raiden_id for s in tr.args[1]} == {t[0].raiden_id}
    assert all(s.calls_named("load") == [] for s in (t[0], t[1]))
    assert pool.external_tokens == {
        "own": [0, 0, 2 * block, 0],
        "remote": [0, 0, 2 * block, 0],
        "P": [0, 0, p_toks, 0],
    }
    assert f"p2 0/{2 * block}/{2 * block}/{p_toks}" in pool.stats_line()


def test_partition_line_splits_sources_only_once_counted():
    pool = PartitionedBlockPool(P * BPR, True, 16, partitions=P)
    line = pool.stats_line()
    assert "hbm/own/remote/P" not in line
    pool.count_external("nobody", "own", 64)  # no owner: ignored
    assert pool.external_tokens == {}
    tp._own(pool, "a", 1)
    pool.query_tokens[1] = 400
    pool.hit_tokens[1] = 100
    pool.count_external("a", "own", 64)
    pool.count_external("a", "remote", 128)
    pool.count_external("a", "P", 100)
    pool.count_external("a", "bogus", 5)
    assert pool.stats_line() == line.replace("p1 0/0 (-)", "p1 100/400 (0.25)").replace(
        "total 0/0 (-)", "total 100/400 (0.25)"
    ).replace("requests=[0, 0, 0, 0]", "requests=[0, 1, 0, 0]") + (
        "; hbm/own/remote/P: p0 0/0/0/0 p1 100/64/128/100 p2 0/0/0/0 p3 0/0/0/0 "
        "total 100/64/128/100 (0.25/0.16/0.32/0.25)"
    )


def test_knob_off_lookups_never_ask_the_registry():
    t, pm, pool = _setup_cross(registry=False)
    k = _key(1)
    seed_host_entries(t[1], k, 1)
    tp._own(pool, "r", 1)
    assert pm.lookup(k, _ctx("r")) == LookupResult.HIT
    tp._own(pool, "x", 0)
    assert pm.lookup(k, _ctx("x")) == LookupResult.MISS
    assert all(not c.args[1] for s in t for c in s.calls_named("lookup"))


def test_connector_refuses_tier_assign_with_cross_partition():
    with pytest.raises(ValueError, match="exclusive"):
        tp._partitioned_spec(
            draft=True, extra=REG, additional={**ON, "kv_offload_tier_assign": True}
        )


def test_load_poll_on_remote_is_enabled_by_default():
    """Both Prefill L3 and cross-partition stores poll load_status while a
    read_remote is in flight so completions arriving on poll_load_status()
    cannot deadlock pure-remote L3 loads (W6_C128 j-aa6b51a9)."""
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

    assert RaidenOffloadingManager._poll_loads_with_remote is True
