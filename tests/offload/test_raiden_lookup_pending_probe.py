from collections import Counter

import pytest

from vllm_torchtpu.offload import raiden_connector as rc


def _sched():
    s = rc.TPURaidenOffloadingScheduler.__new__(rc.TPURaidenOffloadingScheduler)
    s.wb_counters = Counter()
    s._lookup_pending_since = {}
    s._lookup_pending_waits = []
    return s


def test_pending_wait_measured_from_first_none(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: t[0])
    s = _sched()
    s._note_lookup_pending("a", None)
    t[0] = 101.0
    s._note_lookup_pending("a", None)  # still pending: start time kept
    t[0] = 102.5
    s._note_lookup_pending("a", 4096)
    s._note_lookup_pending("b", 0)  # never pending: no wait
    assert s._lookup_pending_waits == [2.5]
    assert s.wb_counters["lookup_pending_calls"] == 2
    assert s._lookup_pending_since == {}


def test_log_reports_and_resets(monkeypatch, caplog):
    t = [10.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: t[0])
    s = _sched()
    s._note_lookup_pending("a", None)
    s._note_lookup_pending("c", None)
    t[0] = 11.0
    s._note_lookup_pending("a", 0)
    t[0] = 14.0
    msgs = []
    monkeypatch.setattr(rc.logger, "info", lambda fmt, *a: msgs.append(fmt % a))
    s._log_lookup_pending()
    assert "1 resolved" in msgs[0] and "max 1.00" in msgs[0]
    assert "1 still pending, oldest 4.00 s" in msgs[0]
    assert s._lookup_pending_waits == []


# -- lookup_pending_max_wait_s: real lookups on the fake Raiden store ---------------


def _real(extra):
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.kv_offload.base import OffloadingKVEventsConfig
    from types import SimpleNamespace

    from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager

    block = 16
    store = FakeKVCacheStore()
    mgr = make_manager(store, device_block_size_factor=1, num_blocks=16, world_size=1)
    attn = FullAttentionSpec(block_size=block, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    kv_cache_config = KVCacheConfig(
        num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["attn"], attn)]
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
        get_manager=lambda: mgr,
        extra_config=extra,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None, enable_prefix_caching=True),
        speculative_config=None,
        parallel_config=SimpleNamespace(world_size=1, decode_context_parallel_size=1),
    )
    sched = rc.TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    from tests.offload.test_raiden_cross_partition import _request
    from vllm.v1.kv_offload.base import make_offload_key
    from tests.offload.test_raiden_store_offload import seed_host_entries

    req = _request("req", 6 * block + 1, block)
    sched.on_new_request(req)
    key = lambda c: make_offload_key(req.block_hashes[c], 0)
    for c in (0, 1, 3, 4):
        seed_host_entries(store, key(c), device_block_size_factor=1)
    mgr._inflight_store_keys.add(key(2))  # chunk 2's host store is still in flight
    return sched, req, block


@pytest.mark.parametrize("wait", [None, 0.0])
def test_default_off_keeps_waiting(monkeypatch, wait):
    t = [0.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: t[0])
    sched, req, block = _real({} if wait is None else {"lookup_pending_max_wait_s": wait})
    for t[0] in (0.0, 10.0, 100.0):
        assert sched.get_num_new_matched_tokens(req, 0)[0] is None
    assert sched.wb_counters["lookup_pending_expired"] == 0


def test_expired_pending_key_loads_the_ready_prefix(monkeypatch):
    t = [0.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: t[0])
    sched, req, block = _real({"lookup_pending_max_wait_s": 0.5})
    assert sched.get_num_new_matched_tokens(req, 0)[0] is None  # first pending: wait
    t[0] = 0.4
    assert sched.get_num_new_matched_tokens(req, 0)[0] is None  # below the cap
    t[0] = 0.6
    toks, is_async = sched.get_num_new_matched_tokens(req, 0)
    assert (toks, is_async) == (2 * block, True)  # chunks 0-1; 2 pending; 3-4 recomputed
    assert sched.wb_counters["lookup_pending_expired"] >= 1
    assert sched._lookup_pending_waits == [pytest.approx(0.6)]
