# SPDX-License-Identifier: Apache-2.0
"""TPU_INGEST_HASH_REUSE_PROMPTS: the engine core copies the block hashes of a
recent prompt's shared prefix. Every request must get exactly the hashes the
upstream hasher computes."""

import random
import time

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request

from vllm_torchtpu.core import ingest_fast as ing

BS = 16


@pytest.fixture(scope="module")
def upstream():
    fn = get_hash_fn_by_name("sha256")
    init_none_hash(fn)
    return get_request_block_hasher(BS, fn)


def _ecr(ids, rid="r", cache_salt=None):
    return EngineCoreRequest(
        request_id=rid,
        prompt_token_ids=list(ids),
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=cache_salt,
        data_parallel_rank=None,
    )


def _check(reuse, upstream, ids, **kw):
    got = Request.from_engine_core_request(_ecr(ids, **kw), reuse)
    ref = Request.from_engine_core_request(_ecr(ids, **kw), upstream)
    assert got.block_hashes == ref.block_hashes
    # Output tokens keep extending the chain exactly.
    extra = [7] * (BS + 3)
    got.append_output_token_ids(extra)
    ref.append_output_token_ids(extra)
    assert got.block_hashes == ref.block_hashes
    return got


def test_block_size_from_closure(upstream):
    assert ing._hash_block_size(upstream, None) == BS


def test_multiturn_append_reuses_and_matches(upstream):
    rng = random.Random(0)
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=8, max_tokens=1 << 20)
    convs = [[rng.randrange(1000) for _ in range(40)] for _ in range(3)]
    for turn in range(6):
        for c in convs:
            c.extend(rng.randrange(1000) for _ in range(rng.randrange(1, 50)))
            _check(reuse, upstream, c)
    assert reuse.hits >= 12
    assert reuse.reused_blocks > reuse.hashed_blocks


def test_edited_history_partial_reuse(upstream):
    rng = random.Random(1)
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=8, max_tokens=1 << 20)
    base = [rng.randrange(1000) for _ in range(200)]
    _check(reuse, upstream, base)
    edited = base[:100] + [1001] + base[101:] + [5, 6, 7]
    hits = reuse.hits
    _check(reuse, upstream, edited)
    assert reuse.hits == hits + 1
    # Divergence inside block 6 (tokens 96..111): blocks 0..5 reused.
    assert reuse.reused_blocks == 100 // BS


def test_shared_system_prompt_and_unrelated(upstream):
    rng = random.Random(2)
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=8, max_tokens=1 << 20)
    system = [rng.randrange(1000) for _ in range(50)]
    for i in range(10):
        _check(reuse, upstream, system + [rng.randrange(1000) for _ in range(30 + i)])
    for _ in range(3):
        _check(reuse, upstream, [rng.randrange(1000) for _ in range(90)])


def test_ineligible_and_short_take_upstream(upstream):
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=8, max_tokens=1 << 20)
    ids = list(range(100))
    _check(reuse, upstream, ids)
    n = reuse.hits + reuse.misses
    _check(reuse, upstream, ids + [1, 2], cache_salt="s")
    _check(reuse, upstream, list(range(BS + 1)))
    assert reuse.hits + reuse.misses == n


def test_budgets_evict(upstream):
    rng = random.Random(3)
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=3, max_tokens=250)
    for _ in range(10):
        _check(reuse, upstream, [rng.randrange(1000) for _ in range(100)])
        assert len(reuse._entries) <= 3
        assert reuse._tokens <= 250
        assert len(reuse._by_end) == len(reuse._entries)
    assert reuse._tokens == sum(len(e.arr) for e in reuse._entries.values())


def test_identical_prompt_twice_keeps_one_entry(upstream):
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=8, max_tokens=1 << 20)
    ids = list(range(64))
    _check(reuse, upstream, ids)
    _check(reuse, upstream, ids)
    assert len(reuse._entries) == 1
    assert reuse.hits == 1


def test_array_shared_with_request(upstream):
    reuse = ing.PrefixHashReuse(upstream, BS, max_prompts=8, max_tokens=1 << 20)
    ids = list(range(64))
    req = Request.from_engine_core_request(_ecr(ids), reuse)
    arr = getattr(req, ing.NP_ATTR)
    assert arr.dtype == np.int32 and not arr.flags.writeable
    assert arr.tolist() == ids


def test_install_off_is_noop(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_INGEST_HASH_REUSE_PROMPTS", 0, raising=False)
    monkeypatch.setattr(envs, "TPU_INGEST_STAGE_LOG", False, raising=False)
    before = EngineCore.__dict__["preprocess_add_request"]
    ing.install_ingest_fast()
    assert EngineCore.__dict__["preprocess_add_request"] is before
    assert not getattr(EngineCore, "_tpu_ingest_fast", False)


def test_install_wraps_hasher_and_logs_stages(monkeypatch, upstream, caplog):
    import logging
    from types import SimpleNamespace

    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu import envs

    saved = {
        n: EngineCore.__dict__[n] for n in ("preprocess_add_request", "add_request")
    }
    saved_from = Request.__dict__["from_engine_core_request"]
    monkeypatch.setattr(envs, "TPU_INGEST_HASH_REUSE_PROMPTS", 8, raising=False)
    monkeypatch.setattr(envs, "TPU_INGEST_HASH_REUSE_MAX_TOKENS", 1 << 20, raising=False)
    monkeypatch.setattr(envs, "TPU_INGEST_STAGE_LOG", True, raising=False)
    added = []
    core = SimpleNamespace(
        mm_receiver_cache=None,
        request_block_hasher=upstream,
        structured_output_manager=None,
        scheduler=SimpleNamespace(
            add_request=added.append,
            get_kv_connector=lambda: None,
            get_ec_connector=lambda: None,
        ),
    )
    try:
        ing.install_ingest_fast()
        assert EngineCore._tpu_ingest_fast
        ids = list(range(100))
        with caplog.at_level(logging.INFO):
            for turn in range(2):
                ids = ids + [5] * 40
                req, _ = EngineCore.preprocess_add_request(core, _ecr(ids, rid=f"t{turn}"))
                EngineCore.add_request(core, req)
                ref = Request.from_engine_core_request(_ecr(ids), upstream)
                assert req.block_hashes == ref.block_hashes
        assert isinstance(core.request_block_hasher, ing.PrefixHashReuse)
        assert core.request_block_hasher.hits == 1
        lines = [r.getMessage() for r in caplog.records if "INGEST_STAGE" in r.getMessage()]
        assert len(lines) == 2 and "reused=" in lines[1]
        assert "reused=-" not in lines[1] and "reused=0" not in lines[1]
        assert len(added) == 2
    finally:
        for n, f in saved.items():
            setattr(EngineCore, n, f)
        Request.from_engine_core_request = saved_from
        if "_tpu_ingest_fast" in EngineCore.__dict__:
            delattr(EngineCore, "_tpu_ingest_fast")
