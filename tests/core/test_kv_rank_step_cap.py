# SPDX-License-Identifier: Apache-2.0
"""kv_rank_partitions per-owner step cap on a real (async) vLLM scheduler over
a CPU KV cache: a waiting request whose owner already scheduled the cap of
requests this step is skipped, not the end of the waiting pass, and a request
preempted after it was scheduled gives its step slot back.

max_num_seqs 8 over 2 partitions: a cap of 8 // 2 + 2 = 6 requests per owner
per step.
"""

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core import partitioned_block_pool as pbp
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

BLOCK_SIZE = 16
MODEL = "facebook/opt-125m"


@pytest.fixture(scope="module")
def model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


def _build(model_config, parts):
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=True,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config={"kv_rank_partitions": parts} if parts else {},
    )
    num_blocks = 128
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler = PrefixAwareScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    init_none_hash(sha256)
    return scheduler, get_request_block_hasher(BLOCK_SIZE, sha256)


def _req(rid, hasher, seed, tokens=16):
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(tokens)]
    return Request(rid, prompt, params, None, block_hasher=hasher)


def _bind(pool, rid, owner):
    pool.owner[rid] = owner
    pool.requests[owner] += 1


RUNNING = [f"r{i}" for i in range(6)]


def _fill_owner_0(model_config, parts):
    """Step 0 schedules r0..r5 (owner 0 when partitioned); step 1 then
    schedules their decodes, which use owner 0's 6 step slots."""
    s, h = _build(model_config, parts)
    pool = pbp.pool_of(s.kv_cache_manager)
    reqs = {rid: _req(rid, h, i + 1) for i, rid in enumerate(RUNNING)}
    for rid, r in reqs.items():
        if pool is not None:
            _bind(pool, rid, 0)
        s.add_request(r)
    out = s.schedule()
    assert set(out.num_scheduled_tokens) == set(RUNNING)
    return s, h, pool, reqs


@pytest.mark.parametrize("parts", [2, 0])
def test_full_owner_request_does_not_block_the_waiting_queue(model_config, parts):
    s, h, pool, _ = _fill_owner_0(model_config, parts)
    a, b = _req("A", h, 50), _req("B", h, 60)
    if pool is not None:
        _bind(pool, "A", 0)  # e.g. its KV came from a remote prefill
    s.add_request(a)
    s.add_request(b)
    out = s.schedule()
    got = dict(out.num_scheduled_tokens)
    assert all(got[r] == 1 for r in RUNNING)
    if parts:
        # A's owner is full this step: A waits at its place, B behind it
        # (a new request) goes to the idle owner in the same step.
        assert "A" not in got
        assert got["B"] == 16
        assert pool.owner["B"] == 1
        assert s.waiting.peek_request() is a
        assert pool._step_requests == [{}, {}]  # forgotten after the step
        # Next step owner 0 again schedules its 6 running decodes first.
        out = s.schedule()
        assert "A" not in out.num_scheduled_tokens
    else:
        # Off: no pool, both admitted in arrival order (vLLM's behaviour).
        assert pool is None
        assert got["A"] == 16 and got["B"] == 16
        assert len(s.waiting) == 0


def test_request_preempted_after_scheduling_returns_its_slot(model_config):
    s, h, pool, reqs = _fill_owner_0(model_config, 2)
    w = _req("W", h, 70)
    _bind(pool, "W", 0)
    # Step 1 by hand, through the scheduler's own hook: owner 0's 6 decodes
    # take its slots, so W gets nothing.
    pool.begin_step()
    for rid in RUNNING:
        r = reqs[rid]
        assert s._reserve_prefill_lookahead(r, r.num_computed_tokens, 1) == 1
    assert s._reserve_prefill_lookahead(w, 0, 16) == 0
    # vLLM preempts r5 after it was scheduled; its free releases the owner
    # binding and the step slot.
    victim = reqs["r5"]
    s.running.remove(victim)
    s._preempt_request(victim, 0.0)
    assert "r5" not in pool.owner
    assert "r5" not in pool._step_requests[0]
    assert len(pool._step_requests[0]) == 5
    assert s._reserve_prefill_lookahead(w, 0, 16) == 16
    pool.end_step()
