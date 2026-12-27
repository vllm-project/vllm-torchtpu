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
"""Warm-first cache-aware waiting order in TpuPipelineChunkScheduler."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core import pp_chunk_scheduler
from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler

# Prompt tokens a second an 8-stage pipeline prefill clears.
PREFILL_RATE = 97_000.0
_DEFAULT_WINDOW = 128
_MODEL = "facebook/opt-125m"
_BLOCK_SIZE = 16


class _Cache:
    """Local prefix cache keyed by request id; counts lookups."""

    def __init__(self, warmth: dict[str, int]):
        self.warmth = dict(warmth)
        self.lookups = 0

    def find_longest_cache_hit(self, block_hashes, max_len):
        self.lookups += 1
        owner = getattr(block_hashes, "owner", block_hashes)
        return ((), min(self.warmth.get(owner, 0), max_len), 0)


def _request(
    req_id: str,
    num_tokens: int,
    arrival: float,
    computed: int = 0,
    preemptions: int = 0,
    skip_cache: bool = False,
    skip_external: bool = False,
    hit_limit: int | None = None,
    status: RequestStatus = RequestStatus.WAITING,
):
    request = SimpleNamespace(
        request_id=req_id,
        status=status,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        num_computed_tokens=computed,
        num_preemptions=preemptions,
        arrival_time=arrival,
        skip_reading_prefix_cache=skip_cache,
        skip_reading_external_kv=skip_external or skip_cache,
        prefix_cache_hit_limit=0 if skip_cache else hit_limit,
        # The cache stub looks hits up by request id.
        block_hashes=req_id,
    )

    def get_max_cache_hit_length(bound: int | None = None) -> int:
        limits = (request.num_tokens - 1, request.prefix_cache_hit_limit, bound)
        return min(limit for limit in limits if limit is not None)

    request.get_max_cache_hit_length = get_max_cache_hit_length
    return request


def _scheduler(
    requests=(),
    warmth=None,
    aging=0.0,
    window=_DEFAULT_WINDOW,
    threshold=0.0,
    usage=0.0,
    enable_caching=True,
    policy=SchedulingPolicy.FCFS,
    connector=None,
    connector_warmth=False,
):
    scheduler = TpuPipelineChunkScheduler.__new__(TpuPipelineChunkScheduler)
    scheduler.connector = connector
    scheduler.cache_aware_window = window
    scheduler.cache_aware_threshold = threshold
    scheduler._init_warm_first(aging, connector_warmth)
    scheduler.policy = policy
    scheduler.waiting = FCFSRequestQueue()
    for request in requests:
        scheduler.waiting.add_request(request)
    scheduler.kv_holding_waiting = FCFSRequestQueue()
    scheduler.running = []
    cache = _Cache(warmth or {})
    scheduler.kv_cache_manager = SimpleNamespace(
        enable_caching=enable_caching, coordinator=cache, usage=usage
    )
    # schedule() state the warm-first order does not read.
    scheduler._lone_prompt = False
    scheduler._granularity = None
    scheduler._cost = None
    scheduler._pp_size = 8
    scheduler._mamba_split = False
    scheduler.need_mamba_block_aligned_split = True
    scheduler._clips = 0
    scheduler._waits = 0
    return scheduler, cache


def _ids(queue) -> list[str]:
    return [r.request_id for r in queue]


def test_warm_requests_go_ahead_of_cold_ones():
    requests = [
        _request("cold", 100_000, 0.0),
        _request("warm3k", 100_000, 0.1),
        _request("warm2k", 50_000, 0.2),
    ]
    warmth = {"warm3k": 97_000, "warm2k": 48_000}
    scheduler, _ = _scheduler(requests, warmth)
    scheduler._order_waiting(now=1.0)
    assert _ids(scheduler.waiting) == ["warm2k", "warm3k", "cold"]
    assert scheduler._wf_reorders == 1


def test_equal_uncached_tokens_go_by_arrival_then_queue_order():
    requests = [
        _request("late", 4_000, 2.0),
        _request("early", 4_000, 1.0),
        _request("same_a", 4_000, 3.0),
        _request("same_b", 4_000, 3.0),
    ]
    scheduler, _ = _scheduler(requests)
    scheduler._order_waiting(now=5.0)
    assert _ids(scheduler.waiting) == ["early", "late", "same_a", "same_b"]


def test_without_aging_the_order_is_by_uncached_tokens_alone():
    # A cold request that has waited a minute is still behind a warm one
    # that just arrived.
    requests = [_request("cold", 100_000, 0.0), _request("warm", 100_000, 60.0)]
    scheduler, _ = _scheduler(requests, {"warm": 96_000}, aging=0.0)
    scheduler._order_waiting(now=60.0)
    assert _ids(scheduler.waiting) == ["warm", "cold"]


def test_a_cold_request_is_passed_only_by_requests_arriving_within_its_bound():
    # At 10,000 tokens/s a 100,000-token cold prompt is passed by a 3,000-token
    # warm request only if the warm one arrives less than (100,000 - 3,000) /
    # 10,000 = 9.7 s after it.
    aging = 10_000.0
    for arrival, passes in ((9.6, True), (9.8, False), (30.0, False)):
        requests = [_request("cold", 100_000, 0.0), _request("warm", 100_000, arrival)]
        scheduler, _ = _scheduler(requests, {"warm": 97_000}, aging=aging)
        scheduler._order_waiting(now=arrival + 0.01)
        expected = ["warm", "cold"] if passes else ["cold", "warm"]
        assert _ids(scheduler.waiting) == expected, arrival
    # Once it has waited 100,000 / 10,000 = 10 s, nothing that arrives later
    # passes it, however few tokens it needs.
    requests = [_request("cold", 100_000, 0.0), _request("tiny", 2, 10.0)]
    scheduler, _ = _scheduler(requests, {"tiny": 1}, aging=aging)
    scheduler._order_waiting(now=10.0)
    assert _ids(scheduler.waiting) == ["cold", "tiny"]


def _drain(aging: float, horizon_s: float = 60.0, warm_per_s: int = 33):
    """Serves the queue head one request at a time at PREFILL_RATE, ordering
    the waiting queue before each admission."""
    arrivals = [(0.0, "cold", 100_000)]
    step = 1.0 / warm_per_s
    arrivals += [(i * step, f"w{i}", 3_000) for i in range(int(horizon_s * warm_per_s))]
    arrivals.sort(key=lambda a: a[0])
    scheduler, _ = _scheduler(aging=aging)
    now, nxt = 0.0, 0
    while True:
        while nxt < len(arrivals) and arrivals[nxt][0] <= now:
            t, req_id, tokens = arrivals[nxt]
            scheduler.waiting.add_request(_request(req_id, tokens, t))
            nxt += 1
        if not scheduler.waiting:
            now = arrivals[nxt][0]
            continue
        scheduler._order_waiting(now)
        head = scheduler.waiting.pop_request()
        if head.request_id == "cold":
            return now
        now += head.num_tokens / PREFILL_RATE


def test_aging_bounds_the_wait_of_a_cold_prompt_at_the_measured_prefill_rate():
    starved = _drain(aging=0.0)
    bounded = _drain(aging=10_000.0)
    assert starved > 55.0
    assert 9.0 < bounded <= 100_000 / 10_000 + 1.0


def test_non_plain_waiting_requests_keep_their_slots():
    resumed = _request("resumed", 60_000, 5.0, computed=6_400)
    preempted = _request("preempted", 80_000, 4.0, preemptions=1)
    blocked = _request(
        "blocked", 70_000, 3.0, status=RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    requests = [_request("cold", 100_000, 0.0), resumed, preempted, blocked]
    requests.append(_request("warm", 100_000, 6.0))
    scheduler, cache = _scheduler(requests, {"warm": 99_000})
    running = [_request("run_a", 100_000, 0.0, computed=3_200)]
    running.append(_request("run_b", 2_000, 0.0, computed=1_000))
    scheduler.running = list(running)
    holding = _request("holding", 100_000, 0.0, computed=90_000)
    scheduler.kv_holding_waiting.add_request(holding)
    scheduler._order_waiting(now=7.0)
    assert _ids(scheduler.waiting) == [
        "warm",
        "resumed",
        "preempted",
        "blocked",
        "cold",
    ]
    assert [r.request_id for r in scheduler.running] == ["run_a", "run_b"]
    assert all(a is b for a, b in zip(scheduler.running, running))
    assert _ids(scheduler.kv_holding_waiting) == ["holding"]
    assert cache.lookups == 2


def test_only_the_window_is_ordered():
    window = _DEFAULT_WINDOW
    requests = [_request(f"r{i}", 200_000 - i * 100, float(i)) for i in range(window)]
    requests += [_request("tiny_a", 10, 1000.0), _request("tiny_b", 20, 1001.0)]
    scheduler, cache = _scheduler(requests, window=window)
    scheduler._order_waiting(now=2000.0)
    ids = _ids(scheduler.waiting)
    assert ids[:window] == [f"r{i}" for i in reversed(range(window))]
    assert ids[window:] == ["tiny_a", "tiny_b"]
    assert cache.lookups == window


def test_threshold_gates_reordering_by_kv_usage():
    requests = [_request("cold", 100_000, 0.0), _request("warm", 100_000, 1.0)]
    scheduler, cache = _scheduler(requests, {"warm": 99_000}, threshold=0.5, usage=0.4)
    scheduler._order_waiting(now=2.0)
    assert _ids(scheduler.waiting) == ["cold", "warm"]
    assert cache.lookups == 0

    scheduler.kv_cache_manager.usage = 0.5
    scheduler._order_waiting(now=2.0)
    assert _ids(scheduler.waiting) == ["warm", "cold"]
    assert cache.lookups == 2


def test_a_window_longer_than_the_queue_adds_and_drops_nothing():
    requests = [_request("b", 9_000, 0.0), _request("a", 1_000, 1.0)]
    scheduler, _ = _scheduler(requests)
    scheduler._order_waiting(now=2.0)
    assert _ids(scheduler.waiting) == ["a", "b"]
    assert len(scheduler.waiting) == 2


def test_empty_single_and_zero_window_queues_are_left_alone():
    scheduler, cache = _scheduler([])
    scheduler._order_waiting(now=1.0)
    assert len(scheduler.waiting) == 0

    scheduler, cache = _scheduler([_request("only", 100_000, 0.0)])
    scheduler._order_waiting(now=1.0)
    assert _ids(scheduler.waiting) == ["only"]
    assert cache.lookups == 0
    assert scheduler._wf_sorts == 0

    requests = [_request("cold", 100_000, 0.0), _request("warm", 100_000, 1.0)]
    scheduler, cache = _scheduler(requests, {"warm": 99_000}, window=0)
    scheduler._order_waiting(now=2.0)
    assert _ids(scheduler.waiting) == ["cold", "warm"]
    assert cache.lookups == 0


def test_cache_bypass_and_full_hits_count_as_the_base_scheduler_counts_them():
    requests = [
        _request("skip", 50_000, 0.0, skip_cache=True),
        _request("full", 50_000, 1.0),
        _request("part", 50_000, 2.0),
    ]
    warmth = {"skip": 50_000, "full": 50_000, "part": 40_000}
    scheduler, _ = _scheduler(requests, warmth)
    scheduler._order_waiting(now=3.0)
    assert _ids(scheduler.waiting) == ["full", "part", "skip"]
    assert scheduler._uncached["full"][0] == 1

    requests = [_request("long", 90_000, 0.0), _request("short", 30_000, 1.0)]
    scheduler, cache = _scheduler(requests, {"long": 89_000}, enable_caching=False)
    scheduler._order_waiting(now=2.0)
    assert _ids(scheduler.waiting) == ["short", "long"]
    assert cache.lookups == 0


def test_a_lookup_is_reused_until_it_is_stale():
    requests = [_request("a", 100_000, 0.0), _request("b", 100_000, 0.5)]
    scheduler, cache = _scheduler(requests, {"a": 99_000, "b": 0})
    scheduler._order_waiting(now=1.0)
    assert _ids(scheduler.waiting) == ["a", "b"]
    assert cache.lookups == 2
    cache.warmth = {"a": 0, "b": 99_000}
    scheduler._order_waiting(now=5.0)
    assert cache.lookups == 2
    assert _ids(scheduler.waiting) == ["a", "b"]
    ttl = pp_chunk_scheduler._WARM_FIRST_LOOKUP_TTL_S
    scheduler._order_waiting(now=1.0 + ttl)
    assert cache.lookups == 4
    assert _ids(scheduler.waiting) == ["b", "a"]


def test_lookups_of_requests_that_left_the_window_are_dropped():
    requests = [_request("a", 5_000, 0.0), _request("b", 6_000, 0.1)]
    scheduler, _ = _scheduler(requests)
    scheduler._order_waiting(now=1.0)
    assert set(scheduler._uncached) == {"a", "b"}
    scheduler.waiting.pop_request()
    scheduler.waiting.add_request(_request("c", 7_000, 1.5))
    scheduler._order_waiting(now=2.0)
    assert set(scheduler._uncached) == {"b", "c"}


def test_a_priority_queue_is_left_alone():
    requests = [_request("cold", 100_000, 0.0), _request("warm", 100_000, 1.0)]
    scheduler, cache = _scheduler(
        requests, {"warm": 99_000}, policy=SchedulingPolicy.PRIORITY
    )
    scheduler._order_waiting(now=2.0)
    assert _ids(scheduler.waiting) == ["cold", "warm"]
    assert cache.lookups == 0


@pytest.mark.parametrize("bad_aging", [-1.0, float("nan"), float("inf")])
def test_invalid_aging_rate_is_refused(monkeypatch, bad_aging):
    scheduler = TpuPipelineChunkScheduler.__new__(TpuPipelineChunkScheduler)
    scheduler.connector = None
    with pytest.raises(ValueError, match="TPU_PP_WARM_FIRST_AGING"):
        scheduler._init_warm_first(bad_aging)
    monkeypatch.setenv("TPU_PP_WARM_FIRST_AGING", str(bad_aging))
    with pytest.raises(ValueError, match="TPU_PP_WARM_FIRST_AGING"):
        _ = pp_chunk_scheduler.envs.TPU_PP_WARM_FIRST_AGING


def test_hbm_warm_tier_held_and_cold_prompts_arriving_together():
    prompt = 100_000
    tier_hits = {"hbm": 32_000, "tier": 92_800}
    probed: list[tuple[str, int]] = []

    class _TierConnector:
        def peek_external_prefix_tokens(self, request, local_tokens):
            probed.append((request.request_id, local_tokens))
            return tier_hits.get(request.request_id, 0)

    facade = _TierConnector()
    multi = SimpleNamespace(sub_connectors=[SimpleNamespace(), facade])

    def requests():
        return [
            _request(rid, prompt, arrival)
            for rid, arrival in (
                ("cold", 0.0),
                ("stateless", 0.1),
                ("tier", 0.2),
                ("pending", 0.3),
                ("hbm", 0.4),
            )
        ]

    on, _ = _scheduler(
        requests(), {"hbm": 64_000}, connector=multi, connector_warmth=True
    )
    on._order_waiting(now=1.0)
    off, _ = _scheduler(
        requests(), {"hbm": 64_000}, connector=multi, connector_warmth=False
    )
    off._order_waiting(now=1.0)

    assert on._tier is facade
    assert ("hbm", 64_000) in probed
    assert _ids(on.waiting) == ["hbm", "tier", "cold", "stateless", "pending"]
    assert {rid: on._uncached[rid][0] for rid in on._uncached} == {
        "cold": 100_000,
        "stateless": 100_000,
        "tier": 7_200,
        "pending": 100_000,
        "hbm": 4_000,
    }
    assert on._wf_tier_hits == 2
    assert _ids(off.waiting) == ["hbm", "cold", "stateless", "tier", "pending"]
    assert off._uncached["hbm"][0] == 36_000


def test_tier_lookup_failure_latches_off_gracefully():
    class _BrokenTier:
        def peek_external_prefix_tokens(self, request, local_tokens):
            raise RuntimeError("tier unavailable")

    reqs = [_request("cold", 100_000, 0.0), _request("warm", 100_000, 0.1)]
    scheduler, _ = _scheduler(
        reqs, {"warm": 90_000}, connector=_BrokenTier(), connector_warmth=True
    )
    scheduler._order_waiting(now=1.0)
    assert scheduler._tier is None
    assert _ids(scheduler.waiting) == ["warm", "cold"]


def test_tier_respects_skip_external_kv_and_clamps_to_max_hit_length():
    probed: list[str] = []

    class _TierConnector:
        def peek_external_prefix_tokens(self, request, local_tokens):
            probed.append(request.request_id)
            return 200_000

    reqs = [
        _request("skip_ext", 100_000, 0.0, skip_external=True),
        _request("capped", 100_000, 0.1, hit_limit=70_000),
    ]
    scheduler, _ = _scheduler(
        reqs, {"capped": 20_000}, connector=_TierConnector(), connector_warmth=True
    )
    scheduler._order_waiting(now=1.0)
    assert probed == ["capped"]
    assert scheduler._uncached["skip_ext"][0] == 100_000
    assert scheduler._uncached["capped"][0] == 30_000


def test_tier_flag_without_capable_connector_falls_back_to_local_cache():
    reqs = [_request("cold", 100_000, 0.0), _request("warm", 100_000, 0.1)]
    scheduler, _ = _scheduler(
        reqs, {"warm": 90_000}, connector=SimpleNamespace(), connector_warmth=True
    )
    assert scheduler._tier is None
    scheduler._order_waiting(now=1.0)
    assert _ids(scheduler.waiting) == ["warm", "cold"]


def test_prefix_warmth_lookup_failure_treats_requests_as_cold():
    class _BrokenCache:
        def find_longest_cache_hit(self, block_hashes, max_len):
            raise RuntimeError("cache lookup failed")

    reqs = [_request("first", 100_000, 0.0), _request("second", 100_000, 0.1)]
    scheduler, _ = _scheduler(reqs)
    scheduler.kv_cache_manager.coordinator = _BrokenCache()
    assert scheduler._paw_scoring_broken is False
    scheduler._order_waiting(now=1.0)
    assert scheduler._paw_scoring_broken is True
    assert _ids(scheduler.waiting) == ["first", "second"]
    assert {rid: scheduler._uncached[rid][0] for rid in scheduler._uncached} == {
        "first": 100_000,
        "second": 100_000,
    }


@pytest.fixture(scope="module")
def _real_model_config():
    return ModelConfig(model=_MODEL, dtype="float16", seed=42, max_model_len=2048)


def _build_real_scheduler(
    model_config: ModelConfig,
    *,
    num_blocks: int = 32,
    max_num_seqs: int = 1,
    max_num_batched_tokens: int = 128,
    cache_aware_admission_window: int = 16,
    cache_aware_admission_threshold: float = 0.0,
    additional_config: dict | None = None,
):
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=False,
            policy="fcfs",
            cache_aware_admission_window=cache_aware_admission_window,
            cache_aware_admission_threshold=cache_aware_admission_threshold,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=_BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config=additional_config or {},
    )
    groups = [
        KVCacheGroupSpec(
            ["layer0"],
            FullAttentionSpec(
                block_size=_BLOCK_SIZE,
                num_kv_heads=1,
                head_size=64,
                dtype=torch.float16,
            ),
        )
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler = TpuPipelineChunkScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=_BLOCK_SIZE,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(_BLOCK_SIZE, sha256)
    return scheduler, hasher


def _make_real_request(
    req_id: str, prompt: list[int], hasher, *, arrival_time: float
) -> Request:
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    req = Request(
        req_id,
        prompt,
        params,
        None,
        block_hasher=hasher,
        arrival_time=arrival_time,
    )
    return req


def test_real_scheduler_uses_aged_override_once_with_cache_aware_window(
    _real_model_config, monkeypatch
):
    monkeypatch.setenv("TPU_PP_WARM_FIRST_AGING", "10.0")
    scheduler, hasher = _build_real_scheduler(
        _real_model_config,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        cache_aware_admission_window=16,
        cache_aware_admission_threshold=0.0,
    )
    # Seed the prefix cache with a 48-token prompt and finish it so its blocks
    # remain cached in the local prefix cache.
    shared_prompt = list(range(100, 148))
    seed = _make_real_request("seed", shared_prompt, hasher, arrival_time=0.0)
    scheduler.add_request(seed)
    out = scheduler.schedule()
    assert list(out.num_scheduled_tokens) == ["seed"]
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=["seed"],
            sampled_token_ids=[[2]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
        ),
    )

    # An aged cold request (48 uncached tokens, arrived at t=0) vs a freshly
    # arrived cached request (1 uncached token, arrived at t=100). At aging=10
    # tokens/s the cold request's bound is 4.8s, so it must stay ahead of the
    # cached request (a base _reorder_waiting_by_cached_prefix pass would have
    # wrongly promoted the cached request ahead of it).
    cold = _make_real_request(
        "cold_aged", list(range(500, 548)), hasher, arrival_time=0.0
    )
    warm = _make_real_request("warm_new", shared_prompt, hasher, arrival_time=100.0)
    scheduler.add_request(cold)
    scheduler.add_request(warm)

    with (
        patch.object(pp_chunk_scheduler.time, "time", return_value=100.0),
        patch.object(pp_chunk_scheduler.time, "monotonic", return_value=100.0),
    ):
        step = scheduler.schedule()
    assert list(step.num_scheduled_tokens) == ["cold_aged"]
    assert scheduler._wf_sorts == 1
