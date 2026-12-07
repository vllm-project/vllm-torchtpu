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

import inspect
import random
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.platforms.same_step_prefix_hits_test_utils import apply_patch
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler


def _make_request(
    request_id: str,
    num_tokens: int = 1000,
    arrival_time: float = 0.0,
    num_preemptions: int = 0,
    num_computed_tokens: int = 0,
    skip_reading_prefix_cache: bool = False,
    prefix_cache_hit_limit: int | None = None,
) -> SimpleNamespace:
    request = SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        arrival_time=arrival_time,
        num_preemptions=num_preemptions,
        num_computed_tokens=num_computed_tokens,
        prefix_cache_hit_limit=0
        if skip_reading_prefix_cache
        else prefix_cache_hit_limit,
        block_hashes=[object()],
    )

    def get_max_cache_hit_length(bound: int | None = None) -> int:
        # Same as vllm.v1.request.Request.get_max_cache_hit_length.
        limits = (request.num_tokens - 1, request.prefix_cache_hit_limit, bound)
        return min(limit for limit in limits if limit is not None)

    request.get_max_cache_hit_length = get_max_cache_hit_length
    return request


def _make_scheduler(
    requests: list[SimpleNamespace],
    warmth_map: dict[str, int],
    window: int = 64,
    enable_caching: bool = True,
    raise_on_lookup: bool = False,
) -> PrefixAwareScheduler:
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    q = FCFSRequestQueue()
    for r in requests:
        q.add_request(r)
    s.waiting = q
    s.kv_holding_waiting = FCFSRequestQueue()
    s.policy = SchedulingPolicy.FCFS
    s.short_prompt_tokens = None
    s.hold_shared_prefix = False
    s._held = set()
    s._held_last_step = set()
    s._carriers = set()
    s._long_withheld = set()
    s.max_long_running = 0
    s.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    s.WINDOW = window
    s._paw_n = 0
    s._paw_cold_tokens = 0
    s._paw_prompt_tokens = 0
    s._paw_scoring_broken = False

    coordinator = MagicMock()

    def find_hit(block_hashes, max_len):
        if raise_on_lookup:
            raise RuntimeError("simulated coordinator failure")
        for r in requests:
            if r.block_hashes is block_hashes:
                # Like the real coordinator, a hit never exceeds max_len.
                return ({}, min(warmth_map.get(r.request_id, 0), max_len), 0)
        return ({}, 0, 0)

    coordinator.find_longest_cache_hit.side_effect = find_hit

    kvm = MagicMock()
    kvm.enable_caching = enable_caching
    kvm.coordinator = coordinator
    s.kv_cache_manager = kvm
    return s


def test_default_knobs():
    assert PrefixAwareScheduler.WINDOW == 64


def test_promotes_warmest_within_window():
    now = time.time()
    r_cold = _make_request("cold", num_tokens=1000, arrival_time=now - 10)
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r_cold, r_warm], {"cold": 0, "warm": 800})

    expected = object()

    def schedule(throttle_prefills):
        assert throttle_prefills is True
        assert [r.request_id for r in s.waiting] == ["warm", "cold"]
        return expected

    with patch.object(AsyncScheduler, "schedule", side_effect=schedule):
        assert s.schedule(throttle_prefills=True) is expected


def test_ranks_by_uncached_tokens_not_hit_ratio():
    now = time.time()
    # 100k tokens, 90% cached -> 10k uncached tokens
    r_long = _make_request("long", num_tokens=100_000, arrival_time=now - 10)
    # 20k tokens, 80% cached -> 4k uncached tokens (fewer uncached tokens wins)
    r_short = _make_request("short", num_tokens=20_000, arrival_time=now - 5)
    s = _make_scheduler([r_long, r_short], {"long": 90_000, "short": 16_000})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["short", "long"]


def test_fcfs_order_preserved_when_all_cold():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order == ["r1", "r2"]


def test_preempted_tier_outranks_normal():
    now = time.time()
    r_preempted = _make_request(
        "preempted", num_tokens=1000, arrival_time=now - 5, num_preemptions=1
    )
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 10)
    s = _make_scheduler([r_preempted, r_warm], {"preempted": 0, "warm": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order == ["preempted", "warm"]


def test_window_bounds_evaluation():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 15)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 10)
    r_outside = _make_request("outside", num_tokens=1000, arrival_time=now - 5)
    # window = 2, so r_outside is beyond the inspection window
    s = _make_scheduler(
        [r1, r2, r_outside], {"r1": 100, "r2": 200, "outside": 999}, window=2
    )

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order[0] == "r2"  # r2 was warmest in window [r1, r2]


def test_single_or_empty_queue_is_noop():
    s = _make_scheduler([_make_request("single")], {"single": 500})
    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["single"]


def test_uses_num_computed_tokens_when_present():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, num_computed_tokens=900
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r2", "r1"]


def test_skip_reading_prefix_cache_or_caching_disabled():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, skip_reading_prefix_cache=True
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]

    s_disabled = _make_scheduler(
        [r1, _make_request("r3", num_tokens=1000, arrival_time=now - 5)],
        {"r1": 0, "r3": 900},
        enable_caching=False,
    )
    q_disabled = s_disabled._select_waiting_queue_for_scheduling()
    assert q_disabled is not None
    assert [r.request_id for r in q_disabled] == ["r1", "r3"]


def test_positive_prefix_cache_hit_limit_caps_warmth():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    # 900 tokens are cached, but only the first 100 may be read (as for a
    # prompt-scoring request), so 900 tokens are uncached against r1's 700.
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, prefix_cache_hit_limit=100
    )
    s = _make_scheduler([r1, r2], {"r1": 300, "r2": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]
    s.kv_cache_manager.coordinator.find_longest_cache_hit.assert_any_call(
        r2.block_hashes, 100
    )


def test_coordinator_failure_falls_back_to_fcfs():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 500}, raise_on_lookup=True)

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]
    assert s._paw_scoring_broken is True


# ----------------------------------------------------------------------------
# PrefixAwareScheduler on a real vLLM scheduler and KV cache manager, driven
# step by step with a pipelined (async) engine loop and a fake model runner.
#
# Every scheduled chunk is checked against what the worker would hold: each
# block a request reads before its chunk must hold KV of the same prompt prefix
# (same block hash), written by a step that ran before this one.


@pytest.fixture(autouse=True)
def _same_step_prefix_hits(monkeypatch):
    """The engine runs with the same-step prefix-hit patch; so do these tests."""
    apply_patch(monkeypatch)


BLOCK = 16
CHUNK = 64
BUDGET = 192


def make_scheduler(
    num_blocks: int = 4000,
    max_model_len: int = 2048,
    budget: int = BUDGET,
    max_num_seqs: int = 8,
    policy: str = "fcfs",
    prefix_caching: bool = True,
    compile_sizes: list[int] | None = None,
) -> PrefixAwareScheduler:
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        policy=policy,
        max_model_len=max_model_len,
        long_prefill_token_threshold=CHUNK,
        enable_chunked_prefill=True,
        async_scheduling=True,
        is_encoder_decoder=False,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=prefix_caching,
    )
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        device_config=DeviceConfig(device="cpu"),
    )
    if compile_sizes is not None:
        vllm_config.compilation_config.compile_sizes = compile_sizes
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    return PrefixAwareScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
        log_stats=True,
    )


def make_request(request_id: str, prompt: list[int], max_tokens: int = 1) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


@dataclass
class Run:
    computed: Counter = field(default_factory=Counter)
    first_token_step: dict = field(default_factory=dict)
    steps: int = 0
    reads_checked: int = 0


class Worker:
    """Block tables as the worker applies them, and the content of each block:
    the block hash of the prompt block written into it and the step that
    completed it."""

    def __init__(self):
        self.tables: dict[str, list[int]] = {}
        self.written: dict[int, tuple[int, object]] = {}

    def apply(self, out, step: int, requests: dict[str, Request], run: Run):
        for request_id in out.preempted_req_ids or ():
            self.tables.pop(request_id, None)
        starts = {}
        for new in out.scheduled_new_reqs:
            self.tables[new.req_id] = list(new.block_ids[0])
            starts[new.req_id] = new.num_computed_tokens
        cached = out.scheduled_cached_reqs
        for i, request_id in enumerate(cached.req_ids):
            block_ids = cached.new_block_ids[i]
            if block_ids is not None:
                self.tables[request_id].extend(block_ids[0])
            starts[request_id] = cached.num_computed_tokens[i]
        for request_id, num_tokens in out.num_scheduled_tokens.items():
            request = requests[request_id]
            start = starts[request_id]
            table = self.tables[request_id]
            for i in range(start // BLOCK):
                step_written, block_hash = self.written[table[i]]
                assert block_hash == request.block_hashes[i], (
                    f"{request_id} reads block {i} holding another prefix"
                )
                assert step_written < step, (
                    f"{request_id} at step {step} reads block {i} that step "
                    f"{step_written} writes"
                )
                run.reads_checked += 1
            end = start + num_tokens
            for i in range(start // BLOCK, end // BLOCK):
                if i < len(request.block_hashes):
                    self.written[table[i]] = (step, request.block_hashes[i])
            run.computed[request_id] += num_tokens


def model_output(out, requests: dict[str, Request], starts: dict) -> ModelRunnerOutput:
    req_ids = list(out.num_scheduled_tokens)
    sampled = []
    for request_id in req_ids:
        end = starts[request_id] + out.num_scheduled_tokens[request_id]
        sampled.append([7] if end >= requests[request_id].num_prompt_tokens else [])
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def run_engine(
    arrivals: dict[int, list[tuple[str, list[int]]]],
    max_steps: int = 2000,
    scheduler=None,
) -> Run:
    scheduler = scheduler or make_scheduler()
    worker = Worker()
    requests: dict[str, Request] = {}
    run = Run()
    in_flight = deque()
    step = 0
    last_arrival = max(arrivals)
    while step < max_steps and (
        step <= last_arrival or scheduler.has_requests() or in_flight
    ):
        for request_id, prompt in arrivals.get(step, []):
            requests[request_id] = make_request(request_id, prompt)
            scheduler.add_request(requests[request_id])
        out = scheduler.schedule()
        starts = {n.req_id: n.num_computed_tokens for n in out.scheduled_new_reqs}
        starts.update(
            zip(
                out.scheduled_cached_reqs.req_ids,
                out.scheduled_cached_reqs.num_computed_tokens,
            )
        )
        worker.apply(out, step, requests, run)
        in_flight.append((out, starts))
        if len(in_flight) == 2 or not out.num_scheduled_tokens:
            done, done_starts = in_flight.popleft()
            engine_outputs = scheduler.update_from_output(
                done, model_output(done, requests, done_starts)
            )
            for outputs in engine_outputs.values():
                for o in outputs.outputs:
                    if o.new_token_ids:
                        run.first_token_step.setdefault(o.request_id, step)
        step += 1
    run.steps = step
    assert set(run.first_token_step) == set(requests), "a request never finished"
    return run


def prompt(seed: int, num_tokens: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1, 30000) for _ in range(num_tokens)]


def sibling_arrivals():
    shared = prompt(1, 40 * BLOCK)
    return {
        0: [("leader", shared + prompt(2, 3 * BLOCK))],
        1: [("other", prompt(3, 30 * BLOCK))],
        2: [("follower", shared + prompt(4, 5 * BLOCK))],
    }


def tree_arrivals(seed: int):
    rng = random.Random(seed)
    arrivals: dict[int, list] = {}
    roots = [prompt(seed * 100 + i, rng.randrange(20, 80) * BLOCK) for i in range(4)]
    for n in range(24):
        root = rng.choice(roots)
        cut = rng.randrange(1, len(root) // BLOCK) * BLOCK
        tail = prompt(
            seed * 1000 + n, rng.randrange(1, 12) * BLOCK + rng.randrange(BLOCK)
        )
        arrivals.setdefault(rng.randrange(0, 60), []).append(
            (f"r{n}", root[:cut] + tail)
        )
    return arrivals


def test_read_check_fails_without_the_same_step_patch(monkeypatch):
    """The read check catches a request that reads a block its sibling writes
    in the same step, which the same-step prefix-hit patch prevents. The
    plugin applies the patch when the engine starts, so the lookup is
    unpatched after the scheduler is built."""
    scheduler = make_scheduler()
    monkeypatch.setattr(
        BlockPool, "get_cached_block", inspect.unwrap(BlockPool.get_cached_block)
    )
    with pytest.raises(AssertionError, match="that step"):
        run_engine(sibling_arrivals(), scheduler=scheduler)


# PrefixAwareScheduler with TPU_PREFIX_AWARE_SHORT_PROMPTS, driven one
# finished step at a time. A step of two chunks, so two running long prefills
# fill it; a prompt is short when it takes at most one full step from each.

CHUNKS_PER_STEP = 2
SHORT = CHUNKS_PER_STEP * CHUNKS_PER_STEP * CHUNK


def short_first_scheduler(
    monkeypatch,
    on: bool = True,
    budget: int = CHUNKS_PER_STEP * CHUNK,
    max_num_seqs: int = 8,
    short_step: bool = False,
    compile_sizes: tuple[int, ...] = (16, CHUNK, 2 * CHUNK, BUDGET),
    num_blocks: int = 4000,
    take_oldest: bool = False,
    hold: bool = False,
) -> PrefixAwareScheduler:
    monkeypatch.setenv(
        "TPU_PREFIX_AWARE_SHORT_PROMPTS",
        ("first-short-step" if short_step else "first") if on else "off",
    )
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "1" if hold else "0")
    monkeypatch.setenv(
        "TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK", "1" if take_oldest else "0"
    )
    return make_scheduler(
        budget=budget,
        max_num_seqs=max_num_seqs,
        compile_sizes=list(compile_sizes),
        num_blocks=num_blocks,
    )


def add(scheduler, request_id: str, num_tokens: int, first_token: int = 0):
    prompt = list(range(first_token, first_token + num_tokens))
    scheduler.add_request(make_request(request_id, prompt))


def step(scheduler) -> dict[str, int]:
    """Schedule one step and finish it at once; the tokens each request got."""
    out = scheduler.schedule()
    req_ids = list(out.num_scheduled_tokens)
    sampled = [[] if scheduler.requests[r].is_prefill_chunk else [7] for r in req_ids]
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
        ),
    )
    return dict(out.num_scheduled_tokens)


def two_long_prefills(scheduler):
    add(scheduler, "long1", 480, first_token=20_000)
    add(scheduler, "long2", 2000, first_token=30_000)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


def test_a_short_prompt_shares_the_step_with_two_long_prefills(monkeypatch):
    off = short_first_scheduler(monkeypatch, on=False)
    on = short_first_scheduler(monkeypatch)
    for scheduler in (off, on):
        two_long_prefills(scheduler)
        add(scheduler, "short", 55, first_token=50_000)
    assert step(off) == {"long1": CHUNK, "long2": CHUNK}
    assert step(on) == {"long1": CHUNK, "long2": CHUNK - 55, "short": 55}


@pytest.mark.parametrize(
    ("budget", "limit"), [(2 * CHUNK, SHORT), (3 * CHUNK, 3 * 3 * CHUNK)]
)
def test_a_prompt_is_short_when_it_fits_in_a_long_prefills_step_of_steps(
    monkeypatch, budget, limit
):
    scheduler = short_first_scheduler(monkeypatch, budget=budget)
    assert scheduler.short_prompt_tokens == limit
    assert short_first_scheduler(monkeypatch, on=False).short_prompt_tokens is None


@pytest.mark.parametrize("budget", [CHUNK // 2, CHUNK, CHUNK + CHUNK // 2])
def test_short_prompts_first_needs_a_step_of_two_chunks(monkeypatch, budget):
    with pytest.raises(NotImplementedError, match="--long-prefill-token-threshold"):
        short_first_scheduler(monkeypatch, budget=budget)


def test_short_prompts_first_needs_the_fcfs_policy(monkeypatch):
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", "first")
    with pytest.raises(NotImplementedError, match="FCFS"):
        make_scheduler(policy="priority")


def test_an_unknown_short_prompts_mode_is_refused(monkeypatch):
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", "sometimes")
    with pytest.raises(ValueError, match="sometimes"):
        make_scheduler()


@pytest.mark.parametrize("take_oldest", [False, True])
@pytest.mark.parametrize("short_step", [False, True])
def test_long_prefills_alone_keep_the_whole_budget(
    monkeypatch, short_step, take_oldest
):
    scheduler = short_first_scheduler(
        monkeypatch, short_step=short_step, take_oldest=take_oldest
    )
    two_long_prefills(scheduler)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


@pytest.mark.parametrize("take_oldest", [False, True])
@pytest.mark.parametrize("short_step", [False, True])
def test_a_waiting_long_prompt_gets_no_reservation(
    monkeypatch, short_step, take_oldest
):
    scheduler = short_first_scheduler(
        monkeypatch, short_step=short_step, take_oldest=take_oldest
    )
    two_long_prefills(scheduler)
    add(scheduler, "other", SHORT + 25, first_token=50_000)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


def test_a_short_prompt_keeps_its_chunks_after_its_first_step(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    two_long_prefills(scheduler)
    add(scheduler, "short", 2 * CHUNK + 60, first_token=50_000)
    assert step(scheduler) == {"long1": CHUNK, "short": CHUNK}
    assert step(scheduler) == {"long1": CHUNK, "short": CHUNK}
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK - 60, "short": 60}


def test_cached_tokens_do_not_count_toward_the_short_limit(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    add(scheduler, "warm", SHORT + 8 * BLOCK)
    while "warm" in scheduler.requests:
        step(scheduler)
    two_long_prefills(scheduler)
    add(scheduler, "turn", SHORT + 8 * BLOCK + 12)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK - 12, "turn": 12}


def test_blocks_the_last_step_cached_count_toward_the_short_limit(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    two_long_prefills(scheduler)
    add(scheduler, "warm", SHORT)
    while "warm" in scheduler.requests:
        step(scheduler)
    add(scheduler, "turn", SHORT + 200)
    assert step(scheduler) == {"long1": CHUNK, "turn": CHUNK}


def test_the_oldest_long_prefill_keeps_its_full_chunk(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    two_long_prefills(scheduler)
    for i in range(3):
        add(scheduler, f"s{i}", 47, first_token=50_000 + 100 * i)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK - 47, "s0": 47}


@pytest.mark.parametrize("short_step", [False, True])
def test_a_short_prompt_behind_a_short_prefill_takes_the_oldest_long_chunk(
    monkeypatch, short_step
):
    off = short_first_scheduler(monkeypatch, short_step=short_step)
    on = short_first_scheduler(monkeypatch, short_step=short_step, take_oldest=True)
    for scheduler in (off, on):
        two_long_prefills(scheduler)
        add(scheduler, "s1", 2 * CHUNK + 60, first_token=50_000)
        step(scheduler)
        add(scheduler, "s2", 31, first_token=60_000)
    assert step(off) == {"long1": CHUNK, "s1": CHUNK}
    assert step(on) == {"long1": CHUNK - 31, "s1": CHUNK, "s2": 31}


def test_waiting_short_prompts_take_the_oldest_long_chunk(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch, take_oldest=True)
    two_long_prefills(scheduler)
    for i in range(3):
        add(scheduler, f"s{i}", 47, first_token=50_000 + 100 * i)
    assert step(scheduler) == {"long1": 2 * CHUNK - 2 * 47, "s0": 47, "s1": 47}
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK - 47, "s2": 47}
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


def test_short_prompts_take_the_oldest_long_chunk_only_with_short_prompts_first(
    monkeypatch,
):
    with pytest.raises(NotImplementedError, match="short prompts first"):
        short_first_scheduler(monkeypatch, on=False, take_oldest=True)


def test_fewest_uncached_tokens_go_first(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    two_long_prefills(scheduler)
    add(scheduler, "big", 94, first_token=50_000)
    add(scheduler, "small", 31, first_token=60_000)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK - 31, "small": 31}


def test_a_preempted_short_prompt_gets_the_reservation_first(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    two_long_prefills(scheduler)
    add(scheduler, "preempted", 94, first_token=50_000)
    add(scheduler, "small", 31, first_token=60_000)
    scheduler.requests["preempted"].num_preemptions = 1
    assert step(scheduler) == {"long1": CHUNK, "preempted": CHUNK}


def test_a_long_prefill_resumed_a_step_later_stays_long(monkeypatch):
    """A preempted prefill keeps the uncached tokens it had at admission when
    it is resumed in a later step (vLLM resumes the requests it preempts
    itself no earlier than the next step), so the tokens it has left later
    on do not make it short."""
    scheduler = short_first_scheduler(monkeypatch)
    add(scheduler, "long1", 480, first_token=20_000)
    add(scheduler, "resumed", SHORT + 2 * CHUNK + 16, first_token=30_000)
    assert step(scheduler) == {"long1": CHUNK, "resumed": CHUNK}
    resumed = scheduler.requests["resumed"]
    scheduler.running.remove(resumed)
    scheduler._preempt_request(resumed, time.monotonic())
    scheduler._pause_state = PauseState.PAUSED_NEW
    assert step(scheduler) == {"long1": CHUNK}
    scheduler._pause_state = PauseState.UNPAUSED
    for _ in range(2):
        assert step(scheduler) == {"long1": CHUNK, "resumed": CHUNK}
    assert resumed.num_tokens - resumed.num_computed_tokens < SHORT
    add(scheduler, "short", 31, first_token=50_000)
    assert step(scheduler) == {"long1": CHUNK, "resumed": CHUNK - 31, "short": 31}


def test_a_failing_prefix_cache_lookup_raises_only_in_the_short_prompt_count(
    monkeypatch,
):
    """The short-prompt count raises on a failed lookup instead of counting
    the prompt as cold; admission ranking keeps its fallback to FCFS."""
    scheduler = short_first_scheduler(monkeypatch)
    add(scheduler, "r", 100)

    def fail(block_hashes, max_cache_hit_length):
        raise RuntimeError("lookup failed")

    coordinator = scheduler.kv_cache_manager.coordinator
    monkeypatch.setattr(coordinator, "find_longest_cache_hit", fail)
    with pytest.raises(RuntimeError, match="lookup failed"):
        scheduler._uncached_waiting_tokens(scheduler.requests["r"])
    assert scheduler._prefix_warmth(scheduler.requests["r"]) == 0
    assert scheduler._paw_scoring_broken is True


def test_a_paused_scheduler_reserves_nothing(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch)
    two_long_prefills(scheduler)
    add(scheduler, "short", 55, first_token=50_000)
    scheduler._pause_state = PauseState.PAUSED_NEW
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


def test_no_free_sequence_slot_means_no_reservation(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch, max_num_seqs=2)
    two_long_prefills(scheduler)
    add(scheduler, "short", 16, first_token=50_000)
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


@pytest.mark.parametrize("take_oldest", [False, True])
@pytest.mark.parametrize("short_step", [False, True])
def test_every_prompt_token_is_computed_once(monkeypatch, short_step, take_oldest):
    rng = random.Random(0)
    sizes = [2, 22, 59, CHUNK + 1, 156, SHORT, SHORT + 1, 937]
    prompts = {f"r{i}": rng.choice(sizes) for i in range(24)}
    scheduler = short_first_scheduler(
        monkeypatch,
        max_num_seqs=6,
        short_step=short_step,
        take_oldest=take_oldest,
    )
    computed = dict.fromkeys(prompts, 0)
    pending = list(prompts.items())
    for n in range(1000):
        if pending and n % 2 == 0:
            request_id, num_tokens = pending.pop(0)
            add(
                scheduler,
                request_id,
                num_tokens,
                first_token=10_000 * int(request_id[1:]),
            )
        # vLLM applies the chunk cap only beside another request.
        alone = sum(scheduler.get_request_counts()) == 1
        scheduled = step(scheduler)
        assert sum(scheduled.values()) <= 2 * CHUNK
        assert alone or all(tokens <= CHUNK for tokens in scheduled.values())
        for request_id, tokens in scheduled.items():
            computed[request_id] += tokens
        if not pending and not scheduler.requests:
            break
    assert computed == prompts
    scheduler.schedule()
    assert not scheduler._uncached_admitted
    assert not scheduler._uncached_by_request


@pytest.mark.parametrize("short_step", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_short_prompts_first_keeps_every_read_correct(monkeypatch, seed, short_step):
    """Every chunk short prompts first schedules reads blocks of its own
    prefix written by an earlier step, and every request finishes."""
    scheduler = short_first_scheduler(monkeypatch, budget=BUDGET, short_step=short_step)
    run = run_engine(tree_arrivals(seed), scheduler=scheduler)
    assert run.reads_checked > 0


def prefilled(scheduler, request_id: str) -> int:
    """Steps on until the request finishes; the prompt tokens it computed."""
    tokens = 0
    for _ in range(100):
        tokens += step(scheduler).get(request_id, 0)
        if request_id not in scheduler.requests:
            return tokens
    raise AssertionError(f"{request_id} did not finish")


def test_a_short_step_starts_a_short_prompt_in_one_chunk_of_tokens(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch, short_step=True)
    two_long_prefills(scheduler)
    add(scheduler, "short", 55, first_token=50_000)
    assert step(scheduler) == {"long1": CHUNK - 55, "short": 55}
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK}


def test_a_short_step_needs_room_for_a_waiting_short_prompt(monkeypatch):
    """While a short prefill's chunk fills the short step, a waiting short
    prompt cannot start in it, so the step keeps its full size."""
    scheduler = short_first_scheduler(monkeypatch, short_step=True)
    two_long_prefills(scheduler)
    add(scheduler, "s1", 2 * CHUNK + 60, first_token=50_000)
    assert step(scheduler) == {"s1": CHUNK}
    add(scheduler, "s2", 31, first_token=60_000)
    assert step(scheduler) == {"long1": CHUNK, "s1": CHUNK}
    assert step(scheduler) == {"long1": CHUNK, "long2": CHUNK - 60, "s1": 60}
    assert step(scheduler) == {"long1": CHUNK - 31, "s2": 31}


@pytest.mark.parametrize("short_step", [False, True])
def test_a_short_prompt_the_kv_cache_cannot_hold_does_not_stall_the_prefill(
    monkeypatch, short_step
):
    """35 blocks hold the long prompt's 34 and leave 3 once it has computed 32
    (alone, it takes the whole step: vLLM caps no lone prefill).
    The short prompt then needs 4, so it cannot start. A short step capping
    the long prefill at 0 for it would schedule nothing on every step: the
    prefill never reaches allocate_slots and frees no block."""
    scheduler = short_first_scheduler(monkeypatch, short_step=short_step, num_blocks=36)
    add(scheduler, "long", 34 * BLOCK, first_token=20_000)
    while scheduler.requests["long"].num_computed_tokens < 32 * BLOCK:
        assert step(scheduler) == {"long": 2 * CHUNK}
    add(scheduler, "short", CHUNK, first_token=50_000)
    assert prefilled(scheduler, "short") == CHUNK
    assert "long" not in scheduler.requests


def test_a_short_step_needs_a_running_long_prefill(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch, short_step=True)
    add(scheduler, "a", 31, first_token=10_000)
    add(scheduler, "b", 47, first_token=20_000)
    add(scheduler, "c", 94, first_token=30_000)
    assert sum(step(scheduler).values()) == 2 * CHUNK


def test_a_decoding_request_keeps_the_full_step(monkeypatch):
    scheduler = short_first_scheduler(monkeypatch, short_step=True)
    scheduler.add_request(make_request("decoder", list(range(16)), max_tokens=50))
    step(scheduler)
    add(scheduler, "long1", 480, first_token=20_000)
    add(scheduler, "long2", 2000, first_token=30_000)
    step(scheduler)
    add(scheduler, "short", 55, first_token=50_000)
    scheduled = step(scheduler)
    assert "short" in scheduled
    assert sum(scheduled.values()) == 2 * CHUNK


@pytest.mark.parametrize(
    "compile_sizes, short_step",
    [((16, 32, 96, 128), 96), ((16, CHUNK, 128), CHUNK)],
)
def test_the_short_step_is_the_smallest_compiled_size_for_a_chunk(
    monkeypatch, compile_sizes, short_step
):
    scheduler = short_first_scheduler(
        monkeypatch, short_step=True, compile_sizes=compile_sizes
    )
    assert scheduler.short_step_tokens == short_step
    assert short_first_scheduler(monkeypatch).short_step_tokens is None


@pytest.mark.parametrize("compile_sizes", [(16, 32), (16, 32, 2 * CHUNK)])
def test_a_short_step_needs_a_compiled_size_below_the_full_step(
    monkeypatch, compile_sizes
):
    with pytest.raises(NotImplementedError, match="compile_sizes"):
        short_first_scheduler(monkeypatch, short_step=True, compile_sizes=compile_sizes)


# The shared-prefix hold (TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX): a waiting prompt
# whose first uncached block a prefill has still to compute waits for it.


def test_a_held_prompt_is_not_promoted():
    """Warmest-first skips a prompt the hold keeps waiting, so the warmest
    prompt the step can admit goes first."""
    now = time.time()
    first = _make_request("first", num_tokens=1000, arrival_time=now - 10)
    held = _make_request("held", num_tokens=1000, arrival_time=now - 5)
    warm = _make_request("warm", num_tokens=1000, arrival_time=now - 1)
    s = _make_scheduler([first, held, warm], {"held": 900, "warm": 500})
    s._held = {"held"}
    s._promote_warmest(s.waiting)
    assert [r.request_id for r in s.waiting] == ["warm", "first", "held"]


def parent_and_child(scheduler):
    """A running parent prefill and a waiting child that extends its prompt by
    one block; alone, the parent takes the whole step."""
    add(scheduler, "parent", 40 * BLOCK)
    assert step(scheduler) == {"parent": 2 * CHUNK}
    add(scheduler, "child", 41 * BLOCK)


@pytest.mark.parametrize("short_first", [False, True])
def test_a_prompt_sharing_a_running_prefix_waits_for_it(monkeypatch, short_first):
    off = short_first_scheduler(monkeypatch, on=short_first, hold=False)
    on = short_first_scheduler(monkeypatch, on=short_first, hold=True)
    for scheduler in (off, on):
        parent_and_child(scheduler)
    assert step(off) == {"parent": CHUNK, "child": CHUNK}
    assert step(on) == {"parent": CHUNK}
    assert prefilled(off, "child") + CHUNK > BLOCK
    assert prefilled(on, "child") == BLOCK


@pytest.mark.parametrize("short_first", [False, True])
def test_siblings_admitted_in_one_step_compute_their_prefix_once(
    monkeypatch, short_first
):
    """vLLM admits both siblings in one pass, before either is running; the
    later one waits for the blocks the first computes."""
    computed = {}
    for hold in (False, True):
        scheduler = short_first_scheduler(monkeypatch, on=short_first, hold=hold)
        add(scheduler, "first", 40 * BLOCK)
        add(scheduler, "second", 41 * BLOCK)
        scheduled = step(scheduler)
        assert scheduled["first"] == CHUNK
        assert ("second" in scheduled) is not hold
        computed[hold] = scheduled.get("second", 0) + prefilled(scheduler, "second")
    assert computed == {False: 41 * BLOCK, True: BLOCK}


def test_a_held_sibling_computes_only_its_own_blocks(monkeypatch):
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "0")
    off = run_engine(sibling_arrivals())
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "1")
    on = run_engine(sibling_arrivals())
    assert off.computed["follower"] > 5 * BLOCK
    assert on.computed["follower"] == 5 * BLOCK
    assert on.computed["leader"] == off.computed["leader"]
    assert on.reads_checked > 0


@pytest.mark.parametrize("short_first", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_the_hold_keeps_every_read_correct_and_computes_less(
    monkeypatch, seed, short_first
):
    """Every request finishes, every chunk reads blocks of its own prefix
    written by an earlier step, and no prompt token is computed more often
    than without the hold."""
    off = short_first_scheduler(monkeypatch, on=short_first, budget=BUDGET)
    run_off = run_engine(tree_arrivals(seed), scheduler=off)
    on = short_first_scheduler(monkeypatch, on=short_first, budget=BUDGET, hold=True)
    run_on = run_engine(tree_arrivals(seed), scheduler=on)
    assert run_on.reads_checked > 0
    assert sum(run_on.computed.values()) <= sum(run_off.computed.values())
    assert not on._uncached_by_request


def test_a_long_prefill_a_prompt_waits_for_keeps_its_full_chunk(monkeypatch):
    """long2 is the prefill the child waits for, so a short prompt does not
    take its chunk; without the hold it would."""
    off = short_first_scheduler(monkeypatch)
    on = short_first_scheduler(monkeypatch, hold=True)
    for scheduler in (off, on):
        two_long_prefills(scheduler)
        add(scheduler, "child", 2000 + BLOCK, first_token=30_000)
        add(scheduler, "short", 31, first_token=50_000)
    assert step(off) == {"long1": CHUNK, "long2": CHUNK - 31, "short": 31}
    assert step(on) == {"long1": CHUNK, "long2": CHUNK}


@pytest.mark.parametrize(
    "status, hit_limit, held",
    [
        (RequestStatus.WAITING, None, True),
        (RequestStatus.PREEMPTED, None, False),
        (RequestStatus.WAITING, 0, False),
    ],
)
def test_only_a_new_prompt_that_reads_the_cache_waits(
    monkeypatch, status, hit_limit, held
):
    scheduler = short_first_scheduler(monkeypatch, hold=True)
    parent_and_child(scheduler)
    child = scheduler.requests["child"]
    child.status = status
    child.prefix_cache_hit_limit = hit_limit
    carrier = scheduler._carrier_of(child, list(scheduler.running))
    assert carrier == ("parent" if held else None)


def test_the_hold_needs_prefix_caching(monkeypatch):
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "1")
    with pytest.raises(NotImplementedError, match="--enable-prefix-caching"):
        make_scheduler(prefix_caching=False)


# The long-prefill cap (TPU_PREFIX_AWARE_MAX_LONG_RUNNING): long prefills run
# shortest first, N at a time; shorter prompts bypass them.

LONG = 2 * CHUNK


def capped_scheduler(monkeypatch, cap: int = 1, **kwargs) -> PrefixAwareScheduler:
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", str(cap))
    monkeypatch.setenv("TPU_PREFIX_AWARE_LONG_TOKENS", str(LONG))
    return short_first_scheduler(monkeypatch, **kwargs)


def giants_then_a_turn(scheduler, giant2_admitted: bool):
    """Two giant prefills arrive one step apart, then a shorter long turn."""
    add(scheduler, "giant1", 2000, first_token=20_000)
    assert step(scheduler) == {"giant1": 2 * CHUNK}
    add(scheduler, "giant2", 1500, first_token=40_000)
    assert step(scheduler) == (
        {"giant1": CHUNK, "giant2": CHUNK}
        if giant2_admitted
        # The running giant fills the step while only longer prompts wait.
        else {"giant1": 2 * CHUNK}
    )
    add(scheduler, "turn", 6 * CHUNK, first_token=60_000)


def finish_order(scheduler) -> list[str]:
    order = []
    for _ in range(200):
        step(scheduler)
        order += [
            r
            for r in ("giant1", "giant2", "turn")
            if r not in scheduler.requests and r not in order
        ]
        if len(order) == 3:
            return order
    raise AssertionError("a request did not finish")


@pytest.mark.parametrize("short_first", [False, True])
def test_long_prefills_run_one_at_a_time_shortest_first(monkeypatch, short_first):
    """Without the cap both giants run and the turn admitted after them waits
    for one to end; with it the turn runs before the second giant."""
    off = capped_scheduler(monkeypatch, cap=0, on=short_first)
    giants_then_a_turn(off, giant2_admitted=True)
    on = capped_scheduler(monkeypatch, on=short_first)
    giants_then_a_turn(on, giant2_admitted=False)
    assert finish_order(off)[-1] == "turn"
    assert finish_order(on) == ["giant1", "turn", "giant2"]


def test_a_shorter_prompt_bypasses_a_running_long_prefill(monkeypatch):
    scheduler = capped_scheduler(monkeypatch, on=False)
    giants_then_a_turn(scheduler, giant2_admitted=False)
    add(scheduler, "warm", LONG, first_token=80_000)
    assert step(scheduler) == {"giant1": CHUNK, "warm": CHUNK}


def test_the_next_long_prefill_starts_once_the_running_one_is_nearly_done(
    monkeypatch,
):
    """A long prefill frees its place when it has at most LONG prompt tokens
    left, so the next one starts beside its last chunks."""
    scheduler = capped_scheduler(monkeypatch, on=False)
    add(scheduler, "first", 4 * CHUNK + CHUNK // 2, first_token=20_000)
    add(scheduler, "second", 6 * CHUNK, first_token=40_000)
    assert step(scheduler) == {"first": 2 * CHUNK}
    assert step(scheduler) == {"first": 2 * CHUNK}
    assert step(scheduler) == {"first": CHUNK // 2, "second": 2 * CHUNK - CHUNK // 2}


@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("short_first", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_the_cap_keeps_every_read_correct(monkeypatch, seed, short_first, hold):
    """Every request finishes and every chunk reads blocks of its own prefix
    written by an earlier step."""
    scheduler = capped_scheduler(monkeypatch, on=short_first, budget=BUDGET, hold=hold)
    run = run_engine(tree_arrivals(seed), scheduler=scheduler)
    assert run.reads_checked > 0
    assert not scheduler._uncached_admitted


@pytest.mark.parametrize("short_first", [False, True])
def test_every_prompt_token_is_computed_once_under_the_cap(monkeypatch, short_first):
    rng = random.Random(1)
    sizes = [2, 59, CHUNK + 1, LONG, LONG + 1, 600, 937]
    prompts = {f"r{i}": rng.choice(sizes) for i in range(24)}
    scheduler = capped_scheduler(monkeypatch, on=short_first, max_num_seqs=6)
    computed = dict.fromkeys(prompts, 0)
    pending = list(prompts.items())
    for n in range(2000):
        if pending and n % 2 == 0:
            request_id, num_tokens = pending.pop(0)
            add(
                scheduler,
                request_id,
                num_tokens,
                first_token=10_000 * int(request_id[1:]),
            )
        scheduled = step(scheduler)
        assert sum(scheduled.values()) <= 2 * CHUNK
        running_long = [
            r
            for r in scheduler.running
            if r.num_prompt_tokens - r.num_computed_tokens > LONG
        ]
        assert len(running_long) <= 1
        for request_id, tokens in scheduled.items():
            computed[request_id] += tokens
        if not pending and not scheduler.requests:
            break
    assert computed == prompts


@pytest.mark.parametrize("tier_holds_turn", [False, True])
def test_a_long_turn_the_offload_tier_holds_bypasses_the_cap(
    monkeypatch, tier_holds_turn
):
    """A turn whose prompt the offload tier holds needs little compute, so it
    starts beside the running giant instead of waiting behind it."""
    scheduler = capped_scheduler(monkeypatch, on=False)
    giants_then_a_turn(scheduler, giant2_admitted=False)
    turn = scheduler.requests["turn"]
    held = (
        {make_offload_key(h, 0) for h in turn.block_hashes}
        if tier_holds_turn
        else set()
    )

    def probe_warm_chunks(keys):
        warm = 0
        for key in keys:
            if key not in held:
                break
            warm += 1
        return warm

    group = SimpleNamespace(
        tokens_per_chunk=BLOCK, hashes_per_chunk=1, group_idx=0, is_eagle_group=False
    )
    tier = SimpleNamespace(
        config=SimpleNamespace(kv_group_configs=[group]),
        _raiden_manager=SimpleNamespace(probe_warm_chunks=probe_warm_chunks),
    )
    monkeypatch.setattr(scheduler, "_offload_scheduler", lambda: tier)
    expected = (
        {"giant1": CHUNK, "turn": CHUNK} if tier_holds_turn else {"giant1": 2 * CHUNK}
    )
    assert step(scheduler) == expected
