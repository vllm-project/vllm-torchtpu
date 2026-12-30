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

import json
import random
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from types import SimpleNamespace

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
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import envs
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

BLOCK = 16
STEP_BUDGET = 4096
LONG_TOKENS = 8192

init_none_hash(sha256)
_HASHER = get_request_block_hasher(BLOCK, sha256)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama-paw-long")
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_hidden_layers": 1,
                "vocab_size": 32000,
                "max_position_embeddings": 262144,
                "torch_dtype": "bfloat16",
            }
        )
    )
    return str(path)


def _make_scheduler(
    model_dir: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_long_running: int = 0,
    long_tokens: int = LONG_TOKENS,
    step_fill: bool = False,
    short_prompts: str = "off",
    hold: bool = False,
    follow: bool = False,
    take_oldest: bool = False,
    tier_warmth: bool = False,
    max_wait_s: float = 0.0,
    budget: int = STEP_BUDGET,
    chunk: int = 2048,
    max_num_seqs: int = 16,
    num_blocks: int = 30_000,
    max_model_len: int = 262144,
    policy: str = "fcfs",
    compile_sizes: list[int] | None = None,
) -> PrefixAwareScheduler:
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", str(max_long_running))
    monkeypatch.setenv("TPU_PREFIX_AWARE_LONG_TOKENS", str(long_tokens))
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1" if step_fill else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", short_prompts)
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "1" if hold else "0")
    monkeypatch.setenv("VLLM_TPU_FOLLOW_SHARED_PREFIX", "1" if follow else "0")
    monkeypatch.setenv(
        "TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK", "1" if take_oldest else "0"
    )
    monkeypatch.setenv("TPU_PREFIX_AWARE_TIER_WARMTH", "1" if tier_warmth else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_WAIT_S", str(max_wait_s))

    model_config = ModelConfig(
        model=model_dir,
        dtype="bfloat16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        policy=policy,
        max_model_len=max_model_len,
        long_prefill_token_threshold=chunk,
        enable_chunked_prefill=True,
        async_scheduling=True,
        is_encoder_decoder=False,
    )
    cache_config = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        device_config=DeviceConfig(device="cpu"),
    )
    vllm_config.compilation_config.compile_sizes = (
        compile_sizes
        if compile_sizes is not None
        else [16, 512, 1024, 2048, STEP_BUDGET]
    )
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


def _prompt(seed: int, num_tokens: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1, 30_000) for _ in range(num_tokens)]


def _make_request(
    req_id: str,
    tokens: list[int],
    *,
    max_tokens: int = 1,
    arrival_time: float | None = None,
) -> Request:
    req = Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        block_hasher=_HASHER,
    )
    if arrival_time is not None:
        req.arrival_time = arrival_time
    return req


def _step_sync(scheduler: PrefixAwareScheduler) -> dict[str, int]:
    """Schedule one step and complete it synchronously; return scheduled tokens."""
    out = scheduler.schedule()
    req_ids = list(out.num_scheduled_tokens)
    sampled = [[] if scheduler.requests[r].is_prefill_chunk else [7] for r in req_ids]
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        ),
    )
    return dict(out.num_scheduled_tokens)


@dataclass
class EngineTrace:
    computed: Counter = field(default_factory=Counter)
    first_token_step: dict[str, int] = field(default_factory=dict)
    step_schedules: list[dict[str, int]] = field(default_factory=list)
    peak_running_prefills: int = 0
    peak_allocated_blocks: int = 0
    reads_checked: int = 0


class _BlockCheckWorker:
    def __init__(self) -> None:
        self.tables: dict[str, list[int]] = {}
        self.written: dict[int, tuple[int, object]] = {}

    def apply(
        self,
        out,
        step_idx: int,
        requests: dict[str, Request],
        trace: EngineTrace,
    ) -> None:
        for request_id in out.preempted_req_ids or ():
            self.tables.pop(request_id, None)
        starts: dict[str, int] = {}
        for new in out.scheduled_new_reqs:
            self.tables[new.req_id] = list(new.block_ids[0])
            starts[new.req_id] = new.num_computed_tokens
        cached = out.scheduled_cached_reqs
        for i, request_id in enumerate(cached.req_ids):
            block_ids = cached.new_block_ids[i]
            if request_id in cached.resumed_req_ids:
                self.tables[request_id] = list(block_ids[0])
            elif block_ids is not None:
                self.tables[request_id].extend(block_ids[0])
            starts[request_id] = cached.num_computed_tokens[i]
        for request_id, num_tokens in out.num_scheduled_tokens.items():
            request = requests[request_id]
            start = starts[request_id]
            table = self.tables[request_id]
            for i in range(start // BLOCK):
                step_written, block_hash = self.written[table[i]]
                assert block_hash == request.block_hashes[i]
                assert step_written < step_idx
                trace.reads_checked += 1
            end = start + num_tokens
            for i in range(start // BLOCK, end // BLOCK):
                if i < len(request.block_hashes):
                    self.written[table[i]] = (step_idx, request.block_hashes[i])
            trace.computed[request_id] += num_tokens


def _run_pipelined(
    scheduler: PrefixAwareScheduler,
    arrivals: dict[int, list[Request]],
    *,
    max_steps: int = 1000,
) -> EngineTrace:
    worker = _BlockCheckWorker()
    requests: dict[str, Request] = {}
    trace = EngineTrace()
    in_flight: deque = deque()
    step_idx = 0
    last_arrival = max(arrivals) if arrivals else 0
    total_blocks = scheduler.cache_config.num_gpu_blocks

    while step_idx < max_steps and (
        step_idx <= last_arrival or scheduler.has_requests() or in_flight
    ):
        for req in arrivals.get(step_idx, []):
            requests[req.request_id] = req
            scheduler.add_request(req)
        out = scheduler.schedule()
        trace.step_schedules.append(dict(out.num_scheduled_tokens))
        running_prefills = sum(
            1
            for r in scheduler.running
            if r.num_computed_tokens - out.num_scheduled_tokens.get(r.request_id, 0)
            < r.num_prompt_tokens
        )
        trace.peak_running_prefills = max(trace.peak_running_prefills, running_prefills)
        used_blocks = (
            total_blocks - scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        )
        trace.peak_allocated_blocks = max(trace.peak_allocated_blocks, used_blocks)

        starts = {n.req_id: n.num_computed_tokens for n in out.scheduled_new_reqs}
        starts.update(
            zip(
                out.scheduled_cached_reqs.req_ids,
                out.scheduled_cached_reqs.num_computed_tokens,
            )
        )
        worker.apply(out, step_idx, requests, trace)
        in_flight.append((out, starts))
        if len(in_flight) == 2 or not out.num_scheduled_tokens:
            done, done_starts = in_flight.popleft()
            req_ids = list(done.num_scheduled_tokens)
            sampled = [
                [7]
                if done_starts[r] + done.num_scheduled_tokens[r]
                >= requests[r].num_prompt_tokens
                else []
                for r in req_ids
            ]
            engine_outputs = scheduler.update_from_output(
                done,
                ModelRunnerOutput(
                    req_ids=req_ids,
                    req_id_to_index={r: i for i, r in enumerate(req_ids)},
                    sampled_token_ids=sampled,
                ),
            )
            for outputs in engine_outputs.values():
                for o in outputs.outputs:
                    if o.new_token_ids:
                        trace.first_token_step.setdefault(o.request_id, step_idx)
        step_idx += 1

    assert set(trace.first_token_step) == set(requests)
    return trace


# ---------------------------------------------------------------------------
# 1. Default-off & env knob tests
# ---------------------------------------------------------------------------


def test_env_defaults_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", raising=False)
    monkeypatch.delenv("TPU_PREFIX_AWARE_LONG_TOKENS", raising=False)
    monkeypatch.delenv("TPU_PREFIX_AWARE_STEP_FILL", raising=False)
    assert envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING == 0
    assert envs.TPU_PREFIX_AWARE_LONG_TOKENS == 8192
    assert envs.TPU_PREFIX_AWARE_STEP_FILL is False

    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", "1")
    monkeypatch.setenv("TPU_PREFIX_AWARE_LONG_TOKENS", "4096")
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1")
    assert envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING == 1
    assert envs.TPU_PREFIX_AWARE_LONG_TOKENS == 4096
    assert envs.TPU_PREFIX_AWARE_STEP_FILL is True


def test_max_long_running_requires_fcfs_policy(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(NotImplementedError, match="FCFS"):
        _make_scheduler(model_dir, monkeypatch, max_long_running=1, policy="priority")


def test_default_off_exact_parity(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = _prompt(10, 12_000)

    def build_arrivals() -> dict[int, list[Request]]:
        return {
            0: [
                _make_request("l0", _prompt(1, 20_000)),
                _make_request("l1", shared + _prompt(2, 10_000)),
                _make_request("s0", _prompt(3, 1500)),
            ],
            2: [
                _make_request("warm", shared + _prompt(4, 1200)),
                _make_request("l2", _prompt(5, 16_000)),
            ],
        }

    sched_a = _make_scheduler(model_dir, monkeypatch, max_long_running=0)
    sched_b = _make_scheduler(model_dir, monkeypatch, max_long_running=0)
    # Bypass the max_long_running branch completely on sched_b as baseline ref
    sched_b._hold_excess_long_prompts = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("should not be called when max_long_running == 0")
    )

    trace_a = _run_pipelined(sched_a, build_arrivals())
    trace_b = _run_pipelined(sched_b, build_arrivals())
    assert trace_a.step_schedules == trace_b.step_schedules
    assert trace_a.first_token_step == trace_b.first_token_step
    assert trace_a.computed == trace_b.computed


# ---------------------------------------------------------------------------
# 2. Serializing 4 long (32K uncached) prefills: ~2.5x+ lower mean TTFT step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [512, 640])
def test_max_long_running_one_serializes_four_32k_prefills(
    model_dir: str, monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    def run(cap: int) -> tuple[list[int], int]:
        sched = _make_scheduler(
            model_dir,
            monkeypatch,
            max_long_running=cap,
            budget=STEP_BUDGET,
            chunk=chunk,
            max_num_seqs=16,
        )
        for i in range(4):
            sched.add_request(_make_request(f"L{i}", _prompt(100 + i, 32_768)))
        done_step: dict[str, int] = {}
        max_concurrent_long = 0
        step_idx = 0
        while sched.has_requests():
            step_idx += 1
            scheduled = _step_sync(sched)
            active_in_step = len(scheduled)
            max_concurrent_long = max(max_concurrent_long, active_in_step)
            for rid in ("L0", "L1", "L2", "L3"):
                if rid not in sched.requests and rid not in done_step:
                    done_step[rid] = step_idx
        return [done_step[f"L{i}"] for i in range(4)], max_concurrent_long

    rr_steps, rr_conc = run(0)
    ser_steps, ser_conc = run(1)

    assert rr_conc == 4
    assert ser_conc == 1
    assert ser_steps == [8, 16, 24, 32]
    rr_mean = sum(rr_steps) / len(rr_steps)
    ser_mean = sum(ser_steps) / len(ser_steps)
    assert ser_mean == 20.0
    # At chunk=640: 52.0 / 20.0 = 2.6x drop; at chunk=512: 64.0 / 20.0 = 3.2x drop.
    assert rr_mean / ser_mean >= 2.5


def test_max_long_running_bounds_peak_concurrent_prefills_and_hbm_blocks(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def arrivals() -> dict[int, list[Request]]:
        return {0: [_make_request(f"L{i}", _prompt(200 + i, 32_768)) for i in range(8)]}

    sched_rr = _make_scheduler(
        model_dir, monkeypatch, max_long_running=0, chunk=512, max_num_seqs=16
    )
    sched_cap1 = _make_scheduler(
        model_dir, monkeypatch, max_long_running=1, chunk=512, max_num_seqs=16
    )
    sched_cap2 = _make_scheduler(
        model_dir, monkeypatch, max_long_running=2, chunk=512, max_num_seqs=16
    )

    tr_rr = _run_pipelined(sched_rr, arrivals())
    tr_c1 = _run_pipelined(sched_cap1, arrivals())
    tr_c2 = _run_pipelined(sched_cap2, arrivals())

    assert tr_rr.peak_running_prefills == 8
    assert tr_c1.peak_running_prefills == 1
    assert tr_c2.peak_running_prefills == 2
    assert sum(tr_c1.first_token_step.values()) < sum(tr_rr.first_token_step.values())


# ---------------------------------------------------------------------------
# 3. Short (<= 2048) & medium (<= 8192) warm turns bypass queued long prefills
# ---------------------------------------------------------------------------


def test_short_and_medium_warm_turns_bypass_queued_and_aged_long_prefills(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        max_wait_s=30.0,
        chunk=2048,
        budget=STEP_BUDGET,
    )
    # Warm a 24,576-token prefix in HBM first.
    warm_prefix = _prompt(300, 24_576)
    sched.add_request(_make_request("seed_warm", warm_prefix))
    while sched.has_requests():
        _step_sync(sched)

    now = time.time()
    # Enqueue 4 cold 32K long prefills, with L1..L3 already aged past MAX_WAIT_S!
    sched.add_request(_make_request("L0", _prompt(301, 32_768), arrival_time=now - 100))
    for i in (1, 2, 3):
        sched.add_request(
            _make_request(f"L{i}", _prompt(301 + i, 32_768), arrival_time=now - 90 + i)
        )

    # Step 1: only L0 starts (4096 tokens, since no short prompt is waiting yet).
    assert _step_sync(sched) == {"L0": 4096}

    # Now enqueue a short warm turn (2048 uncached <= 8192) and an exact-boundary
    # medium warm turn (8192 uncached <= 8192), arriving much later than aged L1..L3.
    sched.add_request(
        _make_request(
            "short_warm",
            warm_prefix + _prompt(401, 2048),
            arrival_time=now,
        )
    )
    sched.add_request(
        _make_request(
            "medium_warm",
            warm_prefix + _prompt(402, 8192),
            arrival_time=now + 1.0,
        )
    )

    # Step 2: short_warm (2048 uncached) bypasses L1..L3 immediately beside L0!
    s2 = _step_sync(sched)
    assert s2 == {"L0": 2048, "short_warm": 2048}
    assert "short_warm" not in sched.requests  # finished in 1 step!
    assert all(f"L{i}" in [r.request_id for r in sched.waiting] for i in (1, 2, 3))

    # Steps 3..6: medium_warm (8192 uncached) also bypasses L1..L3 beside L0!
    for _ in range(4):
        st = _step_sync(sched)
        assert set(st) == {"L0", "medium_warm"}
        assert all(f"L{i}" not in st for i in (1, 2, 3))
    assert "medium_warm" not in sched.requests  # finished before L1..L3 even started!


@pytest.mark.parametrize("short_mode", ["off", "first", "first-short-step"])
def test_tier_warmth_admits_offload_warm_turns_and_initiates_async_kv_load(
    model_dir: str, monkeypatch: pytest.MonkeyPatch, short_mode: str
) -> None:
    from vllm.v1.outputs import KVConnectorOutput

    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        short_prompts=short_mode,
        take_oldest=(short_mode == "first"),
        tier_warmth=True,
        chunk=2048,
        budget=STEP_BUDGET,
        compile_sizes=[16, 2048, STEP_BUDGET],
    )
    # Attach a fake Raiden offload connector:
    # - `tier_short`: 40,960 prompt tokens with 9 chunks (36,864 tokens) warm in CPU
    #   tier -> 4,096 uncached tokens (<= 8,192: warm short continuation turn!)
    # - `tier_long`: 40,960 prompt tokens with 6 chunks (24,576 tokens) warm in CPU
    #   tier -> 16,384 uncached tokens (> 8,192: still long, warmer than 40,960 cold)
    tier_short = _make_request("tier_short", _prompt(500, 40_960))
    tier_long = _make_request("tier_long", _prompt(501, 40_960))
    cold_long = _make_request("cold_long", _prompt(502, 40_960))
    hashes_per_chunk = 4096 // BLOCK
    warm_keys = {
        make_offload_key(tier_short.block_hashes[(c + 1) * hashes_per_chunk - 1], 0)
        for c in range(9)
    } | {
        make_offload_key(tier_long.block_hashes[(c + 1) * hashes_per_chunk - 1], 0)
        for c in range(6)
    }

    class _FakeManager:
        def probe_warm_chunks(self, keys):
            n = 0
            for k in keys:
                if k not in warm_keys:
                    break
                n += 1
            return n

    class _FakeAsyncOffloadConnector:
        supports_divergent_local_hybrid_hits = False
        requires_kv_delivery = False

        def __init__(self, offload_sched):
            self.connector_scheduler = offload_sched

        def on_new_request(self, request: Request) -> None:
            pass

        def get_num_new_matched_tokens(
            self, request: Request, num_computed_tokens: int
        ) -> tuple[int, bool]:
            if request.request_id == "tier_short":
                return 36_864 - num_computed_tokens, True
            if request.request_id == "tier_long":
                return 24_576 - num_computed_tokens, True
            return 0, False

        def update_state_after_alloc(
            self, request: Request, blocks, num_external_tokens: int
        ) -> None:
            pass

        def build_connector_meta(self, scheduler_output):
            return None

        def update_connector_output(self, connector_output) -> None:
            pass

        def has_pending_push_work(self) -> bool:
            return False

        def get_kv_connector_stats(self):
            return None

        def take_events(self):
            return ()

        def request_finished(self, request: Request, block_ids):
            return False, None

        def request_finished_all_groups(self, request: Request, block_ids):
            return False, None

    group = SimpleNamespace(
        group_idx=0,
        tokens_per_chunk=4096,
        hashes_per_chunk=hashes_per_chunk,
        is_eagle_group=False,
    )
    offload_sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    offload_sched._raiden_manager = _FakeManager()
    offload_sched.config = SimpleNamespace(kv_group_configs=[group])
    sched.connector = _FakeAsyncOffloadConnector(offload_sched)

    # Step 1: Start L0 (32K cold long prefill).
    sched.add_request(_make_request("L0", _prompt(503, 32_768)))
    assert _step_sync(sched) == {"L0": 4096}

    # Enqueue cold_long (40,960 uncached), tier_long (16,384 uncached > 8,192),
    # and tier_short (4,096 uncached <= 8,192).
    sched.add_request(cold_long)
    sched.add_request(tier_long)
    sched.add_request(tier_short)

    # Step 2: `tier_short` is classified as 4,096 uncached (<= 8,192), NOT withheld!
    # It immediately initiates its async CPU->HBM KV load (entering `skipped_waiting`
    # as WAITING_FOR_REMOTE_KVS), while `tier_long` and `cold_long` remain withheld!
    out2 = sched.schedule()
    assert tier_short.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert tier_short.num_computed_tokens == 36_864
    assert [r.request_id for r in sched.skipped_waiting] == ["tier_short"]
    assert [r.request_id for r in sched.waiting] == ["cold_long", "tier_long"]
    # Even when `first-short-step` scheduled 0 forward tokens on Step 2 because
    # `tier_short` initiated an async DMA, `_skip_short_prompts` MUST stay False!
    assert sched._skip_short_prompts is False

    # Complete Step 2 and signal that `tier_short`'s async CPU->HBM load finished!
    req_ids_2 = list(out2.num_scheduled_tokens)
    sched.update_from_output(
        out2,
        ModelRunnerOutput(
            req_ids=req_ids_2,
            req_id_to_index={r: i for i, r in enumerate(req_ids_2)},
            sampled_token_ids=[[] for _ in req_ids_2],
            kv_connector_output=KVConnectorOutput(finished_recving={"tier_short"}),
        ),
    )
    assert "tier_short" in sched.finished_recving_kv_req_ids

    # Steps 3 & 4: `tier_short` in `skipped_waiting` reserves short-prompt budget and
    # runs its 2 x 2,048 remaining uncached tokens immediately beside L0!
    s3 = _step_sync(sched)
    assert s3["tier_short"] == 2048
    assert "cold_long" not in s3 and "tier_long" not in s3
    s4 = _step_sync(sched)
    assert s4["tier_short"] == 2048
    assert "tier_short" not in sched.requests  # finished in 2 chunks!

    # Once L0 drops to <= 8,192 remaining tokens, `tier_long` (16,384 uncached) ranks
    # ahead of `cold_long` (40,960 uncached) via tier warmth and starts its DMA first!
    while tier_long.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        st = _step_sync(sched)
        assert "cold_long" not in st
    assert cold_long.status == RequestStatus.WAITING


def test_tier_warmth_disabled_falls_back_to_hbm_only_and_edge_cases(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched_off = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        tier_warmth=False,
        chunk=2048,
        budget=STEP_BUDGET,
    )
    req = _make_request("tier_only", _prompt(510, 40_960))
    hashes_per_chunk = 4096 // BLOCK
    warm_keys = {
        make_offload_key(req.block_hashes[(c + 1) * hashes_per_chunk - 1], 0)
        for c in range(9)
    }
    group = SimpleNamespace(
        group_idx=0,
        tokens_per_chunk=4096,
        hashes_per_chunk=hashes_per_chunk,
        is_eagle_group=False,
    )
    offload_sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    offload_sched._raiden_manager = SimpleNamespace(
        probe_warm_chunks=lambda keys: sum(1 for k in keys if k in warm_keys)
    )
    offload_sched.config = SimpleNamespace(kv_group_configs=[group])
    sched_off._tier_resolved = True
    sched_off._tier_scheduler = offload_sched
    assert sched_off._look_up_uncached(req) == 40_960

    # With tier_warmth=True: skip_reading_prefix_cache and preempted output tokens
    # are handled cleanly.
    sched_on = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        tier_warmth=True,
        chunk=2048,
        budget=STEP_BUDGET,
    )
    sched_on._tier_resolved = True
    sched_on._tier_scheduler = offload_sched
    assert sched_on._look_up_uncached(req) == 4096

    req_skip = _make_request("skip_cache", list(req.prompt_token_ids))
    req_skip.skip_reading_prefix_cache = True
    assert sched_on._look_up_uncached(req_skip) == 40_960

    req_preempted = _make_request(
        "preempted_out", list(req.prompt_token_ids), max_tokens=8
    )
    req_preempted.append_output_token_ids([11, 12, 13])
    req_preempted.status = RequestStatus.PREEMPTED
    # Prompt has 40,960 tokens; 36,864 warm in tier -> 4,096 uncached prompt tokens,
    # while total uncached tokens including 3 output tokens is 4,099.
    assert sched_on._uncached_prompt_waiting_tokens(req_preempted) == 4096
    assert sched_on._uncached_waiting_tokens(req_preempted) == 4099


def test_remaining_token_slot_release_frees_slot_early_without_shrinking_chunk(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # L0 = 14,000 tokens with long_tokens = 8,192, step_fill = False, chunk = 512:
    # - Step 1: L0 computes 4,096 -> 9,904 remaining (> 8,192, still holds long slot).
    # - Step 2: L0 computes 4,096 -> 5,808 remaining (<= 8,192, releases slot early!).
    # - Step 3: Even though L0 released its long slot, _has_non_long_prefill_work()
    #   sees L0 was admitted as long, so L0 keeps its full 4,096 chunk -> 1,712 left.
    # - Step 4: L0 finishes its 1,712 tail AND L1 takes 2,384 tokens in Step 4 even
    #   with step_fill=False!
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        step_fill=False,
        chunk=512,
        budget=STEP_BUDGET,
    )
    sched.add_request(_make_request("L0", _prompt(550, 14_000)))
    sched.add_request(_make_request("L1", _prompt(551, 32_768)))
    sched.add_request(_make_request("L2", _prompt(552, 32_768)))

    assert _step_sync(sched) == {"L0": 4096}
    assert sched._is_long_running_prefill(sched.requests["L0"]) is True

    assert _step_sync(sched) == {"L0": 4096}
    # Remaining = 14,000 - 8,192 = 5,808 <= 8,192 -> slot released!
    assert sched._is_long_running_prefill(sched.requests["L0"]) is False

    # Step 3 still uses full 4,096 chunk (no 512-token degradation!).
    assert _step_sync(sched) == {"L0": 4096}

    # Step 4 overlaps L0's final 1,712 tokens with L1's first 2,384 tokens!
    s4 = _step_sync(sched)
    assert s4 == {"L0": 1712, "L1": 2384}
    assert [r.request_id for r in sched.waiting] == ["L2"]


def test_skipped_waiting_completed_remote_kv_load_reserves_short_budget(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.outputs import KVConnectorOutput

    # Two running long prefills (MAX_LONG_RUNNING=2) with chunk=2048, budget=4096
    # would consume 2048 + 2048 = 4096 (0 left for skipped_waiting!) unless
    # `_reserve_for_short_prompts` includes ready `skipped_waiting` remote KV loads!
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=2,
        long_tokens=8192,
        short_prompts="first",
        tier_warmth=True,
        chunk=2048,
        budget=STEP_BUDGET,
    )
    partial_req = _make_request("partial_hit", _prompt(560, 16_384))
    full_req = _make_request("full_hit", _prompt(561, 16_384))

    class _Connector:
        supports_divergent_local_hybrid_hits = False
        requires_kv_delivery = False

        def on_new_request(self, request: Request) -> None:
            pass

        def get_num_new_matched_tokens(self, request: Request, num_computed: int):
            if request.request_id == "partial_hit":
                return 14_884 - num_computed, True  # 1,500 remaining
            if request.request_id == "full_hit":
                return 16_384 - num_computed, True  # full remote hit -> 1 token!
            return 0, False

        def update_state_after_alloc(self, request, blocks, num_ext) -> None:
            pass

        def build_connector_meta(self, scheduler_output):
            return None

        def update_connector_output(self, connector_output) -> None:
            pass

        def has_pending_push_work(self) -> bool:
            return False

        def get_kv_connector_stats(self):
            return None

        def take_events(self):
            return ()

        def request_finished(self, request, block_ids):
            return False, None

        def request_finished_all_groups(self, request, block_ids):
            return False, None

    sched.connector = _Connector()

    # Admit partial_hit and full_hit into WAITING_FOR_REMOTE_KVS first while idle.
    sched.add_request(partial_req)
    sched.add_request(full_req)
    out0 = sched.schedule()
    assert out0.total_num_scheduled_tokens == 0
    assert [r.request_id for r in sched.skipped_waiting] == ["partial_hit", "full_hit"]
    sched.update_from_output(
        out0, ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
    )

    # Now start two cold 32K long prefills L0 and L1.
    sched.add_request(_make_request("L0", _prompt(562, 32_768)))
    sched.add_request(_make_request("L1", _prompt(563, 32_768)))
    # While partial_hit and full_hit are STILL in-flight (not in finished_recving),
    # they reserve 0 tokens so L0 + L1 get their full 2048 + 2048 = 4096!
    assert _step_sync(sched) == {"L0": 2048, "L1": 2048}

    # Signal both remote KV loads finished!
    out_mid = sched.schedule()
    assert dict(out_mid.num_scheduled_tokens) == {"L0": 2048, "L1": 2048}
    sched.update_from_output(
        out_mid,
        ModelRunnerOutput(
            req_ids=["L0", "L1"],
            req_id_to_index={"L0": 0, "L1": 1},
            sampled_token_ids=[[], []],
            kv_connector_output=KVConnectorOutput(
                finished_recving={"partial_hit", "full_hit"}
            ),
        ),
    )

    # Next step: BOTH `full_hit` (1 token) and `partial_hit` (1,500 tokens) in
    # `skipped_waiting` reserve 1,501 tokens ahead of L1, capping L1 to 547!
    st_ready = _step_sync(sched)
    assert st_ready == {
        "L0": 2048,
        "L1": 2048 - 1501,
        "full_hit": 1,
        "partial_hit": 1500,
    }


# ---------------------------------------------------------------------------
# 4. STEP_FILL=1 fills leftover tail budget when active long prefill finishes
# ---------------------------------------------------------------------------


def test_step_fill_fills_tail_budget_on_final_long_chunk(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With long_tokens = 1024 (< budget = 4096), L0 = 3 * 4096 + 1200 = 13,488 has
    # 1,200 remaining tokens (> 1,024) at the start of Step 4, so L0 still holds the
    # long slot at step start while finishing inside Step 4 with 2,896 unused tokens.
    def run_step3(step_fill: bool) -> tuple[dict[str, int], list[str]]:
        sched = _make_scheduler(
            model_dir,
            monkeypatch,
            max_long_running=1,
            long_tokens=1024,
            step_fill=step_fill,
            chunk=2048,
            budget=STEP_BUDGET,
        )
        sched.add_request(_make_request("L0", _prompt(600, 3 * 4096 + 1200)))
        sched.add_request(_make_request("L1", _prompt(601, 32_768)))
        sched.add_request(_make_request("L2", _prompt(602, 32_768)))
        for _ in range(3):
            assert _step_sync(sched) == {"L0": 4096}
        s4 = _step_sync(sched)
        waiting_after = [r.request_id for r in sched.waiting]
        return s4, waiting_after

    s4_off, wait_off = run_step3(False)
    s4_on, wait_on = run_step3(True)

    assert s4_off == {"L0": 1200}
    assert wait_off == ["L1", "L2"]

    assert s4_on == {"L0": 1200, "L1": 2896}
    assert sum(s4_on.values()) == STEP_BUDGET
    # L2 remains withheld so only 1 successor long prefill starts!
    assert wait_on == ["L2"]

    # Also test crossing long_tokens (8,192) mid-prefill: L0 has 9,000 left (> 8,192),
    # S0 (500 tokens) keeps chunk=2048 so L0 takes 2,048 (dropping to 6,952 <= 8,192!)
    # and S0 takes 500, leaving 1,548 tail tokens filled by L1 under step_fill=True!
    def run_crossing(step_fill: bool) -> dict[str, int]:
        sched = _make_scheduler(
            model_dir,
            monkeypatch,
            max_long_running=1,
            long_tokens=8192,
            step_fill=step_fill,
            chunk=2048,
            budget=STEP_BUDGET,
        )
        sched.add_request(_make_request("L0", _prompt(605, 4096 + 9000)))
        sched.add_request(_make_request("L1", _prompt(606, 32_768)))
        assert _step_sync(sched) == {"L0": 4096}  # 9,000 remaining > 8,192
        sched.add_request(_make_request("S0", _prompt(607, 500)))
        return _step_sync(sched)

    assert run_crossing(False) == {"L0": 2048, "S0": 500}
    assert run_crossing(True) == {"L0": 2048, "S0": 500, "L1": 1548}


def test_step_fill_yields_to_short_prompts_and_fills_only_remaining_tail(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case A: Two short prompts (2000 + 2000 >= 2896) fill the tail -> L1 not admitted.
    sched_full = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        step_fill=True,
        chunk=2048,
        budget=STEP_BUDGET,
    )
    sched_full.add_request(_make_request("L0", _prompt(610, 3 * 4096 + 1200)))
    sched_full.add_request(_make_request("L1", _prompt(611, 32_768)))
    for _ in range(3):
        assert _step_sync(sched_full) == {"L0": 4096}
    sched_full.add_request(_make_request("S0", _prompt(612, 2000)))
    sched_full.add_request(_make_request("S1", _prompt(613, 2000)))
    s2 = _step_sync(sched_full)
    assert s2 == {"L0": 1200, "S0": 2000, "S1": 896}
    assert "L1" not in s2

    # Case B: One small short prompt (500 tokens) + aged L1 -> S0 gets 500 FIRST,
    # and aged L1 fills the remaining tail!
    now = time.time()
    sched_partial = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        step_fill=True,
        max_wait_s=10.0,
        chunk=4096,
        budget=STEP_BUDGET,
    )
    sched_partial.add_request(
        _make_request("L0", _prompt(620, 3 * 4096 + 1200), arrival_time=now - 100)
    )
    sched_partial.add_request(
        _make_request("L1_aged", _prompt(621, 32_768), arrival_time=now - 90)
    )
    for _ in range(3):
        assert _step_sync(sched_partial) == {"L0": 4096}
    sched_partial.add_request(_make_request("S0", _prompt(622, 500), arrival_time=now))
    s2_partial = _step_sync(sched_partial)
    assert s2_partial == {"L0": 1200, "S0": 500, "L1_aged": 2396}


# ---------------------------------------------------------------------------
# 5. Preemption, abort cleanup, queue order preservation & deadlock safety
# ---------------------------------------------------------------------------


def test_abort_and_preemption_clean_up_tracking_and_never_deadlock(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_scheduler(
        model_dir, monkeypatch, max_long_running=1, chunk=2048, budget=STEP_BUDGET
    )
    sched.add_request(_make_request("L0", _prompt(700, 32_768)))
    sched.add_request(_make_request("L1", _prompt(701, 32_768)))
    sched.add_request(_make_request("L2", _prompt(702, 32_768)))
    assert _step_sync(sched) == {"L0": 4096}
    assert "L0" in sched._long_admitted

    # Abort active L0 -> L1 immediately starts on the next step with clean state.
    sched.finish_requests("L0", RequestStatus.FINISHED_ABORTED)
    assert "L0" not in sched._long_admitted
    assert "L0" not in sched._uncached_admitted
    assert _step_sync(sched) == {"L1": 4096}

    # Preempt active L1 -> _long_admitted["L1"] cleared; L1 resumes cleanly.
    req_l1 = sched.requests["L1"]
    sched.running.remove(req_l1)
    sched._preempt_request(req_l1, time.monotonic(), drop_stale_output=True)
    assert "L1" not in sched._long_admitted

    # Corrupt _long_admitted while running is empty -> deadlock guard STILL admits!
    sched._long_admitted["ghost"] = 999_999
    resumed = _step_sync(sched)
    assert resumed == {"L1": 4096}
    assert "ghost" not in sched._long_admitted

    while sched.has_requests():
        _step_sync(sched)
    sched.schedule()
    assert not sched._long_admitted
    assert not sched._uncached_admitted


def test_withheld_requests_preserve_exact_waiting_queue_order(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_scheduler(
        model_dir, monkeypatch, max_long_running=1, chunk=2048, budget=STEP_BUDGET
    )
    sched.add_request(_make_request("L0", _prompt(710, 32_768)))
    assert _step_sync(sched) == {"L0": 4096}

    # Interleave long and short requests in waiting; budget holds L0 (2048) + S0 (2048),
    # leaving S1 unscheduled alongside withheld L1 and L2.
    sched.add_request(_make_request("L1", _prompt(711, 32_768)))
    sched.add_request(_make_request("S0", _prompt(712, 2048)))
    sched.add_request(_make_request("L2", _prompt(713, 32_768)))
    sched.add_request(_make_request("S1", _prompt(714, 2048)))

    assert _step_sync(sched) == {"L0": 2048, "S0": 2048}
    assert [r.request_id for r in sched.waiting] == ["L1", "L2", "S1"]


# ---------------------------------------------------------------------------
# 6. Compatibility with first-short-step + HOLD_SHARED_PREFIX + FOLLOW_SHARED_PREFIX
# ---------------------------------------------------------------------------


def test_compatibility_with_first_short_step_and_hold_shared_prefix(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        step_fill=True,
        short_prompts="first-short-step",
        hold=True,
        follow=True,
        chunk=2048,
        budget=STEP_BUDGET,
        compile_sizes=[16, 2048, STEP_BUDGET],
    )
    shared = _prompt(800, 16_384)
    parent = _make_request("parent", shared + _prompt(801, 16_384))
    sibling_turn = _make_request("sibling_turn", shared + _prompt(802, 512))
    other_long = _make_request("other_long", _prompt(803, 40_960))
    short_indep = _make_request("short_indep", _prompt(804, 600))

    sched.add_request(parent)
    sched.add_request(other_long)
    # Step 1: parent starts at full 4096 (other_long withheld by MAX_LONG_RUNNING=1).
    assert _step_sync(sched) == {"parent": 4096}

    # Add sibling_turn (shares 16K prefix with parent, held until parent caches 16K!)
    # and short_indep (600 cold tokens -> triggers first-short-step = 2048!).
    sched.add_request(sibling_turn)
    sched.add_request(short_indep)

    s2 = _step_sync(sched)
    # first-short-step shrinks step to 2048: short_indep gets 600, parent gets 1448;
    # sibling_turn is held behind parent; other_long is withheld by MAX_LONG_RUNNING=1!
    assert s2 == {"parent": 2048 - 600, "short_indep": 600}

    sibling_first_tokens = None
    while sched.has_requests():
        st = _step_sync(sched)
        if "sibling_turn" in st and sibling_first_tokens is None:
            sibling_first_tokens = st["sibling_turn"]
            # sibling_turn must release as a warm short prompt (512 uncached tokens)
            # BEFORE parent finishes all 32K tokens and BEFORE other_long runs!
            assert "parent" in sched.requests
            assert "other_long" not in st
    assert sibling_first_tokens == 512


@pytest.mark.parametrize("short_mode", ["off", "first", "first-short-step"])
@pytest.mark.parametrize("step_fill", [False, True])
def test_pipelined_shared_prefix_trees_read_safety_with_max_long_running(
    model_dir: str,
    monkeypatch: pytest.MonkeyPatch,
    short_mode: str,
    step_fill: bool,
) -> None:
    rng = random.Random(42)
    roots = [_prompt(900 + i, 12_288) for i in range(3)]
    arrivals: dict[int, list[Request]] = {}
    for n in range(18):
        root = rng.choice(roots)
        cut = rng.choice([2048, 6144, 10_240, 12_288])
        tail_len = rng.choice([256, 1024, 4096, 10_240])
        arrivals.setdefault(rng.randrange(0, 12), []).append(
            _make_request(f"r{n}", root[:cut] + _prompt(950 + n, tail_len))
        )

    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        step_fill=step_fill,
        short_prompts=short_mode,
        hold=True,
        follow=True,
        chunk=2048,
        budget=STEP_BUDGET,
        compile_sizes=[16, 2048, STEP_BUDGET],
    )
    trace = _run_pipelined(sched, arrivals)
    assert trace.reads_checked > 0


# ---------------------------------------------------------------------------
# Long SRPT (XCLIMB_PREFIX_AWARE_LONG_SRPT)
# ---------------------------------------------------------------------------


def _make_long_srpt_scheduler(
    model_dir: str, monkeypatch: pytest.MonkeyPatch, *, slots: int = 3, **kwargs
) -> PrefixAwareScheduler:
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_LONG_SRPT", "1")
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_LONG_SRPT_SLOTS", str(slots))
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_FILL_LONG_CHUNK", "1")
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_TOKENS", "2048")
    return _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        step_fill=True,
        short_prompts="first",
        hold=True,
        chunk=512,
        **kwargs,
    )


def test_long_srpt_refuses_configs_it_cannot_order(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_LONG_SRPT", "1")
    with pytest.raises(NotImplementedError, match="LONG_SRPT"):
        _make_scheduler(model_dir, monkeypatch, max_long_running=0)
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_LONG_SRPT_SLOTS", "1")
    with pytest.raises(NotImplementedError, match="LONG_SRPT"):
        _make_scheduler(model_dir, monkeypatch, max_long_running=1)


def test_long_srpt_admits_a_shorter_long_prompt_ahead_of_a_running_one(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_long_srpt_scheduler(model_dir, monkeypatch)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        3: [_make_request("medium", _prompt(2, 16_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    # The medium prompt takes the whole step from its arrival on, and the
    # giant gets no tokens until the medium prompt is scheduled in full.
    assert all(step.get("medium", 0) == 0 for step in steps[:3])
    medium_steps = [i for i, step in enumerate(steps) if "medium" in step]
    assert medium_steps == list(range(3, 7))
    assert all("giant" not in steps[i] for i in medium_steps[:-1])
    assert trace.first_token_step["medium"] < trace.first_token_step["giant"]
    # No step is left short while prompt tokens remain to schedule.
    busy = [sum(step.values()) for step in steps if step]
    assert all(tokens == STEP_BUDGET for tokens in busy[:-1])
    assert trace.computed == {"giant": 100_000, "medium": 16_000}


def test_long_srpt_off_leaves_the_running_long_prefill_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_LONG_SRPT", "0")
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_FILL_LONG_CHUNK", "1")
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_TOKENS", "2048")
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        step_fill=True,
        short_prompts="first",
        hold=True,
        chunk=512,
    )
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        3: [_make_request("medium", _prompt(2, 16_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    assert trace.first_token_step["giant"] < trace.first_token_step["medium"]


def test_long_srpt_keeps_the_budget_of_waiting_and_running_shorter_prompts(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_long_srpt_scheduler(model_dir, monkeypatch)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        2: [_make_request("medium", _prompt(2, 30_000))],
        4: [_make_request("mid", _prompt(3, 4_000))],
        5: [_make_request("short", _prompt(4, 1_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    # Beside two long prefills, a 4K prompt still gets a full chunk from its
    # arrival, and a short prompt its whole first step, as beside one.
    assert steps[4].get("mid") == 512
    assert steps[5].get("short") == 1_000
    assert all(steps[i].get("mid") == 512 for i in range(7, 10))
    # The medium prompt gets every token the others leave; the giant none.
    for i in range(2, 10):
        assert "giant" not in steps[i]
        assert sum(steps[i].values()) == STEP_BUDGET
    assert trace.computed["giant"] == 100_000


def test_long_srpt_holds_at_most_its_slots_of_long_prefills(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_long_srpt_scheduler(model_dir, monkeypatch, slots=2)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        2: [_make_request("medium", _prompt(2, 40_000))],
        4: [_make_request("small", _prompt(3, 12_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    small_first = min(i for i, step in enumerate(steps) if "small" in step)
    # The 12K prompt waits while two long prefills hold the two slots, and is
    # admitted once the medium one's tokens left drop to a short prompt's.
    medium_left_at = [
        40_000 - sum(step.get("medium", 0) for step in steps[: i + 1])
        for i in range(len(steps))
    ]
    assert medium_left_at[small_first - 1] <= LONG_TOKENS
    assert all(medium_left_at[i] > LONG_TOKENS for i in range(2, small_first - 2))
    assert trace.first_token_step["small"] < trace.first_token_step["giant"]
    assert trace.computed == {"giant": 100_000, "medium": 40_000, "small": 12_000}


def test_long_srpt_reads_only_written_blocks_with_shared_prefixes(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_long_srpt_scheduler(model_dir, monkeypatch, slots=4)
    shared = _prompt(50, 20_000)
    arrivals: dict[int, list[Request]] = {
        0: [_make_request("g0", _prompt(1, 90_000))],
        1: [_make_request("t0", shared + _prompt(2, 6_000))],
        3: [_make_request("t1", shared + _prompt(3, 14_000))],
        4: [_make_request("s0", _prompt(4, 1_500))],
        6: [_make_request("l1", _prompt(5, 30_000))],
        7: [_make_request("t2", shared + _prompt(6, 9_000))],
        9: [_make_request("s1", _prompt(7, 700))],
    }
    trace = _run_pipelined(sched, arrivals)
    assert trace.reads_checked > 0
    assert trace.first_token_step["t0"] < trace.first_token_step["g0"]
    assert trace.first_token_step["l1"] < trace.first_token_step["g0"]


@pytest.mark.parametrize("weight", ["0", "0.75", "1"])
def test_long_srpt_weight_puts_a_deep_cached_prompt_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch, weight: str
) -> None:
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_LONG_SRPT_WEIGHT", weight)
    sched = _make_long_srpt_scheduler(model_dir, monkeypatch)
    context = _prompt(60, 60_000)
    arrivals = {
        0: [_make_request("seed", context)],
        20: [_make_request("giant", _prompt(1, 100_000))],
        23: [
            _make_request("deep", context + _prompt(2, 20_000)),
            _make_request("cold", _prompt(3, 12_000)),
        ],
    }
    trace = _run_pipelined(sched, arrivals)
    # 12K of 12K left orders ahead of 20K of 80K by tokens left alone, and
    # behind it once the prompt length weighs in (12K/12K > 20K/80K).
    deep_first = trace.first_token_step["deep"] < trace.first_token_step["cold"]
    assert deep_first == (weight != "0")
    # By fraction left (weight 1) the running giant is never passed by a cold
    # prompt, which has all of its tokens left; at 0.75 a 12K cold prompt
    # (12K^0.25 = 10.5) still passes a giant with 100K of 100K left (17.8).
    cold_first = trace.first_token_step["cold"] < trace.first_token_step["giant"]
    assert cold_first == (weight != "1")
    assert trace.computed["deep"] == 20_000


# ---------------------------------------------------------------------------
# Shortest remaining prefill first (TPU_PREFIX_AWARE_SRPF)
# ---------------------------------------------------------------------------


def _make_srpf_scheduler(
    model_dir: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    srpf_chunk: int = STEP_BUDGET,
    **kwargs,
) -> PrefixAwareScheduler:
    monkeypatch.setenv("TPU_PREFIX_AWARE_SRPF", "1")
    monkeypatch.setenv("TPU_PREFIX_AWARE_SRPF_CHUNK", str(srpf_chunk))
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_FILL_LONG_CHUNK", "1")
    settings = dict(
        max_long_running=1, long_tokens=32_768, step_fill=True, hold=True, chunk=512
    )
    settings.update(kwargs)
    return _make_scheduler(model_dir, monkeypatch, **settings)


def test_srpf_refuses_short_prompts_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(NotImplementedError, match="SRPF"):
        _make_srpf_scheduler(model_dir, monkeypatch, short_prompts="first")


def test_srpf_gives_the_step_to_shorter_prompts_before_a_long_one(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        3: [_make_request("medium", _prompt(2, 10_000))],
        4: [_make_request("short", _prompt(3, 1_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    # Each prompt takes what it has left, up to the whole step, shortest first;
    # the long prefill takes what they leave instead of a 512-token chunk each.
    assert steps[3] == {"medium": STEP_BUDGET}
    assert steps[4] == {"short": 1_000, "medium": STEP_BUDGET - 1_000}
    # A prompt scheduled in full holds one token for its output placeholder
    # (async scheduling) until its output lands.
    medium_last = 10_000 - 2 * STEP_BUDGET + 1_000
    assert steps[5] == {"medium": medium_last, "giant": STEP_BUDGET - medium_last - 1}
    busy = [sum(step.values()) for step in steps if step]
    assert all(tokens >= STEP_BUDGET - 1 for tokens in busy[:-1])
    order = sorted(trace.first_token_step, key=trace.first_token_step.get)
    assert order == ["short", "medium", "giant"]
    assert trace.computed == {"giant": 100_000, "medium": 10_000, "short": 1_000}


def test_srpf_without_it_holds_shorter_prompts_to_one_chunk_beside_a_long_one(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XCLIMB_PREFIX_AWARE_FILL_LONG_CHUNK", "1")
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=32_768,
        step_fill=True,
        hold=True,
        chunk=512,
    )
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        3: [_make_request("medium", _prompt(2, 10_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    assert trace.step_schedules[3] == {"giant": STEP_BUDGET - 512, "medium": 512}


def test_srpf_chunk_caps_each_share_before_the_rest_goes_shortest_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch, srpf_chunk=1_024)
    arrivals = {
        0: [
            _make_request("a", _prompt(1, 3_000), arrival_time=1.0),
            _make_request("m", _prompt(2, 3_100), arrival_time=2.0),
            _make_request("giant", _prompt(3, 40_000), arrival_time=3.0),
        ],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    assert steps[0] == {"a": 2_048, "m": 1_024, "giant": 1_024}
    # One share each again, then the rest in the same order to the prompts
    # with at most LONG_TOKENS left: the giant keeps its one share.
    assert steps[1] == {"a": 952, "m": 2_076, "giant": 1_024}
    assert trace.computed == {"a": 3_000, "m": 3_100, "giant": 40_000}


def test_srpf_gives_a_held_prompts_carrier_its_chunk_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch)
    root = _prompt(1, 16_384)
    sched.add_request(_make_request("carrier", root + _prompt(2, 3_616)))
    assert _step_sync(sched) == {"carrier": STEP_BUDGET}
    sched.add_request(_make_request("held", root[:12_288] + _prompt(3, 500)))
    sched.add_request(_make_request("fresh", _prompt(4, 6_000)))
    assert _step_sync(sched) == {"carrier": 512, "fresh": STEP_BUDGET - 512}


def test_srpf_running_prefill_past_the_budget_gets_no_tokens(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        2: [
            _make_request("m1", _prompt(2, 5_000), arrival_time=10.0),
            _make_request("m2", _prompt(3, 6_000), arrival_time=11.0),
        ],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    assert steps[2] == {"m1": STEP_BUDGET}
    assert steps[3] == {"m1": 5_000 - STEP_BUDGET, "m2": 2 * STEP_BUDGET - 5_000}
    assert trace.first_token_step["m2"] < trace.first_token_step["giant"]


def test_srpf_reads_only_written_blocks_with_shared_prefixes(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch, long_tokens=8192)
    rng = random.Random(7)
    roots = [_prompt(900 + i, 12_288) for i in range(3)]
    arrivals: dict[int, list[Request]] = {
        0: [_make_request("giant", _prompt(1, 60_000))]
    }
    for n in range(18):
        root = rng.choice(roots)
        cut = rng.choice([2048, 6144, 10_240, 12_288])
        tail_len = rng.choice([256, 1024, 4096, 10_240])
        arrivals.setdefault(rng.randrange(0, 12), []).append(
            _make_request(f"r{n}", root[:cut] + _prompt(950 + n, tail_len))
        )
    trace = _run_pipelined(sched, arrivals)
    assert trace.reads_checked > 0
    busy = [sum(step.values()) for step in trace.step_schedules if step]
    assert max(busy) <= STEP_BUDGET


def test_srpf_gives_no_share_to_a_prompt_that_loads_tier_chunks_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch)
    sched.add_request(_make_request("giant", _prompt(1, 100_000)))
    _step_sync(sched)
    sched.add_request(_make_request("tiered", _prompt(2, 40_960)))
    # Its admission would load 24,576 tier tokens before computing the rest.
    sched._tier = SimpleNamespace()
    sched._tier_prefix_by_request["tiered"] = 24_576
    assert _step_sync(sched) == {"giant": STEP_BUDGET}
    sched._tier = None
    assert _step_sync(sched) == {"tiered": STEP_BUDGET}


def test_srpf_step_after_an_unadmitted_waiting_share_runs_the_running_prefills(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch)
    sched.add_request(_make_request("a", _prompt(1, 20_000)))
    assert _step_sync(sched) == {"a": STEP_BUDGET}
    sched.add_request(_make_request("b", _prompt(2, 6_000)))
    kvm = sched.kv_cache_manager
    allocate = kvm.allocate_slots

    def no_blocks_for_b(request, *args, **kwargs):
        return None if request.request_id == "b" else allocate(request, *args, **kwargs)

    monkeypatch.setattr(kvm, "allocate_slots", no_blocks_for_b)
    assert _step_sync(sched) == {}
    assert _step_sync(sched) == {"a": STEP_BUDGET}
    monkeypatch.setattr(kvm, "allocate_slots", allocate)
    assert _step_sync(sched) == {"b": STEP_BUDGET}


def test_srpf_holds_a_long_prefill_to_one_share_per_step(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch, srpf_chunk=0)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 100_000))],
        2: [_make_request("medium", _prompt(2, 10_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    # Alone, the long prefill takes half the step (the default share).
    assert steps[0] == {"giant": STEP_BUDGET // 2}
    # Beside it, the medium prompt takes its share and then the rest.
    assert steps[2] == {"medium": STEP_BUDGET // 2, "giant": STEP_BUDGET // 2}
    assert trace.computed == {"giant": 100_000, "medium": 10_000}


def test_srpf_long_slots_admit_a_shorter_long_prompt_and_run_it_first(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TPU_PREFIX_AWARE_SRPF_LONG_SLOTS", "2")
    sched = _make_srpf_scheduler(model_dir, monkeypatch, srpf_chunk=0)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 200_000))],
        2: [_make_request("mid", _prompt(2, 40_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    steps = trace.step_schedules
    assert steps[1] == {"giant": STEP_BUDGET // 2}
    # The 40K prompt has fewer tokens left than the giant's remainder: it is
    # admitted into the second long slot and takes the long share alone.
    assert steps[2] == {"mid": STEP_BUDGET // 2}
    assert trace.first_token_step["mid"] < trace.first_token_step["giant"]
    assert trace.computed == {"giant": 200_000, "mid": 40_000}


def test_srpf_without_long_slots_holds_a_shorter_long_prompt(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_srpf_scheduler(model_dir, monkeypatch, srpf_chunk=0)
    arrivals = {
        0: [_make_request("giant", _prompt(1, 200_000))],
        2: [_make_request("mid", _prompt(2, 40_000))],
    }
    trace = _run_pipelined(sched, arrivals)
    assert trace.step_schedules[2] == {"giant": STEP_BUDGET // 2}
    assert trace.first_token_step["giant"] < trace.first_token_step["mid"]


def test_srpf_long_slots_refuse_no_room_above_the_long_cap(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TPU_PREFIX_AWARE_SRPF_LONG_SLOTS", "1")
    with pytest.raises(NotImplementedError, match="SRPF_LONG_SLOTS"):
        _make_srpf_scheduler(model_dir, monkeypatch)
