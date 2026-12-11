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
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import envs
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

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
    budget: int = STEP_BUDGET,
    chunk: int = 2048,
    max_num_seqs: int = 16,
    num_blocks: int = 30_000,
    max_model_len: int = 262144,
    policy: str = "fcfs",
    compile_sizes: list[int] | None = None,
) -> PrefixAwareScheduler:
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", str(max_long_running))
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1" if step_fill else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", short_prompts)
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "1" if hold else "0")
    monkeypatch.setenv("VLLM_TPU_FOLLOW_SHARED_PREFIX", "1" if follow else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_TIER_WARMTH", "0")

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
    scheduler = PrefixAwareScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
        log_stats=True,
    )
    scheduler.long_prefill_tokens = long_tokens
    return scheduler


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
    monkeypatch.delenv("TPU_PREFIX_AWARE_STEP_FILL", raising=False)
    assert envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING == 0
    assert envs.TPU_PREFIX_AWARE_STEP_FILL is False

    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", "1")
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1")
    assert envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING == 1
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


def test_short_and_medium_warm_turns_bypass_queued_long_prefills(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        chunk=2048,
        budget=STEP_BUDGET,
    )
    # Warm a 24,576-token prefix in HBM first.
    warm_prefix = _prompt(300, 24_576)
    sched.add_request(_make_request("seed_warm", warm_prefix))
    while sched.has_requests():
        _step_sync(sched)

    now = time.time()
    # Enqueue 4 cold 32K long prefills.
    sched.add_request(_make_request("L0", _prompt(301, 32_768), arrival_time=now - 100))
    for i in (1, 2, 3):
        sched.add_request(
            _make_request(f"L{i}", _prompt(301 + i, 32_768), arrival_time=now - 90 + i)
        )

    # Step 1: only L0 starts (4096 tokens, since no short prompt is waiting yet).
    assert _step_sync(sched) == {"L0": 4096}

    # Now enqueue a short warm turn (2048 uncached <= 8192) and an exact-boundary
    # medium warm turn (8192 uncached <= 8192), arriving much later than L1..L3.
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

    # Case B: One small short prompt (500 tokens) + L1 -> S0 gets 500 FIRST,
    # and L1 fills the remaining tail!
    now = time.time()
    sched_partial = _make_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        step_fill=True,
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
# 6. Compatibility with HOLD_SHARED_PREFIX + FOLLOW_SHARED_PREFIX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("short_mode", ["off", "first"])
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
