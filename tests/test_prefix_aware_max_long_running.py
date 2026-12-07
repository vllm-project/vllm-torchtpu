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
"""Unit and real-AsyncScheduler CPU tests for PrefixAwareScheduler long-prefill cap."""

import json
import logging
import time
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
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.test_prefix_aware_scheduler import (
    _chunk_key,
    _FakeTierManager,
    _hashed_request,
    _make_request,
    _make_scheduler,
    _offload_connector,
)
from vllm_torchtpu import envs
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

_BLOCK = 16
init_none_hash(sha256)
_HASHER = get_request_block_hasher(_BLOCK, sha256)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama")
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
                "vocab_size": 65536,
                "max_position_embeddings": 131072,
                "torch_dtype": "bfloat16",
            }
        )
    )
    return str(path)


def _real_scheduler(
    model_dir: str,
    monkeypatch,
    *,
    max_long_running: int = 1,
    long_tokens: int | None = None,
    step_fill: bool = False,
    budget: int = 4096,
    chunk_threshold: int = 2048,
    max_seqs: int = 16,
    policy: str = "fcfs",
    num_blocks: int = 40_000,
) -> PrefixAwareScheduler:
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", str(max_long_running))
    if long_tokens is None:
        monkeypatch.delenv("TPU_PREFIX_AWARE_LONG_TOKENS", raising=False)
    else:
        monkeypatch.setenv("TPU_PREFIX_AWARE_LONG_TOKENS", str(long_tokens))
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1" if step_fill else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_TIER_WARMTH", "0")

    model_config = ModelConfig(
        model=model_dir, skip_tokenizer_init=True, max_model_len=131072
    )
    config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=budget,
            max_num_seqs=max_seqs,
            max_model_len=131072,
            long_prefill_token_threshold=chunk_threshold,
            enable_chunked_prefill=True,
            async_scheduling=True,
            is_encoder_decoder=False,
            policy=policy,
        ),
        cache_config=CacheConfig(
            block_size=_BLOCK, cache_dtype="auto", enable_prefix_caching=True
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["l0"],
                FullAttentionSpec(
                    block_size=_BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    config.cache_config.num_gpu_blocks = num_blocks
    return PrefixAwareScheduler(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(config),
        block_size=_BLOCK,
    )


def _real_req(req_id: str, prompt: int, first_token: int = 0, max_tokens: int = 4):
    return Request(
        request_id=req_id,
        prompt_token_ids=[first_token + (i % 4096) for i in range(prompt)],
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        block_hasher=_HASHER,
    )


def _step(scheduler: PrefixAwareScheduler) -> dict[str, int]:
    output = scheduler.schedule()
    scheduled = dict(output.num_scheduled_tokens)
    req_ids = list(scheduled)
    sampled = [
        [] if scheduler.requests[req_id].is_prefill_chunk else [7] for req_id in req_ids
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        ),
    )
    return scheduled


class _FakeRequest(SimpleNamespace):
    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _fake_from(req: SimpleNamespace, **overrides) -> _FakeRequest:
    attrs = dict(vars(req))
    num_tokens = attrs["num_tokens"]
    defaults = {
        "num_prompt_tokens": num_tokens,
        "num_tokens_with_spec": num_tokens,
        "num_output_placeholders": 0,
        "num_stale_output_tokens": 0,
        "drop_stale_output": False,
        "next_decode_eligible_step": 0,
        "max_tokens": 128,
        "status": RequestStatus.WAITING,
        "is_prefill_chunk": True,
        "structured_output_request": None,
    }
    return _FakeRequest(**{**defaults, **attrs, **overrides})


def _req(
    request_id: str,
    num_prompt_tokens: int,
    *,
    num_computed_tokens: int = 0,
    status: RequestStatus = RequestStatus.WAITING,
    arrival_time: float = 0.0,
    num_preemptions: int = 0,
    is_prefill_chunk: bool = True,
    max_tokens: int = 128,
    structured_output_request: object | None = None,
) -> _FakeRequest:
    base = _make_request(
        request_id,
        num_tokens=num_prompt_tokens,
        arrival_time=arrival_time,
        num_preemptions=num_preemptions,
        num_computed_tokens=num_computed_tokens,
    )
    return _fake_from(
        base,
        status=status,
        is_prefill_chunk=is_prefill_chunk,
        max_tokens=max_tokens,
        structured_output_request=structured_output_request,
    )


def _scheduler(
    *,
    running: list[SimpleNamespace] | None = None,
    waiting: list[SimpleNamespace] | None = None,
    skipped_waiting: list[SimpleNamespace] | None = None,
    warmth_map: dict[str, int] | None = None,
    max_long_running: int = 1,
    long_prefill_tokens: int = 8192,
    step_fill: bool = False,
    max_num_running_reqs: int = 16,
    max_num_scheduled_tokens: int = 4096,
    long_prefill_token_threshold: int = 2048,
    num_waiting_for_streaming_input: int = 0,
    tier_warmth: bool = False,
    connector: object | None = None,
) -> PrefixAwareScheduler:
    all_reqs = list(running or []) + list(waiting or []) + list(skipped_waiting or [])
    s = _make_scheduler(
        all_reqs,
        warmth_map or {},
        tier_warmth=tier_warmth,
        connector=connector,
    )
    s.running = list(running or [])
    s.waiting = FCFSRequestQueue()
    for r in waiting or []:
        s.waiting.add_request(r)
    s.skipped_waiting = FCFSRequestQueue()
    for r in skipped_waiting or []:
        s.skipped_waiting.add_request(r)
    s.requests = {r.request_id: r for r in all_reqs}
    s._pause_state = PauseState.UNPAUSED
    s.prefill_capacity_bound = False
    s.max_num_running_reqs = max_num_running_reqs
    s.max_num_scheduled_tokens = max_num_scheduled_tokens
    s.max_model_len = 1_000_000
    s.current_step = 0
    s.num_sampled_tokens_per_step = 1
    s.need_mamba_block_aligned_split = False
    s.num_waiting_for_streaming_input = num_waiting_for_streaming_input
    s.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=max_num_scheduled_tokens,
        long_prefill_token_threshold=long_prefill_token_threshold,
    )
    s.vllm_config = SimpleNamespace(
        speculative_config=None,
        model_config=SimpleNamespace(runner_type="generate"),
    )
    s.finished_recving_kv_req_ids = set()
    s.failed_recving_kv_req_ids = set()
    s._init_long_prefill_cap(max_long_running, long_prefill_tokens, step_fill)
    return s


def test_env_defaults_off(monkeypatch):
    monkeypatch.delenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", raising=False)
    monkeypatch.delenv("TPU_PREFIX_AWARE_LONG_TOKENS", raising=False)
    monkeypatch.delenv("TPU_PREFIX_AWARE_STEP_FILL", raising=False)
    assert envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING == 0
    assert envs.TPU_PREFIX_AWARE_LONG_TOKENS == 0
    assert envs.TPU_PREFIX_AWARE_STEP_FILL is False


# --- Real AsyncScheduler CPU tests ------------------------------------------


def test_init_derives_cutoff_and_warns_when_cap_off(model_dir, monkeypatch, caplog):
    # Derived from long_prefill_token_threshold when > 0.
    s1 = _real_scheduler(
        model_dir, monkeypatch, max_long_running=1, chunk_threshold=2048, budget=4096
    )
    assert s1.long_prefill_tokens == 2048

    # Derived from max_num_batched_tokens when long_prefill_token_threshold == 0.
    s2 = _real_scheduler(
        model_dir, monkeypatch, max_long_running=1, chunk_threshold=0, budget=4096
    )
    assert s2.long_prefill_tokens == 4096

    # Explicit positive override wins.
    s3 = _real_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=8192,
        chunk_threshold=2048,
    )
    assert s3.long_prefill_tokens == 8192

    # Warning when STEP_FILL or LONG_TOKENS is set with MAX_LONG_RUNNING=0.
    with caplog.at_level(logging.INFO):
        _real_scheduler(
            model_dir,
            monkeypatch,
            max_long_running=0,
            long_tokens=8192,
            step_fill=True,
        )
    assert any(
        "TPU_PREFIX_AWARE_MAX_LONG_RUNNING=0 disables" in rec.message
        and rec.levelno == logging.WARNING
        for rec in caplog.records
    )
    assert any("step_fill=off" in rec.message for rec in caplog.records)


def test_init_rejects_non_fcfs_when_cap_enabled(model_dir, monkeypatch):
    with pytest.raises(NotImplementedError, match="FCFS"):
        _real_scheduler(model_dir, monkeypatch, max_long_running=1, policy="priority")


def test_real_scheduler_default_off_passthrough(model_dir, monkeypatch):
    s = _real_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=0,
        budget=4096,
        chunk_threshold=2048,
    )
    s.add_request(_real_req("l1", 10_000, first_token=0))
    s.add_request(_real_req("l2", 10_000, first_token=10_000))
    # With cap off, both long prefills share the step at chunk_threshold=2048.
    assert _step(s) == {"l1": 2048, "l2": 2048}


def test_real_scheduler_cap_bypass_decode_non_starvation_and_prune(
    model_dir, monkeypatch
):
    s = _real_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=4096,
        budget=4096,
        chunk_threshold=2048,
    )
    s.add_request(_real_req("l1", 10_000, first_token=0, max_tokens=2))
    s.add_request(_real_req("l2", 10_000, first_token=10_000, max_tokens=2))

    # Step 1: only l1 admitted; no non-long work -> chunk expands to full 4096.
    assert _step(s) == {"l1": 4096}
    assert s._long_admitted == {"l1": 10_000}
    assert [r.request_id for r in s.waiting] == ["l2"]

    # Step 2: short prompt arrives -> bypasses queued l2, chunk stays 2048.
    s.add_request(_real_req("s1", 500, first_token=20_000, max_tokens=3))
    assert _step(s) == {"l1": 2048, "s1": 500}
    assert s._long_admitted["s1"] == 500

    # Step 3: s1 is now decoding behind l1, waiting only has l2 (long).
    # Running decode must prevent chunk expansion so s1 is NOT starved!
    # l1 has 10_000 - 6144 = 3856 <= 4096 remaining -> early slot release also
    # lets l2 start once s1 + l1 finish within the budget.
    s.add_request(_real_req("l3", 10_000, first_token=30_000, max_tokens=2))
    step3 = _step(s)
    assert step3["s1"] == 1
    assert step3["l1"] == 2048
    # l2 admitted via early slot release on l1 (remaining 3856 <= 4096); l3 held.
    assert "l2" in step3
    assert "l3" not in step3
    assert "l2" in s._long_admitted

    # Finish s1 and l1 explicitly; next schedule prunes them from _long_admitted.
    s.finish_requests(["s1", "l1"], RequestStatus.FINISHED_ABORTED)
    _step(s)
    assert "s1" not in s._long_admitted
    assert "l1" not in s._long_admitted


def test_real_scheduler_decode_never_starved_with_empty_waiting(model_dir, monkeypatch):
    s = _real_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=4096,
        budget=4096,
        chunk_threshold=2048,
    )
    s.add_request(_real_req("l1", 16_000, first_token=0, max_tokens=2))
    assert _step(s) == {"l1": 4096}
    s.add_request(_real_req("s1", 400, first_token=20_000, max_tokens=4))
    assert _step(s) == {"l1": 2048, "s1": 400}
    # Now running = [l1 (prefill, 9856 left), s1 (decode)], waiting = [].
    # Chunk must stay 2048 so s1 gets decoded every step.
    assert not s.waiting
    assert _step(s) == {"l1": 2048, "s1": 1}
    assert _step(s) == {"l1": 2048, "s1": 1}


def test_real_scheduler_step_fill_and_warm_prefix_bypass(model_dir, monkeypatch):
    s = _real_scheduler(
        model_dir,
        monkeypatch,
        max_long_running=1,
        long_tokens=4096,
        step_fill=True,
        budget=4096,
        chunk_threshold=2048,
    )
    # Warm prefix cache with 6000 tokens.
    s.add_request(_real_req("seed", 6000, first_token=40_000, max_tokens=1))
    while "seed" in s.requests:
        _step(s)

    # l1 takes 4096 on step 1 -> 4904 remaining (> 4096).
    s.add_request(_real_req("l1", 9000, first_token=0, max_tokens=2))
    assert _step(s) == {"l1": 4096}

    # Add queued cold long l2 and a warm 6400-token follow-up (only ~400 uncached).
    s.add_request(_real_req("l2", 10_000, first_token=10_000, max_tokens=2))
    s.add_request(_real_req("warm_turn", 6400, first_token=40_000, max_tokens=2))

    # Step 2: l1 takes 2048 (dropping to 2856 <= 4096 -> releases slot this step),
    # warm_turn bypasses l2 and runs ahead of it, and step_fill fills the tail
    # budget with l2 in the same step!
    step2 = _step(s)
    assert step2["l1"] == 2048
    assert step2["warm_turn"] <= 512
    assert step2["l2"] == 4096 - step2["l1"] - step2["warm_turn"]
    assert step2["l2"] > 0


# --- Targeted unit tests ----------------------------------------------------


def test_long_cap_withholds_excess_long_and_lets_short_and_warm_bypass():
    now = time.time()
    r_run = _req(
        "run_long",
        24_000,
        num_computed_tokens=4_000,
        status=RequestStatus.RUNNING,
        arrival_time=now - 20,
    )
    r_long1 = _req("wait_long1", 20_000, arrival_time=now - 10)
    r_short = _req("wait_short", 4_000, arrival_time=now - 5)
    r_warm = _req("wait_warm", 32_000, arrival_time=now - 4)
    r_long2 = _req("wait_long2", 18_000, arrival_time=now - 3)

    s = _scheduler(
        running=[r_run],
        waiting=[r_long1, r_short, r_warm, r_long2],
        warmth_map={"wait_warm": 28_000},  # only 4k uncached -> warm
        max_long_running=1,
        long_prefill_tokens=8192,
    )
    withheld = s._hold_excess_long_prompts(throttle_prefills=False)
    assert [r.request_id for r in s.waiting] == ["wait_short", "wait_warm"]
    assert len(withheld) == 1
    assert [r.request_id for r in withheld[0][2]] == ["wait_long1", "wait_long2"]

    # Simulate wait_short admitted; restoring merges withheld back in exact order.
    s.waiting.remove(r_short)
    PrefixAwareScheduler._restore_withheld_requests(*withheld[0])
    assert [r.request_id for r in s.waiting] == [
        "wait_long1",
        "wait_warm",
        "wait_long2",
    ]


def test_offload_tier_warmth_classifies_tier_warm_prompt_as_non_long():
    r_run = _req(
        "run_long", 24_000, num_computed_tokens=4_000, status=RequestStatus.RUNNING
    )
    r_tier = _fake_from(_hashed_request("tier_warm", 24_000, arrival_time=1.0))
    r_cold = _fake_from(_hashed_request("cold", 24_000, arrival_time=2.0))
    # 5 chunks = 20_480 tokens warm in offload tier -> 3_520 uncached (<= 8192).
    keys = [_chunk_key(r_tier, c) for c in range(5)]

    s_on = _scheduler(
        running=[r_run],
        waiting=[r_tier, r_cold],
        max_long_running=1,
        long_prefill_tokens=8192,
        tier_warmth=True,
        connector=_offload_connector(_FakeTierManager(keys=keys)),
    )
    withheld_on = s_on._hold_excess_long_prompts(throttle_prefills=False)
    assert [r.request_id for r in s_on.waiting] == ["tier_warm"]
    assert [r.request_id for r in withheld_on[0][2]] == ["cold"]

    # With tier_warmth=False, tier_warm has 0 HBM hit and is withheld as long.
    s_off = _scheduler(
        running=[r_run],
        waiting=[r_tier, r_cold],
        max_long_running=1,
        long_prefill_tokens=8192,
        tier_warmth=False,
        connector=_offload_connector(_FakeTierManager(keys=keys)),
    )
    withheld_off = s_off._hold_excess_long_prompts(throttle_prefills=False)
    assert list(s_off.waiting) == []
    assert [r.request_id for r in withheld_off[0][2]] == ["tier_warm", "cold"]


def test_restore_keeps_newly_preempted_request_at_head():
    r1 = _req("r1", 20_000)
    r2 = _req("r2", 2_000)
    r3 = _req("r3", 20_000)
    r_preempted = _req("preempted", 10_000, status=RequestStatus.PREEMPTED)
    q = FCFSRequestQueue()
    for r in (r1, r2, r3):
        q.add_request(r)
    orig_pos = {r.request_id: i for i, r in enumerate(q)}
    withheld = [r1, r3]
    q.remove_requests(withheld)
    q.prepend_request(r_preempted)
    PrefixAwareScheduler._restore_withheld_requests(q, orig_pos, withheld)
    assert [r.request_id for r in q] == ["preempted", "r1", "r2", "r3"]


def test_early_slot_release_when_remaining_prompt_within_long_tokens():
    r_run = _req(
        "run_finishing",
        24_000,
        num_computed_tokens=18_000,
        status=RequestStatus.RUNNING,
    )
    r_long1 = _req("long1", 20_000, arrival_time=1.0)
    r_long2 = _req("long2", 20_000, arrival_time=2.0)
    s = _scheduler(
        running=[r_run],
        waiting=[r_long1, r_long2],
        max_long_running=1,
        long_prefill_tokens=8192,
    )
    s._long_admitted["run_finishing"] = 24_000
    assert not s._is_long_running_prefill(r_run)
    assert s._is_admitted_long_prefill(r_run)

    withheld = s._hold_excess_long_prompts(throttle_prefills=False)
    assert [r.request_id for r in s.waiting] == ["long1"]
    assert [r.request_id for r in withheld[0][2]] == ["long2"]
    assert s.scheduler_config.long_prefill_token_threshold == 4096


def test_step_fill_admits_successor_long_and_defers_behind_shorts(monkeypatch):
    r_run = _req(
        "run_long",
        25_000,
        num_computed_tokens=16_000,
        status=RequestStatus.RUNNING,
    )
    r_long = _req("wait_long", 20_000, arrival_time=1.0)
    r_short = _req("wait_short", 1_000, arrival_time=2.0)
    s = _scheduler(
        running=[r_run],
        waiting=[r_long, r_short],
        max_long_running=1,
        long_prefill_tokens=8192,
        step_fill=True,
        max_num_scheduled_tokens=4096,
        long_prefill_token_threshold=2048,
    )
    monkeypatch.setattr(
        PrefixAwareScheduler.__mro__[1],
        "_reserve_prefill_lookahead",
        lambda self, req, computed, n: n,
    )

    withheld = s._hold_excess_long_prompts(throttle_prefills=False)
    assert withheld == []
    assert s._step_fill_defer_long is True

    s._promote_warmest(s.waiting)
    assert [r.request_id for r in s.waiting] == ["wait_short", "wait_long"]


def test_skipped_waiting_step_fill_budget_does_not_starve_waiting_shorts(monkeypatch):
    monkeypatch.setattr(
        PrefixAwareScheduler.__mro__[1],
        "_reserve_prefill_lookahead",
        lambda self, req, computed, n: n,
    )
    # Case 1: max_long_running=2, two running longs each take 2048 and release
    # from budget=8192 -> rem_before_shorts=4096, eff_chunk=2048.
    # skipped_waiting=[L1, L2], waiting=[S1(1000)]: keeping L1 leaves 2048 >= 1000,
    # keeping L2 would leave 0 < 1000 -> L2 must be withheld!
    r1 = _req("r1", 25_000, num_computed_tokens=16_000, status=RequestStatus.RUNNING)
    r2 = _req("r2", 25_000, num_computed_tokens=16_000, status=RequestStatus.RUNNING)
    l1 = _req("l1", 20_000, arrival_time=1.0)
    l2 = _req("l2", 20_000, arrival_time=2.0)
    s1 = _req("s1", 1_000, arrival_time=3.0)
    s = _scheduler(
        running=[r1, r2],
        skipped_waiting=[l1, l2],
        waiting=[s1],
        max_long_running=2,
        long_prefill_tokens=8192,
        step_fill=True,
        max_num_scheduled_tokens=8192,
        long_prefill_token_threshold=2048,
    )
    withheld = s._hold_excess_long_prompts(throttle_prefills=False)
    assert [r.request_id for r in s.skipped_waiting] == ["l1"]
    assert [r.request_id for r in withheld[0][2]] == ["l2"]

    # Case 2: skipped_waiting=[S0(1500), L1], waiting=[S1(1000)], rem=4096.
    # S0 takes 1500 (2596 left); L1 would take 2048 (548 < 1000) -> withhold L1.
    r3 = _req("r3", 25_000, num_computed_tokens=16_000, status=RequestStatus.RUNNING)
    s0 = _req("s0", 1_500, arrival_time=0.5)
    l_only = _req("l_only", 20_000, arrival_time=1.0)
    s_wait = _req("s_wait", 1_000, arrival_time=2.0)
    s_case2 = _scheduler(
        running=[r3],
        skipped_waiting=[s0, l_only],
        waiting=[s_wait],
        max_long_running=1,
        long_prefill_tokens=8192,
        step_fill=True,
        max_num_scheduled_tokens=6144,  # 6144 - 2048 (r3) = 4096 rem_before_shorts
        long_prefill_token_threshold=2048,
    )
    withheld2 = s_case2._hold_excess_long_prompts(throttle_prefills=False)
    assert [r.request_id for r in s_case2.skipped_waiting] == ["s0"]
    assert [r.request_id for r in withheld2[0][2]] == ["l_only"]


def test_warmth_memoized_once_per_waiting_request_per_step(monkeypatch):
    r_run = _req(
        "run_long", 25_000, num_computed_tokens=16_000, status=RequestStatus.RUNNING
    )
    waiting = [
        _req("l1", 20_000, arrival_time=1.0),
        _req("l2", 20_000, arrival_time=2.0),
        _req("s1", 1_000, arrival_time=3.0),
        _req("s2", 1_000, arrival_time=4.0),
    ]
    s = _scheduler(
        running=[r_run],
        waiting=waiting,
        max_long_running=1,
        long_prefill_tokens=8192,
        step_fill=True,
        max_num_scheduled_tokens=4096,
        long_prefill_token_threshold=2048,
    )
    monkeypatch.setattr(
        PrefixAwareScheduler.__mro__[1],
        "_reserve_prefill_lookahead",
        lambda self, req, computed, n: n,
    )

    def _fake_super_schedule(self, throttle_prefills=False):
        # Simulate multiple waiting-loop iterations promoting warmest requests.
        self._promote_warmest(self.waiting)
        self._promote_warmest(self.waiting)
        return SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], resumed_req_ids=set(), num_computed_tokens=[]
            ),
        )

    monkeypatch.setattr(
        PrefixAwareScheduler.__mro__[1], "schedule", _fake_super_schedule
    )
    s.schedule()
    assert s._step_warmth_cache is None
    assert s.kv_cache_manager.coordinator.find_longest_cache_hit.call_count <= len(
        waiting
    )


def test_structured_output_grammar_ready_respects_long_cap():
    r_run = _req(
        "run_long", 24_000, num_computed_tokens=4_000, status=RequestStatus.RUNNING
    )
    r_ready = _req(
        "so_ready",
        20_000,
        status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        structured_output_request=SimpleNamespace(grammar=object()),
    )
    r_pending = _req(
        "so_pending",
        20_000,
        status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        structured_output_request=SimpleNamespace(grammar=None),
    )
    r_error = _req(
        "so_error",
        20_000,
        status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        structured_output_request=SimpleNamespace(grammar=ValueError("bad grammar")),
    )
    s = _scheduler(
        running=[r_run],
        waiting=[r_ready, r_pending, r_error],
        max_long_running=1,
        long_prefill_tokens=8192,
    )
    assert s._uncached_prompt_waiting_tokens(r_ready) == 20_000
    assert s._uncached_prompt_waiting_tokens(r_pending) is None
    assert s._uncached_prompt_waiting_tokens(r_error) is None

    withheld = s._hold_excess_long_prompts(throttle_prefills=False)
    assert [r.request_id for r in withheld[0][2]] == ["so_ready"]
    assert [r.request_id for r in s.waiting] == ["so_pending", "so_error"]


def test_free_sequence_slots_subtracts_streaming_waiting():
    r_run = _req(
        "run_long", 25_000, num_computed_tokens=16_000, status=RequestStatus.RUNNING
    )
    r_short = _req("short", 1_000)
    s = _scheduler(
        running=[r_run],
        waiting=[r_short],
        max_long_running=1,
        long_prefill_tokens=8192,
        step_fill=True,
        max_num_running_reqs=4,
        num_waiting_for_streaming_input=3,
    )
    assert s._free_sequence_slots() == 0
    assert not s._has_non_long_prefill_work()
    assert s._step_fill_slots([r_run], defer_prefills=False) == (0, 0)


def test_deadlock_free_when_running_empty_and_chunk_restored_on_error(monkeypatch):
    r_long1 = _req("long1", 20_000, arrival_time=1.0)
    r_long2 = _req("long2", 20_000, arrival_time=2.0)
    s = _scheduler(
        running=[],
        waiting=[r_long1, r_long2],
        max_long_running=1,
        long_prefill_tokens=8192,
        max_num_scheduled_tokens=4096,
        long_prefill_token_threshold=2048,
    )

    def _boom(self, throttle_prefills=False):
        assert self.scheduler_config.long_prefill_token_threshold == 4096
        assert [r.request_id for r in self.waiting] == ["long1"]
        raise RuntimeError("injected")

    monkeypatch.setattr(PrefixAwareScheduler.__mro__[1], "schedule", _boom)
    with pytest.raises(RuntimeError, match="injected"):
        s.schedule()
    assert s._step_warmth_cache is None
    assert s.scheduler_config.long_prefill_token_threshold == 2048
    assert s._step_fill_defer_long is False
    assert [r.request_id for r in s.waiting] == ["long1", "long2"]


def test_remote_kv_finished_full_hit_clamped_and_not_long():
    r_remote = _req(
        "remote_hit",
        20_000,
        num_computed_tokens=20_000,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    s = _scheduler(waiting=[r_remote], max_long_running=1, long_prefill_tokens=8192)
    assert s._uncached_prompt_waiting_tokens(r_remote) is None
    s.finished_recving_kv_req_ids.add("remote_hit")
    assert s._uncached_prompt_waiting_tokens(r_remote) == 1
    assert not s._is_long_waiting_prompt(r_remote)
