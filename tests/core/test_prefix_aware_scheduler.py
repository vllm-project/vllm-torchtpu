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
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

BLOCK = 16
STEP_BUDGET = 4096
CHUNK = 2048
LONG_TOKENS = 8192

init_none_hash(sha256)
_HASHER = get_request_block_hasher(BLOCK, sha256)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama-paw-short-tokens")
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
    short_prompts: str = "first",
    short_tokens: int | None = 0,
    take_oldest: bool = False,
    max_long_running: int = 0,
    long_tokens: int = LONG_TOKENS,
    step_fill: bool = False,
    budget: int = STEP_BUDGET,
    chunk: int = CHUNK,
    max_num_seqs: int = 16,
    num_blocks: int = 30_000,
    max_model_len: int = 262144,
) -> PrefixAwareScheduler:
    monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", short_prompts)
    if short_tokens is None:
        monkeypatch.delenv("TPU_PREFIX_AWARE_SHORT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_TOKENS", str(short_tokens))
    monkeypatch.setenv(
        "TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK", "1" if take_oldest else "0"
    )
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_LONG_RUNNING", str(max_long_running))
    monkeypatch.setenv("TPU_PREFIX_AWARE_LONG_TOKENS", str(long_tokens))
    monkeypatch.setenv("TPU_PREFIX_AWARE_STEP_FILL", "1" if step_fill else "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX", "0")
    monkeypatch.setenv("VLLM_TPU_FOLLOW_SHARED_PREFIX", "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_TIER_WARMTH", "0")
    monkeypatch.setenv("TPU_PREFIX_AWARE_MAX_WAIT_S", "0")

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
        policy="fcfs",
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
    vllm_config.compilation_config.compile_sizes = [16, 512, 1024, 2048, budget]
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


def _make_request(req_id: str, tokens: list[int], *, max_tokens: int = 1) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        block_hasher=_HASHER,
    )


def _step_sync(scheduler: PrefixAwareScheduler) -> dict[str, int]:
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


@pytest.mark.parametrize("short_tokens", [None, 0, -1])
def test_short_tokens_default_keeps_step_over_chunk_formula(
    model_dir: str, monkeypatch: pytest.MonkeyPatch, short_tokens: int | None
) -> None:
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        short_prompts="first",
        short_tokens=short_tokens,
        budget=4096,
        chunk=2048,
    )
    assert sched.short_prompt_tokens == 8192

    sched_off = _make_scheduler(
        model_dir,
        monkeypatch,
        short_prompts="off",
        short_tokens=2048,
        budget=4096,
        chunk=2048,
    )
    assert sched_off.short_prompt_tokens is None


def test_short_tokens_2048_band_classification_and_step_behavior(
    model_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched = _make_scheduler(
        model_dir,
        monkeypatch,
        short_prompts="first",
        short_tokens=2048,
        take_oldest=False,
        max_long_running=1,
        long_tokens=8192,
        step_fill=True,
        budget=4096,
        chunk=2048,
    )
    assert sched.short_prompt_tokens == 2048
    assert sched.long_prefill_tokens == 8192

    # 1. Lone long prefill (>8192) with no admittable non-long work expands to full
    #    4096 step while holding a second long prefill in waiting.
    long_1 = _make_request("long_1", _prompt(1, 16_384))
    long_2 = _make_request("long_2", _prompt(2, 20_480))
    sched.add_request(long_1)
    sched.add_request(long_2)
    step1 = _step_sync(sched)
    assert step1 == {"long_1": 4096}
    assert not sched._is_short_prompt(long_1)
    assert sched._is_admitted_long_prefill(long_1)

    # 2. Boundary classification while long_1 is running:
    #    - <=2048 uncached -> short (reserved by _short_waiting_chunks, not long)
    #    - 2049..8192 uncached -> medium (neither short nor long: NOT in
    #      _short_waiting_chunks, NOT held by max_long_running=1)
    short_boundary = _make_request("short_2048", _prompt(3, 2048))
    med_low = _make_request("med_2049", _prompt(4, 2049))
    med_high = _make_request("med_8192", _prompt(5, 8192))

    sched.add_request(med_low)
    sched.add_request(med_high)
    assert sched._short_waiting_chunks() == []
    assert not sched._is_long_waiting_prompt(med_low)
    assert not sched._is_long_waiting_prompt(med_high)
    assert sched._has_non_long_prefill_work()

    # Step 2: med_2049 (admitted ahead of med_8192 & held long_2) shares the 4096
    # step with long_1 (2048 chunk each) without reserving short-prompt budget.
    step2 = _step_sync(sched)
    assert step2 == {"long_1": 2048, "med_2049": 2048}
    assert not sched._is_short_prompt(med_2049 := sched.requests["med_2049"])
    assert not sched._is_admitted_long_prefill(med_2049)

    # 3. Now add short_2048 (<=2048 uncached) while BOTH long_1 (oldest running
    #    non-short prefill) AND med_2049 (1 remaining prefill token, running
    #    non-short prefill) are in self.running, plus med_8192 is in waiting:
    #    - short_2048 is classified as short (_short_waiting_chunks == [2048]).
    #    - Oldest running non-short prefill (long_1) keeps its full 2048 chunk.
    #    - Running med_2049 is capped to 0 so short_2048 gets its reserved 2048
    #      chunk alongside long_1's protected 2048 chunk!
    sched.add_request(short_boundary)
    assert sched._short_waiting_chunks() == [2048]
    step3 = _step_sync(sched)
    assert step3 == {"long_1": 2048, "short_2048": 2048}
    assert "med_2049" not in step3

    # Drain med_2049 (1 token left) and med_8192 (4 chunks of 2048).
    # Note short_2048 finished its 1-step prefill + 1-token output in step3!
    step4 = _step_sync(sched)
    assert step4 == {"long_1": 2048, "med_2049": 1, "med_8192": 2047}
    assert not sched._is_short_prompt(sched.requests["med_8192"])
    assert not sched._is_admitted_long_prefill(sched.requests["med_8192"])

    # Drain remaining med_8192 prefill so only long work remains.
    while "med_8192" in sched.requests:
        _step_sync(sched)

    # 4. Once no non-long work is running or admittable in waiting, a lone running
    #    long prefill expands back to the full 4096 step!
    sched_lone = _make_scheduler(
        model_dir,
        monkeypatch,
        short_prompts="first",
        short_tokens=2048,
        take_oldest=False,
        max_long_running=1,
        long_tokens=8192,
        step_fill=True,
        budget=4096,
        chunk=2048,
    )
    lone_long = _make_request("lone_long", _prompt(10, 16_384))
    queued_long = _make_request("queued_long", _prompt(11, 16_384))
    sched_lone.add_request(lone_long)
    sched_lone.add_request(queued_long)
    assert _step_sync(sched_lone) == {"lone_long": 4096}
    assert _step_sync(sched_lone) == {"lone_long": 4096}
