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
"""FirstTokenCoalescingScheduler tests on a real scheduler, through schedule()."""

from types import SimpleNamespace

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
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core.experimental.first_token_coalescing import (
    FirstTokenCoalescingScheduler,
)
from vllm_torchtpu.platforms import tpu_platform

BLOCK_SIZE = 16
MODEL = "facebook/opt-125m"
SCHEDULER_CLS = (
    "vllm_torchtpu.core.experimental.first_token_coalescing."
    "FirstTokenCoalescingScheduler"
)


@pytest.fixture(scope="module")
def shared_model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


def _build(
    model_config, monkeypatch, *, hold_tokens=1000, scheduler_cls=None, num_blocks=64
):
    monkeypatch.setenv("VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS", str(hold_tokens))
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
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
    )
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
    scheduler = (scheduler_cls or FirstTokenCoalescingScheduler)(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    init_none_hash(sha256)
    return scheduler, get_request_block_hasher(BLOCK_SIZE, sha256)


def _request(request_id: str, num_tokens: int, hasher, seed: int) -> Request:
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    return Request(request_id, prompt, params, None, block_hasher=hasher)


def _schedule(scheduler):
    """Schedule a step; returns (output, ids of the requests it samples)."""
    out = scheduler.schedule()
    sampled = {
        rid
        for rid in out.num_scheduled_tokens
        if scheduler.requests[rid].num_computed_tokens
        >= scheduler.requests[rid].num_prompt_tokens
    }
    return out, sampled


def _finish(scheduler, step) -> None:
    out, sampled = step
    req_ids = list(out.num_scheduled_tokens)
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[1] if r in sampled else [] for r in req_ids],
        ),
    )


def _run_group(scheduler, hasher) -> list[dict[str, int]]:
    """Two 96-token prompts arriving together, with async scheduling's one
    step in flight, until both have scheduled their last chunk; returns the
    tokens of each non-empty step."""
    scheduler.add_request(_request("a", 96, hasher, seed=1))
    scheduler.add_request(_request("b", 96, hasher, seed=2))
    steps, in_flight, started = [], [], set()
    while started != {"a", "b"}:
        step = _schedule(scheduler)
        started |= step[1]
        if step[0].num_scheduled_tokens:
            steps.append(dict(step[0].num_scheduled_tokens))
        in_flight.append(step)
        if len(in_flight) == 2:
            _finish(scheduler, in_flight.pop(0))
    return steps


def test_group_last_chunks_run_in_one_step(shared_model_config, monkeypatch):
    scheduler, hasher = _build(shared_model_config, monkeypatch)
    assert _run_group(scheduler, hasher) == [{"a": 64}, {"b": 64}, {"a": 32, "b": 32}]


def test_upstream_starts_the_first_prompt_while_the_second_prefills(
    shared_model_config, monkeypatch
):
    scheduler, hasher = _build(
        shared_model_config, monkeypatch, scheduler_cls=AsyncScheduler
    )
    # `a` decodes in each step that carries the rest of `b`'s prefill.
    assert _run_group(scheduler, hasher) == [
        {"a": 64},
        {"a": 32, "b": 32},
        {"a": 1, "b": 63},
        {"a": 1, "b": 1},
    ]


def test_no_hold_while_a_request_decodes(shared_model_config, monkeypatch):
    scheduler, hasher = _build(shared_model_config, monkeypatch)
    scheduler.add_request(_request("d", 16, hasher, seed=3))
    _finish(scheduler, _schedule(scheduler))
    scheduler.add_request(_request("a", 96, hasher, seed=1))
    scheduler.add_request(_request("b", 96, hasher, seed=2))
    first = _schedule(scheduler)
    assert first[0].num_scheduled_tokens == {"d": 1, "a": 63}
    # `a` is not held for `b`: `d` absorbs the prefill either way.
    second = _schedule(scheduler)
    assert second[0].num_scheduled_tokens["a"] == 33
    assert scheduler.running[0].request_id == "d"


def test_no_hold_when_the_other_prefills_exceed_the_cap(
    shared_model_config, monkeypatch
):
    scheduler, hasher = _build(shared_model_config, monkeypatch, hold_tokens=95)
    scheduler.add_request(_request("a", 96, hasher, seed=1))
    scheduler.add_request(_request("b", 96, hasher, seed=2))
    assert _schedule(scheduler)[0].num_scheduled_tokens == {"a": 64}
    assert _schedule(scheduler)[0].num_scheduled_tokens == {"a": 32, "b": 32}


def test_hold_ends_after_max_steps(shared_model_config, monkeypatch):
    scheduler, hasher = _build(shared_model_config, monkeypatch, hold_tokens=64)
    assert scheduler.max_hold_steps == 2
    scheduler.add_request(_request("a", 96, hasher, seed=1))
    scheduler.add_request(_request("b", 64, hasher, seed=2))
    first = _schedule(scheduler)
    assert first[0].num_scheduled_tokens == {"a": 64}
    _finish(scheduler, first)
    scheduler._held_steps["a"] = scheduler.max_hold_steps
    assert _schedule(scheduler)[0].num_scheduled_tokens == {"a": 32, "b": 32}


def test_hold_does_not_block_a_request_it_keeps_from_admission(
    shared_model_config, monkeypatch
):
    # 9 blocks of 16: `b` cannot be admitted while `a` holds the blocks of
    # its whole prompt, so holding `a` for `b` must not last.
    scheduler, hasher = _build(shared_model_config, monkeypatch, num_blocks=9)
    scheduler.add_request(_request("a", 96, hasher, seed=1))
    scheduler.add_request(_request("b", 96, hasher, seed=2))
    in_flight, started = [], set()
    for _ in range(50):
        step = _schedule(scheduler)
        started |= step[1]
        in_flight.append(step)
        if len(in_flight) == 2:
            _finish(scheduler, in_flight.pop(0))
        if started == {"a", "b"}:
            break
    assert started == {"a", "b"}


def test_held_request_keeps_its_slot(shared_model_config, monkeypatch):
    scheduler, hasher = _build(shared_model_config, monkeypatch)
    scheduler.add_request(_request("a", 96, hasher, seed=1))
    scheduler.add_request(_request("b", 96, hasher, seed=2))
    _schedule(scheduler)
    assert _schedule(scheduler)[0].num_scheduled_tokens == {"b": 64}
    assert {r.request_id for r in scheduler.running} == {"a", "b"}
    assert scheduler.max_num_running_reqs == 8


def test_env_var_is_read_and_skips_the_compile_cache(shared_model_config, monkeypatch):
    scheduler, _ = _build(shared_model_config, monkeypatch, hold_tokens=40960)
    assert scheduler.hold_tokens == 40960
    assert scheduler.max_hold_steps == 641
    assert "VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert "VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS" not in (
        tpu_compiler._tpu_compile_env_factors()
    )


@pytest.mark.parametrize(
    ("scheduler_cls", "async_scheduling", "lora", "error"),
    [
        (None, True, False, None),
        (SCHEDULER_CLS, True, False, None),
        (
            "vllm_torchtpu.core.tpu_scheduler.TpuDpScheduler",
            True,
            False,
            "own scheduler",
        ),
        (None, False, False, "async scheduling"),
        (None, True, True, "LoRA"),
    ],
)
def test_platform_selects_the_scheduler(
    monkeypatch, scheduler_cls, async_scheduling, lora, error
):
    monkeypatch.setenv("VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS", "40960")
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            scheduler_cls=scheduler_cls, async_scheduling=async_scheduling
        ),
        lora_config=object() if lora else None,
    )
    if error:
        with pytest.raises(ValueError, match=error):
            tpu_platform._configure_first_token_coalescing(config)
    else:
        tpu_platform._configure_first_token_coalescing(config)
        assert config.scheduler_config.scheduler_cls == SCHEDULER_CLS
