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
"""CPU unit and integration tests for PrefixForkScheduler."""

from __future__ import annotations

import array
import ast
import dataclasses
import pathlib
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import LlamaConfig
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.core import fork_plan
from vllm_torchtpu.core.prefix_fork_scheduler import (
    COALESCE_MAX_WAIT_FLOOR_MS,
    ForkSchedulerOutput,
    PrefixForkScheduler,
    build_fork_step_plan,
    resolve_fork_bucket_ladder,
)
from vllm_torchtpu.platforms.tpu_platform import _get_token_paddings
from vllm_torchtpu.runner import utils as runner_utils

BLOCK_SIZE = 16
EOS_TOKEN_ID = 127
_none_hash_initialized = False


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


class _StubRequest:
    """Hashable minimal stand-in for vLLM ``Request`` in scheduler unit tests."""

    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


def _make_request(
    req_id: str,
    prompt_token_ids: list[int] | array.array,
    *,
    max_tokens: int = 1,
    num_computed_tokens: int = 0,
    logprob_token_ids: list[int] | None = None,
    prompt_logprobs: int | None = None,
    prompt_embeds: object | None = None,
    mm_features: list | None = None,
    lora_request: object | None = None,
    use_structured_output: bool = False,
    pooling_params: object | None = None,
    kv_transfer_params: dict | None = None,
    resumable: bool = False,
    status: RequestStatus = RequestStatus.WAITING,
) -> _StubRequest:
    sp = SimpleNamespace(
        max_tokens=max_tokens,
        logprob_token_ids=logprob_token_ids,
        prompt_logprobs=prompt_logprobs,
    )
    prompt_buf = (
        prompt_token_ids
        if isinstance(prompt_token_ids, array.array)
        else list(prompt_token_ids)
    )
    events: list[tuple[object, float]] = []
    req = _StubRequest(
        request_id=req_id,
        prompt_token_ids=prompt_buf,
        prefill_token_ids=list(prompt_buf),
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=None,
        replay_start=0,
        num_prompt_tokens=len(prompt_buf),
        num_tokens=len(prompt_buf),
        num_computed_tokens=num_computed_tokens,
        num_output_placeholders=0,
        sampling_params=sp,
        pooling_params=pooling_params,
        mm_features=mm_features if mm_features is not None else [],
        lora_request=lora_request,
        use_structured_output=use_structured_output,
        kv_transfer_params=kv_transfer_params,
        resumable=resumable,
        status=status,
        prefill_stats=None,
        events=events,
        record_event=lambda event_type, ts: events.append((event_type, ts)),
    )
    return req


def _make_scheduler(
    requests: list[_StubRequest],
    *,
    fork_coalesce_ms: float = 4.0,
    max_fork_tokens: int = 20480,
    max_num_running_reqs: int = 64,
    num_kv_groups: int = 2,
    running: list[_StubRequest] | None = None,
    kv_holding_waiting: list[_StubRequest] | None = None,
    connector: object | None = None,
    pause_state: PauseState = PauseState.UNPAUSED,
    policy: SchedulingPolicy = SchedulingPolicy.FCFS,
    enable_caching: bool = False,
    log_stats: bool = False,
    model_uses_mrope: bool = False,
) -> tuple[PrefixForkScheduler, _FakeClock]:
    sched = PrefixForkScheduler.__new__(PrefixForkScheduler)
    queue = FCFSRequestQueue()
    for req in requests:
        queue.add_request(req)
    sched.waiting = queue
    kv_holding_queue = FCFSRequestQueue()
    for req in kv_holding_waiting or ():
        kv_holding_queue.add_request(req)
    sched.kv_holding_waiting = kv_holding_queue
    sched.running = list(running) if running is not None else []
    sched.requests = {
        r.request_id: r
        for r in list(requests) + list(sched.running) + list(kv_holding_waiting or ())
    }
    sched.finished_req_ids = set()
    sched.reset_preempted_req_ids = set()
    sched.max_num_running_reqs = max_num_running_reqs
    sched._pause_state = pause_state
    sched.policy = policy
    sched.connector = connector
    sched.kv_cache_manager = SimpleNamespace(enable_caching=enable_caching)
    sched.log_stats = log_stats
    sched.model_uses_mrope = model_uses_mrope
    sched._fork_enabled = (
        connector is None and policy == SchedulingPolicy.FCFS and not enable_caching
    )
    sched.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[object() for _ in range(num_kv_groups)]
    )
    sched.current_step = 0
    sched.defer_block_free = False
    sched.sched_step_seq = 0
    sched._fork_coalesce_ms = fork_coalesce_ms
    sched._max_fork_tokens = max_fork_tokens
    sched._max_fork_prefixes = min(sched.MAX_FORK_PREFIXES, max_num_running_reqs)
    sched._max_fork_branches = min(sched.MAX_FORK_BRANCHES, max_num_running_reqs)
    sched._in_flight_fork_req_ids = set()
    sched._fork_first_seen_time = {}
    sched._last_step_was_fork = False
    clock = _FakeClock()
    sched._clock = clock

    def _update_after_schedule(scheduler_output: SchedulerOutput) -> None:
        if scheduler_output.preempted_req_ids:
            sched.reset_preempted_req_ids.difference_update(
                scheduler_output.preempted_req_ids
            )
        for req_id, n_toks in scheduler_output.num_scheduled_tokens.items():
            req = sched.requests[req_id]
            req.num_computed_tokens += n_toks
            if req.num_computed_tokens >= req.num_tokens:
                req.num_output_placeholders += 1

    sched._update_after_schedule = _update_after_schedule  # type: ignore[method-assign]
    return sched, clock


@pytest.fixture(scope="module")
def tiny_llama_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-llama-fork")
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=2048,
    ).save_pretrained(model_dir)
    return str(model_dir)


def _create_real_scheduler(
    model_dir: str,
    *,
    fork_coalesce_ms: float = 0.0,
    num_blocks: int = 32,
    policy: str = "fcfs",
    enable_fork_flag: bool = True,
    enable_prefix_caching: bool = False,
    log_stats: bool = False,
    include_mamba_group: bool = False,
    compile_sizes: list[int] | None = None,
) -> PrefixForkScheduler:
    model_config = ModelConfig(
        model=model_dir,
        tokenizer=model_dir,
        dtype="float16",
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        async_scheduling=True,
        watermark=0.0,
        policy=policy,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
        mamba_cache_mode="align"
        if include_mamba_group and enable_prefix_caching
        else "none",
    )
    cache_config.num_gpu_blocks = num_blocks
    additional_config: dict[str, object] = {
        additional_config_flags.FORK_COALESCE_MS_KEY: fork_coalesce_ms,
    }
    if enable_fork_flag:
        additional_config[additional_config_flags.FORK_PREFILL_KEY] = True
    compilation_config = (
        CompilationConfig(compile_sizes=compile_sizes)
        if compile_sizes is not None
        else CompilationConfig()
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        compilation_config=compilation_config,
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config=additional_config,
    )
    register_all_kvcache_specs(vllm_config)
    kv_spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float16,
    )
    kv_cache_groups = [KVCacheGroupSpec(["layer0"], kv_spec)]
    if include_mamba_group:
        mamba_spec = MambaSpec(
            shapes=((4, 16), (2, 16, 16)),
            dtypes=(torch.float16, torch.float32),
            block_size=BLOCK_SIZE,
            mamba_type="gdn",
            mamba_cache_mode="align" if enable_prefix_caching else "none",
        )
        kv_cache_groups.append(KVCacheGroupSpec(["mamba0"], mamba_spec))
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=kv_cache_groups,
    )
    return PrefixForkScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        structured_output_manager=StructuredOutputManager(vllm_config),
        log_stats=log_stats,
    )


def _real_request(
    req_id: str,
    prompt_token_ids: list[int],
    *,
    max_tokens: int = 1,
) -> Request:
    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True
    sp = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    sp.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=req_id,
        prompt_token_ids=list(prompt_token_ids),
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _runner_output(req_ids: list[str], token: int = 42) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[token] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_config_flags_and_bucket_ladder():
    assert additional_config_flags.FORK_PREFILL_KEY == "tpu_fork_prefill"
    assert additional_config_flags.FORK_COALESCE_MS_KEY == "fork_coalesce_ms"
    assert (
        additional_config_flags.FORK_PREFILL_KEY
        in runner_utils.HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    )
    assert (
        additional_config_flags.FORK_COALESCE_MS_KEY
        in runner_utils.HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    )

    cfg_default = SimpleNamespace(additional_config={})
    assert not additional_config_flags.additional_config_bool(
        cfg_default, additional_config_flags.FORK_PREFILL_KEY
    )
    assert additional_config_flags.fork_coalesce_ms(cfg_default) == 0.0

    # Non-512-multiple caps keep DEFAULT_FORK_LADDER entries <= cap when
    # compile_sizes is None (matching TpuPlatform._get_token_paddings).
    cfg_cap = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=3000),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=3000),
        compilation_config=SimpleNamespace(compile_sizes=None),
    )
    ladder = resolve_fork_bucket_ladder(cfg_cap)
    assert ladder == (512, 1024, 2048)
    assert all(b % 512 == 0 and b <= 3000 for b in ladder)

    # When compilation_config.compile_sizes is configured, derive 512-aligned
    # buckets directly from it so operators can drop/customize fork buckets.
    cfg_compile = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        compilation_config=SimpleNamespace(
            compile_sizes=[16, 64, 256, 512, 1000, 1024, 3072, 4096, 8192]
        ),
    )
    assert resolve_fork_bucket_ladder(cfg_compile) == (512, 1024, 3072, 4096)

    # Explicit compile_sizes=[] or compile_sizes without any valid 512-multiple
    # in [512, cap] fails fast rather than falling back to DEFAULT_FORK_LADDER.
    for bad_sizes in ([], [16, 32, 256, 600]):
        cfg_no_aligned = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=4096),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            compilation_config=SimpleNamespace(compile_sizes=bad_sizes),
        )
        with pytest.raises(ValueError, match="compile_sizes"):
            resolve_fork_bucket_ladder(cfg_no_aligned)

    # Caps below the 512 minimum tile alignment (including 0 and negative) fail fast.
    for bad_cap in (0, 256, -128):
        cfg_too_small = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=bad_cap),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=bad_cap),
            compilation_config=SimpleNamespace(compile_sizes=None),
        )
        with pytest.raises(ValueError, match=">= 512"):
            resolve_fork_bucket_ladder(cfg_too_small)

    # Default fallback ladder (standalone callers with compile_sizes=None) is
    # power-of-two up to MAX_TARGET_PACKED_TOKENS; on TPU, TpuPlatform populates
    # compile_sizes and operators add custom buckets such as 18432 via
    # compile_sizes or TPU_TOKEN_BUCKET_EXTRA.
    full_ladder = resolve_fork_bucket_ladder(None)
    assert full_ladder == (512, 1024, 2048, 4096, 8192, 16384, 20480)
    assert all(b % 512 == 0 for b in full_ladder)

    # Exercise TpuPlatform's real default compile_sizes helper at 20480 and
    # non-512-multiple 12000, plus explicit 18432 customization.
    tpu_20k = _get_token_paddings(min_token_size=16, max_token_size=20480)
    cfg_tpu_20k = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=24576),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=20480),
        compilation_config=SimpleNamespace(compile_sizes=tpu_20k),
    )
    assert resolve_fork_bucket_ladder(cfg_tpu_20k) == (
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        20480,
    )

    tpu_12k = _get_token_paddings(min_token_size=16, max_token_size=12000)
    cfg_tpu_12k = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=12000),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=12000),
        compilation_config=SimpleNamespace(compile_sizes=tpu_12k),
    )
    assert resolve_fork_bucket_ladder(cfg_tpu_12k) == (512, 1024, 2048, 4096, 8192)

    tpu_20k_extra = _get_token_paddings(
        min_token_size=16,
        max_token_size=20480,
        extra_bucket_sizes=[18432],
    )
    cfg_tpu_extra = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=24576),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=20480),
        compilation_config=SimpleNamespace(compile_sizes=tpu_20k_extra),
    )
    assert 18432 in resolve_fork_bucket_ladder(cfg_tpu_extra)

    cfg_small = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(compile_sizes=None),
    )
    assert resolve_fork_bucket_ladder(cfg_small) == (512, 1024, 2048, 4096)

    cfg_custom = SimpleNamespace(
        additional_config={"tpu_fork_prefill": True, "fork_coalesce_ms": 2.5}
    )
    assert additional_config_flags.additional_config_bool(
        cfg_custom, additional_config_flags.FORK_PREFILL_KEY
    )
    assert additional_config_flags.fork_coalesce_ms(cfg_custom) == 2.5

    for bad_ms in (-1.0, True, "4.0", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fork_coalesce_ms"):
            additional_config_flags.fork_coalesce_ms(
                SimpleNamespace(additional_config={"fork_coalesce_ms": bad_ms})
            )


def test_module_layering_and_zero_copy_token_buffer_views():
    # core/fork_plan.py must stay free of AsyncScheduler, runner/, and torch_tpu.
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    plan_src = (repo_root / "src/vllm_torchtpu/core/fork_plan.py").read_text()
    plan_imports = {
        node.module
        for node in ast.walk(ast.parse(plan_src))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any("async_scheduler" in m for m in plan_imports)
    assert not any(m.startswith("vllm_torchtpu.runner") for m in plan_imports)
    assert not any("torch_tpu" in m for m in plan_imports)

    # core/prefix_fork_scheduler.py must not import from runner/.
    sched_src = (
        repo_root / "src/vllm_torchtpu/core/prefix_fork_scheduler.py"
    ).read_text()
    sched_imports = {
        node.module
        for node in ast.walk(ast.parse(sched_src))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any(m.startswith("vllm_torchtpu.runner") for m in sched_imports)

    # array.array (like vLLM TokenBuffer) produces a zero-copy NumPy view.
    buf_a = array.array("i", list(range(300)) + [10, 11])
    buf_b = array.array("i", list(range(300)) + [20, 21])
    view_a = fork_plan._as_token_view(buf_a)
    assert np.shares_memory(view_a, np.frombuffer(buf_a, dtype=np.int32))
    plan, selected = build_fork_step_plan(
        [_make_request("arr0", buf_a), _make_request("arr1", buf_b)],
        max_tokens=1024,
        max_reqs=8,
        min_prefix_len=256,
    )
    assert [r.request_id for r in selected] == ["arr0", "arr1"]
    assert len(plan.groups) == 1
    assert len(plan.groups[0].prefix_token_ids) == 300
    assert plan.groups[0].branch_suffix_token_ids == [[10, 11], [20, 21]]


def test_build_fork_step_plan_boundaries():
    # 1. Multiple prefix groups (j > 0) + identical prompts (m == 0) in one step.
    p_a = [1 + (i % 50) for i in range(300)]
    p_b = [60 + (i % 50) for i in range(280)]
    reqs_multi = [
        _make_request("a0", p_a + [10, 11]),
        # Identical to a0 -> LCP covers full prompt.
        _make_request("a1", p_a + [10, 11]),
        _make_request("b0", p_b + [20, 21, 22]),
        _make_request("b1", p_b + [30, 31]),
    ]
    plan, selected = build_fork_step_plan(
        reqs_multi, max_tokens=2048, max_reqs=16, min_prefix_len=256
    )
    assert [r.request_id for r in selected] == ["a0", "a1", "b0", "b1"]
    assert len(plan.groups) == 2
    assert plan.groups[0].branch_req_ids == ["a0", "a1"]
    assert plan.groups[0].branch_suffix_token_ids == [[], []]
    assert plan.groups[1].branch_req_ids == ["b0", "b1"]
    assert plan.groups[1].branch_suffix_token_ids == [[20, 21, 22], [30, 31]]
    assert plan.total_packed_tokens == (302) + (280 + 3 + 2)

    # 2. Shorter-LCP shrinkage (delta > 0) on an existing >=2-req group.
    base = [1 + (i % 40) for i in range(300)]
    ext = [7] * 40
    r0 = _make_request("s0", base + ext + [100, 101])
    r1 = _make_request("s1", base + ext + [102, 103])
    r2 = _make_request("s2", base + [104, 105])  # shrinks prefix from 340 -> 300
    plan_shrink, sel_shrink = build_fork_step_plan(
        [r0, r1, r2], max_tokens=2048, max_reqs=8, min_prefix_len=256
    )
    assert len(sel_shrink) == 3
    assert len(plan_shrink.groups) == 1
    assert len(plan_shrink.groups[0].prefix_token_ids) == 300
    assert [len(s) for s in plan_shrink.groups[0].branch_suffix_token_ids] == [
        42,
        42,
        2,
    ]
    assert plan_shrink.total_packed_tokens == 300 + 42 + 42 + 2

    # 3. Reject joining a large group when prefix shrinkage makes
    # added_tokens >= prompt_len: r_short must form its own singleton group.
    big_group = [
        _make_request(f"g{i}", base + [50] * 100 + [200 + i]) for i in range(6)
    ]
    r_short = _make_request("short_lcp", base + [99] * 5)
    plan_split, sel_split = build_fork_step_plan(
        big_group + [r_short], max_tokens=2048, max_reqs=16, min_prefix_len=256
    )
    assert len(sel_split) == 7
    assert len(plan_split.groups) == 2
    assert plan_split.groups[1].branch_req_ids == ["short_lcp"]
    assert plan_split.groups[1].branch_suffix_token_ids == [[]]

    # 4. Enforce max_prefixes, max_branches, and max_tokens limits strictly.
    distinct = [_make_request(f"d{i}", [i + 1] * 260) for i in range(4)]
    plan_p, sel_p = build_fork_step_plan(
        distinct, max_tokens=2048, max_reqs=16, max_prefixes=2
    )
    assert len(sel_p) == 2
    assert len(plan_p.groups) == 2

    siblings = [_make_request(f"sib{i}", p_a + [i, i + 1]) for i in range(5)]
    plan_b, sel_b = build_fork_step_plan(
        siblings, max_tokens=2048, max_reqs=16, max_prefixes=1, max_branches=3
    )
    assert len(sel_b) == 3
    assert len(plan_b.groups[0].branch_req_ids) == 3

    plan_t, sel_t = build_fork_step_plan(
        siblings, max_tokens=306, max_reqs=16, max_prefixes=1, max_branches=16
    )
    assert len(sel_t) == 3
    assert plan_t.total_packed_tokens == 306


def test_shared_prefix_coalescing_twenty_siblings_and_hard_wait_cap():
    shared_prefix = list(range(1000, 1000 + 512))
    reqs = [
        _make_request(
            f"r{i}",
            shared_prefix + [50_000 + i * 100 + j for j in range(32)],
            logprob_token_ids=[10, 20],
        )
        for i in range(20)
    ]
    sched, clock = _make_scheduler(reqs[:5], fork_coalesce_ms=4.0, num_kv_groups=2)

    # First 5 siblings arrive at t=0: micro-coalescing holds (< 4 ms).
    out0 = sched.schedule()
    assert out0.total_num_scheduled_tokens == 0
    assert not isinstance(out0, ForkSchedulerOutput)

    # Remaining 15 siblings arrive at t=2 ms; idle-tail window still < 4 ms -> holds.
    clock.advance_ms(2.0)
    for req in reqs[5:]:
        sched.waiting.add_request(req)
        sched.requests[req.request_id] = req
    out1 = sched.schedule()
    assert out1.total_num_scheduled_tokens == 0

    # At t=4.1 ms (2.1 ms since newest sibling), sliding idle-tail still holds.
    clock.advance_ms(2.1)
    out2 = sched.schedule()
    assert out2.total_num_scheduled_tokens == 0

    # At t=6.2 ms (4.2 ms since newest sibling), all K=20 coalesce into one step.
    clock.advance_ms(2.1)
    out = sched.schedule()
    assert isinstance(out, ForkSchedulerOutput)
    assert out.fork_plan is not None
    assert len(out.fork_plan.groups) == 1
    grp = out.fork_plan.groups[0]
    assert len(grp.prefix_token_ids) == 512
    assert grp.branch_req_ids == [f"r{i}" for i in range(20)]
    assert all(len(sfx) == 32 for sfx in grp.branch_suffix_token_ids)
    assert out.fork_plan.total_packed_tokens == 512 + 20 * 32
    assert out.fork_plan.num_reqs == 20
    for new_req in out.scheduled_new_reqs:
        assert new_req.block_ids == ([], [])

    # Continuous arrivals cannot delay past COALESCE_MAX_WAIT_FLOOR_MS (100 ms).
    r_first = _make_request("cap0", shared_prefix + [1, 2])
    sched_cap, clock_cap = _make_scheduler([r_first], fork_coalesce_ms=4.0)
    assert sched_cap.schedule().total_num_scheduled_tokens == 0
    clock_cap.advance_ms(COALESCE_MAX_WAIT_FLOOR_MS + 1.0)
    r_fresh = _make_request("cap1", shared_prefix + [3, 4])
    sched_cap.waiting.add_request(r_fresh)
    sched_cap.requests["cap1"] = r_fresh
    out_cap = sched_cap.schedule()
    assert isinstance(out_cap, ForkSchedulerOutput)
    assert out_cap.fork_plan is not None and out_cap.fork_plan.num_reqs == 2

    # Zero-wait same-tick grouping (fork_coalesce_ms=0.0) coalesces immediately.
    batched_reqs = [
        _make_request(
            f"batched_{i}", shared_prefix + [90_000 + i * 10 + j for j in range(16)]
        )
        for i in range(15)
    ]
    sched_zero, _ = _make_scheduler(batched_reqs, fork_coalesce_ms=0.0)
    out_zero = sched_zero.schedule()
    assert isinstance(out_zero, ForkSchedulerOutput)
    assert out_zero.fork_plan is not None
    assert out_zero.fork_plan.num_reqs == 15
    assert out_zero.fork_plan.total_packed_tokens == 512 + 15 * 16


def test_fork_scheduler_output_survives_pickle_and_dataclasses_replace():
    shared = list(range(300))
    reqs = [
        _make_request("a", shared + [1, 2, 3]),
        _make_request("b", shared + [4, 5, 6]),
    ]
    sched, _ = _make_scheduler(reqs, fork_coalesce_ms=0.0)
    out = sched.schedule()
    assert isinstance(out, ForkSchedulerOutput)
    assert out.fork_plan is not None

    unpickled = pickle.loads(pickle.dumps(out))
    assert isinstance(unpickled, ForkSchedulerOutput)
    assert unpickled.fork_plan == out.fork_plan

    replaced = dataclasses.replace(out, kv_cache_block_copies=None)
    assert isinstance(replaced, ForkSchedulerOutput)
    assert replaced.fork_plan == out.fork_plan


@pytest.mark.parametrize(
    "ineligible_kwargs",
    [
        {"max_tokens": 8},
        {"num_computed_tokens": 16},
        {"prompt_logprobs": 1},
        {"prompt_embeds": object()},
        {"mm_features": [object()]},
        {"lora_request": object()},
        {"use_structured_output": True},
        {"pooling_params": object()},
        {"kv_transfer_params": {"remote_host": "10.0.0.1"}},
        {"resumable": True},
        {"status": RequestStatus.WAITING_FOR_REMOTE_KVS},
    ],
)
def test_negative_control_ineligible_requests_never_enter_fork_path(
    ineligible_kwargs: dict,
):
    shared = list(range(512))
    r0 = _make_request("inelig_0", shared + [1, 2], **ineligible_kwargs)
    r1 = _make_request("inelig_1", shared + [3, 4], **ineligible_kwargs)
    sched, _ = _make_scheduler([r0, r1], fork_coalesce_ms=0.0)
    assert not sched._is_fork_eligible(r0)

    sentinel = SchedulerOutput.make_empty()
    with patch.object(AsyncScheduler, "schedule", return_value=sentinel) as mock_super:
        out = sched.schedule()
    assert out is sentinel
    assert not isinstance(out, ForkSchedulerOutput)
    mock_super.assert_called_once()


def test_kv_connector_and_priority_policy_disable_fork_and_log_warning(
    tiny_llama_dir: str,
):
    shared = list(range(512))
    r0 = _make_request("pd0", shared + [1, 2])
    r1 = _make_request("pd1", shared + [3, 4])

    # Active KV connector (e.g., TPU P/D producer or offload connector).
    sched_conn, _ = _make_scheduler([r0, r1], fork_coalesce_ms=0.0, connector=object())
    assert sched_conn._fork_enabled is False
    assert not sched_conn._is_fork_eligible(r0)
    sentinel = SchedulerOutput.make_empty()
    with patch.object(AsyncScheduler, "schedule", return_value=sentinel) as mock_super:
        assert sched_conn.schedule() is sentinel
    mock_super.assert_called_once()

    # Non-FCFS scheduling policy.
    sched_prio, _ = _make_scheduler(
        [r0, r1], fork_coalesce_ms=0.0, policy=SchedulingPolicy.PRIORITY
    )
    assert sched_prio._fork_enabled is False
    with patch.object(AsyncScheduler, "schedule", return_value=sentinel) as mock_super:
        assert sched_prio.schedule() is sentinel
    mock_super.assert_called_once()

    # Real __init__ computes _fork_enabled=False and logs a warning naming the
    # reason for both priority scheduling and an active KV connector.
    # Leave tpu_fork_prefill unset so these standalone PrefixForkScheduler.__init__
    # tests stay decoupled from platform-level startup validation (wired in #4382).
    with patch("vllm_torchtpu.core.prefix_fork_scheduler.logger.warning") as warn_mock:
        real_prio = _create_real_scheduler(
            tiny_llama_dir,
            fork_coalesce_ms=0.0,
            policy="priority",
            enable_fork_flag=False,
        )
    assert real_prio._fork_enabled is False
    warn_mock.assert_called_once()
    assert "'priority'" in warn_mock.call_args[0][1]
    assert "FCFS" in warn_mock.call_args[0][1]

    orig_init = AsyncScheduler.__init__

    def _init_with_connector(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.connector = object()

    with (
        patch.object(AsyncScheduler, "__init__", _init_with_connector),
        patch("vllm_torchtpu.core.prefix_fork_scheduler.logger.warning") as warn_conn,
    ):
        real_conn = _create_real_scheduler(
            tiny_llama_dir,
            fork_coalesce_ms=0.0,
            enable_fork_flag=False,
        )
    assert real_conn._fork_enabled is False
    warn_conn.assert_called_once()
    assert "KV connector" in warn_conn.call_args[0][1]


@pytest.mark.parametrize(
    ("pause_state", "throttle_prefills"),
    [
        (PauseState.PAUSED_NEW, False),
        (PauseState.PAUSED_ALL, False),
        (PauseState.UNPAUSED, True),
    ],
)
def test_pause_and_throttle_prefills_bypass_fork_path(
    pause_state: PauseState, throttle_prefills: bool
):
    shared = list(range(512))
    reqs = [
        _make_request("p0", shared + [1, 2]),
        _make_request("p1", shared + [3, 4]),
    ]
    sched, _ = _make_scheduler(reqs, fork_coalesce_ms=0.0, pause_state=pause_state)
    sentinel = SchedulerOutput.make_empty()
    with patch.object(AsyncScheduler, "schedule", return_value=sentinel) as mock_super:
        out = sched.schedule(throttle_prefills=throttle_prefills)
    assert out is sentinel
    assert not isinstance(out, ForkSchedulerOutput)
    mock_super.assert_called_once_with(throttle_prefills)


def test_kv_holding_waiting_prevents_starvation_and_coalesce_hold():
    shared = list(range(512))
    r0 = _make_request("f0", shared + [1, 2])
    r1 = _make_request("f1", shared + [3, 4])
    held = _make_request("kv_held", [9] * 64, max_tokens=8)

    # With a request in kv_holding_waiting, coalesce hold must NOT fire on step 1,
    # and step 2 must alternate to AsyncScheduler.schedule() instead of starving it.
    sched, _ = _make_scheduler(
        [r0, r1], fork_coalesce_ms=10.0, kv_holding_waiting=[held]
    )
    out1 = sched.schedule()
    assert isinstance(out1, ForkSchedulerOutput)

    # Enqueue more fork traffic while kv_holding_waiting is still non-empty.
    r2 = _make_request("f2", shared + [5, 6])
    sched.waiting.add_request(r2)
    sched.requests["f2"] = r2
    sentinel = SchedulerOutput.make_empty()
    with patch.object(AsyncScheduler, "schedule", return_value=sentinel) as mock_super:
        out2 = sched.schedule()
    assert out2 is sentinel
    mock_super.assert_called_once()


def test_coalesce_bypass_guards_dispatch_immediately():
    shared = list(range(512))

    # 1. Waiting generative request bypasses coalesce hold.
    sched_gen, _ = _make_scheduler(
        [
            _make_request("f0", shared + [1, 2]),
            _make_request("g0", [7] * 32, max_tokens=4),
        ],
        fork_coalesce_ms=10.0,
    )
    out_gen = sched_gen.schedule()
    assert isinstance(out_gen, ForkSchedulerOutput)

    # 2. Earlier fork step still in flight bypasses coalesce hold.
    in_flight = _make_request("in_flight", shared + [9, 10])
    sched_pipe, _ = _make_scheduler(
        [_make_request("f1", shared + [11, 12])],
        fork_coalesce_ms=10.0,
        running=[in_flight],
    )
    sched_pipe._in_flight_fork_req_ids.add("in_flight")
    out_pipe = sched_pipe.schedule()
    assert isinstance(out_pipe, ForkSchedulerOutput)

    # 3. Packed tokens filling _max_fork_tokens flushes immediately.
    sched_tok, _ = _make_scheduler(
        [_make_request("full_tok", [1] * 512)],
        fork_coalesce_ms=10.0,
        max_fork_tokens=512,
    )
    out_tok = sched_tok.schedule()
    assert isinstance(out_tok, ForkSchedulerOutput)

    # 4. Request count filling available_reqs (including when
    # max_num_running_reqs > FORK_SCAN_WINDOW) flushes immediately.
    sched_req, _ = _make_scheduler(
        [_make_request("r0", shared + [1]), _make_request("r1", shared + [2])],
        fork_coalesce_ms=10.0,
        max_num_running_reqs=2,
    )
    out_req = sched_req.schedule()
    assert isinstance(out_req, ForkSchedulerOutput)

    sched_win, _ = _make_scheduler(
        [_make_request(f"w{i}", shared + [i]) for i in range(6)],
        fork_coalesce_ms=10.0,
        max_num_running_reqs=512,
    )
    sched_win.FORK_SCAN_WINDOW = 4
    out_win = sched_win.schedule()
    assert isinstance(out_win, ForkSchedulerOutput)
    assert out_win.fork_plan is not None and out_win.fork_plan.num_reqs == 4
    assert out_win.fork_plan.groups[0].branch_req_ids == ["w0", "w1", "w2", "w3"]
    assert [r.request_id for r in sched_win.waiting] == ["w4", "w5"]

    # Requests beyond FORK_SCAN_WINDOW are not inspected during the current step:
    # with _last_step_was_fork=True, seeing late_gen would force alternation to
    # AsyncScheduler instead of returning a ForkSchedulerOutput.
    beyond_reqs = [_make_request(f"b{i}", shared + [i]) for i in range(4)] + [
        _make_request("late_gen", [7] * 32, max_tokens=8),
        _make_request("b4", shared + [4]),
    ]
    sched_bound, _ = _make_scheduler(
        beyond_reqs, fork_coalesce_ms=0.0, max_num_running_reqs=512
    )
    sched_bound.FORK_SCAN_WINDOW = 4
    sched_bound._last_step_was_fork = True
    out_bound = sched_bound.schedule()
    assert isinstance(out_bound, ForkSchedulerOutput)
    assert out_bound.fork_plan is not None
    assert out_bound.fork_plan.groups[0].branch_req_ids == ["b0", "b1", "b2", "b3"]
    assert "b4" not in sched_bound._fork_first_seen_time


def test_oversized_prompt_exceeding_max_fork_tokens_falls_back_to_generative():
    r_big = _make_request("too_long", [1] * 600)
    sched, _ = _make_scheduler([r_big], fork_coalesce_ms=0.0, max_fork_tokens=512)
    assert sched._is_fork_eligible(r_big) is False
    sentinel = SchedulerOutput.make_empty()
    with patch.object(AsyncScheduler, "schedule", return_value=sentinel) as mock_super:
        out = sched.schedule()
    assert out is sentinel
    mock_super.assert_called_once()


def test_real_prefix_fork_scheduler_async_pipelining_mixed_and_abort(
    tiny_llama_dir: str,
):
    """End-to-end integration test on a real PrefixForkScheduler / AsyncScheduler
    without mocking schedule(), update_from_output(), or finish_requests()."""
    sched = _create_real_scheduler(tiny_llama_dir, fork_coalesce_ms=0.0)
    initial_free_blocks = sched.kv_cache_manager.usage

    shared_1 = [1 + (i % 60) for i in range(300)]
    shared_2 = [10 + (i % 60) for i in range(300)]

    # 1. Batch 1: K=3 shared-prefix fork requests -> zero KV blocks allocated.
    for i in range(3):
        sched.add_request(_real_request(f"f1_{i}", shared_1 + [70 + i, 80 + i]))
    out1 = sched.schedule()
    assert isinstance(out1, ForkSchedulerOutput)
    assert out1.fork_plan is not None
    assert out1.fork_plan.num_reqs == 3
    assert len(out1.fork_plan.groups) == 1
    assert all(nr.block_ids == ([],) for nr in out1.scheduled_new_reqs)
    assert sched.kv_cache_manager.usage == initial_free_blocks
    assert sched._in_flight_fork_req_ids == {"f1_0", "f1_1", "f1_2"}

    # 2. Async pipelining: enqueue Batch 2 while Batch 1 is still in flight.
    for i in range(2):
        sched.add_request(_real_request(f"f2_{i}", shared_2 + [90 + i, 95 + i]))
    out2 = sched.schedule()
    assert isinstance(out2, ForkSchedulerOutput)
    assert out2.fork_plan is not None
    assert out2.fork_plan.groups[0].branch_req_ids == ["f2_0", "f2_1"]
    assert sched._in_flight_fork_req_ids == {"f1_0", "f1_1", "f1_2", "f2_0", "f2_1"}

    # 3. Complete Batch 1 through real AsyncScheduler.update_from_output().
    res1 = sched.update_from_output(
        out1, _runner_output(["f1_0", "f1_1", "f1_2"], token=42)
    )
    finished_ids = {
        o.request_id for batch in res1.values() for o in batch.outputs if o.finished
    }
    assert finished_ids == {"f1_0", "f1_1", "f1_2"}
    assert sched._in_flight_fork_req_ids == {"f2_0", "f2_1"}

    # 4. Interleave a real generative request (max_tokens=3) while Batch 2 is
    # still in flight: PrefixForkScheduler must yield fairly, stash Batch 2 out
    # of self.running during real AsyncScheduler.schedule(), and restore it.
    sched.add_request(_real_request("gen_0", [5] * 32, max_tokens=3))
    sched.add_request(_real_request("f3_0", shared_1 + [100, 101], max_tokens=1))
    out_gen = sched.schedule()
    assert not isinstance(out_gen, ForkSchedulerOutput)
    assert "gen_0" in out_gen.num_scheduled_tokens
    assert "f2_0" not in out_gen.num_scheduled_tokens
    assert {"f2_0", "f2_1"}.issubset({r.request_id for r in sched.running})

    # Complete Batch 2 and step gen_0 through decode until finished (AsyncScheduler
    # may also admit waiting f3_0 into the yielded generative step).
    sched.update_from_output(out2, _runner_output(["f2_0", "f2_1"], token=43))
    assert sched._in_flight_fork_req_ids == set()

    gen_step_ids = list(out_gen.num_scheduled_tokens)
    sched.update_from_output(out_gen, _runner_output(gen_step_ids, token=44))
    out_dec1 = sched.schedule()
    assert not isinstance(out_dec1, ForkSchedulerOutput)
    assert out_dec1.num_scheduled_tokens == {"gen_0": 1}
    sched.update_from_output(out_dec1, _runner_output(["gen_0"], token=45))
    out_dec2 = sched.schedule()
    assert not isinstance(out_dec2, ForkSchedulerOutput)
    sched.update_from_output(out_dec2, _runner_output(["gen_0"], token=46))

    # 5. Once generative finishes, new fork requests run on the fork path again;
    # aborting one clears tracking cleanly.
    sched.add_request(_real_request("f4_0", shared_1 + [102, 103], max_tokens=1))
    out_f4 = sched.schedule()
    assert isinstance(out_f4, ForkSchedulerOutput)
    assert sched._in_flight_fork_req_ids == {"f4_0"}
    sched.finish_requests(["f4_0"], RequestStatus.FINISHED_ABORTED)
    assert sched._in_flight_fork_req_ids == set()
    assert sched._fork_first_seen_time == {}


def test_real_scheduler_prefix_caching_mamba_disables_fork_safely(
    tiny_llama_dir: str,
):
    with patch("vllm_torchtpu.core.prefix_fork_scheduler.logger.warning") as warn_mock:
        sched = _create_real_scheduler(
            tiny_llama_dir,
            fork_coalesce_ms=0.0,
            enable_fork_flag=False,
            enable_prefix_caching=True,
            include_mamba_group=True,
        )
    assert sched._fork_enabled is False
    warn_mock.assert_called_once()
    assert "prefix caching" in warn_mock.call_args[0][1]

    # Eligible requests must take the standard paged path cleanly without
    # crashing MambaManager.cache_blocks() on empty block lists. With
    # mamba_cache_mode="align", prefill splits at an aligned checkpoint before
    # completing the trailing prompt tokens (emitting no sampled token on the
    # partial prefill chunk).
    shared = [1 + (i % 60) for i in range(62)]
    req = _real_request("m0", shared + [70, 71], max_tokens=1)
    sched.add_request(req)
    finished: set[str] = set()
    scheduled_total = 0
    for _ in range(4):
        out = sched.schedule()
        assert not isinstance(out, ForkSchedulerOutput)
        scheduled_total += out.num_scheduled_tokens.get("m0", 0)
        prefill_done = scheduled_total >= req.num_prompt_tokens
        runner_out = ModelRunnerOutput(
            req_ids=["m0"],
            sampled_token_ids=[[42]] if prefill_done else [[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        res = sched.update_from_output(out, runner_out)
        finished.update(
            o.request_id for batch in res.values() for o in batch.outputs if o.finished
        )
        if finished == {"m0"}:
            break
    assert scheduled_total == 64
    assert finished == {"m0"}


def test_real_scheduler_log_stats_and_preempted_req_ids_forwarding(
    tiny_llama_dir: str,
):
    sched = _create_real_scheduler(
        tiny_llama_dir,
        fork_coalesce_ms=0.0,
        log_stats=True,
    )
    shared = [1 + (i % 60) for i in range(300)]
    req0 = _real_request("s0", shared + [10, 11], max_tokens=1)
    req1 = _real_request("s1", shared + [20, 21], max_tokens=1)
    sched.add_request(req0)
    sched.add_request(req1)

    # Simulate an earlier administrative preemption recorded in
    # reset_preempted_req_ids: the next fork step must forward it to the runner
    # and _update_after_schedule must clear the pending set.
    sched.reset_preempted_req_ids.add("preempted_prev_req")

    with patch.object(
        NewRequestData, "from_request", wraps=NewRequestData.from_request
    ) as from_req_spy:
        out = sched.schedule()

    assert isinstance(out, ForkSchedulerOutput)
    assert out.preempted_req_ids == {"preempted_prev_req"}
    assert sched.reset_preempted_req_ids == set()
    assert from_req_spy.call_count == 2
    for call in from_req_spy.call_args_list:
        assert call.kwargs["uses_mrope"] == sched.model_uses_mrope

    for req in (req0, req1):
        event_types = [ev.type for ev in req.events]
        assert EngineCoreEventType.SCHEDULED in event_types
        assert any(
            ev.type == EngineCoreEventType.SCHEDULED and ev.timestamp > 0
            for ev in req.events
        )
        assert req.prefill_stats is not None
        assert req.prefill_stats.num_prompt_tokens == req.num_prompt_tokens
        assert req.prefill_stats.num_local_cached_tokens == 0
        assert req.prefill_stats.num_external_cached_tokens == 0
