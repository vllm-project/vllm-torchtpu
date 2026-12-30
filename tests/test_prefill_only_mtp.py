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
"""A last prompt token after a prefix hit on prefill-only MTP engines.

Real vLLM schedulers on CPU, through ``schedule()``: a 48-token prompt is
cached, then a 49-token request extending it waits with one prompt token
left. vLLM's waiting loop pads that token to ``1 + num_spec_tokens`` rows;
on an engine that runs MTP over prompts only the cut ends the chunk at the
prompt, so the request is scheduled as one token with no draft rows.

Every scheduler is built from vLLM's MTP ``SpeculativeConfig`` with one
draft token. vLLM builds the draft config from the target's ``config.json``,
so a two-layer GLM-4-MoE config with one MTP layer serves, with no
checkpoint. The trailing prefix-cache block drop is off
(``disable_eagle_block_drop``, which ``VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1``
sets), and each request hashes its blocks as vLLM's engine core does, with
the config's ``num_hash_lookahead_tokens``. With the drop on, the hit stops
one block short and nothing is padded
(``test_only_an_engine_without_the_block_drop_is_left_one_prompt_token``).
"""

import ast
import copy
import inspect
import json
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
    SpeculativeConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import patch_registry
from vllm_torchtpu.core import prefill_only_mtp as cut
from vllm_torchtpu.core.pp_chunk_scheduler import (
    SCHEDULER_CLS,
    TpuPipelineChunkScheduler,
)
from vllm_torchtpu.core.tpu_scheduler import TpuDpScheduler
from vllm_torchtpu.platforms import tpu_platform
from vllm_torchtpu.runner import tpu_runner

BLOCK_SIZE = 16
EOS_TOKEN_ID = 127
# A 2-layer GLM-4-MoE config with one MTP layer, for vLLM's MTP draft.
_GLM4_MOE_MTP = {
    "architectures": ["Glm4MoeForCausalLM"],
    "model_type": "glm4_moe",
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "num_nextn_predict_layers": 1,
    "max_position_embeddings": 2048,
    "vocab_size": 1000,
}


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-glm4-moe-mtp")
    (model_dir / "config.json").write_text(json.dumps(_GLM4_MOE_MTP))
    return str(model_dir)


@pytest.fixture(scope="module", autouse=True)
def registry_applied(tiny_model):
    """The cut as production installs it, with no patching here: building a
    VllmConfig runs the platform's config check, which applies the patch
    registry's platform-activation patches once per process, this one
    included. Patching or restoring Scheduler.__init__ in this module would
    also add or strip the registry's other wrappers."""
    _config(tiny_model)
    assert Scheduler.__dict__.get("_tpu_prompt_end_cut_patch") is True


def _config(
    model: str,
    *,
    pp: int = 1,
    pcp: int = 1,
    async_scheduling: bool = False,
    chunked_prefill: bool = True,
    disable_eagle_block_drop: bool = True,
    disable_lookahead_block_hashes: bool = False,
) -> VllmConfig:
    """The engine's config with vLLM's one-token MTP draft."""
    model_config = ModelConfig(
        model=model,
        tokenizer=model,
        dtype="float16",
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    parallel_config = ParallelConfig()
    vllm_config = VllmConfig(
        model_config=model_config,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
            disable_eagle_block_drop=disable_eagle_block_drop,
            disable_lookahead_block_hashes=disable_lookahead_block_hashes,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            # Without chunked prefill vLLM needs a full-length step.
            max_num_batched_tokens=64 if chunked_prefill else 2048,
            max_model_len=2048,
            enable_chunked_prefill=chunked_prefill,
            is_encoder_decoder=False,
            async_scheduling=async_scheduling,
            watermark=0.0,
        ),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=parallel_config,
        device_config=DeviceConfig(device="cpu"),
    )
    vllm_config.cache_config.num_gpu_blocks = 64
    register_all_kvcache_specs(vllm_config)
    if pp == 1 and pcp == 1:
        return vllm_config
    # A pipeline or context-parallel world cannot be built on one CPU
    # process; the scheduler reads the sizes only.
    parallel = copy.copy(vllm_config.parallel_config)
    object.__setattr__(parallel, "pipeline_parallel_size", pp)
    object.__setattr__(parallel, "prefill_context_parallel_size", pcp)
    view = copy.copy(vllm_config)
    object.__setattr__(view, "parallel_config", parallel)
    return view


def _scheduler(cls, vllm_config: VllmConfig) -> Scheduler:
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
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
    scheduler = cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    # The one-token MTP draft, from the config.
    assert scheduler.num_spec_tokens == 1
    init_none_hash(sha256)
    return scheduler


def _request(scheduler: Scheduler, request_id: str, prompt: list[int]) -> Request:
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    # Block hashes as vLLM's engine core computes them for this config.
    lookahead = scheduler.vllm_config.num_hash_lookahead_tokens
    return Request(
        request_id,
        prompt,
        params,
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, lookahead),
    )


def _cache_prompt(scheduler: Scheduler, prompt: list[int]) -> list[int]:
    """Compute ``prompt`` through ``schedule()`` and finish it, leaving its
    blocks in the prefix cache. Returns each step's chunk."""
    seed = _request(scheduler, "seed", prompt)
    scheduler.add_request(seed)
    chunks = []
    while seed.num_computed_tokens < len(prompt):
        chunks.append(scheduler.schedule().num_scheduled_tokens["seed"])
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)
    return chunks


def _last_prompt_token_step(scheduler: Scheduler):
    shared = list(range(10, 58))
    # One step: the cut leaves a whole prefill chunk alone.
    assert _cache_prompt(scheduler, shared) == [48]
    last = _request(scheduler, "last", [*shared, 99])
    scheduler.add_request(last)
    out = scheduler.schedule()
    # The 48-token prefix hit keeps its last block and leaves one prompt token.
    assert last.num_computed_tokens - out.num_scheduled_tokens["last"] == 48
    return out.num_scheduled_tokens, out.scheduled_spec_decode_tokens


@pytest.mark.parametrize(
    "pp,pcp,method,expected",
    [
        (2, 1, "mtp", True),  # A pipeline producer.
        (4, 1, "mtp", True),
        (1, 2, "mtp", True),  # A context-parallel producer.
        (2, 2, "mtp", True),
        (1, 1, "mtp", False),  # Verifies its drafts.
        (4, 1, None, False),  # No draft.
        (1, 1, None, False),
        (1, 2, "eagle3", False),
    ],
)
def test_prefill_only_mtp(pp, pcp, method, expected):
    parallel = SimpleNamespace(
        pipeline_parallel_size=pp, prefill_context_parallel_size=pcp
    )
    spec = None if method is None else SimpleNamespace(method=method)
    config = SimpleNamespace(parallel_config=parallel, speculative_config=spec)
    assert cut.prefill_only_mtp(config) is expected


def _flag_writes(tree: ast.AST):
    """Every write to ``_mtp_prefill_only`` in ``tree``: ``(node, value)``.

    Covers ``=`` (including tuple targets), annotated and augmented
    assignment, and ``setattr`` / ``__setattr__`` calls naming the flag.
    """

    def names(target):
        if isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                yield from names(element)
        elif isinstance(target, ast.Attribute):
            yield target.attr

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in ("setattr", "__setattr__") and any(
                isinstance(arg, ast.Constant) and arg.value == "_mtp_prefill_only"
                for arg in node.args
            ):
                yield node, None
            continue
        else:
            continue
        if any(n == "_mtp_prefill_only" for t in targets for n in names(t)):
            yield node, value


def test_the_runner_reads_this_rule():
    # One rule for the runner's refusal and the scheduler's cut: the runner
    # keeps no copy of its own and sets its flag only from this function.
    assert tpu_runner.prefill_only_mtp is cut.prefill_only_mtp
    assert not hasattr(tpu_runner.TPUModelRunner, "_prefill_only_mtp")
    writes = list(_flag_writes(ast.parse(inspect.getsource(tpu_runner))))
    assert writes
    for node, value in writes:
        source = ast.unparse(node)
        assert isinstance(node, ast.Assign), source
        assert isinstance(value, ast.Call), source
        assert isinstance(value.func, ast.Name), source
        assert value.func.id == "prefill_only_mtp", source


@pytest.mark.parametrize(
    "cls,pp,pcp,async_scheduling",
    [
        (Scheduler, 2, 1, False),  # A pipeline without the chunk scheduler.
        (TpuDpScheduler, 2, 1, False),  # A pipeline with the DP scheduler.
        (Scheduler, 1, 2, False),  # A context-parallel producer.
        (AsyncScheduler, 1, 2, True),  # The same with async scheduling.
    ],
    ids=["Scheduler-pp", "TpuDpScheduler-pp", "Scheduler-pcp", "AsyncScheduler-pcp"],
)
def test_a_last_prompt_token_is_scheduled_without_draft_rows(
    tiny_model, cls, pp, pcp, async_scheduling
):
    config = _config(tiny_model, pp=pp, pcp=pcp, async_scheduling=async_scheduling)
    scheduler = _scheduler(cls, config)
    assert scheduler.scheduler_config.async_scheduling is async_scheduling
    scheduled, spec = _last_prompt_token_step(scheduler)
    assert scheduled == {"last": 1}
    assert "last" not in spec


def test_an_engine_that_verifies_keeps_vllms_padding(tiny_model):
    # One stage, no context parallelism: a decode-capable engine verifies the
    # padded row, so its scheduler is left as vLLM builds it.
    scheduler = _scheduler(Scheduler, _config(tiny_model))
    assert "_mamba_block_aligned_split" not in scheduler.__dict__
    scheduled, spec = _last_prompt_token_step(scheduler)
    assert scheduled == {"last": 2}
    assert spec == {"last": [-1]}


@pytest.mark.parametrize(
    "disable_drop,disable_lookahead,lookahead,drops,hit,scheduled",
    [
        (True, False, 0, False, 48, 2),
        (False, False, 1, False, 32, 17),
        (False, True, 0, True, 32, 17),
    ],
    ids=["drop-off", "drop-on-lookahead-hashes", "drop-on-trailing-block"],
)
def test_only_an_engine_without_the_block_drop_is_left_one_prompt_token(
    tiny_model, disable_drop, disable_lookahead, lookahead, drops, hit, scheduled
):
    # vLLM's own behaviour (one stage, so no cut). With the drop on, vLLM
    # hashes each block with the token after it when it can (here: no KV
    # connector), or else drops the trailing block from each hit, as with the
    # TPU connector. Either way a request that extends a cached prompt by one
    # token hits one block short, so nothing is padded.
    config = _config(
        tiny_model,
        disable_eagle_block_drop=disable_drop,
        disable_lookahead_block_hashes=disable_lookahead,
    )
    scheduler = _scheduler(Scheduler, config)
    assert config.num_hash_lookahead_tokens == lookahead
    assert scheduler.use_eagle_block_drop is drops
    shared = list(range(10, 58))
    assert _cache_prompt(scheduler, shared) == [48]
    last = _request(scheduler, "last", [*shared, 99])
    scheduler.add_request(last)
    out = scheduler.schedule()
    assert last.num_computed_tokens - out.num_scheduled_tokens["last"] == hit
    assert out.num_scheduled_tokens == {"last": scheduled}
    assert ("last" in out.scheduled_spec_decode_tokens) is disable_drop


def _resolve(monkeypatch, config, *, chunk_policies: bool):
    monkeypatch.setattr(tpu_platform.envs, "TPU_PP_LONE_PROMPT_CHUNKS", chunk_policies)
    monkeypatch.setattr(tpu_platform.envs, "TPU_PP_EQUAL_COST_CHUNKS", chunk_policies)
    monkeypatch.setattr(tpu_platform.envs, "DP_SCHED_ENABLED", False)
    with patch("vllm_torchtpu.core.pp_chunk_scheduler.patch_engine_core_for_pp_chunks"):
        tpu_platform._configure_pipeline_chunks(config)
    return config.scheduler_config.get_scheduler_cls()


@pytest.mark.parametrize(
    "chunk_policies,chunked_prefill",
    [(False, True), (True, False)],
    ids=["chunk-policies-off", "chunked-prefill-off"],
)
def test_the_scheduler_a_pipeline_resolves_without_the_chunk_scheduler(
    tiny_model, monkeypatch, chunk_policies, chunked_prefill
):
    config = _config(tiny_model, pp=2, chunked_prefill=chunked_prefill)
    cls = _resolve(monkeypatch, config, chunk_policies=chunk_policies)
    assert config.scheduler_config.scheduler_cls is None
    assert cls is Scheduler
    scheduled, spec = _last_prompt_token_step(_scheduler(cls, config))
    assert scheduled == {"last": 1}
    assert "last" not in spec


def test_the_chunk_scheduler_keeps_its_own_split(tiny_model, monkeypatch):
    config = _config(tiny_model, pp=2)
    cls = _resolve(monkeypatch, config, chunk_policies=True)
    assert config.scheduler_config.scheduler_cls == SCHEDULER_CLS
    assert cls is TpuPipelineChunkScheduler
    scheduler = _scheduler(cls, config)
    assert "_mamba_block_aligned_split" not in scheduler.__dict__
    # Without a Mamba cache the chunk scheduler never calls vLLM's split.
    assert scheduler._mamba_split is False


class _OwnSplitScheduler(Scheduler):
    """A scheduler with its own split, which it turns on after
    ``Scheduler.__init__`` returns, as the chunk scheduler does."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.split_calls: list[tuple[str, int]] = []
        self.need_mamba_block_aligned_split = True

    def _mamba_block_aligned_split(self, request, num_new_tokens, *args) -> int:
        self.split_calls.append((request.request_id, num_new_tokens))
        return num_new_tokens


def test_a_scheduler_with_its_own_split_keeps_it(tiny_model):
    # No Mamba layers, so vLLM leaves its split off; the subclass turns it on
    # itself. The cut must not shadow the override.
    scheduler = _scheduler(_OwnSplitScheduler, _config(tiny_model, pp=2))
    assert scheduler.has_mamba_layers is False
    assert "_mamba_block_aligned_split" not in scheduler.__dict__
    scheduled, spec = _last_prompt_token_step(scheduler)
    # Its split ran on every chunk, the padded row included. The class owns
    # its split, so it also owns the padding.
    assert scheduler.split_calls == [("seed", 48), ("last", 2)]
    assert scheduled == {"last": 2}
    assert spec == {"last": [-1]}


def test_the_cut_still_runs_vllms_mamba_split(tiny_model):
    # A hybrid model's scheduler aligns prefill chunks with vLLM's split
    # ("align" Mamba cache); the cut must keep calling it.
    scheduler = _scheduler(Scheduler, _config(tiny_model))
    scheduler.need_mamba_block_aligned_split = True
    cut.install_prompt_end_cut(scheduler)
    # vLLM's split stops the first chunk at the last cacheable block.
    assert _cache_prompt(scheduler, list(range(10, 58))) == [32, 16]
    last = _request(scheduler, "last", [*range(10, 58), 99])
    scheduler.add_request(last)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"last": 1}
    assert "last" not in out.scheduled_spec_decode_tokens


def test_the_cut_is_installed_before_any_engine_core_builds_a_scheduler():
    entry = next(
        p
        for p in patch_registry.PATCHES
        if p.target == "vllm_torchtpu.core.prefill_only_mtp:patch_prompt_end_cut"
    )
    assert {"platform_activation", "engine_core"} <= set(entry.stages)


def _past_prompt_request(
    scheduler: Scheduler, num_outputs: int, num_computed: int
) -> Request:
    request = _request(scheduler, "r", list(range(10, 59)))
    for token in range(num_outputs):
        request.append_output_token_ids(100 + token)
    request.num_computed_tokens = num_computed
    return request


@pytest.mark.parametrize(
    "num_outputs,num_computed",
    [(1, 49), (0, 49)],
    # A decode step, and an async step whose sampled token is still a
    # placeholder (num_computed_tokens == num_tokens).
    ids=["decode", "async-placeholder"],
)
def test_a_request_past_its_prompt_is_passed_through(
    tiny_model, num_outputs, num_computed
):
    scheduler = _scheduler(Scheduler, _config(tiny_model, pp=2))
    request = _past_prompt_request(scheduler, num_outputs, num_computed)
    # One token plus one draft row, as vLLM schedules a decode step.
    assert scheduler._mamba_block_aligned_split(request, 2) == 2


def test_a_resumed_request_is_in_its_prefill_until_its_last_token(tiny_model):
    # A preempted request replays its output tokens as prompt: vLLM's prefill
    # end is num_tokens - 1, past num_prompt_tokens.
    scheduler = _scheduler(Scheduler, _config(tiny_model, pp=2))
    request = _past_prompt_request(scheduler, num_outputs=3, num_computed=50)
    assert (request.num_prompt_tokens, request.num_tokens) == (49, 52)
    assert scheduler._mamba_block_aligned_split(request, 5) == 2
    request.num_computed_tokens = 51
    assert scheduler._mamba_block_aligned_split(request, 2) == 2


def test_the_cut_hands_the_schedulers_split_both_offsets(tiny_model):
    scheduler = _scheduler(Scheduler, _config(tiny_model))
    calls = []

    def own_split(request, num_new_tokens, local=0, external=0):
        calls.append((num_new_tokens, local, external))
        return num_new_tokens

    scheduler._mamba_block_aligned_split = own_split
    scheduler.need_mamba_block_aligned_split = True
    cut.install_prompt_end_cut(scheduler)
    request = _request(scheduler, "r", list(range(10, 59)))
    # 32 tokens hit locally and 16 load externally: one prompt token left.
    assert scheduler._mamba_block_aligned_split(request, 9, 32, 16) == 1
    assert calls == [(1, 32, 16)]
