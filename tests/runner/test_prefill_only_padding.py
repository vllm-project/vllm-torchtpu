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
"""Prefill-only MTP: the worker strips draft-placeholder rows vLLM padded onto a
final prompt token (a serving crash: computed 126208, scheduled 2, prompt
126209), and vLLM's scheduler counts them as rejected drafts. The last two tests
run vLLM's own scheduler: it pads the step itself after a prefix-cache hit, and
never pads a running request's last prompt token."""

import dataclasses
import json
import types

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
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.prefill_only_padding import _strip_prefill_only_padding
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _so(num_sched, spec, new=(), cached=None):
    return dataclasses.replace(
        SchedulerOutput.make_empty(),
        num_scheduled_tokens=dict(num_sched),
        total_num_scheduled_tokens=sum(num_sched.values()),
        scheduled_spec_decode_tokens=dict(spec),
        scheduled_new_reqs=list(new),
        scheduled_cached_reqs=cached or CachedRequestData.make_empty(),
    )


def _cached(req_ids, computed):
    return dataclasses.replace(
        CachedRequestData.make_empty(),
        req_ids=list(req_ids),
        num_computed_tokens=list(computed),
    )


def _new(rid, computed, prompt_len, embeds=False):
    # vLLM 0.34 sends a fresh request's prompt list as its prefill ids too.
    prompt = [0] * prompt_len
    return NewRequestData(
        req_id=rid,
        # A prompt_embeds request carries no prompt token ids.
        prompt_token_ids=None if embeds else prompt,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=([],),
        num_computed_tokens=computed,
        lora_request=None,
        prefill_token_ids=prompt,
        prompt_embeds=torch.zeros(prompt_len, 4) if embeds else None,
    )


def test_strips_padding_on_new_request():
    so = _so(
        {"crash": 2, "other": 4096},
        {"crash": [-1]},
        new=[_new("crash", 126208, 126209), _new("other", 0, 9000)],
    )
    out = _strip_prefill_only_padding(so)
    assert out.num_scheduled_tokens == {"crash": 1, "other": 4096}
    assert out.total_num_scheduled_tokens == 4097
    assert "crash" not in out.scheduled_spec_decode_tokens
    assert out.scheduled_new_reqs is so.scheduled_new_reqs


def test_the_scheduler_s_step_is_left_untouched():
    """Under a uniprocess executor the scheduler holds this object, and it
    rolls the placeholder back as a rejected draft only if it still sees it."""
    so = _so({"crash": 2}, {"crash": [-1]}, new=[_new("crash", 126208, 126209)])
    out = _strip_prefill_only_padding(so)
    assert out is not so
    assert so.num_scheduled_tokens == {"crash": 2}
    assert so.total_num_scheduled_tokens == 2
    assert so.scheduled_spec_decode_tokens == {"crash": [-1]}


def test_strips_padding_on_prompt_embeds_request():
    so = _so({"e": 2}, {"e": [-1]}, new=[_new("e", 32, 33, embeds=True)])
    out = _strip_prefill_only_padding(so)
    assert out.num_scheduled_tokens == {"e": 1}
    assert "e" not in out.scheduled_spec_decode_tokens


def test_leaves_cached_requests_alone():
    """vLLM pads only a waiting request, which it sends in scheduled_new_reqs
    (a resumed one too), and schedules a running request's last prompt token
    alone. A cached request whose placeholders cross the end of the prompt is
    left as it is, and the runner's guard refuses it."""
    so = _so({"r": 2}, {"r": [-1]}, cached=_cached(["r"], [126208]))
    assert _strip_prefill_only_padding(so) is so
    assert so.num_scheduled_tokens == {"r": 2}


def test_leaves_real_drafts_and_in_prompt_steps_alone():
    # Real draft ids (not placeholders): untouched (the runner's guard still
    # refuses them).
    so = _so({"a": 2}, {"a": [17]}, new=[_new("a", 126208, 126209)])
    assert _strip_prefill_only_padding(so) is so
    # Placeholders but the step stays inside the prompt: untouched.
    so = _so({"b": 2}, {"b": [-1]}, new=[_new("b", 100, 5000)])
    assert _strip_prefill_only_padding(so) is so
    assert so.num_scheduled_tokens["b"] == 2


@pytest.mark.parametrize("computed", [126209, 126300])
def test_leaves_steps_past_the_prompt_alone(computed):
    """Under async scheduling a decode or verify step also carries -1
    placeholders. It starts at or past the end of the prompt, so the step
    without them still crosses it: untouched, and the runner's guard refuses
    it."""
    new = _so({"n": 2}, {"n": [-1]}, new=[_new("n", computed, 126209)])
    assert _strip_prefill_only_padding(new) is new
    assert new.num_scheduled_tokens == {"n": 2}


class _Stop(Exception):
    pass


def _stub_runner(prefill_only, **fields):
    return types.SimpleNamespace(
        execute_model_state=None,
        _adaptive_verification=None,
        _mtp_prefill_only=prefill_only,
        **fields,
    )


def _execute_until_update_states(monkeypatch, prefill_only):
    """Run TPUModelRunner.execute_model on a stub runner up to _update_states,
    the first step after the strip, and report whether the strip ran first.
    The stub has no ``requests``: nothing before _update_states reads them."""
    calls = []
    stripped = _so({"r": 1}, {})

    def _strip(so):
        calls.append(("strip", so))
        return stripped

    monkeypatch.setattr(tpu_runner, "_strip_prefill_only_padding", _strip)
    runner = _stub_runner(prefill_only)

    def _update_states(so):
        calls.append(("update", so))
        raise _Stop

    runner._update_states = _update_states
    so = _so({"r": 2}, {"r": [-1]})
    with pytest.raises(_Stop):
        TPUModelRunner.execute_model(runner, so)
    return calls, so, stripped


def test_execute_model_strips_before_reading_the_step(monkeypatch):
    calls, so, stripped = _execute_until_update_states(monkeypatch, prefill_only=True)
    # The rest of the step runs on the stripped copy.
    assert calls == [("strip", so), ("update", stripped)]


def test_execute_model_does_not_strip_off_the_prefill_only_path(monkeypatch):
    calls, so, _ = _execute_until_update_states(monkeypatch, prefill_only=False)
    assert calls == [("update", so)]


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
_BLOCK_SIZE = 16


def _scheduler(tmp_path, scheduler_cls):
    """vLLM's scheduler over a 16-block prefix cache, running vLLM's MTP
    speculative decoding with one draft token, as the prefill legs do (a
    GLM-4-MoE config with one MTP layer stands in for the served checkpoint).
    The trailing prefix-cache block drop is off (``disable_eagle_block_drop``,
    which ``VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1`` sets), so a prompt sent again
    hits the cache up to its last token."""
    (tmp_path / "config.json").write_text(json.dumps(_GLM4_MOE_MTP))
    model_config = ModelConfig(
        model=str(tmp_path),
        tokenizer=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float16",
        seed=42,
        max_model_len=2048,
    )
    parallel_config = ParallelConfig()
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=scheduler_cls is AsyncScheduler,
        ),
        model_config=model_config,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
            disable_eagle_block_drop=True,
        ),
        cache_config=CacheConfig(
            block_size=_BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=parallel_config,
        device_config=DeviceConfig(device="cpu"),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=_BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=32,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = 16
    register_all_kvcache_specs(vllm_config)
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=_BLOCK_SIZE,
    )
    init_none_hash(sha256)
    return scheduler


def _request(scheduler, req_id, prompt, max_tokens):
    # Block hashes as vLLM's engine core computes them for this config.
    hasher = get_request_block_hasher(
        _BLOCK_SIZE, sha256, scheduler.vllm_config.num_hash_lookahead_tokens
    )
    return Request(
        req_id,
        list(prompt),
        SamplingParams(max_tokens=max_tokens, detokenize=False),
        None,
        block_hasher=hasher,
    )


def _sampled(so, tokens):
    req_ids = list(so.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[tokens] * len(req_ids),
    )


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_the_scheduler_counts_the_dropped_placeholder_as_rejected(
    tmp_path, scheduler_cls
):
    """vLLM's scheduler pads the step itself, and rolls the placeholder the
    worker dropped back as a rejected draft. A first request puts a 33-token
    prompt in the prefix cache. A second request with the same prompt then
    waits with one prompt token left, and the pad_spec_decode rule in
    Scheduler.schedule() gives it 1 + num_spec_tokens rows, as a new request.
    Reading its own step, the scheduler ends the request at its prompt length
    with no output placeholder left, holding the sampled token."""
    prompt = range(1, 34)
    scheduler = _scheduler(tmp_path, scheduler_cls)
    assert scheduler.num_spec_tokens == 1
    first = _request(scheduler, "first", prompt, max_tokens=1)
    scheduler.add_request(first)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"first": len(prompt)}
    assert not step.scheduled_spec_decode_tokens
    scheduler.update_from_output(step, _sampled(step, [7]))
    assert first.is_finished()
    request = _request(scheduler, "r", prompt, max_tokens=4)
    scheduler.add_request(request)
    step = scheduler.schedule()
    # The hit stops one token short of the prompt, and vLLM pads that token.
    (new,) = step.scheduled_new_reqs
    assert (new.req_id, new.num_computed_tokens) == ("r", len(prompt) - 1)
    assert not step.scheduled_cached_reqs.req_ids
    assert step.num_scheduled_tokens == {"r": 2}
    assert step.scheduled_spec_decode_tokens == {"r": [-1]}
    ran = _strip_prefill_only_padding(step)
    assert ran.num_scheduled_tokens == {"r": 1}
    assert not ran.scheduled_spec_decode_tokens
    scheduler.update_from_output(step, _sampled(ran, [7]))
    assert request.num_computed_tokens == len(prompt)
    assert request.num_output_placeholders == 0
    assert list(request.output_token_ids) == [7]


@pytest.mark.parametrize("flow", ["ahead", "after-output", "after-output-with-drafts"])
@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_a_running_request_s_last_prompt_token_is_scheduled_alone(
    tmp_path, scheduler_cls, flow
):
    """The strip reads only new requests because vLLM never pads a running
    request's last prompt token: after a prefill chunk that stops one token
    short of the prompt, that token is scheduled alone, as a cached request
    with no draft rows. That holds whether the next step is scheduled ahead of
    the chunk's output (as under async scheduling), after it, or after the
    drafter has returned drafts for the chunk."""
    scheduler = _scheduler(tmp_path, scheduler_cls)
    assert scheduler.num_spec_tokens == 1
    request = _request(scheduler, "r", range(1, 66), max_tokens=1)
    scheduler.add_request(request)
    first = scheduler.schedule()
    # The 64-token step budget leaves one prompt token for the next step.
    assert first.num_scheduled_tokens == {"r": 64}
    assert not first.scheduled_spec_decode_tokens
    if flow != "ahead":
        scheduler.update_from_output(first, _sampled(first, []))
    if flow == "after-output-with-drafts":
        scheduler.update_draft_token_ids(DraftTokenIds(["r"], [[5]]))
    second = scheduler.schedule()
    assert not second.scheduled_new_reqs
    assert second.scheduled_cached_reqs.req_ids == ["r"]
    assert second.scheduled_cached_reqs.num_computed_tokens == [64]
    assert second.num_scheduled_tokens == {"r": 1}
    assert not second.scheduled_spec_decode_tokens
