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
"""
End-to-end tests for vLLM LLM generation API on TPU.

This module tests the LLM.generate() API with various configurations using
the Qwen3-0.6B model with a single TPU device.

Tests include:
- Multiple sampling parameters
- Priority queue handling
- Max model length enforcement
- Logprobs serialization
- Statistics logging

For TP tests, see test_generate_tp.py.
For MoE tests, see test_generate_tp_moe.py.

Run with: pytest tests/entrypoints/llm/test_generate.py -v
"""

import math
import weakref

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.exceptions import VLLMValidationError

pytestmark = pytest.mark.tpu_test

MODEL_NAME = "Qwen/Qwen3-0.6B"

PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
TOKEN_IDS = [
    [0],
    [0, 1],
    [0, 2, 1],
    [0, 3, 1, 2],
]

GREEDY_SAMPLING_PARAMS = SamplingParams(temperature=0.0, max_tokens=4)


@pytest.fixture(scope="module")
def llm():
    # pytest caches the fixture so we use weakref.proxy to
    # enable garbage collection
    # Every call sends at most 4 prompts, so 8 sequences is the only request
    # bucket a step uses; the default compiles them up to 64.
    llm = LLM(
        model=MODEL_NAME,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
        tensor_parallel_size=1,
        # TODO: Reduce GPU memory utilization after KV cache optimization.
        # For reference, this value is set to 0.10 in the equivalent test in vllm.
        gpu_memory_utilization=0.6,
        enforce_eager=False,
        disable_log_stats=False,
    )

    yield weakref.proxy(llm)

    del llm

    cleanup_dist_env_and_memory()


def test_multiple_sampling_params(llm: LLM):
    """Test multiple sampling parameters."""
    sampling_params = [
        SamplingParams(temperature=0.0, max_tokens=1),
        SamplingParams(temperature=0.7, max_tokens=2),
        SamplingParams(temperature=0.0, max_tokens=3),
        SamplingParams(temperature=0.7, max_tokens=4),
    ]

    # Multiple SamplingParams should be matched with each prompt
    outputs = llm.generate(PROMPTS, sampling_params=sampling_params)
    assert len(PROMPTS) == len(outputs)

    # Exception raised, if the size of params does not match the size of prompts
    with pytest.raises(
        VLLMValidationError,
        match=r"lengths of prompts .* and params .* must be the same",
    ):
        outputs = llm.generate(PROMPTS, sampling_params=sampling_params[:3])

    # Single SamplingParams should be applied to every prompt
    single_sampling_params = SamplingParams(temperature=0.0, max_tokens=2)
    outputs = llm.generate(PROMPTS, sampling_params=single_sampling_params)
    assert len(PROMPTS) == len(outputs)

    # sampling_params is None, default params should be applied
    outputs = llm.generate(PROMPTS, sampling_params=GREEDY_SAMPLING_PARAMS)
    assert len(PROMPTS) == len(outputs)


def test_non_greedy_sampling(llm: LLM):
    sampling_params = SamplingParams(temperature=0.7, max_tokens=4)
    outputs = llm.generate(PROMPTS, sampling_params=sampling_params)
    assert len(PROMPTS) == len(outputs)


def test_multiple_priority(llm: LLM):
    # Generate works when priority is None
    outputs = llm.generate(
        PROMPTS, sampling_params=GREEDY_SAMPLING_PARAMS, priority=None
    )
    assert len(PROMPTS) == len(outputs)

    # Generate works when length of priority is same as the len(PROMPTS)
    outputs = llm.generate(
        PROMPTS, sampling_params=GREEDY_SAMPLING_PARAMS, priority=[0] * len(PROMPTS)
    )
    assert len(PROMPTS) == len(outputs)

    # Exception raised, if the length of priority does not match the length of prompts
    with pytest.raises(
        VLLMValidationError,
        match=r"lengths of prompts .* and priority .* must be the same",
    ):
        outputs = llm.generate(
            PROMPTS,
            sampling_params=GREEDY_SAMPLING_PARAMS,
            priority=[0] * (len(PROMPTS) - 1),
        )

    # Exception raised, if the priority list is empty
    with pytest.raises(
        VLLMValidationError,
        match=r"lengths of prompts .* and priority .* must be the same",
    ):
        outputs = llm.generate(
            PROMPTS, sampling_params=GREEDY_SAMPLING_PARAMS, priority=[]
        )


def test_max_model_len(llm: LLM):
    max_model_len = llm.model_config.max_model_len
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_model_len + 10)
    outputs = llm.generate(PROMPTS, sampling_params)
    for output in outputs:
        num_total_tokens = len(output.prompt_token_ids) + len(
            output.outputs[0].token_ids
        )
        # Total tokens must not exceed max_model_len.
        # It can be less if generation finishes due to other reasons (e.g., EOS)
        # before reaching the absolute model length limit.
        assert num_total_tokens <= max_model_len


def test_logprobs(llm: LLM):
    sampling_params = SamplingParams(temperature=0.0, max_tokens=4, logprobs=1)
    outputs = llm.generate(PROMPTS, sampling_params=sampling_params)
    assert len(PROMPTS) == len(outputs)
    for output in outputs:
        assert output.outputs[0].logprobs is not None
        assert len(output.outputs[0].logprobs) > 0

    # Pure `logprob_token_ids`: use non-zero IDs so any leaked padded token 0 fails.
    requested_ids = [10, 20, 30]
    custom_outputs = llm.generate(
        PROMPTS,
        sampling_params=SamplingParams(
            temperature=0.0, max_tokens=4, logprob_token_ids=requested_ids
        ),
    )
    assert len(PROMPTS) == len(custom_outputs)
    compared = 0
    for topk_out, custom_out in zip(outputs, custom_outputs):
        topk_comp = topk_out.outputs[0]
        custom_comp = custom_out.outputs[0]
        assert custom_comp.logprobs is not None
        assert len(custom_comp.logprobs) == len(custom_comp.token_ids)
        for idx, (token_id, entry) in enumerate(
            zip(custom_comp.token_ids, custom_comp.logprobs)
        ):
            assert set(entry.keys()) == set(requested_ids) | {token_id}
            assert all(math.isfinite(lp.logprob) for lp in entry.values())
            if idx < len(topk_comp.token_ids) and topk_comp.token_ids[idx] == token_id:
                compared += 1
                assert entry[token_id].logprob == pytest.approx(
                    topk_comp.logprobs[idx][token_id].logprob, abs=0.05
                )
    assert compared > 0

    # Mixed batch: heterogeneous `logprob_token_ids` lengths (including token 0
    # and len < top-k), top-k, logprobs=0, and empty [] together.
    hetero_ids = [0, 10]
    mixed_outputs = llm.generate(
        PROMPTS,
        sampling_params=[
            SamplingParams(temperature=0.0, max_tokens=4, logprob_token_ids=hetero_ids),
            SamplingParams(temperature=0.0, max_tokens=4, logprobs=5),
            SamplingParams(temperature=0.0, max_tokens=4, logprobs=0),
            SamplingParams(temperature=0.0, max_tokens=4, logprob_token_ids=[]),
        ],
    )
    comp0, comp1, comp2, comp3 = (o.outputs[0] for o in mixed_outputs)
    assert comp0.logprobs is not None
    for token_id, entry in zip(comp0.token_ids, comp0.logprobs):
        assert set(entry.keys()) == set(hetero_ids) | {token_id}
        assert all(math.isfinite(lp.logprob) for lp in entry.values())
    assert comp1.logprobs is not None
    for token_id, entry in zip(comp1.token_ids, comp1.logprobs):
        assert token_id in entry and len(entry) in (5, 6)
    assert comp2.logprobs is not None
    for token_id, entry in zip(comp2.token_ids, comp2.logprobs):
        assert set(entry.keys()) == {token_id}
    assert comp3.logprobs is None


def test_prompt_logprobs(llm: LLM):
    """Every prompt token gets a logprob, and the rows over a greedy
    continuation match the logprobs it was sampled with. The four prompts with
    their continuations exceed max_num_batched_tokens, so prefill is chunked."""
    greedy = llm.generate(
        PROMPTS, SamplingParams(temperature=0.0, max_tokens=16, logprobs=0)
    )
    scored = llm.generate(
        [
            {"prompt_token_ids": [*out.prompt_token_ids, *out.outputs[0].token_ids]}
            for out in greedy
        ],
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=2),
    )
    for out, scored_out in zip(greedy, scored):
        prompt_logprobs = scored_out.prompt_logprobs
        assert prompt_logprobs is not None
        assert len(prompt_logprobs) == len(scored_out.prompt_token_ids)
        assert prompt_logprobs[0] is None
        for token, logprobs in zip(
            scored_out.prompt_token_ids[1:], prompt_logprobs[1:]
        ):
            assert token in logprobs and len(logprobs) in (2, 3)
        sampled = out.outputs[0]
        assert sampled.logprobs is not None
        continuation = prompt_logprobs[len(out.prompt_token_ids) :]
        for token, sampled_logprobs, logprobs in zip(
            sampled.token_ids, sampled.logprobs, continuation
        ):
            assert logprobs[token].logprob == pytest.approx(
                sampled_logprobs[token].logprob, abs=0.05
            )


def test_log_stats(llm: LLM):
    outputs = llm.generate(PROMPTS, sampling_params=GREEDY_SAMPLING_PARAMS)
    assert all(output.metrics is not None for output in outputs)


def test_reset_encoder_cache(llm: LLM):
    baseline = llm.generate(PROMPTS[:1], sampling_params=GREEDY_SAMPLING_PARAMS)
    llm.llm_engine.reset_encoder_cache()
    outputs = llm.generate(PROMPTS[:1], sampling_params=GREEDY_SAMPLING_PARAMS)
    assert outputs[0].outputs[0].token_ids == baseline[0].outputs[0].token_ids
