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
"""The reasoning-count re-parse skips tool parsing where that keeps the count.

The real vLLM parser adapters run on a small local tokenizer that has the
reasoning and tool-call special tokens; nothing is downloaded.
"""

import types

import pytest
import transformers
from model_features_test_utils import turn_on
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.parser.engine.registered_adapters import (
    Glm47MoeParserReasoningAdapter,
    Qwen3ParserReasoningAdapter,
)

from vllm_torchtpu import model_features, patch_registry
from vllm_torchtpu.core import reasoning_count_patch

TARGET = "vllm_torchtpu.core.reasoning_count_patch:patch_reasoning_count_skip_tools"

SPECIALS = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|assistant|>",
    "<|user|>",
    "<|observation|>",
    "<|system|>",
    "[gMASK]",
    "<sop>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_response>",
    "</tool_response>",
]
_CORPUS = (
    "Let me think about the file. Hello there. Plain answer write path "
    "content a.txt x y function parameter\n"
)


@pytest.fixture(scope="module")
def tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator([_CORPUS] * 20, trainer=trainer)
    tok.add_special_tokens([AddedToken(s, normalized=False) for s in SPECIALS])
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>"
    )


@pytest.fixture
def patched(monkeypatch):
    """Turn the feature on and install the patch; restored after the test."""
    cls = ParserEngineReasoningAdapter
    original = cls.__dict__["count_reasoning_tokens"]
    monkeypatch.setattr(cls, "count_reasoning_tokens", original)
    monkeypatch.setattr(reasoning_count_patch, "_original", None)
    turn_on(monkeypatch, reasoning_count_skip_tools=True)
    reasoning_count_patch.patch_reasoning_count_skip_tools()
    assert cls.count_reasoning_tokens is reasoning_count_patch._count_reasoning_tokens
    return original


_CALL = (
    "<tool_call>write<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
    "<arg_key>content</arg_key><arg_value>" + "x y " * 40 + "</arg_value></tool_call>"
)
# GLM-4.7 opens reasoning at <think> in content, also inside a tool argument.
_THINK_IN_ARG = (
    "<tool_call>write<arg_key>content</arg_key><arg_value>x <think>y y y"
    "</arg_value></tool_call>"
)
_QWEN_CALL = (
    "<tool_call>\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n"
    "<parameter=content>\n" + "x y " * 40 + "\n</parameter>\n</function>\n</tool_call>"
)


def _count(tokenizer, adapter_cls, prompt, output, count):
    ids = tokenizer.encode(output, add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    adapter = adapter_cls(tokenizer)
    if prompt_ids:
        adapter.adjust_initial_state_from_prompt(prompt_ids)
        adapter.set_prompt_token_ids(prompt_ids)
    return adapter, count(adapter, ids)


def _n(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


@pytest.mark.parametrize(
    "prompt, output, reasoning",
    [
        (
            "",
            "<think>\nLet me think about the file.\n</think>\n\n" + _QWEN_CALL,
            "\nLet me think about the file.\n",
        ),
        (
            "",
            "Let me think about the file.\n</think>\n\n" + _QWEN_CALL,
            "Let me think about the file.\n",
        ),
        ("", "<think>\nLet me think.\n</think>\n\nHello there.", "\nLet me think.\n"),
        # A tool call with no </think> ends reasoning.
        ("", "Let me think." + _QWEN_CALL, "Let me think."),
        # The prompt closes reasoning: the whole output is content.
        ("<|im_start|>assistant\n<think>\n\n</think>\n\n", "Hello" + _QWEN_CALL, ""),
    ],
)
def test_qwen3_count_skips_tool_parsing(tokenizer, patched, prompt, output, reasoning):
    """Qwen3 cannot open reasoning in content: the counting engine skips
    tool parsing and the count is the reasoning section's token count."""
    want = _n(tokenizer, reasoning)
    adapter, got = _count(
        tokenizer,
        Qwen3ParserReasoningAdapter,
        prompt,
        output,
        lambda a, ids: a.count_reasoning_tokens(ids),
    )
    assert got == want
    assert adapter._counting_parser_engine.skip_tool_parsing is True
    assert "_parser_engine_cls" not in adapter.__dict__  # builder removed
    _, unpatched = _count(
        tokenizer, Qwen3ParserReasoningAdapter, prompt, output, patched
    )
    assert unpatched == want


@pytest.mark.parametrize(
    "prompt, output, reasoning",
    [
        (
            "",
            "<think>Let me think about the file.</think>" + _CALL,
            "Let me think about the file.",
        ),
        (
            "",
            "Let me think about the file.</think>" + _CALL,
            "Let me think about the file.",
        ),
        ("", "<think>Let me think.</think>Hello there.", "Let me think."),
        ("", "Plain answer" + _CALL, "Plain answer"),
        ("<|assistant|><think></think>", "Hello" + _CALL, ""),
        # <think> inside a tool argument: with tool parsing skipped it would
        # open reasoning in content and count "y y y".
        ("", "<think>Let me think.</think>" + _THINK_IN_ARG, "Let me think."),
    ],
)
def test_glm47_keeps_the_tool_parse(tokenizer, patched, prompt, output, reasoning):
    """GLM-4.7 opens reasoning at <think> in content, so the count keeps
    vLLM's tool-parsing re-parse."""
    want = _n(tokenizer, reasoning)
    adapter, got = _count(
        tokenizer,
        Glm47MoeParserReasoningAdapter,
        prompt,
        output,
        lambda a, ids: a.count_reasoning_tokens(ids),
    )
    assert adapter.opens_reasoning_in_content
    assert got == want
    assert adapter._counting_parser_engine.skip_tool_parsing is False


def test_streaming_count_and_empty_keep_the_original(tokenizer, patched):
    adapter = Qwen3ParserReasoningAdapter(tokenizer)
    assert adapter.count_reasoning_tokens([]) == 0
    adapter._streaming_count_valid = True
    ids = tokenizer.encode("Let me think.</think>", add_special_tokens=False)
    assert adapter.count_reasoning_tokens(ids) == patched(adapter, ids)
    assert adapter._counting_parser_engine is None


def test_flag_off_leaves_vllm_unpatched(monkeypatch):
    cls = ParserEngineReasoningAdapter
    saved = cls.__dict__["count_reasoning_tokens"]
    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    assert reasoning_count_patch.patch_reasoning_count_skip_tools() is False
    assert cls.__dict__["count_reasoning_tokens"] is saved


def test_registered_for_platform_activation_only():
    """Only the API server counts reasoning tokens; workers do not patch."""
    (entry,) = [p for p in patch_registry.PATCHES if p.target == TARGET]
    assert entry.stages == ("platform_activation",)


def test_model_less_activation_does_not_consume_the_patch(monkeypatch):
    """`TpuPlatform.check_and_update_config` runs `model_features.configure`
    and then the `platform_activation` patches. A model-less config (a bare
    `VllmConfig()`) configures nothing, so the patch must stay eligible for
    the real config that follows and turns the feature on."""
    cls = ParserEngineReasoningAdapter
    monkeypatch.setattr(
        patch_registry,
        "PATCHES",
        tuple(p for p in patch_registry.PATCHES if p.target == TARGET),
    )
    monkeypatch.setattr(patch_registry, "_applied", set())
    monkeypatch.setattr(cls, "count_reasoning_tokens", cls.count_reasoning_tokens)
    monkeypatch.setattr(reasoning_count_patch, "_original", None)

    model_features.configure(types.SimpleNamespace(model_config=None))
    patch_registry.apply("platform_activation")
    assert TARGET not in patch_registry._applied
    assert (
        cls.count_reasoning_tokens is not reasoning_count_patch._count_reasoning_tokens
    )

    turn_on(monkeypatch, reasoning_count_skip_tools=True)
    patch_registry.apply("platform_activation")
    assert TARGET in patch_registry._applied
    assert cls.count_reasoning_tokens is reasoning_count_patch._count_reasoning_tokens
