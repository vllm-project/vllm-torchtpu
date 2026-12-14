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
"""Ergo's reasoning parser and strict-thinking feature on vLLM v0.34.0."""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning import ReasoningParserManager

from vllm_torchtpu.models import ergo
from vllm_torchtpu.models.ergo import parser as ergo_parser
from vllm_torchtpu.models.vllm import register_models

_CONTROL = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
_WORDS = ["Assistant", "think", "hard", "answer", "is", "4", "####", "\n"]


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    """A word-level tokenizer with Ergo's CONTROL tokens as special tokens."""
    vocab = {token: i for i, token in enumerate(["<unk>", *_WORDS])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tok.add_special_tokens({"additional_special_tokens": _CONTROL})
    return tok


def _ids(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False)


def _parser(tok):
    register_models()
    return ReasoningParserManager.get_reasoning_parser("ergo")(tok)


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[{"role": "user", "content": "q"}], model="m")


THINKING_ON = "Assistant <ctrl0> <ctrl1>"
THINKING_OFF = "Assistant <ctrl0> <ctrl1> <ctrl2>"


def test_registered_lazily_at_plugin_load():
    register_models()
    assert ReasoningParserManager.get_reasoning_parser("ergo") is (
        ergo_parser.ErgoParserReasoningAdapter
    )


@pytest.mark.parametrize(
    "prompt, output, expected",
    [
        (
            THINKING_ON,
            "think hard <ctrl2> answer is 4",
            ("think hard ", " answer is 4"),
        ),
        (THINKING_OFF, "answer is 4", (None, "answer is 4")),
        # A stray `<ctrl1>` while reasoning is dropped.
        (THINKING_ON, "think <ctrl1> hard <ctrl2> 4", ("think  hard ", " 4")),
    ],
)
def test_extracts_reasoning(tokenizer, prompt, output, expected):
    parser = _parser(tokenizer)
    parser.set_prompt_token_ids(_ids(tokenizer, prompt))
    request = parser.adjust_request(_request())
    # The detokenizer must keep the CONTROL tokens for the parser to see them.
    assert request.skip_special_tokens is False
    reasoning, content = parser.extract_reasoning(output, request)
    assert (reasoning, content) == expected


@pytest.mark.parametrize(
    "prompt, output, expected",
    [
        (THINKING_ON, "think hard <ctrl2> answer is 4", ("think hard", "answer is 4")),
        (THINKING_OFF, "answer is 4", ("", "answer is 4")),
    ],
)
def test_streams_reasoning_then_content(tokenizer, prompt, output, expected):
    parser = _parser(tokenizer)
    prompt_ids = _ids(tokenizer, prompt)
    parser.set_prompt_token_ids(prompt_ids)
    if prompt == THINKING_OFF:
        parser.adjust_initial_state_from_prompt(prompt_ids)
    ids = _ids(tokenizer, output)
    reasoning = content = ""
    previous_text, previous_ids = "", []
    for i in range(len(ids)):
        current_ids = ids[: i + 1]
        current_text = tokenizer.decode(current_ids, skip_special_tokens=False)
        delta = parser.extract_reasoning_streaming(
            previous_text,
            current_text,
            current_text[len(previous_text) :],
            previous_ids,
            current_ids,
            ids[i : i + 1],
        )
        if delta is not None:
            reasoning += delta.reasoning or ""
            content += delta.content or ""
        previous_text, previous_ids = current_text, current_ids
    final = parser.finish_streaming()
    if final is not None:
        reasoning += final.reasoning or ""
        content += final.content or ""
    assert "<ctrl" not in reasoning + content
    assert (reasoning.strip(), content.strip()) == expected


def test_shared_features_turn_strict_thinking_on_for_ergo_only():
    def config(arch):
        return SimpleNamespace(model_config=SimpleNamespace(architectures=[arch]))

    assert ergo.shared_features(config("ErgoForCausalLM")) == {
        "strict_thinking_start": "<ctrl1>",
        "strict_thinking_end": "<ctrl2>",
    }
    assert ergo.shared_features(config("LlamaForCausalLM")) == {}
