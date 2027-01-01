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
"""The fast reasoning count returns the stock count without building deltas."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_torchtpu.additional_config_flags import REASONING_COUNT_FAST_KEY
from vllm_torchtpu.core import reasoning_count_patch
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

_QWEN3_VOCAB = {
    "<think>": 50,
    "</think>": 51,
    "<tool_call>": 60,
    "</tool_call>": 61,
    "<|im_start|>": 70,
    "<|im_end|>": 71,
}


def _make_vllm_config(enabled: bool | object | None = None) -> SimpleNamespace:
    if enabled is None:
        return SimpleNamespace(additional_config={})
    return SimpleNamespace(additional_config={REASONING_COUNT_FAST_KEY: enabled})


def _qwen3_tokenizer():
    id_to_text = {v: k for k, v in _QWEN3_VOCAB.items()}
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.get_vocab.return_value = dict(_QWEN3_VOCAB)
    tokenizer.decode.side_effect = lambda ids: "".join(
        id_to_text.get(i, chr(i) if i < 128 else f"<{i}>") for i in ids
    )
    tokenizer.all_special_tokens = list(_QWEN3_VOCAB)
    tokenizer.all_special_ids = list(_QWEN3_VOCAB.values())
    return tokenizer


def _ids(text):
    return [ord(c) for c in text]


_TOOL = _ids('{"name": "write", "arguments": {"text": "' + "ab" * 300 + '"}}')


@pytest.mark.parametrize(
    "prompt, output",
    [
        (None, _ids("let me think") + [51] + _ids("answer")),
        (None, _ids("plan") + [51] + _ids("ok ") + [60] + _TOOL + [61]),
        (None, _ids("thinking without an end")),
        ([70, 50, 51], _ids("closed by the prompt") + [60] + _TOOL + [61]),
    ],
)
def test_fast_count_matches_the_stock_qwen3_count(monkeypatch, prompt, output):
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
    from vllm.parser.engine.registered_adapters import Qwen3ParserReasoningAdapter

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    monkeypatch.setattr(ParserEngineReasoningAdapter, "count_reasoning_tokens", stock)
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "_tpu_count_fast", False, raising=False
    )
    assert (
        reasoning_count_patch.patch_reasoning_count_fast(_make_vllm_config(True))
        is True
    )
    assert ParserEngineReasoningAdapter.count_reasoning_tokens is not stock

    def adapter():
        a = Qwen3ParserReasoningAdapter(_qwen3_tokenizer())
        if prompt is not None:
            a.set_prompt_token_ids(prompt)
        return a

    fast = adapter()
    want = stock(adapter(), output)
    from vllm.parser.engine.parser_engine import ParserEngine

    def _forbid_single_pass(*args, **kwargs):
        raise AssertionError("_single_pass_parse should not run on the fast path")

    monkeypatch.setattr(ParserEngine, "_single_pass_parse", _forbid_single_pass)
    assert fast.count_reasoning_tokens(output) == want
    assert fast._counting_parser_engine is not None
    assert "_tpu_reasoning_reachable" in fast._counting_parser_engine.__dict__
    # Counting again on the same adapter resets the engine first.
    assert fast.count_reasoning_tokens(output) == want


def test_reasoning_reachable_from_the_config_start_state():
    from vllm.parser.qwen3 import qwen3_config

    assert reasoning_count_patch.reasoning_reachable(qwen3_config())
    # Thinking off starts in CONTENT and no transition leads into REASONING.
    assert not reasoning_count_patch.reasoning_reachable(qwen3_config(False))


def test_fast_count_short_circuits_unreachable_reasoning(monkeypatch):
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter, make_adapters
    from vllm.parser.engine.parser_engine import ParserEngine
    from vllm.parser.qwen3 import qwen3_config

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    monkeypatch.setattr(ParserEngineReasoningAdapter, "count_reasoning_tokens", stock)
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "_tpu_count_fast", False, raising=False
    )
    assert (
        reasoning_count_patch.patch_reasoning_count_fast(_make_vllm_config(True))
        is True
    )

    class _NoThinkEngine(ParserEngine):
        def __init__(self, tokenizer, tools=None, **kwargs):
            super().__init__(
                tokenizer, tools, parser_engine_config=qwen3_config(False), **kwargs
            )

    adapter_cls, _ = make_adapters(_NoThinkEngine)
    output = _ids("plain answer without thinking")
    want = stock(adapter_cls(_qwen3_tokenizer()), output)
    tok = _qwen3_tokenizer()
    fast = adapter_cls(tok)
    tok.decode.reset_mock()
    assert fast.count_reasoning_tokens(output) == want == 0
    tok.decode.assert_not_called()


def test_fast_count_subclass_fallback_and_validator_false(monkeypatch):
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter, make_adapters
    from vllm.parser.engine.parser_engine import ParserEngine
    from vllm.parser.engine.registered_adapters import Qwen3ParserReasoningAdapter
    from vllm.parser.qwen3 import qwen3_config

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    monkeypatch.setattr(ParserEngineReasoningAdapter, "count_reasoning_tokens", stock)
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "_tpu_count_fast", False, raising=False
    )
    assert (
        reasoning_count_patch.patch_reasoning_count_fast(_make_vllm_config(True))
        is True
    )

    # 1. Subclass overriding _single_pass_parse falls back to stock.
    calls: list[str] = []

    class _CustomSinglePassEngine(ParserEngine):
        def __init__(self, tokenizer, tools=None, **kwargs):
            super().__init__(
                tokenizer, tools, parser_engine_config=qwen3_config(), **kwargs
            )

        def _single_pass_parse(self, text, token_ids, initial_state=None):
            calls.append(text)
            return super()._single_pass_parse(
                text, token_ids, initial_state=initial_state
            )

    custom_cls, _ = make_adapters(_CustomSinglePassEngine)
    output = _ids("think") + [51] + _ids("done")
    want = stock(custom_cls(_qwen3_tokenizer()), output)
    calls.clear()
    assert custom_cls(_qwen3_tokenizer()).count_reasoning_tokens(output) == want
    assert len(calls) == 1

    # 2. Validator returning False matches stock count without running feed/finish.
    fast_adapter = Qwen3ParserReasoningAdapter(_qwen3_tokenizer())
    stock_adapter = Qwen3ParserReasoningAdapter(_qwen3_tokenizer())
    # Force counting engine creation with a validator returning False.
    fast_adapter.count_reasoning_tokens([ord("a")])
    stock(stock_adapter, [ord("a")])
    fast_adapter._counting_parser_engine._complete_tool_call_validator = (
        lambda _t: False
    )
    stock_adapter._counting_parser_engine._complete_tool_call_validator = (
        lambda _t: False
    )
    assert fast_adapter.count_reasoning_tokens(output) == stock(stock_adapter, output)


def test_fast_count_delegates_empty_and_streaming_valid(monkeypatch):
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
    from vllm.parser.engine.registered_adapters import Qwen3ParserReasoningAdapter

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    monkeypatch.setattr(ParserEngineReasoningAdapter, "count_reasoning_tokens", stock)
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "_tpu_count_fast", False, raising=False
    )
    assert (
        reasoning_count_patch.patch_reasoning_count_fast(_make_vllm_config(True))
        is True
    )

    # 1. Empty token_ids delegates to stock without building a counting engine.
    empty_tok = _qwen3_tokenizer()
    empty_adapter = Qwen3ParserReasoningAdapter(empty_tok)
    empty_tok.decode.reset_mock()
    assert (
        empty_adapter.count_reasoning_tokens([])
        == stock(Qwen3ParserReasoningAdapter(_qwen3_tokenizer()), [])
        == 0
    )
    assert empty_adapter._counting_parser_engine is None
    empty_tok.decode.assert_not_called()

    # 2. Streaming-valid adapter returns the cached streaming count without
    # building a counting engine or decoding again.
    output = _ids("think") + [51] + _ids("ok")
    text = "think</think>ok"
    stream_tok = _qwen3_tokenizer()
    fast_stream = Qwen3ParserReasoningAdapter(stream_tok)
    stock_stream = Qwen3ParserReasoningAdapter(_qwen3_tokenizer())
    fast_stream.extract_reasoning_streaming("", text, text, [], output, output)
    stock_stream.extract_reasoning_streaming("", text, text, [], output, output)
    assert fast_stream._streaming_count_valid is True
    stream_tok.decode.reset_mock()
    want = stock(stock_stream, output)
    assert want > 0
    assert fast_stream.count_reasoning_tokens(output) == want
    assert fast_stream._counting_parser_engine is None
    stream_tok.decode.assert_not_called()


def test_fast_flag_off_leaves_vllm_unpatched():
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    assert reasoning_count_patch.patch_reasoning_count_fast(None) is None
    assert (
        reasoning_count_patch.patch_reasoning_count_fast(_make_vllm_config(False))
        is None
    )
    assert ParserEngineReasoningAdapter.count_reasoning_tokens is stock


def test_additional_config_flag():
    assert REASONING_COUNT_FAST_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert reasoning_count_patch.enabled(None) is False
    assert reasoning_count_patch.enabled(_make_vllm_config()) is False
    assert reasoning_count_patch.enabled(_make_vllm_config(False)) is False
    assert reasoning_count_patch.enabled(_make_vllm_config(True)) is True
    with pytest.raises(ValueError, match="must be a bool"):
        reasoning_count_patch.enabled(_make_vllm_config("1"))


def test_patch_registry_wires_vllm_config_and_platform_activation(monkeypatch):
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    from vllm_torchtpu import patch_registry

    target = "vllm_torchtpu.core.reasoning_count_patch:patch_reasoning_count_fast"
    entry = next(p for p in patch_registry.PATCHES if p.target == target)
    assert "platform_activation" in entry.stages
    assert entry.vllm_config is True

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    monkeypatch.setattr(ParserEngineReasoningAdapter, "count_reasoning_tokens", stock)
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "_tpu_count_fast", False, raising=False
    )
    monkeypatch.setattr(patch_registry, "PATCHES", (entry,))
    monkeypatch.setattr(patch_registry, "_applied", set())
    patch_registry.apply("platform_activation", vllm_config=_make_vllm_config(True))
    assert ParserEngineReasoningAdapter.count_reasoning_tokens is not stock
    assert target in patch_registry._applied
