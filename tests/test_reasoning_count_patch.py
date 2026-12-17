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
"""The reasoning-count re-parse runs with tool parsing skipped and restores it;
the fast count returns the stock count without building deltas."""

import sys
import types
from unittest.mock import MagicMock

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.core import reasoning_count_patch


class FakeEngine:
    def __init__(self, tokenizer, **kwargs):
        self.skip_tool_parsing = False
        self.seen = []
        self.count = 0

    def _single_pass_parse(self, text, token_ids):
        self.seen.append(self.skip_tool_parsing)
        self.count = sum(1 for t in token_ids if t < 100)  # "reasoning" ids

    def count_reasoning_tokens(self, token_ids):
        return self.count


class FakeTokenizer:
    def decode(self, ids):
        return " ".join(map(str, ids))


def make_adapter_module():
    class ParserEngineReasoningAdapter:
        _parser_engine_cls = FakeEngine

        def __init__(self):
            self.model_tokenizer = FakeTokenizer()
            self._parser_engine = FakeEngine(None)
            self._parser_engine._prompt_closes_reasoning = False
            self._parser_engine_kwargs = {}
            self._counting_parser_engine = None
            self._streaming_count_valid = False

        def count_reasoning_tokens(self, token_ids):
            if self._streaming_count_valid:
                return -1  # the streaming engine's count
            if not token_ids:
                return 0
            raise AssertionError("unpatched re-parse")

    module = types.ModuleType("vllm.parser.engine.adapters")
    module.ParserEngineReasoningAdapter = ParserEngineReasoningAdapter
    return module


def install(monkeypatch, enabled=True):
    module = make_adapter_module()
    import vllm  # noqa: F401  (the real package; only the adapter is faked)

    for name in ("vllm.parser", "vllm.parser.engine"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.parser.engine.adapters", module)
    monkeypatch.setattr(envs, "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS", enabled)
    reasoning_count_patch.patch_reasoning_count_skip_tools()
    return module.ParserEngineReasoningAdapter


def test_reparse_skips_tool_parsing_and_restores(monkeypatch):
    adapter = install(monkeypatch)()
    assert adapter.count_reasoning_tokens([1, 2, 300, 3]) == 3
    engine = adapter._counting_parser_engine
    assert engine.seen == [True]
    assert engine.skip_tool_parsing is False


def test_streaming_count_and_empty_keep_original(monkeypatch):
    adapter = install(monkeypatch)()
    assert adapter.count_reasoning_tokens([]) == 0
    adapter._streaming_count_valid = True
    assert adapter.count_reasoning_tokens([1, 2]) == -1
    assert adapter._counting_parser_engine is None


def test_flag_off_leaves_vllm_unpatched(monkeypatch):
    cls = install(monkeypatch, enabled=False)
    assert not getattr(cls, "_tpu_count_skips_tools", False)


_QWEN3_VOCAB = {
    "<think>": 50,
    "</think>": 51,
    "<tool_call>": 60,
    "</tool_call>": 61,
    "<|im_start|>": 70,
    "<|im_end|>": 71,
}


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
    monkeypatch.setattr(envs, "VLLM_TPU_REASONING_COUNT_FAST", True)
    reasoning_count_patch.patch_reasoning_count_fast()
    assert ParserEngineReasoningAdapter.count_reasoning_tokens is not stock

    def adapter():
        a = Qwen3ParserReasoningAdapter(_qwen3_tokenizer())
        if prompt is not None:
            a.set_prompt_token_ids(prompt)
        return a

    fast = adapter()
    want = stock(adapter(), output)
    assert fast.count_reasoning_tokens(output) == want
    assert fast._counting_parser_engine is not None
    # Counting again on the same adapter resets the engine first.
    assert fast.count_reasoning_tokens(output) == want


def test_reasoning_reachable_from_the_config_start_state():
    from vllm.parser.qwen3 import qwen3_config

    assert reasoning_count_patch.reasoning_reachable(qwen3_config())
    # Thinking off starts in CONTENT and no transition leads into REASONING.
    assert not reasoning_count_patch.reasoning_reachable(qwen3_config(False))


def test_fast_flag_off_leaves_vllm_unpatched(monkeypatch):
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    stock = ParserEngineReasoningAdapter.count_reasoning_tokens
    monkeypatch.setattr(envs, "VLLM_TPU_REASONING_COUNT_FAST", False)
    reasoning_count_patch.patch_reasoning_count_fast()
    assert ParserEngineReasoningAdapter.count_reasoning_tokens is stock
