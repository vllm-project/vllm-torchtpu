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
"""The reasoning-count re-parse runs with tool parsing skipped and restores it."""

import sys
import types

import pytest

from vllm_torchtpu import model_features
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
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(reasoning_count_skip_tools=enabled),
    )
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


GLM = "zai-org/GLM-5.2-FP8"
_CALL = (
    "<tool_call>write<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
    "<arg_key>content</arg_key><arg_value>" + "x y " * 40 + "</arg_value></tool_call>"
)


@pytest.mark.parametrize(
    "prompt, output",
    [
        ("", "<think>Let me think about the file.</think>" + _CALL),
        ("", "Let me think about the file.</think>" + _CALL),
        ("", "<think>Let me think.</think>Hello there."),
        ("", "Plain answer" + _CALL),
        # The prompt closes reasoning: the whole output is content.
        ("<|assistant|><think></think>", "Hello" + _CALL),
    ],
)
def test_real_parser_counts_match_the_full_reparse(monkeypatch, prompt, output):
    """The pinned vLLM GLM-4.7 parser counts the same reasoning tokens with
    tool parsing skipped as with the original tool-parsing re-parse."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("vllm.parser.engine.registered_adapters")
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
    from vllm.parser.engine.registered_adapters import (
        Glm47MoeParserReasoningAdapter as Adapter,
    )

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(GLM)
    except Exception as e:  # no network / no cache
        pytest.skip(f"{GLM} tokenizer unavailable: {e}")
    original = ParserEngineReasoningAdapter.count_reasoning_tokens
    # Restored after the test, with the marker the patch sets.
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "count_reasoning_tokens", original
    )
    monkeypatch.setattr(
        ParserEngineReasoningAdapter, "_tpu_count_skips_tools", False, raising=False
    )
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(reasoning_count_skip_tools=True),
    )
    reasoning_count_patch.patch_reasoning_count_skip_tools()
    assert ParserEngineReasoningAdapter.count_reasoning_tokens is not original

    ids = tokenizer.encode(output, add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    def adapter():
        a = Adapter(tokenizer)
        if prompt_ids:
            a.adjust_initial_state_from_prompt(prompt_ids)
            a.set_prompt_token_ids(prompt_ids)
        return a

    patched = adapter()
    assert patched.count_reasoning_tokens(ids) == original(adapter(), ids)
    assert patched._counting_parser_engine.skip_tool_parsing is False
