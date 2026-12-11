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
"""Count reasoning tokens without re-parsing tool calls.

Off by default; a model directory turns it on (model_features
``reasoning_count_skip_tools``).

After a streamed chat completion, the server counts the response's reasoning
tokens (``usage.completion_tokens_details``). When the streaming count is not
valid, ``ParserEngineReasoningAdapter.count_reasoning_tokens`` re-parses the
whole output in a fresh parser engine with tool parsing on: every chunk of a
tool call recomputes the call's full argument JSON (regex conversion plus the
safe-prefix scan), which is quadratic in the argument length. One long tool
argument (a large file write) holds the API server's event loop, and with it
every request, for minutes (333 s in one served run, py-spy in
``_qwen3_arg_converter`` / ``_safe_arg_prefix`` under ``count_reasoning_tokens``).

The reasoning count only depends on the reasoning section, so the re-parse
runs with tool parsing skipped. Same count, linear time.
"""

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


# TODO(https://github.com/vllm-project/vllm/issues/71723): remove once vLLM's
# ParserEngineReasoningAdapter.count_reasoning_tokens re-parses with tool
# parsing skipped.
def patch_reasoning_count_skip_tools() -> bool | None:
    """Install the count when a model directory turns on
    ``SharedFeatures.reasoning_count_skip_tools``. Returns False while it is
    off, so ``patch_registry`` tries again at the next activation: a
    model-less config (a bare ``VllmConfig()``) leaves the features
    unconfigured, and the real config that follows may turn it on."""
    if not model_features.current().reasoning_count_skip_tools:
        return False
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    if getattr(ParserEngineReasoningAdapter, "_tpu_count_skips_tools", False):
        return

    # A copy of vllm v0.34.0
    # vllm/parser/engine/adapters.py:ParserEngineReasoningAdapter.count_reasoning_tokens
    # with tool parsing skipped around the re-parse; diff against that method on
    # a pin bump. `original` cannot be wrapped: it builds the counting engine
    # and re-parses in one call, so there is no point to set the flag between.
    def count_reasoning_tokens(self, token_ids):
        if self._streaming_count_valid or not token_ids:
            return original(self, token_ids)
        if self._counting_parser_engine is None:
            self._counting_parser_engine = self._parser_engine_cls(
                self.model_tokenizer, **self._parser_engine_kwargs
            )
            self._counting_parser_engine._prompt_closes_reasoning = (
                self._parser_engine._prompt_closes_reasoning
            )
        engine = self._counting_parser_engine
        saved = engine.skip_tool_parsing
        engine.skip_tool_parsing = True
        try:
            engine._single_pass_parse(self.model_tokenizer.decode(token_ids), token_ids)
        finally:
            engine.skip_tool_parsing = saved
        return engine.count_reasoning_tokens(token_ids)

    original = ParserEngineReasoningAdapter.count_reasoning_tokens
    ParserEngineReasoningAdapter.count_reasoning_tokens = count_reasoning_tokens
    ParserEngineReasoningAdapter._tpu_count_skips_tools = True
    logger.info("Reasoning token count re-parses without tool parsing")
