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
"""Count reasoning tokens without re-parsing tool calls (default off).

When a streamed response's reasoning count is not valid, vLLM v0.34.0
re-parses the whole output with tool parsing on, and its per-chunk tool
argument conversion is quadratic in the argument length. The count reads only
the reasoning section, so the counting engine skips tool parsing, except for
grammars that can open reasoning inside content (GLM-4.7, DeepSeek V4,
Gemma 4), which keep vLLM's count. A model directory turns it on
(model_features ``reasoning_count_skip_tools``).
"""

from typing import Any

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# vLLM's ParserEngineReasoningAdapter.count_reasoning_tokens, saved when the
# patch replaces it.
_original: Any = None


def _count_reasoning_tokens(self, token_ids):
    if self.opens_reasoning_in_content:
        # Tool-call text decides where reasoning opens: keep the tool parse.
        return _original(self, token_ids)
    engine_cls = self._parser_engine_cls

    def build(*args, **kwargs):
        engine = engine_cls(*args, **kwargs)
        # The counting engine only counts; it keeps this across resets.
        engine.skip_tool_parsing = True
        return engine

    # `_original` builds its counting engine through `_parser_engine_cls`.
    self._parser_engine_cls = build
    try:
        return _original(self, token_ids)
    finally:
        del self._parser_engine_cls


# TODO(https://github.com/vllm-project/vllm/pull/69636):
# remove at the vLLM v0.35.0 pin bump.
def patch_reasoning_count_skip_tools() -> bool | None:
    """Install the count when a model directory turns on
    ``SharedFeatures.reasoning_count_skip_tools``. Returns False while it is
    off, so ``patch_registry`` tries again at the next activation."""
    global _original
    if not model_features.current().reasoning_count_skip_tools:
        return False
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    cls = ParserEngineReasoningAdapter
    if cls.count_reasoning_tokens is _count_reasoning_tokens:
        return None
    _original = cls.count_reasoning_tokens
    cls.count_reasoning_tokens = _count_reasoning_tokens
    logger.info("Reasoning token count re-parses without tool parsing")
    return None
