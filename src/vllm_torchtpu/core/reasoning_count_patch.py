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

VLLM_TPU_REASONING_COUNT_SKIP_TOOLS, off by default.

After a streamed chat completion, the server counts the response's reasoning
tokens (``usage.completion_tokens_details``). When the streaming count is not
valid, ``ParserEngineReasoningAdapter.count_reasoning_tokens`` re-parses the
whole output in a fresh parser engine with tool parsing on: every chunk of a
tool call recomputes the call's full argument JSON (regex conversion plus the
safe-prefix scan), which is quadratic in the argument length. One long tool
argument (a large file write) holds the API server's event loop, and with it
every request, for minutes (observed 333 s, py-spy in
``_qwen3_arg_converter`` / ``_safe_arg_prefix`` under ``count_reasoning_tokens``).

The reasoning count only depends on the reasoning section, so the re-parse
runs with tool parsing skipped. Same count, linear time.

VLLM_TPU_REASONING_COUNT_FAST, off by default, skips the re-parse's delta
building altogether. The count is the counting engine's
``reasoning_token_count``: the token counts of the REASONING_CHUNK events its
streaming engine emits in ``feed`` and ``finish``; the deltas and tool-call
results of the single pass are discarded. It returns the same number two ways:

- When no state that emits REASONING_CHUNK is reachable from the engine's
  start state, the count is 0 for any output and nothing is parsed. The
  streaming engine changes state only through its config's transitions, or to
  CONTENT, so reachability over those decides it.
- Otherwise it runs the same reset, feed and finish on the same counting
  engine and reads the same counter, without the delta and tool-call
  bookkeeping.
"""

from collections.abc import Sequence
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Set on a counting engine: whether its config can emit REASONING_CHUNK.
_REACHABLE_ATTR = "_tpu_reasoning_reachable"


def patch_reasoning_count_skip_tools() -> None:
    if not envs.VLLM_TPU_REASONING_COUNT_SKIP_TOOLS:
        return
    try:
        from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
    except ImportError:
        return
    if getattr(ParserEngineReasoningAdapter, "_tpu_count_skips_tools", False):
        return

    def count_reasoning_tokens(self, token_ids):
        if self._streaming_count_valid or not token_ids:
            return original(self, token_ids)
        if self._counting_parser_engine is None:
            # As the pinned vLLM builds it.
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


def reasoning_reachable(config: Any) -> bool:
    """Whether a streaming engine on ``config`` can emit REASONING_CHUNK."""
    from vllm.parser.engine.events import EventType
    from vllm.parser.engine.parser_engine_config import ParserState

    emitting = {
        state
        for state, event in config.content_events.items()
        if event == EventType.REASONING_CHUNK
    }
    seen = {config.initial_state, ParserState.CONTENT}
    todo = list(seen)
    while todo:
        state = todo.pop()
        for (src, _terminal), transition in config.transitions.items():
            if src == state and transition.next_state not in seen:
                seen.add(transition.next_state)
                todo.append(transition.next_state)
    return not emitting.isdisjoint(seen)


def count_reasoning_tokens_fast(adapter: Any, token_ids: Sequence[int], orig) -> int:
    """``orig(adapter, token_ids)`` without the deltas its single pass builds."""
    from vllm.parser.engine.parser_engine import ParserEngine

    if adapter._streaming_count_valid or not token_ids:
        return orig(adapter, token_ids)
    engine = adapter._counting_parser_engine
    if engine is None:
        # As the pinned vLLM builds it.
        engine = adapter._parser_engine_cls(
            adapter.model_tokenizer, **adapter._parser_engine_kwargs
        )
        engine._prompt_closes_reasoning = (
            adapter._parser_engine._prompt_closes_reasoning
        )
        adapter._counting_parser_engine = engine
    if type(engine)._single_pass_parse is not ParserEngine._single_pass_parse:
        # A parser engine with its own single pass may count differently.
        return orig(adapter, token_ids)
    reachable = engine.__dict__.get(_REACHABLE_ATTR)
    if reachable is None:
        reachable = reasoning_reachable(engine.parser_engine_config)
        setattr(engine, _REACHABLE_ATTR, reachable)
    if not reachable:
        return 0
    text = adapter.model_tokenizer.decode(token_ids)
    validator = engine._complete_tool_call_validator
    if validator is None or validator(text) is not False:
        # The first three steps of ParserEngine._single_pass_parse.
        engine._reset()
        engine._feed(text, token_ids)
        engine._engine.finish()
    return engine.count_reasoning_tokens(token_ids)


def patch_reasoning_count_fast() -> None:
    """Route ``ParserEngineReasoningAdapter.count_reasoning_tokens`` through
    ``count_reasoning_tokens_fast``; a no-op unless
    VLLM_TPU_REASONING_COUNT_FAST is set."""
    if not envs.VLLM_TPU_REASONING_COUNT_FAST:
        return
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    cls = ParserEngineReasoningAdapter
    if getattr(cls, "_tpu_count_fast", False):
        return
    orig = cls.count_reasoning_tokens

    def count_reasoning_tokens(self, token_ids):
        return count_reasoning_tokens_fast(self, token_ids, orig)

    cls.count_reasoning_tokens = count_reasoning_tokens
    cls._tpu_count_fast = True
    logger.info(
        "VLLM_TPU_REASONING_COUNT_FAST: reasoning-token counts skip the delta rebuild"
    )
