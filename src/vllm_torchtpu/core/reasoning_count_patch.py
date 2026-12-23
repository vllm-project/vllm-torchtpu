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
"""Count reasoning tokens without rebuilding unused single-pass deltas.

Enabled via ``additional_config["tpu_reasoning_count_fast"] = True`` (default
off). Invariants: returns 0 without parsing when no ``REASONING_CHUNK`` state
is reachable; otherwise runs the counting engine's reset/feed/finish and reads
its counter, falling back to stock ``count_reasoning_tokens`` if a subclass
overrides ``_single_pass_parse``. See ``docs/developers_guide/reasoning_count_fast.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.additional_config_flags import (
    REASONING_COUNT_FAST_KEY,
    additional_config_bool,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Set on a counting engine: whether its config can emit REASONING_CHUNK.
_REACHABLE_ATTR = "_tpu_reasoning_reachable"


def enabled(vllm_config: VllmConfig | None = None) -> bool:
    return additional_config_bool(vllm_config, REASONING_COUNT_FAST_KEY)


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
        logger.warning_once(
            "%s: %s overrides _single_pass_parse; falling back to stock "
            "count_reasoning_tokens",
            REASONING_COUNT_FAST_KEY,
            type(engine).__name__,
        )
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


def patch_reasoning_count_fast(
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Route ``ParserEngineReasoningAdapter.count_reasoning_tokens`` through
    ``count_reasoning_tokens_fast`` when ``tpu_reasoning_count_fast`` is set."""
    if vllm_config is None:
        return False
    if not enabled(vllm_config):
        return None
    from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

    cls = ParserEngineReasoningAdapter
    if getattr(cls, "_tpu_count_fast", False):
        return True
    orig = cls.count_reasoning_tokens

    def count_reasoning_tokens(self, token_ids):
        return count_reasoning_tokens_fast(self, token_ids, orig)

    cls.count_reasoning_tokens = count_reasoning_tokens  # type: ignore[method-assign]
    cls._tpu_count_fast = True
    logger.info(
        "%s=true: reasoning-token counts skip the delta rebuild",
        REASONING_COUNT_FAST_KEY,
    )
    return True
