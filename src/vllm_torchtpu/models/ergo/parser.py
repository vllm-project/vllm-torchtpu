# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Ergo reasoning parser (`--reasoning-parser ergo`).

Follows upstream vLLM's `vllm/parser/ergo.py`, reasoning extraction only. An
Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt::

    ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>

Stray CONTROL tokens are dropped, and a `<ctrl1>` in content reopens reasoning.
A prompt that already closes the block (thinking off) starts in content. The
tool-call states are kept so that `<ctrl3>...<ctrl4>` leaves the reasoning and
content as upstream's; no tool parser is registered.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.utils import extract_json_member_object

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

INTERACTION_START = "<ctrl0>"
REASONING_START = "<ctrl1>"
REASONING_END = "<ctrl2>"
FUNCTION_START = "<ctrl3>"
FUNCTION_END = "<ctrl4>"
INTERACTION_END = "<ctrl100>"


def _ergo_arg_converter(raw_args: str, partial: bool) -> str:
    args = extract_json_member_object(raw_args, "arguments")
    return args if args is not None else ("" if partial else "{}")


def _drop(state: ParserState) -> Transition:
    return Transition(state, ())


@functools.cache
def ergo_config() -> ParserEngineConfig:
    reasoning, content = ParserState.REASONING, ParserState.CONTENT
    return ParserEngineConfig(
        name="ergo",
        initial_state=reasoning,
        turn_boundary_tokens=frozenset((INTERACTION_START, INTERACTION_END)),
        terminals={
            "THINK_START": REASONING_START,
            "THINK_END": REASONING_END,
            "TOOL_START": FUNCTION_START,
            "TOOL_END": FUNCTION_END,
        },
        token_id_terminals={
            "THINK_START": REASONING_START,
            "THINK_END": REASONING_END,
            "TOOL_START": FUNCTION_START,
            "TOOL_END": FUNCTION_END,
        },
        transitions={
            (reasoning, "THINK_END"): Transition(content, (EventType.REASONING_END,)),
            (reasoning, "THINK_START"): _drop(reasoning),
            (reasoning, "TOOL_START"): _drop(reasoning),
            (reasoning, "TOOL_END"): _drop(reasoning),
            (content, "THINK_START"): Transition(reasoning, ()),
            (content, "THINK_END"): _drop(content),
            (content, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)
            ),
            (content, "TOOL_END"): _drop(content),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                content, (EventType.TOOL_CALL_END,)
            ),
        },
        arg_converter=_ergo_arg_converter,
        tool_args_json=True,
        # The reference keeps reasoning and content text as generated.
        strip_trailing_reasoning_whitespace=False,
        drop_whitespace_only_content_before_tools=False,
        strip_content_whitespace_with_tools=False,
    )


class ErgoParser(ParserEngine):
    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("parser_engine_config", ergo_config())
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Start in content when the prompt tail closes reasoning (thinking
        off or a continued final message)."""
        self.set_prompt_token_ids(prompt_token_ids)
        self._reset()
        self._streaming_initialized = True


ErgoParserReasoningAdapter, _ = make_adapters(ErgoParser)
