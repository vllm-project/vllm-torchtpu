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
"""MiniMax-M3 reasoning parser that finds its markers at C speed.

vLLM's ``MiniMaxM3ReasoningParser`` finds ``<mm:think>`` / ``</mm:think>`` by
building a tuple slice at every position of the token list. The chat route
runs ``is_reasoning_end`` on the whole prompt on the API server's event loop
twice per request: before the response headers go out and on the first
streamed delta. A conversation whose assistant turns carry no reasoning has no
``<mm:think>`` in its prompt, so each call walks the whole prompt in Python.

The two searches below return what vLLM's return for every input. They look
for the marker's first token with ``in`` and ``index``, which run in C, and
compare the rest of the marker only where that token is.

The searches are private helpers of vLLM's parser, so this override is tied to
the pinned vLLM: re-check it on every vLLM bump, and delete it once vLLM's own
searches stop walking the list in Python (the fix belongs upstream).
"""

from collections.abc import Sequence

from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.minimax_m3_reasoning_parser import MiniMaxM3ReasoningParser

# How many candidate starts the backward search copies and tests at a time.
_RFIND_WINDOW = 4096


def rfind_token_sequence(token_ids: Sequence[int], marker_ids: Sequence[int]) -> int:
    """The last index where ``marker_ids`` starts in ``token_ids``, or -1."""
    marker_len = len(marker_ids)
    if not marker_len or marker_len > len(token_ids):
        return -1
    marker = tuple(marker_ids)
    first = marker[0]
    if first not in token_ids:
        return -1
    end = len(token_ids) - marker_len + 1  # candidate starts are below end
    while end > 0:
        start = max(0, end - _RFIND_WINDOW)
        window = token_ids[start:end]
        if first not in window:
            end = start
            continue
        i = start + len(window) - 1 - window[::-1].index(first)
        if tuple(token_ids[i : i + marker_len]) == marker:
            return i
        end = i
    return -1


def contains_token_sequence(
    token_ids: Sequence[int], marker_ids: Sequence[int]
) -> bool:
    """Whether ``marker_ids`` occurs in ``token_ids``."""
    marker_len = len(marker_ids)
    if not marker_len or marker_len > len(token_ids):
        return False
    marker = tuple(marker_ids)
    first = marker[0]
    if marker_len == 1:
        return first in token_ids
    last_start = len(token_ids) - marker_len
    i = 0
    while True:
        try:
            i = token_ids.index(first, i, last_start + 1)
        except ValueError:
            return False
        if tuple(token_ids[i : i + marker_len]) == marker:
            return True
        i += 1


class TpuMiniMaxM3ReasoningParser(MiniMaxM3ReasoningParser):
    _rfind_token_sequence = staticmethod(rfind_token_sequence)
    _contains_token_sequence = staticmethod(contains_token_sequence)


def register_reasoning_parsers() -> None:
    """With TPU_MINIMAX_M3_REASONING_FAST_SEARCH (the c32 point sets it):
    `--reasoning-parser minimax_m3` resolves to the C-speed searches. Off
    keeps vLLM's parser."""
    from vllm_torchtpu import envs

    if not envs.TPU_MINIMAX_M3_REASONING_FAST_SEARCH:
        return
    ReasoningParserManager.register_module(
        "minimax_m3", module=TpuMiniMaxM3ReasoningParser
    )
