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
"""Find MiniMax M3 reasoning markers in a prompt without walking all of it.

``MiniMaxM3ReasoningParser.is_reasoning_end`` runs on every chat request's
whole prompt, twice: before the request reaches the engine
(``ChatCompletionRequest.resolve_reasoning_ended``) and on its first streamed
output (``parse_delta``). Each call looks for the last ``<mm:think>`` and the
last ``</mm:think>`` by building a tuple from a slice at every position, from
the end. The chat template writes ``</mm:think>`` into every past assistant
turn but never ``<mm:think>``, so the start search walks the whole prompt:
~0.5 us per prompt token on the API server's event loop, on the request's way
to the engine and to its first token.

The original returns True exactly when the end marker occurs and the start
marker does not occur at or after its last occurrence, so only the ids from
the last end marker on are searched for the start marker. Both searches scan
windows from the end with ``list.index`` and check the whole marker only where
its first id matches.
"""

from collections.abc import Sequence

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The first window from the end; each further window doubles, so a marker
# near the end costs a few thousand compares and an absent one ~2x the ids.
_FIRST_WINDOW = 4096


def rfind_token_sequence(
    token_ids: Sequence[int], marker_ids: Sequence[int], lo: int = 0
) -> int:
    """The largest ``i >= lo`` with ``token_ids[i:i + len(marker_ids)] ==
    marker_ids``, or -1 (also for an empty marker)."""
    m = len(marker_ids)
    if not marker_ids or m > len(token_ids) - lo:
        return -1
    ids = token_ids if isinstance(token_ids, list | tuple) else list(token_ids)
    marker = tuple(marker_ids)
    hi = len(ids) - m + 1  # candidate starts are [lo, hi)
    width = _FIRST_WINDOW
    while hi > lo:
        start = max(lo, hi - width)
        found, i = -1, start
        while True:
            try:
                i = ids.index(marker[0], i, hi)
            except ValueError:
                break
            if tuple(ids[i : i + m]) == marker:
                found = i
            i += 1
        if found >= 0:
            return found
        hi, width = start, width * 2
    return -1


def contains_token_sequence(
    token_ids: Sequence[int], marker_ids: Sequence[int]
) -> bool:
    return rfind_token_sequence(token_ids, marker_ids) >= 0


# Mirrors MiniMaxM3ReasoningParser.is_reasoning_end of the pinned vLLM
# (v0.32.0); re-check it against a new pin before keeping the patch.
def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
    end = rfind_token_sequence(input_ids, self._end_token_ids)
    if end < 0:
        return False
    return rfind_token_sequence(input_ids, self._start_token_ids, lo=end) < 0


def patch_minimax_m3_marker_search() -> None:
    """Route ``MiniMaxM3ReasoningParser``'s marker searches through the
    functions above."""
    from vllm.reasoning import minimax_m3_reasoning_parser as parser_module

    cls = parser_module.MiniMaxM3ReasoningParser
    cls._rfind_token_sequence = staticmethod(rfind_token_sequence)
    cls._contains_token_sequence = staticmethod(contains_token_sequence)
    cls.is_reasoning_end = is_reasoning_end
    logger.info("MiniMaxM3ReasoningParser: windowed reasoning marker search")
