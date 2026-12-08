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
"""The windowed marker search returns what MiniMaxM3ReasoningParser's own
search returns, for any ids and markers."""

import random

import pytest

from vllm_torchtpu import reasoning_marker_search
from vllm_torchtpu.reasoning_marker_search import (
    contains_token_sequence,
    is_reasoning_end,
    patch_minimax_m3_marker_search,
    rfind_token_sequence,
)


def _reference_rfind(token_ids, marker_ids):
    # MiniMaxM3ReasoningParser._rfind_token_sequence at vLLM v0.32.0.
    if not marker_ids or len(marker_ids) > len(token_ids):
        return -1
    marker_len = len(marker_ids)
    for i in range(len(token_ids) - marker_len, -1, -1):
        if tuple(token_ids[i : i + marker_len]) == tuple(marker_ids):
            return i
    return -1


@pytest.mark.parametrize("window", [1, 3, 4096])
@pytest.mark.parametrize("seed", range(10))
def test_matches_reference_on_random_ids(seed, window, monkeypatch):
    monkeypatch.setattr(reasoning_marker_search, "_FIRST_WINDOW", window)
    rng = random.Random(seed)
    for _ in range(300):
        # A small alphabet makes partial and overlapping matches common.
        alphabet = rng.randint(1, 4)
        ids = [rng.randrange(alphabet) for _ in range(rng.randint(0, 40))]
        marker = [rng.randrange(alphabet) for _ in range(rng.randint(0, 4))]
        expected = _reference_rfind(ids, marker)
        for seq in (ids, tuple(ids), _other_sequence(ids)):
            assert rfind_token_sequence(seq, marker) == expected
            assert contains_token_sequence(seq, marker) == (expected >= 0)


def _reference_is_reasoning_end(input_ids, start_ids, end_ids):
    # MiniMaxM3ReasoningParser.is_reasoning_end at vLLM v0.32.0.
    start_index = _reference_rfind(input_ids, start_ids)
    end_index = _reference_rfind(input_ids, end_ids)
    if end_index < 0:
        return False
    if start_index < 0:
        return True
    return end_index > start_index


class _Markers:
    def __init__(self, start_ids, end_ids):
        self._start_token_ids = start_ids
        self._end_token_ids = end_ids


@pytest.mark.parametrize("window", [1, 3, 4096])
@pytest.mark.parametrize("seed", range(10))
def test_is_reasoning_end_matches_reference(seed, window, monkeypatch):
    monkeypatch.setattr(reasoning_marker_search, "_FIRST_WINDOW", window)
    rng = random.Random(seed)
    for _ in range(300):
        alphabet = rng.randint(1, 4)
        ids = [rng.randrange(alphabet) for _ in range(rng.randint(0, 40))]
        start = tuple(rng.randrange(alphabet) for _ in range(rng.randint(0, 3)))
        end = tuple(rng.randrange(alphabet) for _ in range(rng.randint(0, 3)))
        expected = _reference_is_reasoning_end(ids, start, end)
        assert is_reasoning_end(_Markers(start, end), ids) == expected
        lo = rng.randint(0, len(ids))
        tail = _reference_rfind(ids[lo:], end)
        assert rfind_token_sequence(ids, end, lo=lo) == (tail + lo if tail >= 0 else -1)


def _other_sequence(ids):
    """A Sequence that is neither a list nor a tuple."""
    return range(0) if not ids else _Seq(ids)


class _Seq:
    def __init__(self, ids):
        self._ids = ids

    def __len__(self):
        return len(self._ids)

    def __getitem__(self, item):
        return self._ids[item]

    def __iter__(self):
        return iter(self._ids)


def test_edges():
    assert rfind_token_sequence([], [1]) == -1
    assert rfind_token_sequence([1, 2], []) == -1
    assert rfind_token_sequence([1], [1, 1]) == -1
    assert rfind_token_sequence([1, 1, 1], [1, 1]) == 1
    assert rfind_token_sequence([7, 1, 2, 7], [7]) == 3
    assert rfind_token_sequence([1, 2, 1, 2, 3], [1, 2]) == 2


def test_patch_routes_parser_searches():
    parser_module = pytest.importorskip("vllm.reasoning.minimax_m3_reasoning_parser")
    patch_minimax_m3_marker_search()
    cls = parser_module.MiniMaxM3ReasoningParser
    assert cls._rfind_token_sequence([5, 9, 5], [5]) == 2
    assert cls._contains_token_sequence([5, 9, 5], [9, 5])
    assert cls.is_reasoning_end is is_reasoning_end
