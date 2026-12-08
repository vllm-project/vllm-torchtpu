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
"""The MiniMax-M3 marker searches return what vLLM's return."""

import random

import pytest
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.minimax_m3_reasoning_parser import MiniMaxM3ReasoningParser

from vllm_torchtpu import reasoning_parsers
from vllm_torchtpu.reasoning_parsers import (
    TpuMiniMaxM3ReasoningParser,
    contains_token_sequence,
    register_reasoning_parsers,
    rfind_token_sequence,
)

_rfind = MiniMaxM3ReasoningParser._rfind_token_sequence
_contains = MiniMaxM3ReasoningParser._contains_token_sequence


def _cases(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        alphabet = rng.randint(1, 4)
        tokens = [rng.randrange(alphabet) for _ in range(rng.randint(0, 40))]
        marker = [rng.randrange(alphabet) for _ in range(rng.randint(0, 4))]
        yield tokens, marker
        yield tuple(tokens), tuple(marker)


@pytest.mark.parametrize("window", [1, 2, 3, 4096])
def test_rfind_matches_vllm(monkeypatch, window):
    monkeypatch.setattr(reasoning_parsers, "_RFIND_WINDOW", window)
    for tokens, marker in _cases(window, 4000):
        assert rfind_token_sequence(tokens, marker) == _rfind(tokens, marker)


def test_contains_matches_vllm():
    for tokens, marker in _cases(1, 4000):
        assert contains_token_sequence(tokens, marker) == _contains(tokens, marker)


def test_long_prompt_without_start_marker():
    start, end = 200059, 200060
    prompt = [7] * 300_000
    prompt[-5000] = end
    assert rfind_token_sequence(prompt, (start,)) == -1
    assert rfind_token_sequence(prompt, (end,)) == len(prompt) - 5000
    prompt[10] = start
    assert rfind_token_sequence(prompt, (start,)) == 10
    assert contains_token_sequence(prompt, (start,))


def test_registered_under_minimax_m3(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_REASONING_FAST_SEARCH", True, raising=False)
    register_reasoning_parsers()
    parser_cls = ReasoningParserManager.get_reasoning_parser("minimax_m3")
    assert parser_cls is TpuMiniMaxM3ReasoningParser
    assert issubclass(parser_cls, MiniMaxM3ReasoningParser)


def test_not_registered_without_the_switch(monkeypatch):
    """TPU_MINIMAX_M3_REASONING_FAST_SEARCH off (the default): nothing is
    registered, vLLM's parser stays."""
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_REASONING_FAST_SEARCH", False, raising=False)
    calls = []
    monkeypatch.setattr(
        ReasoningParserManager, "register_module", lambda *a, **k: calls.append(a)
    )
    register_reasoning_parsers()
    assert not calls
