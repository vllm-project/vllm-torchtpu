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
"""SegmentTokenizer's trie split: the same added-token matches and ids as the
longest-first alternation."""

import random
import re

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

from vllm_torchtpu.segment_tokenize import SegmentTokenizer, _trie_pattern

pytestmark = pytest.mark.cpu_test

# Nested, overlapping and prefix-sharing tokens, as in DeepSeek V4's list.
NESTED = ["<", "<a", "<ab>", "<abc>", "ab", "b>", "</t>", "</t", "<｜x｜>", "<｜x｜>y"]
DEEPSEEK_LIKE = (
    [f"<｜place▁holder▁no▁{i}｜>" for i in range(300)]
    + [f"<|place_holder_mm_span_{i:04d}|>" for i in range(100)]
    + ["<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "<dsml:", "</dsml:"]
    + ["<|EOT|>", "｜DSML｜", "<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>"]
)
WORDS = ["the", "quick", "fox", "42", "é", "中文", "def", "(", ")", "<div>", "a < b"]


def _alternation(tokens: list[str]) -> re.Pattern:
    alts = sorted(tokens, key=len, reverse=True)
    return re.compile("|".join(re.escape(a) for a in alts))


def _texts(tokens: list[str], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    parts = tokens + [t[: rng.randrange(1, len(t))] for t in tokens if len(t) > 1]
    parts += [t[1:] for t in tokens if len(t) > 1] + WORDS + ["<", "｜", ">", " "]
    return [
        "".join(rng.choice(parts) for _ in range(rng.randrange(1, 120)))
        for _ in range(n)
    ]


def _spans(pattern: re.Pattern, text: str) -> list[tuple[int, int]]:
    return [m.span() for m in pattern.finditer(text)]


@pytest.mark.parametrize(
    "tokens", [NESTED, DEEPSEEK_LIKE, ["<only>"], ["", "a", "ab"], []]
)
def test_trie_matches_alternation(tokens):
    old, new = (
        _alternation(tokens),
        re.compile(_trie_pattern(sorted(tokens, key=len, reverse=True))),
    )
    for text in _texts(tokens, 3000, seed=len(tokens)) if tokens else ["", "abc <"]:
        assert _spans(new, text) == _spans(old, text), text


def test_texts_reach_longest_match():
    # Sensitivity: shortest-first alternation differs on these texts, so the
    # equality above checks the longest-match rule.
    shortest = re.compile("|".join(re.escape(a) for a in sorted(NESTED, key=len)))
    old = _alternation(NESTED)
    assert any(_spans(shortest, t) != _spans(old, t) for t in _texts(NESTED, 3000, 0))


ADDED = ["<|user|>", "<|u|>", "<|assistant|>", "<tool_call>", "</tool_call>", "<tool>"]


def _backend() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    rng = random.Random(1)
    corpus = [" ".join(rng.choice(WORDS) for _ in range(40)) for _ in range(200)]
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=ADDED,
        ),
    )
    return tok


@pytest.mark.parametrize("max_prompts", [0, 4])
def test_trie_split_gives_same_ids(max_prompts):
    backend = _backend()
    old = SegmentTokenizer(backend, 1 << 20, max_prompts)
    new = SegmentTokenizer(backend, 1 << 20, max_prompts, trie_split=True)
    texts = _texts(ADDED, 400, seed=7)
    texts += [texts[i] + texts[i + 1] for i in range(0, 200, 2)]  # shared prefixes
    for text in texts:
        want = backend.encode(text, add_special_tokens=False).ids
        assert new.encode(text) == want == old.encode(text), text


@pytest.mark.parametrize(
    "deep",
    [["<" + "a" * 3000], ["<" + "a" * k for k in range(1, 700)]],
    ids=["long-token", "nested-prefixes"],
)
def test_too_deep_trie_falls_back_to_the_alternation(deep):
    # Either shape passes Python's recursion limit while the trie regex is built
    # or compiled; the tokenizer must still construct and split exactly.
    backend = _backend()
    backend.add_tokens([AddedToken(t, normalized=False) for t in deep])
    seg = SegmentTokenizer(backend, 1 << 20, trie_split=True)
    alts = sorted(seg._added_id, key=len, reverse=True)
    assert seg._split.pattern == "|".join(re.escape(a) for a in alts)
    for text in (deep[-1] + "<|user|>", "x" + deep[0] + "a<tool>" + deep[-1][:-1]):
        assert seg.encode(text) == backend.encode(text, add_special_tokens=False).ids


def test_flag_is_off_by_default_and_out_of_the_compile_cache_key(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    monkeypatch.delenv("VLLM_TPU_SEGMENT_TOKENIZE_TRIE_SPLIT", raising=False)
    assert envs.VLLM_TPU_SEGMENT_TOKENIZE_TRIE_SPLIT is False
    assert "VLLM_TPU_SEGMENT_TOKENIZE_TRIE_SPLIT" in _TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize("value, trie", [(None, False), ("1", True)])
def test_env_switch_reaches_the_segment_tokenizer(monkeypatch, value, trie):
    """Through the renderer patch, the flag picks the split pattern, and the ids
    match vLLM's original tokenize path either way."""
    transformers = pytest.importorskip("transformers")
    from vllm.renderers import base as renderer_base
    from vllm.renderers.params import TokenizeParams

    from vllm_torchtpu import segment_tokenize as st

    cls = renderer_base.BaseRenderer
    original = cls._tokenize_prompt
    # Registered so the patched method is undone after the test.
    monkeypatch.setattr(cls, "_tokenize_prompt", original)
    monkeypatch.setattr(cls, "_tpu_segment_tokenize", False, raising=False)
    monkeypatch.setattr(st, "_INSTANCES", {})
    # setenv, not setattr on envs: undoing a setattr leaves a real attribute
    # that hides envs.__getattr__ from later tests in the session.
    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE", "1")
    if value is None:
        monkeypatch.delenv("VLLM_TPU_SEGMENT_TOKENIZE_TRIE_SPLIT", raising=False)
    else:
        monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE_TRIE_SPLIT", value)
    st.patch_renderer_segment_tokenize()

    class Renderer(cls):
        def render_messages(self, messages, params):
            raise NotImplementedError

    # __init__ needs a whole VllmConfig; the tokenize path reads only the
    # tokenizer.
    renderer = object.__new__(Renderer)
    renderer.tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=_backend()
    )
    prompt = {"prompt": "<|user|>the quick fox<tool_call>42</tool_call><|assistant|>"}
    params = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
    got = renderer._tokenize_prompt(dict(prompt), params)

    ((_, seg),) = st._INSTANCES.values()
    alts = sorted(seg._added_id, key=len, reverse=True)
    alternation = "|".join(re.escape(a) for a in alts)
    assert seg._split.pattern == (_trie_pattern(alts) if trie else alternation)
    assert got == original(renderer, dict(prompt), params)
