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
"""SegmentTokenizer cuts long new pieces after newlines and encodes the parts
together; the ids stay those of the whole text."""

import random

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from vllm_torchtpu import segment_tokenize as st
from vllm_torchtpu.segment_tokenize import SegmentTokenizer

pytestmark = pytest.mark.cpu_test

# DeepSeek V4's pre-tokenizer patterns, as its tokenizer.json has them.
DEEPSEEK_SPLITS = [
    "\\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    (
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+"
        "|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*"
        "|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
    ),
]
ADDED = ["<|user|>", "<|assistant|>", "<tool_call>", "</tool_call>"]
ATOMS = [
    "the", "Quick", " fox", "42", "1234567", "é", "中文", "カタ", "def", "(", ")",
    "<div>", "a < b", "\n", "\n\n", "\r\n", " \n", "\t", "  ", " ", "'s", ".x",
    "!!", "—", "\u00a0", "\u3000", "x\u200by", "😀",
]  # fmt: skip


def _deepseek_like(pre=None) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre or pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(p), "isolated") for p in DEEPSEEK_SPLITS]
        + [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tok.decoder = decoders.ByteLevel()
    rng = random.Random(1)
    corpus = ["".join(rng.choice(ATOMS) for _ in range(60)) for _ in range(300)]
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=600,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=ADDED,
        ),
    )
    return tok


def _texts(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [
        "".join(rng.choice(ATOMS + ADDED) for _ in range(rng.randrange(1, 400)))
        for _ in range(n)
    ]


def test_cut_parts_end_after_a_newline_before_non_whitespace(monkeypatch):
    monkeypatch.setattr(st, "_CUT_CHARS", 8)
    for text in _texts(500, seed=3):
        parts = st._cut(text)
        assert "".join(parts) == text
        if len(text) <= 16:
            assert parts == [text]
        for part, after in zip(parts, parts[1:]):
            assert len(part) >= 8 and part.endswith("\n")
            assert not after[0].isspace()


@pytest.mark.parametrize("max_prompts", [0, 4])
def test_cut_pieces_give_the_ids_of_the_whole_text(monkeypatch, max_prompts):
    monkeypatch.setattr(st, "_CUT_CHARS", 8)
    backend = _deepseek_like()
    seg = SegmentTokenizer(backend, 1 << 20, max_prompts)
    assert seg._cut is st._cut
    texts = _texts(400, seed=7)
    texts += [texts[i] + texts[i + 1] for i in range(0, 200, 2)]  # shared prefixes
    cuts = 0
    for text in texts:
        assert seg.encode(text) == backend.encode(text, add_special_tokens=False).ids
        cuts += len(st._cut(text)) - 1
    assert cuts > 1000  # the texts do reach the cut path


@pytest.mark.parametrize(
    "pre",
    [
        pre_tokenizers.ByteLevel(add_prefix_space=False),  # its own regex
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex("[a-z]+\\n[a-z]+"), "isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        ),
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(DEEPSEEK_SPLITS[2]), "removed"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(DEEPSEEK_SPLITS[0]), "isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        ),
        pre_tokenizers.Sequence(
            [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
            + [pre_tokenizers.Split(Regex(p), "isolated") for p in DEEPSEEK_SPLITS]
        ),
    ],
    ids=[
        "byte-level-regex",
        "unknown-pattern",
        "not-isolated",
        "byte-level-only",
        "no-newline-split",
        "split-after-byte-level",
    ],
)
def test_other_pre_tokenizers_encode_pieces_whole(monkeypatch, pre):
    assert st._newline_cuts_are_exact(_deepseek_like()) is True
    backend = _deepseek_like(pre)
    assert st._newline_cuts_are_exact(backend) is False
    seg = SegmentTokenizer(backend, 1 << 20)
    assert seg._cut is None
    monkeypatch.setattr(st, "_CUT_CHARS", 8)
    text = "abc\nxyz\n" * 10
    assert seg.encode(text) == backend.encode(text, add_special_tokens=False).ids
