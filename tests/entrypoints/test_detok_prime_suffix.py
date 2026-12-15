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
"""A decode stream primed with the prompt suffix writes the same text for
every output token as one primed with the whole prompt."""

import random
from types import SimpleNamespace

import pytest
import tokenizers
from model_features_test_utils import turn_on
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)
from vllm import SamplingParams
from vllm.v1.engine import detokenizer

from vllm_torchtpu.detok_prime_suffix import (
    LONGEST_SUFFIX,
    REPLACEMENT_CHARACTER,
    SHORTEST_SUFFIX,
    prompt_suffix,
)

# A toy byte-level BPE tokenizer with added tokens.
SPECIALS = [
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "[gMASK]",
    "<sop>",
    "<think>",
    "</think>",
    "/nothink",
]
# Overlapping added tokens exercise leftmost-longest matching.
OVERLAP = ["<a>", "<a>b", "b<a"]

CORPUS = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "  def f(x):\n\treturn x  # 123 4567 89\r\n"
    "naïve café — 東京 😀  \n\n\n   tabs\t\tand  spaces   \n"
)


def _toy_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                tokenizers.Regex(
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
                    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                ),
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator([CORPUS] * 50, trainer=trainer)
    tok.add_special_tokens([AddedToken(s, normalized=False) for s in SPECIALS])
    tok.add_tokens([AddedToken(s, normalized=False) for s in OVERLAP])
    return tok


def _random_text(rng, n_parts):
    atoms = (
        SPECIALS
        + OVERLAP
        + [
            "<",
            "|",
            "<|user",
            "user|>",
            "<a",
            "a>",
            "b",
            "\n",
            "\r\n",
            " ",
            "  ",
            "\t",
            "'s",
            "123456",
            "😀",
            "東京",
        ]
    )
    out = []
    for _ in range(n_parts):
        if rng.random() < 0.5:
            out.append(rng.choice(atoms))
        else:
            s = rng.randrange(len(CORPUS))
            out.append(CORPUS[s : s + rng.randrange(1, 120)])
    return "".join(out)


def _streamed(tokenizer, prime, outputs, skip_special_tokens):
    stream = decoders.DecodeStream(
        ids=list(prime), skip_special_tokens=skip_special_tokens
    )
    texts = []
    for token_id in outputs:
        try:
            texts.append(stream.step(tokenizer, token_id))
        except Exception as error:
            texts.append(f"error: {error}")
            stream = decoders.DecodeStream(skip_special_tokens=skip_special_tokens)
    return texts


def _cases(tokenizer, seed, count):
    rng = random.Random(seed)
    vocab = tokenizer.get_vocab_size()
    for _ in range(count):
        prompt = tokenizer.encode(_random_text(rng, rng.randrange(1, 40))).ids
        if rng.random() < 0.2:
            prompt += [rng.randrange(vocab) for _ in range(rng.randrange(1, 4))]
        if rng.random() < 0.5:
            outputs = tokenizer.encode(_random_text(rng, rng.randrange(1, 10))).ids
        else:
            outputs = [rng.randrange(vocab) for _ in range(rng.randrange(1, 30))]
        yield prompt, outputs


def _emoji_pieces(tokenizer):
    pieces = tokenizer.encode("😀").ids
    assert len(pieces) >= 2, "the toy tokenizer writes the emoji as 1 token"
    return pieces


@pytest.mark.parametrize("skip_special_tokens", [True, False])
def test_suffix_primed_stream_matches_whole_prompt(skip_special_tokens):
    tokenizer = _toy_tokenizer()
    for prompt, outputs in _cases(tokenizer, int(skip_special_tokens), 3000):
        suffix = prompt_suffix(tokenizer, prompt, skip_special_tokens)
        assert list(prompt[len(prompt) - len(suffix) :]) == list(suffix)
        assert _streamed(tokenizer, suffix, outputs, skip_special_tokens) == (
            _streamed(tokenizer, prompt, outputs, skip_special_tokens)
        )


def _metaspace_tokenizer(decoder):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁", prepend_scheme="first"
    )
    bytes_ = [f"<0x{i:02X}>" for i in range(256)]
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", *bytes_])
    tokenizer.train_from_iterator(["hello world the quick brown fox"] * 50, trainer)
    tokenizer.add_special_tokens([AddedToken(s, normalized=False) for s in SPECIALS])
    tokenizer.decoder = decoder
    return tokenizer


@pytest.mark.parametrize(
    "decoder",
    [
        decoders.Metaspace(replacement="▁", prepend_scheme="first"),
        decoders.Sequence(
            [
                decoders.Replace("▁", " "),
                decoders.ByteFallback(),
                decoders.Fuse(),
                decoders.Strip(" ", 1, 0),
            ]
        ),
    ],
    ids=["metaspace", "strip-first-space"],
)
def test_prompt_ending_in_special_tokens_keeps_the_first_space(decoder):
    tokenizer = _metaspace_tokenizer(decoder)
    prompt = tokenizer.encode("hello world").ids + [
        tokenizer.token_to_id(s) for s in SPECIALS[:SHORTEST_SUFFIX]
    ]
    outputs = tokenizer.encode("hello world").ids
    suffix = prompt_suffix(tokenizer, prompt, True)
    assert _streamed(tokenizer, suffix, outputs, True) == (
        _streamed(tokenizer, prompt, outputs, True)
    )


def test_suffix_is_short_and_whole():
    tokenizer = _toy_tokenizer()
    prompt = tokenizer.encode("naïve café — 東京 😀 " * 40).ids
    suffix = prompt_suffix(tokenizer, prompt, True)
    assert SHORTEST_SUFFIX <= len(suffix) <= LONGEST_SUFFIX
    assert REPLACEMENT_CHARACTER not in tokenizer.decode(suffix)


def test_prompt_ending_inside_a_character_is_kept_whole():
    tokenizer = _toy_tokenizer()
    pieces = _emoji_pieces(tokenizer)
    prompt = tokenizer.encode("plain text " * 20).ids + pieces[:-1]
    assert prompt_suffix(tokenizer, prompt, True) == prompt


def test_short_prompt_is_kept_whole():
    tokenizer = _toy_tokenizer()
    prompt = tokenizer.encode(SPECIALS[0] + "ab cd ef").ids[:SHORTEST_SUFFIX]
    assert prompt_suffix(tokenizer, prompt, True) == prompt


@pytest.mark.parametrize(
    "case, skip_special_tokens",
    [("long", True), ("long", False), ("short", True), ("no_prompt", True)],
)
def test_patch_primes_the_detokenizer_with_the_suffix(
    monkeypatch, case, skip_special_tokens
):
    from vllm_torchtpu import detok_prime_suffix

    turn_on(monkeypatch, detok_prime_suffix=True)
    cls = detokenizer.FastIncrementalDetokenizer
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(cls, "_tpu_prime_suffix", False, raising=False)
    primed = []
    stream = decoders.DecodeStream

    def recording_stream(ids=None, **kwargs):
        primed.append((None if ids is None else list(ids), kwargs))
        return stream(ids=ids, **kwargs)

    monkeypatch.setattr(decoders, "DecodeStream", recording_stream)
    detok_prime_suffix.patch_detokenizer_prime_suffix()
    patched = cls.__init__
    detok_prime_suffix.patch_detokenizer_prime_suffix()  # idempotent
    assert cls.__init__ is patched

    tokenizer = _toy_tokenizer()
    prompt = {
        # Ends in SHORTEST_SUFFIX special tokens: they decode to text only
        # with skip_special_tokens=False, so the two modes prime with
        # different suffixes and the patch must pass the request's mode.
        "long": tokenizer.encode("plain text " * 50).ids
        + [tokenizer.token_to_id(s) for s in SPECIALS[:SHORTEST_SUFFIX]],
        # Every suffix is the whole prompt: primed with it unchanged.
        "short": tokenizer.encode(SPECIALS[0] + "ab cd ef").ids[:SHORTEST_SUFFIX],
        "no_prompt": None,
    }[case]
    given = None if prompt is None else list(prompt)
    request = SimpleNamespace(
        request_id="r",
        sampling_params=SamplingParams(skip_special_tokens=skip_special_tokens),
        prompt_token_ids=prompt,
        prompt_embeds=None,
    )
    cls(SimpleNamespace(_tokenizer=tokenizer), request)
    ids, kwargs = primed[-1]
    assert kwargs["skip_special_tokens"] is skip_special_tokens
    # The caller's request keeps its prompt.
    assert request.prompt_token_ids is prompt and prompt == given
    if case == "long":
        assert SHORTEST_SUFFIX <= len(ids) < len(prompt)
        assert ids == prompt[-len(ids) :]
        assert ids == list(prompt_suffix(tokenizer, prompt, skip_special_tokens))
        # Skipped special tokens decode to nothing, so the suffix widens
        # past them to the plain text; kept, they are the suffix.
        assert (len(ids) > SHORTEST_SUFFIX) is skip_special_tokens
    else:
        assert ids == given


def test_model_less_activation_does_not_consume_the_patch(monkeypatch):
    """`TpuPlatform.check_and_update_config` runs `model_features.configure`
    and then the `platform_activation` patches. A model-less config (a bare
    `VllmConfig()`) configures nothing, so the patch must stay eligible for
    the real config that follows and turns the feature on."""
    from vllm_torchtpu import model_features, patch_registry

    target = "vllm_torchtpu.detok_prime_suffix:patch_detokenizer_prime_suffix"
    monkeypatch.setattr(
        patch_registry,
        "PATCHES",
        tuple(p for p in patch_registry.PATCHES if p.target == target),
    )
    assert len(patch_registry.PATCHES) == 1
    monkeypatch.setattr(patch_registry, "_applied", set())
    cls = detokenizer.FastIncrementalDetokenizer
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(cls, "_tpu_prime_suffix", False, raising=False)
    before = cls.__init__

    model_features.configure(SimpleNamespace(model_config=None))
    patch_registry.apply("platform_activation")
    assert target not in patch_registry._applied
    assert cls.__init__ is before

    turn_on(monkeypatch, detok_prime_suffix=True)
    patch_registry.apply("platform_activation")
    assert target in patch_registry._applied
    assert cls.__init__ is not before


def test_patch_is_off_by_default(monkeypatch):
    from vllm_torchtpu import detok_prime_suffix, model_features

    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    cls = detokenizer.FastIncrementalDetokenizer
    before = cls.__init__
    detok_prime_suffix.patch_detokenizer_prime_suffix()
    assert cls.__init__ is before


def test_patch_is_skipped_when_vllm_primes_with_a_tail(monkeypatch):
    """vLLM v0.35.0 primes the stream with a prompt tail
    (`get_decode_stream_seed`), so the patch leaves its detokenizer alone."""
    from vllm import version as vllm_version

    from vllm_torchtpu import detok_prime_suffix

    turn_on(monkeypatch, detok_prime_suffix=True)
    cls = detokenizer.FastIncrementalDetokenizer
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(cls, "_tpu_prime_suffix", False, raising=False)
    before = cls.__init__
    monkeypatch.setattr(vllm_version, "__version_tuple__", (0, 35, 0))
    assert detok_prime_suffix.patch_detokenizer_prime_suffix() is None
    assert cls.__init__ is before
    monkeypatch.setattr(vllm_version, "__version_tuple__", (0, 34, 0))
    detok_prime_suffix.patch_detokenizer_prime_suffix()
    assert cls.__init__ is not before


def test_field_stays_out_of_the_compile_cache_key(monkeypatch):
    """Only the API server reads it, so it is graph-neutral (#4473)."""
    from vllm_torchtpu import model_features

    turn_on(monkeypatch, detok_prime_suffix=True)
    assert model_features.non_default() == {"detok_prime_suffix": True}
    assert model_features.compile_key_features() == {}
