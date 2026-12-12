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
"""Exactness of segment tokenization (vllm_torchtpu/segment_tokenize.py).

The piecewise path must return the same ids as the backend's own
``encode(text, add_special_tokens=False)`` for every input, cold or cached.
"""

import gc
import random
from types import SimpleNamespace

import pytest
import tokenizers
import transformers
from model_features_test_utils import turn_on
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from vllm.renderers import base as renderer_base
from vllm.renderers.params import TokenizeParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash

from vllm_torchtpu import model_features
from vllm_torchtpu import segment_tokenize as st
from vllm_torchtpu.segment_tokenize import SegmentTokenizer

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


def _toy_tokenizer(extra_added=()):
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
    for t in extra_added:
        tok.add_tokens([t])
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


def test_toy_tokenizer_matches_full_encode():
    tok = _toy_tokenizer()
    assert SegmentTokenizer.eligible(tok) is None
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000)
    rng = random.Random(0)
    for i in range(3000):
        text = _random_text(rng, rng.randrange(1, 40))
        want = tok.encode(text, add_special_tokens=False).ids
        assert seg.encode(text) == want, repr(text)
        # Second pass is served (partly) from the cache and must not change.
        assert seg.encode(text) == want, repr(text)
    assert seg.hits > 0 and seg.misses > 0


def test_edge_inputs():
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000)
    for text in [
        "",
        "<|user|>",
        "<|user|><|user|>",
        "<a>b<a>",
        "b<a>b",
        "<a>bb<a",
        " <|user|> ",
        "\n<|assistant|>\n",
        "x" * 5000 + "<sop>" + "y" * 5000,
    ]:
        assert seg.encode(text) == tok.encode(text, add_special_tokens=False).ids, repr(
            text
        )


def test_cache_is_bounded():
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=500)
    rng = random.Random(1)
    for _ in range(200):
        text = "<|user|>" + _random_text(rng, 20)
        assert seg.encode(text) == tok.encode(text, add_special_tokens=False).ids
        assert seg._cached_tokens <= 500


def test_shared_backend_truncation_does_not_leak():
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000)
    tok.enable_truncation(max_length=3)  # what transformers does per call
    text = CORPUS * 3
    tok.no_truncation()
    want = tok.encode(text, add_special_tokens=False).ids
    tok.enable_truncation(max_length=3)
    assert seg.encode(text) == want


@pytest.mark.parametrize("flag", ["lstrip", "rstrip", "single_word", "normalized"])
def test_ineligible_added_tokens(flag):
    tok = _toy_tokenizer(extra_added=[AddedToken("<x>", **{flag: True})])
    assert SegmentTokenizer.eligible(tok) is not None


def test_encode_special_tokens_ineligible():
    tok = _toy_tokenizer()
    tok.encode_special_tokens = True
    assert SegmentTokenizer.eligible(tok) is not None


def test_no_added_tokens_ineligible():
    # Nothing to split at: the tokenizer keeps the full path.
    tok = Tokenizer(models.BPE())
    assert tok.get_added_tokens_decoder() == {}
    assert SegmentTokenizer.eligible(tok) == "no added tokens"


GLM = "zai-org/GLM-5.2-FP8"


def _glm_tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(GLM)
    except Exception as e:  # no network / no cache
        pytest.skip(f"{GLM} tokenizer unavailable: {e}")


def _conversation(rng, n_msgs, words):
    vocab = CORPUS.split() + ["<|user|>", "</tool_call>", "{", "}", "\n\n", "```", "😀"]
    msgs = [
        {"role": "system", "content": " ".join(rng.choice(vocab) for _ in range(words))}
    ]
    for i in range(n_msgs):
        body = " ".join(rng.choice(vocab) for _ in range(rng.randrange(1, words)))
        role = ["user", "assistant", "tool"][i % 3]
        m = {"role": role, "content": body}
        if role == "assistant":
            m["tool_calls"] = [
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": {"command": body[:40]}},
                }
            ]
        if role == "tool":
            m["tool_call_id"] = f"c{i - 1}"
        msgs.append(m)
    msgs.append({"role": "user", "content": "go on"})
    return msgs


def test_glm_chat_prompts_match_full_encode():
    hf = _glm_tokenizer()
    backend = hf.backend_tokenizer
    assert SegmentTokenizer.eligible(backend) is None
    seg = SegmentTokenizer(backend, max_cached_tokens=1 << 22)
    rng = random.Random(2)
    for _ in range(40):
        msgs = _conversation(rng, rng.randrange(1, 30), 300)
        # Continue the conversation turn by turn, as an agent does.
        for turn in range(3):
            prompt = hf.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            want = hf(prompt, add_special_tokens=False)["input_ids"]
            assert seg.encode(prompt) == want
            msgs = msgs[:-1] + _conversation(rng, 3, 200)[1:]
    assert seg.hits > 0


def test_glm_same_block_hashes():
    """Same ids give the same vLLM prefix-cache block hashes (and so hits)."""
    hf = _glm_tokenizer()
    seg = SegmentTokenizer(hf.backend_tokenizer, max_cached_tokens=1 << 22)
    rng = random.Random(3)
    msgs = _conversation(rng, 60, 400)
    prompt = hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    a = hf(prompt, add_special_tokens=False)["input_ids"]
    b = seg.encode(prompt)
    fn = get_hash_fn_by_name("sha256")
    init_none_hash(fn)

    def hashes(ids, bs=256):
        out, prev = [], None
        for s in range(0, len(ids) - bs + 1, bs):
            prev = hash_block_tokens(fn, prev, ids[s : s + bs])
            out.append(prev)
        return out

    assert len(a) >= 256 and hashes(a) == hashes(b)


class _Renderer(renderer_base.BaseRenderer):
    """The real renderer code path, without a VllmConfig."""

    def __init__(self, tokenizer, offsets=False):
        self.tokenizer = tokenizer
        self._offsets = offsets

    def _can_produce_offsets(self):
        return self._offsets  # HfRenderer: True

    def render_messages(self, messages, params):
        raise NotImplementedError


def test_renderer_patch_routes_and_falls_back(monkeypatch):
    hf = transformers.PreTrainedTokenizerFast(tokenizer_object=_toy_tokenizer())
    cls = renderer_base.BaseRenderer
    real = cls.__dict__["_tokenize_prompt"]
    calls = []

    def orig(self, prompt, params):
        calls.append(params)
        return real(self, prompt, params)

    monkeypatch.setattr(cls, "_tokenize_prompt", orig)
    monkeypatch.setattr(cls, "_tpu_segment_tokenize", False, raising=False)
    turn_on(monkeypatch, segment_tokenize=True)
    monkeypatch.setattr(st, "_INSTANCES", {})
    st.patch_renderer_segment_tokenize()
    assert cls._tpu_segment_tokenize

    text = "[gMASK]<sop><|user|>To be, or not<|assistant|><think>the question"
    want = hf(text, add_special_tokens=False)["input_ids"]

    def tokenize(renderer=None, **params):
        params.setdefault("add_special_tokens", False)
        prompt = {"prompt": text}
        out = (renderer or _Renderer(hf))._tokenize_prompt(
            prompt, TokenizeParams(max_total_tokens=None, **params)
        )
        return out["prompt_token_ids"]

    # Eligible: served from the segment path, same ids.
    assert tokenize() == want and calls == []
    assert len(st._INSTANCES) == 1
    # add_special_tokens, an over-long prompt (tokenizer truncation) and a
    # request for offsets take the original path.
    assert tokenize(add_special_tokens=True) == hf(text)["input_ids"]
    assert tokenize(truncate_prompt_tokens=2) == want[:2]
    offsets = _Renderer(hf, offsets=True)
    assert tokenize(offsets, return_token_offsets=True) == want
    assert len(calls) == 3
    assert tokenize(offsets) == want and len(calls) == 3


def test_segment_tokenizer_goes_with_its_tokenizer(monkeypatch):
    monkeypatch.setattr(st, "_INSTANCES", {})
    hf = transformers.PreTrainedTokenizerFast(tokenizer_object=_toy_tokenizer())
    seg = st.get_segment_tokenizer(hf, 1 << 20)
    assert seg is not None and st.get_segment_tokenizer(hf, 1 << 20) is seg
    del hf
    gc.collect()
    assert st._INSTANCES == {}


def test_renderer_patch_off_by_default(monkeypatch):
    cls = renderer_base.BaseRenderer
    saved = cls.__dict__["_tokenize_prompt"]
    monkeypatch.setattr(model_features, "_current", model_features.SharedFeatures())
    # False: the patch registry tries again at the next lifecycle boundary.
    assert st.patch_renderer_segment_tokenize() is False
    assert cls.__dict__["_tokenize_prompt"] is saved
    assert not getattr(cls, "_tpu_segment_tokenize", False)


def test_registry_patches_renderer_after_a_bare_config(monkeypatch):
    """A bare config activated first (no model, so `configure` ignores it)
    must not stop a later config that turns the feature on."""
    from vllm_torchtpu import patch_registry

    cls = renderer_base.BaseRenderer
    target = "vllm_torchtpu.segment_tokenize:patch_renderer_segment_tokenize"
    assert any(patch.target == target for patch in patch_registry.PATCHES)
    monkeypatch.setattr(
        patch_registry,
        "PATCHES",
        tuple(p for p in patch_registry.PATCHES if p.target == target),
    )
    monkeypatch.setattr(patch_registry, "_applied", set())
    monkeypatch.setattr(cls, "_tokenize_prompt", cls.__dict__["_tokenize_prompt"])
    monkeypatch.setattr(cls, "_tpu_segment_tokenize", False, raising=False)

    # What a bare VllmConfig() looks like to configure: no model config.
    model_features.configure(SimpleNamespace(model_config=None))
    patch_registry.apply("platform_activation")
    assert not cls._tpu_segment_tokenize
    assert target not in patch_registry._applied

    turn_on(monkeypatch, segment_tokenize=True)
    patch_registry.apply("worker_init")
    assert cls._tpu_segment_tokenize
    assert target in patch_registry._applied


def _added_token_free_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator([CORPUS] * 10, trainer=trainer)
    return transformers.PreTrainedTokenizerFast(tokenizer_object=tok)


def _split_special_tokens_tokenizer():
    hf = transformers.PreTrainedTokenizerFast(tokenizer_object=_toy_tokenizer())
    hf.split_special_tokens = True
    return hf


class _NoBackendTokenizer:
    """A tokenizer without an HF ``tokenizers`` backend (no encode_batch)."""

    def __call__(self, text, **kwargs):
        return {"input_ids": [len(text)]}


@pytest.mark.parametrize(
    "make_tokenizer, reason",
    [
        (_NoBackendTokenizer, "no HF tokenizers backend"),
        (_split_special_tokens_tokenizer, "split_special_tokens is set"),
        (
            lambda: transformers.PreTrainedTokenizerFast(
                tokenizer_object=_toy_tokenizer(
                    extra_added=[AddedToken("<x>", lstrip=True)]
                )
            ),
            "is not a hard split point",
        ),
        (_added_token_free_tokenizer, "no added tokens"),
    ],
)
def test_renderer_patch_falls_back_for_ineligible_tokenizers(
    monkeypatch, caplog, make_tokenizer, reason
):
    """An ineligible tokenizer gets no SegmentTokenizer (None is cached) and
    every request takes vLLM's original path."""
    cls = renderer_base.BaseRenderer
    calls = []
    sentinel = {"prompt_token_ids": [7, 8, 9]}

    def orig(self, prompt, params):
        calls.append(prompt["prompt"])
        return sentinel

    monkeypatch.setattr(cls, "_tokenize_prompt", orig)
    monkeypatch.setattr(cls, "_tpu_segment_tokenize", False, raising=False)
    turn_on(monkeypatch, segment_tokenize=True)
    monkeypatch.setattr(st, "_INSTANCES", {})
    st.patch_renderer_segment_tokenize()

    tokenizer = make_tokenizer()
    renderer = _Renderer(tokenizer)
    params = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
    with caplog.at_level("WARNING"):
        for text in ("<|user|>To be<|assistant|>", "or not to be"):
            assert renderer._tokenize_prompt({"prompt": text}, params) is sentinel
    assert calls == ["<|user|>To be<|assistant|>", "or not to be"]
    # Decided once per tokenizer: None is cached, not recomputed per request.
    assert list(st._INSTANCES.values()) == [(st._INSTANCES[id(tokenizer)][0], None)]
    assert st._INSTANCES[id(tokenizer)][0]() is tokenizer
    assert sum(reason in r.getMessage() for r in caplog.records) == 1
