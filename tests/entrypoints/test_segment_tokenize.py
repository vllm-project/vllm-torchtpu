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
"""Exactness of VLLM_TPU_SEGMENT_TOKENIZE (vllm_torchtpu/segment_tokenize.py).

The piecewise path must return the same ids as the backend's own
``encode(text, add_special_tokens=False)`` for every input, cold or cached.
"""

import gc
import os
import random
import threading
import weakref

import pytest
import tokenizers
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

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


def test_cold_pieces_encode_in_parallel():
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000)
    both_inside = threading.Barrier(2, timeout=5)

    class Backend:
        def encode_batch_fast(self, pieces, add_special_tokens):
            both_inside.wait()
            return tok.encode_batch_fast(pieces, add_special_tokens=add_special_tokens)

    seg._backend = Backend()
    texts = ["<|user|>" + "a" * 100, "<|user|>" + "b" * 100]
    results = {}

    def encode(text):
        try:
            results[text] = seg.encode(text)
        except threading.BrokenBarrierError:
            results[text] = None

    threads = [threading.Thread(target=encode, args=(t,)) for t in texts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for text in texts:
        assert results[text] == tok.encode(text, add_special_tokens=False).ids


def test_cached_instance_keeps_its_tokenizer(monkeypatch):
    import vllm_torchtpu.segment_tokenize as st

    monkeypatch.setattr(st, "_INSTANCES", {})

    class Wrapper:
        def __init__(self, backend):
            self._tokenizer = backend

    tokenizer = Wrapper(_toy_tokenizer())
    alive = weakref.ref(tokenizer)
    st.get_segment_tokenizer(tokenizer, 10_000)
    del tokenizer
    gc.collect()
    assert alive() is not None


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


def test_cached_pieces_leave_the_cyclic_collector():
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000)
    rng = random.Random(5)
    text = _random_text(rng, 40)
    want = tok.encode(text, add_special_tokens=False).ids
    assert seg.encode(text) == want
    assert seg._cache and all(type(ids) is tuple for ids in seg._cache.values())
    gc.collect()
    assert not any(gc.is_tracked(ids) for ids in seg._cache.values())
    assert seg.encode(text) == want  # served from the cache


def test_shared_backend_truncation_does_not_leak():
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000)
    tok.enable_truncation(max_length=3)  # what transformers does per call
    text = CORPUS * 3
    tok.no_truncation()
    want = tok.encode(text, add_special_tokens=False).ids
    tok.enable_truncation(max_length=3)
    assert seg.encode(text) == want


@pytest.mark.parametrize("flag", ["lstrip", "rstrip", "single_word"])
def test_ineligible_added_tokens(flag):
    tok = _toy_tokenizer(extra_added=[AddedToken("<x>", **{flag: True})])
    assert SegmentTokenizer.eligible(tok) is not None


NORMALIZED = ["<｜User｜>", "<｜Assistant｜>", "<dsml:", "</dsml:", "｜DSML｜"]


def _normalized_atoms_text(rng, n_parts):
    atoms = NORMALIZED + ["<｜", "｜>", "<dsml", "</", "｜DS", "ML｜", ":"]
    return "".join(
        rng.choice(atoms) if rng.random() < 0.4 else _random_text(rng, 2)
        for _ in range(n_parts)
    )


def test_normalized_added_tokens_match_full_encode():
    """Normalized added tokens under a normalizer that keeps the text, as
    DeepSeek-V4.1 has."""
    tok = _toy_tokenizer(
        extra_added=[AddedToken(t, normalized=True) for t in NORMALIZED]
    )
    assert SegmentTokenizer.eligible(tok) is None
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000, max_prompts=8)
    rng = random.Random(4)
    for _ in range(3000):
        text = _normalized_atoms_text(rng, rng.randrange(1, 30))
        want = tok.encode(text, add_special_tokens=False).ids
        assert seg.encode(text) == want, repr(text)
        longer = text + _normalized_atoms_text(rng, rng.randrange(1, 10))
        assert seg.encode(longer) == tok.encode(longer, add_special_tokens=False).ids, (
            repr(longer)
        )


def test_packed_ids_match_ids_on_cold_and_reused_prompts():
    """With packing on, each prompt's int32 buffer holds its ids, whether it
    was encoded whole or extends a recent prompt."""
    tok = _toy_tokenizer(
        extra_added=[AddedToken(t, normalized=True) for t in NORMALIZED]
    )
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000, max_prompts=8, pack=True)
    plain = SegmentTokenizer(tok, max_cached_tokens=10_000, max_prompts=8)
    rng = random.Random(5)
    reused_any = False
    for _ in range(500):
        text = _normalized_atoms_text(rng, rng.randrange(1, 30))
        for t in (text, text + _normalized_atoms_text(rng, rng.randrange(1, 10))):
            prompt, reused = seg.encode_prompt(t)
            reused_any |= reused > 0
            assert prompt.ids == plain.encode(t), repr(t)
            assert prompt.packed.tolist() == prompt.ids, repr(t)
    assert reused_any
    assert plain.encode_prompt("x <|user|> y")[0].packed is None


def test_the_caller_owns_the_id_list_and_held_prompts_are_tuples():
    """The tokenizer keeps no list it hands out: a caller editing one changes no
    later prompt, and the prompts it keeps hold tuples the collector skips."""
    tok = _toy_tokenizer()
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000, max_prompts=8)
    rng = random.Random(7)
    for _ in range(200):
        text = _random_text(rng, rng.randrange(1, 30))
        first = seg.encode(text)
        first.append(-1)
        first[:1] = [-2]
        longer = text + _random_text(rng, rng.randrange(1, 10))
        assert seg.encode(longer) == tok.encode(longer, add_special_tokens=False).ids
    held = list(seg._recent._prompts.values())
    assert held and all(type(p.ids) is tuple for p in held)
    gc.collect()
    assert not any(gc.is_tracked(p.ids) for p in held)


@pytest.mark.parametrize("min_shared", [0, None], ids=["any-prefix", "default"])
def test_a_prompt_that_rewrites_a_recent_one_matches_full_encode(
    monkeypatch, min_shared
):
    """A new prompt sharing only part of a recent prompt (an edited turn) takes
    the ids up to an added token inside the shared part and stays exact."""
    import vllm_torchtpu.segment_tokenize as st

    tok = _toy_tokenizer(
        extra_added=[AddedToken(t, normalized=True) for t in NORMALIZED]
    )
    seg = SegmentTokenizer(tok, max_cached_tokens=10_000, max_prompts=8)
    rng = random.Random(6)
    if min_shared is None:
        parts, min_chars = 400, st._MIN_SHARED_CHARS
    else:
        monkeypatch.setattr(st, "_MIN_SHARED_CHARS", min_shared)
        parts, min_chars = 30, 0
    reused_any = False
    for _ in range(60 if min_shared is None else 500):
        text = _normalized_atoms_text(rng, rng.randrange(1, parts))
        seg.encode(text)
        cut = rng.randrange(len(text) + 1)
        edited = text[:cut] + _normalized_atoms_text(rng, rng.randrange(1, 10))
        ids, reused = seg.encode_reusing(edited)
        assert ids == tok.encode(edited, add_special_tokens=False).ids, repr(edited)
        reused_any |= reused > 0 and cut < len(text) and cut >= min_chars
    assert reused_any


@pytest.mark.parametrize(
    "token", ["<|user", "|>x", "sop", "q<|user", "<|assistant|><sop>"]
)
def test_normalized_token_overlapping_a_raw_one_is_ineligible(token):
    tok = _toy_tokenizer(extra_added=[AddedToken(token, normalized=True)])
    assert SegmentTokenizer.eligible(tok) is not None


def test_normalized_token_under_a_changing_normalizer_is_ineligible():
    from tokenizers import normalizers

    tok = _toy_tokenizer(extra_added=[AddedToken("<x>", normalized=True)])
    tok.normalizer = normalizers.Lowercase()
    assert SegmentTokenizer.eligible(tok) is not None
    tok.normalizer = normalizers.Sequence([])
    assert SegmentTokenizer.eligible(tok) is None


def test_encode_special_tokens_ineligible():
    tok = _toy_tokenizer()
    tok.encode_special_tokens = True
    assert SegmentTokenizer.eligible(tok) is not None


GLM = os.environ.get("SEGMENT_TOKENIZE_TEST_MODEL", "zai-org/GLM-5.2-FP8")


def _glm_tokenizer():
    transformers = pytest.importorskip("transformers")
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
    pytest.importorskip("vllm")
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash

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


def test_renderer_patch_routes_and_falls_back(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.renderers import base as renderer_base

    from vllm_torchtpu import envs
    from vllm_torchtpu import segment_tokenize as st

    hf = _glm_tokenizer()
    cls = renderer_base.BaseRenderer
    saved = cls.__dict__["_tokenize_prompt"]
    saved_validate = cls.__dict__["validate_token_ids"]
    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE", "1")
    try:
        st.patch_renderer_segment_tokenize()
        assert cls._tpu_segment_tokenize

        class P:  # minimal TokenizeParams stand-in
            def __init__(self, add_special_tokens=False, max_length=None):
                self.a, self.m = add_special_tokens, max_length

            def get_encode_kwargs(self):
                return dict(
                    truncation=self.m is not None,
                    max_length=self.m,
                    add_special_tokens=self.a,
                )

        class R:
            _tokenize_prompt = cls._tokenize_prompt

            def get_tokenizer(self):
                return hf

            def _wants_offsets(self, prompt, params):
                return False

        calls = []
        monkeypatch.setattr(st, "_INSTANCES", {})
        r = R()
        text = "[gMASK]<sop><|user|>hello world<|assistant|>"
        out = r._tokenize_prompt({"prompt": text}, P())
        assert out == {
            "prompt": text,
            "prompt_token_ids": hf(text, add_special_tokens=False)["input_ids"],
        }

        # Over-long prompts and add_special_tokens go to the original path.
        def orig(self, prompt, params):
            return calls.append(params) or {"orig": True}

        monkeypatch.setattr(st, "_INSTANCES", {})
        cls._tpu_segment_tokenize = False
        cls._tokenize_prompt = orig
        st.patch_renderer_segment_tokenize()
        R._tokenize_prompt = cls._tokenize_prompt
        assert r._tokenize_prompt({"prompt": text}, P(add_special_tokens=True)) == {
            "orig": True
        }
        assert r._tokenize_prompt({"prompt": text}, P(max_length=2)) == {"orig": True}
        assert len(calls) == 2
    finally:
        cls._tokenize_prompt = saved
        cls.validate_token_ids = saved_validate
        cls._tpu_segment_tokenize = False
        assert envs.VLLM_TPU_SEGMENT_TOKENIZE is True


def test_fast_path_builds_what_vllm_builds(monkeypatch):
    """The patched _tokenize_prompt builds its TokensPrompt inline, without the
    list copy of vLLM's _build_tokens_prompt; the two must stay equal."""
    pytest.importorskip("vllm")
    from vllm.renderers import base as renderer_base

    from vllm_torchtpu import segment_tokenize as st

    hf = _glm_tokenizer()
    cls = renderer_base.BaseRenderer
    saved = cls.__dict__["_tokenize_prompt"]
    saved_validate = cls.__dict__["validate_token_ids"]
    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE", "1")
    monkeypatch.setattr(st, "_INSTANCES", {})
    try:
        st.patch_renderer_segment_tokenize()

        class P:
            def get_encode_kwargs(self):
                return dict(truncation=False, max_length=None, add_special_tokens=False)

        class R:
            _tokenize_prompt = cls._tokenize_prompt

            def get_tokenizer(self):
                return hf

            def _wants_offsets(self, prompt, params):
                return False

        prompt = {"prompt": "[gMASK]<sop><|user|>hi there<|assistant|>", "x": 1}
        out = R()._tokenize_prompt(dict(prompt), P())
        ids = hf(prompt["prompt"], add_special_tokens=False)["input_ids"]
        assert out == cls._build_tokens_prompt(ids, dict(prompt))
    finally:
        cls._tokenize_prompt = saved
        cls.validate_token_ids = saved_validate
        cls._tpu_segment_tokenize = False


def test_validation_skips_only_the_lists_it_tokenized(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.renderers import base as renderer_base

    from vllm_torchtpu import segment_tokenize as st

    hf = _glm_tokenizer()
    cls = renderer_base.BaseRenderer
    saved = cls.__dict__["_tokenize_prompt"]
    saved_validate = cls.__dict__["validate_token_ids"]
    validated = []

    def validate(self, token_ids, *, parameter=None):
        validated.append(list(token_ids))

    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE", "1")
    monkeypatch.setattr(st, "_INSTANCES", {})
    try:
        cls.validate_token_ids = validate
        st.patch_renderer_segment_tokenize()

        class P:
            def get_encode_kwargs(self):
                return dict(truncation=False, max_length=None, add_special_tokens=False)

        class R:
            _tokenize_prompt = cls._tokenize_prompt
            validate_token_ids = cls.validate_token_ids

            def get_tokenizer(self):
                return hf

            def _wants_offsets(self, prompt, params):
                return False

            def _build_tokens_prompt(self, ids, prompt, offset_mapping=None):
                return {"prompt_token_ids": list(ids)}

        r = R()
        text = "[gMASK]<sop><|user|>hello world<|assistant|>"
        ids = r._tokenize_prompt({"prompt": text}, P())["prompt_token_ids"]
        r.validate_token_ids(ids)
        assert validated == []
        # Validated once: a second check of the same list runs vLLM's.
        r.validate_token_ids(ids)
        # A copy, or the list grown or cut, is not the tokenizer's output.
        again = r._tokenize_prompt({"prompt": text}, P())["prompt_token_ids"]
        r.validate_token_ids(list(again))
        again.append(7)
        r.validate_token_ids(again)
        assert len(validated) == 3
    finally:
        cls._tokenize_prompt = saved
        cls.validate_token_ids = saved_validate
        cls._tpu_segment_tokenize = False


def test_tokenized_ids_are_bounded(monkeypatch):
    from vllm_torchtpu.segment_tokenize import TokenizedIds

    monkeypatch.setattr(TokenizedIds, "MAX_IDS", 1000)

    lists = TokenizedIds()
    kept = [[i] for i in range(TokenizedIds.MAX_LISTS + 10)]
    for ids in kept:
        lists.add(ids)
    assert not lists.take(kept[0])
    assert lists.take(kept[-1])
    lists = TokenizedIds()
    big = [[0] * (TokenizedIds.MAX_IDS // 2) for _ in range(3)]
    for ids in big:
        lists.add(ids)
    assert lists._ids <= TokenizedIds.MAX_IDS
    assert not lists.take(big[0]) and lists.take(big[2])
