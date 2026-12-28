# SPDX-License-Identifier: Apache-2.0
"""The engine core rebuilds every prompt sent as the ids past a held prompt."""

import random
from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_torchtpu import delta_prompt_ids as dpi
from vllm_torchtpu.core import block_hash_bytes, packed_prompt
from vllm_torchtpu.segment_tokenize import SegmentTokenizer

pytestmark = pytest.mark.cpu_test

WORDS = [f"w{i}" for i in range(400)]
TURN_TOKENS = ["<|User|>", "<|Assistant|>", "<|end|>"]


def _backend() -> Tokenizer:
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([AddedToken(t, normalized=False) for t in TURN_TOKENS])
    return tok


def _request(rid: str, ids: list[int], **kw) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=rid,
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=kw.pop("sampling_params", SamplingParams(max_tokens=8)),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        **kw,
    )


class Traffic:
    """Interleaved multi-turn conversations, tokenized with prefix reuse, sent
    through ``SentPrompts`` to engines that decode with the delta type."""

    def __init__(self, engines: int, max_prompts: int, seed: int = 0):
        self.backend = _backend()
        self.seg = SegmentTokenizer(self.backend, 1 << 20, max_prompts=16)
        self.sent = dpi.SentPrompts(max_prompts)
        self.engines = [bytes([e]) for e in range(engines)]
        self.held = {e: dpi.HeldPrompts() for e in self.engines}
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder(dpi._delta_request_type())
        self.rng = random.Random(seed)
        self.extended = 0
        self.count = 0

    def text(self, n: int) -> str:
        return " ".join(self.rng.choice(WORDS) for _ in range(n))

    def send(self, text: str, engine: bytes, **kw) -> tuple[list[int], list[int]]:
        ids, kept, prefix = self.seg.encode_prompt(text)
        ids = list(ids)  # BaseRenderer._build_tokens_prompt copies
        dpi.PROMPT_SOURCES.add(
            ids,
            kept,
            prefix.prompt if prefix else None,
            prefix.ids if prefix else 0,
        )
        out = self.sent.outgoing(_request(f"r{self.count}", ids, **kw), engine)
        self.count += 1
        self.extended += out.prompt_token_ids is not ids and len(
            out.prompt_token_ids
        ) < len(ids)
        got = self.decoder.decode(self.encoder.encode(out))
        self.held[engine].rebuild(got)
        self.last = got
        return got.prompt_token_ids, ids


def _conversations(t: Traffic, convs: int, turns: int, sticky: float):
    system = "<|User|>" + t.text(200)
    history = {c: system for c in range(convs)}
    home = {c: t.rng.choice(t.engines) for c in range(convs)}
    for _ in range(turns * convs):
        c = t.rng.randrange(convs)
        prompt = history[c] + " " + t.text(t.rng.randrange(1, 60)) + "<|Assistant|>"
        engine = home[c] if t.rng.random() < sticky else t.rng.choice(t.engines)
        yield c, prompt, engine
        history[c] = prompt + t.text(t.rng.randrange(1, 40)) + "<|end|><|User|>"


@pytest.mark.parametrize("engines,max_prompts,sticky", [(1, 32, 1.0), (4, 32, 0.9)])
def test_every_prompt_rebuilt_exactly(engines, max_prompts, sticky):
    t = Traffic(engines, max_prompts)
    for _, prompt, engine in _conversations(t, convs=12, turns=8, sticky=sticky):
        rebuilt, ids = t.send(prompt, engine)
        assert rebuilt == ids == t.backend.encode(prompt).ids
    assert t.extended > t.count // 2  # the check exercises the delta path
    for held in t.held.values():
        assert sum(len(h) for h in held._held.values()) <= max_prompts + t.count // 4
        # Untracked by the cyclic collector (see HeldPrompts).
        assert all(type(p) is tuple for h in held._held.values() for p in h.values())


def test_extending_request_reuses_the_held_prompts_blocks(monkeypatch):
    """The engine core builds each Request from the held prompt's packed ids
    and block hashes, and gets what it would from the whole prompt."""
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils

    monkeypatch.setattr(packed_prompt, "_keeping", True)
    kv_cache_utils.init_none_hash(sha256)
    hasher = block_hash_bytes.get_request_block_hasher(16, sha256)
    seeded = []
    seed = block_hash_bytes.seed_prefix
    monkeypatch.setattr(
        block_hash_bytes,
        "seed_prefix",
        lambda rid, *a: (seeded.append(rid), seed(rid, *a)),
    )
    t = Traffic(2, 32)
    for _, prompt, engine in _conversations(t, convs=6, turns=6, sticky=0.9):
        rebuilt, ids = t.send(prompt, engine)
        got = t.last
        built = Request.from_engine_core_request(got, hasher)
        t.held[engine].remember(got, built)
        whole = Request(
            got.request_id + "-whole",
            ids,
            got.sampling_params,
            None,
            block_hasher=hasher,
        )
        assert built.prompt_token_ids == ids
        assert built.block_hashes == whole.block_hashes
        assert list(getattr(built, packed_prompt.PACKED_PROMPT)) == ids
    assert len(seeded) > t.count // 2 and not block_hash_bytes._seeds


def test_routing_hashes_reuse_the_prompt_a_turn_extends(monkeypatch):
    from vllm_torchtpu.core import dp_prefix_affinity as affinity

    chunk = 8
    t = Traffic(1, 32)
    reused = 0
    for _, prompt, _ in _conversations(t, convs=6, turns=6, sticky=1.0):
        ids, kept, prefix = t.seg.encode_prompt(prompt)
        ids = list(ids)
        dpi.PROMPT_SOURCES.add(
            ids, kept, prefix.prompt if prefix else None, prefix.ids if prefix else 0
        )
        known = prefix.prompt.boundary_hashes if prefix else None
        reused += known is not None and prefix.ids >= chunk
        hashes = affinity.prompt_boundary_hashes(ids, chunk)
        assert hashes == affinity.boundary_hashes(ids, chunk)
        assert kept.boundary_hashes == (chunk, tuple(hashes))
        assert dpi.PROMPT_SOURCES.take(ids) is not None  # left for the send
    assert reused > 20


def test_unlinked_request_sent_as_is_and_decodes():
    t = Traffic(1, 32)
    req = _request("a", [1, 2, 3])
    assert t.sent.outgoing(req, t.engines[0]) is req
    got = t.decoder.decode(t.encoder.encode(req))
    assert got.prompt_token_ids == [1, 2, 3] and got.held_as is None
    t.held[t.engines[0]].rebuild(got)
    assert got.prompt_token_ids == [1, 2, 3]


def test_store_out_of_step_fails_the_request():
    t = Traffic(1, 32)
    engine = t.engines[0]
    first = "<|User|>" + t.text(100) + "<|Assistant|>"
    t.send(first, engine)
    held = t.held[engine]._held[0]
    number = next(iter(held))
    held[number] = held[number][:-1] + (held[number][-1] + 1,)
    with pytest.raises(ValueError, match="holds with other ids"):
        t.send(first + t.text(5) + "<|end|><|User|>" + t.text(5), engine)
    held.clear()
    with pytest.raises(ValueError, match="does not hold"):
        t.send(first + t.text(9) + "<|end|><|User|>" + t.text(9), engine)


def test_resumable_and_kv_transfer_requests_sent_whole():
    t = Traffic(1, 32)
    engine = t.engines[0]
    first = "<|User|>" + t.text(100) + "<|Assistant|>"
    t.send(first, engine)
    kv = SamplingParams(max_tokens=8, extra_args={"kv_transfer_params": {}})
    for kw in ({"resumable": True}, {"sampling_params": kv}):
        before = t.extended
        rebuilt, ids = t.send(first + t.text(7) + "<|end|><|User|>", engine, **kw)
        assert rebuilt == ids and t.extended == before


def test_install_wires_client_and_engine_core(monkeypatch):
    from vllm.v1.engine import core, core_client

    monkeypatch.setenv("VLLM_TPU_DELTA_PROMPT_IDS", "1")
    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS", "16")
    seen = []
    monkeypatch.setattr(
        core.EngineCore,
        "preprocess_add_request",
        lambda self, r: (
            seen.append(r) or Request.from_engine_core_request(r, None),
            0,
        ),
    )
    monkeypatch.setattr(core, "EngineCoreRequest", core.EngineCoreRequest)
    monkeypatch.setattr(
        core_client.AsyncMPClient, "_send_input", core_client.AsyncMPClient._send_input
    )
    dpi.install()
    frames = []
    client = SimpleNamespace(
        core_engine=b"\x00",
        encoder=MsgpackEncoder(),
        _send_input_message=lambda message, engine: frames.append(message),
    )
    decoder = MsgpackDecoder(core.EngineCoreRequest)  # as the input thread builds it
    t = Traffic(1, 32)
    texts = ["<|User|>" + t.text(300) + "<|Assistant|>"]
    texts.append(texts[0] + t.text(20) + "<|end|><|User|>" + t.text(20))
    for i, text in enumerate(texts):
        ids, kept, prefix = t.seg.encode_prompt(text)
        ids = list(ids)
        dpi.PROMPT_SOURCES.add(
            ids,
            kept,
            prefix.prompt if prefix else None,
            prefix.ids if prefix else 0,
        )
        core_client.AsyncMPClient._send_input(
            client, EngineCoreRequestType.ADD, _request(f"i{i}", ids)
        )
        type_frame, *data = frames[-1]
        assert type_frame == EngineCoreRequestType.ADD.value
        core.EngineCore.preprocess_add_request(None, decoder.decode(data))
        assert seen[-1].prompt_token_ids == ids
    assert seen[-1].extends == seen[0].held_as  # the second turn crossed as a delta


def test_renderer_records_the_list_it_returns(monkeypatch):
    """The patched renderer hands the client the list it returns, so a later
    turn crosses as a delta and the engine core rebuilds the same ids."""
    transformers = pytest.importorskip("transformers")
    from vllm.renderers import base as renderer_base
    from vllm.renderers.params import TokenizeParams

    from vllm_torchtpu import segment_tokenize as st

    cls = renderer_base.BaseRenderer
    monkeypatch.setattr(cls, "_tokenize_prompt", cls._tokenize_prompt)
    monkeypatch.setattr(cls, "_tpu_segment_tokenize", False, raising=False)
    monkeypatch.setattr(st, "_INSTANCES", {})
    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE", "1")
    monkeypatch.setenv("VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS", "16")
    monkeypatch.setenv("VLLM_TPU_DELTA_PROMPT_IDS", "1")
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
    params = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
    t = Traffic(1, 32)
    first = "<|User|>" + t.text(100) + "<|Assistant|>"
    for i, text in enumerate([first, first + t.text(9) + "<|end|><|User|>"]):
        ids = renderer._tokenize_prompt({"prompt": text}, params)["prompt_token_ids"]
        out = t.sent.outgoing(_request(f"p{i}", ids), t.engines[0])
        got = t.decoder.decode(t.encoder.encode(out))
        t.held[t.engines[0]].rebuild(got)
        assert got.prompt_token_ids == ids == t.backend.encode(text).ids
    assert got.extends is not None and len(out.prompt_token_ids) < len(ids)
