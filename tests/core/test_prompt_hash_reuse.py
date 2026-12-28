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
"""TPU_REUSE_PROMPT_BLOCK_HASHES: a request's block hashes are the ones vLLM's
own hasher gives its prompt, whether or not they came from a recent prompt."""

import inspect
import random
from types import SimpleNamespace

import numpy as np
import pytest
from vllm import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    generate_block_hash_extra_keys,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request

from vllm_torchtpu import envs
from vllm_torchtpu.core import prompt_hash_reuse as phr

BLOCK = 16


@pytest.fixture
def restore_engine_core():
    orig = EngineCore.__dict__["preprocess_add_request"]
    yield
    EngineCore.preprocess_add_request = orig
    if "_tpu_prompt_hash_reuse" in EngineCore.__dict__:
        delattr(EngineCore, "_tpu_prompt_hash_reuse")


def _wire_request(ids, salt=None, wire=True):
    return SimpleNamespace(
        request_id="r",
        client_index=0,
        prompt_token_ids=list(ids),
        prompt_embeds=None,
        prompt_is_token_ids=None,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=salt,
        priority=0,
        trace_headers=None,
        resumable=False,
        session_id=None,
        kv_hints=None,
        reasoning_ended=None,
        reasoning_parser_kwargs=None,
        abort_immediately=False,
        tpu_prompt_ids_np=np.asarray(ids, dtype=np.int32) if wire else None,
    )


def _engine(hasher):
    return SimpleNamespace(
        request_block_hasher=hasher, scheduler=SimpleNamespace(hash_block_size=BLOCK)
    )


def _install(monkeypatch, max_prompts):
    monkeypatch.setattr(
        envs, "TPU_REUSE_PROMPT_BLOCK_HASHES", max_prompts, raising=False
    )
    monkeypatch.setattr(envs, "TPU_COMPACT_PROMPT_WIRE", True, raising=False)
    monkeypatch.setattr(
        EngineCore,
        "preprocess_add_request",
        lambda self, r: (
            Request.from_engine_core_request(r, self.request_block_hasher),
            0,
        ),
    )
    phr.install_prompt_hash_reuse()


def _hasher():
    fn = get_hash_fn_by_name("sha256")
    init_none_hash(fn)
    return get_request_block_hasher(BLOCK, fn)


class _CountingHasher:
    def __init__(self, hasher):
        self.hasher, self.blocks = hasher, 0

    def __call__(self, request):
        out = self.hasher(request)
        self.blocks += len(out)
        return out


def test_off_patches_nothing(monkeypatch, restore_engine_core):
    monkeypatch.setattr(envs, "TPU_REUSE_PROMPT_BLOCK_HASHES", 0, raising=False)
    orig = EngineCore.preprocess_add_request
    phr.install_prompt_hash_reuse()
    assert EngineCore.preprocess_add_request is orig


def test_inert_without_the_wire(monkeypatch, restore_engine_core):
    monkeypatch.setattr(envs, "TPU_REUSE_PROMPT_BLOCK_HASHES", 8, raising=False)
    monkeypatch.setattr(envs, "TPU_COMPACT_PROMPT_WIRE", False, raising=False)
    orig = EngineCore.preprocess_add_request
    phr.install_prompt_hash_reuse()
    assert EngineCore.preprocess_add_request is orig


def test_extra_keys_are_only_the_salt():
    """`_reusable` assumes vLLM's block-hash extra keys of a request without
    multimodal inputs, LoRA or prompt embeddings are the cache salt on the
    first block and nothing else. A vLLM that adds a key fails here."""
    req = Request.from_engine_core_request(
        _wire_request(list(range(4 * BLOCK)), salt="s"), None
    )
    assert phr._reusable(_wire_request([], salt="s"))
    assert generate_block_hash_extra_keys(req, 0, BLOCK, 0)[0] == (("cache_salt", "s"),)
    assert generate_block_hash_extra_keys(req, BLOCK, 2 * BLOCK, 0)[0] is None
    assert list(inspect.signature(generate_block_hash_extra_keys).parameters) == [
        "request",
        "start_token_idx",
        "end_token_idx",
        "start_mm_idx",
    ]
    assert {
        n for n in vars(kv_cache_utils) if n.startswith("_gen_") and n.endswith("_keys")
    } == {
        "_gen_mm_extra_hash_keys",
        "_gen_lora_extra_hash_keys",
        "_gen_prompt_embeds_extra_hash_keys",
    }


def test_hashes_match_vllm_across_turns(monkeypatch, restore_engine_core):
    """Conversations that grow, branch, change salt, or arrive as lists: every
    request's hashes (prompt and output blocks) are vLLM's, and growing turns
    hash only their new blocks."""
    _install(monkeypatch, max_prompts=64)
    hasher = _hasher()
    counting = _CountingHasher(hasher)
    engine = _engine(counting)
    rng = random.Random(0)
    convs = [
        [rng.randrange(50) for _ in range(rng.randrange(1, 100))] for _ in range(6)
    ]
    hashed_new = hashed_all = 0
    for step in range(400):
        i = rng.randrange(len(convs))
        if rng.random() < 0.05:
            convs.append(convs[i][: rng.randrange(len(convs[i]) + 1)])
            i = len(convs) - 1
        convs[i] = convs[i] + [rng.randrange(50) for _ in range(rng.randrange(1, 40))]
        ids = convs[i]
        salt = "s" if step % 7 == 0 else None
        before = counting.blocks
        req, _ = EngineCore.preprocess_add_request(
            engine, _wire_request(ids, salt, wire=step % 11 != 0)
        )
        hashed_new += counting.blocks - before
        want = Request.from_engine_core_request(_wire_request(ids, salt), hasher)
        assert req.block_hashes == want.block_hashes
        hashed_all += len(want.block_hashes)
        out = [rng.randrange(50) for _ in range(2 * BLOCK + 3)]
        req.append_output_token_ids(out)
        want.append_output_token_ids(out)
        assert req.block_hashes == want.block_hashes
    assert hashed_new < hashed_all / 2
    assert engine.request_block_hasher is counting


def test_salt_and_first_block_must_match(monkeypatch, restore_engine_core):
    _install(monkeypatch, max_prompts=4)
    counting = _CountingHasher(_hasher())
    engine = _engine(counting)
    ids = list(range(10 * BLOCK))
    EngineCore.preprocess_add_request(engine, _wire_request(ids))
    for request in (_wire_request(ids, salt="other"), _wire_request([99] + ids[1:])):
        before = counting.blocks
        EngineCore.preprocess_add_request(engine, request)
        assert counting.blocks - before == 10
    before = counting.blocks
    EngineCore.preprocess_add_request(engine, _wire_request(ids + [1] * BLOCK))
    assert counting.blocks - before == 1


def test_wrong_block_size_is_refused(monkeypatch, restore_engine_core):
    _install(monkeypatch, max_prompts=4)
    engine = _engine(_hasher())
    engine.scheduler.hash_block_size = 2 * BLOCK
    with pytest.raises(RuntimeError, match="block hashes"):
        EngineCore.preprocess_add_request(engine, _wire_request(list(range(4 * BLOCK))))


def test_shared_prefix_length():
    a = np.arange(10_000, dtype=np.int32)
    for n in (0, 1, 4095, 4096, 4097, 9_999):
        b = a.copy()
        b[n] = -1
        assert phr.shared_prefix_length(a, b) == n
    assert phr.shared_prefix_length(a, a[:5000]) == 5000
