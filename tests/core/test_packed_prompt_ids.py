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
"""Prompt ids cross vLLM's msgpack hand-off as 1 packed array and arrive as
the same list, so the engine's Request gets the same tokens and block
hashes."""

import random

import pytest
import torch
import zmq
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_torchtpu.core import packed_prompt_ids as packed_ids

pytestmark = pytest.mark.cpu_test

BLOCK = 16
VOCAB = 129_280


@pytest.fixture
def codecs(monkeypatch):
    """Restores vLLM's encoder and decoder after the test installs the patch."""
    monkeypatch.setattr(MsgpackEncoder, "encode", MsgpackEncoder.encode)
    monkeypatch.setattr(MsgpackDecoder, "decode", MsgpackDecoder.decode)
    for cls in (MsgpackEncoder, MsgpackDecoder):
        monkeypatch.setattr(cls, "_tpu_packed_prompt_ids", False, raising=False)
    return monkeypatch


@pytest.fixture
def patched(codecs):
    codecs.setenv("VLLM_TPU_PACKED_PROMPT_IDS", "1")
    packed_ids.install()


def random_ids(n, seed=0):
    rng = random.Random(seed)
    return [rng.randrange(VOCAB) for _ in range(n)]


def core_request(ids, **kwargs):
    return EngineCoreRequest(
        request_id="r",
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        **kwargs,
    )


def over_zmq(frames):
    """The frames as the engine core's input thread receives them."""
    with zmq.Context() as ctx:
        push, pull = ctx.socket(zmq.PAIR), ctx.socket(zmq.PAIR)
        pull.bind("inproc://packed")
        push.connect("inproc://packed")
        push.send_multipart(frames, copy=False)
        received = pull.recv_multipart(copy=False)
        push.close()
        pull.close()
        return received


def block_hashes(ids):
    kv_cache_utils.init_none_hash(sha256)
    hasher = kv_cache_utils.get_request_block_hasher(BLOCK, sha256)
    return Request(
        "r", ids, SamplingParams(max_tokens=8), None, block_hasher=hasher
    ).block_hashes


@pytest.mark.parametrize("n", [1, BLOCK, 5 * BLOCK + 3, 20_000])
def test_round_trip_gives_the_same_ids(patched, monkeypatch, n):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    ids = random_ids(n, seed=n)
    request = core_request(list(ids))
    frames = MsgpackEncoder().encode(request)
    assert len(frames) == 3 and bytes(frames[1]) == packed_ids.FRAME_TAG
    assert len(frames[-1]) == 4 * n
    assert request.prompt_token_ids == ids
    decoded = MsgpackDecoder(EngineCoreRequest).decode(over_zmq(frames))
    assert type(decoded.prompt_token_ids) is list
    assert decoded.prompt_token_ids == ids
    assert all(type(t) is int for t in decoded.prompt_token_ids)
    # The engine's Request built from it hashes the same blocks.
    assert block_hashes(decoded.prompt_token_ids) == block_hashes(list(ids))


@pytest.mark.parametrize(
    "ids, extra",
    [
        ([], {}),
        ([1, 2, 3], {"prompt_embeds": torch.zeros(3, 4)}),
        (
            [1, 2, 3],
            {
                "prompt_embeds": torch.zeros(3, 4),
                "prompt_is_token_ids": [True, False, True],
            },
        ),
    ],
    ids=["empty", "prompt-embeds", "token-mask"],
)
def test_other_prompts_keep_the_list(patched, ids, extra):
    frames = MsgpackEncoder().encode(core_request(list(ids), **extra))
    assert packed_ids.FRAME_TAG not in [bytes(f) for f in frames]
    decoded = MsgpackDecoder(EngineCoreRequest).decode(over_zmq(frames))
    assert decoded.prompt_token_ids == ids


def test_other_messages_are_unchanged(patched):
    frames = MsgpackEncoder().encode(("abort", ["r1", "r2"]))
    assert MsgpackDecoder().decode(over_zmq(frames)) == ["abort", ["r1", "r2"]]


def test_vllm_decoder_cannot_read_the_packed_message(codecs):
    """Must-fail control: the ids are only in the trailing frames, so only the
    patched decoder recovers them."""
    stock_decode = MsgpackDecoder.decode
    codecs.setenv("VLLM_TPU_PACKED_PROMPT_IDS", "1")
    packed_ids.install()
    frames = MsgpackEncoder().encode(core_request(random_ids(40)))
    stock = stock_decode(MsgpackDecoder(EngineCoreRequest), over_zmq(frames))
    assert stock.prompt_token_ids is None


@pytest.mark.parametrize("value", [None, "0"])
def test_install_off_keeps_vllm_encoder(codecs, value):
    if value is None:
        codecs.delenv("VLLM_TPU_PACKED_PROMPT_IDS", raising=False)
    else:
        codecs.setenv("VLLM_TPU_PACKED_PROMPT_IDS", value)
    encode = MsgpackEncoder.encode
    packed_ids.install()
    assert MsgpackEncoder.encode is encode
    frames = MsgpackEncoder().encode(core_request([1, 2, 3]))
    assert len(frames) == 1
    decoded = MsgpackDecoder(EngineCoreRequest).decode(over_zmq(frames))
    assert decoded.prompt_token_ids == [1, 2, 3]


def test_engine_core_with_the_switch_off_reads_packed_ids(codecs):
    """The switch selects the encoding only: an engine core started without it
    still reads an API server's packed ids."""
    stock_encode, stock_decode = MsgpackEncoder.encode, MsgpackDecoder.decode
    codecs.setenv("VLLM_TPU_PACKED_PROMPT_IDS", "1")
    packed_ids.install()
    ids = random_ids(40)
    frames = MsgpackEncoder().encode(core_request(list(ids)))
    assert bytes(frames[1]) == packed_ids.FRAME_TAG
    # The engine core's process: vLLM's codecs, then install() with it off.
    MsgpackEncoder.encode, MsgpackDecoder.decode = stock_encode, stock_decode
    for cls in (MsgpackEncoder, MsgpackDecoder):
        cls._tpu_packed_prompt_ids = False
    codecs.setenv("VLLM_TPU_PACKED_PROMPT_IDS", "0")
    packed_ids.install()
    decoded = MsgpackDecoder(EngineCoreRequest).decode(over_zmq(frames))
    assert decoded.prompt_token_ids == ids


def test_install_on_patches_once(codecs):
    codecs.setenv("VLLM_TPU_PACKED_PROMPT_IDS", "1")
    encode, decode = MsgpackEncoder.encode, MsgpackDecoder.decode
    packed_ids.install()
    patched = (MsgpackEncoder.encode, MsgpackDecoder.decode)
    assert patched[0] is not encode and patched[1] is not decode
    packed_ids.install()
    assert (MsgpackEncoder.encode, MsgpackDecoder.decode) == patched
