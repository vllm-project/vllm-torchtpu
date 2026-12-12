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
"""A prompt's ids packed once in the API server and reused up to the workers
(VLLM_TPU_PACKED_PROMPT_IDS).

vLLM's EngineCoreRequest carries ``prompt_token_ids`` as a list of Python ints:
msgspec encodes it int by int on the API server's event loop, the engine
core's input thread decodes it int by int, and the same input thread then packs
the list into an int32 buffer again for the prefix-cache block hasher and the
workers (core/block_hash_bytes.py, core/packed_prompt.py).

With this patch the ids cross the hand-off as that int32 buffer:

* The segment tokenizer builds a prompt's buffer from the buffer of the recent
  prompt it extends plus its new ids, and hands it out with the id list
  (``remember``). Other id lists are packed when encoded.
* ``MsgpackEncoder.encode`` sends the request with ``prompt_token_ids=None``
  and the buffer as 2 trailing frames, a tag and the raw bytes.
* ``MsgpackDecoder.decode`` in the engine core rebuilds the list with
  ``array.tolist()`` and keeps the buffer for the block hasher of the Request
  the same input thread builds next (``received``).

The engine core gets the same ids in the same order, so its Requests, block
hashes and the workers' inputs are unchanged. A request with prompt
embeddings, and every other message, keeps vLLM's encoding. The decoder is
patched in every process whatever the switch, so an engine core reads both
forms.

vLLM has no extension point for how an EngineCoreRequest is serialized, nor
for the Request the input thread builds from it, so the codecs are patched.
The wire format follows youngchin/dsv41-agentx-host ddfdd73524.
"""

import copy
import threading
from array import array
from collections import OrderedDict
from typing import Any

from vllm_torchtpu.core import packed_prompt
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FRAME_TAG = b"vllm-tpu-packed-prompt-ids-v1"
assert array("i").itemsize == 4


class _HandedOut:
    """Id lists handed out with their packed buffer, by identity. A list that
    is never encoded (a request rejected before) is let go once newer lists
    exceed the bounds. A list is trusted while it keeps its identity and
    length: the API server never edits a prompt's ids in place (truncation and
    padding build new lists)."""

    MAX_LISTS = 256
    MAX_IDS = 1 << 24

    def __init__(self) -> None:
        self._lists: OrderedDict[int, tuple[list[int], array]] = OrderedDict()
        self._ids = 0
        self._lock = threading.Lock()

    def add(self, ids: list[int], packed: array) -> None:
        with self._lock:
            self._pop(id(ids))
            self._lists[id(ids)] = (ids, packed)
            self._ids += len(packed)
            while len(self._lists) > 1 and (
                len(self._lists) > self.MAX_LISTS or self._ids > self.MAX_IDS
            ):
                self._pop(next(iter(self._lists)))

    def get(self, ids: list[int], *, forget: bool) -> array | None:
        """The buffer of ``ids`` while ``ids`` is unchanged in length."""
        with self._lock:
            entry = self._pop(id(ids)) if forget else self._lists.get(id(ids))
        if entry is None or entry[0] is not ids or len(entry[1]) != len(ids):
            return None
        return entry[1]

    def _pop(self, key: int) -> tuple[list[int], array] | None:
        entry = self._lists.pop(key, None)
        if entry is not None:
            self._ids -= len(entry[1])
        return entry


_handed_out = _HandedOut()
_received = threading.local()


def remember(ids: list[int], packed: array) -> None:
    """API server: ``packed`` holds ``ids``; the encoder sends it as is."""
    _handed_out.add(ids, packed)


def packed_of(ids: list[int]) -> array | None:
    """API server: the buffer remembered for ``ids``, kept for the encoder."""
    return _handed_out.get(ids, forget=False)


def received(ids: list[int]) -> array | None:
    """Engine core: the buffer this thread last decoded ``ids`` from, once."""
    entry = getattr(_received, "entry", None)
    if entry is None or entry[0] is not ids:
        return None
    _received.entry = None
    return entry[1]


def _sendable(request: Any) -> bool:
    # A token mask (prompt_is_token_ids) comes only with prompt embeddings.
    return (
        isinstance(request.prompt_token_ids, list)
        and len(request.prompt_token_ids) > 0
        and request.prompt_embeds is None
    )


def install() -> None:
    """Patch vLLM's msgpack decoder to read packed prompt ids, and its encoder
    to send them when VLLM_TPU_PACKED_PROMPT_IDS is set, in this process."""
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from vllm_torchtpu import envs

    if not getattr(MsgpackDecoder, "_tpu_packed_prompt_ids", False):
        _patch_decoder(MsgpackDecoder, EngineCoreRequest)
    if not envs.VLLM_TPU_PACKED_PROMPT_IDS or getattr(
        MsgpackEncoder, "_tpu_packed_prompt_ids", False
    ):
        return
    original_encode = MsgpackEncoder.encode

    def encode(self, obj):
        if type(obj) is not EngineCoreRequest or not _sendable(obj):
            return original_encode(self, obj)
        ids = obj.prompt_token_ids
        packed = _handed_out.get(ids, forget=True)
        if packed is None:
            # Raises OverflowError for an id outside int32, which no vocabulary has.
            packed = packed_prompt.pack(ids)
        # A shallow copy, so the caller's request keeps its ids.
        request = copy.copy(obj)
        request.prompt_token_ids = None
        frames = original_encode(self, request)
        # The buffer stays referenced by its frame until zmq has sent it.
        return [*frames, FRAME_TAG, memoryview(packed).cast("B")]

    MsgpackEncoder.encode = encode
    MsgpackEncoder._tpu_packed_prompt_ids = True
    logger.info(
        "Applied TPU patch: prompt ids cross the engine hand-off as 1 packed array."
    )


def _patch_decoder(decoder_cls, request_cls) -> None:
    original_decode = decoder_cls.decode

    def decode(self, bufs):
        request = original_decode(self, bufs)
        # vLLM never sends a request with neither prompt ids nor embeddings,
        # so other messages pass through unchanged.
        if (
            type(request) is request_cls
            and request.prompt_token_ids is None
            and request.prompt_embeds is None
            and not isinstance(bufs, (bytes, bytearray, memoryview))
            and len(bufs) >= 3
            and memoryview(bufs[-2]) == FRAME_TAG
        ):
            packed = array("i")
            packed.frombytes(memoryview(bufs[-1]))
            request.prompt_token_ids = packed.tolist()
            _received.entry = (request.prompt_token_ids, packed)
        return request

    decoder_cls.decode = decode
    decoder_cls._tpu_packed_prompt_ids = True
