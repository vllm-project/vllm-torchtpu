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
"""Prompt ids sent from the API server to the engine core as one packed array
(VLLM_TPU_PACKED_PROMPT_IDS).

vLLM's EngineCoreRequest carries ``prompt_token_ids`` as a list of Python ints,
which msgspec encodes int by int on the API server's event loop and the engine
core's input thread decodes int by int.

With this patch the ids travel as one 32-bit array:

* ``MsgpackEncoder.encode`` sends the request with ``prompt_token_ids=None``
  and the packed ids as 2 trailing frames, a tag and the raw bytes.
* ``MsgpackDecoder.decode`` in the engine core sees the tag and rebuilds the
  list with ``array.tolist()``.

The engine receives the same ids in the same order: only their encoding on
the wire changes. A request with prompt embeddings keeps vLLM's path. The
switch acts on the encoder only: the decoder is patched whether or not it is
set, so an engine core with this patch reads both forms (headless engines on
other hosts included), while an engine core without it finds no prompt ids in
a packed message.
"""

import copy
from array import array
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Token ids are below 2**31, so 4 bytes hold each; "i" is 4 bytes on every
# platform vLLM supports, "l" on the rest.
TYPECODE = next(code for code in ("i", "l") if array(code).itemsize == 4)
FRAME_TAG = b"vllm-tpu-packed-prompt-ids-v1"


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
        # Subclasses too: delta_prompt_ids.py sends DeltaEngineCoreRequest.
        if not isinstance(obj, EngineCoreRequest) or not _sendable(obj):
            return original_encode(self, obj)
        # Raises OverflowError for an id outside int32, which no vocabulary has.
        packed = array(TYPECODE, obj.prompt_token_ids)
        # A shallow copy, so the caller's request keeps its ids.
        request = copy.copy(obj)
        request.prompt_token_ids = None
        frames = original_encode(self, request)
        # The array stays referenced by its frame until zmq has sent it.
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
        # so other messages pass through unchanged. With VLLM_TPU_DELTA_PROMPT_IDS
        # the engine core decodes every request as a subclass.
        if (
            isinstance(request, request_cls)
            and request.prompt_token_ids is None
            and request.prompt_embeds is None
            and not isinstance(bufs, (bytes, bytearray, memoryview))
            and len(bufs) >= 3
            and memoryview(bufs[-2]) == FRAME_TAG
        ):
            packed = array(TYPECODE)
            packed.frombytes(memoryview(bufs[-1]))
            request.prompt_token_ids = packed.tolist()
        return request

    decoder_cls.decode = decode
    decoder_cls._tpu_packed_prompt_ids = True
