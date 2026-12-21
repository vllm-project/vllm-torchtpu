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
"""Long prompts sent from the API servers to the engine core as int32 bytes
(``VLLM_TPU_PACKED_PROMPT_WIRE=1``).

vLLM sends an ADD's ``prompt_token_ids`` as a msgpack array, which the engine
core's input thread decodes in one msgspec call: 5.7 ms for a 131k-token
prompt and 13 ms at 375k on a CPU, all of it holding the GIL. The engine
loop needs the GIL to pick up a step's output and send the next step, so for
that long it cannot, and a data-parallel decode's other ranks wait for it.

With the variable set, the API server sends a prompt of at least
``MIN_TOKENS`` tokens as little-endian int32 bytes (one msgpack bin, a
memcpy to decode). The engine core's input thread rebuilds the list a slice at
a time, releasing the GIL between slices, before vLLM builds the Request, and
hands the int32 array to the block hasher and the prompt packing
(``prompt_packing.take_packed``), which then skip their own copies. The Request
sees the same list of ints as before. Both sides read the variable; an engine
core without this patch rejects a packed ADD (msgspec validation error).
If this vLLM's input thread cannot take the swapped decoder, both sides log
an ERROR and keep vLLM's wire.
"""

from __future__ import annotations

import functools
import sys
from array import array
from typing import Any

import msgspec

from vllm_torchtpu import envs
from vllm_torchtpu.executors import prompt_packing
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Shorter prompts decode from a msgpack array in well under 0.1 ms.
MIN_TOKENS = 2048
_PATCH_FLAG = "_tpu_packed_prompt_wire"
_SWAP = sys.byteorder != "little"


_first_logged: set[str] = set()


def _log_first(what: str, num_tokens: int) -> None:
    """One line per process when the first packed prompt goes through."""
    if what not in _first_logged:
        _first_logged.add(what)
        logger.info(
            "VLLM_TPU_PACKED_PROMPT_WIRE: %s its first packed prompt (%d tokens)",
            what,
            num_tokens,
        )


def pack_request_prompt(request: Any) -> Any:
    """``request`` with a long prompt as int32 bytes; the caller's struct is
    left unchanged."""
    tokens = request.prompt_token_ids
    if not isinstance(tokens, list) or len(tokens) < MIN_TOKENS:
        return request
    packed = array("i", tokens)
    if _SWAP:
        packed.byteswap()
    return msgspec.structs.replace(
        request, prompt_token_ids=memoryview(packed).cast("B")
    )


def unpack_prompt(data: bytes) -> list[int]:
    """The token list of a packed prompt, offered with its array to this
    thread's ``prompt_packing.take_packed``."""
    packed = array("i")
    packed.frombytes(data)
    if _SWAP:
        packed.byteswap()
    tokens = prompt_packing.unpack_tokens(packed, release_gil=True)
    prompt_packing.offer_packed(tokens, packed)
    return tokens


def _packed_request_type() -> type:
    from vllm.v1.engine import EngineCoreRequest

    # Same fields in the same order (array_like), so it decodes both forms.
    return msgspec.defstruct(
        "PackedPromptEngineCoreRequest",
        [("prompt_token_ids", list[int] | bytes | None)],
        bases=(EngineCoreRequest,),
        module=__name__,
    )


def _not_hookable() -> str | None:
    """Why the engine core's ADD decoder cannot be swapped, or None.

    API servers and engine cores run the same vLLM files, so both sides reach
    the same answer and either both engage or neither does.
    """
    from vllm.v1.engine import core

    names = core.EngineCoreProc.process_input_sockets.__code__.co_names
    if "MsgpackDecoder" not in names:
        return (
            "this vLLM's input thread does not build its decoder from "
            "vllm.v1.engine.core.MsgpackDecoder"
        )
    return None


def _log_not_engaged(side: str, why: str) -> None:
    logger.error(
        "VLLM_TPU_PACKED_PROMPT_WIRE is set but NOT engaged on this %s: %s; "
        "prompts keep vLLM's msgpack list form",
        side,
        why,
    )


def _packing_send_input(send_input: Any) -> Any:
    from vllm.v1.engine import EngineCoreRequestType

    def _send_input(self: Any, request_type: Any, request: Any, *args, **kwargs):
        if request_type == EngineCoreRequestType.ADD:
            packed = pack_request_prompt(request)
            if packed is not request:
                _log_first("API server sent", len(request.prompt_token_ids))
            request = packed
        return send_input(self, request_type, request, *args, **kwargs)

    setattr(_send_input, _PATCH_FLAG, True)
    return _send_input


def install_client() -> None:
    """API server: send long ADD prompts packed."""
    if not envs.VLLM_TPU_PACKED_PROMPT_WIRE:
        return
    from vllm.v1.engine.core_client import AsyncMPClient, SyncMPClient

    if getattr(AsyncMPClient._send_input, _PATCH_FLAG, False):
        return
    why = _not_hookable()
    if why is not None:
        _log_not_engaged("API server", why)
        return
    for cls in (AsyncMPClient, SyncMPClient):
        cls._send_input = _packing_send_input(cls._send_input)  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_PACKED_PROMPT_WIRE: ADD prompts of %d+ tokens go to the engine "
        "core as int32 bytes",
        MIN_TOKENS,
    )


def install_engine_core() -> None:
    """Engine core: decode ADDs whose prompt is packed or a list, and unpack a
    packed prompt in the input thread before vLLM builds the Request.

    The input thread builds its ADD decoder as
    ``MsgpackDecoder(EngineCoreRequest)`` through ``vllm.v1.engine.core``'s
    names inside ``process_input_sockets``; vLLM has no setting for the
    request type or its wire form, so that name is rebound here.
    """
    if not envs.VLLM_TPU_PACKED_PROMPT_WIRE:
        return
    from vllm.v1.engine import EngineCoreRequest, core

    if getattr(core.MsgpackDecoder, _PATCH_FLAG, False):
        return
    why = _not_hookable()
    if why is not None:
        _log_not_engaged("engine core", why)
        return
    packed_type = _packed_request_type()

    class MsgpackDecoder(core.MsgpackDecoder):
        def __init__(self, t: Any | None = None, *args: Any, **kwargs: Any) -> None:
            if t is EngineCoreRequest:
                t = packed_type
            super().__init__(t, *args, **kwargs)

    setattr(MsgpackDecoder, _PATCH_FLAG, True)
    core.MsgpackDecoder = MsgpackDecoder  # type: ignore[misc]

    # Outside install_prompt_prepack's wrapper (installed after it), so the
    # offer is there for it and withdrawn once the Request is built.
    original = core.EngineCore.preprocess_add_request

    @functools.wraps(original)
    def preprocess_add_request(self: Any, request: Any) -> Any:
        if not isinstance(request.prompt_token_ids, bytes):
            return original(self, request)
        request.prompt_token_ids = unpack_prompt(request.prompt_token_ids)
        _log_first("engine core received", len(request.prompt_token_ids))
        try:
            return original(self, request)
        finally:
            prompt_packing.withdraw_packed()

    core.EngineCore.preprocess_add_request = preprocess_add_request  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_PACKED_PROMPT_WIRE: ADD prompts of %d+ tokens arrive as int32 bytes",
        MIN_TOKENS,
    )
