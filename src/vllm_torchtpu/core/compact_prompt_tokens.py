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
"""TPU_COMPACT_NEW_REQ_TOKENS: ship new requests' prompt ids as int32 arrays.

A request's first `NewRequestData` carries its whole prompt as a Python list.
The scheduler output is pickled once in the engine core and unpickled on every
worker, and the worker then copies the list into its `InputBatch` row. Both
steps cost ~20-50 ns per token, on the worker main thread, right before the
step that contains the request's first prefill chunk. With agentic prompts of
100K-680K tokens that is 30-40 ms of device idle per prefill chunk.

With the flag on:
- the engine core's input thread (`EngineCore.preprocess_add_request`, which
  runs in parallel with the busy loop) converts each prompt of at least
  `TPU_COMPACT_NEW_REQ_TOKENS_MIN` tokens to an int32 ndarray, once;
- `NewRequestData.from_request` sends that array instead of the list. Pickle
  protocol 5 moves it as one out-of-band buffer, and the worker's
  `token_ids_cpu[row, :n] = ids` becomes a memcpy;
- `CachedRequestState.get_token_id` returns a Python int for array-backed
  prompts, as it does for lists.

The engine core's own `Request.prompt_token_ids` stays a list (block hashing,
the KV connectors and the scheduler read it). Off: nothing is patched.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_ATTR = "_tpu_prompt_token_ids_np"
# Tokens converted per numpy call. One call holds the GIL throughout; between
# slices the engine core's busy loop can take it back within its switch
# interval instead of waiting out the whole prompt (~28 ns per token).
_SLICE_TOKENS = 8192
# Called after every slice but the last; core/intake_gate.py sets it.
between_slices: Callable[[], None] | None = None
# Wire request classes carrying `tpu_prompt_ids_np`
# (set by install_compact_prompt_wire).
_WIRE_REQUEST_TYPES: tuple[type, ...] = ()


def wire_prompt_ids(request: Any) -> np.ndarray | None:
    """Return the int32 array attached to a wire-decoded request, else None."""
    if _WIRE_REQUEST_TYPES and isinstance(request, _WIRE_REQUEST_TYPES):
        return request.tpu_prompt_ids_np
    return None


def to_compact(token_ids, min_tokens: int) -> np.ndarray | None:
    """Returns an int32 copy of `token_ids`, or None if too short, too wide
    for int32, or not a one-dimensional integer sequence."""
    if (
        token_ids is None
        or isinstance(token_ids, (str, bytes, bytearray))
        or (isinstance(token_ids, np.ndarray) and token_ids.ndim != 1)
    ):
        return None
    try:
        if len(token_ids) < max(1, min_tokens):
            return None
        arr = np.empty(len(token_ids), dtype=np.int32)
        for start in range(0, len(arr), _SLICE_TOKENS):
            stop = start + _SLICE_TOKENS
            arr[start:stop] = token_ids[start:stop]
            if between_slices is not None and stop < len(arr):
                between_slices()
    except (KeyError, OverflowError, TypeError, ValueError):
        return None
    arr.flags.writeable = False
    return arr


def to_list(arr: np.ndarray) -> list[int]:
    """`arr.tolist()`, in slices (preserving `between_slices` GIL yields)."""
    ids: list[int] = []
    for start in range(0, len(arr), _SLICE_TOKENS):
        stop = start + _SLICE_TOKENS
        ids.extend(arr[start:stop].tolist())
        if between_slices is not None and stop < len(arr):
            between_slices()
    return ids


def compact_for(request, prompt_token_ids):
    """The array to send for `request`, if it still matches its prompt."""
    arr = getattr(request, _ATTR, None)
    if (
        arr is None
        or prompt_token_ids is None
        or prompt_token_ids is not request.prompt_token_ids
        or len(arr) != len(prompt_token_ids)
    ):
        return None
    return arr


def install_compact_prompt_tokens() -> None:
    if not envs.TPU_COMPACT_NEW_REQ_TOKENS:
        return
    min_tokens = envs.TPU_COMPACT_NEW_REQ_TOKENS_MIN

    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    if not getattr(EngineCore, "_tpu_compact_prompt_tokens", False):
        orig_preprocess = EngineCore.preprocess_add_request

        def preprocess_add_request(self, request):
            req, wave = orig_preprocess(self, request)
            arr = wire_prompt_ids(request)
            if arr is None or len(arr) != len(req.prompt_token_ids or ()):
                arr = to_compact(req.prompt_token_ids, min_tokens)
            if arr is not None:
                setattr(req, _ATTR, arr)
            return req, wave

        EngineCore.preprocess_add_request = preprocess_add_request
        EngineCore._tpu_compact_prompt_tokens = True

    if not getattr(NewRequestData, "_tpu_compact_prompt_tokens", False):
        orig_from_request = NewRequestData.from_request.__func__

        def from_request(cls, request, *args, **kwargs):
            data = orig_from_request(cls, request, *args, **kwargs)
            arr = compact_for(request, data.prompt_token_ids)
            if arr is not None:
                data.prompt_token_ids = arr
            return data

        NewRequestData.from_request = classmethod(from_request)
        NewRequestData._tpu_compact_prompt_tokens = True

    if not getattr(CachedRequestState, "_tpu_compact_prompt_tokens", False):
        orig_get_token_id = CachedRequestState.get_token_id

        def get_token_id(self, idx: int) -> int:
            tok = orig_get_token_id(self, idx)
            return int(tok) if isinstance(tok, np.integer) else tok

        CachedRequestState.get_token_id = get_token_id
        CachedRequestState._tpu_compact_prompt_tokens = True

    logger.info(
        "TPU_COMPACT_NEW_REQ_TOKENS: new requests' prompt ids (>= %d tokens) "
        "go to the workers as int32 arrays.",
        min_tokens,
    )


def install_compact_prompt_wire() -> None:
    """Both ends of the API server -> engine core request transport: the
    clients' `_send_input` (API server) and the input thread's decoder (engine
    core). Each process patches both; only its own end runs."""
    if not envs.TPU_COMPACT_PROMPT_WIRE:
        return
    min_tokens = envs.TPU_COMPACT_NEW_REQ_TOKENS_MIN

    import msgspec  # type: ignore[import-not-found]
    from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
    from vllm.v1.engine import core as engine_core
    from vllm.v1.engine.core_client import AsyncMPClient, SyncMPClient

    if not getattr(engine_core, "_tpu_compact_prompt_wire", False):
        base_decoder = engine_core.MsgpackDecoder

        class WireEngineCoreRequest(
            EngineCoreRequest,
            array_like=True,  # type: ignore[call-arg]
            omit_defaults=True,  # type: ignore[call-arg]
            gc=False,  # type: ignore[call-arg]
        ):  # type: ignore[call-arg]
            prompt_token_ids: list[int] | bytes | None  # type: ignore[assignment]
            # The int32 view of wire bytes; never on the wire.
            tpu_prompt_ids_np: Any = None

        class WireRequestDecoder(base_decoder):
            def __init__(self, t=None, *args, **kwargs):
                self._wire = t is EngineCoreRequest
                super().__init__(
                    WireEngineCoreRequest if self._wire else t, *args, **kwargs
                )

            def decode(self, bufs):
                obj = super().decode(bufs)
                if self._wire and isinstance(obj.prompt_token_ids, bytes):
                    arr = np.frombuffer(obj.prompt_token_ids, dtype="<i4")
                    obj.prompt_token_ids = to_list(arr)
                    obj.tpu_prompt_ids_np = arr
                return obj

        global _WIRE_REQUEST_TYPES
        _WIRE_REQUEST_TYPES = (WireEngineCoreRequest,)
        engine_core.MsgpackDecoder = WireRequestDecoder  # type: ignore[misc]
        engine_core._tpu_compact_prompt_wire = True  # type: ignore[attr-defined]

    def wire_request(request):
        ids = request.prompt_token_ids
        if request.prompt_embeds is not None:
            return request
        arr = to_compact(ids, min_tokens)
        if arr is None:
            return request
        return msgspec.structs.replace(
            request, prompt_token_ids=arr.astype("<i4", copy=False).tobytes()
        )

    for cls in (SyncMPClient, AsyncMPClient):
        if cls.__dict__.get("_tpu_compact_prompt_wire", False):
            continue
        orig_send = cls._send_input

        def _send_input(self, request_type, request, *args, _orig=orig_send, **kw):
            if request_type == EngineCoreRequestType.ADD:
                request = wire_request(request)
            return _orig(self, request_type, request, *args, **kw)

        cls._send_input = _send_input  # type: ignore[method-assign]
        cls._tpu_compact_prompt_wire = True  # type: ignore[attr-defined]

    logger.info(
        "TPU_COMPACT_PROMPT_WIRE: prompts of >= %d ids go to the engine core "
        "as int32 bytes.",
        min_tokens,
    )
