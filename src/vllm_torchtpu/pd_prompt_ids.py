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
"""A P/D decode reuses the prompt ids its prefill rendered
(``VLLM_TPU_PD_FORWARD_PROMPT_IDS=1``, set on both legs).

A disaggregated decode receives the same chat request its prefill already
rendered and tokenized, and renders and tokenizes it again before its KV load
can start. A prompt its API server has not seen recently costs ~3.4 ms of CPU
per 1,000 tokens there (DeepSeek-V4.1 renderer and the segment tokenizer:
0.68 s for 200k tokens), which bounds how many such requests a decode admits
per second.

vLLM's decode already skips templating and tokenization when the request's
``kv_transfer_params`` carries ``prompt_token_ids``, but as a JSON list of ints
every router between the legs parses and re-serializes ~10^5-10^6 numbers per
request. With the variable set, the producer's Stage-3 connector adds the ids
to the ``kv_transfer_params`` it returns as one base64 string of the zlib-
compressed little-endian uint32 values (``KEY``), which a router copies like any
other string, and the decode's API server turns that string back into the ids
vLLM's reuse path takes. Compression halves the string (prompt ids compress to
0.34-0.49 of their 4 bytes): a Python router reads a response in 64 KiB pieces,
one event-loop turn each, so its delay grows with the bytes when its loop is
busy. A request vLLM would render anyway (``echo``, non-text content) is
rendered as before. The key is dropped wherever vLLM reads forwarded ids (chat
completions, the Harmony path); a request on another endpoint carries it into
the decode engine core's kv_transfer_params, which the connector ignores.
"""

from __future__ import annotations

import base64
import binascii
import sys
import threading
import time
import zlib
from array import array
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

KEY = "prompt_token_ids_zle32"
# The producer's string for a request (a Future of it), started when the
# engine core's input thread admits the request (install_engine_core_encode) so
# request_finished, on the engine loop, only attaches it.
ENCODED_ATTR = "_tpu_pd_prompt_ids"
_PATCH_FLAG = "_tpu_pd_forward_prompt_ids"
# zlib releases the GIL while it compresses: a background thread encodes a
# request during its prefill, off the input thread's and the loop's path.
_ENCODER: ThreadPoolExecutor | None = None
# base64 of whole 3-byte groups concatenates exactly.
_B64_SLICE = 3 * 65536
# Finished requests that carried their ids / left before they were encoded /
# left without them because their encoding raised, logged every _LOG_EVERY
# finished requests.
_SENT = {"attached": 0, "unfinished": 0, "failed": 0}
_LOG_EVERY = 2000


def encode(token_ids: Sequence[int] | array) -> str:
    """``token_ids`` (a list, or the engine core's packed ``array("i")`` copy of
    a prompt) as ``KEY``'s string."""
    packed = token_ids if isinstance(token_ids, array) else array("i", token_ids)
    if sys.byteorder != "little":
        packed = array("i", packed)
        packed.byteswap()
    deflated = memoryview(zlib.compress(packed, 1))
    # Off the engine loop the GIL goes back to it between slices; on it, a
    # release would only hand the GIL to another thread.
    release = threading.current_thread() is not threading.main_thread()
    parts = []
    for start in range(0, len(deflated), _B64_SLICE):
        if release and start:
            time.sleep(0)
        parts.append(base64.b64encode(deflated[start : start + _B64_SLICE]))
    return b"".join(parts).decode("ascii")


def encode_async(packed: array) -> Future:
    """``encode(packed)`` on a background thread."""
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pd-prompt-ids")
    return _ENCODER.submit(encode, packed)


def encoded(request: Any) -> str | None:
    """The string install_engine_core_encode started for ``request``, or None
    when there is none, it is not ready or its encoding raised: the engine
    loop, which the prefill's data-parallel ranks wait for, never waits for it
    nor fails a request over it, and the decode renders a request that comes
    without ids."""
    pending = getattr(request, ENCODED_ATTR, None)
    if pending is None:
        return None
    if not pending.done():
        outcome = "unfinished"
    elif pending.exception() is not None:
        outcome = "failed"
        if not _SENT["failed"]:
            logger.warning(
                "VLLM_TPU_PD_FORWARD_PROMPT_IDS: encoding the prompt ids of "
                "request %s raised; it and any later request whose encoding "
                "raises are sent without them (counted below)",
                getattr(request, "request_id", "?"),
                exc_info=pending.exception(),
            )
    else:
        outcome = "attached"
    _SENT[outcome] += 1
    if sum(_SENT.values()) % _LOG_EVERY == 0:
        logger.info(
            "VLLM_TPU_PD_FORWARD_PROMPT_IDS: %d finished requests carried their "
            "prompt ids, %d left before their ids were encoded, %d left without "
            "them because their encoding raised",
            _SENT["attached"],
            _SENT["unfinished"],
            _SENT["failed"],
        )
    return pending.result() if outcome == "attached" else None


def install_engine_core_encode() -> None:
    """Producer engine core: start encoding each new request's whole prompt
    when the input thread admits it, for request_finished to attach.

    Encoding at request_finished put the work on the engine loop, where every
    data-parallel rank of the prefill waits for it: ~4 ms per 138k-token prompt
    when the handoff has already truncated the prompt (the packed copy no
    longer matches). Started here, from the copy prompt_packing packed in this
    thread, before any truncation, the string holds the whole prompt the decode
    renders and is ready long before the request's prefill ends. It stays on
    the Request (~2.5 bytes per token, beside prompt_packing's 4-byte copy)
    until the Request is freed.
    """
    if not envs.VLLM_TPU_PD_FORWARD_PROMPT_IDS:
        return
    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu.executors import prompt_packing

    original = EngineCore.preprocess_add_request
    if getattr(original, _PATCH_FLAG, False):
        return

    def preprocess_add_request(self, request):
        req, wave = original(self, request)
        kv_config = self.vllm_config.kv_transfer_config
        ids = req.prompt_token_ids
        if (
            kv_config is not None
            and kv_config.is_kv_producer
            and isinstance(ids, list)
            and ids
            and not req.resumable
        ):
            packed = getattr(req, "_tpu_packed_prompt", None)
            if packed is None or len(packed) != len(ids):
                packed = prompt_packing.pack_tokens(ids, release_gil=True)
            setattr(req, ENCODED_ATTR, encode_async(packed))
        return req, wave

    setattr(preprocess_add_request, _PATCH_FLAG, True)
    EngineCore.preprocess_add_request = preprocess_add_request


def decode(packed: Any, max_ids: int) -> np.ndarray:
    """The ids of ``encode``'s string, at most ``max_ids`` of them; raises
    ValueError for anything else."""
    if not isinstance(packed, str):
        raise ValueError(f"must be a base64 string, got {type(packed).__name__}")
    try:
        inflater = zlib.decompressobj()
        raw = inflater.decompress(base64.b64decode(packed, validate=True), 4 * max_ids)
    except (binascii.Error, zlib.error) as exc:
        raise ValueError(f"is not zlib data in base64: {exc}") from exc
    if inflater.unconsumed_tail or inflater.unused_data or not inflater.eof:
        raise ValueError(f"is truncated or holds more than {max_ids} ids")
    if not raw or len(raw) % 4:
        raise ValueError(f"holds {len(raw)} bytes, not a non-empty run of uint32s")
    return np.frombuffer(raw, dtype="<u4")


def patch_reused_prompt_token_ids() -> None:
    """API server: accept ``KEY`` wherever vLLM reads forwarded prompt ids."""
    if not envs.VLLM_TPU_PD_FORWARD_PROMPT_IDS:
        return
    from vllm.entrypoints.chat_utils import has_non_text_content
    from vllm.exceptions import VLLMValidationError
    from vllm.renderers import online_renderer

    if getattr(online_renderer, _PATCH_FLAG, False):
        return
    orig = online_renderer._reused_prompt_token_ids

    def _reused_prompt_token_ids(request, renderer, messages=None):
        kv = getattr(request, "kv_transfer_params", None)
        packed = kv.pop(KEY, None) if isinstance(kv, dict) else None
        if packed is None or kv.get("prompt_token_ids") is not None:
            return orig(request, renderer, messages)
        if getattr(request, "echo", False) or has_non_text_content(messages):
            return None
        try:
            ids = decode(packed, renderer.model_config.max_model_len)
        except ValueError as exc:
            raise VLLMValidationError(
                f"`kv_transfer_params['{KEY}']` {exc}",
                parameter=f"kv_transfer_params.{KEY}",
            ) from exc
        # vLLM's own vocabulary check, on the two extremes it compares.
        renderer.validate_token_ids(
            [int(ids.min()), int(ids.max())], parameter=f"kv_transfer_params.{KEY}"
        )
        token_ids = ids.tolist()
        _skip_revalidation(renderer, token_ids)
        return token_ids

    online_renderer._reused_prompt_token_ids = _reused_prompt_token_ids
    setattr(online_renderer, _PATCH_FLAG, True)
    logger.info(
        "VLLM_TPU_PD_FORWARD_PROMPT_IDS: forwarded prompt ids in "
        "kv_transfer_params[%r] replace rendering and tokenization",
        KEY,
    )


def _skip_revalidation(renderer, token_ids: list[int]) -> None:
    """The engine client checks the prompt's vocabulary again; with the segment
    tokenizer's patch in place an id list it registers skips that pass."""
    if envs.VLLM_TPU_SEGMENT_TOKENIZE:
        from vllm_torchtpu.segment_tokenize import _tokenized_ids

        _tokenized_ids(renderer).add(token_ids)
