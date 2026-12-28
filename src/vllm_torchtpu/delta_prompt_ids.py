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
"""Send the engine core only the prompt ids past a prompt it already holds.

Opt-in with ``VLLM_TPU_DELTA_PROMPT_IDS=1``. Takes effect with
``VLLM_TPU_SEGMENT_TOKENIZE=1`` and ``VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS``
> 0, whose prefix reuse says which recent prompt a new prompt extends.

Why: the API server msgpack-encodes every prompt's full id list, and the engine
core's input thread decodes it back into Python ints (~0.03 ms per 1,000 ids)
before the request is built. In multi-turn chat ~94% of a prompt's ids are the
previous turn's, which the same engine core decoded seconds earlier.

How: the API server numbers every prompt it sends and remembers which engine
holds which number. When the segment tokenizer built a prompt from a recent
prompt that the chosen engine holds, the request carries that number, the
shared length and only the ids after it, and the engine core rebuilds
``held[number][:shared] + new``: the same list. Both sides apply stores and
evictions in send order, since one ZMQ pipe per engine keeps messages in order
and the API side decides every eviction and sends it with its next request to
that engine. A few shared ids travel with the request and are compared on the
engine side, so a store out of step fails the request instead of serving a
wrong prompt.
"""

from __future__ import annotations

import functools
import itertools
import threading
from array import array
from collections import OrderedDict
from typing import Any

from vllm_torchtpu.core import block_hash_bytes, packed_prompt
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Shared ids compared on the engine side: evenly spaced ones, and the last
# ones, where a prompt of another turn or conversation differs first.
_CHECKED_SPREAD = 16
_CHECKED_TAIL = 8
_LOG_EVERY = 1000

# Unique within this API server process: two processes reuse numbers, which is
# safe because the engine side keys held prompts by client_index.
_numbers = itertools.count(1)


def checked_positions(shared: int) -> list[int]:
    spread = {shared * i // _CHECKED_SPREAD for i in range(_CHECKED_SPREAD)}
    return sorted(spread.union(range(max(0, shared - _CHECKED_TAIL), shared)))


class PromptSources:
    """For each id list the segment tokenizer handed to vLLM, by identity: its
    tokenized prompt, the recent prompt it extends and how many ids they share.
    Taken once, when the request is sent; a list another stage copied or
    resized is not found and is sent whole."""

    MAX_LISTS = 256

    def __init__(self):
        self._lists: OrderedDict[int, tuple[list[int], int, Any, Any, int]] = (
            OrderedDict()
        )
        self._lock = threading.Lock()

    def add(self, ids: list[int], prompt: Any, source: Any, shared: int) -> None:
        with self._lock:
            self._lists.pop(id(ids), None)
            self._lists[id(ids)] = (ids, len(ids), prompt, source, shared)
            while len(self._lists) > self.MAX_LISTS:
                self._lists.popitem(last=False)

    def take(self, ids: list[int]) -> tuple[Any, Any, int] | None:
        with self._lock:
            entry = self._lists.pop(id(ids), None)
        return self._link(ids, entry)

    def peek(self, ids: list[int]) -> tuple[Any, Any, int] | None:
        """``take`` that leaves the entry for the request's send."""
        with self._lock:
            entry = self._lists.get(id(ids))
        return self._link(ids, entry)

    @staticmethod
    def _link(ids, entry) -> tuple[Any, Any, int] | None:
        if entry is None or entry[0] is not ids or entry[1] != len(ids):
            return None
        return entry[2], entry[3], entry[4]


PROMPT_SOURCES = PromptSources()


def _extends_safely(request: Any) -> bool:
    """Whether the engine core may keep the request's prompt list: resumable
    sessions extend it in place and a KV-transfer producer pops its last id."""
    params = request.sampling_params
    extra = getattr(params, "extra_args", None) or {}
    return (
        not request.resumable
        and request.prompt_embeds is None
        and "kv_transfer_params" not in extra
    )


class SentPrompts:
    """API side, one per engine-core client: which engine holds each numbered
    prompt, oldest first, and the evictions each engine has yet to receive."""

    def __init__(self, max_prompts: int):
        self._max_prompts = max_prompts
        self._held: OrderedDict[int, bytes] = OrderedDict()
        self._evicted: dict[bytes, list[int]] = {}
        self._requests = 0
        self._extended = 0
        self._ids = 0
        self._ids_sent = 0

    def outgoing(self, request: Any, engine: bytes) -> Any:
        """The request to send to ``engine``: ``request`` itself, or a copy that
        names the prompt it extends and carries only the ids after it."""
        ids = request.prompt_token_ids
        link = PROMPT_SOURCES.take(ids) if ids is not None else None
        if link is None or not _extends_safely(request):
            return request
        prompt, source, shared = link
        fields: dict[str, Any] = {"held_as": next(_numbers)}
        ref = source.sent_as if source is not None else None
        if ref is not None and self._held.get(ref) == engine and shared > 0:
            fields.update(
                prompt_token_ids=ids[shared:],
                extends=ref,
                shared=shared,
                shared_check=[ids[p] for p in checked_positions(shared)],
            )
            self._held.move_to_end(ref)
        prompt.sent_as = fields["held_as"]
        self._held[prompt.sent_as] = engine
        while len(self._held) > self._max_prompts:
            number, holder = self._held.popitem(last=False)
            self._evicted.setdefault(holder, []).append(number)
        evict = self._evicted.pop(engine, None)
        if evict:
            fields["evict"] = evict
        self._count(len(ids), len(fields.get("prompt_token_ids", ids)))
        return _delta_request_type()(**{**_struct_fields(request), **fields})

    def _count(self, ids: int, sent: int) -> None:
        self._requests += 1
        self._extended += sent < ids
        self._ids += ids
        self._ids_sent += sent
        if self._requests % _LOG_EVERY == 0:
            logger.info(
                "VLLM_TPU_DELTA_PROMPT_IDS: %d of %d prompts sent as an extension "
                "of a held prompt; %.1f%% of their prompt ids sent.",
                self._extended,
                self._requests,
                100.0 * self._ids_sent / max(1, self._ids),
            )


class HeldPrompts:
    """Engine side: the prompts each API client numbered, until it evicts them.
    Used only by the engine core's input thread.

    Held as tuples: a tuple of ints leaves the cyclic collector after one
    pass, while a list stays tracked, so up to 128 held lists of 100k+ ids
    would lengthen every explicit engine-core collection (gc_policy.py) by
    tens of milliseconds, a pause every DP rank waits for.

    Once a held prompt's Request is built, its packed ids and block hashes are
    held beside it (``remember``), and a request that extends it hands them to
    the block hasher (block_hash_bytes.seed_prefix), which then packs and
    hashes only the ids past the shared full blocks: ~40 ns per prompt id
    otherwise, every turn, before the request is queued."""

    def __init__(self):
        self._held: dict[int, dict[int, tuple[int, ...]]] = {}
        self._built: dict[int, dict[int, tuple[array, tuple[Any, ...]]]] = {}
        self._rebuilt = 0

    def rebuild(self, request: Any) -> None:
        """Restore ``request.prompt_token_ids`` to the whole prompt, then apply
        the request's store and evictions."""
        # A request built in this process (in-process client) has no such fields.
        if not hasattr(request, "held_as") or (
            request.held_as is None and request.extends is None and not request.evict
        ):
            return
        held = self._held.setdefault(request.client_index, {})
        built = self._built.setdefault(request.client_index, {})
        try:
            if request.extends is not None:
                self._extend(held, request)
                seed = built.get(request.extends)
                if seed is not None:
                    block_hash_bytes.seed_prefix(
                        request.request_id, *seed, request.shared
                    )
            if request.held_as is not None:
                held[request.held_as] = tuple(request.prompt_token_ids)
                built.pop(request.held_as, None)
        finally:
            for number in request.evict or ():
                held.pop(number, None)
                built.pop(number, None)

    def remember(self, request: Any, built_request: Any) -> None:
        """Hold the packed ids and block hashes of a held prompt's Request."""
        number = getattr(request, "held_as", None)
        held = self._held.get(request.client_index, {})
        if (
            number is None
            or number not in held
            or not block_hash_bytes.takes_seeds(built_request)
            or not block_hash_bytes.seedable(built_request)
            or built_request.num_output_tokens
        ):
            return
        prompt = built_request.prompt_token_ids
        packed = getattr(built_request, packed_prompt.PACKED_PROMPT, None)
        if packed is None or len(packed) != len(prompt):
            try:
                packed = packed_prompt.pack(prompt)
            except OverflowError:
                return
        self._built[request.client_index][number] = (
            packed,
            tuple(built_request.block_hashes),
        )

    def _extend(self, held: dict[int, tuple[int, ...]], request: Any) -> None:
        base = held.get(request.extends)
        shared = request.shared
        if (
            base is None
            or len(base) < shared
            or [base[p] for p in checked_positions(shared)] != request.shared_check
        ):
            raise ValueError(
                f"VLLM_TPU_DELTA_PROMPT_IDS: request {request.request_id} extends "
                f"prompt {request.extends}, which this engine core "
                + ("does not hold" if base is None else "holds with other ids")
            )
        ids = list(base)
        del ids[shared:]
        ids.extend(request.prompt_token_ids)
        request.prompt_token_ids = ids
        self._rebuilt += 1
        if self._rebuilt % _LOG_EVERY == 0:
            logger.info(
                "VLLM_TPU_DELTA_PROMPT_IDS: rebuilt %d prompts from held prompts; "
                "holding %d.",
                self._rebuilt,
                sum(len(h) for h in self._held.values()),
            )


@functools.cache
def _delta_request_type() -> type:
    from vllm.v1.engine import EngineCoreRequest

    # Inherits array_like and omit_defaults: the new fields go last and are
    # left out when unset, so a plain request encodes as before.
    class DeltaEngineCoreRequest(EngineCoreRequest):
        held_as: int | None = None
        extends: int | None = None
        shared: int = 0
        shared_check: list[int] | None = None
        evict: list[int] | None = None

    return DeltaEngineCoreRequest


def _struct_fields(request: Any) -> dict[str, Any]:
    return {name: getattr(request, name) for name in request.__struct_fields__}


def install() -> None:
    """Rebuild prompts in the engine core's input thread and send extensions
    from the API server's async client.

    The engine side must run before the input thread starts: it builds its
    decoder from ``vllm.v1.engine.core.EngineCoreRequest``.
    """
    from vllm_torchtpu import envs

    if not envs.VLLM_TPU_DELTA_PROMPT_IDS:
        return
    if envs.VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS <= 0:
        # Without prefix reuse no prompt names the prompt it extends.
        logger.warning(
            "VLLM_TPU_DELTA_PROMPT_IDS: off, VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS "
            "is not above 0."
        )
        return
    from vllm.v1.engine import EngineCoreRequestType, core, core_client

    if getattr(core.EngineCore.preprocess_add_request, "_tpu_delta_prompt_ids", False):
        return
    core.EngineCoreRequest = _delta_request_type()
    held = HeldPrompts()
    preprocess = core.EngineCore.preprocess_add_request

    def preprocess_add_request(self, request):
        held.rebuild(request)
        try:
            built, wave = preprocess(self, request)
        finally:
            block_hash_bytes.drop_seed(request.request_id)
        held.remember(request, built)
        return built, wave

    max_prompts = 2 * envs.VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS
    send = core_client.AsyncMPClient._send_input

    def _send_input(self, request_type, request, engine=None):
        if request_type == EngineCoreRequestType.ADD:
            sent = self.__dict__.get("_tpu_sent_prompts")
            if sent is None:
                sent = self.__dict__.setdefault(
                    "_tpu_sent_prompts", SentPrompts(max_prompts)
                )
            target = engine if engine is not None else self.core_engine
            request = sent.outgoing(request, target)
        return send(self, request_type, request, engine)

    preprocess_add_request._tpu_delta_prompt_ids = True  # type: ignore[attr-defined]
    core.EngineCore.preprocess_add_request = preprocess_add_request  # type: ignore[method-assign]
    core_client.AsyncMPClient._send_input = _send_input  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_DELTA_PROMPT_IDS: prompts that extend a held prompt cross to "
        "the engine core as the ids past it (up to %d held prompts per client).",
        max_prompts,
    )
