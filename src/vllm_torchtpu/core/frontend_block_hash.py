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
"""Computes prompt block hashes in Python MPClient via vLLM's PrefixHashConfig.

Controlled by ``additional_config['tpu_frontend_block_hash']`` (bool, default
off). Populates ``EngineCoreRequest.block_hashes`` in the frontend process so
``EngineCore.preprocess_add_request`` skips prompt block hashing completely.
Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from vllm_torchtpu.additional_config_flags import (
    FRONTEND_BLOCK_HASH_KEY,
    additional_config_bool,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TODO(https://github.com/vllm-project/vllm/pull/77240): Remove this module
# once vLLM computes prompt block hashes natively in Python MPClient.

_PATCH_FLAG = "_tpu_frontend_block_hash_patch"


def enabled(vllm_config: Any) -> bool:
    return additional_config_bool(vllm_config, FRONTEND_BLOCK_HASH_KEY)


class _FrontendHashView:
    """Lightweight Request-compatible view over ``EngineCoreRequest``."""

    __slots__ = (
        "block_hashes",
        "num_tokens",
        "mm_features",
        "_all_token_ids",
        "all_token_ids",
        "lora_request",
        "cache_salt",
        "prompt_embeds",
        "_prompt_embeds_per_block_hashes",
    )

    def __init__(self, request: Any) -> None:
        token_ids = request.prompt_token_ids
        assert token_ids is not None
        if not isinstance(token_ids, list):
            token_ids = token_ids.tolist()
        if request.prompt_is_token_ids is not None:
            # Match Request.__init__: zero out positions backed by prompt_embeds.
            token_ids = [
                t if is_tok else 0
                for t, is_tok in zip(token_ids, request.prompt_is_token_ids)
            ]
        self.block_hashes: list[Any] = []
        self.num_tokens = len(token_ids)
        self.mm_features = request.mm_features or []
        self._all_token_ids = token_ids
        self.all_token_ids = token_ids
        self.lora_request = request.lora_request
        self.cache_salt = request.cache_salt
        self.prompt_embeds = request.prompt_embeds
        self._prompt_embeds_per_block_hashes: dict[tuple[int, int], bytes] = {}


def build_prompt_block_hasher(cfg: Any) -> Callable[[Any], list[Any]]:
    """Build a prompt block hasher matching ``PrefixHashConfig`` without
    mutating process-global ``kv_cache_utils.NONE_HASH``."""
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import (
        BlockHash,
        generate_block_hash_extra_keys,
        generate_lookahead_block_hash_extra_keys,
        get_request_block_hasher,
        hash_block_tokens,
    )

    block_size = cfg.hash_block_size
    num_lookahead = cfg.num_lookahead_tokens
    hash_fn = get_hash_fn_by_name(cfg.hash_algo)
    root_hash = BlockHash(cfg.none_hash)
    tail_hasher = get_request_block_hasher(block_size, hash_fn, num_lookahead)

    def _hash_request(view: Any) -> list[Any]:
        # Mirrors the first-block logic of
        # vllm.v1.core.kv_cache_utils.get_request_block_hasher (pinned vLLM
        # v0.34.0), except block 0 uses cfg.none_hash instead of global
        # kv_cache_utils.NONE_HASH; remaining blocks delegate to tail_hasher.
        num_tokens = view.num_tokens - num_lookahead
        if block_size > num_tokens:
            return []
        if num_lookahead:
            hash_end = block_size + num_lookahead
            extra_keys, _ = generate_lookahead_block_hash_extra_keys(
                view, 0, block_size, hash_end, 0
            )
            if num_lookahead == 1:
                extra_keys = (extra_keys, view.all_token_ids[block_size])
            else:
                extra_keys = (
                    extra_keys,
                    *view.all_token_ids[block_size:hash_end],
                )
        else:
            extra_keys, _ = generate_block_hash_extra_keys(view, 0, block_size, 0)
        block0 = hash_block_tokens(
            hash_fn, root_hash, view._all_token_ids[:block_size], extra_keys
        )
        view.block_hashes = [block0]
        tail = tail_hasher(view)
        return [block0, *tail]

    return _hash_request


def maybe_attach_block_hashes(
    client: Any, request: Any, engine: bytes | None = None
) -> Any:
    """Populate ``request.block_hashes`` in the frontend when configured."""
    hashers = client.__dict__.get("_tpu_prompt_block_hashers")
    if not hashers:
        return request
    if engine is not None:
        hasher = hashers.get(engine)
    elif len(hashers) == 1:
        hasher = next(iter(hashers.values()))
    else:
        hasher = None
    if hasher is None:
        logger.warning_once(
            "%s: no frontend prompt block hasher for engine=%r "
            "(registered=%r); falling back to EngineCore hashing",
            FRONTEND_BLOCK_HASH_KEY,
            engine,
            tuple(sorted(hashers)),
        )
        return request
    if request.block_hashes is not None or request.prompt_token_ids is None:
        return request
    hashes = hasher(_FrontendHashView(request))
    msgspec = importlib.import_module("msgspec")
    return msgspec.structs.replace(request, block_hashes=hashes)


def patch_frontend_block_hash(vllm_config: Any = None) -> bool | None:
    """Install MPClient hooks when ``tpu_frontend_block_hash`` is enabled."""
    if not enabled(vllm_config):
        return False
    from vllm.v1.engine import EngineCoreReadyResponse, EngineCoreRequestType
    from vllm.v1.engine.core_client import (
        AsyncMPClient,
        MPClient,
        SyncMPClient,
    )

    if getattr(MPClient._apply_ready_response, _PATCH_FLAG, False):
        return None

    orig_apply = MPClient._apply_ready_response

    def _apply_ready(self: Any, payload: bytes) -> None:
        orig_apply(self, payload)
        if not payload or not enabled(self.vllm_config):
            return
        response = importlib.import_module("msgspec.msgpack").decode(
            payload, type=EngineCoreReadyResponse
        )
        cfg = response.prefix_hash_config
        if cfg is not None:
            engine_id = response.data_parallel_rank.to_bytes(2, "little")
            hashers = self.__dict__.setdefault("_tpu_prompt_block_hashers", {})
            hashers[engine_id] = build_prompt_block_hasher(cfg)
            logger.info(
                "tpu_frontend_block_hash engaged: prompt block hashes computed "
                "in frontend (dp_rank=%d, block_size=%d, algo=%s)",
                response.data_parallel_rank,
                cfg.hash_block_size,
                cfg.hash_algo,
            )

    setattr(_apply_ready, _PATCH_FLAG, True)
    _apply_ready.__dict__["__wrapped__"] = orig_apply
    MPClient._apply_ready_response = _apply_ready  # type: ignore[method-assign]

    orig_sync_send = SyncMPClient._send_input

    def sync_send_input(self: Any, request_type: Any, request: Any) -> Any:
        if request_type == EngineCoreRequestType.ADD:
            request = maybe_attach_block_hashes(
                self, request, engine=getattr(self, "core_engine", None)
            )
        return orig_sync_send(self, request_type, request)

    setattr(sync_send_input, _PATCH_FLAG, True)
    sync_send_input.__dict__["__wrapped__"] = orig_sync_send
    SyncMPClient._send_input = sync_send_input  # type: ignore[method-assign]

    orig_async_send = AsyncMPClient._send_input

    def async_send_input(
        self: Any,
        request_type: Any,
        request: Any,
        engine: bytes | None = None,
    ) -> Any:
        if request_type == EngineCoreRequestType.ADD:
            target = (
                engine if engine is not None else getattr(self, "core_engine", None)
            )
            request = maybe_attach_block_hashes(self, request, engine=target)
        return orig_async_send(self, request_type, request, engine)

    setattr(async_send_input, _PATCH_FLAG, True)
    async_send_input.__dict__["__wrapped__"] = orig_async_send
    AsyncMPClient._send_input = async_send_input  # type: ignore[method-assign]
    return None
