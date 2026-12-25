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
    """Build vLLM's prompt block hasher matching ``PrefixHashConfig``."""
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher

    hash_fn = get_hash_fn_by_name(cfg.hash_algo)
    # Match EngineCore's root hash instead of calling init_none_hash(), which
    # derives a process-local random seed when PYTHONHASHSEED is unset.
    kv_cache_utils.NONE_HASH = cfg.none_hash
    return get_request_block_hasher(
        cfg.hash_block_size,
        hash_fn,
        cfg.num_lookahead_tokens,
    )


def maybe_attach_block_hashes(client: Any, request: Any) -> Any:
    """Populate ``request.block_hashes`` in the frontend when configured."""
    hasher = client.__dict__.get("_tpu_prompt_block_hasher")
    if (
        hasher is None
        or request.block_hashes is not None
        or request.prompt_token_ids is None
    ):
        return request
    hashes = hasher(_FrontendHashView(request))
    msgspec = importlib.import_module("msgspec")
    return msgspec.structs.replace(request, block_hashes=hashes)


def patch_frontend_block_hash(vllm_config: Any = None) -> bool | None:
    """Install MPClient hooks when ``tpu_frontend_block_hash`` is enabled."""
    if not enabled(vllm_config):
        return False
    from vllm.v1.engine import EngineCoreReadyResponse
    from vllm.v1.engine.core_client import (
        AsyncMPClient,
        DPAsyncMPClient,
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
            self.__dict__["_tpu_prompt_block_hasher"] = build_prompt_block_hasher(cfg)
            logger.info(
                "tpu_frontend_block_hash engaged: prompt block hashes computed "
                "in frontend (block_size=%d, algo=%s)",
                cfg.hash_block_size,
                cfg.hash_algo,
            )

    setattr(_apply_ready, _PATCH_FLAG, True)
    _apply_ready.__dict__["__wrapped__"] = orig_apply
    MPClient._apply_ready_response = _apply_ready  # type: ignore[method-assign]

    orig_sync_add = SyncMPClient.add_request

    def sync_add_request(self: Any, request: Any) -> None:
        orig_sync_add(self, maybe_attach_block_hashes(self, request))

    setattr(sync_add_request, _PATCH_FLAG, True)
    sync_add_request.__dict__["__wrapped__"] = orig_sync_add
    SyncMPClient.add_request = sync_add_request  # type: ignore[method-assign]

    for cls in (AsyncMPClient, DPAsyncMPClient):
        orig_async_add = cls.add_request_async

        def _make_async(orig: Any) -> Any:
            async def async_add_request(self: Any, request: Any) -> None:
                await orig(self, maybe_attach_block_hashes(self, request))

            setattr(async_add_request, _PATCH_FLAG, True)
            async_add_request.__dict__["__wrapped__"] = orig
            return async_add_request

        wrapped_async = _make_async(orig_async_add)
        cls.add_request_async = wrapped_async  # type: ignore[method-assign]
    return None
