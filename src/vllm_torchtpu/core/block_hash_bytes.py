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
"""Prefix-cache block hashes over the token ids' bytes.

vLLM names each full block of a request by
``sha256(pickle.dumps((parent_hash, tuple(block_token_ids), extra_keys)))``.
With 256-token blocks and 100k-token prompts, the tuple copy and the pickle
cost about 10 µs per block in the engine core, before the request is queued.

This hasher packs the request's new full blocks once into a 32-bit buffer and
names a block without extra keys by ``sha256(parent_hash + block bytes)``.
Blocks with extra keys (multimodal, LoRA, cache salt, prompt embeddings) keep
vLLM's pickled form. Up to sha256 collisions, two blocks get equal hashes
exactly when their parent hash, token ids and extra keys are equal, as before,
so the prefix cache finds the same blocks; only the hash values differ. The
hashes stay inside one engine process, so the change applies only when no KV
connector or KV event publisher reads them, and only for vLLM's default
``sha256`` algorithm. It is installed in the engine-core process
(patch_registry's ``engine_core`` stage).
"""

import hashlib
from array import array
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.core import packed_prompt, packed_prompt_ids
from vllm_torchtpu.core.recent_prompts import RecentHashedPrompt, RecentHashedPrompts
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.request import Request

logger = init_logger(__name__)

_TOKEN_ID_BYTES = 4


def _is_plain(request: "Request") -> bool:
    return (
        not request.mm_features
        and not request.lora_request
        and request.prompt_embeds is None
    )


def _block_bytes(block_ids: list[int]) -> memoryview | None:
    """A block's ids as 32-bit bytes, or None for an id outside int32."""
    try:
        return memoryview(packed_prompt.pack(block_ids)).cast("B")
    except OverflowError:
        return None


def get_request_block_hasher(
    hash_block_size: int,
    caching_hash_fn: Callable[[Any], bytes],
) -> Callable[["Request"], list["BlockHash"]]:
    """A request block hasher that names plain blocks by their token bytes.

    The returned function gives the hashes of the request's full blocks that
    have none yet, in order: from block ``len(request.block_hashes)`` up to
    the last block ``request.num_tokens`` fills. Each hash chains on the hash
    before it; the first on ``request.block_hashes[-1]``, or on ``NONE_HASH``
    for a request's first block. A block without extra keys is named by
    ``sha256(parent + its token ids as 32-bit bytes)``; a block with extra
    keys (multimodal, LoRA, cache salt, prompt embeddings), or with an id
    outside int32, is hashed by vLLM's ``hash_block_tokens``. For a hash
    function other than ``sha256`` this returns vLLM's own hasher.

    The first call on a request packs its whole prompt, from its own token
    list ``request._all_token_ids`` rather than a copying slice of
    ``all_token_ids``, or takes the buffer the prompt arrived in
    (core/packed_prompt_ids.py). While the executor sends packed prompts
    (``packed_prompt.keeping()``) and that list is a copy of
    ``prompt_token_ids`` (not a mixed token/embeds prompt), the packed prompt
    stays on the request as ``packed_prompt.PACKED_PROMPT``. The bytes of an
    id below 2**31 are the same signed or unsigned.

    A first call on a request without extra keys takes the hashes of the
    blocks its tokens share with a recently hashed prompt from that prompt
    (core/recent_prompts.py) and hashes only the rest.
    """
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_utils import (
        BlockHash,
        generate_block_hash_extra_keys,
        get_mm_features_in_window,
        hash_block_tokens,
    )

    if caching_hash_fn is not sha256:
        return kv_cache_utils.get_request_block_hasher(hash_block_size, caching_hash_fn)

    block_bytes = hash_block_size * _TOKEN_ID_BYTES
    new_sha256 = hashlib.sha256
    recent = RecentHashedPrompts()

    def request_block_hasher(request: "Request") -> list[BlockHash]:
        start_token_idx = len(request.block_hashes) * hash_block_size
        num_tokens = request.num_tokens
        if start_token_idx + hash_block_size > num_tokens:
            return []
        num_new_blocks = (num_tokens - start_token_idx) // hash_block_size
        end_token_idx = start_token_idx + num_new_blocks * hash_block_size

        plain = _is_plain(request)
        curr_mm_idx = 0
        mm_features = request.mm_features
        if start_token_idx > 0 and mm_features:
            last_mm_pos = mm_features[-1].mm_position
            if last_mm_pos.offset + last_mm_pos.length > start_token_idx:
                curr_mm_idx, _ = get_mm_features_in_window(
                    mm_features, start_token_idx, start_token_idx + hash_block_size
                )

        all_token_ids = request._all_token_ids
        received = None
        if start_token_idx == 0:
            token_ids = all_token_ids
            received = packed_prompt_ids.received(request.prompt_token_ids)
            if received is not None and len(received) != len(token_ids):
                received = None
        else:
            token_ids = all_token_ids[start_token_idx:end_token_idx]
        ids: array | None = None
        try:
            ids = received if received is not None else packed_prompt.pack(token_ids)
        except OverflowError:
            packed = None
        else:
            if (
                start_token_idx == 0
                and request.num_output_tokens == 0
                # Set only after Request.__init__ hashes the prompt: a session
                # that hashes again from block 0 has prompt + outputs here.
                and not getattr(request, "resumable", False)
                and request.prompt_is_token_ids is None
                and packed_prompt.keeping()
            ):
                # Here the token list is a copy of prompt_token_ids.
                setattr(request, packed_prompt.PACKED_PROMPT, ids)
            packed = memoryview(ids).cast("B")

        # Without extra keys every block's hash chains on token bytes alone,
        # so a whole prompt's ids name its hashes.
        whole_prompt: array | None = (
            ids
            if packed is not None
            and start_token_idx == 0
            and plain
            and not request.cache_salt
            else None
        )
        base, shared = (
            recent.longest(whole_prompt) if whole_prompt is not None else (None, 0)
        )
        new_block_hashes: list[BlockHash] = (
            list(base.hashes[: shared // hash_block_size]) if base else []
        )
        if new_block_hashes:
            parent = new_block_hashes[-1]
        elif request.block_hashes:
            parent = request.block_hashes[-1]
        else:
            parent = kv_cache_utils.NONE_HASH
        for block in range(len(new_block_hashes), num_new_blocks):
            block_start = start_token_idx + block * hash_block_size
            if plain and block_start > 0:
                extra_keys = None
            else:
                extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                    request, block_start, block_start + hash_block_size, curr_mm_idx
                )
            offset = block * hash_block_size
            data = None
            if extra_keys is None:
                if packed is not None:
                    start = offset * _TOKEN_ID_BYTES
                    data = packed[start : start + block_bytes]
                else:
                    data = _block_bytes(token_ids[offset : offset + hash_block_size])
            if data is not None:
                digest = new_sha256(parent)
                digest.update(data)
                parent = BlockHash(digest.digest())
            else:
                parent = hash_block_tokens(
                    caching_hash_fn,
                    parent,
                    token_ids[offset : offset + hash_block_size],
                    extra_keys,
                )
            new_block_hashes.append(parent)
        if whole_prompt is not None:
            repeated = base if base is not None and shared == len(base.ids) else None
            recent.add(
                RecentHashedPrompt(whole_prompt, tuple(new_block_hashes)),
                replaces=repeated,
            )
        return new_block_hashes

    return request_block_hasher


def _hashes_leave_the_process(vllm_config: Any) -> bool:
    kv_events = vllm_config.kv_events_config
    return vllm_config.kv_transfer_config is not None or (
        kv_events is not None and kv_events.enable_kv_cache_events
    )


def install_byte_block_hasher() -> None:
    """Give each EngineCore the byte hasher when its hashes stay in the process."""
    from vllm.utils.hashing import sha256
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_block_hash_bytes_patch", False):
        return
    original_init = EngineCore.__init__

    def init_with_byte_hasher(self, vllm_config, *args, **kwargs):
        original_init(self, vllm_config, *args, **kwargs)
        hasher = self.request_block_hasher
        if hasher is None:
            return
        if _hashes_leave_the_process(vllm_config):
            logger.info_once(
                "Kept vLLM's prefix-cache block hasher, because a KV connector "
                "or KV events read the block hashes."
            )
            return
        arguments = _hasher_arguments(hasher)
        if arguments is None:
            logger.warning(
                "Kept vLLM's prefix-cache block hasher, because "
                "its closure no longer holds hash_block_size and caching_hash_fn."
            )
            return
        hash_block_size, caching_hash_fn = arguments
        if caching_hash_fn is not sha256:
            logger.info_once(
                "Kept vLLM's prefix-cache block hasher, because the prefix-cache "
                "hash algorithm is not sha256."
            )
            return
        self.request_block_hasher = get_request_block_hasher(
            hash_block_size, caching_hash_fn
        )
        logger.info(
            "Prefix-cache block hashes over token bytes, %d tokens per block.",
            hash_block_size,
        )

    EngineCore.__init__ = init_with_byte_hasher
    EngineCore._tpu_block_hash_bytes_patch = True
    logger.info("Applied TPU patch: prefix-cache block hashes over token bytes.")


def _hasher_arguments(
    hasher: Callable,
) -> tuple[int, Callable[[Any], bytes]] | None:
    """Read (hash_block_size, caching_hash_fn) from vLLM's hasher closure."""
    code = hasher.__code__
    cells = dict(zip(code.co_freevars, hasher.__closure__ or ()))
    if "hash_block_size" not in cells or "caching_hash_fn" not in cells:
        return None
    return cells["hash_block_size"].cell_contents, cells[
        "caching_hash_fn"
    ].cell_contents
