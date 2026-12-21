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
"""Prefix-cache block hashes as one running SHA-256 over the prompt
(``VLLM_TPU_INCREMENTAL_BLOCK_HASH=1``).

vLLM hashes every ``hash_block_size`` tokens as
``hash((parent_hash, tuple(block_tokens), extra_keys))``: one pickle and one
SHA-256 per block, in Python, while the engine core's input thread builds the
request. With DeepSeek-V4.1's 64-token sliding-window groups the hash block is
64 tokens, so a 130k-token prompt costs about 2,000 of them, ~10 ms during
which the input thread holds the GIL in 5 ms turns (the interpreter's switch
interval) against the engine loop that DP lockstep waits for.

With the variable set, a request without extra hash keys (no multimodal
inputs, LoRA, cache salt or prompt embeddings) packs its token ids as int32
and feeds them to one SHA-256 seeded with vLLM's ``NONE_HASH``; block i's hash
is that digest after its last token. Like vLLM's chain, each hash fingerprints
the whole prefix ending at its boundary, which is all the KV cache manager
relies on (``BlockHashListWithBlockSize``), so every prefix-cache lookup finds
the same hits. The thread releases the GIL every few hundred microseconds of
this work, and the packed prompt is handed to the executor's prompt packing
(``executors/prompt_packing.py``), which then skips its own copy. A request
with extra keys keeps vLLM's hasher. The hashes differ from vLLM's: an
external store keyed by block hashes and shared with engines that run vLLM's
hasher does not see their entries; KV cache events publish these hashes, so a
router that recomputes vLLM's chain from token ids does not match them; and
``--prefix-caching-hash-algo`` applies only to requests with extra keys
(the others always use SHA-256). The two schemes never agree, so a request
with extra keys no longer shares leading blocks with a plain request of the
same leading tokens, as it does under vLLM's chain alone.
"""

from __future__ import annotations

import hashlib
import threading
import time
from array import array
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from vllm_torchtpu import envs
from vllm_torchtpu.executors import prompt_packing
from vllm_torchtpu.executors.prompt_packing import pack_tokens
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Request attribute holding (blocks hashed, running SHA-256 after them).
_STATE = "_tpu_prefix_hash_state"
# Blocks hashed between GIL releases (~0.3 ms of work): each release lets a
# waiting engine loop run instead of waiting out the interpreter's switch
# interval.
_YIELD_BLOCKS = 128


def _has_extra_keys(request: Request) -> bool:
    """Whether vLLM would add extra keys to some block of this request
    (``generate_block_hash_extra_keys``)."""
    return bool(
        request.mm_features
        or request.lora_request is not None
        or request.cache_salt
        or request.prompt_embeds is not None
    )


def make_request_block_hasher(
    hash_block_size: int,
    vllm_hasher: Callable[[Request], list[BlockHash]],
) -> Callable[[Request], list[BlockHash]]:
    """A drop-in for ``get_request_block_hasher(hash_block_size, ...)``'s
    result; ``vllm_hasher`` hashes the requests that carry extra keys.
    Call after vLLM's ``init_none_hash``."""
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_utils import BlockHash

    seed = bytes(kv_cache_utils.NONE_HASH)
    block_bytes = hash_block_size * array("i").itemsize

    def request_block_hasher(request: Request) -> list[BlockHash]:
        hashed = len(request.block_hashes)
        start = hashed * hash_block_size
        end = request.num_tokens // hash_block_size * hash_block_size
        if end <= start:
            return []
        if _has_extra_keys(request):
            return vllm_hasher(request)
        state = getattr(request, _STATE, None)
        # A request's first hashing runs in Request.__init__, in the engine
        # core's input thread: only there is the GIL released, never on the
        # loop (a resumable session's Request may be built there).
        building = (
            state is None
            and start == 0
            and request.num_output_tokens == 0
            and threading.current_thread() is not threading.main_thread()
        )
        if state is not None and state[0] == hashed:
            running = state[1]
        else:
            # First call, or block_hashes was truncated since the last one.
            running = hashlib.sha256(seed)
            if start:
                running.update(pack_tokens(request.all_token_ids[:start]))
        if building:
            packed_prompt = prompt_packing.take_packed(request.prompt_token_ids)
            if packed_prompt is None:
                packed_prompt = pack_tokens(request.prompt_token_ids, release_gil=True)
            if prompt_packing.prompts_packed():
                # The executor sends this same array (install_prompt_prepack).
                request._tpu_packed_prompt = packed_prompt
            packed = memoryview(packed_prompt)[:end].cast("B")
        else:
            packed = memoryview(pack_tokens(request.all_token_ids[start:end])).cast("B")
        new_hashes = []
        for i, offset in enumerate(range(0, len(packed), block_bytes), 1):
            running.update(packed[offset : offset + block_bytes])
            new_hashes.append(BlockHash(running.copy().digest()))
            if building and i % _YIELD_BLOCKS == 0:
                time.sleep(0)
        setattr(request, _STATE, (hashed + len(new_hashes), running))
        return new_hashes

    return request_block_hasher


def install_if_enabled() -> None:
    """Make the engine core build its request block hasher here.

    ``EngineCore.__init__`` calls ``get_request_block_hasher`` through the
    name ``vllm.v1.engine.core`` imported; vLLM has no setting that selects
    the hashing scheme, only the hash function inside its per-block chain.
    """
    if not envs.VLLM_TPU_INCREMENTAL_BLOCK_HASH:
        return
    from vllm.v1.engine import core

    if getattr(core.get_request_block_hasher, "_tpu_incremental", False):
        return
    vllm_get_hasher = core.get_request_block_hasher

    def get_request_block_hasher(
        hash_block_size: int, caching_hash_fn: Callable[[Any], bytes]
    ) -> Callable[[Request], list[BlockHash]]:
        logger.info(
            "VLLM_TPU_INCREMENTAL_BLOCK_HASH: one running SHA-256 per request, "
            "%d-token blocks (prefix_caching_hash_algo applies only to requests "
            "with extra hash keys)",
            hash_block_size,
        )
        return make_request_block_hasher(
            hash_block_size, vllm_get_hasher(hash_block_size, caching_hash_fn)
        )

    get_request_block_hasher._tpu_incremental = True  # type: ignore[attr-defined]
    core.get_request_block_hasher = get_request_block_hasher
