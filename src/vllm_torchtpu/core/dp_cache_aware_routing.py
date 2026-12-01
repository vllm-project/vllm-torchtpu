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
"""Cache-aware data-parallel request routing for ``DPLBAsyncMPClient``.

Upstream vLLM's ``DPLBAsyncMPClient.get_core_engine_for_request`` routes purely
by request counts and KV pressure, rotating the tie-break index on every
request. In multi-turn / agentic workloads with ``data_parallel_size > 1``,
successive turns of the same conversation scatter across DP ranks and miss
their prefix KV cache.

This module patches ``DPLBAsyncMPClient`` with a lightweight, approximate
prefix-cache + pending-prefill-load router modeled after tpu-inference's
``DPScheduler`` (PR #3315):

    load(r) = pending_prefill_tokens[r] + (num_tokens - cached_tokens[r])
    rank    = argmin (load(r), effective_inflight[r], scan_offset)

Each rank maintains an LRU-bounded set of chained block hashes observed from
routed requests. Pending prefill tokens are added on dispatch and released as
soon as the request produces its first output token, finishes, or is aborted.
Explicit ``request.data_parallel_rank`` assignments (e.g. from
``X-data-parallel-rank`` or an external router) are always honored and still
update the rank's prefix index.

Controlled by ``TPU_DP_CACHE_AWARE_ROUTING`` (default ``True`` when prefix
caching is enabled) and ``TPU_DP_CACHE_MAX_BLOCKS_PER_RANK`` (default 65536).
"""

from collections import OrderedDict
from collections.abc import Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

logger = init_logger(__name__)

_PATCH_MARKER = "_tpu_dp_cache_aware_routing_patch"
_ROUTER_ATTR = "_tpu_dp_cache_aware_router"


def _compute_block_hashes(
    prompt_token_ids: Sequence[int] | np.ndarray | None,
    block_size: int,
    cache_salt: str | None = None,
    lora_int_id: int | None = None,
) -> list[int]:
    """Compute chained block hashes over full ``block_size``-token prefix blocks."""
    if prompt_token_ids is None or block_size <= 0:
        return []
    num_tokens = len(prompt_token_ids)
    num_blocks = num_tokens // block_size
    if num_blocks == 0:
        return []

    prev_hash = hash((cache_salt, lora_int_id))
    hashes: list[int] = []

    arr = np.asarray(prompt_token_ids[: num_blocks * block_size], dtype=np.int32)
    raw = memoryview(arr.tobytes())
    stride = block_size * 4
    for i in range(num_blocks):
        chunk = raw[i * stride : (i + 1) * stride]
        prev_hash = hash((prev_hash, chunk))
        hashes.append(prev_hash)

    return hashes


class CacheAwareDPRouter:
    """Client-side approximate prefix index and pending-prefill tracker."""

    def __init__(
        self,
        num_engines: int,
        block_size: int,
        max_blocks_per_rank: int = 65536,
    ) -> None:
        self.block_size = max(1, int(block_size))
        self.max_blocks_per_rank = max(1, int(max_blocks_per_rank))
        self.rank_caches: list[OrderedDict[int, None]] = [
            OrderedDict() for _ in range(num_engines)
        ]
        self.pending_prefill_tokens: list[int] = [0] * num_engines
        # request_id -> (eng_index, uncached_tokens) while prefill is pending.
        self._pending_reqs: dict[str, tuple[int, int]] = {}

    def ensure_num_engines(self, num_engines: int) -> None:
        """Keep per-rank state aligned with the engine list (e.g. Elastic EP)."""
        cur = len(self.rank_caches)
        if cur < num_engines:
            for _ in range(num_engines - cur):
                self.rank_caches.append(OrderedDict())
                self.pending_prefill_tokens.append(0)
        elif cur > num_engines:
            del self.rank_caches[num_engines:]
            del self.pending_prefill_tokens[num_engines:]

    def probe_cached_tokens(self, eng_index: int, block_hashes: list[int]) -> int:
        """Return contiguous prefix tokens estimated to be cached on ``eng_index``."""
        if not block_hashes or eng_index >= len(self.rank_caches):
            return 0
        cache = self.rank_caches[eng_index]
        matched = 0
        for h in block_hashes:
            if h in cache:
                matched += 1
            else:
                break
        return matched * self.block_size

    def record_dispatch(
        self,
        eng_index: int,
        request_id: str,
        block_hashes: list[int],
        uncached_tokens: int,
    ) -> None:
        """Record prefix blocks and pending prefill tokens for a routed request."""
        if eng_index >= len(self.rank_caches):
            return
        cache = self.rank_caches[eng_index]
        max_blocks = self.max_blocks_per_rank
        for h in block_hashes:
            if h in cache:
                cache.move_to_end(h)
            else:
                cache[h] = None
                if len(cache) > max_blocks:
                    cache.popitem(last=False)

        if uncached_tokens > 0:
            prev = self._pending_reqs.pop(request_id, None)
            if prev is not None:
                prev_idx, prev_toks = prev
                if prev_idx < len(self.pending_prefill_tokens):
                    self.pending_prefill_tokens[prev_idx] = max(
                        0, self.pending_prefill_tokens[prev_idx] - prev_toks
                    )
            self._pending_reqs[request_id] = (eng_index, uncached_tokens)
            self.pending_prefill_tokens[eng_index] += uncached_tokens

    def release_prefill(self, request_id: str) -> None:
        """Release pending prefill tokens once prefill finishes or is aborted."""
        entry = self._pending_reqs.pop(request_id, None)
        if entry is None:
            return
        eng_index, toks = entry
        if eng_index < len(self.pending_prefill_tokens):
            self.pending_prefill_tokens[eng_index] = max(
                0, self.pending_prefill_tokens[eng_index] - toks
            )

    def reset_prefix_cache(self, reset_running_requests: bool = False) -> None:
        """Clear tracked prefix blocks after an engine-wide prefix cache reset."""
        for cache in self.rank_caches:
            cache.clear()
        if reset_running_requests:
            self._pending_reqs.clear()
            for i in range(len(self.pending_prefill_tokens)):
                self.pending_prefill_tokens[i] = 0


def _get_or_create_router(client: "DPLBAsyncMPClient") -> CacheAwareDPRouter | None:
    """Return the per-client router when enabled and prefix caching is active."""
    if not envs.TPU_DP_CACHE_AWARE_ROUTING:
        return None
    vllm_config = getattr(client, "vllm_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None and not getattr(
        cache_config, "enable_prefix_caching", True
    ):
        return None

    router: CacheAwareDPRouter | None = client.__dict__.get(_ROUTER_ATTR)
    num_engines = len(client.core_engines)
    if router is None:
        block_size = getattr(cache_config, "block_size", None) or 16
        router = CacheAwareDPRouter(
            num_engines=num_engines,
            block_size=block_size,
            max_blocks_per_rank=envs.TPU_DP_CACHE_MAX_BLOCKS_PER_RANK,
        )
        client.__dict__[_ROUTER_ATTR] = router
    else:
        router.ensure_num_engines(num_engines)
    return router


def _lora_id_for_request(request: "EngineCoreRequest") -> int | None:
    lora_req = getattr(request, "lora_request", None)
    return getattr(lora_req, "lora_int_id", None) if lora_req is not None else None


def patch_dplb_cache_aware_routing() -> None:
    """Patch ``DPLBAsyncMPClient`` with cache- and load-aware DP routing."""
    from vllm.v1.engine import core_client

    cls = core_client.DPLBAsyncMPClient
    if cls.__dict__.get(_PATCH_MARKER, False):
        return

    original_get_engine = cls.get_core_engine_for_request
    original_process_outputs = cls.process_engine_outputs
    original_abort = cls.abort_requests_async
    original_reset_prefix_cache = cls.reset_prefix_cache_async
    get_late_interaction = getattr(
        core_client, "get_late_interaction_engine_index", None
    )

    @wraps(original_get_engine)
    def get_core_engine_for_request(
        self: "DPLBAsyncMPClient", request: "EngineCoreRequest"
    ) -> Any:
        router = _get_or_create_router(self)
        if router is None:
            return original_get_engine(self, request)

        if request.resumable:
            self.streaming_reqs.add(request.request_id)
        else:
            self.streaming_reqs.discard(request.request_id)

        if (engine := self.reqs_in_flight.get(request.request_id)) is not None:
            return engine

        prompt_token_ids = getattr(request, "prompt_token_ids", None)
        num_tokens = len(prompt_token_ids) if prompt_token_ids is not None else 0
        block_hashes = _compute_block_hashes(
            prompt_token_ids,
            router.block_size,
            cache_salt=getattr(request, "cache_salt", None),
            lora_int_id=_lora_id_for_request(request),
        )

        eng_index = request.data_parallel_rank
        if eng_index is None and get_late_interaction is not None:
            eng_index = get_late_interaction(
                request.pooling_params, len(self.core_engines)
            )

        if eng_index is None:
            if num_tokens == 0:
                return original_get_engine(self, request)

            current_counts = self.lb_engines
            num_engines = len(current_counts)
            best_key: tuple[int, float, int] | None = None
            eng_index = 0
            best_uncached = num_tokens

            for i in range(num_engines):
                idx = (self.eng_start_index + i) % num_engines
                waiting, running, kv_cache_usage = current_counts[idx]
                inflight = self.engine_inflight[self.core_engines[idx]]
                effective_inflight: float = max(
                    self.client_count * inflight, waiting + running
                )

                cached = router.probe_cached_tokens(idx, block_hashes)
                uncached = max(0, num_tokens - cached)
                load = router.pending_prefill_tokens[idx] + uncached
                if waiting and kv_cache_usage > 0.5:
                    # Penalize KV-saturated queuing ranks so new requests spill
                    # over instead of thrashing an evicting prefix cache.
                    load += int(
                        waiting
                        * 6.0
                        * (kv_cache_usage - 0.5)
                        * max(num_tokens, router.block_size)
                    )

                key = (load, effective_inflight, i)
                if best_key is None or key < best_key:
                    best_key = key
                    eng_index = idx
                    best_uncached = uncached

            current_counts[eng_index][0] += self.client_count
            self.eng_start_index = (self.eng_start_index + 1) % num_engines
            chosen_uncached = best_uncached
        else:
            cached = router.probe_cached_tokens(eng_index, block_hashes)
            chosen_uncached = max(0, num_tokens - cached)

        router.record_dispatch(
            eng_index, request.request_id, block_hashes, chosen_uncached
        )
        chosen_engine = self.core_engines[eng_index]
        self.reqs_in_flight[request.request_id] = chosen_engine
        self.engine_inflight[chosen_engine] += 1
        return chosen_engine

    @staticmethod
    @wraps(original_process_outputs)
    async def process_engine_outputs(
        self: "DPLBAsyncMPClient", outputs: "EngineCoreOutputs"
    ) -> None:
        await original_process_outputs(self, outputs)
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is None:
            return
        if outputs.outputs:
            for out in outputs.outputs:
                router.release_prefill(out.request_id)
        if outputs.finished_requests:
            for req_id in outputs.finished_requests:
                router.release_prefill(req_id)

    @wraps(original_abort)
    async def abort_requests_async(
        self: "DPLBAsyncMPClient", request_ids: list[str]
    ) -> None:
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is not None and request_ids:
            for req_id in request_ids:
                router.release_prefill(req_id)
        await original_abort(self, request_ids)

    @wraps(original_reset_prefix_cache)
    async def reset_prefix_cache_async(
        self: "DPLBAsyncMPClient",
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> bool:
        result = await original_reset_prefix_cache(
            self,
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        )
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is not None and result:
            router.reset_prefix_cache(reset_running_requests=reset_running_requests)
        return result

    cls.get_core_engine_for_request = get_core_engine_for_request
    cls.process_engine_outputs = process_engine_outputs
    cls.abort_requests_async = abort_requests_async
    cls.reset_prefix_cache_async = reset_prefix_cache_async
    setattr(cls, _PATCH_MARKER, True)
    logger.info("Applied TPU patch: cache-aware DP routing on DPLBAsyncMPClient.")
