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
"""Cache-aware data-parallel routing for ``DPLBAsyncMPClient``."""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import BlockHash, hash_block_tokens, init_none_hash

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

logger = init_logger(__name__)

_PATCH_MARKER = "_tpu_dp_cache_aware_routing_patch"
_ROUTER_ATTR = "_tpu_dp_cache_aware_router"

# Bounds per-rank LRU memory to a few MB while tracking >16M tokens at
# block_size=256 (higher than a single DP rank's HBM KV cache).
_MAX_BLOCKS_PER_RANK = 65536
# Matches upstream DPLBAsyncMPClient's KV-pressure penalty
# (waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)), scaled to token units so
# KV-saturated queuing ranks spill over instead of evicting warm prefixes.
_KV_PRESSURE_THRESHOLD = 0.5
_KV_PRESSURE_PENALTY_FACTOR = 6.0
# Imbalance guard, following sglang's cache-aware router: when per-rank
# in-flight request counts (waiting + running) differ by more than
# _BALANCE_ABS_THRESHOLD requests *and* the busiest rank has more than
# _BALANCE_REL_THRESHOLD x the idlest rank's requests, prefix affinity is
# ignored and the request goes to the least-loaded rank. The token-denominated
# load above does not see decode work, so without this a long shared prefix can
# pin all traffic to one warm rank while the others sit idle. 32 is sglang's
# default absolute threshold; the relative threshold keeps uniformly high load
# from triggering rebalancing.
_BALANCE_ABS_THRESHOLD = 32
_BALANCE_REL_THRESHOLD = 1.5


def _get_block_hashes(
    request: "EngineCoreRequest",
    block_size: int,
    hash_fn: Callable[[Any], bytes],
) -> list[BlockHash]:
    if request.block_hashes:
        return list(request.block_hashes)

    tokens = request.prompt_token_ids
    if tokens is None or block_size <= 0:
        return []
    num_blocks = len(tokens) // block_size
    if num_blocks == 0:
        return []

    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()

    lora_id = (
        request.lora_request.lora_int_id if request.lora_request is not None else None
    )
    extra_keys: tuple[Any, ...] | None = None
    if request.cache_salt is not None or lora_id is not None:
        extra_keys = (request.cache_salt, lora_id)

    parent: BlockHash | None = None
    hashes: list[BlockHash] = []
    for i in range(num_blocks):
        start = i * block_size
        parent = hash_block_tokens(
            hash_fn,
            parent,
            tokens[start : start + block_size],
            extra_keys if i == 0 else None,
        )
        hashes.append(parent)
    return hashes


class CacheAwareDPRouter:
    def __init__(
        self,
        num_engines: int,
        block_size: int,
        hash_fn: Callable[[Any], bytes],
        max_blocks_per_rank: int = _MAX_BLOCKS_PER_RANK,
    ) -> None:
        if "NONE_HASH" not in kv_cache_utils.__dict__:
            init_none_hash(hash_fn)
        self.block_size = max(1, int(block_size))
        self.hash_fn = hash_fn
        self.max_blocks_per_rank = max(1, int(max_blocks_per_rank))
        self.rank_caches: list[OrderedDict[BlockHash, None]] = [
            OrderedDict() for _ in range(num_engines)
        ]
        self.pending_prefill_tokens: list[int] = [0] * num_engines
        self._pending_reqs: dict[str, tuple[int, int]] = {}

    def ensure_num_engines(self, num_engines: int) -> None:
        while len(self.rank_caches) < num_engines:
            self.rank_caches.append(OrderedDict())
            self.pending_prefill_tokens.append(0)
        del self.rank_caches[num_engines:]
        del self.pending_prefill_tokens[num_engines:]

    def probe_cached_tokens(self, rank: int, block_hashes: Sequence[BlockHash]) -> int:
        if not block_hashes or rank >= len(self.rank_caches):
            return 0
        cache = self.rank_caches[rank]
        matched = 0
        for h in block_hashes:
            if h not in cache:
                break
            matched += 1
        return matched * self.block_size

    def select_rank(
        self,
        client: "DPLBAsyncMPClient",
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
    ) -> tuple[int, int]:
        counts = client.lb_engines
        num_engines = len(counts)
        best: tuple[tuple[int, float, int], int, int] | None = None

        eff_inflight = [
            max(
                client.client_count * client.engine_inflight[client.core_engines[idx]],
                counts[idx][0] + counts[idx][1],
            )
            for idx in range(num_engines)
        ]
        max_load, min_load = max(eff_inflight), min(eff_inflight)
        imbalanced = (
            max_load - min_load > _BALANCE_ABS_THRESHOLD
            and max_load > min_load * _BALANCE_REL_THRESHOLD
        )

        for i in range(num_engines):
            idx = (client.eng_start_index + i) % num_engines
            waiting, _, kv_usage = counts[idx]
            uncached = max(0, num_tokens - self.probe_cached_tokens(idx, block_hashes))
            if imbalanced:
                key = (eff_inflight[idx], 0, i)
            else:
                load = self.pending_prefill_tokens[idx] + uncached
                if waiting and kv_usage > _KV_PRESSURE_THRESHOLD:
                    load += int(
                        waiting
                        * _KV_PRESSURE_PENALTY_FACTOR
                        * (kv_usage - _KV_PRESSURE_THRESHOLD)
                        * max(num_tokens, self.block_size)
                    )
                key = (load, eff_inflight[idx], i)
            if best is None or key < best[0]:
                best = (key, idx, uncached)

        assert best is not None
        _, eng_index, uncached = best
        counts[eng_index][0] += client.client_count
        client.eng_start_index = (client.eng_start_index + 1) % num_engines
        return eng_index, uncached

    def record_dispatch(
        self,
        rank: int,
        request_id: str,
        block_hashes: Sequence[BlockHash],
        uncached_tokens: int,
    ) -> None:
        if rank >= len(self.rank_caches):
            return
        cache = self.rank_caches[rank]
        # Touch suffix -> prefix so the chain head ends up most recently used
        # and eviction drops tail blocks first. This mirrors the engine's
        # BlockPool (blocks are freed in reverse order) and keeps
        # probe_cached_tokens, which stops at the first miss, from losing a
        # whole chain when only its head is evicted.
        for h in reversed(block_hashes):
            if h in cache:
                cache.move_to_end(h)
            else:
                cache[h] = None
        while len(cache) > self.max_blocks_per_rank:
            cache.popitem(last=False)
        if uncached_tokens > 0:
            self.release_prefill(request_id)
            self._pending_reqs[request_id] = (rank, uncached_tokens)
            self.pending_prefill_tokens[rank] += uncached_tokens

    def release_prefill(self, request_id: str) -> None:
        entry = self._pending_reqs.pop(request_id, None)
        if entry is not None and entry[0] < len(self.pending_prefill_tokens):
            self.pending_prefill_tokens[entry[0]] = max(
                0, self.pending_prefill_tokens[entry[0]] - entry[1]
            )

    def reset_prefix_cache(self, reset_running_requests: bool = False) -> None:
        for cache in self.rank_caches:
            cache.clear()
        if reset_running_requests:
            self.clear_pending_prefills()

    def clear_pending_prefills(self) -> None:
        self._pending_reqs.clear()
        self.pending_prefill_tokens[:] = [0] * len(self.pending_prefill_tokens)


def _get_router(client: "DPLBAsyncMPClient") -> CacheAwareDPRouter | None:
    if not envs.TPU_DP_CACHE_AWARE_ROUTING:
        return None
    cache_cfg = client.vllm_config.cache_config
    if not cache_cfg.enable_prefix_caching:
        logger.warning_once(
            "TPU_DP_CACHE_AWARE_ROUTING=1 has no effect because "
            "enable_prefix_caching=False; falling back to upstream DP routing."
        )
        return None
    if client.client_count > 1:
        raise ValueError(
            "TPU_DP_CACHE_AWARE_ROUTING requires a single client / API server "
            f"process (got client_count={client.client_count}); pass "
            "--api-server-count 1 or disable TPU_DP_CACHE_AWARE_ROUTING."
        )
    router: CacheAwareDPRouter | None = client.__dict__.get(_ROUTER_ATTR)
    if router is None:
        router = CacheAwareDPRouter(
            len(client.core_engines),
            cache_cfg.block_size,
            get_hash_fn_by_name(cache_cfg.prefix_caching_hash_algo),
        )
        client.__dict__[_ROUTER_ATTR] = router
    else:
        router.ensure_num_engines(len(client.core_engines))
    return router


def patch_dplb_cache_aware_routing() -> None:
    if not envs.TPU_DP_CACHE_AWARE_ROUTING:
        return

    from vllm.v1.engine import core_client

    cls = core_client.DPLBAsyncMPClient
    if cls.__dict__.get(_PATCH_MARKER, False):
        return

    orig_init = cls.__init__
    orig_get_engine = cls.get_core_engine_for_request
    orig_process_outputs = cls.process_engine_outputs
    orig_abort = cls.abort_requests_async
    orig_reset = cls.reset_prefix_cache_async
    orig_pause = cls.pause_generation_async
    orig_sleep = cls.sleep_async
    get_late = core_client.get_late_interaction_engine_index

    @wraps(orig_init)
    def __init__(self: "DPLBAsyncMPClient", *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        _get_router(self)

    @wraps(orig_get_engine)
    def get_core_engine_for_request(
        self: "DPLBAsyncMPClient", request: "EngineCoreRequest"
    ) -> Any:
        router = _get_router(self)
        tokens = request.prompt_token_ids
        if (
            router is None
            or tokens is None
            or len(tokens) == 0
            or request.request_id in self.reqs_in_flight
            or (
                request.data_parallel_rank is None
                and get_late(request.pooling_params, len(self.core_engines)) is not None
            )
        ):
            return orig_get_engine(self, request)

        hashes = _get_block_hashes(request, router.block_size, router.hash_fn)
        num_tokens = len(tokens)

        if request.data_parallel_rank is not None:
            rank = request.data_parallel_rank
            uncached = max(0, num_tokens - router.probe_cached_tokens(rank, hashes))
            chosen = orig_get_engine(self, request)
        else:
            rank, uncached = router.select_rank(self, num_tokens, hashes)
            request.data_parallel_rank = rank
            try:
                chosen = orig_get_engine(self, request)
            finally:
                request.data_parallel_rank = None

        router.record_dispatch(rank, request.request_id, hashes, uncached)
        return chosen

    @staticmethod
    @wraps(orig_process_outputs)
    async def process_engine_outputs(
        self: "DPLBAsyncMPClient", outputs: "EngineCoreOutputs"
    ) -> None:
        await orig_process_outputs(self, outputs)
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is None:
            return
        for out in outputs.outputs or ():
            router.release_prefill(out.request_id)
        for req_id in outputs.finished_requests or ():
            router.release_prefill(req_id)

    @wraps(orig_abort)
    async def abort_requests_async(
        self: "DPLBAsyncMPClient", request_ids: list[str]
    ) -> None:
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is not None:
            for req_id in request_ids or ():
                router.release_prefill(req_id)
        await orig_abort(self, request_ids)

    @wraps(orig_reset)
    async def reset_prefix_cache_async(
        self: "DPLBAsyncMPClient",
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> bool:
        ok = await orig_reset(
            self,
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        )
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is not None and ok:
            router.reset_prefix_cache(reset_running_requests=reset_running_requests)
        return ok

    @wraps(orig_pause)
    async def pause_generation_async(
        self: "DPLBAsyncMPClient",
        mode: Any = "abort",
        clear_cache: bool = True,
    ) -> None:
        await orig_pause(self, mode=mode, clear_cache=clear_cache)
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is None:
            return
        if clear_cache:
            router.reset_prefix_cache(reset_running_requests=(mode == "abort"))
        elif mode == "abort":
            router.clear_pending_prefills()

    @wraps(orig_sleep)
    async def sleep_async(
        self: "DPLBAsyncMPClient",
        level: int = 1,
        mode: Any = "abort",
        reset_connector: bool = True,
    ) -> None:
        await orig_sleep(self, level=level, mode=mode, reset_connector=reset_connector)
        router: CacheAwareDPRouter | None = self.__dict__.get(_ROUTER_ATTR)
        if router is not None:
            router.reset_prefix_cache(reset_running_requests=(mode == "abort"))

    cls.__init__ = __init__
    cls.get_core_engine_for_request = get_core_engine_for_request
    cls.process_engine_outputs = process_engine_outputs
    cls.abort_requests_async = abort_requests_async
    cls.reset_prefix_cache_async = reset_prefix_cache_async
    cls.pause_generation_async = pause_generation_async
    cls.sleep_async = sleep_async
    setattr(cls, _PATCH_MARKER, True)
    logger.info("Applied TPU patch: cache-aware DP routing on DPLBAsyncMPClient.")
