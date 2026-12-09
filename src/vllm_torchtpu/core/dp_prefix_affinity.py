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
"""Prefix-aware engine choice for vLLM's data-parallel front end.

Each data-parallel engine keeps its own prefix cache. vLLM's load balancer
(DPLBAsyncMPClient.get_core_engine_for_request) picks the least loaded
engine and never asks which engine already holds the prompt's prefix, so a
conversation's next turn often lands on an engine that recomputes the whole
conversation so far.

With VLLM_TPU_DP_PREFIX_AFFINITY=1 the front end remembers, for every
CHUNK_TOKENS boundary of each prompt it routes, which engines took that prefix
(a chained hash of the token ids up to the boundary, in a bounded LRU table).
A new request goes to the least loaded engine among those holding its deepest
remembered boundary, unless that engine's load score exceeds the least loaded
engine's by more than LOAD_MARGIN requests. The stock choice decides when
that engine is too busy, when no boundary is remembered, and when every
engine holds the deepest one: a prefix every conversation shares (a system
prompt) is soon held by every engine and favors none. The choice only decides
where a request runs: an engine computes the same tokens with or without a
prefix-cache hit.

With VLLM_TPU_DP_PROMPT_BACKLOG=1 as well, the stock choice is the backlog one
(core/dp_prompt_backlog.py): it is installed first and this choice wraps it,
so the table records the engine a request finally went to. A request this
choice routes adds its prompt's tokens to the backlog router's local estimate
of that engine's pending prompt tokens, as the backlog choice does for the
requests it routes, so the requests after it see the same estimate whichever
choice routed it.

With VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD=1 too, a holder past
LOAD_MARGIN is still kept while its pending prompt tokens exceed the least
backlogged engine's by no more than the remembered prefix: another engine
would compute that prefix again, so the holder starts the request no later.
Request counts alone treat a mostly cached turn like a cold one, and under a
burst they move long conversations off their cache. A request this choice
routes then adds only the part of its prompt past the remembered prefix to
that engine's pending prompt tokens.

Run with one API server process (--api-server-count 1): each API server
process has its own client and table, and the stock front end spreads a
conversation's turns over all of them.
"""

from collections import OrderedDict
from collections.abc import Sequence

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LOG_EVERY_REQUESTS = 100


def boundary_hashes(token_ids: Sequence[int], chunk_tokens: int) -> list[int]:
    """One hash per whole chunk of the prompt; hash k covers tokens
    [0, (k + 1) * chunk_tokens), chained so equal hashes mean equal prefixes."""
    hashes: list[int] = []
    previous = 0
    for end in range(chunk_tokens, len(token_ids) + 1, chunk_tokens):
        previous = hash((previous, tuple(token_ids[end - chunk_tokens : end])))
        hashes.append(previous)
    return hashes


class PrefixTable:
    """Bounded map from a prefix hash to the indices of the engines that took
    a prompt with that prefix."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.engines: OrderedDict[int, set[int]] = OrderedDict()

    def deepest(self, hashes: list[int]) -> set[int] | None:
        """The engine indices of the deepest remembered boundary, or None."""
        return self.deepest_match(hashes)[1]

    def deepest_match(self, hashes: list[int]) -> tuple[int, set[int] | None]:
        """The number of chunks up to the deepest remembered boundary and its
        engine indices, or (0, None)."""
        for depth in range(len(hashes), 0, -1):
            engines = self.engines.get(hashes[depth - 1])
            if engines:
                return depth, engines
        return 0, None

    def remember(self, hashes: list[int], engine: int) -> None:
        for h in hashes:
            self.engines.setdefault(h, set()).add(engine)
            self.engines.move_to_end(h)
        while len(self.engines) > self.capacity:
            self.engines.popitem(last=False)


def load_scores(client) -> list[float]:
    """The stock balancer's load score of every engine, computed as
    DPLBAsyncMPClient.get_core_engine_for_request computes it."""
    scores = []
    for idx, (waiting, running, kv_cache_usage) in enumerate(client.lb_engines):
        inflight = client.engine_inflight[client.core_engines[idx]]
        score = float(max(client.client_count * inflight, waiting + running))
        if waiting:
            score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
        scores.append(score)
    return scores


def backlog_guard_choice(client, match: set[int], prefix_tokens: int) -> int | None:
    """The holder in `match` with the fewest pending prompt tokens if those
    exceed the least backlogged engine's by at most `prefix_tokens`, else
    None. None without the backlog switch's pending counts."""
    pending = client.__dict__.get("_lb_pending")
    if not pending:
        return None
    holder = min(match, key=pending.__getitem__)
    if pending[holder] - min(pending) <= prefix_tokens:
        return holder
    return None


class AffinityStats:
    """Counts of what the prefix choice decided, logged every LOG_EVERY_REQUESTS
    requests it saw."""

    def __init__(self) -> None:
        self.requests = 0
        self.held = 0
        self.kept = 0
        self.over_margin = 0
        self.guard_kept = 0

    def log(self) -> None:
        logger.info(
            "dp prefix affinity: %d requests, %d with a prefix some engines hold, "
            "%d kept on a holder (%d of them by the backlog guard), %d holders "
            "past the load margin",
            self.requests,
            self.held,
            self.kept,
            self.guard_kept,
            self.over_margin,
        )


def make_router(
    stock,
    chunk_tokens: int,
    load_margin: int,
    capacity: int,
    backlog_guard: bool = False,
):
    """A get_core_engine_for_request that prefers the engine holding the
    prompt's deepest remembered prefix and otherwise calls `stock`."""
    from vllm_torchtpu.core import dp_prompt_backlog

    stats = AffinityStats()

    def get_core_engine_for_request(self, request):
        token_ids = request.prompt_token_ids
        if (
            request.request_id in self.reqs_in_flight
            or request.data_parallel_rank is not None
            or request.pooling_params is not None
            or not token_ids
        ):
            return stock(self, request)

        table = self.__dict__.get("_prefix_table")
        if table is None:
            table = self._prefix_table = PrefixTable(capacity)

        hashes = boundary_hashes(token_ids, chunk_tokens)
        depth, match = table.deepest_match(hashes)
        prefix_tokens = depth * chunk_tokens
        chosen_index = None
        stats.requests += 1
        if match is not None and len(match) < len(self.core_engines):
            stats.held += 1
            scores = load_scores(self)
            engine_index = min(match, key=scores.__getitem__)
            if scores[engine_index] - min(scores) <= load_margin:
                chosen_index = engine_index
            else:
                stats.over_margin += 1
                if backlog_guard:
                    chosen_index = backlog_guard_choice(self, match, prefix_tokens)
                    stats.guard_kept += chosen_index is not None

        if chosen_index is None:
            chosen = stock(self, request)
            chosen_index = self.core_engines.index(chosen)
        else:
            chosen = self.core_engines[chosen_index]
            self.lb_engines[chosen_index][0] += self.client_count
            self.reqs_in_flight[request.request_id] = chosen
            self.engine_inflight[chosen] += 1
            # With the guard, the holder already caches the remembered prefix,
            # so only the part past it counts as pending until it republishes.
            pending_tokens = len(token_ids)
            if backlog_guard:
                pending_tokens = max(0, len(token_ids) - prefix_tokens)
            dp_prompt_backlog.add_pending(self, chosen_index, pending_tokens)
            stats.kept += 1

        table.remember(hashes, chosen_index)
        if stats.requests % LOG_EVERY_REQUESTS == 0:
            stats.log()
        return chosen

    # pyrefly: ignore[missing-attribute]
    get_core_engine_for_request.stock = stock
    # pyrefly: ignore[missing-attribute]
    get_core_engine_for_request.affinity_stats = stats
    return get_core_engine_for_request


def install(
    chunk_tokens: int, load_margin: int, capacity: int, backlog_guard: bool = False
) -> None:
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    stock = DPLBAsyncMPClient.get_core_engine_for_request
    if hasattr(stock, "stock"):
        return
    DPLBAsyncMPClient.get_core_engine_for_request = make_router(
        stock, chunk_tokens, load_margin, capacity, backlog_guard
    )
    logger.info(
        "dp prefix affinity on: %d-token chunks, load margin %d requests, "
        "table of %d prefixes, backlog guard %s",
        chunk_tokens,
        load_margin,
        capacity,
        "on" if backlog_guard else "off",
    )


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    if envs.VLLM_TPU_DP_PREFIX_AFFINITY:
        install(
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS,
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN,
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE,
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD,
        )
