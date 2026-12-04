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

With more than one API server process (--api-server-count N), each process
has its own client, and the stock front end spreads a conversation's turns
over all of them, so the processes share one table in shared memory
(SharedPrefixTable), named after the data-parallel coordinator's address,
which every API server of one vLLM instance is given. Each process keeps its
own load and backlog estimates. The processes read and write the table
without a lock: a lost or torn write only costs a routing hint. Prefix hashes
are the same in every process: hash() of ints and tuples of ints is not
salted, and the packed path digests its bytes with BLAKE2b.
"""

import atexit
import contextlib
import hashlib
import time
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from multiprocessing import shared_memory

from vllm_torchtpu.core.packed_prompt_ids import packed_for
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def boundary_hashes(token_ids: Sequence[int], chunk_tokens: int) -> list[int]:
    """One hash per whole chunk of the prompt; hash k covers tokens
    [0, (k + 1) * chunk_tokens), chained so equal hashes mean equal prefixes."""
    hashes: list[int] = []
    previous = 0
    for end in range(chunk_tokens, len(token_ids) + 1, chunk_tokens):
        previous = hash((previous, tuple(token_ids[end - chunk_tokens : end])))
        hashes.append(previous)
    return hashes


def packed_boundary_hashes(packed: array, chunk_tokens: int) -> list[int]:
    """boundary_hashes over the ids' packed bytes (VLLM_TPU_PACKED_PROMPT_IDS):
    hash k covers the same tokens, without a tuple of ints per chunk. A digest
    of the bytes, since hash() of bytes differs between processes."""
    data = memoryview(packed).cast("B")
    step = chunk_tokens * packed.itemsize
    digest = hashlib.blake2b(digest_size=8)
    hashes: list[int] = []
    for end in range(step, len(data) + 1, step):
        digest.update(data[end - step : end])
        hashes.append(int.from_bytes(digest.copy().digest(), "little"))
    return hashes


class PrefixTable:
    """Bounded map from a prefix hash to the indices of the engines that took
    a prompt with that prefix."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.engines: OrderedDict[int, set[int]] = OrderedDict()

    def deepest(self, hashes: list[int]) -> set[int] | None:
        """The engine indices of the deepest remembered boundary, or None."""
        for h in reversed(hashes):
            engines = self.engines.get(h)
            if engines:
                return engines
        return None

    def remember(self, hashes: list[int], engine: int) -> None:
        for h in hashes:
            self.engines.setdefault(h, set()).add(engine)
            self.engines.move_to_end(h)
        while len(self.engines) > self.capacity:
            self.engines.popitem(last=False)


# A probe window of 8 slots, in a table of twice the LRU capacity, keeps 99.7%
# of the LRU's newest `capacity` prefixes (simulated over 20x capacity inserts).
_PROBES = 8
_SLOTS_PER_PREFIX = 2
_U64 = (1 << 64) - 1


class SharedPrefixTable:
    """PrefixTable for several API server processes, in shared memory.

    Each slot is 3 words: the prefix hash (0 when empty), the monotonic time
    it was last remembered, and the bit mask of the engines that took it. A
    hash lives in one of _PROBES slots from hash % slots; a new hash takes the
    first empty one or replaces the least recently remembered.
    """

    def __init__(self, name: str, capacity: int, engines: int):
        if engines > 64:
            raise ValueError(f"a 64-bit engine mask cannot hold {engines} engines")
        self.engines = engines
        size = 3 * 8 * _SLOTS_PER_PREFIX * capacity
        try:
            self.memory = shared_memory.SharedMemory(name, create=True, size=size)
        except FileExistsError:
            self.memory = _attach(name)
        self.words = self.memory.buf.cast("Q")
        self.slots = len(self.words) // 3
        atexit.register(self.close)

    def deepest(self, hashes: list[int]) -> set[int] | None:
        """The engine indices of the deepest remembered boundary, or None."""
        words, slots = self.words, self.slots
        for h in reversed(hashes):
            key = h & _U64 or 1
            for i in range(_PROBES):
                slot = 3 * ((key + i) % slots)
                if words[slot] == 0:
                    break
                if words[slot] == key:
                    mask = words[slot + 2]
                    engines = {e for e in range(self.engines) if mask >> e & 1}
                    if engines:
                        return engines
                    break
        return None

    def remember(self, hashes: list[int], engine: int) -> None:
        words, slots, now = self.words, self.slots, time.monotonic_ns()
        for h in hashes:
            key = h & _U64 or 1
            oldest = -1
            for i in range(_PROBES):
                slot = 3 * ((key + i) % slots)
                if words[slot] in (key, 0):
                    break
                if oldest < 0 or words[slot + 1] < words[oldest + 1]:
                    oldest = slot
            else:
                slot = oldest
            if words[slot] == key:
                words[slot + 2] |= 1 << engine
            else:
                words[slot + 2] = 1 << engine
                words[slot] = key
            words[slot + 1] = now

    def close(self) -> None:
        """Unmaps the table and removes its name (the first process to exit
        removes it; the others keep their mapping)."""
        self.words.release()
        self.memory.close()
        with contextlib.suppress(FileNotFoundError):
            self.memory.unlink()


def _attach(name: str) -> shared_memory.SharedMemory:
    """Attaches to a table another process created, waiting up to 1 s for it
    to size the segment (attaching to an unsized one raises ValueError)."""
    for _ in range(100):
        with contextlib.suppress(ValueError):
            return shared_memory.SharedMemory(name)
        time.sleep(0.01)
    return shared_memory.SharedMemory(name)


def table_for(client, capacity: int) -> PrefixTable | SharedPrefixTable:
    """This process's table, or with several API servers the one they share,
    named after the coordinator address all of them are given."""
    if client.client_count == 1:
        return PrefixTable(capacity)
    address = client.stats_update_address.encode()
    name = "vllm-tpu-prefix-" + hashlib.blake2b(address, digest_size=8).hexdigest()
    return SharedPrefixTable(name, capacity, len(client.core_engines))


def load_scores(client) -> list[float]:
    """The stock balancer's load score of every engine, computed as
    DPLBAsyncMPClient.get_core_engine_for_request computes it in vLLM's
    vllm/v1/engine/core_client.py (v0.31.1rc0, the pinned version); compare
    it with upstream when the pin moves."""
    scores = []
    for idx, (waiting, running, kv_cache_usage) in enumerate(client.lb_engines):
        inflight = client.engine_inflight[client.core_engines[idx]]
        score = float(max(client.client_count * inflight, waiting + running))
        if waiting:
            score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
        scores.append(score)
    return scores


def make_router(
    stock, chunk_tokens: int, load_margin: int, capacity: int, packed: bool = False
):
    """A get_core_engine_for_request that prefers the engine holding the
    prompt's deepest remembered prefix and otherwise calls `stock`. With
    `packed`, every prompt is hashed from its packed array, so all entries of
    the table come from one hash scheme."""
    counts_pending_prompts = hasattr(stock, "backlog_stats")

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
            table = self._prefix_table = table_for(self, capacity)

        if packed:
            hashes = packed_boundary_hashes(packed_for(token_ids), chunk_tokens)
        else:
            hashes = boundary_hashes(token_ids, chunk_tokens)
        match = table.deepest(hashes)
        chosen_index = None
        if match is not None and len(match) < len(self.core_engines):
            scores = load_scores(self)
            engine_index = min(match, key=scores.__getitem__)
            if scores[engine_index] - min(scores) <= load_margin:
                chosen_index = engine_index

        if chosen_index is None:
            chosen = stock(self, request)
            chosen_index = self.core_engines.index(chosen)
        else:
            chosen = self.core_engines[chosen_index]
            self.lb_engines[chosen_index][0] += self.client_count
            self.reqs_in_flight[request.request_id] = chosen
            self.engine_inflight[chosen] += 1
            if counts_pending_prompts:
                self._lb_pending[chosen_index] += len(token_ids)

        table.remember(hashes, chosen_index)
        return chosen

    # pyrefly: ignore[missing-attribute]
    get_core_engine_for_request.stock = stock
    return get_core_engine_for_request


def install(
    chunk_tokens: int, load_margin: int, capacity: int, packed: bool = False
) -> None:
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    stock = DPLBAsyncMPClient.get_core_engine_for_request
    if hasattr(stock, "stock"):
        return
    DPLBAsyncMPClient.get_core_engine_for_request = make_router(
        stock, chunk_tokens, load_margin, capacity, packed
    )
    logger.info(
        "dp prefix affinity on: %d-token chunks, load margin %d requests, "
        "table of %d prefixes",
        chunk_tokens,
        load_margin,
        capacity,
    )


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    if envs.VLLM_TPU_DP_PREFIX_AFFINITY:
        install(
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS,
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN,
            envs.VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE,
            envs.VLLM_TPU_PACKED_PROMPT_IDS,
        )
