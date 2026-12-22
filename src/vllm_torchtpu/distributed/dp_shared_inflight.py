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
"""Data-parallel load balancing on one in-flight count shared by the API servers.

With ``--api-server-count N`` (N > 1) vLLM runs its DP load balancer
(``DPLBAsyncMPClient``) in each of the N API server processes. Each scores an
engine by ``max(N x its own in-flight requests there, waiting + running)``, the
latter from a coordinator snapshot refreshed every 100 ms, so the N routers
disagree and requests land unevenly: some engines queue prompts while others
have none. Under expert parallelism the engines step in lockstep, so a step in
which any engine prefills costs a prefill step on every engine, and the
unevenly routed prompts add prefill steps that the idle engines only pad.

Here each API server publishes its exact in-flight count per engine to its own
row of a host shared-memory board and sends a new request to the engine with
the fewest in-flight requests over all rows (the count a single API server
holds), plus vLLM's penalty for a queue on an engine short of KV cache; the
snapshot's waiting + running is not scored. This applies to every DP
deployment with more than one API server; ``VLLM_TPU_DP_SHARED_INFLIGHT=0``
keeps vLLM's routing.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import time
from collections.abc import Sequence
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_PATCH_MARK = "_tpu_dp_shared_inflight"
# How long an API server waits for the board's creator to size it.
_ATTACH_TIMEOUT_S = 30.0


class InflightBoard:
    """A ``[num_clients, num_engines]`` int64 table in host shared memory.

    Each client writes only its own row, so the board needs no lock; readers sum
    the columns.
    """

    def __init__(self, name: str, num_clients: int, num_engines: int, client: int):
        size = num_clients * num_engines * np.dtype(np.int64).itemsize
        try:
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            created = True
        except FileExistsError:
            self._shm = _attach(name, size)
            created = False
        if created or client == 0:
            # Client 0 also unlinks a segment an earlier server left behind.
            # Unlinking only drops the name: attached clients keep their mapping.
            atexit.register(self._unlink)
        self._table = np.ndarray(
            (num_clients, num_engines), dtype=np.int64, buffer=self._shm.buf
        )
        self._row = self._table[client]
        # A segment left by an earlier server of the same name may hold counts.
        self._row[:] = 0

    def _unlink(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._shm.unlink()

    def publish(self, counts: Sequence[int]) -> None:
        self._row[:] = counts

    def totals(self) -> np.ndarray:
        return self._table.sum(axis=0)


def _attach(name: str, size: int) -> shared_memory.SharedMemory:
    deadline = time.monotonic() + _ATTACH_TIMEOUT_S
    while True:
        # The creator truncates the segment to its size after creating it.
        try:
            shm = shared_memory.SharedMemory(name=name)
        except ValueError:
            shm = None
        if shm is not None and shm.size >= size:
            return shm
        if shm is not None:
            shm.close()
        if time.monotonic() > deadline:
            raise RuntimeError(f"DP in-flight board {name} was not sized to {size} B")
        time.sleep(0.01)


def board_name(stats_address: str, num_clients: int, num_engines: int) -> str:
    """One board per server: its clients share the coordinator's stats address."""
    digest = hashlib.sha1(stats_address.encode()).hexdigest()[:16]
    return f"vllm_tpu_dp_inflight_{digest}_{num_clients}x{num_engines}"


def pick_engine(
    totals: Sequence[int], lb_engines: Sequence[Sequence[float]], start: int
) -> int:
    """The engine with the fewest shared in-flight requests, plus vLLM's penalty
    for a queue on an engine short of KV cache.

    ``lb_engines`` is the coordinator snapshot, ``[waiting, running, kv usage]``
    per engine; the scan starts at ``start`` so that ties rotate. The snapshot's
    waiting + running is not scored: the totals are exact, while the snapshot,
    up to 100 ms old, still counts requests that have finished, and would steer
    a new request away from the engine that just freed a slot.
    """
    num_engines = len(lb_engines)
    best_score = float("inf")
    best = 0
    for i in range(num_engines):
        idx = (start + i) % num_engines
        waiting, _, kv_cache_usage = lb_engines[idx]
        score = float(totals[idx])
        if waiting:
            score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
        if score < best_score:
            best_score = score
            best = idx
    return best


def _patch_vllm_dp_shared_inflight(
    vllm_config: VllmConfig | None = None,
) -> bool | None:
    """Patch-registry callback: route vLLM's DP load balancer on the board.

    A patch: vLLM builds ``DPLBAsyncMPClient`` unconditionally for an internally
    load-balanced DP deployment and has no pluggable balancer.
    """
    # TODO: Remove this patch once vLLM shares exact per-engine in-flight counts
    # between its API servers.
    if not envs.VLLM_TPU_DP_SHARED_INFLIGHT:
        return None
    if vllm_config is None or vllm_config.parallel_config.data_parallel_size <= 1:
        return None
    from vllm.v1.engine import core_client

    cls = core_client.DPLBAsyncMPClient
    if getattr(cls, _PATCH_MARK, False):
        return None
    orig_init = cls.__init__
    orig_route = cls.get_core_engine_for_request
    orig_outputs = cls.process_engine_outputs

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        self._tpu_inflight_board = None
        address = getattr(self, "stats_update_address", None)
        elastic = self.vllm_config.parallel_config.enable_elastic_ep
        if self.client_count > 1 and address is not None and not elastic:
            num_engines = len(self.core_engines)
            name = board_name(address, self.client_count, num_engines)
            self._tpu_inflight_board = InflightBoard(
                name, self.client_count, num_engines, self.client_index
            )
            logger.info(
                "DP routing on the shared in-flight board %s (API server %d of %d).",
                name,
                self.client_index,
                self.client_count,
            )

    def _publish(self) -> None:
        self._tpu_inflight_board.publish(
            [self.engine_inflight[e] for e in self.core_engines]
        )

    def get_core_engine_for_request(self, request: Any) -> Any:
        board = self._tpu_inflight_board
        if board is None:
            return orig_route(self, request)
        pinned = (
            request.request_id in self.reqs_in_flight
            or request.data_parallel_rank is not None
            or core_client.get_late_interaction_engine_index(
                request.pooling_params, len(self.core_engines)
            )
            is not None
        )
        if pinned:
            engine = orig_route(self, request)
        else:
            if request.resumable:
                self.streaming_reqs.add(request.request_id)
            else:
                self.streaming_reqs.discard(request.request_id)
            idx = pick_engine(board.totals(), self.lb_engines, self.eng_start_index)
            self.eng_start_index = (self.eng_start_index + 1) % len(self.core_engines)
            engine = self.core_engines[idx]
            self.reqs_in_flight[request.request_id] = engine
            self.engine_inflight[engine] += 1
        _publish(self)
        return engine

    async def process_engine_outputs(self: Any, outputs: Any) -> None:
        await orig_outputs(self, outputs)
        if outputs.finished_requests and self._tpu_inflight_board is not None:
            _publish(self)

    cls.__init__ = __init__
    cls.get_core_engine_for_request = get_core_engine_for_request
    cls.process_engine_outputs = staticmethod(process_engine_outputs)
    setattr(cls, _PATCH_MARK, True)
    logger.info("Applied TPU patch: DP routing on a shared in-flight count.")
    return None
