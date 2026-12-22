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
"""DP routing on an in-flight count shared by the API servers."""

import asyncio
import uuid
from collections import Counter
from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed import dp_shared_inflight as dsi

NUM_CLIENTS = 4
NUM_ENGINES = 4


@pytest.fixture
def board_name():
    return f"vllm_tpu_dp_inflight_test_{uuid.uuid4().hex[:12]}"


def test_board_sums_the_clients_rows(board_name):
    boards = [dsi.InflightBoard(board_name, 2, 3, c) for c in range(2)]
    boards[0].publish([1, 0, 2])
    boards[1].publish([0, 4, 1])
    assert boards[0].totals().tolist() == [1, 4, 3]
    assert boards[1].totals().tolist() == [1, 4, 3]


def test_attaching_client_clears_its_stale_row(board_name):
    first = dsi.InflightBoard(board_name, 2, 2, 0)
    first.publish([3, 3])
    dsi.InflightBoard(board_name, 2, 2, 0)
    assert first.totals().tolist() == [0, 0]


def test_pick_engine_prefers_the_least_loaded():
    snapshot = [[0, 0, 0.0]] * 3
    assert dsi.pick_engine([5, 2, 4], snapshot, start=0) == 1


def test_pick_engine_ignores_a_stale_snapshot_count():
    # The snapshot still counts a request that finished on engine 1.
    snapshot = [[0, 3, 0.0], [0, 3, 0.0], [0, 2, 0.0]]
    assert dsi.pick_engine([3, 2, 3], snapshot, start=0) == 1


def test_pick_engine_penalizes_a_queue_short_of_kv_cache():
    snapshot = [[0, 2, 0.9], [2, 0, 1.0], [0, 3, 0.5]]
    assert dsi.pick_engine([2, 2, 3], snapshot, start=1) == 0


def test_pick_engine_rotates_ties_from_start():
    snapshot = [[0, 0, 0.0]] * 3
    assert [dsi.pick_engine([1, 1, 1], snapshot, s) for s in range(3)] == [0, 1, 2]


def _clients(monkeypatch, board_name):
    """API-server clients of one server, built without engines: the patched
    routing on a throwaway subclass of vLLM's balancer."""
    from vllm.v1.engine import core_client

    class Client(core_client.DPLBAsyncMPClient):
        pass

    monkeypatch.setattr(core_client, "DPLBAsyncMPClient", Client)
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    assert dsi._patch_vllm_dp_shared_inflight(config) is None
    engines = [bytes([i]) for i in range(NUM_ENGINES)]
    clients = []
    for c in range(NUM_CLIENTS):
        client = object.__new__(Client)
        client.core_engines = engines
        client.lb_engines = [[0, 0, 0.0] for _ in engines]
        client.reqs_in_flight = {}
        client.streaming_reqs = set()
        client.engine_inflight = Counter()
        client.client_count = NUM_CLIENTS
        client.eng_start_index = c
        client._tpu_inflight_board = dsi.InflightBoard(
            board_name, NUM_CLIENTS, NUM_ENGINES, c
        )
        clients.append(client)
    return clients


def _request(rid):
    return SimpleNamespace(
        request_id=rid, resumable=False, data_parallel_rank=None, pooling_params=None
    )


def _finish(client, rids):
    outputs = SimpleNamespace(finished_requests=rids)
    asyncio.run(type(client).process_engine_outputs(client, outputs))


def test_clients_route_on_the_shared_count(monkeypatch, board_name):
    clients = _clients(monkeypatch, board_name)
    # All requests through one client, then all finish on one engine's
    # requests: the other clients must see that engine free.
    routed = [
        clients[0].get_core_engine_for_request(_request(f"r{i}")) for i in range(8)
    ]
    assert Counter(routed) == Counter({e: 2 for e in clients[0].core_engines})
    freed = [f"r{i}" for i, e in enumerate(routed) if e == routed[0]]
    _finish(clients[0], freed)
    picks = [clients[c].get_core_engine_for_request(_request(f"n{c}")) for c in (1, 2)]
    assert picks == [routed[0], routed[0]]


def test_a_burst_over_many_clients_stays_balanced(monkeypatch, board_name):
    clients = _clients(monkeypatch, board_name)
    routed = Counter()
    for i in range(4 * NUM_ENGINES):
        client = clients[(i * 7) % NUM_CLIENTS]
        routed[client.get_core_engine_for_request(_request(f"r{i}"))] += 1
    assert set(routed.values()) == {4}


def test_pinned_requests_keep_vllm_routing(monkeypatch, board_name):
    clients = _clients(monkeypatch, board_name)
    request = _request("pinned")
    request.data_parallel_rank = 3
    assert clients[0].get_core_engine_for_request(request) == clients[0].core_engines[3]
    assert clients[1]._tpu_inflight_board.totals().tolist() == [0, 0, 0, 1]
