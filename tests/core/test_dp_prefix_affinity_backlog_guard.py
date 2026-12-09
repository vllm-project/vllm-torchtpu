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
"""The prefix-aware engine choice with and without
VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD, on vLLM's own data-parallel client
class over the backlog choice, driven with the client state both read."""

from collections import Counter

import pytest
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import DPLBAsyncMPClient

from vllm_torchtpu.core import dp_prefix_affinity as affinity
from vllm_torchtpu.core import dp_prompt_backlog as backlog

pytestmark = pytest.mark.cpu_test

CHUNK = 64
ENGINES = 8
MARGIN = 2
GUARD = "VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD"
PROMPT = list(range(4 * CHUNK))  # the remembered prefix: 4 whole chunks
TURN = PROMPT + [7]  # the next turn: 1 token past the prefix


class Client(DPLBAsyncMPClient):
    """The attributes get_core_engine_for_request reads, without the engine
    processes and sockets __init__ starts."""

    def __init__(self):
        self.client_count = 1
        self.core_engines = [i.to_bytes(2, "little") for i in range(ENGINES)]
        self.reqs_in_flight = {}
        self.engine_inflight = Counter()
        self.eng_start_index = 0
        self.lb_engines = [[0, 0, 0.0] for _ in range(ENGINES)]


def request(request_id: str, token_ids: list[int]) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=token_ids,
        mm_features=None,
        sampling_params=None,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.fixture
def backlog_on(monkeypatch):
    """VLLM_TPU_DP_PROMPT_BACKLOG on: each relayed row carries the engine's
    pending prompt tokens, which the client splits into _lb_pending."""
    monkeypatch.setenv("VLLM_TPU_DP_PROMPT_BACKLOG", "1")
    monkeypatch.setattr(
        DPLBAsyncMPClient,
        "lb_engines",
        property(backlog._get_lb_engines, backlog._set_lb_engines),
        raising=False,
    )


def router(backlog_guard: bool, with_backlog: bool = True):
    """The prefix choice over the backlog choice, as install order makes it."""
    stock = DPLBAsyncMPClient.get_core_engine_for_request
    if with_backlog:
        stock = backlog.make_router(stock, margin=1.0)
    return affinity.make_router(
        stock, CHUNK, MARGIN, capacity=4096, backlog_guard=backlog_guard
    )


def hold_prefix(client, running: dict[int, int], pending: list[int]) -> None:
    """PROMPT's prefix on the engines in `running`, each with that many running
    requests (the others idle), and every engine's pending prompt tokens."""
    client._prefix_table = affinity.PrefixTable(4096)
    for idx in running:
        client._prefix_table.remember(affinity.boundary_hashes(PROMPT, CHUNK), idx)
    client.lb_engines = [
        [0, running.get(idx, 0), float(pending[idx])] for idx in range(ENGINES)
    ]


def idle_rest(first: int, rest: int = 0) -> list[int]:
    return [first] + [rest] * (ENGINES - 1)


def test_default_leaves_the_busy_holder(backlog_on):
    """Without the guard a holder past the load margin is left, however small
    its backlog; the backlog choice adds the whole prompt where it went."""
    client = Client()
    hold_prefix(client, {0: MARGIN + 2}, idle_rest(0))
    engine = router(backlog_guard=False)(client, request("a", TURN))
    assert engine != client.core_engines[0]
    assert sum(client._lb_pending) == len(TURN)
    assert client._lb_pending[client.core_engines.index(engine)] == len(TURN)


@pytest.mark.parametrize("floor", [0, 50])
@pytest.mark.parametrize(
    ("extra", "kept"),
    [(len(PROMPT) - 1, True), (len(PROMPT), True), (len(PROMPT) + 1, False)],
)
def test_guard_keeps_the_holder_while_its_backlog_is_within_the_prefix(
    backlog_on, floor, extra, kept
):
    """Kept while pending[holder] - min(pending) <= the remembered prefix
    (256 tokens); one token more and the backlog choice decides."""
    client = Client()
    hold_prefix(client, {0: MARGIN + 2}, idle_rest(floor + extra, floor))
    engine = router(backlog_guard=True)(client, request("a", TURN))
    assert (engine == client.core_engines[0]) is kept
    if kept:
        # Only the token past the prefix joins the holder's backlog.
        assert client._lb_pending == idle_rest(floor + extra + 1, floor)
    else:
        # The backlog choice routed it and added the whole prompt, once.
        assert client._lb_pending[0] == floor + extra
        assert sum(client._lb_pending) == floor * ENGINES + extra + len(TURN)


def test_guard_takes_the_least_backlogged_holder(backlog_on):
    """With two holders past the margin the guard takes the one with fewer
    pending prompt tokens, not the one with the lower load score."""
    client = Client()
    pending = [200, 100] + [0] * (ENGINES - 2)
    hold_prefix(client, {0: MARGIN + 1, 1: MARGIN + 3}, pending)
    assert (
        router(backlog_guard=True)(client, request("a", TURN))
        == (client.core_engines[1])
    )
    assert client._lb_pending[:2] == [200, 101]


@pytest.mark.parametrize("pending", [None, []])
def test_guard_needs_published_backlog(monkeypatch, pending):
    """Without the backlog switch's pending counts the guard keeps nothing."""
    monkeypatch.delenv("VLLM_TPU_DP_PROMPT_BACKLOG", raising=False)
    client = Client()
    hold_prefix(client, {0: MARGIN + 2}, idle_rest(0))
    if pending is not None:
        client._lb_pending = pending
    assert affinity.backlog_guard_choice(client, {0}, len(PROMPT)) is None
    route = router(backlog_guard=True, with_backlog=False)
    assert route(client, request("a", TURN)) != client.core_engines[0]


@pytest.mark.parametrize(
    ("backlog_guard", "prompt", "added"),
    [
        (False, TURN, len(TURN)),
        (True, TURN, len(TURN) - len(PROMPT)),
        # A prompt of whole chunks is all remembered prefix: nothing added.
        (True, PROMPT, 0),
    ],
)
def test_pending_accounting_within_the_margin(backlog_on, backlog_guard, prompt, added):
    """A holder within the load margin is kept either way; the guard counts
    only the uncached part of the prompt as pending, and never less than 0."""
    client = Client()
    hold_prefix(client, {0: MARGIN}, idle_rest(100))
    route = router(backlog_guard=backlog_guard)
    assert route(client, request("a", prompt)) == client.core_engines[0]
    assert client._lb_pending == idle_rest(100 + added)


def test_deepest_match_counts_chunks_and_deepest_is_unchanged():
    table = affinity.PrefixTable(4096)
    hashes = affinity.boundary_hashes(list(range(6 * CHUNK)), CHUNK)
    table.remember(hashes[:3], 2)
    table.remember(hashes[:1], 5)
    assert table.deepest_match(hashes) == (3, {2})
    assert table.deepest(hashes) == {2}
    assert table.deepest_match(hashes[:1]) == (1, {2, 5})
    assert table.deepest(hashes[:1]) == {2, 5}
    other = affinity.boundary_hashes([-1] * (2 * CHUNK), CHUNK)
    assert table.deepest_match(other) == (0, None)
    assert table.deepest(other) is None
    assert table.deepest_match([]) == (0, None)


def test_guard_defaults_off(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv(GUARD, raising=False)
    assert envs.VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD is False


@pytest.mark.parametrize(("value", "kept"), [(None, False), ("0", False), ("1", True)])
def test_switch_installs_the_guard(monkeypatch, backlog_on, value, kept):
    stock = backlog.make_router(
        DPLBAsyncMPClient.get_core_engine_for_request, margin=1.0
    )
    monkeypatch.setattr(DPLBAsyncMPClient, "get_core_engine_for_request", stock)
    monkeypatch.setenv("VLLM_TPU_DP_PREFIX_AFFINITY", "1")
    monkeypatch.setenv("VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN", str(MARGIN))
    monkeypatch.setenv("VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS", str(CHUNK))
    if value is None:
        monkeypatch.delenv(GUARD, raising=False)
    else:
        monkeypatch.setenv(GUARD, value)
    affinity.install_if_enabled()
    assert DPLBAsyncMPClient.get_core_engine_for_request.stock is stock
    client = Client()
    hold_prefix(client, {0: MARGIN + 2}, idle_rest(len(PROMPT)))
    engine = client.get_core_engine_for_request(request("a", TURN))
    assert (engine == client.core_engines[0]) is kept


def test_stats_count_the_guard_decisions(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_DP_PROMPT_BACKLOG", "1")
    router = affinity.make_router(
        backlog.make_router(DPLBAsyncMPClient.get_core_engine_for_request, 1.0),
        CHUNK,
        MARGIN,
        1024,
        backlog_guard=True,
    )
    client = Client()
    client._lb_pending = [0] * ENGINES
    first = router(client, request("a", PROMPT))
    holder = client.core_engines.index(first)
    # The holder is past the margin by requests but within the prefix by tokens.
    client.lb_engines[holder][0] += 10 * client.client_count
    assert router(client, request("b", TURN)) == first
    stats = router.affinity_stats
    assert (stats.requests, stats.held, stats.over_margin, stats.guard_kept) == (
        2,
        1,
        1,
        1,
    )
    assert stats.kept == 1
