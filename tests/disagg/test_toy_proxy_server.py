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

import importlib.util
import json
import os
from pathlib import Path


def _load_toy_proxy_server():
    path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "disagg"
        / "toy_proxy_server.py"
    )
    spec = importlib.util.spec_from_file_location("toy_proxy_server", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_toy_proxy_server = _load_toy_proxy_server()
_AsciiSafeStreamEncoder = _toy_proxy_server._AsciiSafeStreamEncoder
_replace_prompt_with_rendered_token_ids = (
    _toy_proxy_server._replace_prompt_with_rendered_token_ids
)


def test_ascii_safe_stream_encoder_handles_split_utf8() -> None:
    encoder = _AsciiSafeStreamEncoder()
    text = "\u044f\U0001f600"
    message = f'data: {{"choices": [{{"text": "{text}"}}]}}\n\n'
    encoded = message.encode("utf-8")
    split_at = encoded.index(text.encode("utf-8")) + 1

    output = encoder.encode(encoded[:split_at])
    output += encoder.encode(encoded[split_at:])
    output += encoder.encode(final=True)

    assert output.isascii()
    assert b"\\u044f" in output
    assert b"\\ud83d\\ude00" in output

    payload = output.decode("ascii").removeprefix("data: ").strip()
    assert json.loads(payload)["choices"][0]["text"] == text


def test_ascii_safe_stream_encoder_leaves_ascii_unchanged() -> None:
    encoder = _AsciiSafeStreamEncoder()
    message = b'data: {"choices": [{"text": "ok"}]}\n\n'

    assert encoder.encode(message) == message
    assert encoder.encode(final=True) == b""


def test_replace_prompt_with_rendered_token_ids_single_prompt() -> None:
    request = {
        "model": "test-model",
        "prompt": "hello",
        "prompt_embeds": b"unused-after-render",
    }
    rendered = [{"token_ids": [1, 2, 3]}]

    converted = _replace_prompt_with_rendered_token_ids(request, rendered)

    assert converted["prompt"] == [1, 2, 3]
    assert "prompt_embeds" not in converted
    assert request["prompt"] == "hello"


def test_replace_prompt_with_rendered_token_ids_multi_prompt() -> None:
    request = {
        "model": "test-model",
        "prompt": ["hello", "world"],
    }
    rendered = [{"token_ids": [1, 2, 3]}, {"token_ids": [4, 5]}]

    converted = _replace_prompt_with_rendered_token_ids(request, rendered)

    assert converted["prompt"] == [[1, 2, 3], [4, 5]]


def test_replace_prompt_with_rendered_token_ids_rejects_bad_response() -> None:
    request = {
        "model": "test-model",
        "prompt": "hello",
    }

    try:
        _replace_prompt_with_rendered_token_ids(request, [{"token_ids": ["1"]}])
    except ValueError as exc:
        assert "token_ids" in str(exc)
    else:
        raise AssertionError("malformed render response should fail")


def _decode_budgets(n: int, cap: int):
    import asyncio

    cond = asyncio.Condition()
    return [
        _toy_proxy_server._AdmissionBudget(f"decode[{i}]", cap, 0, cond)
        for i in range(n)
    ]


def test_acquire_any_budget_prefers_the_routed_decode_while_it_has_room() -> None:
    import asyncio

    async def run():
        budgets = _decode_budgets(2, 1)
        idx, _ = await _toy_proxy_server._acquire_any_budget(budgets, 1, 100)
        assert idx == 1 and [b.count for b in budgets] == [0, 1]

    asyncio.run(run())


def test_acquire_any_budget_takes_the_decode_that_frees_first() -> None:
    import asyncio

    async def run():
        budgets = _decode_budgets(2, 1)
        # Both decodes busy; the request was routed to decode 0 at arrival.
        for budget in budgets:
            await budget.acquire(100)
        waiter = asyncio.create_task(
            _toy_proxy_server._acquire_any_budget(budgets, 0, 100)
        )
        await asyncio.sleep(0)
        assert not waiter.done() and budgets[0].waiting == 1
        await budgets[1].release(100)
        idx, _ = await asyncio.wait_for(waiter, timeout=1)
        assert idx == 1 and [b.count for b in budgets] == [1, 1]
        assert budgets[0].waiting == 0

    asyncio.run(run())


def test_acquire_any_budget_picks_the_least_loaded_decode_with_room() -> None:
    import asyncio

    async def run():
        budgets = _decode_budgets(3, 2)
        await budgets[0].acquire(100)
        await budgets[0].acquire(100)
        await budgets[1].acquire(100)
        idx, _ = await _toy_proxy_server._acquire_any_budget(budgets, 0, 100)
        assert idx == 2

    asyncio.run(run())


def test_router_rebind_moves_inflight_to_the_admitted_decode() -> None:
    router = _toy_proxy_server._PrefixAffinityRouter(n=2, load_metric="running")
    rank, _ = router.route([b"a", b"b"])
    other = 1 - rank
    router.rebind(rank, other)
    assert router.inflight[rank] == 0 and router.inflight[other] == 1
    assert router.stats()["rebound"] == 1
    router.start_running(other)
    router.done(other, was_running=True)
    assert router.inflight == [0, 0] and router.running == [0, 0]


def test_expand_decode_clients_keeps_one_client_per_server_without_dp() -> None:
    made: list[str] = []

    def make(url: str) -> str:
        made.append(url)
        return url

    clients = _toy_proxy_server._expand_decode_clients(
        [("d0", 9400), ("d1", 9401)], 1, make
    )
    assert made == ["http://d0:9400", "http://d1:9401"]
    assert [(c["id"], c["leg"], c["client"]) for c in clients] == [
        (0, 0, "http://d0:9400"),
        (1, 1, "http://d1:9401"),
    ]
    assert all("dp_rank" not in c for c in clients)


def test_expand_decode_clients_adds_one_client_per_dp_rank() -> None:
    made: list[str] = []

    def make(url: str) -> object:
        made.append(url)
        return object()

    clients = _toy_proxy_server._expand_decode_clients(
        [("d0", 9400), ("d1", 9401)], 2, make
    )
    # One HTTP client per server, shared by its DP ranks.
    assert made == ["http://d0:9400", "http://d1:9401"]
    assert [(c["id"], c["leg"], c["dp_rank"], c["port"]) for c in clients] == [
        (0, 0, 0, 9400),
        (1, 0, 1, 9400),
        (2, 1, 0, 9401),
        (3, 1, 1, 9401),
    ]
    assert clients[0]["client"] is clients[1]["client"]
    assert clients[1]["client"] is not clients[2]["client"]


def test_decode_hop_headers_pin_the_dp_rank_of_the_client() -> None:
    hop = _toy_proxy_server._decode_hop_headers
    assert hop({"a": "1"}, {"id": 0}) == {"a": "1"}
    forwarded = {"X-data-parallel-rank": "1"}
    assert hop(forwarded, {"dp_rank": 0}) == {"X-data-parallel-rank": "0"}
    assert forwarded == {"X-data-parallel-rank": "1"}


class _FakeRequest:
    def __init__(self, app, body: dict, headers: dict | None = None) -> None:
        self.app = app
        self.headers = headers or {}
        self._body = body

    async def json(self) -> dict:
        return dict(self._body)


def _run_proxy(monkeypatch, env: dict, prompts: list[str], headers=None):
    """Sends each prompt through the proxy's lifespan and request path to
    mock backends (one prefill, one decode server). Returns the app state and,
    per backend request, (host, X-data-parallel-rank or None)."""
    import asyncio
    import functools
    import types

    import httpx

    seen: list[tuple[str, str | None]] = []

    def backend(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers.get("X-data-parallel-rank")))
        if request.url.host == "prefill0":
            return httpx.Response(
                200,
                json={
                    "kv_transfer_params": {"uuid": "u"},
                    "usage": {"prompt_tokens": 8},
                },
            )
        return httpx.Response(200, content=b'data: {"choices": [{"text": "ok"}]}\n\n')

    for name in [name for name in os.environ if name.startswith("PROXY_")]:
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(backend)),
    )
    monkeypatch.setattr(
        _toy_proxy_server,
        "global_args",
        types.SimpleNamespace(
            prefiller_instances=[("prefill0", 8400)],
            decoder_instances=[("decode0", 9400)],
        ),
        raising=False,
    )

    async def run():
        app = _toy_proxy_server.FastAPI()
        async with _toy_proxy_server.lifespan(app):
            for prompt in prompts:
                body = {"model": "m", "prompt": prompt, "max_tokens": 4, "stream": True}
                response = await _toy_proxy_server._handle_completions(
                    "/v1/completions", _FakeRequest(app, body, headers)
                )
                async for _ in response.body_iterator:
                    pass
        return app.state

    state = asyncio.run(run())
    return state, seen


def test_without_decode_dp_the_caller_dp_header_reaches_both_hops(monkeypatch) -> None:
    state, seen = _run_proxy(
        monkeypatch, {}, ["hello"], headers={"X-data-parallel-rank": "0"}
    )
    assert seen == [("prefill0", "0"), ("decode0", "0")]
    assert state.decode_dp_size == 1 and len(state.decode_clients) == 1
    assert state.decode_router is None


def test_decode_dp_sends_the_dp_rank_on_the_decode_hop_only(monkeypatch) -> None:
    state, seen = _run_proxy(
        monkeypatch,
        {"PROXY_DECODE_DP_SIZE": "2", "PROXY_DECODE_MAX_INFLIGHT": "3"},
        ["first", "second"],
        headers={"X-data-parallel-rank": "1"},
    )
    # The caller's rank never reaches the DP1 prefill; the decode hop carries
    # the rank the proxy picked: cold requests go to the less-used rank.
    assert seen == [
        ("prefill0", None),
        ("decode0", "0"),
        ("prefill0", None),
        ("decode0", "1"),
    ]
    assert [c.get("dp_rank") for c in state.decode_clients] == [0, 1]
    assert state.decode_router is not None and state.decode_router.n == 2
    assert [b.max_count for b in state.decode_budgets] == [3, 3]
    # The two DP ranks share one HTTP client, closed once at shutdown.
    assert state.decode_clients[0]["client"] is state.decode_clients[1]["client"]
    assert state.decode_clients[0]["client"].is_closed


def test_decode_dp_keeps_a_conversation_on_its_dp_rank(monkeypatch) -> None:
    turn = "A" * 300
    _, seen = _run_proxy(
        monkeypatch,
        {"PROXY_DECODE_DP_SIZE": "2", "PROXY_PREFIX_HASH_CHUNK": "64"},
        [turn, "B" * 300, turn + " next turn" * 20],
    )
    decode_ranks = [rank for host, rank in seen if host == "decode0"]
    assert decode_ranks == ["0", "1", "0"]


def test_decode_dp_round_robin_when_asked(monkeypatch) -> None:
    state, seen = _run_proxy(
        monkeypatch,
        {"PROXY_DECODE_DP_SIZE": "2", "PROXY_DECODE_ROUTING": "round_robin"},
        ["a", "b", "c"],
    )
    assert state.decode_router is None
    assert [rank for host, rank in seen if host == "decode0"] == ["0", "1", "0"]


def test_rebind_transfers_cold_turn_chunk_and_session_owner() -> None:
    router = _toy_proxy_server._PrefixAffinityRouter(
        n=2, chunk=64, max_sessions=4, load_metric="running"
    )
    hs_t1 = router.hashes("C" * 256)
    first_rank, first_sticky = router.route(hs_t1)
    assert (first_rank, first_sticky) == (0, False)
    # Cold Turn 1 rebounds from 0 to 1 after prefill -> chunks & session follow.
    router.rebind(0, 1, hs=hs_t1)
    router.start_running(1)
    router.done(1, was_running=True)

    hs_t2 = router.hashes("C" * 256 + "D" * 128)
    second_rank, second_sticky = router.route(hs_t2)
    assert (second_rank, second_sticky) == (1, True)


def test_decode_rebind_sticky_zero_waits_for_owner_while_cold_rebinds(
    monkeypatch,
) -> None:
    import asyncio
    import functools
    import types

    import httpx

    cold_b_in_prefill = asyncio.Event()
    release_rank0 = asyncio.Event()
    rank0_occupied = asyncio.Event()
    seen_decode_ranks: list[tuple[str, str | None]] = []

    async def backend(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body.get("prompt", "")
        if prompt.startswith("Z") and "hold" in prompt:
            tag = "blocker"
        elif prompt.startswith("A") and "next" in prompt:
            tag = "convA"
        elif prompt.startswith("B") and "turn2" in prompt:
            tag = "warmB"
        elif prompt.startswith("B"):
            tag = "coldB"
        else:
            tag = "seed"

        if request.url.host == "prefill0":
            if tag == "coldB":
                cold_b_in_prefill.set()
                await rank0_occupied.wait()
            return httpx.Response(
                200,
                json={
                    "kv_transfer_params": {"uuid": "u"},
                    "usage": {"prompt_tokens": 8},
                },
            )
        dp_rank = request.headers.get("X-data-parallel-rank")
        seen_decode_ranks.append((tag, dp_rank))
        if tag == "blocker":
            rank0_occupied.set()
            await release_rank0.wait()
        return httpx.Response(200, content=b'data: {"choices": [{"text": "ok"}]}\n\n')

    for name in [n for n in os.environ if n.startswith("PROXY_")]:
        monkeypatch.delenv(name)
    for k, v in {
        "PROXY_DECODE_DP_SIZE": "2",
        "PROXY_PREFIX_HASH_CHUNK": "64",
        "PROXY_DECODE_MAX_INFLIGHT": "1",
        "PROXY_DECODE_ADMIT_POINT": "after_prefill",
        "PROXY_DECODE_REBIND_STICKY": "0",
        "PROXY_DECODE_SATURATED_INFLIGHT": "1",
    }.items():
        monkeypatch.setenv(k, v)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(backend)),
    )
    monkeypatch.setattr(
        _toy_proxy_server,
        "global_args",
        types.SimpleNamespace(
            prefiller_instances=[("prefill0", 8400)],
            decoder_instances=[("decode0", 9400)],
        ),
        raising=False,
    )

    async def send(app, prompt: str) -> None:
        resp = await _toy_proxy_server._handle_completions(
            "/v1/completions",
            _FakeRequest(
                app, {"model": "m", "prompt": prompt, "max_tokens": 4, "stream": True}
            ),
        )
        async for _ in resp.body_iterator:
            pass

    async def run() -> None:
        app = _toy_proxy_server.FastAPI()
        async with _toy_proxy_server.lifespan(app):
            assert app.state.decode_rebind_sticky is False
            assert app.state.decode_router.saturated_inflight == 1
            # Seed A and Z on rank 0, Y and W on rank 1 so placed=[2, 2] and next
            # cold turn routes to rank 0 at arrival.
            await send(app, "A" * 256)
            await send(app, "Y" * 256)
            await send(app, "Z" * 256)
            await send(app, "W" * 256)
            seen_decode_ranks.clear()

            # Cold B routes to rank 0 before prefill, then rank 0 becomes occupied
            # by sticky blocker Z while B is in prefill -> B rebinds 0 -> 1 after
            # prefill and transfers its chunk/session ownership to rank 1.
            cold_b_task = asyncio.create_task(send(app, "B" * 256))
            await cold_b_in_prefill.wait()
            blocker_task = asyncio.create_task(send(app, "Z" * 256 + " hold" * 20))
            await rank0_occupied.wait()

            await cold_b_task
            assert seen_decode_ranks[-1] == ("coldB", "1")
            assert app.state.decode_router.rebound == 1

            # Turn 2 of B now routes sticky to rank 1 (its rebound owner).
            await send(app, "B" * 256 + " turn2" * 20)
            assert seen_decode_ranks[-1] == ("warmB", "1")

            # Warm continuation of convA waits for rank 0 without rebinding.
            warm_task = asyncio.create_task(send(app, "A" * 256 + " next" * 20))
            await asyncio.sleep(0.02)
            assert not warm_task.done()
            release_rank0.set()
            await asyncio.gather(blocker_task, warm_task)
            assert seen_decode_ranks[-1] == ("convA", "0")
            assert app.state.decode_router.rebound == 1

    asyncio.run(run())
