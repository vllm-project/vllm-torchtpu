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
"""Toy proxy under agentic-size bodies: event-loop lag and the prefill retry
that is allowed only before the first response byte."""

import asyncio
import importlib.util
import json
import time
from pathlib import Path

import httpx
import pytest


def _load_toy_proxy_server():
    path = (
        Path(__file__).resolve().parents[2] / "examples" / "disagg" / "toy_proxy_server.py"
    )
    spec = importlib.util.spec_from_file_location("toy_proxy_server_bigbody", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tps = _load_toy_proxy_server()

# ~0.7M tokens at ~4 characters per token, as chat messages of an agentic trace.
_TOKENS = 700_000


def _big_messages(tokens: int = _TOKENS) -> list[dict]:
    word = "token "
    per_msg = 20_000
    msgs = [{"role": "system", "content": "You are a coding agent."}]
    left = tokens
    i = 0
    while left > 0:
        n = min(per_msg, left)
        msgs.append({"role": "user" if i % 2 else "assistant", "content": word * n})
        left -= n
        i += 1
    return msgs


def _big_body() -> bytes:
    return json.dumps({"model": "m", "messages": _big_messages(), "stream": True}).encode()


async def _max_lag_while(coro_factory, tick_s: float = 0.005) -> tuple[float, object]:
    """Run ``coro_factory()`` while a ticker measures the worst event-loop lag (s)."""
    loop = asyncio.get_running_loop()
    worst = 0.0
    done = asyncio.Event()

    async def ticker():
        nonlocal worst
        while not done.is_set():
            t0 = loop.time()
            await asyncio.sleep(tick_s)
            worst = max(worst, loop.time() - t0 - tick_s)

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    try:
        result = await coro_factory()
    finally:
        done.set()
        await task
    return worst, result


def test_sorted_json_prefix_matches_full_dump() -> None:
    bodies = [
        [],
        [{"role": "user", "content": "hi"}],
        [{"b": 1, "a": [1, 2]}, {"role": "x", "content": "y" * 50}] * 30,
        _big_messages(50_000),
        {"z": 1, "a": "b"},
        "plain prompt " * 1000,
    ]
    for body in bodies:
        for n in (1, 7, 100, 4096, 10**7):
            want = (body if isinstance(body, str) else json.dumps(body, sort_keys=True))[:n]
            assert tps._sorted_json_prefix(body, n) == want


def test_affinity_key_unchanged_for_big_bodies() -> None:
    msgs = _big_messages()
    import hashlib

    want = hashlib.sha1(json.dumps(msgs, sort_keys=True)[:4096].encode()).hexdigest()
    assert tps.affinity_key({"messages": msgs}, 4096) == want


def test_offloop_parse_and_serialize_07m_token_body_keeps_loop_responsive() -> None:
    raw = _big_body()
    assert len(raw) > tps._BODY_OFFLOOP_MIN_BYTES

    async def handle():
        req = await tps._loads_maybe_offloop(raw)
        key = tps.affinity_key(req, 4096)
        p_body = await tps._dumps_maybe_offloop(req, len(raw))
        d_body = await tps._dumps_maybe_offloop(req, len(raw))
        return req, key, p_body, d_body

    lag, (req, key, p_body, d_body) = asyncio.run(_max_lag_while(handle))
    assert req["messages"][-1]["content"].startswith("token ")
    assert key is not None and json.loads(p_body) == req and p_body == d_body
    # Inline json.loads + 3 dumps of a ~4 MB body block the loop for >100 ms on
    # this VM class; off-loop, the ticker keeps waking on time.
    assert lag < 0.1, f"event loop lag {lag * 1000:.0f} ms"


def test_slow_parse_is_offloop_only_above_threshold(monkeypatch) -> None:
    """Deterministic form: a JSON parse that holds the GIL-free thread 0.3 s
    stalls the loop inline but not off-loop."""
    real_loads = json.loads

    class _SlowJson:
        dumps = staticmethod(json.dumps)

        @staticmethod
        def loads(b):
            time.sleep(0.3)
            return real_loads(b)

    monkeypatch.setattr(tps, "json", _SlowJson)
    body = b'{"messages": []}'

    monkeypatch.setattr(tps, "_BODY_OFFLOOP_MIN_BYTES", 1)
    lag_off, _ = asyncio.run(_max_lag_while(lambda: tps._loads_maybe_offloop(body)))
    monkeypatch.setattr(tps, "_BODY_OFFLOOP_MIN_BYTES", 10**9)
    lag_in, _ = asyncio.run(_max_lag_while(lambda: tps._loads_maybe_offloop(body)))
    assert lag_off < 0.15 <= 0.25 <= lag_in


class _BrokenAfterFirstChunk(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"partial":'
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")


def _client(handler) -> dict:
    return {"client": httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://p")}


def _post(client_info, phase="PREFILL"):
    return tps._post_with_retries(
        client_info, "/v1/chat/completions", {"messages": []}, {"X-Request-Id": "rid-1"}, "rid-1", phase
    )


def test_prefill_retries_once_with_fresh_id_before_first_byte() -> None:
    seen = []

    async def handler(request: httpx.Request):
        seen.append(request.headers["X-Request-Id"])
        if len(seen) == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json={"kv_transfer_params": {"uuid": 7}})

    resp = asyncio.run(_post(_client(handler)))
    assert resp.json()["kv_transfer_params"]["uuid"] == 7
    assert len(seen) == 2 and seen[0] == "rid-1" and seen[1] != "rid-1"


def test_prefill_retry_is_single_shot() -> None:
    calls = []

    async def handler(request):
        calls.append(1)
        raise httpx.ReadError("reset")

    with pytest.raises(httpx.ReadError):
        asyncio.run(_post(_client(handler)))
    assert len(calls) == 2


def test_no_retry_after_response_started() -> None:
    calls = []

    async def handler(request):
        calls.append(1)
        return httpx.Response(200, stream=_BrokenAfterFirstChunk())

    with pytest.raises(httpx.RemoteProtocolError):
        asyncio.run(_post(_client(handler)))
    assert len(calls) == 1


def test_no_fresh_id_retry_outside_prefill_or_when_disabled(monkeypatch) -> None:
    calls = []

    async def handler(request):
        calls.append(1)
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    with pytest.raises(httpx.RemoteProtocolError):
        asyncio.run(_post(_client(handler), phase="RENDER"))
    assert len(calls) == 1
    monkeypatch.setattr(tps, "_PREFILL_SAFE_RETRY", False)
    with pytest.raises(httpx.RemoteProtocolError):
        asyncio.run(_post(_client(handler)))
    assert len(calls) == 2


def test_connect_errors_still_retry_with_same_id(monkeypatch) -> None:
    monkeypatch.setattr(tps, "_RETRY_BASE_DELAY_S", 0.0)
    seen = []

    async def handler(request):
        seen.append(request.headers["X-Request-Id"])
        if len(seen) < 3:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"ok": True})

    assert asyncio.run(_post(_client(handler))).json() == {"ok": True}
    assert seen == ["rid-1"] * 3


def test_5xx_is_not_retried() -> None:
    calls = []

    async def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"error": "busy"})

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(_post(_client(handler)))
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# TCP counters around client connection bursts (PROXY_TCP_STATS_S)
# ---------------------------------------------------------------------------

_NETSTAT = """TcpExt: SyncookiesSent SyncookiesFailed TW PAWSActive ListenOverflows ListenDrops Other
TcpExt: {a} 0 {b} 0 {c} {d} 99
IpExt: InNoRoutes ListenOverflows
IpExt: 0 7
"""


def test_tcp_stats_reads_tcpext_only(tmp_path):
    p = tmp_path / "netstat"
    p.write_text(_NETSTAT.format(a=1, b=2, c=3, d=4))
    stats = tps._read_tcp_stats(str(p))
    assert stats == {
        "SyncookiesSent": 1, "SyncookiesFailed": 0, "TW": 2, "PAWSActive": 0,
        "ListenOverflows": 3, "ListenDrops": 4,
    }  # fmt: skip
    assert tps._read_tcp_stats(str(tmp_path / "missing")) == {}


def test_tcp_stats_logs_only_changed_counters(tmp_path):
    p = tmp_path / "netstat"
    p.write_text(_NETSTAT.format(a=1, b=2, c=3, d=4))
    mon = tps._TcpStatsMonitor(interval_s=1.0, path=str(p))
    assert mon.delta_line() is None
    p.write_text(_NETSTAT.format(a=1, b=5, c=10, d=11))
    assert mon.delta_line() == "PERF PROXY tcp_stats ListenDrops=+7 ListenOverflows=+7 TW=+3"
    assert mon.delta_line() is None


def test_tcp_stats_disabled_returns(tmp_path):
    mon = tps._TcpStatsMonitor(interval_s=0.0, path=str(tmp_path / "x"))
    asyncio.run(asyncio.wait_for(mon.run(), 1.0))
