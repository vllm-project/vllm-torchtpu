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

import asyncio
import importlib.util
import itertools
import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request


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


_REJECTED = {"error": {"message": "min_tokens must be at most max_tokens"}}


def _proxy_client(
    prefill: Callable[[httpx.Request], httpx.Response],
    decode: Callable[[httpx.Request], httpx.Response],
) -> TestClient:
    """A client for the proxy app, with handlers standing in for both servers.

    The lifespan, which would connect to real servers, is not run.
    """
    state = _toy_proxy_server.app.state
    state.prefill_clients = [
        {
            "client": httpx.AsyncClient(
                transport=httpx.MockTransport(prefill), base_url="http://prefill"
            ),
            "id": 0,
        }
    ]
    state.prefill_iterator = itertools.cycle([0])
    state.decode_clients = [
        {
            "client": httpx.AsyncClient(
                transport=httpx.MockTransport(decode), base_url="http://decode"
            ),
            "id": 0,
        }
    ]
    state.decode_router = _toy_proxy_server._DecodeRouter(1, "round_robin", 3600.0)
    return TestClient(_toy_proxy_server.app, raise_server_exceptions=False)


def _prefill_ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"kv_transfer_params": {"uuid": "kv-1"}})


def _decode_ok(request: httpx.Request) -> httpx.Response:
    assert json.loads(request.content)["kv_transfer_params"] == {"uuid": "kv-1"}
    return httpx.Response(200, json={"choices": [{"text": "hi"}]})


def _rejects(request: httpx.Request) -> httpx.Response:
    return httpx.Response(400, json=_REJECTED)


def _never_called(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected request to {request.url}")


def _completion(client: TestClient) -> httpx.Response:
    return client.post("/v1/completions", json={"model": "m", "prompt": "hello"})


def test_proxy_streams_decode_response() -> None:
    response = _completion(_proxy_client(_prefill_ok, _decode_ok))

    assert response.status_code == 200
    assert response.json() == {"choices": [{"text": "hi"}]}


def test_proxy_relays_every_chunk_of_a_decode_stream() -> None:
    chunks = [b"data: one\n\n", b"data: two\n\n", b"data: [DONE]\n\n"]

    async def body():
        for chunk in chunks:
            yield chunk

    def decode(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    response = _completion(_proxy_client(_prefill_ok, decode))

    assert response.status_code == 200
    assert response.content == b"".join(chunks)
    assert _toy_proxy_server.app.state.decode_router.inflight == [0]


def test_proxy_passes_prefill_4xx_to_client(capsys) -> None:
    response = _completion(_proxy_client(_rejects, _never_called))

    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.json() == _REJECTED
    assert "HTTP 400 from http://prefill/v1/completions " in capsys.readouterr().out


def test_proxy_passes_decode_4xx_to_client(capsys) -> None:
    client = _proxy_client(_prefill_ok, _rejects)

    response = _completion(client)

    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.json() == _REJECTED
    assert _toy_proxy_server.app.state.decode_router.inflight == [0]
    out = capsys.readouterr().out
    assert "HTTP 400 from http://decode/v1/completions " in out
    assert "[UNSAFE-DECODE]" not in out


def _overloaded(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"error": {"message": "overloaded"}})


@pytest.mark.parametrize("failing_hop", ["prefill", "decode"])
def test_proxy_answers_500_for_backend_5xx(failing_hop, capsys) -> None:
    if failing_hop == "prefill":
        client = _proxy_client(_overloaded, _never_called)
    else:
        client = _proxy_client(_prefill_ok, _overloaded)

    response = _completion(client)

    assert response.status_code == 500
    assert _toy_proxy_server.app.state.decode_router.inflight == [0]
    unsafe_logged = "[UNSAFE-DECODE]" in capsys.readouterr().out
    assert unsafe_logged == (failing_hop == "decode")


def _request(receive) -> Request:
    return Request({"type": "http"}, receive)


def test_first_chunk_wait_closes_decode_when_client_disconnects() -> None:
    closed = []

    async def never_yields():
        try:
            await asyncio.Event().wait()
            yield b"unreachable"
        finally:
            closed.append(True)

    async def client_gone():
        return {"type": "http.disconnect"}

    # Times out, rather than hangs, if the wait ignores the disconnect.
    first = asyncio.run(
        asyncio.wait_for(
            _toy_proxy_server._first_chunk_or_disconnect(
                _request(client_gone), never_yields()
            ),
            timeout=5,
        )
    )

    assert first is None
    assert closed == [True]


def test_first_chunk_wait_returns_chunk_while_client_stays() -> None:
    async def two_chunks():
        yield b"a"
        yield b"b"

    async def client_stays():
        await asyncio.Event().wait()
        return {}

    first = asyncio.run(
        _toy_proxy_server._first_chunk_or_disconnect(
            _request(client_stays), two_chunks()
        )
    )

    assert first == b"a"


def test_proxy_releases_decode_when_client_disconnects_first() -> None:
    async def run() -> tuple[int, bool]:
        decode_started = asyncio.Event()
        decode_closed = asyncio.Event()

        async def silent_body():
            try:
                decode_started.set()
                await asyncio.Event().wait()
                yield b"unreachable"
            finally:
                decode_closed.set()

        def decode(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=silent_body())

        _proxy_client(_prefill_ok, decode)
        body = json.dumps({"model": "m", "prompt": "hello"}).encode()
        sent_body = False

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            await decode_started.wait()
            return {"type": "http.disconnect"}

        statuses = []

        async def send(message):
            if message["type"] == "http.response.start":
                statuses.append(message["status"])

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/completions",
            "raw_path": b"/v1/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("client", 1),
            "server": ("proxy", 80),
        }
        await asyncio.wait_for(_toy_proxy_server.app(scope, receive, send), 5)
        return statuses[0], decode_closed.is_set()

    status, decode_closed = asyncio.run(run())

    assert status == 499
    assert decode_closed
    assert _toy_proxy_server.app.state.decode_router.inflight == [0]


def test_first_chunk_wait_raises_when_receive_fails() -> None:
    async def never_yields():
        await asyncio.Event().wait()
        yield b"unreachable"

    async def receive_fails():
        raise RuntimeError("receive failed")

    with pytest.raises(RuntimeError, match="receive failed"):
        asyncio.run(
            asyncio.wait_for(
                _toy_proxy_server._first_chunk_or_disconnect(
                    _request(receive_fails), never_yields()
                ),
                timeout=5,
            )
        )


def test_first_chunk_wait_prefers_disconnect_when_both_arrive_together() -> None:
    async def yields_at_once():
        yield b"a"

    async def client_gone():
        return {"type": "http.disconnect"}

    first = asyncio.run(
        asyncio.wait_for(
            _toy_proxy_server._first_chunk_or_disconnect(
                _request(client_gone), yields_at_once()
            ),
            timeout=5,
        )
    )

    assert first is None
