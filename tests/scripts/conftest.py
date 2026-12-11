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
"""Shared local HTTP gateway fixture for script tests."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Callable, Sequence
from typing import Any

import pytest

_DEFAULT_METRICS_REPLY: tuple[int, bytes] = (
    200,
    b'vllm:cache_config_info{block_size="1296"} 1\n'
    b"vllm:num_requests_running 0\n"
    b"vllm:num_requests_waiting 0\n",
)
_DEFAULT_STREAM_CHUNKS: tuple[bytes, ...] = (
    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
    b"data: [DONE]\n\n",
)

# One valid answer for each case of task_configs/json_schema_default.yaml.
_VALID_JSON_SCHEMA_ANSWERS: dict[str, Any] = {
    "flat_json": {
        "users": [
            {
                "name": "Ada",
                "age": 36,
                "email": "ada@example.com",
                "is_active": True,
                "role": "admin",
            }
        ]
        * 10
    },
    "character_schema": {
        "name": "Harry Potter",
        "house": "Gryffindor",
        "blood status": "Half-blood",
        "occupation": "auror",
        "wand": {"wood": "Holly", "core": "Phoenix feather", "length": 11},
        "alive": "Alive",
        "patronus": "Stag",
        "bogart": "Dementor",
    },
    "tool_call_arguments": {
        "tool_name": "query_logs",
        "arguments": {"service": "gateway-router", "limit": 50, "severity": "ERROR"},
    },
}

ChatReply = tuple[int, dict[str, Any]]


def chat_completion(content: str, finish_reason: str = "stop") -> ChatReply:
    """A 200 chat completion with ``content`` as its text."""
    message = {"content": content}
    return 200, {"choices": [{"message": message, "finish_reason": finish_reason}]}


def _valid_json_schema_reply(payload: dict[str, Any]) -> ChatReply:
    case = payload["response_format"]["json_schema"]["name"]
    return chat_completion(json.dumps(_VALID_JSON_SCHEMA_ANSWERS[case]))


ModelsReply = tuple[int, bytes] | Callable[[], tuple[int, bytes] | None] | None


class _Gateway:
    """Lists ``model_ids`` at ``<prefix>/v1/models`` with optional bearer auth.

    Also serves ``/health`` (and ``/healthcheck``), ``/metrics`` (configurable
    via ``metrics_reply``), optional ``max_model_len`` in model cards, and SSE
    streaming replies on ``<prefix>/v1/chat/completions`` when ``stream`` is
    requested.

    ``models_reply`` replaces the model list with a raw ``(status, body)`` (or
    a callable returning one, or ``None`` to fall back to ``model_ids``).
    Non-streaming chat completions are answered by ``chat_reply``, which by
    default gives each case of ``task_configs/json_schema_default.yaml`` a
    valid answer.
    """

    def __init__(
        self,
        prefix: str,
        model_ids: list[str],
        required_api_key: str | None = None,
        models_reply: ModelsReply = None,
        chat_reply: Callable[[dict[str, Any]], ChatReply] = _valid_json_schema_reply,
        *,
        max_model_len: int | None = None,
        metrics_reply: tuple[int, bytes] | None = _DEFAULT_METRICS_REPLY,
        stream_chunks: Sequence[bytes] = _DEFAULT_STREAM_CHUNKS,
    ):
        self.prefix = prefix
        self.model_ids = model_ids
        self.required_api_key = required_api_key
        self.models_reply = models_reply
        self.max_model_len = max_model_len
        self.metrics_reply = metrics_reply
        self.stream_chunks = tuple(stream_chunks)
        self._lock = threading.Lock()
        self.requests: list[tuple[str, str]] = []
        self.seen_auth_headers: list[str | None] = []
        self.chat_reply = chat_reply
        self.chat_requests: list[dict[str, Any]] = []
        gateway = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, status: int, obj: Any) -> None:
                self._reply_raw(status, json.dumps(obj).encode("utf-8"))

            def _reply_raw(
                self,
                status: int,
                body: bytes,
                content_type: str = "application/json",
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                with gateway._lock:
                    gateway.seen_auth_headers.append(self.headers.get("Authorization"))
                key = gateway.required_api_key
                if key is None or self.headers.get("Authorization") == f"Bearer {key}":
                    return True
                self._reply(401, {"error": "unauthorized"})
                return False

            def do_GET(self) -> None:
                with gateway._lock:
                    gateway.requests.append(("GET", self.path))
                if not self._authorized():
                    return
                if self.path in (
                    f"{gateway.prefix}/health",
                    "/health",
                    "/healthcheck",
                ):
                    self._reply(200, {"status": "ok"})
                    return
                if self.path in (f"{gateway.prefix}/metrics", "/metrics"):
                    if gateway.metrics_reply is None:
                        self._reply_raw(404, b"", "text/plain")
                    else:
                        status, body = gateway.metrics_reply
                        self._reply_raw(status, body, "text/plain")
                    return
                if self.path != f"{gateway.prefix}/v1/models":
                    self._reply(404, {})
                    return
                override = (
                    gateway.models_reply()
                    if callable(gateway.models_reply)
                    else gateway.models_reply
                )
                if override is not None:
                    self._reply_raw(*override)
                else:
                    cards: list[dict[str, Any]] = []
                    for model_id in gateway.model_ids:
                        card: dict[str, Any] = {"id": model_id}
                        if gateway.max_model_len is not None:
                            card["max_model_len"] = gateway.max_model_len
                        cards.append(card)
                    self._reply(200, {"data": cards})

            def do_POST(self) -> None:
                with gateway._lock:
                    gateway.requests.append(("POST", self.path))
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if not self._authorized():
                    return
                if self.path != f"{gateway.prefix}/v1/chat/completions":
                    self._reply(404, {})
                    return
                payload = json.loads(body.decode("utf-8") or "{}")
                with gateway._lock:
                    gateway.chat_requests.append(payload)
                if payload.get("stream"):
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in gateway.stream_chunks:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return
                self._reply(*gateway.chat_reply(payload))

        class Server(http.server.ThreadingHTTPServer):
            # eval_json_schema.py connects up to 16 times at once. The default
            # backlog of 5 drops some of those, and each retry takes a second.
            request_queue_size = 32
            daemon_threads = True

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}{prefix}"
        # A short poll, so closing a gateway after each test does not wait 0.5 s.
        threading.Thread(
            target=self._server.serve_forever, args=(0.05,), daemon=True
        ).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def make_gateway():
    gateways: list[_Gateway] = []

    def _make(
        prefix: str = "",
        model_ids: list[str] | None = None,
        required_api_key: str | None = None,
        models_reply: ModelsReply = None,
        chat_reply: Callable[[dict[str, Any]], ChatReply] = _valid_json_schema_reply,
        *,
        max_model_len: int | None = None,
        metrics_reply: tuple[int, bytes] | None = _DEFAULT_METRICS_REPLY,
        stream_chunks: Sequence[bytes] = _DEFAULT_STREAM_CHUNKS,
    ) -> _Gateway:
        gateways.append(
            _Gateway(
                prefix,
                ["moonshotai/Kimi-K3"] if model_ids is None else model_ids,
                required_api_key=required_api_key,
                models_reply=models_reply,
                chat_reply=chat_reply,
                max_model_len=max_model_len,
                metrics_reply=metrics_reply,
                stream_chunks=stream_chunks,
            )
        )
        return gateways[-1]

    yield _make
    for gateway in gateways:
        gateway.close()
