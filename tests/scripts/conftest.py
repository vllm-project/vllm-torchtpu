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
from collections.abc import Callable
from typing import Any

import pytest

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


class _Gateway:
    """Lists ``model_ids`` at ``<prefix>/v1/models`` with optional bearer auth.

    ``models_reply`` replaces the model list with a raw ``(status, body)``.
    Chat completions are answered by ``chat_reply``, which by default gives
    each case of ``task_configs/json_schema_default.yaml`` a valid answer.
    """

    def __init__(
        self,
        prefix: str,
        model_ids: list[str],
        required_api_key: str | None = None,
        models_reply: tuple[int, bytes] | None = None,
        chat_reply: Callable[[dict[str, Any]], ChatReply] = _valid_json_schema_reply,
    ):
        self.prefix = prefix
        self.model_ids = model_ids
        self.required_api_key = required_api_key
        self.models_reply = models_reply
        self._lock = threading.Lock()
        self.seen_auth_headers: list[str | None] = []
        self.chat_reply = chat_reply
        self.chat_requests: list[dict[str, Any]] = []
        gateway = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, status: int, obj: Any) -> None:
                self._reply_raw(status, json.dumps(obj).encode("utf-8"))

            def _reply_raw(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                key = gateway.required_api_key
                if key is None or self.headers.get("Authorization") == f"Bearer {key}":
                    return True
                self._reply(401, {"error": "unauthorized"})
                return False

            def do_GET(self) -> None:
                with gateway._lock:
                    gateway.seen_auth_headers.append(self.headers.get("Authorization"))
                if not self._authorized():
                    return
                if self.path != f"{gateway.prefix}/v1/models":
                    self._reply(404, {})
                elif gateway.models_reply is not None:
                    self._reply_raw(*gateway.models_reply)
                else:
                    ids = [{"id": model_id} for model_id in gateway.model_ids]
                    self._reply(200, {"data": ids})

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if not self._authorized():
                    return
                if self.path != f"{gateway.prefix}/v1/chat/completions":
                    self._reply(404, {})
                    return
                payload = json.loads(body)
                with gateway._lock:
                    gateway.chat_requests.append(payload)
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
        prefix: str,
        model_ids: list[str],
        required_api_key: str | None = None,
        models_reply: tuple[int, bytes] | None = None,
        chat_reply: Callable[[dict[str, Any]], ChatReply] = _valid_json_schema_reply,
    ) -> _Gateway:
        gateways.append(
            _Gateway(
                prefix,
                model_ids,
                required_api_key=required_api_key,
                models_reply=models_reply,
                chat_reply=chat_reply,
            )
        )
        return gateways[-1]

    yield _make
    for gateway in gateways:
        gateway.close()
