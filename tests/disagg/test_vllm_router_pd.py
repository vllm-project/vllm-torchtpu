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

"""vllm-router's prefill/decode mode speaks the toy proxy's two-hop protocol.

The image ships vllm-router (docker/Dockerfile, stage `router-build`) and
k3_agentx_client_pod.sh starts it in place of examples/disagg/toy_proxy_server.py
when a config sets AGENTX_PROXY=router. The engines see the same two hops
either way: the prefill request with max_tokens=1 and no streaming, then the
decode request carrying the kv_transfer_params the prefill answered with.
Two stub engines record what the router sends them.
"""

import contextlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

PREFILL_KV_PARAMS = {
    "uuid": 4242,
    "remote_block_ids": [3, 4, 5],
    "remote_host": "10.0.0.7",
    "remote_port": 5555,
}
DECODE_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "4"}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
]
_DEFAULT_METRICS = (
    'vllm:kv_cache_usage_perc{engine="0"} 0.0\n'
    'vllm:num_requests_running{engine="0"} 0\n'
    'vllm:num_requests_waiting{engine="0"} 0\n'
)


def _router_binary() -> str | None:
    return shutil.which("vllm-router") or (
        "/usr/local/bin/vllm-router"
        if os.access("/usr/local/bin/vllm-router", os.X_OK)
        else None
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _render_token_ids(body: dict) -> list[int]:
    """Deterministically convert messages or prompt text to byte-level token IDs."""
    messages = body.get("messages")
    if isinstance(messages, list):
        raw = bytearray()
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "")
            content = msg.get("content")
            if content is None:
                content_str = ""
            elif isinstance(content, list):
                content_str = json.dumps(content, sort_keys=True)
            else:
                content_str = str(content)
            raw.extend(f"{role}:{content_str}".encode())
    else:
        prompt = body.get("prompt", "")
        raw = bytearray(str(prompt if prompt is not None else "").encode("utf-8"))
    return list(raw) if raw else [1]


class _StubEngine:
    """One engine's HTTP surface: health, a model card, metrics, server info,
    and a completions route whose request bodies are kept for the assertions."""

    def __init__(self, role: str, metrics_body: str | None = None):
        self.role = role
        self.requests: list[dict] = []
        self.render_requests: list[dict] = []
        self.metrics_body = _DEFAULT_METRICS if metrics_body is None else metrics_body
        self.metrics_scrapes = 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _json(self, code: int, body: dict | list):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/v1/models"):
                    self._json(
                        200,
                        {"object": "list", "data": [{"id": "m", "object": "model"}]},
                    )
                elif self.path.startswith("/get_server_info"):
                    self._json(
                        200,
                        {"model_id": "m", "data_parallel_size": 1},
                    )
                elif self.path.startswith("/metrics"):
                    stub.metrics_scrapes += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(stub.metrics_body.encode())
                else:
                    self._json(200, {"status": "ok"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                record = {
                    "path": self.path,
                    "body": body,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                }
                path = self.path.split("?", 1)[0]
                if path.endswith("/render"):
                    stub.render_requests.append(record)
                    self._json(200, {"token_ids": _render_token_ids(body)})
                    return
                if path.startswith("/tokenize"):
                    stub.render_requests.append(record)
                    self._json(200, {"tokens": _render_token_ids(body)})
                    return
                stub.requests.append(record)
                if stub.role == "prefill":
                    self._json(
                        200,
                        {
                            "id": "chatcmpl-prefill",
                            "object": "chat.completion",
                            "model": "m",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": ""},
                                    "finish_reason": "length",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 12,
                                "completion_tokens": 1,
                                "total_tokens": 13,
                            },
                            "kv_transfer_params": PREFILL_KV_PARAMS,
                        },
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for chunk in DECODE_CHUNKS:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _require_router_binary() -> str:
    binary = _router_binary()
    if binary is None:
        if os.environ.get("BUILDKITE") == "true":
            pytest.fail(
                "vllm-router is missing from the CI image "
                "(docker/Dockerfile, stage router-build)"
            )
        pytest.skip("vllm-router not installed")
    return binary


@contextlib.contextmanager
def _running_pd_router(
    prefills: list[_StubEngine],
    decodes: list[_StubEngine],
    extra_args: list[str],
):
    binary = _require_router_binary()
    port = _free_port()
    cmd = [
        binary,
        "--host", "127.0.0.1", "--port", str(port),
        "--vllm-pd-disaggregation",
        *[arg for p in prefills for arg in ("--prefill", p.url)],
        *[arg for d in decodes for arg in ("--decode", d.url)],
        "--worker-startup-timeout-secs", "60",
        "--prometheus-host", "127.0.0.1", "--prometheus-port", str(_free_port()),
        *extra_args,
    ]  # fmt: skip
    log_path = os.path.join(tempfile.gettempdir(), f"vllm_router_{port}.log")
    with open(log_path, "w") as log:
        router = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"

    def _log_tail() -> str:
        try:
            with open(log_path, errors="replace") as f:
                return f.read()[-2000:]
        except OSError as exc:
            return f"<unreadable: {exc}>"

    try:
        deadline = time.time() + 60
        while True:
            if router.poll() is not None:
                pytest.fail(
                    f"vllm-router exited with {router.returncode}; "
                    f"log: {log_path}\n{_log_tail()}"
                )
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() > deadline:
                pytest.fail(
                    f"vllm-router not healthy after 60s; log: {log_path}\n{_log_tail()}"
                )
            time.sleep(0.5)
        yield base
    finally:
        router.terminate()
        try:
            router.wait(timeout=10)
        except subprocess.TimeoutExpired:
            router.kill()
        for engine in (*prefills, *decodes):
            engine.close()


def _post_chat_stream(
    base: str, payload: dict, extra_headers: dict[str, str] | None = None
) -> list[str]:
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    lines: list[str] = []
    with urllib.request.urlopen(req, timeout=30) as response:
        assert response.status == 200
        assert response.headers.get("Content-Type", "").startswith("text/event-stream")
        for raw in response:
            line = raw.decode().strip()
            if line:
                lines.append(line)
    return lines


@pytest.fixture
def pd_router():
    prefill, decode = _StubEngine("prefill"), _StubEngine("decode")
    with _running_pd_router(
        [prefill],
        [decode],
        ["--policy", "consistent_hash", "--disable-retries"],
    ) as base:
        yield base, prefill, decode


def test_router_pd_two_hops_match_the_toy_proxy(pd_router):
    base, prefill, decode = pd_router
    request = {
        "model": "m",
        "messages": [{"role": "user", "content": "2+2?"}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    lines = _post_chat_stream(base, request)

    # Hop 1: prefill, one token, not streamed, told that decode happens elsewhere.
    assert len(prefill.requests) == 1, prefill.requests
    p = prefill.requests[0]
    assert p["path"] == "/v1/chat/completions"
    assert p["body"]["max_tokens"] == 1
    assert p["body"]["stream"] is False
    assert "stream_options" not in p["body"]
    assert p["body"]["messages"] == request["messages"]
    assert p["body"]["kv_transfer_params"]["do_remote_decode"] is True
    assert p["body"]["kv_transfer_params"]["do_remote_prefill"] is False

    # Hop 2: decode, the original request plus what prefill answered with.
    assert len(decode.requests) == 1, decode.requests
    d = decode.requests[0]
    assert d["path"] == "/v1/chat/completions"
    assert d["body"]["max_tokens"] == 32
    assert d["body"]["stream"] is True
    assert d["body"]["stream_options"] == {"include_usage": True}
    assert d["body"]["messages"] == request["messages"]
    assert d["body"]["kv_transfer_params"] == PREFILL_KV_PARAMS

    # Both hops carry the same request id, as the toy proxy's do.
    assert p["headers"].get("x-request-id")
    assert p["headers"]["x-request-id"] == d["headers"].get("x-request-id")

    # The client sees decode's stream, unchanged, through to [DONE].
    data = [line[len("data:") :].strip() for line in lines if line.startswith("data:")]
    assert data[-1] == "[DONE]", lines
    assert [json.loads(x) for x in data[:-1]] == DECODE_CHUNKS


def test_router_2p2d_cache_aware_prefill_affinity_and_min_tokens_clamp():
    prefills = [_StubEngine("prefill"), _StubEngine("prefill")]
    decodes = [_StubEngine("decode"), _StubEngine("decode")]
    with _running_pd_router(
        prefills,
        decodes,
        [
            "--prefill-policy",
            "cache_aware",
            "--decode-policy",
            "least_load",
            "--disable-retries",
        ],  # fmt: skip
    ) as base:
        opener = [
            {
                "role": "system",
                "content": "You are a concise assistant. " * 20,
            },
            {
                "role": "user",
                "content": "Summarize the key steps in a multi-turn P/D request. " * 10,
            },
        ]
        turn1 = {
            "model": "m",
            "messages": opener,
            "max_tokens": 32,
            "min_tokens": 16,
            "stream": True,
        }
        _post_chat_stream(base, turn1)

        p_hits = [i for i, p in enumerate(prefills) if p.requests]
        assert len(p_hits) == 1
        first_prefill = p_hits[0]
        assert prefills[first_prefill].requests[0]["body"].get("min_tokens", 0) <= 1
        d_hits = [d for d in decodes if d.requests]
        assert len(d_hits) == 1
        assert d_hits[0].requests[0]["body"].get("min_tokens") == 16

        turn2 = {
            "model": "m",
            "messages": [
                *opener,
                {"role": "assistant", "content": "Two hops: prefill then decode."},
                {"role": "user", "content": "What transfers between them?"},
            ],
            "max_tokens": 32,
            "stream": True,
        }
        _post_chat_stream(base, turn2)

        assert len(prefills[first_prefill].requests) == 2
        assert sum(len(p.requests) for p in prefills) == 2


def test_router_2p2d_program_scheduling_scrapes_metrics_and_avoids_saturated_decode():
    prefills = [_StubEngine("prefill"), _StubEngine("prefill")]
    d_busy = _StubEngine(
        "decode",
        metrics_body=(
            'vllm:kv_cache_usage_perc{engine="0"} 0.98\n'
            'vllm:num_requests_running{engine="0"} 16\n'
            'vllm:num_requests_waiting{engine="0"} 50\n'
        ),
    )
    d_idle = _StubEngine(
        "decode",
        metrics_body=(
            'vllm:kv_cache_usage_perc{engine="0"} 0.05\n'
            'vllm:num_requests_running{engine="0"} 0\n'
            'vllm:num_requests_waiting{engine="0"} 0\n'
        ),
    )
    sched_cfg = json.dumps(
        {
            "token_count_mode": "estimated",
            "metrics_interval_seconds": 0.05,
            "token_capacity_per_dp_rank": 100000,
            "enable_batch_gain_admission": False,
            "binding_strategy": "cache_aware",
        }
    )
    with _running_pd_router(
        prefills,
        [d_busy, d_idle],
        [
            "--prefill-policy",
            "cache_aware",
            "--decode-policy",
            "least_load",
            "--disable-retries",
            "--enable-program-scheduling",
            "--program-scheduling-config-json",
            sched_cfg,
        ],  # fmt: skip
    ) as base:
        deadline = time.time() + 5
        while (d_busy.metrics_scrapes < 1 or d_idle.metrics_scrapes < 1) and (
            time.time() < deadline
        ):
            time.sleep(0.05)
        assert d_busy.metrics_scrapes >= 1
        assert d_idle.metrics_scrapes >= 1

        req = {
            "model": "m",
            "messages": [{"role": "user", "content": "Hello world"}],
            "max_tokens": 32,
            "stream": True,
            "vllm_xargs": {
                "agentic_context": {
                    "program_id": "prog-1",
                    "expected_resume": True,
                    "kv_retention_ttl_seconds": 10.0,
                }
            },
        }
        _post_chat_stream(base, req)

        assert sum(len(p.requests) for p in prefills) == 1
        assert len(d_idle.requests) == 1
        assert len(d_busy.requests) == 0


def test_router_2p2d_prefill_session_affinity_pins_without_render():
    prefills = [_StubEngine("prefill"), _StubEngine("prefill")]
    decodes = [_StubEngine("decode"), _StubEngine("decode")]
    with _running_pd_router(
        prefills,
        decodes,
        [
            "--prefill-policy",
            "least_load",
            "--prefill-session-affinity",
            "hard",
            "--decode-policy",
            "least_load",
            "--decode-session-affinity",
            "off",
            "--disable-retries",
        ],  # fmt: skip
    ) as base:
        opener = [{"role": "user", "content": "First turn in session."}]
        _post_chat_stream(
            base,
            {"model": "m", "messages": opener, "max_tokens": 32, "stream": True},
            extra_headers={"x-session-id": "sess-1"},
        )
        p_hits = [i for i, p in enumerate(prefills) if p.requests]
        assert len(p_hits) == 1
        first_prefill = p_hits[0]

        _post_chat_stream(
            base,
            {
                "model": "m",
                "messages": [
                    *opener,
                    {"role": "assistant", "content": "Reply."},
                    {"role": "user", "content": "Second turn in session."},
                ],
                "max_tokens": 32,
                "stream": True,
            },
            extra_headers={"x-session-id": "sess-1"},
        )

        assert len(prefills[first_prefill].requests) == 2
        assert sum(len(p.requests) for p in prefills) == 2
        assert sum(len(d.requests) for d in decodes) == 2
        assert sum(len(p.render_requests) for p in prefills) == 0
