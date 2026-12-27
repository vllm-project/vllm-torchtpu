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


# -- xPyD routing: prefix affinity (P) and affinity + free KV (D) ------------

_PrefillRouter = _toy_proxy_server._PrefillRouter
_DecodeRouter = _toy_proxy_server._DecodeRouter
affinity_key = _toy_proxy_server.affinity_key
parse_engine_metrics = _toy_proxy_server.parse_engine_metrics


def test_affinity_key_uses_message_prefix_only() -> None:
    base = [{"role": "system", "content": "x" * 5000}]
    a = affinity_key({"messages": base + [{"role": "user", "content": "a"}]}, 4096)
    b = affinity_key({"messages": base + [{"role": "user", "content": "b"}]}, 4096)
    c = affinity_key({"messages": [{"role": "system", "content": "y" * 5000}]}, 4096)
    assert a == b != c
    assert affinity_key({"prompt": "hello"}, 16) is not None
    assert affinity_key({}, 16) is None


def test_prefill_affinity_sticks_and_rehomes_on_overload() -> None:
    r = _PrefillRouter(2, "affinity", slack=2)
    picks = [r.acquire("k") for _ in range(4)]
    # Sticky until the instance runs more than slack (2) above the other.
    assert picks == [picks[0]] * 3 + [1 - picks[0]]
    assert r.rehomed == 1
    assert r.acquire("k") == 1 - picks[0]
    r.release(picks[0])
    assert r.inflight == [2, 2]


def test_prefill_round_robin_ignores_key() -> None:
    r = _PrefillRouter(2, "round_robin")
    assert [r.acquire("k") for _ in range(4)] == [0, 1, 0, 1]


def test_parse_engine_metrics_sums_label_sets() -> None:
    text = (
        "# HELP vllm:kv_cache_usage_perc x\n"
        'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.5\n'
        'vllm:num_requests_running{engine="0"} 12.0\n'
        'vllm:num_requests_running{engine="1"} 3.0\n'
        "vllm:num_requests_waiting 1\n"
        "vllm:other_metric 7\n"
    )
    assert parse_engine_metrics(text) == {
        "kv_cache_usage_perc": 0.5,
        "num_requests_running": 15.0,
        "num_requests_waiting": 1.0,
    }


def test_decode_affinity_kv_prefers_free_kv_and_sticks() -> None:
    r = _DecodeRouter(2, "affinity_kv", 0, max_num_seqs=64, slack=0.15)
    r.metrics = [
        {"kv_cache_usage_perc": 0.6, "num_requests_running": 30},
        {"kv_cache_usage_perc": 0.2, "num_requests_running": 10},
    ]
    assert r.acquire("a") == 1
    # Sticky while within slack, even if the other gets slightly better.
    r.metrics[0] = {"kv_cache_usage_perc": 0.15, "num_requests_running": 8}
    assert r.acquire("a") == 1
    # Re-home once the sticky one is clearly worse or near KV-full.
    r.metrics[1] = {"kv_cache_usage_perc": 0.95, "num_requests_running": 40}
    assert r.acquire("a") == 0 and r.rehomed == 1
    assert r.acquire("a") == 0


def test_decode_least_loaded_unchanged_with_key() -> None:
    r = _DecodeRouter(2, "least_loaded", 0)
    i = r.acquire("k")
    assert r.acquire("k") != i


def test_keepalive_listen_socket_sets_and_inherits_probes(monkeypatch):
    """PROXY_TCP_KEEPIDLE_S > 0: the listening socket carries SO_KEEPALIVE and
    the idle / interval / count settings, and an accepted connection inherits
    them (Linux), so every client socket gets server-side probes."""
    import socket

    monkeypatch.setenv("PROXY_TCP_KEEPINTVL_S", "7")
    monkeypatch.setenv("PROXY_TCP_KEEPCNT", "3")
    lsock = _toy_proxy_server._keepalive_listen_socket("127.0.0.1", 0, 45)
    try:
        lsock.listen(4)
        client = socket.create_connection(lsock.getsockname(), timeout=5)
        conn, _ = lsock.accept()
        try:
            for s in (lsock, conn):
                assert s.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
                assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 45
                assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == 7
                assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == 3
        finally:
            conn.close()
            client.close()
    finally:
        lsock.close()


def test_keepalive_default_off(monkeypatch):
    """Without PROXY_TCP_KEEPIDLE_S the proxy keeps uvicorn's own bind path."""
    monkeypatch.delenv("PROXY_TCP_KEEPIDLE_S", raising=False)
    assert _toy_proxy_server._env_int("PROXY_TCP_KEEPIDLE_S", 0) == 0
