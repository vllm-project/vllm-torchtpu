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
from pathlib import Path

import httpx
import pytest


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
_env_bool = _toy_proxy_server._env_bool
_replace_prompt_with_rendered_token_ids = (
    _toy_proxy_server._replace_prompt_with_rendered_token_ids
)
_has_non_text_chat_content = _toy_proxy_server._has_non_text_chat_content
_should_reuse_chat_prompt_token_ids = (
    _toy_proxy_server._should_reuse_chat_prompt_token_ids
)
_prepare_decode_request = _toy_proxy_server._prepare_decode_request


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


def test_prepare_decode_request_reuses_chat_prompt_token_ids_and_compacts() -> None:
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "A" * 1000},
        ],
        "stream": True,
        "max_tokens": 64,
    }
    kv_params = {"uuid": 42, "do_remote_prefill": True}
    prefill_resp = {
        "id": "chatcmpl-1",
        "kv_transfer_params": kv_params,
        "prompt_token_ids": [1, 10, 20, 30],
    }

    decode_req, reused = _prepare_decode_request(
        "/v1/chat/completions",
        req_data,
        kv_params,
        prefill_resp,
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )

    assert reused == 4
    assert decode_req["kv_transfer_params"]["prompt_token_ids"] == [1, 10, 20, 30]
    assert decode_req["kv_transfer_params"]["uuid"] == 42
    assert decode_req["messages"] == [{"role": "user", "content": ""}]
    assert "return_token_ids" not in decode_req
    # Originals must not be mutated.
    assert "prompt_token_ids" not in kv_params
    assert len(req_data["messages"]) == 2


def test_prepare_decode_request_preserves_role_when_no_gen_prompt() -> None:
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "partial"},
        ],
        "add_generation_prompt": False,
        "continue_final_message": True,
    }
    decode_req, reused = _prepare_decode_request(
        "/v1/chat/completions",
        req_data,
        {"uuid": 7},
        {"prompt_token_ids": [5, 6]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused == 2
    assert decode_req["messages"] == [{"role": "assistant", "content": ""}]


def test_prepare_decode_request_skips_compaction_for_tool_role_without_gen_prompt() -> (
    None
):
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ],
        "add_generation_prompt": False,
    }
    decode_req, reused = _prepare_decode_request(
        "/v1/chat/completions",
        req_data,
        {"uuid": 7},
        {"prompt_token_ids": [5, 6]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused == 2
    assert decode_req["kv_transfer_params"]["prompt_token_ids"] == [5, 6]
    assert decode_req["messages"] == req_data["messages"]


def test_prepare_decode_request_bypasses_multimodal_and_echo() -> None:
    mm_req = {
        "model": "test-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
                ],
            }
        ],
    }
    assert _has_non_text_chat_content(mm_req["messages"]) is True
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", mm_req, enabled=True
        )
        is False
    )

    decode_mm, reused_mm = _prepare_decode_request(
        "/v1/chat/completions",
        mm_req,
        {"uuid": 9},
        {"prompt_token_ids": [1, 2, 3]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused_mm is None
    assert "prompt_token_ids" not in decode_mm["kv_transfer_params"]
    assert decode_mm["messages"] == mm_req["messages"]

    echo_req = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "echo": True,
    }
    decode_echo, reused_echo = _prepare_decode_request(
        "/v1/chat/completions",
        echo_req,
        {"uuid": 10},
        {"prompt_token_ids": [1, 2]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused_echo is None
    assert decode_echo["messages"] == echo_req["messages"]


def test_prepare_decode_request_handles_missing_or_malformed_token_ids(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_toy_proxy_server, "_WARNED_PROMPT_TOKEN_IDS_FALLBACK", False)
    req_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    with caplog.at_level("WARNING", logger=_toy_proxy_server.logger.name):
        for bad_resp in [
            {},
            {"prompt_token_ids": None},
            {"prompt_token_ids": []},
            {"prompt_token_ids": [True, 1]},
            {"prompt_token_ids": [-1, 2]},
        ]:
            decode_req, reused = _prepare_decode_request(
                "/v1/chat/completions",
                req_data,
                {"uuid": 11},
                bad_resp,
                reuse_prompt_token_ids=True,
                compact_messages=True,
            )
            assert reused is None
            assert "prompt_token_ids" not in decode_req["kv_transfer_params"]
            assert decode_req["messages"] == req_data["messages"]

    warnings = [
        r for r in caplog.records if "PROXY_REUSE_PROMPT_TOKEN_IDS" in r.message
    ]
    assert len(warnings) == 1
    assert "falling back" in warnings[0].message


def test_prepare_decode_request_skips_when_prefill_omits_kv_transfer_params() -> None:
    req_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    for empty_kv in (None, {}):
        decode_req, reused = _prepare_decode_request(
            "/v1/chat/completions",
            req_data,
            empty_kv,
            {"prompt_token_ids": [1, 2, 3]},
            reuse_prompt_token_ids=True,
            compact_messages=True,
        )
        assert reused is None
        assert "kv_transfer_params" not in decode_req
        assert decode_req["messages"] == req_data["messages"]


@pytest.mark.parametrize(
    ("raw", "default", "expected"),
    [
        (None, False, False),
        (None, True, True),
        ("", False, False),
        ("   ", True, True),
        ("0", True, False),
        ("false", True, False),
        ("NO", True, False),
        ("off", True, False),
        ("1", False, True),
        ("true", False, True),
        ("Yes", False, True),
        ("ON", False, True),
    ],
)
def test_env_bool_parses_explicit_literals_and_empty_default(
    monkeypatch: pytest.MonkeyPatch,
    raw: str | None,
    default: bool,
    expected: bool,
) -> None:
    name = "TEST_PROXY_BOOL_FLAG"
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    assert _env_bool(name, default) is expected


def test_env_bool_rejects_unrecognized_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_PROXY_BOOL_FLAG", "flase")
    with pytest.raises(ValueError, match="Invalid boolean value"):
        _env_bool("TEST_PROXY_BOOL_FLAG", False)


@pytest.mark.parametrize(
    ("reuse_env", "compact_env", "expect_reused", "expect_compacted"),
    [
        (None, None, False, False),
        ("", "", False, False),
        ("0", "0", False, False),
        ("false", "off", False, False),
        ("1", "0", True, False),
        ("true", "false", True, False),
        ("1", "1", True, True),
        ("on", "yes", True, True),
    ],
)
def test_env_vars_control_prepare_decode_request_defaults(
    monkeypatch: pytest.MonkeyPatch,
    reuse_env: str | None,
    compact_env: str | None,
    expect_reused: bool,
    expect_compacted: bool,
) -> None:
    if reuse_env is None:
        monkeypatch.delenv("PROXY_REUSE_PROMPT_TOKEN_IDS", raising=False)
    else:
        monkeypatch.setenv("PROXY_REUSE_PROMPT_TOKEN_IDS", reuse_env)
    if compact_env is None:
        monkeypatch.delenv("PROXY_COMPACT_DECODE_MESSAGES", raising=False)
    else:
        monkeypatch.setenv("PROXY_COMPACT_DECODE_MESSAGES", compact_env)

    reloaded = _load_toy_proxy_server()
    req_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello world"}],
    }
    decode_req, reused = reloaded._prepare_decode_request(
        "/v1/chat/completions",
        req_data,
        {"uuid": 19},
        {"prompt_token_ids": [10, 20, 30]},
    )

    if expect_reused:
        assert reused == 3
        assert decode_req["kv_transfer_params"]["prompt_token_ids"] == [10, 20, 30]
    else:
        assert reused is None
        assert "prompt_token_ids" not in decode_req["kv_transfer_params"]

    if expect_compacted:
        assert decode_req["messages"] == [{"role": "user", "content": ""}]
    else:
        assert decode_req["messages"] == req_data["messages"]


def test_prepare_decode_request_respects_disable_and_no_compact_flags() -> None:
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ],
    }
    assert _has_non_text_chat_content(req_data["messages"]) is False

    decode_no_compact, reused = _prepare_decode_request(
        "/v1/chat/completions",
        req_data,
        {"uuid": 12},
        {"prompt_token_ids": [10, 20]},
        reuse_prompt_token_ids=True,
        compact_messages=False,
    )
    assert reused == 2
    assert decode_no_compact["kv_transfer_params"]["prompt_token_ids"] == [10, 20]
    assert decode_no_compact["messages"] == req_data["messages"]

    decode_disabled, reused_off = _prepare_decode_request(
        "/v1/chat/completions",
        req_data,
        {"uuid": 12},
        {"prompt_token_ids": [10, 20]},
        reuse_prompt_token_ids=False,
        compact_messages=True,
    )
    assert reused_off is None
    assert "prompt_token_ids" not in decode_disabled["kv_transfer_params"]
    assert decode_disabled["messages"] == req_data["messages"]


def test_chat_completions_e2e_proxy_reuses_prefill_token_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_prefill: list[dict] = []
    seen_decode: list[dict] = []

    def prefill_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_prefill.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-p",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "x"}}
                ],
                "kv_transfer_params": {"uuid": 999},
                "prompt_token_ids": [101, 202, 303],
            },
        )

    def decode_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_decode.append(body)
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    router = _toy_proxy_server._DecodeRouter(1, "round_robin", 0.0)
    monkeypatch.setattr(_toy_proxy_server, "_REUSE_PROMPT_TOKEN_IDS", True)
    monkeypatch.setattr(_toy_proxy_server, "_COMPACT_DECODE_MESSAGES", True)

    async def _run() -> None:
        app = _toy_proxy_server.app
        prefill_client = httpx.AsyncClient(
            transport=httpx.MockTransport(prefill_handler), base_url="http://prefill"
        )
        decode_client = httpx.AsyncClient(
            transport=httpx.MockTransport(decode_handler), base_url="http://decode"
        )
        monkeypatch.setattr(
            app.state,
            "prefill_clients",
            [{"client": prefill_client, "host": "prefill", "port": 8400, "id": 0}],
            raising=False,
        )
        monkeypatch.setattr(
            app.state,
            "decode_clients",
            [{"client": decode_client, "host": "decode", "port": 9400, "id": 0}],
            raising=False,
        )
        monkeypatch.setattr(
            app.state, "prefill_iterator", itertools.cycle([0]), raising=False
        )
        monkeypatch.setattr(app.state, "decode_router", router, raising=False)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "long prompt"}],
                        "stream": True,
                        "max_tokens": 16,
                    },
                )
                assert resp.status_code == 200
                assert b'"content":"ok"' in resp.content
        finally:
            await prefill_client.aclose()
            await decode_client.aclose()

    asyncio.run(_run())

    assert len(seen_prefill) == 1
    assert seen_prefill[0]["return_token_ids"] is True
    assert seen_prefill[0]["messages"] == [{"role": "user", "content": "long prompt"}]
    assert seen_prefill[0]["max_tokens"] == 1
    assert seen_prefill[0]["stream"] is False

    assert len(seen_decode) == 1
    assert seen_decode[0]["kv_transfer_params"] == {
        "uuid": 999,
        "prompt_token_ids": [101, 202, 303],
    }
    assert seen_decode[0]["messages"] == [{"role": "user", "content": ""}]
    assert "return_token_ids" not in seen_decode[0]
    assert seen_decode[0]["stream"] is True
    assert seen_decode[0]["max_tokens"] == 16
    assert router.inflight == [0]
    assert router.dispatched == [1]
