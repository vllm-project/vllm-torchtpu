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
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.utils import count_history_tool_calls
from vllm.renderers import chat_utils as vllm_chat_utils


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
_parse_args = _toy_proxy_server.parse_args
_replace_prompt_with_rendered_token_ids = (
    _toy_proxy_server._replace_prompt_with_rendered_token_ids
)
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


def test_parse_args_token_reuse_flags_and_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    defaults = _parse_args([])
    assert defaults.reuse_prompt_token_ids is False
    assert defaults.compact_decode_messages is False

    reuse_only = _parse_args(["--reuse-prompt-token-ids"])
    assert reuse_only.reuse_prompt_token_ids is True
    assert reuse_only.compact_decode_messages is False

    both = _parse_args(["--reuse-prompt-token-ids", "--compact-decode-messages"])
    assert both.reuse_prompt_token_ids is True
    assert both.compact_decode_messages is True

    with pytest.raises(SystemExit) as exc_info:
        _parse_args(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--reuse-prompt-token-ids" in help_text
    assert "--compact-decode-messages" in help_text


def test_should_reuse_chat_prompt_token_ids_gates() -> None:
    plain_req = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", plain_req, enabled=False
        )
        is False
    )
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", plain_req, enabled=True
        )
        is True
    )
    assert (
        _should_reuse_chat_prompt_token_ids("/v1/completions", plain_req, enabled=True)
        is False
    )

    # input_text is treated as text by vllm.renderers.chat_utils.has_non_text_content.
    input_text_req = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": [{"type": "input_text", "text": "hello"}]}
        ],
    }
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", input_text_req, enabled=True
        )
        is True
    )

    # Non-text multimodal parts, prompt_embeds reasoning, echo, and
    # return_prompt_text must all bypass token-ID reuse.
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
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", mm_req, enabled=True
        )
        is False
    )

    prompt_embeds_reasoning_req = {
        "model": "test-model",
        "messages": [
            {
                "role": "assistant",
                "content": "thinking",
                "reasoning": {"type": "prompt_embeds", "data": "AA=="},
            }
        ],
    }
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", prompt_embeds_reasoning_req, enabled=True
        )
        is False
    )

    echo_req = {**plain_req, "echo": True}
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", echo_req, enabled=True
        )
        is False
    )

    return_prompt_text_req = {**plain_req, "return_prompt_text": True}
    assert (
        _should_reuse_chat_prompt_token_ids(
            "/v1/chat/completions", return_prompt_text_req, enabled=True
        )
        is False
    )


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
    # Compacted payload must remain valid for pinned ChatCompletionRequest.
    parsed = ChatCompletionRequest.model_validate(decode_req)
    assert parsed.messages == [{"role": "user", "content": ""}]


@pytest.mark.parametrize(
    "extra_fields",
    [
        {"add_generation_prompt": False},
        {"continue_final_message": True},
        {"add_generation_prompt": False, "continue_final_message": True},
    ],
)
def test_prepare_decode_request_preserves_role_for_continuation_flags(
    extra_fields: dict[str, bool],
) -> None:
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "partial"},
        ],
        **extra_fields,
    }
    decode_req, reused = _prepare_decode_request(
        req_data,
        {"uuid": 7},
        {"prompt_token_ids": [5, 6]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused == 2
    assert decode_req["messages"] == [{"role": "assistant", "content": ""}]
    parsed = ChatCompletionRequest.model_validate(decode_req)
    assert parsed.messages == [{"role": "assistant", "content": ""}]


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
        req_data,
        {"uuid": 7},
        {"prompt_token_ids": [5, 6]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused == 2
    assert decode_req["kv_transfer_params"]["prompt_token_ids"] == [5, 6]
    assert decode_req["messages"] == req_data["messages"]


def test_prepare_decode_request_skips_compaction_when_assistant_has_tool_calls() -> (
    None
):
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "What is the weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "functions.get_weather:0",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "functions.get_weather:0",
                "content": '{"temp_f": 72}',
            },
            {"role": "user", "content": "Check Boston too."},
        ],
    }
    orig_parsed = ChatCompletionRequest.model_validate(req_data)
    assert count_history_tool_calls(orig_parsed) == 1

    decode_req, reused = _prepare_decode_request(
        req_data,
        {"uuid": 8},
        {"prompt_token_ids": [10, 20, 30]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused == 3
    assert decode_req["kv_transfer_params"]["prompt_token_ids"] == [10, 20, 30]
    assert decode_req["messages"] == req_data["messages"]

    decode_parsed = ChatCompletionRequest.model_validate(decode_req)
    assert count_history_tool_calls(decode_parsed) == 1

    # An assistant turn with empty tool_calls contributes 0 history tool calls
    # and can still be compacted.
    empty_tc_req = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi", "tool_calls": []},
            {"role": "user", "content": "follow up"},
        ],
    }
    assert (
        count_history_tool_calls(ChatCompletionRequest.model_validate(empty_tc_req))
        == 0
    )
    decode_empty_tc, reused_empty_tc = _prepare_decode_request(
        empty_tc_req,
        {"uuid": 9},
        {"prompt_token_ids": [1, 2]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused_empty_tc == 2
    assert decode_empty_tc["messages"] == [{"role": "user", "content": ""}]
    assert (
        count_history_tool_calls(ChatCompletionRequest.model_validate(decode_empty_tc))
        == 0
    )


def test_prepare_decode_request_does_not_rescan_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_if_called(messages):
        raise AssertionError("has_non_text_content must not be called a second time")

    monkeypatch.setattr(vllm_chat_utils, "has_non_text_content", _fail_if_called)

    req_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    decode_req, reused = _prepare_decode_request(
        req_data,
        {"uuid": 10},
        {"prompt_token_ids": [1, 2, 3]},
        reuse_prompt_token_ids=True,
        compact_messages=True,
    )
    assert reused == 3
    assert decode_req["kv_transfer_params"]["prompt_token_ids"] == [1, 2, 3]
    assert decode_req["messages"] == [{"role": "user", "content": ""}]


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
                req_data,
                {"uuid": 11},
                bad_resp,
                reuse_prompt_token_ids=True,
                compact_messages=True,
            )
            assert reused is None
            assert "prompt_token_ids" not in decode_req["kv_transfer_params"]
            assert decode_req["messages"] == req_data["messages"]

    warnings = [r for r in caplog.records if "--reuse-prompt-token-ids" in r.message]
    assert len(warnings) == 1
    assert "falling back" in warnings[0].message


def test_prepare_decode_request_skips_when_prefill_omits_kv_transfer_params() -> None:
    req_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    for empty_kv in (None, {}):
        decode_req, reused = _prepare_decode_request(
            req_data,
            empty_kv,
            {"prompt_token_ids": [1, 2, 3]},
            reuse_prompt_token_ids=True,
            compact_messages=True,
        )
        assert reused is None
        assert "kv_transfer_params" not in decode_req
        assert decode_req["messages"] == req_data["messages"]


def test_prepare_decode_request_respects_disable_and_no_compact_flags() -> None:
    req_data = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ],
    }

    decode_no_compact, reused = _prepare_decode_request(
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
        req_data,
        {"uuid": 12},
        {"prompt_token_ids": [10, 20]},
        reuse_prompt_token_ids=False,
        compact_messages=True,
    )
    assert reused_off is None
    assert "prompt_token_ids" not in decode_disabled["kv_transfer_params"]
    assert decode_disabled["messages"] == req_data["messages"]


def _run_proxy_requests(
    monkeypatch: pytest.MonkeyPatch,
    prefill_handler,
    decode_handler,
    requests_to_send: list[tuple[str, dict]],
    *,
    reuse_prompt_token_ids: bool = True,
    compact_decode_messages: bool = True,
) -> tuple[list[httpx.Response], object]:
    router = _toy_proxy_server._DecodeRouter(1, "round_robin", 0.0)
    responses: list[httpx.Response] = []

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
        monkeypatch.setattr(
            app.state, "reuse_prompt_token_ids", reuse_prompt_token_ids, raising=False
        )
        monkeypatch.setattr(
            app.state, "compact_decode_messages", compact_decode_messages, raising=False
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                for path, payload in requests_to_send:
                    responses.append(await client.post(path, json=payload))
        finally:
            await prefill_client.aclose()
            await decode_client.aclose()

    asyncio.run(_run())
    return responses, router


def test_chat_completions_e2e_proxy_reuses_prefill_token_ids_and_scans_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_prefill: list[dict] = []
    seen_decode: list[dict] = []
    scan_count = 0
    orig_has_non_text = vllm_chat_utils.has_non_text_content

    def _counting_has_non_text(messages):
        nonlocal scan_count
        scan_count += 1
        return orig_has_non_text(messages)

    monkeypatch.setattr(vllm_chat_utils, "has_non_text_content", _counting_has_non_text)

    def prefill_handler(request: httpx.Request) -> httpx.Response:
        seen_prefill.append(json.loads(request.content))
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
        seen_decode.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    responses, router = _run_proxy_requests(
        monkeypatch,
        prefill_handler,
        decode_handler,
        [
            (
                "/v1/chat/completions",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "long prompt"}],
                    "stream": True,
                    "max_tokens": 16,
                },
            )
        ],
    )

    assert responses[0].status_code == 200
    assert b'"content":"ok"' in responses[0].content
    assert scan_count == 1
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
    ChatCompletionRequest.model_validate(seen_decode[0])
    assert router.inflight == [0]
    assert router.dispatched == [1]


def test_e2e_proxy_bypasses_completions_endpoint_and_return_prompt_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_prefill: list[tuple[str, dict]] = []
    seen_decode: list[tuple[str, dict]] = []

    def prefill_handler(request: httpx.Request) -> httpx.Response:
        seen_prefill.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "id": "cmpl-p",
                "kv_transfer_params": {"uuid": 555},
                "prompt_token_ids": [11, 22, 33],
            },
        )

    def decode_handler(request: httpx.Request) -> httpx.Response:
        seen_decode.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"id": "cmpl-d", "choices": []})

    responses, _ = _run_proxy_requests(
        monkeypatch,
        prefill_handler,
        decode_handler,
        [
            (
                "/v1/completions",
                {"model": "test-model", "prompt": "hello", "max_tokens": 8},
            ),
            (
                "/v1/chat/completions",
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "keep prompt text"}],
                    "return_prompt_text": True,
                    "max_tokens": 8,
                },
            ),
        ],
    )

    assert [r.status_code for r in responses] == [200, 200]
    assert len(seen_prefill) == 2
    assert len(seen_decode) == 2

    # /v1/completions must bypass chat token-ID reuse completely.
    assert seen_prefill[0][0] == "/v1/completions"
    assert "return_token_ids" not in seen_prefill[0][1]
    assert seen_decode[0][0] == "/v1/completions"
    assert seen_decode[0][1]["kv_transfer_params"] == {"uuid": 555}

    # return_prompt_text=True must bypass token-ID reuse and compaction.
    assert seen_prefill[1][0] == "/v1/chat/completions"
    assert "return_token_ids" not in seen_prefill[1][1]
    assert seen_decode[1][0] == "/v1/chat/completions"
    assert seen_decode[1][1]["kv_transfer_params"] == {"uuid": 555}
    assert seen_decode[1][1]["messages"] == [
        {"role": "user", "content": "keep prompt text"}
    ]


@pytest.mark.parametrize(
    ("argv", "expect_reuse", "expect_compact"),
    [
        ([], False, False),
        (["--reuse-prompt-token-ids"], True, False),
        (["--reuse-prompt-token-ids", "--compact-decode-messages"], True, True),
    ],
)
def test_lifespan_wires_parse_args_flags_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expect_reuse: bool,
    expect_compact: bool,
) -> None:
    seen_prefill: list[dict] = []
    seen_decode: list[dict] = []
    orig_messages = [{"role": "user", "content": "hello from lifespan test"}]

    def prefill_handler(request: httpx.Request) -> httpx.Response:
        seen_prefill.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-p",
                "kv_transfer_params": {"uuid": 777},
                "prompt_token_ids": [101, 202, 303],
            },
        )

    def decode_handler(request: httpx.Request) -> httpx.Response:
        seen_decode.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-d",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}}
                ],
            },
        )

    monkeypatch.setattr(
        _toy_proxy_server, "global_args", _parse_args(argv), raising=False
    )

    async def _run() -> None:
        app = _toy_proxy_server.app
        async with _toy_proxy_server.lifespan(app):
            # Replace only the HTTP client instances with MockTransport so
            # lifespan's own app.state flag wiring stays untouched.
            orig_prefill_client = app.state.prefill_clients[0]["client"]
            orig_decode_client = app.state.decode_clients[0]["client"]
            await orig_prefill_client.aclose()
            await orig_decode_client.aclose()
            app.state.prefill_clients[0]["client"] = httpx.AsyncClient(
                transport=httpx.MockTransport(prefill_handler),
                base_url="http://prefill",
            )
            app.state.decode_clients[0]["client"] = httpx.AsyncClient(
                transport=httpx.MockTransport(decode_handler),
                base_url="http://decode",
            )

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test-model",
                        "messages": orig_messages,
                        "max_tokens": 16,
                    },
                )
                assert resp.status_code == 200

    asyncio.run(_run())

    assert len(seen_prefill) == 1
    assert len(seen_decode) == 1
    if expect_reuse:
        assert seen_prefill[0]["return_token_ids"] is True
        assert seen_decode[0]["kv_transfer_params"] == {
            "uuid": 777,
            "prompt_token_ids": [101, 202, 303],
        }
    else:
        assert "return_token_ids" not in seen_prefill[0]
        assert seen_decode[0]["kv_transfer_params"] == {"uuid": 777}

    if expect_compact:
        assert seen_decode[0]["messages"] == [{"role": "user", "content": ""}]
    else:
        assert seen_decode[0]["messages"] == orig_messages
