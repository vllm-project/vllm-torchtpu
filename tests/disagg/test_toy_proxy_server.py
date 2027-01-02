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
import json
import logging
import threading
from pathlib import Path
from unittest import mock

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
pd_routing = _toy_proxy_server.pd_routing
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


def test_parse_args_routing_flags_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROXY_DECODE_ROUTING", raising=False)
    defaults = _toy_proxy_server.parse_args([])
    assert defaults.decode_routing == "round_robin"
    assert defaults.prefill_routing == "round_robin"
    assert defaults.lb_metrics_poll_s == pytest.approx(1.0)
    assert defaults.sticky_session_ttl_s == pytest.approx(
        pd_routing.DEFAULT_STICKY_SESSION_TTL_S
    )

    zero_bounds = _toy_proxy_server.parse_args(
        ["--lb-metrics-poll-s", "0", "--sticky-session-ttl-s", "0"]
    )
    assert zero_bounds.lb_metrics_poll_s == 0.0
    assert zero_bounds.sticky_session_ttl_s == 0.0

    custom = _toy_proxy_server.parse_args(
        [
            "--prefiller-hosts",
            "p0",
            "p1",
            "--prefiller-ports",
            "8400",
            "8401",
            "--decoder-hosts",
            "d0",
            "d1",
            "--decoder-ports",
            "9400",
            "9401",
            "--decode-routing",
            "kv_aware",
            "--prefill-routing",
            "sticky",
            "--lb-metrics-poll-s",
            "0.5",
            "--sticky-session-ttl-s",
            "600.0",
        ]
    )
    assert custom.decode_routing == "kv_aware"
    assert custom.prefill_routing == "sticky"
    assert custom.lb_metrics_poll_s == pytest.approx(0.5)
    assert custom.sticky_session_ttl_s == pytest.approx(600.0)
    assert custom.prefiller_instances == [("p0", 8400), ("p1", 8401)]
    assert custom.decoder_instances == [("d0", 9400), ("d1", 9401)]

    for bad_poll in ("-0.5", "nan", "inf"):
        with pytest.raises(ValueError, match="lb-metrics-poll-s"):
            _toy_proxy_server.parse_args(["--lb-metrics-poll-s", bad_poll])

    for bad_ttl in ("-1.0", "nan", "inf"):
        with pytest.raises(ValueError, match="sticky-session-ttl-s"):
            _toy_proxy_server.parse_args(["--sticky-session-ttl-s", bad_ttl])


def test_send_request_to_prefill_strips_min_tokens_and_stream_options() -> None:
    captured: list[dict] = []

    async def _fake_post(client_info, endpoint, req_data, headers, request_id, phase):
        del client_info, endpoint, headers, request_id, phase
        captured.append(req_data)
        return httpx.Response(200, json={"kv_transfer_params": {"uuid": 1}})

    caller_req = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
        "max_completion_tokens": 64,
        "min_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with mock.patch.object(
        _toy_proxy_server, "_post_with_retries", side_effect=_fake_post
    ):
        asyncio.run(
            _toy_proxy_server.send_request_to_prefill(
                {"id": 0}, "/v1/chat/completions", caller_req, "req-1"
            )
        )

    assert len(captured) == 1
    sent = captured[0]
    assert sent["stream"] is False
    assert sent["max_tokens"] == 1
    assert sent["max_completion_tokens"] == 1
    assert "min_tokens" not in sent
    assert "stream_options" not in sent
    # Caller's dict used for decode remains untouched.
    assert caller_req["min_tokens"] == 32
    assert caller_req["stream"] is True
    assert caller_req["stream_options"] == {"include_usage": True}


def test_decode_router_supports_kv_aware_mode_and_logs(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = pd_routing.PoolLoadState(1, 2, stale_after_s=10.0)
    state.update_indexed(
        [],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.60, "vllm:num_requests_running": 1}),
            (1, {"vllm:kv_cache_usage_perc": 0.15, "vllm:num_requests_running": 3}),
        ],
        now=10.0,
    )
    router = _toy_proxy_server._DecodeRouter(
        2, "kv_aware", log_interval_s=5.0, load_state=state
    )
    assert router.policy == "kv_aware"
    router._next_log = 0.0
    with caplog.at_level(logging.INFO):
        idx = router.acquire(now=10.0)
    assert idx == 1
    assert router.inflight == [0, 1]
    assert router.dispatched == [0, 1]
    captured = capsys.readouterr()
    assert "PERF PROXY decode_routing policy=kv_aware" in captured.out
    assert any(
        "PERF PROXY decode_routing policy=kv_aware" in rec.message
        for rec in caplog.records
    )
    router.release(-1)
    router.release(2)
    assert router.inflight == [0, 1]
    router.release(idx)
    router.release(idx)
    assert router.inflight == [0, 0]


def test_proxy_handles_minimal_app_state_without_prefill_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mirrors PR #4248's test setup that mutates app.state without setting
    # prefill_router or prefill_routing.
    app_obj = _toy_proxy_server.app
    monkeypatch.setattr(
        app_obj,
        "state",
        type(app_obj.state)(dict(app_obj.state._state)),
    )
    assert app_obj.state.prefill_router is None

    def _prefill_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"kv_transfer_params": {"uuid": "kv-0"}})

    def _decode_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={"id": "cmpl-0", "choices": [{"text": "ok"}]},
        )

    async def _exercise() -> None:
        p_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_prefill_handler), base_url="http://prefill"
        )
        d_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_decode_handler), base_url="http://decode"
        )
        app_obj.state.prefill_clients = [
            {"id": 0, "host": "prefill", "port": 8400, "client": p_client}
        ]
        app_obj.state.decode_clients = [
            {"id": 0, "host": "decode", "port": 9400, "client": d_client}
        ]
        app_obj.state.prefill_iterator = iter([0])
        app_obj.state.decode_router = _toy_proxy_server._DecodeRouter(
            1, "round_robin", log_interval_s=0.0
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_obj), base_url="http://proxy"
            ) as client:
                resp = await client.post(
                    "/v1/completions",
                    json={"model": "m", "prompt": "hi", "max_tokens": 4},
                )
                assert resp.status_code == 200
        finally:
            await p_client.aclose()
            await d_client.aclose()

    asyncio.run(_exercise())


def test_proxy_sticky_prefill_kv_decode_and_error_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _toy_proxy_server.app,
        "state",
        type(_toy_proxy_server.app.state)(dict(_toy_proxy_server.app.state._state)),
    )
    prefill_calls: list[tuple[int, dict]] = []
    decode_calls: list[tuple[int, dict]] = []

    def _make_prefill_client(idx: int) -> httpx.AsyncClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            prefill_calls.append((idx, body))
            if body.get("messages", [{}])[0].get("content") == "boom":
                return httpx.Response(500, json={"error": "prefill boom"})
            return httpx.Response(
                200,
                json={"kv_transfer_params": {"uuid": f"kv-{idx}"}},
            )

        return httpx.AsyncClient(
            base_url=f"http://p{idx}:8400",
            transport=httpx.MockTransport(_handler),
        )

    def _make_decode_client(idx: int) -> httpx.AsyncClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            decode_calls.append((idx, body))
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-1",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                },
            )

        return httpx.AsyncClient(
            base_url=f"http://d{idx}:9400",
            transport=httpx.MockTransport(_handler),
        )

    async def _exercise() -> None:
        args = _toy_proxy_server.parse_args(
            [
                "--prefiller-hosts",
                "p0",
                "p1",
                "--prefiller-ports",
                "8400",
                "8401",
                "--decoder-hosts",
                "d0",
                "d1",
                "--decoder-ports",
                "9400",
                "9401",
                "--decode-routing",
                "kv_aware",
                "--prefill-routing",
                "sticky",
                "--lb-metrics-poll-s",
                "0.0",
            ]
        )
        load_state = pd_routing.PoolLoadState(2, 2, stale_after_s=100.0)
        load_state.update_indexed(
            [
                (0, {"vllm:kv_cache_usage_perc": 0.80, "vllm:num_requests_waiting": 0}),
                (1, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 0}),
            ],
            [
                (0, {"vllm:kv_cache_usage_perc": 0.55, "vllm:num_requests_running": 1}),
                (1, {"vllm:kv_cache_usage_perc": 0.10, "vllm:num_requests_running": 2}),
            ],
        )
        app_obj = _toy_proxy_server.app
        app_obj.state.prefill_clients = [
            {"id": 0, "host": "p0", "port": 8400, "client": _make_prefill_client(0)},
            {"id": 1, "host": "p1", "port": 8401, "client": _make_prefill_client(1)},
        ]
        app_obj.state.decode_clients = [
            {"id": 0, "host": "d0", "port": 9400, "client": _make_decode_client(0)},
            {"id": 1, "host": "d1", "port": 9401, "client": _make_decode_client(1)},
        ]
        app_obj.state.prefill_iterator = iter([0, 1, 0, 1])
        app_obj.state.prefill_routing = args.prefill_routing
        app_obj.state.load_state = load_state
        app_obj.state.decode_router = _toy_proxy_server._DecodeRouter(
            2, args.decode_routing, log_interval_s=0.0, load_state=load_state
        )
        app_obj.state.prefill_router = pd_routing.StickyPrefillRouter(
            2, ttl_s=args.sticky_session_ttl_s, load_state=load_state
        )

        try:
            transport = httpx.ASGITransport(app=app_obj)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://proxy"
            ) as client:
                turn1 = {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "turn 1"},
                    ],
                    "max_tokens": 16,
                    "min_tokens": 8,
                }
                r1 = await client.post("/v1/chat/completions", json=turn1)
                assert r1.status_code == 200

                # P0 cools down, but turn 2 stays sticky to P1 while below
                # pressure/queue thresholds.
                load_state.update_indexed(
                    [
                        (
                            0,
                            {
                                "vllm:kv_cache_usage_perc": 0.05,
                                "vllm:num_requests_waiting": 0,
                            },
                        ),
                        (
                            1,
                            {
                                "vllm:kv_cache_usage_perc": 0.50,
                                "vllm:num_requests_waiting": 1,
                            },
                        ),
                    ],
                    [
                        (
                            0,
                            {
                                "vllm:kv_cache_usage_perc": 0.55,
                                "vllm:num_requests_running": 1,
                            },
                        ),
                        (
                            1,
                            {
                                "vllm:kv_cache_usage_perc": 0.10,
                                "vllm:num_requests_running": 2,
                            },
                        ),
                    ],
                )
                turn2 = {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "turn 1"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "turn 2"},
                    ],
                    "max_tokens": 16,
                    "min_tokens": 8,
                }
                r2 = await client.post("/v1/chat/completions", json=turn2)
                assert r2.status_code == 200

                # Token-ID /v1/completions yields sticky_key=None, falling back
                # to prefill_iterator without touching prefill_router state.
                r_tok = await client.post(
                    "/v1/completions",
                    json={"model": "m", "prompt": [1, 2, 3], "max_tokens": 8},
                )
                assert r_tok.status_code == 200
                r_tok2 = await client.post(
                    "/v1/completions",
                    json={"model": "m", "prompt": [1, 2, 3], "max_tokens": 8},
                )
                assert r_tok2.status_code == 200
                hc_after_tok = (await client.get("/healthcheck")).json()
                assert hc_after_tok["prefill_active_sessions"] == [0, 1]
                assert hc_after_tok["prefill_inflight"] == [0, 0]

                # Both chat turns went to P1 (sticky), token-ID completions
                # alternated via prefill_iterator [0, 1], and all decoded on D1
                # (lowest KV bucket), with min_tokens stripped only on prefill.
                assert [p_idx for p_idx, _ in prefill_calls] == [1, 1, 0, 1]
                assert all("min_tokens" not in body for _, body in prefill_calls)
                assert [d_idx for d_idx, _ in decode_calls] == [1, 1, 1, 1]
                assert all(
                    body["min_tokens"] == 8
                    for _, body in decode_calls
                    if "min_tokens" in body
                )
                assert len([b for _, b in decode_calls if "min_tokens" in b]) == 2

                # Prefill failure releases prefill_router inflight slot.
                with pytest.raises(httpx.HTTPStatusError):
                    await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "m",
                            "messages": [{"role": "user", "content": "boom"}],
                        },
                    )
                hc = await client.get("/healthcheck")
                assert hc.status_code == 200
                hc_json = hc.json()
                assert hc_json["prefill_routing"] == "sticky"
                assert hc_json["decode_routing"] == "kv_aware"
                assert hc_json["prefill_inflight"] == [0, 0]
                assert hc_json["decode_inflight"] == [0, 0]
        finally:
            for entry in app_obj.state.prefill_clients:
                await entry["client"].aclose()
            for entry in app_obj.state.decode_clients:
                await entry["client"].aclose()

    asyncio.run(_exercise())


@pytest.mark.parametrize(
    ("cli_args", "expected_label", "expect_sticky_router"),
    [
        (
            [
                "--prefiller-hosts",
                "p0",
                "--prefiller-ports",
                "8400",
                "--decoder-hosts",
                "d0",
                "d1",
                "--decoder-ports",
                "9400",
                "9401",
                "--decode-routing",
                "kv_aware",
                "--lb-metrics-poll-s",
                "0.05",
            ],
            "decode",
            False,
        ),
        (
            [
                "--prefiller-hosts",
                "p0",
                "p1",
                "--prefiller-ports",
                "8400",
                "8401",
                "--decoder-hosts",
                "d0",
                "--decoder-ports",
                "9400",
                "--prefill-routing",
                "sticky",
                "--decode-routing",
                "round_robin",
                "--lb-metrics-poll-s",
                "0.05",
            ],
            "prefill",
            True,
        ),
    ],
)
def test_lifespan_starts_and_stops_poller_when_needed(
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    expected_label: str,
    expect_sticky_router: bool,
) -> None:
    monkeypatch.setattr(
        _toy_proxy_server.app,
        "state",
        type(_toy_proxy_server.app.state)(dict(_toy_proxy_server.app.state._state)),
    )
    polled = threading.Event()
    started_threads: list[threading.Thread] = []

    def _fake_scrape(
        urls,
        label,
        *,
        client,
        executor,
    ):
        del urls, client, executor
        if label == expected_label:
            polled.set()
            return [(0, {"vllm:kv_cache_usage_perc": 0.2})]
        return []

    orig_start_poller = pd_routing.start_load_poller_if_needed

    def _spy_start_poller(*p_args, **p_kwargs):
        res = orig_start_poller(*p_args, **p_kwargs)
        if res is not None:
            started_threads.append(res[2])
        return res

    args = _toy_proxy_server.parse_args(cli_args)

    async def _run_lifespan() -> None:
        async with _toy_proxy_server.lifespan(_toy_proxy_server.app):
            assert await asyncio.to_thread(polled.wait, 2.0)
            assert _toy_proxy_server.app.state.load_state is not None
            if expect_sticky_router:
                router = _toy_proxy_server.app.state.prefill_router
                assert isinstance(router, pd_routing.StickyPrefillRouter)
                assert router._load_state is _toy_proxy_server.app.state.load_state
            else:
                assert _toy_proxy_server.app.state.prefill_router is None
                assert isinstance(
                    _toy_proxy_server.app.state.decode_router._kv_router,
                    pd_routing.KvAwareDecodeRouter,
                )
                assert (
                    _toy_proxy_server.app.state.decode_router._kv_router._load_state
                    is _toy_proxy_server.app.state.load_state
                )

    with (
        mock.patch.object(_toy_proxy_server, "global_args", args, create=True),
        mock.patch.object(
            _toy_proxy_server.pd_routing,
            "start_load_poller_if_needed",
            side_effect=_spy_start_poller,
        ),
        mock.patch.object(
            _toy_proxy_server.pd_routing,
            "scrape_pool_metrics",
            side_effect=_fake_scrape,
        ),
    ):
        asyncio.run(_run_lifespan())

    assert len(started_threads) == 1
    assert not started_threads[0].is_alive()
