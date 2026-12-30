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

import dataclasses
import hashlib
import logging
import threading
from concurrent import futures as concurrent_futures
from unittest import mock

import httpx
import pytest

from examples.disagg import pd_routing


@dataclasses.dataclass(frozen=True)
class _FakeResponse:
    status_code: int
    text: str

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def iter_bytes(self):
        if self.text:
            yield self.text.encode("utf-8")


def _sample_prom(
    *,
    running: float,
    waiting: float,
    kv_perc: float,
) -> str:
    return "\n".join(
        [
            f'vllm:num_requests_running{{engine="0"}} {running}',
            f'vllm:num_requests_waiting{{engine="0"}} {waiting}',
            f'vllm:kv_cache_usage_perc{{engine="0"}} {kv_perc}',
            "",
        ]
    )


def test_parse_prom_scalars_means_kv_and_filters_non_finite() -> None:
    text = "\n".join(
        [
            "# HELP vllm:kv_cache_usage_perc KV cache usage.",
            "# TYPE vllm:kv_cache_usage_perc gauge",
            'vllm:kv_cache_usage_perc{engine="0",tag="a}b\\"c"} 0.4',
            'vllm:kv_cache_usage_perc{engine="1",tag="c}d"} 0.6',
            'vllm:kv_cache_usage_perc{engine="2"} NaN',
            'vllm:num_requests_running{engine="0"} 3',
            'vllm:num_requests_running{engine="1"} 5',
            "vllm:num_requests_running 2",
            'vllm:num_requests_running{engine="2"} +Inf',
            'vllm:num_requests_running{engine="3"} -Inf',
            'vllm:num_requests_waiting{engine="0"} 4',
            'vllm:num_requests_waiting{engine="1"} 6',
        ]
    )
    row = pd_routing.parse_prom_scalars(text)
    assert row["vllm:kv_cache_usage_perc"] == pytest.approx(0.5)
    assert row["vllm:num_requests_running"] == pytest.approx(10.0)
    assert row["vllm:num_requests_waiting"] == pytest.approx(10.0)

    overflow_text = "\n".join(
        [
            'vllm:num_requests_waiting{engine="0"} 1e308',
            'vllm:num_requests_waiting{engine="1"} 1e308',
        ]
    )
    assert "vllm:num_requests_waiting" not in pd_routing.parse_prom_scalars(
        overflow_text
    )

    with pytest.raises(ValueError):
        pd_routing.parse_prom_scalars('vllm:num_requests_running{unclosed="1" 99')
    with pytest.raises(ValueError):
        pd_routing.parse_prom_scalars("vllm:num_requests_running value_not_a_float")


def test_finite_metric_sanitizes_and_clamps() -> None:
    metrics: dict[str, float] = {
        "ok": 0.42,
        "high": 1.75,
        "neg": -3.0,
        "nan": float("nan"),
        "inf": float("inf"),
    }
    assert pd_routing._finite_metric(metrics, "missing") == 0.0
    assert pd_routing._finite_metric(metrics, "ok", hi=1.0) == pytest.approx(0.42)
    assert pd_routing._finite_metric(metrics, "high", hi=1.0) == pytest.approx(1.0)
    assert pd_routing._finite_metric(metrics, "neg") == 0.0
    assert pd_routing._finite_metric(metrics, "nan") == 0.0
    assert pd_routing._finite_metric(metrics, "inf") == 0.0
    assert pd_routing._finite_metric({"bad": "nope"}, "bad") == 0.0  # type: ignore[arg-type]


def test_scrape_pool_metrics_preserves_indices_and_handles_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sample = _sample_prom(
        running=2,
        waiting=0,
        kv_perc=0.5,
    )

    class _FakeSyncClient:
        def stream(self, method: str, url: str) -> _FakeResponse:
            assert method == "GET"
            if "db8::1" in url:
                return _FakeResponse(status_code=503, text="")
            if "db8::3" in url:
                raise httpx.ConnectError("connection refused")
            if "db8::4" in url:
                return _FakeResponse(
                    status_code=200,
                    text='vllm:num_requests_running{unclosed="1" 99',
                )
            return _FakeResponse(status_code=200, text=sample)

    fake_client = _FakeSyncClient()
    with (
        concurrent_futures.ThreadPoolExecutor(max_workers=2) as pool,
        mock.patch.object(pool, "submit", wraps=pool.submit) as mock_submit,
        caplog.at_level(logging.WARNING),
    ):
        rows = pd_routing.scrape_pool_metrics(
            [
                "http://[2001:db8::1]:8400",
                "http://[2001:db8::2]:8400",
                "http://[2001:db8::3]:8400",
                "http://[2001:db8::4]:8400",
            ],
            "prefill",
            client=fake_client,
            executor=pool,
        )
        assert (
            pd_routing.scrape_pool_metrics(
                [], "decode", client=fake_client, executor=pool
            )
            == []
        )
    assert mock_submit.call_count == 4
    assert len(rows) == 1
    idx, metrics = rows[0]
    assert idx == 1
    assert metrics["vllm:kv_cache_usage_perc"] == pytest.approx(0.5)
    assert any("HTTP 503" in rec.message for rec in caplog.records)
    assert any("scrape failed" in rec.message for rec in caplog.records)
    assert any("parse failed" in rec.message for rec in caplog.records)


def test_scrape_one_endpoint_rejects_oversized_metrics_stream(
    caplog: pytest.LogCaptureFixture,
) -> None:
    yielded_chunks = 0
    chunk = b"# " + b"x" * 1024 + b"\n"

    class _OversizedStreamResponse:
        status_code = 200

        def __enter__(self) -> "_OversizedStreamResponse":
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def iter_bytes(self):
            nonlocal yielded_chunks
            total = 0
            while total < pd_routing._MAX_METRICS_BYTES * 2:
                yielded_chunks += 1
                total += len(chunk)
                yield chunk

    class _OversizedClient:
        def stream(self, method: str, url: str) -> _OversizedStreamResponse:
            assert method == "GET"
            assert url == "http://p0:8400/metrics"
            return _OversizedStreamResponse()

    with (
        mock.patch.object(pd_routing, "parse_prom_scalars") as mock_parse,
        caplog.at_level(logging.WARNING),
    ):
        result = pd_routing._scrape_one_endpoint(
            _OversizedClient(), 0, "http://p0:8400", "prefill"
        )

    assert result is None
    mock_parse.assert_not_called()
    assert any("exceeded" in rec.message for rec in caplog.records)
    max_chunks_needed = (pd_routing._MAX_METRICS_BYTES // len(chunk)) + 1
    assert yielded_chunks == max_chunks_needed


def test_pool_load_state_update_indexed_and_freshness() -> None:
    state = pd_routing.PoolLoadState(2, 2, stale_after_s=5.0)
    # Unscraped replicas start stale until the first successful scrape.
    assert [stale for stale, _ in state.prefill_snapshot_with_freshness(now=10.0)] == [
        True,
        True,
    ]
    assert [stale for stale, _ in state.decode_snapshot_with_freshness(now=10.0)] == [
        True,
        True,
    ]
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.2}),
            (1, {"vllm:kv_cache_usage_perc": 0.8}),
        ],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.1}),
            (1, {"vllm:kv_cache_usage_perc": 0.5}),
        ],
        now=10.0,
    )
    # Indexed update refreshes only the scraped replica while ignoring out-of-range
    # indices.
    state.update_indexed(
        [(1, {"vllm:kv_cache_usage_perc": 0.35})],
        [(0, {"vllm:kv_cache_usage_perc": 0.45}), (99, {"ignored": 1.0})],
        now=14.0,
    )
    p_fresh = state.prefill_snapshot_with_freshness(now=16.0)
    d_fresh = state.decode_snapshot_with_freshness(now=16.0)
    assert p_fresh == [
        (True, {"vllm:kv_cache_usage_perc": 0.2}),
        (False, {"vllm:kv_cache_usage_perc": 0.35}),
    ]
    assert d_fresh == [
        (False, {"vllm:kv_cache_usage_perc": 0.45}),
        (True, {"vllm:kv_cache_usage_perc": 0.5}),
    ]


def test_start_load_poller_gating() -> None:
    assert (
        pd_routing.start_load_poller_if_needed(
            ["http://p0:8400", "http://p1:8400"],
            ["http://d0:9400", "http://d1:9400"],
            prefill_routing="round_robin",
            decode_routing="least_loaded",
            poll_s=1.0,
        )
        is None
    )
    assert (
        pd_routing.start_load_poller_if_needed(
            ["http://p0:8400"],
            ["http://d0:9400"],
            prefill_routing="sticky",
            decode_routing="kv_aware",
            poll_s=1.0,
        )
        is None
    )
    assert (
        pd_routing.start_load_poller_if_needed(
            ["http://p0:8400", "http://p1:8400"],
            ["http://d0:9400", "http://d1:9400"],
            prefill_routing="sticky",
            decode_routing="kv_aware",
            poll_s=0.0,
        )
        is None
    )

    with pytest.raises(ValueError, match="poll_s"):
        pd_routing.start_load_poller(
            ["http://p0:8400"],
            [],
            pd_routing.PoolLoadState(1, 0),
            poll_s=0.0,
        )


@pytest.mark.parametrize(
    (
        "prefill_urls",
        "decode_urls",
        "prefill_routing",
        "decode_routing",
        "expected_label",
        "unexpected_label",
    ),
    [
        (
            ["http://p0:8400"],
            ["http://d0:9400", "http://d1:9400"],
            "round_robin",
            "kv_aware",
            "decode",
            "prefill",
        ),
        (
            ["http://p0:8400", "http://p1:8400"],
            ["http://d0:9400", "http://d1:9400"],
            "sticky",
            "round_robin",
            "prefill",
            "decode",
        ),
    ],
)
def test_start_load_poller_updates_state_and_gates_by_consumer_need(
    caplog: pytest.LogCaptureFixture,
    prefill_urls: list[str],
    decode_urls: list[str],
    prefill_routing: str,
    decode_routing: str,
    expected_label: str,
    unexpected_label: str,
) -> None:
    polled = threading.Event()
    scraped_labels: list[str] = []
    seen_executors: list[object] = []
    scrape_ticks = 0
    tick_lock = threading.Lock()
    sample = _sample_prom(
        running=1,
        waiting=0,
        kv_perc=0.25,
    )

    class _FakePollerClient:
        def __enter__(self) -> "_FakePollerClient":
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def stream(self, method: str, url: str) -> _FakeResponse:
            assert method == "GET"
            del url
            with tick_lock:
                tick = scrape_ticks
            if tick == 1:
                raise httpx.ConnectError("transient poll failure")
            return _FakeResponse(status_code=200, text=sample)

    orig_scrape = pd_routing.scrape_pool_metrics
    orig_update = pd_routing.PoolLoadState.update_indexed

    def _wrapped_scrape(
        urls,
        label,
        *,
        client,
        executor,
    ):
        nonlocal scrape_ticks
        assert isinstance(executor, concurrent_futures.Executor)
        with tick_lock:
            scrape_ticks += 1
        seen_executors.append(executor)
        scraped_labels.append(label)
        return orig_scrape(
            urls,
            label,
            client=client,
            executor=executor,
        )

    def _wrapped_update(self, prefill_rows, decode_rows, *, now=None):
        orig_update(self, prefill_rows, decode_rows, now=now)
        polled.set()

    with (
        mock.patch.object(pd_routing.httpx, "Client", return_value=_FakePollerClient()),
        mock.patch.object(
            pd_routing, "scrape_pool_metrics", side_effect=_wrapped_scrape
        ),
        mock.patch.object(
            pd_routing.PoolLoadState,
            "update_indexed",
            autospec=True,
            side_effect=_wrapped_update,
        ),
        caplog.at_level(logging.WARNING),
    ):
        res = pd_routing.start_load_poller_if_needed(
            prefill_urls,
            decode_urls,
            prefill_routing=prefill_routing,
            decode_routing=decode_routing,
            poll_s=0.05,
        )
        assert res is not None
        load_state, stop_ev, thread = res
        try:
            assert polled.wait(timeout=2.0)
        finally:
            stop_ev.set()
            thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert len(seen_executors) >= 2
    assert len({id(e) for e in seen_executors}) == 1
    assert any("scrape failed" in rec.message for rec in caplog.records)
    assert unexpected_label not in scraped_labels
    assert expected_label in scraped_labels
    if expected_label == "decode":
        snap = load_state.decode_snapshot_with_freshness()
    else:
        snap = load_state.prefill_snapshot_with_freshness()
    assert snap[0][0] is False
    assert snap[0][1]["vllm:kv_cache_usage_perc"] == pytest.approx(0.25)


def test_kv_aware_decode_router_buckets_anti_herding_and_staleness() -> None:
    def _acquire(
        selector: pd_routing.KvAwareDecodeRouter,
        inflight: list[int],
        dispatched: list[int],
        *,
        now: float,
    ) -> int:
        idx = selector.select(inflight, dispatched, now=now)
        inflight[idx] += 1
        dispatched[idx] += 1
        return idx

    def _release(inflight: list[int], idx: int) -> None:
        inflight[idx] = max(0, inflight[idx] - 1)

    state = pd_routing.PoolLoadState(1, 2, stale_after_s=5.0)
    router = pd_routing.KvAwareDecodeRouter(load_state=state)
    inflight = [0, 0]
    dispatched = [0, 0]
    # Before any scrape completes, all decoders are equally stale and balance
    # by local inflight/dispatched; once D0 scrapes, unscraped D1 is avoided.
    init_picks = [
        _acquire(router, inflight, dispatched, now=1.0),
        _acquire(router, inflight, dispatched, now=1.0),
    ]
    assert init_picks == [0, 1]
    for idx in init_picks:
        _release(inflight, idx)
    state.update_indexed([], [(0, {"vllm:kv_cache_usage_perc": 0.75})], now=2.0)
    assert _acquire(router, inflight, dispatched, now=2.1) == 0
    _release(inflight, 0)

    state.update_indexed(
        [],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.52, "vllm:num_requests_running": 1}),
            (1, {"vllm:kv_cache_usage_perc": 0.12, "vllm:num_requests_running": 5}),
        ],
        now=10.0,
    )
    # D1 is in a much lower 5% KV bucket (2 vs 10), so it wins despite higher
    # running count.
    assert _acquire(router, inflight, dispatched, now=11.0) == 1

    # Equal 5% KV bucket (both in bucket 4): instant inflight breaks ties even
    # when D0 has slightly higher raw KV (0.24 vs 0.21).
    state.update_indexed(
        [],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.24, "vllm:num_requests_running": 2}),
            (1, {"vllm:kv_cache_usage_perc": 0.21, "vllm:num_requests_running": 2}),
        ],
        now=11.0,
    )
    assert _acquire(router, inflight, dispatched, now=11.5) == 0
    assert inflight == [1, 1]
    _release(inflight, 1)
    _release(inflight, 0)
    assert inflight == [0, 0]

    # Burst across a 5% KV bucket boundary (0.19 vs 0.20) spreads via
    # 0.02 * pending inflight instead of herding 100% onto D1.
    state.update_indexed(
        [],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_running": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.19, "vllm:num_requests_running": 0}),
        ],
        now=12.0,
    )
    burst = [_acquire(router, inflight, dispatched, now=12.1) for _ in range(4)]
    assert burst.count(0) == 2
    assert burst.count(1) == 2
    for idx in burst:
        _release(inflight, idx)

    # Waiting requests count toward observed engine load so pending stays 0.
    state.update_indexed(
        [],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.19, "vllm:num_requests_waiting": 2}),
        ],
        now=12.5,
    )
    assert router.select([0, 2], [0, 0], now=12.6) == 1

    # Stale replica with empty/low KV is deprioritized behind healthy replica.
    state.update_indexed([], [(0, {"vllm:kv_cache_usage_perc": 0.80})], now=20.0)
    assert _acquire(router, inflight, dispatched, now=20.1) == 0
    _release(inflight, 0)

    # Non-finite / overflowable / negative metrics do not crash routing.
    state.update_indexed(
        [],
        [
            (
                0,
                {
                    "vllm:kv_cache_usage_perc": 1e308,
                    "vllm:num_requests_running": float("nan"),
                },
            ),
            (
                1,
                {
                    "vllm:kv_cache_usage_perc": float("nan"),
                    "vllm:num_requests_running": -5.0,
                },
            ),
        ],
        now=21.0,
    )
    idx_safe = _acquire(router, inflight, dispatched, now=21.1)
    assert idx_safe == 1
    _release(inflight, idx_safe)

    # When all decoders are stale, ignore stale KV values and balance by local
    # inflight/dispatched instead of starving the historically high-KV replica.
    all_stale_state = pd_routing.PoolLoadState(1, 2, stale_after_s=5.0)
    all_stale_state.update_indexed(
        [],
        [
            (0, {"vllm:kv_cache_usage_perc": 0.85, "vllm:num_requests_running": 8}),
            (1, {"vllm:kv_cache_usage_perc": 0.05, "vllm:num_requests_running": 0}),
        ],
        now=10.0,
    )
    all_stale_router = pd_routing.KvAwareDecodeRouter(load_state=all_stale_state)
    stale_in = [0, 0]
    stale_disp = [0, 0]
    stale_picks = [
        _acquire(all_stale_router, stale_in, stale_disp, now=30.0) for _ in range(4)
    ]
    assert stale_picks.count(0) == 2
    assert stale_picks.count(1) == 2


def test_sticky_key_streaming_hash_and_surrogates() -> None:
    key_t1 = pd_routing.hash_sticky_key(
        {
            "messages": [
                {"role": "system", "content": "sys prompt"},
                {"role": "user", "content": [{"type": "text", "text": "turn 1"}]},
            ]
        }
    )
    key_t2 = pd_routing.hash_sticky_key(
        {
            "messages": [
                {"role": "system", "content": "sys prompt"},
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "resp 1"},
                {"role": "user", "content": "turn 2"},
            ]
        }
    )
    assert key_t1 is not None
    assert key_t1 == key_t2
    assert key_t1 == hashlib.sha256(b"sys prompt\n---\nturn 1").hexdigest()

    # Non-text parts (e.g. image_url) are ignored while text parts are hashed.
    assert (
        pd_routing.hash_sticky_key(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "nested": {"big": [1, 2, 3]}},
                            {"type": "text", "text": "ok"},
                        ],
                    }
                ]
            }
        )
        == hashlib.sha256(b"\n---\nok").hexdigest()
    )
    assert (
        pd_routing.hash_sticky_key(
            {"messages": [{"role": "user", "content": {"nested": 1}}]}
        )
        is None
    )

    # Scanning stops at _MAX_STICKY_MESSAGES so late user messages are bounded.
    long_msgs = [{"role": "assistant", "content": "a"}] * 100 + [
        {"role": "user", "content": "late"}
    ]
    assert pd_routing.hash_sticky_key({"messages": long_msgs}) is None

    # Long prompts spanning multiple 64 KiB streaming chunks match exact SHA-256.
    long_sys = "S" * 70000
    long_user = "U" * 70000
    long_payload = {
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": long_user},
        ]
    }
    expected_digest = hashlib.sha256(
        f"{long_sys}\n---\n{long_user}".encode()
    ).hexdigest()
    assert pd_routing.hash_sticky_key(long_payload) == expected_digest

    # /v1/completions hashes exact string prompts (distinct turn strings differ)
    # and returns None for token-ID list[int] prompts.
    c1 = pd_routing.hash_sticky_key({"prompt": "completion prompt"})
    c2 = pd_routing.hash_sticky_key({"prompt": "completion prompt turn 2"})
    assert c1 == hashlib.sha256(b"completion prompt").hexdigest()
    assert c2 is not None and c2 != c1
    assert pd_routing.hash_sticky_key({"prompt": [1, 2, 3]}) is None
    assert pd_routing.hash_sticky_key({"prompt": "---"}) is None
    assert pd_routing.hash_sticky_key({"prompt": "\n\n"}) is None
    assert (
        pd_routing.hash_sticky_key({"messages": [{"role": "user", "content": "---"}]})
        is None
    )
    assert pd_routing.hash_sticky_key({}) is None

    # Lone UTF-16 surrogates hash cleanly via errors='replace'.
    surrogate_hash = pd_routing.hash_sticky_key({"prompt": "prefix-\ud800-suffix"})
    assert (
        surrogate_hash
        == hashlib.sha256(
            "prefix-\ud800-suffix".encode("utf-8", errors="replace")
        ).hexdigest()
    )

    # Inputs exceeding _MAX_HASH_CHARS truncate cleanly per message/prompt,
    # including across multi-part list content.
    cap = pd_routing._MAX_HASH_CHARS
    prefix = "A" * cap
    assert pd_routing.hash_sticky_key(
        {"prompt": prefix + "suffix-1"}
    ) == pd_routing.hash_sticky_key({"prompt": prefix + "suffix-2"})
    assert (
        pd_routing.hash_sticky_key({"prompt": prefix + "suffix-1"})
        == hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    )
    # Use an uneven split so the second part ends mid-_HASH_CHUNK_CHARS and
    # exercises `end = min(start + _HASH_CHUNK_CHARS, limit)`.
    half = (cap // 2) + 1
    part_a = "B" * half
    part_b = "C" * (cap - half)
    multipart_1 = pd_routing.hash_sticky_key(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": part_a},
                        {"type": "text", "text": part_b + "tail-1"},
                    ],
                }
            ]
        }
    )
    multipart_2 = pd_routing.hash_sticky_key(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": part_a},
                        {"type": "text", "text": part_b + "tail-2"},
                    ],
                }
            ]
        }
    )
    assert multipart_1 == multipart_2
    assert (
        multipart_1 == hashlib.sha256(f"\n---\n{part_a}{part_b}".encode()).hexdigest()
    )
    # Delimiter-only prefix of length >= _MAX_HASH_CHARS returns None even if
    # followed by non-delimiter text (including across multiple content parts).
    delim_prefix = "-" * cap
    assert pd_routing.hash_sticky_key({"prompt": delim_prefix + "real"}) is None
    assert (
        pd_routing.hash_sticky_key(
            {"messages": [{"role": "user", "content": delim_prefix + "real"}]}
        )
        is None
    )
    assert (
        pd_routing.hash_sticky_key(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "-" * half},
                            {"type": "text", "text": "-" * (cap - half)},
                            {"type": "text", "text": "real"},
                        ],
                    }
                ]
            }
        )
        is None
    )


def test_sticky_prefill_router_kv_pressure_queue_ttl_stale_and_lru() -> None:
    state = pd_routing.PoolLoadState(2, 1, stale_after_s=1000.0)
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.75, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.30, "vllm:num_requests_waiting": 2}),
        ],
        [],
        now=100.0,
    )
    router = pd_routing.StickyPrefillRouter(
        2, max_entries=2, ttl_s=10.0, load_state=state
    )
    # P0 is above 0.70 KV pressure threshold, so new session picks P1.
    assert router.acquire("sess_a", now=100.0) == 1
    # Existing session stays sticky to P1 while P1 stays below thresholds.
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.10, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.50, "vllm:num_requests_waiting": 1}),
        ],
        [],
        now=101.0,
    )
    assert router.acquire("sess_a", now=101.0) == 1
    assert router.stats_snapshot() == ([0, 1], [0, 2], 0)

    router.release("sess_a", 1, now=102.0)
    # Still 1 in-flight request on sess_a: TTL does NOT evict active sessions.
    assert router.acquire("sess_b", now=200.0) == 0
    assert router.stats_snapshot() == ([1, 1], [1, 1], 0)

    # Release both; after TTL passes, idle sessions are evicted on next acquire.
    router.release("sess_a", 1, now=201.0)
    router.release("sess_b", 0, now=201.0)
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 3}),
            (1, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 0}),
        ],
        [],
        now=250.0,
    )
    assert router.acquire("sess_c", now=250.0) == 1
    assert router.stats_snapshot() == ([0, 1], [0, 1], 2)

    # LRU prefers evicting an idle session over an in-flight session.
    assert router.acquire("sess_d", now=251.0) == 1
    router.release("sess_d", 1, now=251.0)
    _ = router.acquire("sess_e", now=252.0)
    assert "sess_c" in router._sticky_map
    assert "sess_d" not in router._sticky_map
    assert router.evicted_count == 3

    # ttl_s=0 disables TTL expiration completely.
    no_ttl_router = pd_routing.StickyPrefillRouter(2, max_entries=4, ttl_s=0.0)
    idx0 = no_ttl_router.acquire("old_key", now=0.0)
    no_ttl_router.release("old_key", idx0, now=0.0)
    assert no_ttl_router.acquire("old_key", now=1e9) == idx0
    assert no_ttl_router.evicted_count == 0

    # Stale prefiller is avoided even when healthy prefiller is above KV
    # pressure threshold.
    stale_state = pd_routing.PoolLoadState(2, 1, stale_after_s=5.0)
    stale_state.update_indexed([(1, {"vllm:kv_cache_usage_perc": 0.90})], [], now=20.0)
    stale_router = pd_routing.StickyPrefillRouter(2, load_state=stale_state)
    assert stale_router.acquire("fresh_only", now=20.1) == 1

    # Pool-wide staleness ignores stale KV pressure (>0.70) and balances new
    # sessions by local inflight/active_sessions.
    all_stale_p = pd_routing.PoolLoadState(2, 1, stale_after_s=5.0)
    all_stale_p.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.90, "vllm:num_requests_waiting": 10}),
            (1, {"vllm:kv_cache_usage_perc": 0.10, "vllm:num_requests_waiting": 0}),
        ],
        [],
        now=10.0,
    )
    all_stale_router = pd_routing.StickyPrefillRouter(2, load_state=all_stale_p)
    p_picks = [all_stale_router.acquire(f"k_{i}", now=30.0) for i in range(4)]
    assert p_picks.count(0) == 2
    assert p_picks.count(1) == 2

    # acquire/release balances new keys and preserves existing affinity.
    simple_router = pd_routing.StickyPrefillRouter(2, max_entries=4)
    a = simple_router.acquire("k_a")
    simple_router.release("k_a", a)
    b = simple_router.acquire("k_b")
    simple_router.release("k_b", b)
    assert {a, b} == {0, 1}
    assert simple_router.acquire("k_a") == a
    simple_router.release("k_a", a)


def test_sticky_prefill_router_stale_failover_and_inflight_eviction() -> None:
    state = pd_routing.PoolLoadState(2, 1, stale_after_s=5.0)
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.10, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.30, "vllm:num_requests_waiting": 0}),
        ],
        [],
        now=100.0,
    )
    router = pd_routing.StickyPrefillRouter(2, ttl_s=1800.0, load_state=state)
    # Initial request pins sess_failover to P0.
    assert router.acquire("sess_failover", now=100.0) == 0
    router.release("sess_failover", 0, now=101.0)
    assert router.acquire("sess_failover", now=102.0) == 0
    router.release("sess_failover", 0, now=103.0)

    # P1 stays fresh (even above KV pressure threshold) while P0 goes stale
    # well within the 1800s sticky session TTL.
    state.update_indexed([(1, {"vllm:kv_cache_usage_perc": 0.85})], [], now=106.0)
    assert router.acquire("sess_failover", now=107.0) == 1
    assert router.evicted_count == 1
    assert router.active_sessions == [0, 1]
    assert router.inflight == [0, 1]
    router.release("sess_failover", 1, now=108.0)

    # Re-pinned to healthy P1 even after P0 refreshes cooler (once P1 is back
    # below the KV pressure threshold).
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.05}),
            (1, {"vllm:kv_cache_usage_perc": 0.50}),
        ],
        [],
        now=109.0,
    )
    assert router.acquire("sess_failover", now=109.0) == 1
    router.release("sess_failover", 1, now=110.0)

    # Concurrent stale release on P0 does not mark the new P1 session idle.
    assert router.acquire("sess_concurrent", now=110.0) == 0
    state.update_indexed([(1, {"vllm:kv_cache_usage_perc": 0.20})], [], now=116.0)
    assert router.acquire("sess_concurrent", now=116.0) == 1
    router.release("sess_concurrent", 0, now=116.5)
    assert "sess_concurrent" not in router._idle_since
    assert router.inflight == [0, 1]
    assert router.active_sessions == [0, 2]
    router.release("sess_concurrent", 1, now=117.0)
    assert router.inflight == [0, 0]
    assert "sess_concurrent" in router._idle_since

    # When all prefillers are stale, keep existing sticky mapping without churn.
    evicted_before = router.evicted_count
    assert router.acquire("sess_concurrent", now=130.0) == 1
    assert router.evicted_count == evicted_before
    router.release("sess_concurrent", 1, now=131.0)

    # Evicting an in-flight session on LRU overflow and re-acquiring the same
    # key on the same prefiller must not mark it idle on the first release.
    tiny_router = pd_routing.StickyPrefillRouter(1, max_entries=1, ttl_s=10.0)
    assert tiny_router.acquire("k_busy", now=1.0) == 0
    assert tiny_router.acquire("k_other", now=2.0) == 0
    assert tiny_router.acquire("k_busy", now=3.0) == 0
    tiny_router.release("k_busy", 0, now=4.0)
    assert "k_busy" not in tiny_router._idle_since
    tiny_router.release("k_busy", 0, now=5.0)
    assert "k_busy" in tiny_router._idle_since

    # Mismatched smaller PoolLoadState does not raise IndexError.
    short_state = pd_routing.PoolLoadState(1, 1, stale_after_s=5.0)
    short_router = pd_routing.StickyPrefillRouter(2, load_state=short_state)
    short_router._sticky_map["short_key"] = 1
    short_router.active_sessions[1] = 1
    assert short_router.acquire("short_key", now=20.0) == 1
    short_router.release("short_key", 1, now=20.1)


def test_sticky_prefill_router_pressure_and_queue_failover() -> None:
    state = pd_routing.PoolLoadState(2, 1, stale_after_s=10.0)
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.50, "vllm:num_requests_waiting": 0}),
        ],
        [],
        now=100.0,
    )
    router = pd_routing.StickyPrefillRouter(
        2,
        ttl_s=1800.0,
        load_state=state,
        kv_pressure_threshold=0.70,
        queue_depth_threshold=4,
    )
    assert router.acquire("sess_hot", now=100.0) == 0
    router.release("sess_hot", 0, now=100.5)

    # Below threshold: session stays pinned to P0 even though P1 is cooler.
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.65, "vllm:num_requests_waiting": 2}),
            (1, {"vllm:kv_cache_usage_perc": 0.10, "vllm:num_requests_waiting": 0}),
        ],
        [],
        now=101.0,
    )
    assert router.acquire("sess_hot", now=101.0) == 0
    router.release("sess_hot", 0, now=101.5)

    # KV pressure over threshold on P0 while P1 is healthy: re-pin to P1.
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.75, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 0}),
        ],
        [],
        now=102.0,
    )
    assert router.acquire("sess_hot", now=102.0) == 1
    assert router.evicted_count == 1
    assert router.active_sessions == [0, 1]
    assert router.inflight == [0, 1]
    router.release("sess_hot", 1, now=102.5)

    # Queue depth over threshold on P1 while P0 is healthy: re-pin back to P0.
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.20, "vllm:num_requests_waiting": 0}),
            (1, {"vllm:kv_cache_usage_perc": 0.25, "vllm:num_requests_waiting": 4}),
        ],
        [],
        now=103.0,
    )
    assert router.acquire("sess_hot", now=103.0) == 0
    assert router.evicted_count == 2
    assert router.active_sessions == [1, 0]
    router.release("sess_hot", 0, now=103.5)

    # Both replicas overloaded: keep existing pin without churning.
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.85, "vllm:num_requests_waiting": 5}),
            (1, {"vllm:kv_cache_usage_perc": 0.80, "vllm:num_requests_waiting": 6}),
        ],
        [],
        now=104.0,
    )
    assert router.acquire("sess_hot", now=104.0) == 0
    assert router.evicted_count == 2
    router.release("sess_hot", 0, now=104.5)

    # P0 stays fresh and overloaded while P1 goes stale (stale_after_s=10.0):
    # keep the existing pin instead of falsely evicting toward a stale peer.
    state.update_indexed(
        [
            (0, {"vllm:kv_cache_usage_perc": 0.85, "vllm:num_requests_waiting": 5}),
        ],
        [],
        now=115.0,
    )
    assert router.acquire("sess_hot", now=115.0) == 0
    assert router.evicted_count == 2
    router.release("sess_hot", 0, now=115.5)
