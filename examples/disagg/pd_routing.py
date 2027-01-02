# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""KV-aware and sticky routing utilities for the disaggregated P/D proxy."""

from __future__ import annotations

import collections
import hashlib
import logging
import math
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent import futures as concurrent_futures
from typing import Any

import httpx
from prometheus_client.parser import text_string_to_metric_families

logger = logging.getLogger(__name__)

MAX_STICKY_ENTRIES = 65536
DEFAULT_STICKY_SESSION_TTL_S = 1800.0
DEFAULT_KV_PRESSURE_THRESHOLD = 0.70
DEFAULT_QUEUE_DEPTH_THRESHOLD = 4
DEFAULT_LOAD_STALE_S = 10.0

_DECODE_PENDING_KV_WEIGHT = 0.02
_HASH_CHUNK_CHARS = 65536
_MAX_HASH_CHARS = 262144
_MAX_METRICS_BYTES = 4 * 1024 * 1024
_MAX_STICKY_MESSAGES = 64
_MAX_CONTENT_PARTS = 64

_NON_DELIM_RE = re.compile(r"[^-\n ]")
_SUM_METRIC_TARGETS: frozenset[str] = frozenset(
    {
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
    }
)
_MEAN_METRIC_TARGETS: frozenset[str] = frozenset({"vllm:kv_cache_usage_perc"})


def parse_prom_scalars(text: str) -> dict[str, float]:
    """Aggregate key vLLM Prometheus metrics (mean for ratio gauges)."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            name, val = sample.name, sample.value
            if not math.isfinite(val):
                continue
            if name in _SUM_METRIC_TARGETS:
                sums[name] = sums.get(name, 0.0) + val
            elif name in _MEAN_METRIC_TARGETS:
                sums[name] = sums.get(name, 0.0) + val
                counts[name] = counts.get(name, 0) + 1
    for name, cnt in counts.items():
        if cnt > 0:
            sums[name] /= cnt
    return {name: val for name, val in sums.items() if math.isfinite(val)}


def _finite_metric(
    metrics: Mapping[str, float],
    key: str,
    *,
    hi: float | None = None,
) -> float:
    """Read a sanitized non-negative finite float metric, clamped to ``hi``."""
    raw = metrics.get(key, 0.0)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val < 0.0:
        return 0.0
    if hi is not None and val > hi:
        return hi
    return val


def _scrape_one_endpoint(
    client: Any,
    idx: int,
    url: str,
    label: str,
) -> tuple[int, dict[str, float]] | None:
    """Scrape one backend ``/metrics`` endpoint, returning ``None`` on error."""
    buf = bytearray()
    try:
        with client.stream("GET", f"{url}/metrics") as resp:
            if resp.status_code != 200:
                logger.warning("%s[%d] /metrics HTTP %d", label, idx, resp.status_code)
                return None
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                if len(buf) + len(chunk) > _MAX_METRICS_BYTES:
                    logger.warning(
                        "%s[%d] /metrics exceeded %d bytes; dropping",
                        label,
                        idx,
                        _MAX_METRICS_BYTES,
                    )
                    return None
                buf.extend(chunk)
    except (httpx.HTTPError, OSError) as err:
        logger.warning("%s[%d] /metrics scrape failed: %s", label, idx, err)
        return None
    try:
        row = parse_prom_scalars(buf.decode("utf-8", errors="replace"))
    except ValueError as err:
        logger.warning("%s[%d] /metrics parse failed: %s", label, idx, err)
        return None
    return idx, row


def scrape_pool_metrics(
    urls: Sequence[str],
    label: str,
    *,
    client: Any,
    executor: concurrent_futures.Executor,
) -> list[tuple[int, dict[str, float]]]:
    """Concurrently scrape scalar Prometheus summaries for ``urls``."""
    if not urls:
        return []
    futs = [
        executor.submit(_scrape_one_endpoint, client, idx, url, label)
        for idx, url in enumerate(urls)
    ]
    return [item for fut in futs if (item := fut.result()) is not None]


def _iter_content_text(content: Any) -> Iterator[str]:
    """Yield plain-text chunks from chat message content without copying."""
    if isinstance(content, str):
        if content:
            yield content
        return
    if isinstance(content, list):
        for item in content[:_MAX_CONTENT_PARTS]:
            if (
                isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            ):
                if item["text"]:
                    yield item["text"]
            elif isinstance(item, str) and item:
                yield item
        return
    if isinstance(content, (int, float, bool)):
        yield str(content)


def _has_non_empty_text(content: Any) -> bool:
    return any(_iter_content_text(content))


def _has_non_delim_text(content: Any) -> bool:
    remaining = _MAX_HASH_CHARS
    for chunk in _iter_content_text(content):
        if remaining <= 0:
            break
        limit = min(len(chunk), remaining)
        if _NON_DELIM_RE.search(chunk, 0, limit) is not None:
            return True
        remaining -= limit
    return False


def _update_hasher_text(hasher: Any, content: Any) -> None:
    remaining = _MAX_HASH_CHARS
    for chunk in _iter_content_text(content):
        if remaining <= 0:
            break
        limit = min(len(chunk), remaining)
        for start in range(0, limit, _HASH_CHUNK_CHARS):
            end = min(start + _HASH_CHUNK_CHARS, limit)
            hasher.update(chunk[start:end].encode("utf-8", errors="replace"))
        remaining -= limit


def hash_sticky_key(payload: Mapping[str, Any]) -> str | None:
    """Stream the sticky routing key directly into SHA-256.

    For ``/v1/chat/completions`` payloads, hashes the first ``system`` and
    first ``user`` messages for conversation-prefix affinity. For
    ``/v1/completions`` payloads, hashes the first ``_MAX_HASH_CHARS``
    characters of the string ``prompt`` (prompts sharing that prefix share a
    key; shorter distinct prompts differ). Token-ID ``list[int]`` prompts and
    empty or delimiter-only inputs return ``None``, falling back to round-robin.
    Streams chunks (capped at ``_MAX_HASH_CHARS`` characters per message/prompt)
    without materializing full-payload UTF-8 copies and handles unpaired UTF-16
    surrogates via ``errors='replace'``.
    """
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        first_sys_content: Any = None
        first_user_content: Any = None
        for msg in messages[:_MAX_STICKY_MESSAGES]:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if not isinstance(role, str):
                continue
            content = msg.get("content")
            if (
                role == "system"
                and first_sys_content is None
                and _has_non_empty_text(content)
            ):
                first_sys_content = content
            elif (
                role == "user"
                and first_user_content is None
                and _has_non_empty_text(content)
            ):
                first_user_content = content
            if first_sys_content is not None and first_user_content is not None:
                break
        if (
            first_sys_content is not None and _has_non_delim_text(first_sys_content)
        ) or (
            first_user_content is not None and _has_non_delim_text(first_user_content)
        ):
            hasher = hashlib.sha256()
            if first_sys_content is not None:
                _update_hasher_text(hasher, first_sys_content)
            hasher.update(b"\n---\n")
            if first_user_content is not None:
                _update_hasher_text(hasher, first_user_content)
            return hasher.hexdigest()
    prompt = payload.get("prompt")
    if prompt is not None and _has_non_delim_text(prompt):
        hasher = hashlib.sha256()
        _update_hasher_text(hasher, prompt)
        return hasher.hexdigest()
    return None


class PoolLoadState:
    """Thread-safe snapshot of latest per-instance Prometheus load metrics."""

    def __init__(
        self,
        num_prefills: int,
        num_decodes: int,
        *,
        stale_after_s: float = DEFAULT_LOAD_STALE_S,
    ) -> None:
        self._lock = threading.Lock()
        self._stale_after_s = stale_after_s
        n_p = max(0, num_prefills)
        n_d = max(0, num_decodes)
        self._prefill: list[dict[str, float]] = [{} for _ in range(n_p)]
        self._decode: list[dict[str, float]] = [{} for _ in range(n_d)]
        # Mark unscraped replicas stale (-inf) so all replicas tie equally before
        # the first scrape and a failing replica never outranks a healthy sibling.
        self._prefill_updated_at: list[float] = [float("-inf")] * n_p
        self._decode_updated_at: list[float] = [float("-inf")] * n_d

    def update_indexed(
        self,
        prefill_rows: Sequence[tuple[int, Mapping[str, float]]],
        decode_rows: Sequence[tuple[int, Mapping[str, float]]],
        *,
        now: float | None = None,
    ) -> None:
        """Update individual P/D entries by index (tolerating partial scrapes)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            for idx, row in prefill_rows:
                if 0 <= idx < len(self._prefill):
                    self._prefill[idx] = dict(row)
                    self._prefill_updated_at[idx] = ts
            for idx, row in decode_rows:
                if 0 <= idx < len(self._decode):
                    self._decode[idx] = dict(row)
                    self._decode_updated_at[idx] = ts

    def prefill_snapshot_with_freshness(
        self, *, now: float | None = None
    ) -> list[tuple[bool, dict[str, float]]]:
        """Return ``(is_stale, metrics)`` pairs for each prefill instance."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            return [
                (
                    self._stale_after_s > 0.0
                    and (ts - updated_at) > self._stale_after_s,
                    dict(row),
                )
                for row, updated_at in zip(
                    self._prefill, self._prefill_updated_at, strict=True
                )
            ]

    def decode_snapshot_with_freshness(
        self, *, now: float | None = None
    ) -> list[tuple[bool, dict[str, float]]]:
        """Return ``(is_stale, metrics)`` pairs for each decode instance."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            return [
                (
                    self._stale_after_s > 0.0
                    and (ts - updated_at) > self._stale_after_s,
                    dict(row),
                )
                for row, updated_at in zip(
                    self._decode, self._decode_updated_at, strict=True
                )
            ]


def start_load_poller(
    prefill_urls: Sequence[str],
    decode_urls: Sequence[str],
    load_state: PoolLoadState,
    poll_s: float,
    *,
    timeout_s: float = 2.0,
) -> tuple[threading.Event, threading.Thread]:
    """Start a daemon thread refreshing ``load_state`` from pool ``/metrics``."""
    if not math.isfinite(poll_s) or poll_s <= 0.0:
        raise ValueError(f"poll_s must be finite and > 0, got {poll_s!r}")

    stop_ev = threading.Event()
    p_urls = tuple(prefill_urls)
    d_urls = tuple(decode_urls)
    scrape_workers = max(1, min(8, len(p_urls) + len(d_urls)))

    def _poll_loop() -> None:
        with (
            httpx.Client(timeout=timeout_s, trust_env=False) as client,
            concurrent_futures.ThreadPoolExecutor(
                max_workers=scrape_workers
            ) as scrape_pool,
            concurrent_futures.ThreadPoolExecutor(max_workers=2) as coord_pool,
        ):
            while not stop_ev.is_set():
                p_fut = (
                    coord_pool.submit(
                        scrape_pool_metrics,
                        p_urls,
                        "prefill",
                        client=client,
                        executor=scrape_pool,
                    )
                    if p_urls
                    else None
                )
                d_fut = (
                    coord_pool.submit(
                        scrape_pool_metrics,
                        d_urls,
                        "decode",
                        client=client,
                        executor=scrape_pool,
                    )
                    if d_urls
                    else None
                )
                p_rows = p_fut.result() if p_fut is not None else []
                d_rows = d_fut.result() if d_fut is not None else []
                if p_rows or d_rows:
                    load_state.update_indexed(p_rows, d_rows)
                stop_ev.wait(poll_s)

    thread = threading.Thread(target=_poll_loop, daemon=True)
    thread.start()
    return stop_ev, thread


def start_load_poller_if_needed(
    prefill_urls: Sequence[str],
    decode_urls: Sequence[str],
    *,
    prefill_routing: str,
    decode_routing: str,
    poll_s: float,
    timeout_s: float = 2.0,
) -> tuple[PoolLoadState, threading.Event, threading.Thread] | None:
    """Start background ``/metrics`` polling only when an active router uses it."""
    need_p_load = prefill_routing == "sticky" and len(prefill_urls) > 1
    need_d_load = decode_routing == "kv_aware" and len(decode_urls) > 1
    if not (need_p_load or need_d_load) or not math.isfinite(poll_s) or poll_s <= 0.0:
        return None
    load_state = PoolLoadState(
        len(prefill_urls),
        len(decode_urls),
        stale_after_s=max(3.0 * poll_s, 5.0),
    )
    stop_ev, thread = start_load_poller(
        prefill_urls if need_p_load else (),
        decode_urls if need_d_load else (),
        load_state,
        poll_s,
        timeout_s=timeout_s,
    )
    return load_state, stop_ev, thread


class KvAwareDecodeRouter:
    """Selects the least-loaded healthy decoder using KV and pending inflight."""

    def __init__(self, load_state: PoolLoadState | None = None) -> None:
        self._load_state = load_state

    def select(
        self,
        inflight: Sequence[int],
        dispatched: Sequence[int],
        *,
        now: float | None = None,
    ) -> int:
        """Return the least-loaded decoder index for the given counters."""
        n = len(inflight)
        if self._load_state is not None:
            snap = self._load_state.decode_snapshot_with_freshness(now=now)
        else:
            snap = [(False, {}) for _ in range(n)]

        def _score(idx: int) -> tuple[int, int, int, float, int, int]:
            is_stale, metrics = snap[idx] if idx < len(snap) else (False, {})
            if is_stale:
                metrics = {}
            kv = _finite_metric(metrics, "vllm:kv_cache_usage_perc", hi=1.0)
            running = _finite_metric(metrics, "vllm:num_requests_running")
            waiting = _finite_metric(metrics, "vllm:num_requests_waiting")
            # Add unscraped in-flight requests to the KV bucket score so
            # bursts spread across replicas before the next /metrics scrape
            # instead of herding onto one replica across a 5% boundary.
            pending = max(0.0, float(inflight[idx]) - (running + waiting))
            effective_kv = kv + _DECODE_PENDING_KV_WEIGHT * pending
            return (
                1 if is_stale else 0,
                int(effective_kv * 20.0),
                inflight[idx],
                running + waiting,
                dispatched[idx],
                idx,
            )

        return min(range(n), key=_score)


class StickyPrefillRouter:
    """Bounded-LRU sticky prefill router with live KV/queue awareness and TTL.

    Sticks chat requests by conversation prefix (first system + user messages)
    and string completion requests by prompt-prefix hash (first
    ``_MAX_HASH_CHARS`` characters).
    """

    def __init__(
        self,
        num_prefills: int,
        *,
        max_entries: int = MAX_STICKY_ENTRIES,
        ttl_s: float = DEFAULT_STICKY_SESSION_TTL_S,
        load_state: PoolLoadState | None = None,
        kv_pressure_threshold: float = DEFAULT_KV_PRESSURE_THRESHOLD,
        queue_depth_threshold: float = DEFAULT_QUEUE_DEPTH_THRESHOLD,
    ) -> None:
        self._lock = threading.Lock()
        self._num_prefills = max(1, num_prefills)
        self._max_entries = max(1, max_entries)
        self._ttl_s = ttl_s
        self._load_state = load_state
        self._kv_pressure_threshold = kv_pressure_threshold
        self._queue_depth_threshold = queue_depth_threshold
        self._sticky_map: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._idle_since: collections.OrderedDict[str, float] = (
            collections.OrderedDict()
        )
        self._session_inflight: dict[tuple[str, int], int] = {}
        self.active_sessions = [0] * self._num_prefills
        self.inflight = [0] * self._num_prefills
        self.dispatched = [0] * self._num_prefills
        self.evicted_count = 0

    def _evict_key(self, key: str) -> None:
        owner = self._sticky_map.pop(key, None)
        self._idle_since.pop(key, None)
        if owner is not None:
            self.active_sessions[owner] = max(0, self.active_sessions[owner] - 1)
            self.evicted_count += 1

    def _evict_expired(self, now: float) -> None:
        if self._ttl_s <= 0:
            return
        while self._idle_since:
            key, idle_ts = next(iter(self._idle_since.items()))
            if (now - idle_ts) <= self._ttl_s:
                break
            self._evict_key(key)

    def _evict_lru_if_full(self) -> None:
        if len(self._sticky_map) < self._max_entries:
            return
        # Prefer evicting the oldest idle session in O(1) before an in-flight one.
        if self._idle_since:
            oldest_idle = next(iter(self._idle_since))
            self._evict_key(oldest_idle)
            return
        oldest_key = next(iter(self._sticky_map))
        self._evict_key(oldest_key)

    def stats_snapshot(self) -> tuple[list[int], list[int], int]:
        """Return a thread-safe ``(active_sessions, inflight, evicted_count)``."""
        with self._lock:
            return (
                list(self.active_sessions),
                list(self.inflight),
                self.evicted_count,
            )

    def acquire(
        self,
        key_hash: str,
        *,
        now: float | None = None,
    ) -> int:
        """Acquire sticky prefiller index for ``key_hash`` and increment inflight."""
        if self._load_state is not None:
            snap = self._load_state.prefill_snapshot_with_freshness(now=now)
        else:
            snap = [(False, {}) for _ in range(self._num_prefills)]

        with self._lock:
            ts = time.monotonic() if now is None else now
            self._evict_expired(ts)
            idx = self._sticky_map.get(key_hash)

            def _status(i: int) -> tuple[bool, bool, float, float]:
                is_stale, metrics = snap[i] if i < len(snap) else (False, {})
                if is_stale:
                    return True, False, 0.0, 0.0
                kv = _finite_metric(metrics, "vllm:kv_cache_usage_perc", hi=1.0)
                waiting = _finite_metric(metrics, "vllm:num_requests_waiting")
                overloaded = (
                    kv >= self._kv_pressure_threshold
                    or waiting >= self._queue_depth_threshold
                )
                return False, overloaded, kv, waiting

            statuses = [_status(i) for i in range(self._num_prefills)]
            if idx is not None and idx < len(statuses):
                is_stale, is_overloaded, _, _ = statuses[idx]
                should_evict = (is_stale and any(not st[0] for st in statuses)) or (
                    is_overloaded and any(not st[0] and not st[1] for st in statuses)
                )
                if should_evict:
                    self._evict_key(key_hash)
                    idx = None
            if idx is not None:
                self._sticky_map.move_to_end(key_hash)
            else:
                self._evict_lru_if_full()

                def _score(i: int) -> tuple[int, int, float, int, int, int, int]:
                    is_stale, is_overloaded, kv, waiting = statuses[i]
                    return (
                        1 if is_stale else 0,
                        1 if is_overloaded else 0,
                        waiting + float(self.inflight[i]),
                        int(kv * 20.0),
                        self.active_sessions[i],
                        self.dispatched[i],
                        i,
                    )

                idx = min(range(self._num_prefills), key=_score)
                self._sticky_map[key_hash] = idx
                self.active_sessions[idx] += 1
            self._idle_since.pop(key_hash, None)
            inflight_key = (key_hash, idx)
            self._session_inflight[inflight_key] = (
                self._session_inflight.get(inflight_key, 0) + 1
            )
            self.inflight[idx] += 1
            self.dispatched[idx] += 1
            return idx

    def release(self, key_hash: str, idx: int, *, now: float | None = None) -> None:
        """Release an in-flight request slot and update session idle timestamp."""
        with self._lock:
            ts = time.monotonic() if now is None else now
            if 0 <= idx < self._num_prefills:
                self.inflight[idx] = max(0, self.inflight[idx] - 1)
            inflight_key = (key_hash, idx)
            rem = self._session_inflight.get(inflight_key, 0) - 1
            if rem > 0:
                self._session_inflight[inflight_key] = rem
            else:
                self._session_inflight.pop(inflight_key, None)
                if self._sticky_map.get(key_hash) == idx:
                    self._idle_since[key_hash] = ts
                    self._idle_since.move_to_end(key_hash)
