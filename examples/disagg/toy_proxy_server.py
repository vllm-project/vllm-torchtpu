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

import argparse
import asyncio
import codecs
import collections
import hashlib
import itertools
import json
import re
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class _ProxyLatencyTracker:
    """Small running latency summary for the proxy path."""

    def __init__(self, log_interval_s: float):
        self._log_interval_s = log_interval_s
        self._lock = threading.Lock()
        self._stats: dict[str, list[float]] = {}
        self._next_log = time.monotonic() + log_interval_s

    def record(self, phase: str, ms: float) -> None:
        if self._log_interval_s <= 0:
            return
        msg: str | None = None
        with self._lock:
            stat = self._stats.setdefault(phase, [0.0, 0.0, ms, ms])
            stat[0] += 1.0
            stat[1] += ms
            stat[2] = min(stat[2], ms)
            stat[3] = max(stat[3], ms)

            now = time.monotonic()
            if now >= self._next_log:
                self._next_log = now + self._log_interval_s
                parts = []
                for key in sorted(self._stats):
                    n, total, min_ms, max_ms = self._stats[key]
                    parts.append(
                        f"{key}: n={int(n)} avg={total / n:.2f}ms "
                        f"min={min_ms:.2f}ms max={max_ms:.2f}ms"
                    )
                msg = f"PERF PROXY latency summary | {' | '.join(parts)}"
        if msg is not None:
            print(msg, flush=True)
            logger.info(msg)


def _proxy_latency_interval() -> float:
    val = os.getenv("PROXY_LATENCY_LOG_INTERVAL", "30")
    try:
        return float(val)
    except ValueError:
        return 30.0


_PROXY_LATENCY = _ProxyLatencyTracker(_proxy_latency_interval())


def affinity_key(req_data: dict, nchars: int) -> str | None:
    """Conversation key for prefix-affinity routing: a hash of the first
    `nchars` characters of the request's messages (chat) or prompt. Requests
    of one conversation (and subagents sharing its opening) map to one key."""
    body = req_data.get("messages")
    if body is None:
        body = req_data.get("prompt")
    if body is None:
        return None
    return hashlib.sha1(
        _sorted_json_prefix(body, nchars).encode("utf-8", "replace")
    ).hexdigest()


def _sorted_json_prefix(body: Any, nchars: int) -> str:
    """``json.dumps(body, sort_keys=True)[:nchars]`` without serializing the
    whole body. A list body (chat messages) is serialized one element at a
    time and stops once ``nchars`` characters exist; json.dumps joins list
    items with ", " inside "[...]", so the prefix is identical. Multi-MB
    agentic prompts made the full dump a per-request event-loop stall."""
    if isinstance(body, str):
        return body[:nchars]
    if not isinstance(body, list):
        return json.dumps(body, sort_keys=True)[:nchars]
    parts = ["["]
    size = 1
    for i, item in enumerate(body):
        if size >= nchars:
            break
        piece = (", " if i else "") + json.dumps(item, sort_keys=True)
        parts.append(piece)
        size += len(piece)
    else:
        parts.append("]")
    return "".join(parts)[:nchars]


class _StickyMap:
    """Key -> instance index, LRU-bounded."""

    def __init__(self, capacity: int = 65536):
        self._map: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._capacity = capacity

    def get(self, key: str) -> int | None:
        idx = self._map.get(key)
        if idx is not None:
            self._map.move_to_end(key)
        return idx

    def put(self, key: str, idx: int) -> None:
        self._map[key] = idx
        self._map.move_to_end(key)
        while len(self._map) > self._capacity:
            self._map.popitem(last=False)


class _PrefillRouter:
    """Picks a prefill instance. round_robin cycles; affinity keeps a
    conversation on the P that computed (and caches) its prefix, re-homing it
    to the least-loaded P when the sticky one has more than `slack` requests
    in flight above the least-loaded one."""

    def __init__(self, num: int, policy: str, slack: int = 8):
        self.policy = policy
        self.slack = slack
        self.inflight = [0] * num
        self.dispatched = [0] * num
        self.rehomed = 0
        self._cycle = itertools.cycle(range(num))
        self._sticky = _StickyMap()

    def _least_loaded(self) -> int:
        low = min(self.inflight)
        for _ in range(len(self.inflight)):
            idx = next(self._cycle)
            if self.inflight[idx] == low:
                return idx
        return 0

    def acquire(self, key: str | None = None) -> int:
        if self.policy == "affinity" and len(self.inflight) > 1:
            idx = self._sticky.get(key) if key is not None else None
            if idx is None or self.inflight[idx] > min(self.inflight) + self.slack:
                if idx is not None:
                    self.rehomed += 1
                idx = self._least_loaded()
                if key is not None:
                    self._sticky.put(key, idx)
        else:
            idx = next(self._cycle)
        self.inflight[idx] += 1
        self.dispatched[idx] += 1
        return idx

    def release(self, idx: int) -> None:
        self.inflight[idx] -= 1


_METRIC_RE = re.compile(
    r"^(vllm:kv_cache_usage_perc|vllm:num_requests_running|vllm:num_requests_waiting)"
    r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"
)


def parse_engine_metrics(text: str) -> dict[str, float]:
    """kv_cache_usage_perc / num_requests_running / num_requests_waiting from
    a vLLM /metrics page (summed over label sets)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _METRIC_RE.match(line.strip())
        if m:
            name = m.group(1).split(":", 1)[1]
            out[name] = out.get(name, 0.0) + float(m.group(2))
    return out


class _DecodeRouter:
    """Picks a decode instance once a request's prefill returns.

    round_robin cycles through the instances. least_loaded picks the one with
    the fewest requests in flight through this proxy, ties round robin. The
    counts change only on the event loop, so no lock is needed.
    """

    def __init__(
        self,
        num_decodes: int,
        policy: str,
        log_interval_s: float,
        max_num_seqs: int = 64,
        slack: float = 0.15,
        kv_high: float = 0.92,
    ):
        self.policy = policy
        self.inflight = [0] * num_decodes
        self.dispatched = [0] * num_decodes
        self._cycle = itertools.cycle(range(num_decodes))
        self._log_interval_s = log_interval_s
        self._next_log = time.monotonic() + log_interval_s
        # affinity_kv: polled engine metrics per instance and sticky keys.
        self.metrics: list[dict[str, float]] = [{} for _ in range(num_decodes)]
        self.max_num_seqs = max(max_num_seqs, 1)
        self.slack = slack
        self.kv_high = kv_high
        self.rehomed = 0
        self._sticky = _StickyMap()

    def score(self, idx: int) -> float:
        """Load of a decode instance: KV usage + running and waiting shares of
        max_num_seqs; proxy inflight stands in until metrics arrive."""
        m = self.metrics[idx]
        n = float(self.max_num_seqs)
        if not m:
            return self.inflight[idx] / n
        return (
            m.get("kv_cache_usage_perc", 0.0)
            + max(m.get("num_requests_running", 0.0), self.inflight[idx]) / n
            + 2.0 * m.get("num_requests_waiting", 0.0) / n
        )

    def _best(self) -> int:
        scores = [self.score(i) for i in range(len(self.inflight))]
        low = min(scores)
        for _ in range(len(scores)):
            idx = next(self._cycle)
            if scores[idx] == low:
                return idx
        return 0

    def acquire(self, key: str | None = None) -> int:
        if self.policy == "affinity_kv" and len(self.inflight) > 1:
            idx = self._sticky.get(key) if key is not None else None
            if idx is not None:
                best = self._best()
                kv = self.metrics[idx].get("kv_cache_usage_perc", 0.0)
                if kv > self.kv_high or self.score(idx) > self.score(best) + self.slack:
                    self.rehomed += 1
                    idx = best
            else:
                idx = self._best()
            if key is not None:
                self._sticky.put(key, idx)
        elif self.policy == "least_loaded":
            low = min(self.inflight)
            # Some index holds the minimum, so this stops within one lap.
            for _ in range(len(self.inflight)):
                idx = next(self._cycle)
                if self.inflight[idx] == low:
                    break
        else:
            idx = next(self._cycle)
        self.inflight[idx] += 1
        self.dispatched[idx] += 1
        self._maybe_log()
        return idx

    def release(self, idx: int) -> None:
        self.inflight[idx] -= 1

    def _maybe_log(self) -> None:
        if self._log_interval_s <= 0:
            return
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self._log_interval_s
            s3_state = getattr(self, "stage3_state", None)
            s3_str = ""
            if s3_state is not None and getattr(s3_state, "stage3_limit", 0) > 0:
                s3_str = (
                    f" stage3_inflight={s3_state.stage3_inflight}"
                    f"/{s3_state.stage3_limit}"
                )
            print(
                f"PERF PROXY decode_routing policy={self.policy} "
                f"dispatched={self.dispatched} inflight={self.inflight}"
                f" rehomed={self.rehomed} scores="
                f"{[round(self.score(i), 3) for i in range(len(self.inflight))]}"
                f"{s3_str}",
                flush=True,
            )
            prefill = getattr(self, "prefill_router", None)
            if prefill is not None:
                print(
                    f"PERF PROXY prefill_routing policy={prefill.policy} "
                    f"dispatched={prefill.dispatched} inflight={prefill.inflight} "
                    f"rehomed={prefill.rehomed}",
                    flush=True,
                )


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _keepalive_listen_socket(host: str, port: int, keepidle_s: int):
    """A bound TCP listening socket with server-side keepalive probes:
    first probe after `keepidle_s` idle seconds, then every
    PROXY_TCP_KEEPINTVL_S (default 30) seconds, giving up after
    PROXY_TCP_KEEPCNT (default 8) unanswered probes."""
    import socket

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, keepidle_s)
    sock.setsockopt(
        socket.IPPROTO_TCP,
        socket.TCP_KEEPINTVL,
        max(1, _env_int("PROXY_TCP_KEEPINTVL_S", 30)),
    )
    sock.setsockopt(
        socket.IPPROTO_TCP, socket.TCP_KEEPCNT, max(1, _env_int("PROXY_TCP_KEEPCNT", 8))
    )
    sock.bind((host, port))
    return sock


# Large request bodies (agentic prompts reach 0.5-0.7M tokens, several MB of
# JSON) are parsed and re-serialized in a worker thread: done inline, every
# request stalls the event loop for tens of ms, and at c256 those stalls add
# up to seconds in which the proxy neither reads client bodies nor answers
# them, which shows up client-side as broken pipes / connection timeouts.
_BODY_OFFLOOP_MIN_BYTES = _env_int("PROXY_BODY_OFFLOOP_MIN_BYTES", 262144)


def _json_dumps_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


async def _loads_maybe_offloop(body: bytes) -> Any:
    if _BODY_OFFLOOP_MIN_BYTES > 0 and len(body) >= _BODY_OFFLOOP_MIN_BYTES:
        return await asyncio.to_thread(json.loads, body)
    return json.loads(body)


async def _dumps_maybe_offloop(obj: Any, size_hint: int) -> bytes:
    if _BODY_OFFLOOP_MIN_BYTES > 0 and size_hint >= _BODY_OFFLOOP_MIN_BYTES:
        return await asyncio.to_thread(_json_dumps_bytes, obj)
    return _json_dumps_bytes(obj)


class _LoopLagMonitor:
    """Measures event-loop lag: a task sleeps ``tick_s`` and records how late
    it wakes. Logs a PERF PROXY loop_lag line when one wake is later than
    PROXY_LOOP_LAG_LOG_MS (0 disables logging); the max is also kept for
    the latency summary."""

    def __init__(self, tick_s: float = 0.05, log_ms: float | None = None):
        self.tick_s = tick_s
        self.log_ms = (
            _env_float("PROXY_LOOP_LAG_LOG_MS", 1000.0) if log_ms is None else log_ms
        )
        self.max_ms = 0.0
        self.samples = 0

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            t0 = loop.time()
            await asyncio.sleep(self.tick_s)
            lag_ms = max(0.0, (loop.time() - t0 - self.tick_s) * 1000.0)
            self.samples += 1
            self.max_ms = max(self.max_ms, lag_ms)
            if self.log_ms > 0 and lag_ms >= self.log_ms:
                print(f"PERF PROXY loop_lag ms={lag_ms:.1f}", flush=True)


# Kernel TCP counters that tell why a client connect can go unanswered under a
# connection burst (listen-queue overflow, SYN drops, PAWS / TIME_WAIT rejects).
_TCP_STAT_KEYS = (
    "ListenOverflows",
    "ListenDrops",
    "TCPReqQFullDrop",
    "TCPReqQFullDoCookies",
    "SyncookiesSent",
    "SyncookiesFailed",
    "PAWSActive",
    "PAWSEstab",
    "TCPTimeWaitOverflow",
    "TW",
    "TWRecycled",
    "TWKilled",
    "TCPAbortOnData",
)


def _read_tcp_stats(path: str = "/proc/net/netstat") -> dict[str, int]:
    """TcpExt counters in `_TCP_STAT_KEYS` (empty if unreadable)."""
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return {}
    out: dict[str, int] = {}
    for names, values in zip(lines[::2], lines[1::2]):
        n, v = names.split(), values.split()
        if not n or n[0] != "TcpExt:" or len(n) != len(v):
            continue
        for key, value in zip(n[1:], v[1:]):
            if key in _TCP_STAT_KEYS:
                out[key] = int(value)
    return out


def _read_int(path: str) -> int | None:
    try:
        return int(open(path).read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


class _TcpStatsMonitor:
    """Every PROXY_TCP_STATS_S seconds (0 disables) logs a PERF PROXY tcp_stats
    line with the counters that changed since the last line, so a lost client
    connect can be matched to listen overflow, SYN drops or PAWS rejects."""

    def __init__(self, interval_s: float | None = None, path: str = "/proc/net/netstat"):
        self.interval_s = (
            _env_float("PROXY_TCP_STATS_S", 10.0) if interval_s is None else interval_s
        )
        self.path = path
        self.last = _read_tcp_stats(path)

    def delta_line(self) -> str | None:
        now = _read_tcp_stats(self.path)
        diff = {k: now[k] - self.last.get(k, 0) for k in now if now[k] != self.last.get(k, 0)}
        self.last = now
        if not diff:
            return None
        return "PERF PROXY tcp_stats " + " ".join(f"{k}=+{v}" for k, v in sorted(diff.items()))

    async def run(self) -> None:
        if self.interval_s <= 0:
            return
        print(
            "PERF PROXY tcp_stats start somaxconn="
            f"{_read_int('/proc/sys/net/core/somaxconn')} syn_backlog="
            f"{_read_int('/proc/sys/net/ipv4/tcp_max_syn_backlog')} syn_retries="
            f"{_read_int('/proc/sys/net/ipv4/tcp_syn_retries')} "
            + " ".join(f"{k}={v}" for k, v in sorted(self.last.items())),
            flush=True,
        )
        while True:
            await asyncio.sleep(self.interval_s)
            line = self.delta_line()
            if line:
                print(line, flush=True)


# Retries here are deliberately limited to failures that provably occur before
# any request byte is written to the socket, so the backend holds no state for
# the request and a replay is indistinguishable from a first attempt:
#   ConnectError   - the TCP/TLS connection was never established.
#   ConnectTimeout - timed out establishing that connection.
#   PoolTimeout    - timed out waiting for a free slot in the local pool, so we
#                    never even got a socket to write to.
# ConnectTimeout and PoolTimeout subclass TimeoutException, *not* ConnectError,
# so they have to be named explicitly.
#
# Anything that fails *after* the request hits the wire (ReadError, WriteError,
# ReadTimeout, 5xx) must NOT be retried from this proxy: vLLM derives its
# internal request id straight from the X-Request-Id header we send, so a
# replay is seen by the engine as the same request arriving twice. That trips
# `assert existing.streaming_queue is not None, "duplicate request id"` in
# Scheduler.add_request, which raises inside the engine loop and takes down the
# whole EngineCore rather than failing the single request. On the decode hop it
# additionally collides with the Raiden Stage-3 KV registration keyed by the
# same id. Recovering those cases requires re-running prefill under a fresh
# request id to mint a new KV uuid, which has to happen at the request-flow
# level (see _handle_completions), not inside a per-hop wrapper.
_PRE_SEND_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_MAX_ATTEMPTS = max(1, _env_int("PROXY_MAX_ATTEMPTS", 5))
_RETRY_BASE_DELAY_S = _env_float("PROXY_RETRY_BASE_DELAY_S", 0.5)


def _log_unsafe_transport_failure(
    phase: str, request_id: str, exc: Exception, detail: str = ""
) -> None:
    """Flag a failure that cannot be retried safely at this layer."""
    msg = (
        f"[UNSAFE-{phase}] req_id={request_id} failed after the request "
        f"was already sent: {exc!r}. Not retrying: the server may have "
        f"admitted this request, and replaying it with the same "
        f"X-Request-Id would collide with the in-flight vLLM request id "
        f"(and the Raiden KV registration on the decode hop). Recovery "
        f"needs a fresh request id + new KV uuid and must be handled at "
        f"the request-flow level, not in this per-hop retry wrapper."
    )
    if detail:
        msg = f"{msg} {detail}"
    print(msg, flush=True)
    logger.error(msg)


async def _backoff_before_retry(
    attempt: int, phase: str, request_id: str, exc: Exception
) -> None:
    delay = _RETRY_BASE_DELAY_S * (2**attempt)
    msg = (
        f"[RETRY-{phase}] attempt {attempt + 1}/{_MAX_ATTEMPTS} "
        f"failed for req_id={request_id}: {exc!r}, "
        f"retrying in {delay:.1f}s"
    )
    print(msg, flush=True)
    logger.warning(msg)
    await asyncio.sleep(delay)


# Prefill hop only: a transport error *before any response byte* (the pooled
# connection was reaped, "Server disconnected without sending a response")
# is retried once under a fresh X-Request-Id. A fresh id cannot collide with
# the first attempt inside vLLM (see above); if the first attempt was in fact
# admitted, the P computes it once more and its parked KV ages out with the
# producer lease. The decode hop never retries: its id is bound to the KV
# uuid that prefill minted. PROXY_PREFILL_SAFE_RETRY=0 turns this off.
_PREFILL_SAFE_RETRY = _env_int("PROXY_PREFILL_SAFE_RETRY", 1) > 0
_PRE_RESPONSE_ERRORS = (
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
)


async def _post_with_retries(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    headers: dict,
    request_id: str,
    phase: str,
    body: bytes | None = None,
):
    """POST to a backend. Connection-establishment failures are retried as
    is; on the prefill hop a failure before the first response byte is
    retried once under a fresh request id (``_PREFILL_SAFE_RETRY``)."""
    if body is None:
        body = _json_dumps_bytes(req_data)
    headers = {**headers, "Content-Type": "application/json"}
    client = client_info["client"]
    safe_retry_left = 1 if (phase == "PREFILL" and _PREFILL_SAFE_RETRY) else 0
    attempt = 0
    while True:
        try:
            request = client.build_request("POST", endpoint, content=body, headers=headers)
            response = await client.send(request, stream=True)
        except _PRE_SEND_ERRORS as e:
            if attempt >= _MAX_ATTEMPTS - 1:
                raise
            await _backoff_before_retry(attempt, phase, request_id, e)
            attempt += 1
            continue
        except _PRE_RESPONSE_ERRORS as e:
            # No status line came back, so nothing of a response was seen.
            if safe_retry_left > 0:
                safe_retry_left -= 1
                new_id = str(uuid.uuid4())
                msg = (
                    f"[RETRY-{phase}-FRESH-ID] req_id={request_id} failed before "
                    f"any response byte: {e!r}; retrying once as X-Request-Id={new_id}"
                )
                print(msg, flush=True)
                logger.warning(msg)
                headers = {**headers, "X-Request-Id": new_id}
                continue
            _log_unsafe_transport_failure(phase, request_id, e)
            raise
        except httpx.TransportError as e:
            _log_unsafe_transport_failure(phase, request_id, e)
            raise
        # A response has started: from here on nothing is retried.
        try:
            await response.aread()
        except httpx.TransportError as e:
            _log_unsafe_transport_failure(
                phase, request_id, e, "Failed after the response had started."
            )
            raise
        finally:
            await response.aclose()
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code >= 500:
                _log_unsafe_transport_failure(phase, request_id, e)
            raise
        return response


def _render_endpoint_for_api(api: str) -> str | None:
    # Upstream vLLM does not expose a /render endpoint; tokenization occurs
    # directly within the prefill engine.
    return None


def _token_ids_from_completion_render(rendered: Any) -> list[int] | list[list[int]]:
    if not isinstance(rendered, list) or not rendered:
        raise ValueError("Completion render response must be a non-empty list")

    prompts: list[list[int]] = []
    for item in rendered:
        if not isinstance(item, dict):
            raise ValueError("Completion render item must be an object")
        token_ids = item.get("token_ids")
        if not isinstance(token_ids, list) or not all(
            type(token_id) is int and token_id >= 0 for token_id in token_ids
        ):
            raise ValueError("Completion render item must contain token_ids")
        prompts.append(token_ids)

    return prompts[0] if len(prompts) == 1 else prompts


def _replace_prompt_with_rendered_token_ids(req_data: dict, rendered: Any) -> dict:
    req_data = req_data.copy()
    req_data["prompt"] = _token_ids_from_completion_render(rendered)
    req_data.pop("prompt_embeds", None)
    return req_data


def _json_escape_non_ascii(text: str) -> bytes:
    """Encode text as ASCII bytes while preserving JSON string semantics."""
    if text.isascii():
        return text.encode("ascii")

    parts = []
    for char in text:
        codepoint = ord(char)
        if codepoint < 128:
            parts.append(char)
        elif codepoint <= 0xFFFF:
            parts.append(f"\\u{codepoint:04x}")
        else:
            codepoint -= 0x10000
            high_surrogate = 0xD800 + (codepoint >> 10)
            low_surrogate = 0xDC00 + (codepoint & 0x3FF)
            parts.append(f"\\u{high_surrogate:04x}\\u{low_surrogate:04x}")
    return "".join(parts).encode("ascii")


class _AsciiSafeStreamEncoder:
    """Converts UTF-8 stream chunks to ASCII-only JSON-compatible chunks."""

    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")()

    def encode(self, chunk: bytes = b"", *, final: bool = False) -> bytes:
        text = self._decoder.decode(chunk, final=final)
        if not text:
            return b""
        return _json_escape_non_ascii(text)


async def _poll_decode_metrics(clients: list, router: "_DecodeRouter") -> None:
    """affinity_kv: refresh each decode instance's KV usage / running / waiting
    from its /metrics every PROXY_METRICS_INTERVAL_S (default 1 s)."""
    interval = _env_float("PROXY_METRICS_INTERVAL_S", 1.0)
    while True:
        for info in clients:
            try:
                resp = await info["client"].get("/metrics", timeout=2.0)
                if resp.status_code == 200:
                    router.metrics[info["id"]] = parse_engine_metrics(resp.text)
            except Exception:
                pass
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []

    # keepalive_expiry must stay *below* the backend's keep-alive timeout,
    # otherwise the pool hands out sockets the server has already reaped and
    # the next request dies with ReadError/RemoteProtocolError -- which we
    # cannot retry safely (see _PRE_SEND_ERRORS above). vLLM runs uvicorn with
    # timeout_keep_alive=VLLM_HTTP_TIMEOUT_KEEP_ALIVE, default 5s, and httpx's
    # own default expiry is also 5.0, so out of the box the two race exactly.
    # 4.0 buys a second of margin; raise VLLM_HTTP_TIMEOUT_KEEP_ALIVE on the
    # backends if you want longer-lived connections.
    keepalive_expiry = _env_float("PROXY_KEEPALIVE_EXPIRY_S", 4.0)
    limits = httpx.Limits(
        max_connections=None,
        max_keepalive_connections=None,
        keepalive_expiry=keepalive_expiry,
    )

    # Create prefill clients
    for i, (host, port) in enumerate(global_args.prefiller_instances):
        prefiller_base_url = f"http://{host}:{port}"
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None, base_url=prefiller_base_url, limits=limits
                ),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    # Create decode clients
    for i, (host, port) in enumerate(global_args.decoder_instances):
        decoder_base_url = f"http://{host}:{port}"
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None, base_url=decoder_base_url, limits=limits
                ),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    # Initialize round-robin iterators
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.prefill_router = _PrefillRouter(
        len(app.state.prefill_clients),
        global_args.prefill_routing,
        slack=global_args.prefill_affinity_slack,
    )
    app.state.decode_router = _DecodeRouter(
        len(app.state.decode_clients),
        global_args.decode_routing,
        _proxy_latency_interval(),
        max_num_seqs=global_args.decode_max_num_seqs,
        slack=global_args.decode_affinity_slack,
        kv_high=global_args.decode_affinity_kv_high,
    )
    app.state.decode_router.prefill_router = app.state.prefill_router
    max_s3 = max(0, int(global_args.max_stage3_inflight))
    app.state.stage3_sem = asyncio.Semaphore(max_s3) if max_s3 > 0 else None
    app.state.stage3_limit = max_s3
    app.state.stage3_inflight = 0
    app.state.decode_router.stage3_state = app.state
    app.state.loop_lag = _LoopLagMonitor()
    lag_task = asyncio.create_task(app.state.loop_lag.run())
    tcp_task = asyncio.create_task(_TcpStatsMonitor().run())
    poller = None
    if global_args.decode_routing == "affinity_kv" and len(app.state.decode_clients) > 1:
        poller = asyncio.create_task(
            _poll_decode_metrics(app.state.decode_clients, app.state.decode_router)
        )

    print(
        f"Initialized {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients "
        f"(decode routing: {global_args.decode_routing})."
    )

    yield
    lag_task.cancel()
    tcp_task.cancel()
    if poller is not None:
        poller.cancel()

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")

    # For prefiller instances
    parser.add_argument(
        "--prefiller-hosts",
        "--prefiller-host",
        type=str,
        nargs="+",
        default=["localhost"],
    )
    parser.add_argument(
        "--prefiller-ports", "--prefiller-port", type=int, nargs="+", default=[8400]
    )

    # For decoder instances
    parser.add_argument(
        "--decoder-hosts", "--decoder-host", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", "--decoder-port", type=int, nargs="+", default=[9400]
    )
    parser.add_argument(
        "--decode-routing",
        choices=["round_robin", "least_loaded", "affinity_kv"],
        default=os.getenv("PROXY_DECODE_ROUTING", "round_robin"),
        help="How a request picks its decode instance once prefill returns: "
        "round_robin, or least_loaded (fewest requests in flight here).",
    )
    parser.add_argument(
        "--prefill-routing",
        choices=["round_robin", "affinity"],
        default=os.getenv("PROXY_PREFILL_ROUTING", "round_robin"),
        help="round_robin, or affinity: keep a conversation on the prefill "
        "instance that caches its prefix (re-home when overloaded).",
    )
    parser.add_argument(
        "--prefill-affinity-slack",
        type=int,
        default=_env_int("PROXY_PREFILL_AFFINITY_SLACK", 8),
    )
    parser.add_argument(
        "--affinity-chars",
        type=int,
        default=_env_int("PROXY_AFFINITY_CHARS", 4096),
        help="Characters of the messages/prompt hashed into the affinity key.",
    )
    parser.add_argument(
        "--decode-max-num-seqs",
        type=int,
        default=_env_int("PROXY_DECODE_MAX_NUM_SEQS", 64),
        help="affinity_kv: decode max_num_seqs, to normalize running/waiting.",
    )
    parser.add_argument(
        "--decode-affinity-slack",
        type=float,
        default=_env_float("PROXY_DECODE_AFFINITY_SLACK", 0.15),
        help="affinity_kv: score margin before rehoming a sticky session to another decode.",
    )
    parser.add_argument(
        "--decode-affinity-kv-high",
        type=float,
        default=_env_float("PROXY_DECODE_AFFINITY_KV_HIGH", 0.92),
        help="affinity_kv: decode KV usage threshold that forces rehoming.",
    )
    parser.add_argument(
        "--max-stage3-inflight",
        type=int,
        default=_env_int("PROXY_MAX_STAGE3_INFLIGHT", 0),
        help="Backpressure cap on requests concurrently between prefill_send "
        "and decode first_chunk (prevents Decode Deferred queue from pinning "
        "98%+ of Prefill HBM); 0 disables.",
    )

    args = parser.parse_args()

    # Validate and pair hosts with ports
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller hosts must match number of prefiller ports"
        )

    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")

    # Create tuples of (host, port) for each service type
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))

    return args


def get_next_client(app, service_type: str):
    """
    Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: 'prefill'

    Returns:
        The next client to use
    """
    if service_type == "prefill":
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_prefill(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
    size_hint: int = 0,
):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    # Must overwrite these for prefill workers.
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        **(forwarded or {}),
    }

    body = await _dumps_maybe_offloop(req_data, size_hint)
    return await _post_with_retries(
        client_info, endpoint, req_data, headers, request_id, phase="PREFILL",
        body=body,
    )


async def render_completion_prompt(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
):
    """
    Render/tokenize a completion request once so downstream P/D requests can
    use prompt token IDs instead of retokenizing raw text independently.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        **(forwarded or {}),
    }

    return await _post_with_retries(
        client_info, endpoint, req_data, headers, request_id, phase="RENDER"
    )


async def stream_from_decode(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
    size_hint: int = 0,
):
    """
    Asynchronously stream response from a service using a client from the pool.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        **(forwarded or {}),
    }
    body = await _dumps_maybe_offloop(req_data, size_hint)

    for attempt in range(_MAX_ATTEMPTS):
        yielded_any = False
        try:
            async with client_info["client"].stream(
                "POST", endpoint, content=body, headers=headers
            ) as response:
                if response.status_code >= 400:
                    # Streaming responses are not read on entry, so pull the
                    # body first or the raised error carries no vLLM detail.
                    await response.aread()
                response.raise_for_status()
                encoder = _AsciiSafeStreamEncoder()
                async for chunk in response.aiter_bytes():
                    chunk = encoder.encode(chunk)
                    if chunk:
                        yielded_any = True
                        yield chunk
                chunk = encoder.encode(final=True)
                if chunk:
                    yielded_any = True
                    yield chunk
            return
        except _PRE_SEND_ERRORS as e:
            # Never reached the decode server, so the KV handle minted by
            # prefill is still parked and unclaimed: safe to re-send as-is.
            if attempt == _MAX_ATTEMPTS - 1:
                raise
            await _backoff_before_retry(attempt, "DECODE", request_id, e)
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            if yielded_any:
                detail = (
                    "Stream had already emitted bytes to the client, "
                    "so the response is truncated."
                )
            else:
                detail = (
                    "Failed before the first byte; the client will "
                    "still see HTTP 200 followed by an empty/short "
                    "body because StreamingResponse has already "
                    "flushed headers."
                )
            _log_unsafe_transport_failure("DECODE", request_id, e, detail)
            raise


async def _handle_completions(api: str, request: Request):
    try:
        t_request_recv_perf = time.perf_counter()
        raw_body = await request.body()
        req_data = await _loads_maybe_offloop(raw_body)
        size_hint = len(raw_body)
        del raw_body
        request_id = str(uuid.uuid4())
        # vLLM sends a request carrying X-data-parallel-rank to that DP rank of
        # the engine. Passed to both hops, so that a client can hold a request
        # to one prefill replica and one decode replica.
        forwarded = {}
        if (dp_rank := request.headers.get("X-data-parallel-rank")) is not None:
            forwarded["X-data-parallel-rank"] = dp_rank
        print(
            f"PERF PROXY req_received req_id={request_id} ts={time.time():.6f}",
            flush=True,
        )

        # Pick the prefill instance: round robin, or prefix affinity.
        akey = affinity_key(req_data, global_args.affinity_chars)
        stage3_sem = getattr(request.app.state, "stage3_sem", None)
        stage3_released = True
        if stage3_sem is not None:
            await stage3_sem.acquire()
            request.app.state.stage3_inflight += 1
            stage3_released = False

        def release_stage3() -> None:
            nonlocal stage3_released
            if not stage3_released:
                stage3_released = True
                request.app.state.stage3_inflight -= 1
                stage3_sem.release()

        try:
            prefill_router = request.app.state.prefill_router
            prefill_idx = prefill_router.acquire(akey)
            prefill_client_info = request.app.state.prefill_clients[prefill_idx]
            render_endpoint = _render_endpoint_for_api(api)
            if render_endpoint is not None:
                try:
                    render_response = await render_completion_prompt(
                        prefill_client_info, render_endpoint, req_data, request_id, forwarded
                    )
                except BaseException:
                    prefill_router.release(prefill_idx)
                    raise
                req_data = _replace_prompt_with_rendered_token_ids(
                    req_data, render_response.json()
                )

            # Send request to prefill service
            t_prefill_send = time.time()
            t_prefill_send_perf = time.perf_counter()
            print(
                f"PERF PROXY prefill_send req_id={request_id} ts={t_prefill_send:.6f}",
                flush=True,
            )
            try:
                response = await send_request_to_prefill(
                    prefill_client_info, api, req_data, request_id, forwarded,
                    size_hint=size_hint,
                )
            finally:
                prefill_router.release(prefill_idx)
            t_prefill_recv = time.time()
            t_prefill_recv_perf = time.perf_counter()
            prefill_ms = (t_prefill_recv_perf - t_prefill_send_perf) * 1000.0
            _PROXY_LATENCY.record("prefill", prefill_ms)
            _PROXY_LATENCY.record(
                "prefill_from_req", (t_prefill_recv_perf - t_request_recv_perf) * 1000.0
            )

            # Extract the needed fields
            response_json = response.json()
            kv_transfer_params = response_json.get("kv_transfer_params", {})
            kv_uuid = kv_transfer_params.get("uuid") if kv_transfer_params else None
            kv_uuid_log = f" kv_uuid={kv_uuid}" if kv_uuid is not None else ""
            print(
                f"PERF PROXY prefill_recv req_id={request_id} ts={t_prefill_recv:.6f} "
                f"dur_ms={prefill_ms:.2f}{kv_uuid_log}",
                flush=True,
            )

            if kv_transfer_params:
                req_data["kv_transfer_params"] = kv_transfer_params

            # Pick the decode instance: the next in turn, or the least loaded.
            router = request.app.state.decode_router
            decode_idx = router.acquire(akey)
            decode_client_info = request.app.state.decode_clients[decode_idx]
        except BaseException:
            release_stage3()
            raise

        released = False

        def release_decode() -> None:
            # Called from the stream's finally and again as the response's
            # background task, which also covers a stream that never started.
            nonlocal released
            release_stage3()
            if not released:
                released = True
                router.release(decode_idx)

        logger.debug("Using %s %s", prefill_client_info, decode_client_info)

        # Stream response from decode service
        async def generate_stream():
            try:
                t_decode_send = time.time()
                t_decode_send_perf = time.perf_counter()
                print(
                    f"PERF PROXY decode_send req_id={request_id} "
                    f"decode={decode_idx} ts={t_decode_send:.6f}{kv_uuid_log}",
                    flush=True,
                )
                first = True
                async for chunk in stream_from_decode(
                    decode_client_info, api, req_data, request_id, forwarded,
                    size_hint=size_hint,
                ):
                    if first:
                        release_stage3()
                        t_first = time.time()
                        t_first_perf = time.perf_counter()
                        decode_first_ms = (t_first_perf - t_decode_send_perf) * 1000.0
                        ttft_ms = (t_first_perf - t_request_recv_perf) * 1000.0
                        _PROXY_LATENCY.record("decode_first", decode_first_ms)
                        _PROXY_LATENCY.record("ttft", ttft_ms)
                        print(
                            f"PERF PROXY first_chunk req_id={request_id} "
                            f"ts={t_first:.6f} "
                            f"dur_from_decode_send_ms={decode_first_ms:.2f} "
                            f"ttft_ms={ttft_ms:.2f}{kv_uuid_log}",
                            flush=True,
                        )
                        first = False
                    yield chunk
            finally:
                release_decode()

        # text/event-stream when the caller asked for a stream, which is what
        # the decode instance is actually sending back. Declared as
        # application/json, a client parses each SSE frame - "data: {...}" prefix
        # and all - as one JSON document, and every request fails; aiperf's
        # agentic replay does exactly that, while the non-streaming callers this
        # proxy had until now (check_completions.py, lm_eval) never noticed.
        media_type = (
            "text/event-stream" if req_data.get("stream") else "application/json"
        )
        return StreamingResponse(
            generate_stream(),
            media_type=media_type,
            background=BackgroundTask(release_decode),
        )

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


@app.get("/v1/models")
async def models():
    """The decode instance's model list, which is the pair's.

    Part of the OpenAI surface this proxy presents: a client resolves the served
    model name here, and the ModelCard's max_model_len is how a benchmark client
    learns the window it is replaying against. Both instances serve the same
    model; decode is the one that finishes a request.
    """
    client = app.state.decode_clients[0]["client"]
    response = await client.get("/v1/models")
    return JSONResponse(status_code=response.status_code, content=response.json())


@app.get("/healthcheck")
async def healthcheck():
    """Simple endpoint to check if the server is running."""
    router = app.state.decode_router
    return {
        "status": "ok",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients),
        "decode_routing": router.policy,
        "decode_inflight": router.inflight,
        "decode_dispatched": router.dispatched,
        "loop_lag_max_ms": round(app.state.loop_lag.max_ms, 1),
    }


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn_kwargs: dict[str, Any] = dict(
        timeout_keep_alive=_env_int("PROXY_TIMEOUT_KEEP_ALIVE_S", 60),
        # Listen backlog for client connection bursts (the kernel caps it at
        # net.core.somaxconn); uvicorn's default is 2048.
        backlog=_env_int("PROXY_BACKLOG", 2048),
    )
    keepidle_s = _env_int("PROXY_TCP_KEEPIDLE_S", 0)
    if keepidle_s > 0:
        # Queued requests can sit on a client socket with no bytes either way
        # for many minutes before the first token; a network path that
        # expires idle flows then drops the socket (client sees ETIMEDOUT).
        # Kernel keepalive probes from the server side keep the flow alive.
        # Linux copies these options from the listening socket to every
        # accepted socket, so they are set once on a socket bound here.
        listen_sock = _keepalive_listen_socket(
            global_args.host, global_args.port, keepidle_s
        )
        print(
            f"PERF PROXY tcp_keepalive idle_s={keepidle_s} "
            f"intvl_s={_env_int('PROXY_TCP_KEEPINTVL_S', 30)} "
            f"cnt={_env_int('PROXY_TCP_KEEPCNT', 8)}",
            flush=True,
        )
        # asyncio's create_server(sock=...) calls listen(backlog) on it.
        uvicorn.Server(uvicorn.Config(app, **uvicorn_kwargs)).run(sockets=[listen_sock])
    else:
        uvicorn.run(app, host=global_args.host, port=global_args.port, **uvicorn_kwargs)
