# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import codecs
import collections
import gc
import hashlib
import itertools
import json
import logging
import os
import pickle
import re
import socket
import sys

try:
    import orjson
except ImportError:  # stdlib json then
    orjson = None
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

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


def _json_body(req_data: dict, headers: dict) -> dict:
    """httpx kwargs (body + headers) for a JSON POST. A rendered prompt is a
    list of up to ~10^6 token ids; httpx's stdlib json encodes it in ~30 ms on
    the event loop, once for P and once for D, serializing concurrent requests.
    orjson takes ~3 ms."""
    if orjson is None:
        return {"json": req_data, "headers": headers}
    return {
        "content": orjson.dumps(req_data),
        "headers": {**headers, "Content-Type": "application/json"},
    }


async def _post_with_retries(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    headers: dict,
    request_id: str,
    phase: str,
):
    """POST to a backend, retrying only connection-establishment failures."""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = await client_info["client"].post(
                endpoint, **_json_body(req_data, headers)
            )
            response.raise_for_status()
            return response
        except _PRE_SEND_ERRORS as e:
            if attempt == _MAX_ATTEMPTS - 1:
                raise
            await _backoff_before_retry(attempt, phase, request_id, e)
        except httpx.HTTPStatusError as e:
            if e.response.status_code >= 500:
                _log_unsafe_transport_failure(phase, request_id, e)
            raise
        except httpx.TransportError as e:
            _log_unsafe_transport_failure(phase, request_id, e)
            raise


def _render_endpoint_for_api(api: str) -> str | None:
    # This vLLM build has no /v1/completions/render, so the proxy tokenizes once
    # through /tokenize and sends the token IDs to both P and D; otherwise each
    # of them tokenizes the raw text again, back to back on the TTFT path.
    # PROXY_RENDER=0 restores raw-text forwarding.
    if api == "/v1/completions" and os.environ.get("PROXY_RENDER", "1") != "0":
        return "/tokenize"
    return None


# Local tokenization (PROXY_TOKENIZER=<dir with tokenizer.json>): the HF fast
# tokenizer, split into chunks encoded in parallel. A chunk boundary is placed
# only on a space between two ASCII letters: the pre-tokenizer always starts a
# new piece at such a space (" word"), so the chunks' tokens concatenate to
# exactly the whole-text tokenization. 557k tokens take ~0.2 s instead of
# ~2.4 s through /tokenize.
_SAFE_SPLIT = re.compile(r"(?<=[A-Za-z]) (?=[A-Za-z])")
_LOCAL_TOKENIZER = None
# Process pool for local rendering. Threads were not enough: building the
# Python int list of ~10^6 ids holds the GIL, so with 4 long prompts in flight
# each render took ~0.3 s instead of ~0.1 s and the event loop was starved
# (the 4th request was not even accepted until the others finished). Workers
# return the ids already JSON-encoded; the main process embeds the bytes with
# orjson.Fragment and never materializes the ids.
_RENDER_POOL = None


def _render_worker_init(path: str) -> None:
    global _LOCAL_TOKENIZER
    from tokenizers import Tokenizer

    _LOCAL_TOKENIZER = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    if int(os.environ.get("PROXY_RENDER_CACHE_MB", "0")) > 0:
        global _RENDER_CACHE
        _RENDER_CACHE = {}


# Optional per-worker cache of chunk -> ids (PROXY_RENDER_CACHE_MB of chunk
# text per worker, 0 = off). Chunk boundaries depend only on the text before
# them, so prompts sharing a long prefix (multi-turn, shared documents) split
# that prefix into the same chunks and only the tail is encoded again.
_RENDER_CACHE: "dict[str, bytes] | None" = None
_RENDER_CACHE_CHARS = 0


def _render_ids_json(text: str) -> bytes:
    if _RENDER_CACHE is None:
        return orjson.dumps(_local_token_ids(text))
    global _RENDER_CACHE_CHARS
    pieces = _split_for_render(text)
    parts: list = [_RENDER_CACHE.get(p) for p in pieces]
    missing = {i for i, part in enumerate(parts) if part is None}
    for i, piece in enumerate(pieces):
        if i not in missing:  # refresh recency of hits before any eviction
            _RENDER_CACHE[piece] = _RENDER_CACHE.pop(piece)
    if missing:
        encs = _LOCAL_TOKENIZER.encode_batch(
            [pieces[i] for i in missing], add_special_tokens=False
        )
        limit = int(os.environ.get("PROXY_RENDER_CACHE_MB", "0")) << 20
        for i, enc in zip(missing, encs):
            parts[i] = orjson.dumps(enc.ids)[1:-1]
            if pieces[i] in _RENDER_CACHE or len(pieces[i]) * 2 > limit:
                continue
            while _RENDER_CACHE and _RENDER_CACHE_CHARS + len(pieces[i]) > limit:
                evicted = next(iter(_RENDER_CACHE))  # oldest insertion
                _RENDER_CACHE_CHARS -= len(evicted)
                del _RENDER_CACHE[evicted]
            _RENDER_CACHE[pieces[i]] = parts[i]
            _RENDER_CACHE_CHARS += len(pieces[i])
    return b"[" + b",".join(part for part in parts if part) + b"]"


def _load_local_tokenizer():
    global _LOCAL_TOKENIZER
    path = os.environ.get("PROXY_TOKENIZER")
    if not path or os.environ.get("PROXY_RENDER", "1") == "0":
        return
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    # Chunks are encoded without special tokens; that is only the same as
    # the server's encoding when the post-processor adds none.
    probe = "The capital of France is"
    if tok.encode(probe).ids != tok.encode(probe, add_special_tokens=False).ids:
        logger.warning("PROXY_TOKENIZER adds special tokens; using /tokenize")
        return
    _LOCAL_TOKENIZER = tok
    logger.info("Proxy tokenizes prompts locally from %s", path)
    procs = int(os.environ.get("PROXY_TOKENIZER_PROCS", "8"))
    if procs > 0:
        procs = max(1, procs // _WORKERS)
    if orjson is not None and procs > 0:
        import concurrent.futures
        import multiprocessing

        global _RENDER_POOL
        _RENDER_POOL = concurrent.futures.ProcessPoolExecutor(
            max_workers=procs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_render_worker_init,
            initargs=(path,),
        )
        # Start every worker now, not on the first long request.
        for f in [_RENDER_POOL.submit(_render_ids_json, probe) for _ in range(procs * 2)]:
            f.result()
        print(f"PROXY render pool ready: {procs} processes", flush=True)


def _local_token_ids(text: str) -> list[int]:
    ids: list[int] = []
    for enc in _LOCAL_TOKENIZER.encode_batch(
        _split_for_render(text), add_special_tokens=False
    ):
        ids.extend(enc.ids)
    return ids


def _split_for_render(text: str, chunk_chars: int = 65536) -> list[str]:
    cuts, pos = [0], 0
    while pos + chunk_chars < len(text):
        m = _SAFE_SPLIT.search(text, pos + chunk_chars)
        if m is None:
            break
        cuts.append(m.start())
        pos = m.start()
    cuts.append(len(text))
    return [text[a:b] for a, b in zip(cuts, cuts[1:])]


def _token_ids_from_completion_render(rendered: Any) -> list[int] | list[list[int]]:
    if isinstance(rendered, dict) and "tokens" in rendered:
        # /tokenize response: {"count": n, "tokens": [...]}
        rendered = [{"token_ids": rendered["tokens"]}]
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    global _ROUTER_LINK
    if _WORKER_SOCKET is not None:
        _ROUTER_LINK = _RouterLink(*await asyncio.open_connection(sock=_WORKER_SOCKET))
    _load_local_tokenizer()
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
    # PROXY_BACKEND_KEEPALIVE=0 opens a connection per request. A vLLM server's
    # API server processes share one listening socket, and pooled connections
    # pin requests to whichever processes accepted them first (s200i: 3 of 8
    # API servers on a P host took nearly all the load, their event loops
    # queueing ~6 s per request); a fresh connection goes to an idle one.
    limits = httpx.Limits(
        max_connections=None,
        max_keepalive_connections=(
            None if os.environ.get("PROXY_BACKEND_KEEPALIVE", "1") != "0" else 0
        ),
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
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Initialized {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )
    # The routers' tables (~850K prefix blocks) live as long as the proxy. Every
    # full collection walked them, about once in 7 s, and stopped all streams for
    # 0.2 s; frozen objects are not walked.
    gc.freeze()

    yield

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
        service_type: Either 'prefill' or 'decode'

    Returns:
        The next client to use
    """
    if service_type == "prefill":
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    elif service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_prefill(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    # Must overwrite these for prefill workers.
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if _REUSE_PROMPT_IDS and "messages" in req_data:
        # Have P return the ids it rendered, so the decode hop reuses them
        # (kv_transfer_params["prompt_token_ids"]) instead of templating and
        # tokenizing the conversation again on the TTFT path.
        req_data["return_token_ids"] = True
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

    return await _post_with_retries(
        client_info, endpoint, req_data, headers, request_id, phase="PREFILL"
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

    for attempt in range(_MAX_ATTEMPTS):
        yielded_any = False
        try:
            async with client_info["client"].stream(
                "POST", endpoint, **_json_body(req_data, headers)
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


# Send alignment (PROXY_ALIGN_MS, 0 = off). Under EP the prefill DP ranks step
# in lockstep, so requests that arrive together must reach the engines within
# the same wave-start window (VLLM_DP_WAVE_START_DELAY_MS) or the late one
# waits a whole step. Rendering times differ by tens of ms between concurrent
# long prompts; requests arriving within PROXY_ALIGN_MS of the first one of a
# group are therefore sent to prefill together, once all of them are rendered.
_ALIGN_S = _env_float("PROXY_ALIGN_MS", 0.0) / 1000.0


class _AlignGroup:
    def __init__(self):
        self.pending = 0
        self.open = True
        self.released = asyncio.Event()

    def close(self) -> None:
        self.open = False
        self._maybe_release()

    def leave(self) -> None:
        self.pending -= 1
        self._maybe_release()

    def _maybe_release(self) -> None:
        if not self.open and self.pending == 0:
            self.released.set()


_ALIGN_GROUP: _AlignGroup | None = None


def _align_join() -> _AlignGroup:
    global _ALIGN_GROUP
    group = _ALIGN_GROUP
    if group is None or not group.open:
        group = _ALIGN_GROUP = _AlignGroup()
        asyncio.get_running_loop().call_later(_ALIGN_S, group.close)
    group.pending += 1
    return group



# PROXY_SESSION_AFFINITY_DP=<dp size> (default 0 = off): a request without an
# X-data-parallel-rank header is pinned to rank hash(conversation head) % dp on
# both hops. Prefix caches are per DP rank, and a multi-turn conversation only
# appends to its messages, so every turn of one conversation lands on the rank
# that already holds its prefix (agentic replay: P hit rate 26% -> see notes).
# PROXY_REUSE_PROMPT_IDS=1 (default): for chat requests, the decode hop reuses
# the prompt token ids the prefill hop rendered (vLLM decode-side token reuse
# via kv_transfer_params["prompt_token_ids"]) instead of re-rendering; one
# ~130k-token conversation costs ~0.35 s to template and tokenize per hop.
_REUSE_PROMPT_IDS = os.environ.get("PROXY_REUSE_PROMPT_IDS", "1") != "0"


class _HitDiag:
    """PROXY_HIT_DIAG=1: per-request prefix-hit accounting from P's prompt ids.

    Prompts are cut into 128-token blocks with chained hashes. For each request
    it logs how many leading tokens were seen before in the same conversation,
    on the same P rank (an LRU sized like that rank's KV cache) and anywhere
    (unbounded, i.e. a single shared cache), next to what P reports cached.
    """

    BLOCK = 128

    def __init__(self, rank_blocks: int, global_blocks: int = 8_000_000):
        self.rank_blocks = rank_blocks
        self.global_blocks = global_blocks
        self.sessions: "collections.OrderedDict[int, list[bytes]]" = collections.OrderedDict()
        self.ranks: dict[int, "collections.OrderedDict[bytes, None]"] = {}
        self.seen: "collections.OrderedDict[bytes, None]" = collections.OrderedDict()

    def _hashes(self, ids: list[int]) -> list[bytes]:
        import array

        raw = array.array("i", ids).tobytes()
        step, prev, out = self.BLOCK * 4, b"", []
        for i in range(0, len(raw) - step + 1, step):
            prev = hashlib.blake2b(prev + raw[i : i + step], digest_size=8).digest()
            out.append(prev)
        return out

    @staticmethod
    def _lcp(hashes: list[bytes], contains) -> int:
        n = 0
        for h in hashes:
            if not contains(h):
                break
            n += 1
        return n

    def observe(self, key: int | None, rank: int, ids: list[int]) -> tuple[int, int, int]:
        hs = self._hashes(ids)
        prev = set(self.sessions.get(key, ())) if key is not None else set()
        cache = self.ranks.setdefault(rank, collections.OrderedDict())
        sess = self._lcp(hs, prev.__contains__)
        rank_hit = self._lcp(hs, cache.__contains__)
        glob = self._lcp(hs, self.seen.__contains__)
        for h in hs:
            cache[h] = None
            cache.move_to_end(h)
            self.seen[h] = None
            self.seen.move_to_end(h)
        while len(cache) > self.rank_blocks:
            cache.popitem(last=False)
        while len(self.seen) > self.global_blocks:
            self.seen.popitem(last=False)
        if key is not None:
            self.sessions[key] = hs
            self.sessions.move_to_end(key)
            while len(self.sessions) > 8192:
                self.sessions.popitem(last=False)
        b = self.BLOCK
        return sess * b, rank_hit * b, glob * b


_HIT_DIAG = (
    _HitDiag(int(os.environ.get("PROXY_HIT_DIAG_RANK_TOKENS", "8874043")) // _HitDiag.BLOCK)
    if os.environ.get("PROXY_HIT_DIAG", "0") == "1"
    else None
)

_SESSION_AFFINITY_DP = int(os.environ.get("PROXY_SESSION_AFFINITY_DP", "0"))
_PREFILL_INSTANCES = int(os.environ.get("PROXY_PREFILL_INSTANCES", "1"))
# PROXY_P_RANKS="<first> <count>" (default: all): the P ranks, counted over all P hosts, this proxy
# routes to. Two proxies, one per D, then share 3 P hosts at 12 ranks each.
_P_FIRST, _P_RANKS = (
    int(n)
    for n in os.environ.get(
        "PROXY_P_RANKS", f"0 {max(_SESSION_AFFINITY_DP, 1) * _PREFILL_INSTANCES}"
    ).split()
)
_D_LATE = os.environ.get("PROXY_D_LATE", "0") == "1"  # see _ContextDecodeRouter
_DECODE_INSTANCES = int(os.environ.get("PROXY_DECODE_INSTANCES", "1"))
_DECODE_DP = int(os.environ.get("PROXY_DECODE_DP", str(_SESSION_AFFINITY_DP)))
_SHORT_LOCAL_TOKENS = int(os.environ.get("PD_SHORT_PROMPT_LOCAL_TOKENS", "0"))


def _dumps(obj: Any) -> bytes:
    if orjson is not None:
        return orjson.dumps(obj)
    return json.dumps(obj, separators=(",", ":")).encode()


def _loads(body: bytes) -> Any:
    return orjson.loads(body) if orjson is not None else json.loads(body)


_PROMPT_IDS_KEY = re.compile(rb'"prompt_token_ids"\s*:\s*\[')


def _prefill_answer(body: bytes) -> dict:
    """P's JSON answer, its prompt_token_ids kept as raw JSON (orjson.Fragment):
    the proxy only forwards the ~10^5 ids to D, and turning them into Python
    ints costs 4 (orjson) to 9 ms (stdlib) per request on the event loop."""
    m = _PROMPT_IDS_KEY.search(body) if orjson is not None and _HIT_DIAG is None else None
    if m is None:
        return _loads(body)
    end = body.index(b"]", m.end()) + 1
    answer = orjson.loads(body[: m.end() - 1] + b"null" + body[end:])
    answer["prompt_token_ids"] = orjson.Fragment(body[m.end() - 1 : end])
    return answer


def _session_key(req_data: dict) -> int | None:
    """Stable key of the conversation `req_data` belongs to, or None."""
    if _SESSION_AFFINITY_DP <= 1:
        return None
    messages = req_data.get("messages")
    if isinstance(messages, list) and messages:
        # The system prompt is usually shared by every conversation and can be
        # long, so key on the head of the system prompt AND of the first user
        # message (where per-conversation markers such as aiperf's cache-bust
        # RID sit); a later turn only appends messages, keeping both heads.
        system = next((m for m in messages if m.get("role") == "system"), None)
        user = next((m for m in messages if m.get("role") == "user"), None)
        head = b"".join(
            _dumps(m.get("content", ""))[:4096] if isinstance(m, dict) else b""
            for m in (system, user)
        )
    else:
        prompt = req_data.get("prompt")
        if isinstance(prompt, str):
            head = prompt[:8192].encode()
        elif isinstance(prompt, list) and prompt:
            head = _dumps(prompt[:2048])
        else:
            return None
    digest = hashlib.blake2b(head, digest_size=8).digest()
    return int.from_bytes(digest, "little")


class _SessionRouter:
    """Pins conversations to prefill DP ranks, keeping prefix-cache affinity
    without letting a few long conversations pile up on one rank.

    Each rank carries its outstanding prefill work in estimated tokens (request
    bytes / 4). A first-seen conversation computes its whole prompt, so it goes
    to the least-loaded rank. A known conversation only computes what it
    appended since its last turn and stays on its rank, unless waiting there
    (queued work + its new tokens) costs more than `migrate_factor` times
    recomputing its whole prompt on the least-loaded rank; then it moves and
    remembers the new rank (a low factor migrates often, and each migration's
    full recompute loads its target). PROXY_AFFINITY_MIGRATE_FACTOR (default 3,
    0 = never migrate); PROXY_AFFINITY_BALANCE=0 keeps plain hash % dp.
    """

    def __init__(
        self,
        dp: int,
        balance: bool,
        migrate_factor: float = 3.0,
        capacity: int = 200_000,
    ):
        self.dp = dp
        self.balance = balance
        self.migrate_factor = migrate_factor
        self.capacity = capacity
        self.work = [0] * dp
        self.homes: "collections.OrderedDict[int, tuple[int, int]]" = (
            collections.OrderedDict()
        )
        self.migrations = 0

    def assign(self, key: int, prompt_tokens: int) -> tuple[int, int]:
        """(rank, work charged to it) for one request of conversation `key`."""
        if not self.balance:
            return key % self.dp, 0
        least = min(range(self.dp), key=lambda r: (self.work[r], (key + r) % self.dp))
        home = self.homes.get(key)
        if home is None:
            rank, work = least, prompt_tokens
        else:
            rank, last_tokens = home
            work = max(prompt_tokens - last_tokens, 512)
            if self.migrate_factor > 0 and self.work[rank] + work > (
                self.migrate_factor * (self.work[least] + prompt_tokens)
            ):
                rank, work = least, prompt_tokens
                self.migrations += 1
        self.homes[key] = (rank, prompt_tokens)
        self.homes.move_to_end(key)
        while len(self.homes) > self.capacity:
            self.homes.popitem(last=False)
        self.work[rank] += work
        return rank, work

    def release(self, rank: int, work: int) -> None:
        self.work[rank] = max(0, self.work[rank] - work)


class _PrefixRouter:
    """Routes each request to the prefill DP rank that already caches the
    longest prefix of it (default when PROXY_SESSION_AFFINITY_DP > 1;
    PROXY_PREFIX_ROUTING=0 falls back to _SessionRouter).

    The request's messages (and tools) are flattened to text and cut into
    fixed-size character blocks with chained hashes; each rank keeps an LRU of
    the blocks sent to it, sized like its KV cache. A request goes to the rank
    holding its longest cached prefix, so a conversation follows its cache and
    so does a subagent whose context starts with its parent's; it moves to the
    cheapest rank (queued work + tokens to compute) only when that rank has
    no queued work and staying costs more than PROXY_PREFIX_MIGRATE_FACTOR
    times recomputing there (default 0 = never: on AgentX c512 the recompute a
    move causes cost more than the imbalance it fixed). Queued work is charged at routing time and released when the
    prefill returns.
    """

    BLOCK_CHARS = 2048
    CHARS_PER_TOKEN = 3.5

    def __init__(self, dp: int, rank_tokens: int, migrate_factor: float):
        self.dp = dp
        self.capacity = int(rank_tokens * self.CHARS_PER_TOKEN / self.BLOCK_CHARS)
        self.migrate_factor = migrate_factor
        self.work = [0] * dp
        self.caches = [collections.OrderedDict() for _ in range(dp)]
        self.migrations = 0  # requests not sent to their longest-match rank

    @staticmethod
    def _text(req_data: dict) -> str | None:
        messages = req_data.get("messages")
        if isinstance(messages, list) and messages:
            parts = []
            if req_data.get("tools"):
                parts.append(_dumps(req_data["tools"]).decode())
            for m in messages:
                if not isinstance(m, dict):
                    continue
                c = m.get("content", "")
                parts.append(f"\x00{m.get('role')}\x00")
                parts.append(c if isinstance(c, str) else _dumps(c).decode())
                if m.get("tool_calls"):
                    parts.append(_dumps(m["tool_calls"]).decode())
            return "".join(parts)
        prompt = req_data.get("prompt")
        return prompt if isinstance(prompt, str) else None

    def assign(self, hashes: list[bytes], n_bytes: int) -> tuple[int, int]:
        step = self.BLOCK_CHARS
        total = n_bytes / self.CHARS_PER_TOKEN
        matches, costs = [], []
        for r in range(self.dp):
            cache, n = self.caches[r], 0
            for h in hashes:
                if h not in cache:
                    break
                n += 1
            matches.append(n)
            costs.append(self.work[r] + total - n * step / self.CHARS_PER_TOKEN)
        # Stay with the longest cached prefix (least loaded among ties). A move
        # recomputes the prefix, so it pays only on capacity that would idle:
        # move to a rank with no queued work, and only when staying costs more
        # than `migrate_factor` x recomputing there. Moving to a busy rank
        # cascades (bc-p19l: hit 93% -> 0.6%).
        home = max(range(self.dp), key=lambda r: (matches[r], -costs[r]))
        cheapest = min(range(self.dp), key=lambda r: (costs[r], -matches[r]))
        best = home
        if (
            matches[home] > 0
            and self.migrate_factor > 0
            and self.work[cheapest] == 0
            and costs[home] > self.migrate_factor * costs[cheapest]
        ):
            best = cheapest
            self.migrations += 1
        elif matches[home] == 0:
            best = cheapest
        best_match = matches[best]
        cache = self.caches[best]
        for h in hashes:
            cache[h] = None
            cache.move_to_end(h)
        while len(cache) > self.capacity:
            cache.popitem(last=False)
        work = int(max(total - best_match * step / self.CHARS_PER_TOKEN, 512))
        self.work[best] += work
        return best, work

    def release(self, rank: int, work: int) -> None:
        self.work[rank] = max(0, self.work[rank] - work)


_PREFIX_ROUTER = (
    _PrefixRouter(
        _P_RANKS,
        int(os.environ.get("PROXY_PREFIX_RANK_TOKENS", "8874043")),
        float(os.environ.get("PROXY_PREFIX_MIGRATE_FACTOR", "0")),
    )
    if _SESSION_AFFINITY_DP > 1 and os.environ.get("PROXY_PREFIX_ROUTING", "1") == "1"
    else None
)

class _DecodeRouter:
    """Picks the DECODE DP rank (PROXY_DECODE_ROUTING=1; default off = the
    decode hop reuses the prefill rank header).

    D keeps a prefix cache and pulls only the uncached part of the KV, so a
    request prefers the D rank holding its longest prefix (same block hashes
    as _PrefixRouter). D's ranks step in lockstep, so the busiest rank sets
    the step time for all of them; a request leaves its prefix rank for the
    rank with the fewest in-flight decode streams when its prefix rank has
    more than PROXY_DECODE_SLACK (default 2) streams above that minimum.
    """

    def __init__(self, dp: int, rank_tokens: int, slack: int):
        self.dp = dp
        self.slack = slack
        self.capacity = int(
            rank_tokens * _PrefixRouter.CHARS_PER_TOKEN / _PrefixRouter.BLOCK_CHARS
        )
        self.active = [0] * dp
        self.caches = [collections.OrderedDict() for _ in range(dp)]
        self.moves = 0  # requests sent away from their longest-prefix rank

    @staticmethod
    def blocks(req_data: dict) -> tuple[list[bytes], int] | None:
        """Chained block hashes of the prompt text and its byte length."""
        text = _PrefixRouter._text(req_data)
        if text is None:
            return None
        raw = text.encode("utf-8", "surrogatepass")
        step, prev, out = _PrefixRouter.BLOCK_CHARS, b"", []
        for i in range(0, len(raw) - step + 1, step):
            prev = hashlib.blake2b(prev + raw[i : i + step], digest_size=8).digest()
            out.append(prev)
        return out, len(raw)

    def assign(self, hashes: list[bytes]) -> tuple[int, int, bool]:
        matches = []
        for r in range(self.dp):
            cache, n = self.caches[r], 0
            for h in hashes:
                if h not in cache:
                    break
                n += 1
            matches.append(n)
        least = min(range(self.dp), key=lambda r: (self.active[r], -matches[r]))
        home = max(range(self.dp), key=lambda r: (matches[r], -self.active[r]))
        moved = False
        if matches[home] == 0:
            best = least
        elif self.active[home] - self.active[least] > self.slack:
            best, moved = least, True
            self.moves += 1
        else:
            best = home
        cache = self.caches[best]
        for h in hashes:
            cache[h] = None
            cache.move_to_end(h)
        while len(cache) > self.capacity:
            cache.popitem(last=False)
        self.active[best] += 1
        return best, matches[best], moved

    def release(self, rank: int) -> None:
        self.active[rank] = max(0, self.active[rank] - 1)


_DECODE_ROUTER = (
    _DecodeRouter(
        _DECODE_DP * _DECODE_INSTANCES,
        int(os.environ.get("PROXY_DECODE_RANK_TOKENS", "8874043")),
        int(os.environ.get("PROXY_DECODE_SLACK", "2")),
    )
    if _SESSION_AFFINITY_DP > 1 and os.environ.get("PROXY_DECODE_ROUTING", "0") == "1"
    else None
)

class _ContextDecodeRouter:
    """Reserves a DECODE DP rank before the prefill hop
    (PROXY_DECODE_ROUTING=context).

    D's ranks step in lockstep and a rank's step grows with the summed
    context of its requests, so a request goes to the rank with the least
    summed context. It holds one of that rank's PROXY_DECODE_SLOTS slots and
    its context tokens against PROXY_DECODE_RANK_TOKENS from before the
    prefill hop until its decode stream ends. A request that no rank can take
    waits here; sent to P, its finished KV would stay pinned in P's HBM until
    D pulled it (up to TPU_P2P_WAIT_PULL_TIMEOUT).

    PROXY_P_RANK_WINDOW=N (default 0 = off) makes this the one admission gate
    for both hops: the request's P rank is chosen first, and it is admitted
    only when that P rank has fewer than N requests between admission and P's
    answer and a D rank fits; among waiters, the one whose P rank has the
    fewest in flight goes first. Otherwise requests queued on P hold D slots
    for their whole P queue time (AgentX c800 bc-p26a: 227 of 312), the gate
    saturates with the backlog of the busiest P ranks, and a P rank that
    drains waits for its next request behind theirs (P idle 7.0% of
    rank-steps, 44% of it with that request waiting here).

    PROXY_D_LATE=1 (window mode) takes the D slot only once P has answered:
    a slot held through P's queue and prefill decodes nothing (s200c: up to
    12 requests per P rank, 192 of D's 256 slots). The P-rank slot is then
    held until D takes the request, which bounds the finished KV pinned in
    P's HBM by the window.

    PROXY_DECODE_PRELOAD=N lets a rank hold N requests beyond its slots, whose
    KV it pulls while they wait for one (D caps its rows with
    --max-num-active-seqs). The ranks with the fewest such requests go first.

    PROXY_DECODE_AFFINITY=1 also sends a request to the D rank holding its
    longest cached prefix (block hashes as _DecodeRouter, an LRU of
    PROXY_DECODE_CACHE_TOKENS per rank), as long as that does not raise the
    largest summed context: D pulls only the uncached KV, and each pulled
    token stalls every rank in lockstep (s200d: 19% of D's time, with 3.7% of
    the KV skipped while P hit 96%).
    """

    def __init__(
        self, dp: int, slots: int, rank_tokens: int, p_ranks: int = 0, p_window: int = 0,
        cache_tokens: int = 0, preload: int = 0,
    ):
        if dp < 1 or slots < 1:
            raise ValueError("context routing needs PROXY_DECODE_DP and PROXY_DECODE_SLOTS >= 1")
        self.dp = dp
        self.slots = slots
        self.preload = preload
        self.rank_tokens = rank_tokens
        self.active = [0] * dp
        self.context = [0] * dp
        self.waiting = 0
        self._cond = asyncio.Condition()
        self.p_window = p_window
        self.p_inflight = [0] * p_ranks
        # Window mode waiters: [arrival seq, tokens, D ranks, P rank or None, future, prefix hashes].
        self._waiters: list[list] = []
        self._seq = 0
        self.caches = (
            [collections.OrderedDict() for _ in range(dp)] if cache_tokens > 0 else None
        )
        self.cache_blocks = int(
            cache_tokens * _PrefixRouter.CHARS_PER_TOKEN / _PrefixRouter.BLOCK_CHARS
        )
        self.matched = self.hashed = 0  # prefix blocks found on the chosen rank / sent

    def _pick(self, ranks, tokens: int, hashes: list[bytes] | None) -> int:
        """Charges the request to a rank that fits: the least summed context,
        or with affinity the longest cached prefix among the ranks that keep
        the largest summed context no higher than that choice would."""
        fits = [r for r in ranks if self._fits(r, tokens)]
        # How many requests would wait on each rank for a slot, this one included.
        ahead = {r: max(self.active[r] + 1 - self.slots, 0) for r in fits}
        fits = [r for r in fits if ahead[r] == min(ahead.values())]
        best = min(fits, key=lambda r: (self.context[r], self.active[r], r))
        if self.caches is not None and hashes:
            ceiling = max(max(self.context), self.context[best] + tokens)

            def match(r: int) -> int:
                n = 0
                for h in hashes:
                    if h not in self.caches[r]:
                        break
                    n += 1
                return n

            m = {r: match(r) for r in fits if self.context[r] + tokens <= ceiling}
            home = max(m, key=lambda r: (m[r], -self.context[r]))
            if m[home] > m.get(best, 0):
                best = home
            self.matched += m.get(best, 0)
            self.hashed += len(hashes)
            cache = self.caches[best]
            for h in hashes:
                cache[h] = None
                cache.move_to_end(h)
            while len(cache) > self.cache_blocks:
                cache.popitem(last=False)
        self.active[best] += 1
        self.context[best] += tokens
        return best

    def _fits(self, rank: int, tokens: int) -> bool:
        # An empty rank takes any request, so one over the token cap still runs.
        return self.active[rank] < self.slots + self.preload and (
            self.active[rank] == 0 or self.context[rank] + tokens <= self.rank_tokens
        )

    async def reserve(
        self, tokens: int, rank: int | None = None, hashes: list[bytes] | None = None
    ) -> int:
        """Waits for a rank (`rank` pins one) and charges the request to it."""
        ranks = range(self.dp) if rank is None else [rank]
        async with self._cond:
            self.waiting += 1
            try:
                while not any(self._fits(r, tokens) for r in ranks):
                    await self._cond.wait()
            finally:
                self.waiting -= 1
            return self._pick(ranks, tokens, hashes)

    def _admit(self) -> None:
        """Window mode: admits waiters, fewest-in-flight P rank first, while
        their P rank has room and a D rank fits (a P-only waiter, D ranks None,
        needs no D rank)."""
        while True:
            best = None
            for w in self._waiters:
                seq, tokens, ranks, p_rank, fut, _ = w
                if fut.done() or (p_rank is not None and self.p_inflight[p_rank] >= self.p_window):
                    continue
                key = (self.p_inflight[p_rank] if p_rank is not None else 0, seq)
                if (best is None or key < best[0]) and (ranks is None or any(self._fits(r, tokens) for r in ranks)):
                    best = (key, w)
            if best is None:
                break
            seq, tokens, ranks, p_rank, fut, hashes = w = best[1]
            self._waiters.remove(w)
            d = -1 if ranks is None else self._pick(ranks, tokens, hashes)
            if p_rank is not None:
                self.p_inflight[p_rank] += 1
            fut.set_result(d)
        self._waiters = [w for w in self._waiters if not w[4].done()]
        self.waiting = len(self._waiters)

    async def admit(
        self, tokens: int, p_rank: int | None, rank: int | None = None, d: bool = True,
        hashes: list[bytes] | None = None,
    ) -> int:
        """Window mode reserve: waits for a slot of P rank `p_rank` and, with
        `d`, a D rank (`rank` pins one); release them with release_p() and
        release(). Without `d` it returns -1."""
        fut = asyncio.get_running_loop().create_future()
        self._seq += 1
        ranks = None if not d else range(self.dp) if rank is None else [rank]
        self._waiters.append([self._seq, tokens, ranks, p_rank, fut, hashes])
        self._admit()
        try:
            return await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():  # admitted, then cancelled
                if d:
                    await self.release(fut.result(), tokens)
                if p_rank is not None:
                    self.release_p(p_rank)
            self._waiters = [w for w in self._waiters if w[4] is not fut]
            self.waiting = len(self._waiters)
            raise

    def release_p(self, p_rank: int) -> None:
        """P answered (or the request failed before it): frees its P-rank slot."""
        self.p_inflight[p_rank] -= 1
        self._admit()

    async def release(self, rank: int, tokens: int) -> None:
        async with self._cond:
            self.active[rank] -= 1
            self.context[rank] -= tokens
            self._cond.notify_all()
        if self.p_window > 0:
            self._admit()

    def state(self) -> dict:
        keys = ("active", "context", "waiting", "matched", "hashed")
        return {k: getattr(self, k) for k in keys}


def _context_tokens(req_data: dict) -> int:
    """Prompt length in tokens: exact for token ids, estimated from text."""
    prompt = req_data.get("prompt")
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return len(prompt)
    text = _PrefixRouter._text(req_data)
    return int(len(text) / _PrefixRouter.CHARS_PER_TOKEN) if text else 0


_CONTEXT_ROUTER = (
    _ContextDecodeRouter(
        _DECODE_DP * _DECODE_INSTANCES,
        _env_int("PROXY_DECODE_SLOTS", 47),
        _env_int("PROXY_DECODE_RANK_TOKENS", 8874043),
        p_ranks=_P_RANKS,
        p_window=_env_int("PROXY_P_RANK_WINDOW", 0),
        cache_tokens=(
            _env_int("PROXY_DECODE_CACHE_TOKENS", 0)
            if os.environ.get("PROXY_DECODE_AFFINITY", "0") == "1"
            else 0
        ),
        preload=_env_int("PROXY_DECODE_PRELOAD", 0),
    )
    if os.environ.get("PROXY_DECODE_ROUTING") == "context"
    else None
)
# PROXY_DECODE_MAX_TOKENS (0 = off) caps the decode hop's output, so a probe can
# saturate P without D limiting it. PROXY_DECODE_CACHE_SALT=1 salts the decode
# hop's prefix cache per request, so D misses and pulls the whole prompt's KV.
_DECODE_MAX_TOKENS = _env_int("PROXY_DECODE_MAX_TOKENS", 0)
_DECODE_CACHE_SALT = os.environ.get("PROXY_DECODE_CACHE_SALT", "0") == "1"


def _decode_hop_overrides(req_data: dict, request_id: str) -> None:
    if _DECODE_MAX_TOKENS > 0:
        keys = [k for k in ("max_tokens", "max_completion_tokens") if req_data.get(k)]
        for key in keys or ["max_tokens"]:
            req_data[key] = min(req_data.get(key) or _DECODE_MAX_TOKENS, _DECODE_MAX_TOKENS)
        if req_data.get("min_tokens"):
            req_data["min_tokens"] = min(req_data["min_tokens"], _DECODE_MAX_TOKENS)
    if _DECODE_CACHE_SALT:
        req_data["cache_salt"] = request_id


_SESSION_ROUTER = (
    _SessionRouter(
        _SESSION_AFFINITY_DP,
        balance=os.environ.get("PROXY_AFFINITY_BALANCE", "1") != "0",
        migrate_factor=float(os.environ.get("PROXY_AFFINITY_MIGRATE_FACTOR", "3")),
    )
    if _SESSION_AFFINITY_DP > 1
    else None
)


# PROXY_WORKERS=N (default 1) serves HTTP from N processes. One event loop relays
# ~5,000 chunks/s; near that it is always busy and every hop queues in it (s296a:
# 1,408 users, 95% of a core, 1 s of TTFT). The routers must see every request, so
# they stay in the parent and the workers call them over a socket pair.
_WORKERS = _env_int("PROXY_WORKERS", 1)
_ROUTERS = {
    "prefix": _PREFIX_ROUTER,
    "session": _SESSION_ROUTER,
    "decode": _DECODE_ROUTER,
    "context": _CONTEXT_ROUTER,
    "hit": _HIT_DIAG,
}


async def _run_router(router: str, method: str, args: tuple, kwargs: dict) -> Any:
    result = getattr(_ROUTERS[router], method)(*args, **kwargs)
    return await result if asyncio.iscoroutine(result) else result


async def _read_message(reader: asyncio.StreamReader) -> Any:
    size = int.from_bytes(await reader.readexactly(4), "little")
    return pickle.loads(await reader.readexactly(size))


def _write_message(writer: asyncio.StreamWriter, message: Any) -> None:
    data = pickle.dumps(message)
    writer.write(len(data).to_bytes(4, "little") + data)


class _RouterLink:
    """A worker's connection to the routers in the parent process."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._writer = writer
        self._calls: dict[int, asyncio.Future] = {}
        self._ids = itertools.count()
        self._task = asyncio.create_task(self._receive(reader))

    async def _receive(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                call_id, result, error = await _read_message(reader)
                call = self._calls.pop(call_id, None)
                if call is None or call.done():
                    continue
                if error is None:
                    call.set_result(result)
                else:
                    call.set_exception(RuntimeError(error))
        except (asyncio.IncompleteReadError, ConnectionError):
            os._exit(1)  # the parent and its routers are gone

    def call(self, *request: Any) -> asyncio.Future:
        call_id = next(self._ids)
        self._calls[call_id] = future = asyncio.get_running_loop().create_future()
        _write_message(self._writer, (call_id, *request))
        return future


_ROUTER_LINK: _RouterLink | None = None
_WORKER_SOCKET: socket.socket | None = None


def _route(router: str, method: str, *args: Any, **kwargs: Any) -> asyncio.Future:
    """Calls a router's method, here or in the parent. The call is made even if
    the caller does not await it, or is cancelled while it does: a stream that
    its client dropped still releases its slot."""
    if _ROUTER_LINK is not None:
        return _ROUTER_LINK.call(router, method, args, kwargs)
    return asyncio.ensure_future(_run_router(router, method, args, kwargs))


async def _serve_routers(sockets: list[socket.socket]) -> None:
    """The parent of the workers: runs their router calls until one of them exits."""

    async def serve(sock: socket.socket) -> None:
        reader, writer = await asyncio.open_connection(sock=sock)
        running = set()

        async def answer(call_id: int, *request: Any) -> None:
            try:
                reply = (call_id, await _run_router(*request), None)
            except Exception as e:
                reply = (call_id, None, repr(e))
            _write_message(writer, reply)

        while True:
            task = asyncio.create_task(answer(*await _read_message(reader)))
            running.add(task)
            task.add_done_callback(running.discard)

    gc.freeze()
    await asyncio.gather(*(serve(sock) for sock in sockets))


async def _handle_completions(api: str, request: Request):
    align = _align_join() if _ALIGN_S > 0 else None
    # (rank, tokens) reserved on D; the decode stream releases it once it owns it.
    d_reserved: tuple[int, int] | None = None
    # PROXY_P_RANK_WINDOW: the P rank whose slot this request holds until P answers.
    p_slot: int | None = None
    # A P-router charge not yet released (released when P answers).
    unreleased_route: tuple[int, int] | None = None
    try:
        t_request_recv_perf = time.perf_counter()
        req_data = _loads(await request.body())
        request_id = str(uuid.uuid4())
        if _SHORT_LOCAL_TOKENS > 0:
            _txt = _PrefixRouter._text(req_data)
            _est = len(_txt) / _PrefixRouter.CHARS_PER_TOKEN if _txt is not None else None
            if _est is not None and _est < _SHORT_LOCAL_TOKENS:
                if align is not None:
                    align.leave()
                    align = None
                _fw = {}
                if (_r := request.headers.get("X-data-parallel-rank")) is not None:
                    _fw["X-data-parallel-rank"] = _r
                print(f"PERF PROXY short_local req_id={request_id} est_tokens={_est:.0f}", flush=True)
                return StreamingResponse(
                    stream_from_decode(get_next_client(request.app, "decode"), api, req_data, request_id, _fw),
                    media_type="text/event-stream" if req_data.get("stream") else "application/json",
                )
        async def reserve_decode(p_rank: int | None, late_d: bool = False) -> None:
            nonlocal d_reserved, p_slot
            # X-decode-rank pins the D rank (checks that must reach given ranks).
            pin = request.headers.get("X-decode-rank")
            pin = None if pin is None else int(pin)
            tokens = _context_tokens(req_data)
            hashes = (blocks[0] if blocks else None) if _CONTEXT_ROUTER.caches is not None else None
            t_reserve = time.perf_counter()
            if window and p_rank is not None and _D_LATE:
                await _route("context", "admit", tokens, p_rank, d=False)
                p_slot = p_rank
                return
            if window and not late_d:
                rank = await _route("context", "admit", tokens, p_rank, pin, hashes=hashes)
                p_slot = p_rank
            else:
                rank = await _route("context", "reserve", tokens, pin, hashes)
            d_reserved = (rank, tokens)
            wait_ms = (time.perf_counter() - t_reserve) * 1000
            state = await _route("context", "state")
            print(
                f"PERF PROXY decode_reserve req_id={request_id} rank={rank} "
                f"tokens={tokens} wait_ms={wait_ms:.2f} "
                f"active={state['active'][rank]} context={state['context'][rank]} "
                f"prefix_matched={state['matched']}/{state['hashed']}",
                flush=True,
            )

        blocks = _DecodeRouter.blocks(req_data)
        window = _CONTEXT_ROUTER is not None and _CONTEXT_ROUTER.p_window > 0
        if _CONTEXT_ROUTER is not None and not window:
            await reserve_decode(None)
        # vLLM sends a request carrying X-data-parallel-rank to that DP rank of
        # the engine. Passed to both hops, so that a client can hold a request
        # to one prefill replica and one decode replica.
        forwarded = {}
        if (dp_rank := request.headers.get("X-data-parallel-rank")) is not None:
            forwarded["X-data-parallel-rank"] = dp_rank
        routed: tuple[int, int] | None = None
        session_key = None
        client_rank = "X-data-parallel-rank" in forwarded
        d_hashes = (
            (blocks[0] if blocks else None)
            if _DECODE_ROUTER is not None and not client_rank
            else None
        )
        router = "prefix" if _PREFIX_ROUTER is not None else "session"
        if "X-data-parallel-rank" not in forwarded and _PREFIX_ROUTER is not None:
            routed = await _route("prefix", "assign", *blocks) if blocks is not None else None
            if routed is not None:
                forwarded["X-data-parallel-rank"] = str((_P_FIRST + routed[0]) % _SESSION_AFFINITY_DP)
                session_key = _session_key(req_data)
        elif "X-data-parallel-rank" not in forwarded and _SESSION_ROUTER is not None:
            if (session_key := _session_key(req_data)) is not None:
                prompt_tokens = len(await request.body()) // 4
                routed = await _route("session", "assign", session_key, prompt_tokens)
                forwarded["X-data-parallel-rank"] = str(routed[0])
        unreleased_route = routed
        if window:
            if routed is not None:
                p_rank = routed[0]
            elif client_rank and int(forwarded["X-data-parallel-rank"]) < len(_CONTEXT_ROUTER.p_inflight) and _PREFILL_INSTANCES == 1:
                p_rank = int(forwarded["X-data-parallel-rank"])
            else:
                p_rank = None
            await reserve_decode(p_rank)
        route_log = (
            f" rank={routed[0]} work={routed[1]}"
            if routed is not None
            else ""
        )
        print(
            f"PERF PROXY req_received req_id={request_id} ts={time.time():.6f}"
            f"{route_log}",
            flush=True,
        )

        # Get the next prefill client in round-robin fashion
        if routed is not None and _PREFIX_ROUTER is not None and _PREFILL_INSTANCES > 1:
            prefill_client_info = request.app.state.prefill_clients[
                (_P_FIRST + routed[0]) // _SESSION_AFFINITY_DP
            ]
        else:
            prefill_client_info = get_next_client(request.app, "prefill")
        render_endpoint = _render_endpoint_for_api(api)
        if render_endpoint is not None and isinstance(req_data.get("prompt"), str):
            t_render = time.perf_counter()
            if _RENDER_POOL is not None:
                ids_json = await asyncio.get_running_loop().run_in_executor(
                    _RENDER_POOL, _render_ids_json, req_data["prompt"]
                )
                local_ids = orjson.Fragment(ids_json)
                rendered = None
                where = "local-proc"
            elif _LOCAL_TOKENIZER is not None:
                local_ids = await asyncio.to_thread(_local_token_ids, req_data["prompt"])
                rendered = None
                where = "local"
            else:
                render_response = await render_completion_prompt(
                    prefill_client_info,
                    render_endpoint,
                    {"model": req_data.get("model"), "prompt": req_data["prompt"]},
                    request_id,
                    forwarded,
                )
                rendered = render_response.json()
                where = "prefill"
            print(
                f"PERF PROXY render req_id={request_id} where={where} "
                f"dur_ms={(time.perf_counter() - t_render) * 1000:.2f}",
                flush=True,
            )
            if rendered is None:
                # Locally rendered ids are ints by construction; skip the
                # per-id validation (a Python loop over ~10^6 ids).
                req_data = {**req_data, "prompt": local_ids}
                req_data.pop("prompt_embeds", None)
            else:
                req_data = _replace_prompt_with_rendered_token_ids(req_data, rendered)

        if align is not None:
            t_align = time.perf_counter()
            align.leave()
            group, align = align, None
            await group.released.wait()
            print(
                f"PERF PROXY align req_id={request_id} "
                f"wait_ms={(time.perf_counter() - t_align) * 1000:.2f}",
                flush=True,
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
                prefill_client_info, api, req_data, request_id, forwarded
            )
        finally:
            if routed is not None:
                _route(router, "release", *routed)
                unreleased_route = None
            if p_slot is not None and d_reserved is not None:
                _route("context", "release_p", p_slot)
                p_slot = None
        if d_reserved is None and _CONTEXT_ROUTER is not None and window:
            # PROXY_D_LATE: P answered; take the D slot, then free the P slot.
            await reserve_decode(None, late_d=True)
            if p_slot is not None:
                _route("context", "release_p", p_slot)
                p_slot = None
        t_prefill_recv = time.time()
        t_prefill_recv_perf = time.perf_counter()
        prefill_ms = (t_prefill_recv_perf - t_prefill_send_perf) * 1000.0
        _PROXY_LATENCY.record("prefill", prefill_ms)
        _PROXY_LATENCY.record(
            "prefill_from_req", (t_prefill_recv_perf - t_request_recv_perf) * 1000.0
        )

        # Extract the needed fields
        response_json = _prefill_answer(response.content)
        kv_transfer_params = response_json.get("kv_transfer_params", {})
        kv_uuid = kv_transfer_params.get("uuid") if kv_transfer_params else None
        kv_uuid_log = f" kv_uuid={kv_uuid}" if kv_uuid is not None else ""
        print(
            f"PERF PROXY prefill_recv req_id={request_id} ts={t_prefill_recv:.6f} "
            f"dur_ms={prefill_ms:.2f}{kv_uuid_log}",
            flush=True,
        )

        if _HIT_DIAG is not None and response_json.get("prompt_token_ids"):
            ids = response_json["prompt_token_ids"]
            details = (response_json.get("usage") or {}).get("prompt_tokens_details") or {}
            sess, rank_hit, glob = await _route(
                "hit",
                "observe",
                session_key if routed is not None else None,
                routed[0] if routed is not None else -1,
                ids,
            )
            print(
                f"PERF PROXY hit req_id={request_id} rank={routed[0] if routed else -1} "
                f"isl={len(ids)} p_cached={details.get('cached_tokens')} "
                f"sess_lcp={sess} rank_sim={rank_hit} global_sim={glob}",
                flush=True,
            )

        if kv_transfer_params:
            prompt_ids = response_json.get("prompt_token_ids")
            if _REUSE_PROMPT_IDS and "messages" in req_data and prompt_ids:
                kv_transfer_params = {**kv_transfer_params, "prompt_token_ids": prompt_ids}
            req_data["kv_transfer_params"] = kv_transfer_params
        _decode_hop_overrides(req_data, request_id)

        # Get the next decode client in round-robin fashion
        decode_client_info = get_next_client(request.app, "decode")

        logger.debug("Using %s %s", prefill_client_info, decode_client_info)

        # Stream response from decode service
        async def generate_stream():
            t_decode_send = time.time()
            t_decode_send_perf = time.perf_counter()
            print(
                f"PERF PROXY decode_send req_id={request_id} "
                f"ts={t_decode_send:.6f}{kv_uuid_log}",
                flush=True,
            )
            first = True
            t_chunks = []  # D chunk arrival times: early-vs-late decode pace per request
            d_forwarded, d_rank = forwarded, None
            _d_client = decode_client_info
            if d_hashes is None and not client_rank and _DECODE_DP != _SESSION_AFFINITY_DP:
                # Prefill rank header (0.._SESSION_AFFINITY_DP-1) would pin wide D to its first
                # ranks; drop it so D's DP load balancer picks.
                d_forwarded = {k: v for k, v in forwarded.items() if k != "X-data-parallel-rank"}
            if reserved is not None:
                _d_client = request.app.state.decode_clients[reserved[0] // _DECODE_DP]
                d_forwarded = {**forwarded, "X-data-parallel-rank": str(reserved[0] % _DECODE_DP)}
            if d_hashes is not None:
                d_rank, d_match, d_moved = await _route("decode", "assign", d_hashes)
                if _DECODE_INSTANCES > 1:
                    _d_client = request.app.state.decode_clients[d_rank // _DECODE_DP]
                d_forwarded = {**forwarded, "X-data-parallel-rank": str(d_rank % _DECODE_DP)}
                print(
                    f"PERF PROXY decode_route req_id={request_id} rank={d_rank} "
                    f"p_rank={forwarded.get('X-data-parallel-rank')} "
                    f"match_blocks={d_match} moved={int(d_moved)}",
                    flush=True,
                )
            try:
              async for chunk in stream_from_decode(
                _d_client, api, req_data, request_id, d_forwarded
              ):
                  if first:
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
                  t_chunks.append(time.perf_counter())
                  yield chunk
            finally:
                if len(t_chunks) > 41:
                    print(
                        f"PERF PROXY stream_end req_id={request_id} chunks={len(t_chunks)} "
                        f"early_gap_ms={(t_chunks[41] - t_chunks[1]) * 25.0:.1f} "
                        f"mean_gap_ms={(t_chunks[-1] - t_chunks[1]) * 1000.0 / (len(t_chunks) - 2):.1f}",
                        flush=True,
                    )
                if d_rank is not None:
                    _route("decode", "release", d_rank)
                if reserved is not None:
                    _route("context", "release", *reserved)

        # Streaming responses are SSE: clients such as aiperf pick the parser
        # from the Content-Type and reject `data:` lines served as JSON.
        media_type = (
            "text/event-stream" if req_data.get("stream") else "application/json"
        )
        reserved, d_reserved = d_reserved, None
        return StreamingResponse(generate_stream(), media_type=media_type)

    except Exception as e:
        if align is not None:
            align.leave()
        if d_reserved is not None:
            _route("context", "release", *d_reserved)
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise
    finally:
        # Failed or cancelled before P answered: free what the P hop held.
        if unreleased_route is not None:
            _route(router, "release", *unreleased_route)
        if p_slot is not None:
            _route("context", "release_p", p_slot)


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    """Simple endpoint to check if the server is running."""
    health = {
        "status": "ok",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients),
    }
    if _CONTEXT_ROUTER is not None:
        state = await _route("context", "state")
        for k in ("active", "context", "waiting"):
            health[f"decode_{k}"] = state[k]
    return health


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    # aiperf reuses pooled connections after a session's idle gap; uvicorn's
    # 5 s default keep-alive closed some of them mid-reuse (AgentX c256 3600s:
    # 4 "Connection reset" / "Server disconnected" errors).
    config = uvicorn.Config(
        app,
        host=global_args.host,
        port=global_args.port,
        timeout_keep_alive=int(os.environ.get("PROXY_KEEP_ALIVE_S", "300")),
    )
    parent_ends = []
    for _ in range(_WORKERS if _WORKERS > 1 else 0):
        parent_end, worker_end = socket.socketpair()
        if os.fork() == 0:
            for sock in (*parent_ends, parent_end):
                sock.close()
            _WORKER_SOCKET = worker_end
            break
        worker_end.close()
        parent_ends.append(parent_end)
    if _WORKER_SOCKET is None and parent_ends:
        # Raises when a worker exits, which ends the other workers too.
        asyncio.run(_serve_routers(parent_ends))
    # The workers share the log: whole lines only.
    sys.stdout.reconfigure(line_buffering=True, write_through=False)
    # One listening socket each: the kernel then spreads the connections, where a
    # shared one leaves them to whichever worker accepts first.
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if _WORKER_SOCKET is not None:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    listener.bind((global_args.host, global_args.port))
    uvicorn.Server(config).run(sockets=[listener])
