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
import itertools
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


class _DecodeRouter:
    """Picks a decode instance once a request's prefill returns.

    round_robin cycles through the instances. least_loaded picks the one with
    the fewest requests in flight through this proxy, ties round robin. The
    counts change only on the event loop, so no lock is needed.
    """

    def __init__(self, num_decodes: int, policy: str, log_interval_s: float):
        self.policy = policy
        self.inflight = [0] * num_decodes
        self.dispatched = [0] * num_decodes
        self._cycle = itertools.cycle(range(num_decodes))
        self._log_interval_s = log_interval_s
        self._next_log = time.monotonic() + log_interval_s

    def acquire(self) -> int:
        if self.policy == "least_loaded":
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
            print(
                f"PERF PROXY decode_routing policy={self.policy} "
                f"dispatched={self.dispatched} inflight={self.inflight}",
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
_WARNED_PROMPT_TOKEN_IDS_FALLBACK = False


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
                endpoint, json=req_data, headers=headers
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


def _is_valid_token_id_list(token_ids: Any) -> bool:
    return (
        isinstance(token_ids, list)
        and bool(token_ids)
        and all(type(tid) is int and tid >= 0 for tid in token_ids)
    )


def _should_reuse_chat_prompt_token_ids(
    api: str,
    req_data: dict,
    *,
    enabled: bool = False,
) -> bool:
    if not enabled or api != "/v1/chat/completions":
        return False
    if req_data.get("echo") or req_data.get("return_prompt_text"):
        return False
    from vllm.renderers.chat_utils import has_non_text_content

    return not has_non_text_content(req_data.get("messages"))


def _compact_messages_for_token_reuse(req_data: dict) -> list[dict[str, Any]] | None:
    """Return a minimal schema-valid placeholder messages list for Decode.

    When Decode reuses ``kv_transfer_params["prompt_token_ids"]``, vLLM skips
    chat templating and tokenization completely; compacting the large text
    ``messages`` payload avoids redundant JSON serialization, TCP copy, and
    Pydantic validation of multi-turn histories on the Decode hop.

    Returns ``None`` when Decode still needs the message history (for example,
    assistant turns carrying ``tool_calls`` counted by
    ``count_history_tool_calls``) or when the final role cannot be represented
    by a minimal placeholder.
    """
    messages = req_data.get("messages")
    if isinstance(messages, list) and any(
        isinstance(msg, dict)
        and msg.get("role") == "assistant"
        and msg.get("tool_calls")
        for msg in messages
    ):
        return None
    if req_data.get("add_generation_prompt", True) and not req_data.get(
        "continue_final_message", False
    ):
        return [{"role": "user", "content": ""}]
    if isinstance(messages, list) and messages:
        last_msg = messages[-1]
        if isinstance(last_msg, dict):
            last_role = last_msg.get("role")
            if last_role in ("user", "assistant", "system", "developer"):
                return [{"role": last_role, "content": ""}]
    return None


def _warn_prompt_token_ids_fallback_once(prefill_response_json: dict) -> None:
    """Log a one-shot warning when Prefill omits or returns bad prompt_token_ids."""
    global _WARNED_PROMPT_TOKEN_IDS_FALLBACK
    if _WARNED_PROMPT_TOKEN_IDS_FALLBACK:
        return
    _WARNED_PROMPT_TOKEN_IDS_FALLBACK = True
    if "prompt_token_ids" not in prefill_response_json:
        detail = "key 'prompt_token_ids' missing from Prefill response"
    else:
        raw = prefill_response_json.get("prompt_token_ids")
        detail = f"unexpected prompt_token_ids type={type(raw).__name__}"
        if isinstance(raw, list):
            detail = f"{detail} len={len(raw)}"
    logger.warning(
        "--reuse-prompt-token-ids is enabled, but %s; falling back to "
        "forwarding full messages to Decode (logged once).",
        detail,
    )


def _prepare_decode_request(
    req_data: dict,
    kv_transfer_params: dict | None,
    prefill_response_json: dict,
    *,
    reuse_prompt_token_ids: bool = False,
    compact_messages: bool = False,
) -> tuple[dict, int | None]:
    """Build the Decode request payload, forwarding prefill prompt_token_ids.

    ``reuse_prompt_token_ids`` is the precomputed per-request eligibility
    decision from ``_should_reuse_chat_prompt_token_ids``.
    """
    decode_req_data = req_data.copy()
    kv_params = dict(kv_transfer_params) if kv_transfer_params else {}
    reused_count: int | None = None

    if kv_params and reuse_prompt_token_ids:
        prompt_token_ids = prefill_response_json.get("prompt_token_ids")
        if _is_valid_token_id_list(prompt_token_ids):
            kv_params["prompt_token_ids"] = prompt_token_ids
            reused_count = len(prompt_token_ids)
            if compact_messages:
                compacted = _compact_messages_for_token_reuse(req_data)
                if compacted is not None:
                    decode_req_data["messages"] = compacted
        else:
            _warn_prompt_token_ids_fallback_once(prefill_response_json)

    if kv_params:
        decode_req_data["kv_transfer_params"] = kv_params
    return decode_req_data, reused_count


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
    app.state.decode_router = _DecodeRouter(
        len(app.state.decode_clients),
        global_args.decode_routing,
        _proxy_latency_interval(),
    )
    app.state.reuse_prompt_token_ids = global_args.reuse_prompt_token_ids
    app.state.compact_decode_messages = global_args.compact_decode_messages

    print(
        f"Initialized {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients "
        f"(decode routing: {global_args.decode_routing}, "
        f"reuse_prompt_token_ids: {global_args.reuse_prompt_token_ids}, "
        f"compact_decode_messages: {global_args.compact_decode_messages})."
    )

    yield

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args(argv: list[str] | None = None):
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
        choices=["round_robin", "least_loaded"],
        default=os.getenv("PROXY_DECODE_ROUTING", "round_robin"),
        help="How a request picks its decode instance once prefill returns: "
        "round_robin, or least_loaded (fewest requests in flight here).",
    )
    parser.add_argument(
        "--reuse-prompt-token-ids",
        action="store_true",
        default=False,
        help="For plain-text /v1/chat/completions requests, ask Prefill for "
        "prompt_token_ids and forward them to Decode in kv_transfer_params so "
        "Decode skips chat templating and retokenization.",
    )
    parser.add_argument(
        "--compact-decode-messages",
        action="store_true",
        default=False,
        help="When --reuse-prompt-token-ids forwards prompt_token_ids, replace "
        "Decode's messages payload with a minimal placeholder when safe (no "
        "assistant tool_calls history and a standard final role).",
    )

    args = parser.parse_args(argv)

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
    *,
    return_token_ids: bool = False,
):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    # Must overwrite these for prefill workers.
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if return_token_ids:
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
                "POST", endpoint, json=req_data, headers=headers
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
        req_data = await request.json()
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

        # Get the next prefill client in round-robin fashion
        prefill_client_info = get_next_client(request.app, "prefill")
        render_endpoint = _render_endpoint_for_api(api)
        if render_endpoint is not None:
            render_response = await render_completion_prompt(
                prefill_client_info, render_endpoint, req_data, request_id, forwarded
            )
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
        reuse_enabled = bool(
            getattr(request.app.state, "reuse_prompt_token_ids", False)
        )
        compact_enabled = bool(
            getattr(request.app.state, "compact_decode_messages", False)
        )
        reuse_token_ids = _should_reuse_chat_prompt_token_ids(
            api, req_data, enabled=reuse_enabled
        )
        response = await send_request_to_prefill(
            prefill_client_info,
            api,
            req_data,
            request_id,
            forwarded,
            return_token_ids=reuse_token_ids,
        )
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

        decode_req_data, reused_prompt_tokens = _prepare_decode_request(
            req_data,
            kv_transfer_params,
            response_json,
            reuse_prompt_token_ids=reuse_token_ids,
            compact_messages=compact_enabled,
        )
        reused_log = (
            f" reused_prompt_tokens={reused_prompt_tokens}"
            if reused_prompt_tokens is not None
            else ""
        )

        # Pick the decode instance: the next in turn, or the least loaded.
        router = request.app.state.decode_router
        decode_idx = router.acquire()
        decode_client_info = request.app.state.decode_clients[decode_idx]
        released = False

        def release_decode() -> None:
            # Called from the stream's finally and again as the response's
            # background task, which also covers a stream that never started.
            nonlocal released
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
                    f"decode={decode_idx} ts={t_decode_send:.6f}"
                    f"{kv_uuid_log}{reused_log}",
                    flush=True,
                )
                first = True
                async for chunk in stream_from_decode(
                    decode_client_info, api, decode_req_data, request_id, forwarded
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
    }


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(
        app,
        host=global_args.host,
        port=global_args.port,
        timeout_keep_alive=_env_int("PROXY_TIMEOUT_KEEP_ALIVE_S", 60),
    )
