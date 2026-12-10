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
"""Per-request KV cache facts on vLLM's ``llm_request`` OTel span.

API server only and opt-in (``VLLM_TPU_AGENTIC_TELEMETRY=1``). The hooks copy
facts vLLM already has onto the span and classify nothing; offline tooling
attributes prefix cache misses from them (docs/user_guide/agentic_telemetry.md).

TODO(https://github.com/vllm-project/vllm-torchtpu/issues/3344): upstream vLLM
does not emit per-request KV cache geometry, local/external hit splits, or
abort spans yet; drop these hooks once upstream vLLM emits them.
"""

import base64
import contextvars
import functools
import hashlib
import re
import socket
import time
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import msgspec

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.telemetry.recall_wait import (
    RECALL_OPT_IN_ARG_KEY,
    pop_recall_telemetry_from_output,
    recall_payload_to_kv_entries,
)

logger = init_logger(__name__)


def _resolve_replica_id() -> str:
    """Return the configured logical replica ID, defaulting to the hostname."""
    configured = envs.VLLM_TPU_REPLICA_ID
    if configured:
        return str(configured)
    try:
        return socket.gethostname() or "unknown"
    except OSError:
        return "unknown"


# Forwarded through vLLM's trace headers; never sent on to EngineCore.
AGENT_HEADERS = (
    "x-agent-session-id",
    "x-agent-turn-id",
    "x-agent-parent-session-id",
    "x-agent-parent-turn-id",
    "x-agent-attempt",
    "x-tenant-id",
)
_KEY_RELOAD_S = 10.0
# Attributes for the `llm_request` span that `do_tracing` is about to start.
_SPAN_ATTRS: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_tpu_span_attrs", default=None
)


def _join(entries: Mapping[str, object]) -> str:
    return ";".join(f"{k}={v}" for k, v in entries.items() if v is not None)


def _decode_key(line: bytes) -> bytes | None:
    """Decodes a hex (else base64) key line; only 32-64 byte keys are usable."""
    try:
        key = bytes.fromhex(line.decode("ascii"))
    except ValueError:  # Not ASCII hex.
        try:
            key = base64.b64decode(line.strip(), validate=True)
        except ValueError:  # binascii.Error
            return None
    return key if 32 <= len(key) <= 64 else None


class _HashKeys:
    """Cluster-shared keys that pseudonymize session IDs, from one key file.

    Line 1 is the current key and optional line 2 the previous one, so a single
    Secret update rotates both. The file is re-read at most every 10 s. Without
    a usable current key, spans carry no session IDs (fail closed).
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.current: bytes | None = None
        self.previous: bytes | None = None
        self.kid: str | None = None
        self._next_read = 0.0

    def refresh(self) -> None:
        now = time.monotonic()
        if now < self._next_read:
            return
        self._next_read = now + _KEY_RELOAD_S
        lines: list[bytes] = []
        if self.path:
            try:
                with open(self.path, "rb") as f:
                    lines = [line for line in f.read().splitlines() if line.strip()][:2]
            except OSError:
                lines = []
        keys = [_decode_key(line) for line in lines]
        self.current = keys[0] if keys else None
        self.previous = keys[1] if self.current and len(keys) > 1 else None
        self.kid = None
        if self.current is None:
            logger.warning_once(
                "Agentic telemetry: VLLM_TPU_AGENTIC_HASH_KEY_FILE has no usable "
                "key; spans carry no session IDs."
            )
        else:
            self.kid = hashlib.blake2b(
                b"kid", key=self.current, digest_size=4
            ).hexdigest()
            if len(lines) > 1 and self.previous is None:
                logger.warning_once(
                    "Agentic telemetry: line 2 of VLLM_TPU_AGENTIC_HASH_KEY_FILE "
                    "is invalid; key-rotation previous pseudonym (sp) is disabled."
                )


_HASH_KEYS = _HashKeys("")


def _pseudonym(key: bytes, tenant: str, raw_id: str) -> str:
    data = f"{tenant}\x00{raw_id}".encode("utf-8", "surrogatepass")
    return hashlib.blake2b(data, key=key, digest_size=12).hexdigest()


def _header_int(headers: dict[str, str], name: str) -> int | None:
    value = headers.get(name, "").strip()
    valid = 0 < len(value) <= 9 and value.isascii() and value.isdigit()
    return int(value) if valid else None


@dataclass(slots=True)
class _Facts:
    """What one request's span needs beyond vLLM's own RequestState."""

    attrs: dict[str, Any]  # Conversation and turn IDs.
    tail: str  # Request-level `vllm.kv` entries, formatted on arrival.
    trace_headers: dict[str, str] | None  # Parent context for an abort span.
    nokey: bool = False
    dp: int | None = None
    loc_ext: str | None = None
    recall: dict[str, Any] | None = None
    emitted: bool = False


def _request_facts(
    op: Any, request: Any, req_state: Any, headers: dict[str, str], hit_limit: Any
) -> _Facts:
    session_id = (request.session_id or "").strip() or headers.get(
        "x-agent-session-id", ""
    ).strip()
    parent_id = headers.get("x-agent-parent-session-id", "").strip()
    keys = _HASH_KEYS
    if session_id or parent_id:
        keys.refresh()
    key = keys.current if session_id or parent_id else None
    tenant = headers.get("x-tenant-id", "")
    tail = {
        "hl": hit_limit,
        "pid": _pseudonym(key, tenant, parent_id) if key and parent_id else None,
        "ptid": _header_int(headers, "x-agent-parent-turn-id"),
        "att": _header_int(headers, "x-agent-attempt"),
        "ci": req_state.request_index if req_state.parent_req is not None else None,
        "kid": keys.kid if key else None,
        "sp": (
            _pseudonym(keys.previous, tenant, session_id)
            if key and session_id and keys.previous
            else None
        ),
    }
    facts = _Facts({}, _join(tail), request.trace_headers)
    facts.nokey = bool(session_id or parent_id) and key is None
    if key and session_id:
        facts.attrs["gen_ai.conversation.id"] = _pseudonym(key, tenant, session_id)
    turn_id = _header_int(headers, "x-agent-turn-id")
    if turn_id is not None:
        facts.attrs["vllm.session.turn_id"] = turn_id
    if len(op._tpu_engine_facts) == 1:  # One engine: its rank is static.
        facts.dp = next(iter(op._tpu_engine_facts))
    return facts


def _engine_facts(response: Any) -> str:
    """Formats one engine's `vllm.kv` prefix once, from its ready response."""
    block_size = response.effective_attention_block_size or response.block_size
    hash_config = response.prefix_hash_config
    hbs = hash_config.hash_block_size if hash_config is not None else block_size
    lookahead = hash_config.num_lookahead_tokens if hash_config is not None else 0
    dcp = response.decode_context_parallel_size
    iid = re.sub(r"[^A-Za-z0-9._-]", "_", response.instance_id)
    # Multiproc DP shares one bare instance_id across ranks; suffix it like Ray DP.
    suffix = f"_dp{response.data_parallel_rank}"
    if iid and not iid.endswith(suffix):
        iid = f"{iid}{suffix}"
    return _join(
        {
            "iid": iid or None,
            "dp": response.data_parallel_rank,
            "bs": block_size,
            "hbs": hbs if hbs != block_size else None,
            "dcp": dcp if dcp > 1 else None,
            "la": lookahead if lookahead > 0 else None,
            "mb": response.mamba_block_size or None,
        }
    )


def _span_attributes(
    op: Any, req_state: Any, finish_reason: object, aborted: bool
) -> dict[str, Any]:
    """Our span attributes; an absent `vllm.kv` entry means unknown, never 0."""
    facts = req_state._tpu_facts
    if facts is None:
        return {}
    facts.emitted = True
    before_output = aborted and req_state.is_prefilling
    engine = op._tpu_engine_facts.get(facts.dp)
    stats = req_state.stats
    preemptions = stats.num_preemptions if stats is not None else 0
    parts = ["v=1.0"]
    if engine is not None:
        parts.append(engine)
    elif facts.dp is not None:
        parts.append(f"dp={facts.dp}")
    if facts.loc_ext is not None and not before_output:
        parts.append(facts.loc_ext)
    # Stop-string finishes leave engine_core_output.finish_reason as None.
    reason = "stop" if finish_reason is None else finish_reason
    parts.append(f"fr={reason!s}")
    if before_output:
        parts.append("ab_pre=1")
    if preemptions > 0:
        parts.append(f"pm={preemptions}")
    if facts.tail:
        parts.append(facts.tail)
    if not before_output:
        recall_entries = recall_payload_to_kv_entries(facts.recall)
        if recall_entries:
            parts.append(_join(recall_entries))
    if facts.nokey or engine is None:
        parts.append("ph=nokey" if facts.nokey else "ph=degraded")
    parts.append("end")
    attrs = dict(facts.attrs)
    if not before_output and (
        facts.loc_ext is not None or req_state.remote_prefill_cached_tokens is not None
    ):
        attrs["gen_ai.usage.cache_read.input_tokens"] = req_state.num_cached_tokens
    attrs["vllm.kv"] = ";".join(parts)
    return attrs


def _register_span_processor() -> None:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

    class _FactsSpanProcessor(SpanProcessor):
        """Adds the attributes `do_tracing` staged to its `llm_request` span."""

        def on_start(self, span: Any, parent_context: Any = None) -> None:
            attrs = _SPAN_ATTRS.get()
            if attrs and span.name == "llm_request":
                span.set_attributes(attrs)

    provider = trace.get_tracer_provider()
    if isinstance(
        provider, TracerProvider
    ) and "_tpu_facts_processor_registered" not in vars(provider):
        provider.add_span_processor(_FactsSpanProcessor())
        vars(provider)["_tpu_facts_processor_registered"] = True


def _patch_tracer_init(tracing: Any) -> None:
    # `init_tracer` dispatches through this registry (vllm/tracing/__init__.py
    # @v0.34.0); `extra_attributes` become OTel Resource attributes.
    available, init_fn, *rest = tracing._REGISTERED_TRACING_BACKENDS["otel"]

    @functools.wraps(init_fn)
    def init_otel_tracer(name: str, endpoint: str, extra_attributes=None):
        attrs = {"vllm.server.replica_id": _resolve_replica_id()}
        tracer = init_fn(name, endpoint, {**attrs, **(extra_attributes or {})})
        _register_span_processor()
        return tracer

    tracing._REGISTERED_TRACING_BACKENDS["otel"] = (available, init_otel_tracer, *rest)


def _link(output_processor: Any, engine_core: Any) -> None:
    """Shares the client's per-rank facts with the output processor, which the
    DPLB client tells about each engine choice."""
    facts = vars(engine_core).setdefault("_tpu_engine_facts", {})
    output_processor._tpu_engine_facts = facts
    engine_core._tpu_output_processor = output_processor


def _patch_engine_clients(
    async_llm_cls: Any,
    mp_client_cls: Any,
    dp_cls: Any,
    dplb_cls: Any,
    ready_cls: Any,
) -> None:
    orig_init = async_llm_cls.__init__
    orig_ready = mp_client_cls._apply_ready_response

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs) -> None:
        orig_init(self, *args, **kwargs)
        _link(self.output_processor, self.engine_core)

    @functools.wraps(orig_ready)
    def _apply_ready_response(self, payload: bytes) -> None:
        orig_ready(self, payload)
        if payload:
            response = msgspec.msgpack.decode(payload, type=ready_cls)
            facts = vars(self).setdefault("_tpu_engine_facts", {})
            facts[response.data_parallel_rank] = _engine_facts(response)

    async_llm_cls.__init__ = __init__
    mp_client_cls._apply_ready_response = _apply_ready_response
    dp_cls._tpu_output_processor = None
    for cls in (dp_cls, dplb_cls):
        orig_choose = cls.get_core_engine_for_request

        @functools.wraps(orig_choose)
        def get_core_engine_for_request(
            self, request: Any, _orig: Any = orig_choose
        ) -> Any:
            engine = _orig(self, request)
            op = self._tpu_output_processor
            req_state = op.request_states.get(request.request_id) if op else None
            if req_state is not None and req_state._tpu_facts is not None:
                req_state._tpu_facts.dp = int.from_bytes(engine, "little")
            return engine

        cls.get_core_engine_for_request = get_core_engine_for_request


def _patch_output_processor(
    op_cls: Any, req_state_cls: Any, request_cls: Any, tracing: Any
) -> None:
    orig_add, orig_process = op_cls.add_request, op_cls.process_outputs
    orig_trace, orig_abort = op_cls.do_tracing, op_cls.abort_requests
    agent_headers = frozenset(AGENT_HEADERS)
    # Reads only sampling/pooling params, which EngineCoreRequest carries too.
    hit_limit = request_cls.get_prefix_cache_hit_limit

    @functools.wraps(orig_add)
    def add_request(self, request: Any, *args, **kwargs) -> None:
        headers = request.trace_headers or {}
        if not agent_headers.isdisjoint(headers):
            # Rebind a filtered copy: n>1 children share one dict, and EngineCore
            # echoes trace_headers on every output.
            filtered = {k: v for k, v in headers.items() if k not in agent_headers}
            request.trace_headers = filtered or None
        if (sp := request.sampling_params) is not None:
            extra = sp.extra_args
            # Re-check the env flag so unit tests toggling the env var at
            # runtime observe the same gate as EngineCore.
            if self.tracing_enabled and envs.VLLM_TPU_AGENTIC_TELEMETRY:
                sp.extra_args = (
                    {RECALL_OPT_IN_ARG_KEY: 1}
                    if extra is None
                    else {**extra, RECALL_OPT_IN_ARG_KEY: 1}
                )
            elif isinstance(extra, Mapping) and RECALL_OPT_IN_ARG_KEY in extra:
                # Strip any client-supplied marker (e.g. via vllm_xargs) when
                # tracing is off so EngineCore never attaches
                # _tpu_agentic_recall on a path where process_outputs will not
                # strip it.
                filtered_extra = {
                    k: v for k, v in extra.items() if k != RECALL_OPT_IN_ARG_KEY
                }
                sp.extra_args = filtered_extra or None
        orig_add(self, request, *args, **kwargs)
        req_state = self.request_states.get(request.request_id)
        if (
            self.tracing_enabled
            and req_state is not None
            and req_state._tpu_facts is None
        ):
            req_state._tpu_facts = _request_facts(
                self, request, req_state, headers, hit_limit(request)
            )

    @functools.wraps(orig_process)
    def process_outputs(self, engine_core_outputs: list[Any], *args, **kwargs):
        if self.tracing_enabled:
            # Upstream reads PrefillStats on a request's first output only and
            # keeps just the total; keep the local/external split and strip the
            # internal recall wire payload before RequestOutput construction.
            for out in engine_core_outputs:
                stats = out.prefill_stats
                has_kv_params = out.kv_transfer_params is not None
                if stats is None and not has_kv_params:
                    continue
                req_state = self.request_states.get(out.request_id)
                if has_kv_params:
                    recall = pop_recall_telemetry_from_output(out)
                    if (
                        recall is not None
                        and req_state is not None
                        and req_state._tpu_facts is not None
                    ):
                        req_state._tpu_facts.recall = recall
                if (
                    stats is not None
                    and req_state is not None
                    and req_state.is_prefilling
                    and req_state._tpu_facts is not None
                ):
                    req_state._tpu_facts.loc_ext = (
                        f"loc={stats.num_local_cached_tokens};"
                        f"ext={stats.num_external_cached_tokens}"
                    )
        return orig_process(self, engine_core_outputs, *args, **kwargs)

    @functools.wraps(orig_trace)
    def do_tracing(self, engine_core_output: Any, req_state: Any, iteration_stats):
        reason = engine_core_output.finish_reason
        token = _SPAN_ATTRS.set(_span_attributes(self, req_state, reason, False))
        try:
            orig_trace(self, engine_core_output, req_state, iteration_stats)
        finally:
            _SPAN_ATTRS.reset(token)

    @functools.wraps(orig_abort)
    def abort_requests(self, request_ids, internal: bool) -> list[str]:
        if not self.tracing_enabled:
            return orig_abort(self, request_ids, internal)
        request_ids = list(request_ids)
        # Look states up before the original pops them, without popping the
        # external-ID mapping. A parent's children come back through this
        # wrapper when the original aborts them, so they are not captured here.
        captured = {}
        for request_id in request_ids:
            ids = (
                [request_id] if internal else self.external_req_ids.get(request_id, ())
            )
            for internal_id in ids:
                req_state = self.request_states.get(internal_id)
                if req_state is not None and req_state._tpu_facts is not None:
                    captured[internal_id] = req_state
        aborted = orig_abort(self, request_ids, internal)
        end_ns = time.time_ns()
        for request_id in aborted:
            req_state = captured.get(request_id)
            if req_state is not None and not req_state._tpu_facts.emitted:
                _emit_abort_span(self, req_state, end_ns, tracing)
        return aborted

    op_cls._tpu_engine_facts = types.MappingProxyType({})
    req_state_cls._tpu_facts = None
    op_cls.add_request = add_request
    op_cls.process_outputs = process_outputs
    op_cls.do_tracing = do_tracing
    op_cls.abort_requests = abort_requests
    op_cls._tpu_agentic_patched = True


def _emit_abort_span(op: Any, req_state: Any, end_ns: int, tracing: Any) -> None:
    # vLLM emits no span for aborted requests. Tracing needs log stats, as
    # upstream `do_tracing` asserts.
    stats = req_state.stats
    if stats is None:
        return
    from vllm.v1.engine import FinishReason

    names = tracing.SpanAttributes
    attrs = {
        names.GEN_AI_USAGE_PROMPT_TOKENS: req_state.prompt_len,
        names.GEN_AI_USAGE_COMPLETION_TOKENS: stats.num_generation_tokens,
        names.GEN_AI_REQUEST_ID: req_state.external_req_id,
        **_span_attributes(op, req_state, FinishReason.ABORT, True),
    }
    tracing.instrument_manual(
        span_name="llm_request",
        start_time=int(stats.arrival_time * 1e9),
        end_time=end_ns,
        attributes=attrs,
        context=tracing.extract_trace_context(req_state._tpu_facts.trace_headers),
        kind=tracing.SpanKind.SERVER,
    )


def install_agentic_telemetry_patches() -> None:
    """Installs the span hooks in this process when the flag is on."""
    global _HASH_KEYS
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        return
    import vllm.tracing as tracing
    from vllm.tracing import utils as tracing_utils
    from vllm.v1.engine import (
        EngineCoreReadyResponse,
        async_llm,
        core_client,
        output_processor,
    )
    from vllm.v1.request import Request

    op_cls = output_processor.OutputProcessor
    if "_tpu_agentic_patched" in vars(op_cls):
        return
    _HASH_KEYS = _HashKeys(envs.VLLM_TPU_AGENTIC_HASH_KEY_FILE)
    # Read on every request (vllm/tracing/utils.py@v0.34.0), so extend in place.
    headers = tracing_utils.TRACE_HEADERS
    headers.extend([h for h in AGENT_HEADERS if h not in headers])
    _patch_tracer_init(tracing)
    _patch_engine_clients(
        async_llm.AsyncLLM,
        core_client.MPClient,
        core_client.DPAsyncMPClient,
        core_client.DPLBAsyncMPClient,
        EngineCoreReadyResponse,
    )
    _patch_output_processor(op_cls, output_processor.RequestState, Request, tracing)
    logger.info("Applied TPU patch: agentic telemetry OTel span hooks")
