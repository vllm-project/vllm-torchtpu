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
"""Flag-gated vLLM lifecycle hooks for 3P multi-turn agentic serving telemetry."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import glob
import hashlib
import inspect
import json
import os
import queue
import secrets
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.telemetry import ipc
from vllm_torchtpu.telemetry.lru import BoundedLRU
from vllm_torchtpu.telemetry.recall_wait import (
    RECALL_TELEMETRY_PARAM_KEY,
    pop_recall_telemetry_from_output,
    recall_payload_to_span_attributes,
)
from vllm_torchtpu.telemetry.token_breakdown import (
    SessionTurnTracker,
    TokenBreakdown,
)

logger = init_logger(__name__)

AGENT_TRACE_HEADERS: tuple[str, ...] = (
    "x-agent-session-id",
    "x-agent-parent-session-id",
    "x-agent-turn-id",
    "x-agent-turn-index",
)

_TRACING_CONSUMER_MODULES: tuple[str, ...] = (
    "vllm.tracing",
    "vllm.entrypoints.serve.engine.serving",
    "vllm.entrypoints.openai.engine.serving",
    "vllm.entrypoints.pooling.base.serving",
    "vllm.entrypoints.generate.base.serving",
    "vllm.entrypoints.generate.generative_scoring.serving",
)

_ACTIVE_TRACE_HEADERS: contextvars.ContextVar[dict[str, str] | None] = (
    contextvars.ContextVar("_ACTIVE_TRACE_HEADERS", default=None)
)

_INFLIGHT_REQUESTS_MAXSIZE = 16_384
_ASYNC_QUEUE_MAXSIZE = 4_096
_ASYNC_MAX_QUEUED_TOKENS = 16_777_216
_ASYNC_AUTO_MAX_QUEUED_TOKENS_CAP = 134_217_728
_DROPPED_SESSIONS_MAXSIZE = 16_384
_BLOCK_SIZE_RETRY_INTERVAL_S = 1.0
_DOMAIN_SESSION_ID = b"S"

_DETECTED_VLLM_BLOCK_SIZE: int | None = None
_DETECTED_MAX_MODEL_LEN: int = 0
_DETECTED_DP_RANK: int | None = None
_CREATED_BLOCK_SIZE_SYNC_PATH: str | None = None
_PATCHES_LOGGED: bool = False


def resolve_effective_block_size(vllm_config: Any) -> int:
    """Return the logical all-ranks KV block size (`block_size * max(pcp, dcp)`).

    Matches ``_with_effective_block_size`` in ``vllm_torchtpu/__init__.py``:
    PCP and DCP share a single Context Parallel axis and cannot both exceed 1.
    """
    cache_cfg = getattr(vllm_config, "cache_config", None)
    bs = getattr(cache_cfg, "block_size", None)
    if not (isinstance(bs, int) and bs > 0):
        return 0
    pc = getattr(vllm_config, "parallel_config", None)
    pcp = max(1, int(getattr(pc, "prefill_context_parallel_size", 1) or 1))
    dcp = max(1, int(getattr(pc, "decode_context_parallel_size", 1) or 1))
    if pcp > 1 and dcp > 1:
        raise ValueError(
            f"Concurrent PCP and DCP are not supported: got pcp={pcp}, dcp={dcp}."
        )
    return bs * max(pcp, dcp)


def _block_size_sync_prefix(
    replica_id: str | None = None,
    server_token: str | None = None,
) -> tuple[str, str, str]:
    rep = ipc.resolve_replica_id(replica_id)
    tok = server_token or ipc.ensure_server_token()
    prefix = os.path.join(ipc.shm_dir(), ipc.scoped_prefix("block_size", rep, tok))
    return prefix, rep, tok


def _cleanup_published_block_size_file() -> None:
    global _CREATED_BLOCK_SIZE_SYNC_PATH
    path = _CREATED_BLOCK_SIZE_SYNC_PATH
    if path:
        _CREATED_BLOCK_SIZE_SYNC_PATH = None
        with contextlib.suppress(OSError):
            os.remove(path)


def _publish_block_size_sync(
    block_size: int,
    *,
    replica_id: str | None = None,
    server_token: str | None = None,
    max_model_len: int = 0,
) -> None:
    """Publish executor-resolved TPU block size and `max_model_len` to `/dev/shm`."""
    global _CREATED_BLOCK_SIZE_SYNC_PATH
    if block_size <= 0:
        return
    prefix, rep, tok = _block_size_sync_prefix(replica_id, server_token)
    for sync_path in glob.glob(f"{prefix}_*.json"):
        data = ipc.read_json_file(sync_path)
        if data is None:
            continue
        pid = data.get("pid")
        if isinstance(pid, int) and not ipc.is_pid_alive(pid):
            with contextlib.suppress(OSError):
                os.unlink(sync_path)
    pid = os.getpid()
    sync_path = f"{prefix}_{pid}.json"
    payload: dict[str, Any] = {
        "block_size": int(block_size),
        "pid": pid,
        "replica_id": rep,
        "server_token": tok,
        "started_at": time.monotonic(),
    }
    if max_model_len > 0:
        payload["max_model_len"] = max_model_len
    ipc.atomic_write_json(sync_path, payload)
    _CREATED_BLOCK_SIZE_SYNC_PATH = sync_path


def _read_published_block_size(
    replica_id: str | None = None,
    server_token: str | None = None,
) -> int:
    """Read live same-server executor block size and `max_model_len` via `/dev/shm`."""
    global _DETECTED_MAX_MODEL_LEN
    prefix, rep, tok = _block_size_sync_prefix(replica_id, server_token)
    best_ts = -1.0
    best_bs = 0
    best_max_len = 0
    for sync_path in sorted(glob.glob(f"{prefix}_*.json")):
        data = ipc.read_json_file(sync_path)
        if data is None:
            continue
        if data.get("server_token") != tok or data.get("replica_id") != rep:
            continue
        pid = data.get("pid")
        if isinstance(pid, int) and not ipc.is_pid_alive(pid):
            with contextlib.suppress(OSError):
                os.unlink(sync_path)
            continue
        raw_bs = data.get("block_size", 0)
        bs = int(raw_bs) if isinstance(raw_bs, int) else 0
        raw_max_len = data.get("max_model_len", 0)
        max_len = int(raw_max_len) if isinstance(raw_max_len, int) else 0
        started_at = float(data.get("started_at", 0.0) or 0.0)
        if bs > 0 and started_at >= best_ts:
            best_ts = started_at
            best_bs = bs
            best_max_len = max_len
    if best_max_len > 0:
        _DETECTED_MAX_MODEL_LEN = best_max_len
    return best_bs


def _resolve_default_max_queued_tokens() -> int:
    """Resolve async queue token budget from env override or `max_model_len`."""
    env_max = int(envs.VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS or 0)
    if env_max > 0:
        return env_max
    if _DETECTED_MAX_MODEL_LEN > 0:
        return min(
            _ASYNC_AUTO_MAX_QUEUED_TOKENS_CAP,
            max(_ASYNC_MAX_QUEUED_TOKENS, _DETECTED_MAX_MODEL_LEN * 32),
        )
    return _ASYNC_MAX_QUEUED_TOKENS


def _detect_vllm_block_size(
    replica_id: str | None = None,
    server_token: str | None = None,
) -> tuple[int, bool]:
    """Resolve `(block_size, is_authoritative)` with executor IPC ahead of config."""
    global _DETECTED_VLLM_BLOCK_SIZE
    env_bs = int(envs.VLLM_TPU_AGENTIC_BLOCK_SIZE or 0)
    if env_bs > 0:
        if _DETECTED_MAX_MODEL_LEN <= 0:
            _read_published_block_size(replica_id, server_token)
        return env_bs, True
    if _DETECTED_VLLM_BLOCK_SIZE and _DETECTED_VLLM_BLOCK_SIZE > 0:
        if _DETECTED_MAX_MODEL_LEN <= 0:
            _read_published_block_size(replica_id, server_token)
        return _DETECTED_VLLM_BLOCK_SIZE, True
    published_bs = _read_published_block_size(replica_id, server_token)
    if published_bs > 0:
        _DETECTED_VLLM_BLOCK_SIZE = published_bs
        return published_bs, True
    try:
        from vllm.config.vllm import get_current_vllm_config

        cfg = get_current_vllm_config()
        effective = resolve_effective_block_size(cfg)
        if effective > 0:
            return effective, False
    except Exception as exc:
        logger.debug("Skipping vllm_config block_size lookup: %s", exc)
    return 0, False


def _scoped_session_id(session_id: str | None, dp_rank: int) -> str | None:
    """Scope tracker session keys by `dp_rank` so cross-DP hops look like misses."""
    if not session_id:
        return None
    if dp_rank <= 0:
        return session_id
    return f"{session_id}\x00dp{dp_rank}"


def _snapshot_prompt_token_ids(req_state: Any) -> tuple[Sequence[int], int, bool]:
    """Capture `(prompt_ids, length, was_copied)` safely for the async worker."""
    raw = getattr(req_state, "prompt_token_ids", None) or ()
    if getattr(req_state, "streaming_input", False):
        copied = tuple(raw)
        return copied, len(copied), True
    return raw, len(raw), False


def _resolve_prompt_token_ids(req_state: Any) -> Sequence[int]:
    """Return prompt token IDs bounded to any captured snapshot length."""
    raw = getattr(req_state, "prompt_token_ids", None) or ()
    snap_len = getattr(req_state, "_agentic_prompt_len", None)
    if snap_len is not None and len(raw) != snap_len:
        return raw[:snap_len]
    return raw


@dataclass(slots=True)
class _InFlightRequestState:
    tracker_session_id: str | None = None
    breakdown: TokenBreakdown | None = None
    external_tokens: int = 0
    dp_rank: int = 0


def _extract_request_id(req_state: Any, engine_core_output: Any) -> str:
    return str(
        getattr(engine_core_output, "request_id", None)
        or getattr(req_state, "request_id", "")
        or ""
    )


def _extract_output_token_ids(req_state: Any, engine_core_output: Any) -> Sequence[int]:
    detok = getattr(req_state, "detokenizer", None)
    detok_ids = getattr(detok, "output_token_ids", None) if detok is not None else None
    if detok_ids:
        return detok_ids
    return getattr(engine_core_output, "new_token_ids", None) or ()


def _resolve_trace_headers(
    req_state: Any, engine_core_output: Any
) -> Mapping[str, str] | None:
    """Return trace headers from `engine_core_output` or `req_state` fallback."""
    return getattr(engine_core_output, "trace_headers", None) or getattr(
        req_state, "trace_headers", None
    )


def _resolve_num_cached_tokens(req_state: Any, engine_core_output: Any) -> int:
    """Extract cached token count from `prefill_stats`, output, or request state."""
    prefill_stats = getattr(engine_core_output, "prefill_stats", None)
    if prefill_stats is not None:
        return int(prefill_stats.num_cached_tokens)
    eco_cached = getattr(engine_core_output, "num_cached_tokens", None)
    if isinstance(eco_cached, int) and eco_cached > 0:
        return eco_cached
    remote_cached = getattr(req_state, "remote_prefill_cached_tokens", None)
    if remote_cached is not None:
        return int(remote_cached)
    state_cached = getattr(req_state, "num_cached_tokens", None)
    if isinstance(state_cached, int) and state_cached > 0:
        return state_cached
    return int(eco_cached or 0)


def _resolve_num_external_cached_tokens(req_state: Any, engine_core_output: Any) -> int:
    """Extract external/DRAM cached tokens from `PrefillStats`, output, or state."""
    prefill_stats = getattr(engine_core_output, "prefill_stats", None)
    if prefill_stats is not None:
        return int(prefill_stats.num_external_cached_tokens)
    eco_ext = getattr(engine_core_output, "num_external_computed_tokens", None)
    if isinstance(eco_ext, int) and eco_ext > 0:
        return eco_ext
    stashed = getattr(req_state, "_agentic_external_cached_tokens", None)
    return int(stashed or 0)


def _resolve_cache_key(req_state: Any) -> tuple[str | None, str | None] | None:
    """Build a per-request cache namespace key from LoRA name and `cache_salt`."""
    lora_name = getattr(req_state, "lora_name", None)
    cache_salt = getattr(req_state, "_agentic_cache_salt", None)
    if lora_name is None and cache_salt is None:
        return None
    return (
        str(lora_name) if lora_name is not None else None,
        str(cache_salt) if cache_salt is not None else None,
    )


def extract_agent_headers(
    trace_headers: Mapping[str, str] | None,
) -> tuple[str | None, str | None, int | None]:
    """Extract `(session_id, parent_session_id, turn_id)` from trace headers."""
    if not trace_headers:
        return None, None, None
    lowered = {k.lower(): v for k, v in trace_headers.items() if v is not None}
    session_id = lowered.get("x-agent-session-id") or None
    parent_session_id = lowered.get("x-agent-parent-session-id") or None
    raw_turn = lowered.get("x-agent-turn-id")
    if raw_turn is None:
        raw_turn = lowered.get("x-agent-turn-index")
    turn_id: int | None = None
    if raw_turn is not None:
        try:
            turn_id = int(raw_turn)
        except (TypeError, ValueError):
            turn_id = None
    return session_id, parent_session_id, turn_id


def extract_kv_transfer_attributes(
    *,
    kv_transfer_params: Mapping[str, Any] | None = None,
    recall_telemetry: Mapping[str, Any] | None = None,
    num_external_computed_tokens: int = 0,
) -> dict[str, int | float | str]:
    """Extract external KV offload and recall-wait span attributes."""
    attrs: dict[str, int | float | str] = {}
    ext = max(0, int(num_external_computed_tokens or 0))
    if ext > 0:
        attrs["vllm.kv_cache.external_computed_tokens"] = ext

    embedded_recall = (
        kv_transfer_params.get(RECALL_TELEMETRY_PARAM_KEY)
        if isinstance(kv_transfer_params, Mapping)
        else None
    )
    resolved_recall = (
        recall_telemetry
        if recall_telemetry is not None
        else (embedded_recall if isinstance(embedded_recall, Mapping) else None)
    )
    if resolved_recall is not None:
        attrs.update(recall_payload_to_span_attributes(resolved_recall))

    if not kv_transfer_params:
        return attrs

    for src_key, dst_key in (
        ("dram_tokens", "vllm.kv_cache.dram_tokens"),
        ("p2p_tokens", "vllm.kv_cache.p2p_tokens"),
        ("ssd_tokens", "vllm.kv_cache.ssd_tokens"),
    ):
        raw = kv_transfer_params.get(src_key)
        if raw is not None:
            val = int(raw)
            if val > 0:
                attrs[dst_key] = val
    return attrs


class AgenticTelemetryService:
    """Coordinates 3P hash-only session tracking, DP tagging, and OTel spans."""

    def __init__(
        self,
        *,
        block_size: int | None = None,
        replica_id: str | None = None,
        server_token: str | None = None,
        span_log_path: str | None = None,
        session_tracker: SessionTurnTracker | None = None,
        hash_key: bytes | None = None,
        inflight_maxsize: int = _INFLIGHT_REQUESTS_MAXSIZE,
        async_worker: bool = False,
        async_queue_maxsize: int = _ASYNC_QUEUE_MAXSIZE,
        async_max_queued_tokens: int | None = None,
    ) -> None:
        self.replica_id: str = ipc.resolve_replica_id(replica_id)
        self.server_token: str = server_token or ipc.ensure_server_token()
        self.span_log_path: str = (
            span_log_path
            if span_log_path is not None
            else envs.VLLM_TPU_AGENTIC_SPAN_LOG
        )
        self._hash_key: bytes = (
            hash_key if hash_key is not None else secrets.token_bytes(32)
        )

        auto_bs, bs_authoritative = (
            (0, True)
            if (block_size is not None or session_tracker is not None)
            else _detect_vllm_block_size(self.replica_id, self.server_token)
        )
        self._explicit_block_size: bool = (
            block_size is not None
            or session_tracker is not None
            or (auto_bs > 0 and bs_authoritative)
        )
        self._block_size_checked: bool = self._explicit_block_size
        self._last_block_size_check_ts: float = 0.0

        if session_tracker is not None:
            self.session_tracker: SessionTurnTracker | None = session_tracker
        elif block_size is not None:
            self.session_tracker = SessionTurnTracker(
                block_size=block_size, hash_key=self._hash_key
            )
        elif auto_bs > 0:
            self.session_tracker = SessionTurnTracker(
                block_size=auto_bs, hash_key=self._hash_key
            )
        else:
            self.session_tracker = None

        self._inflight: BoundedLRU[str, _InFlightRequestState] = BoundedLRU(
            inflight_maxsize
        )
        self._req_dp_ranks: BoundedLRU[str, int] = BoundedLRU(inflight_maxsize)
        self._known_dp_ranks: BoundedLRU[str, int] = BoundedLRU(inflight_maxsize)
        self._dp_rank_lock = threading.Lock()
        self._seen_nonzero_dp_rank: bool = False
        self._async_worker: bool = bool(async_worker)
        self._async_queue_maxsize: int = max(1, int(async_queue_maxsize))
        self._explicit_max_queued_tokens: bool = async_max_queued_tokens is not None
        self._async_max_queued_tokens: int = max(
            1,
            int(async_max_queued_tokens)
            if async_max_queued_tokens is not None
            else _resolve_default_max_queued_tokens(),
        )
        self._async_queue: (
            queue.Queue[tuple[Callable[[], Any], int, str | None, int] | None] | None
        ) = None
        self._worker_thread: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._queue_budget_lock = threading.Lock()
        self._async_seq: int = 0
        self._current_worker_seq: int | None = None
        self._queued_tokens: int = 0
        self._queued_req_refs: dict[str, tuple[int, int]] = {}
        self._pending_drops: list[tuple[str, int | None, str | None, int]] = []
        self._dropped_by_reason: dict[str, int] = {}
        self.dropped_async_events: int = 0
        self.deferred_async_events: int = 0

    @property
    def is_async(self) -> bool:
        """Whether OutputProcessor hooks offload telemetry onto a background thread."""
        return self._async_worker

    def hash_session_id(self, value: str) -> str:
        """Return a keyed non-reversible digest of a customer session ID."""
        if self.session_tracker is not None:
            return self.session_tracker.hash_identifier(value)
        h = hashlib.blake2b(digest_size=12, key=self._hash_key)
        h.update(_DOMAIN_SESSION_ID)
        h.update(value.encode("utf-8"))
        return h.hexdigest()

    def dropped_counts_snapshot(self) -> dict[str, int]:
        """Return a snapshot of dropped/deferred async telemetry counts by reason."""
        with self._queue_budget_lock:
            return dict(self._dropped_by_reason)

    def record_request_dp_rank(self, request_id: str | None, dp_rank: int) -> None:
        """Record the DP engine rank serving ``request_id``."""
        if not request_id:
            return
        rank = max(0, int(dp_rank))
        if rank > 0:
            self._seen_nonzero_dp_rank = True
        with self._dp_rank_lock:
            self._req_dp_ranks.put(request_id, rank)
            self._known_dp_ranks.put(request_id, rank)

    def record_outputs_dp_rank(self, engine_core_outputs: Any) -> None:
        """Record ``outputs.engine_index`` on prefill/finish when DP > 1 is active.

        Skips locking completely on single-DP (rank 0) servers and on
        steady-state decode steps whose ``request_id`` already recorded its
        rank at prefill.
        """
        engine_idx = getattr(engine_core_outputs, "engine_index", None)
        if not isinstance(engine_idx, int):
            return
        rank = max(0, engine_idx)
        if rank == 0 and not self._seen_nonzero_dp_rank:
            return
        items = getattr(engine_core_outputs, "outputs", None)
        if not items:
            return
        if rank > 0:
            self._seen_nonzero_dp_rank = True
        pending: list[str] = []
        for out in items:
            req_id = getattr(out, "request_id", None)
            if not req_id:
                continue
            rid = str(req_id)
            if (
                getattr(out, "finish_reason", None) is not None
                or self._known_dp_ranks.peek(rid) != rank
            ):
                pending.append(rid)
        if not pending:
            return
        with self._dp_rank_lock:
            for rid in pending:
                self._req_dp_ranks.put(rid, rank)
                self._known_dp_ranks.put(rid, rank)

    def lookup_request_dp_rank(
        self, request_id: str | None, *, pop: bool = False
    ) -> int | None:
        if not request_id:
            return None
        with self._dp_rank_lock:
            if pop:
                return self._req_dp_ranks.pop(request_id)
            return self._req_dp_ranks.peek(request_id)

    def _resolve_dp_rank(self, req_state: Any, engine_core_output: Any) -> int:
        for obj, attr in (
            (engine_core_output, "dp_rank"),
            (engine_core_output, "engine_index"),
        ):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val >= 0:
                return val
        req_id = _extract_request_id(req_state, engine_core_output)
        recorded = self.lookup_request_dp_rank(req_id)
        if recorded is not None:
            return recorded
        for attr in ("_agentic_dp_rank", "data_parallel_rank"):
            val = getattr(req_state, attr, None)
            if isinstance(val, int) and val >= 0:
                return val
        if _DETECTED_DP_RANK is not None and _DETECTED_DP_RANK >= 0:
            return _DETECTED_DP_RANK
        return 0

    def _release_queued_tokens(self, token_cost: int, charge_key: str | None) -> None:
        if token_cost <= 0 and charge_key is None:
            return
        with self._queue_budget_lock:
            if charge_key is not None:
                entry = self._queued_req_refs.get(charge_key)
                if entry is not None:
                    charged, refs = entry
                    if refs <= 1:
                        del self._queued_req_refs[charge_key]
                        self._queued_tokens = max(0, self._queued_tokens - charged)
                    else:
                        self._queued_req_refs[charge_key] = (charged, refs - 1)
            elif token_cost > 0:
                self._queued_tokens = max(0, self._queued_tokens - token_cost)

    def _ensure_worker(
        self,
    ) -> queue.Queue[tuple[Callable[[], Any], int, str | None, int] | None]:
        q = self._async_queue
        if (
            q is not None
            and self._worker_thread is not None
            and self._worker_thread.is_alive()
        ):
            return q
        with self._worker_lock:
            if (
                self._async_queue is None
                or self._worker_thread is None
                or not self._worker_thread.is_alive()
            ):
                q = queue.Queue(maxsize=self._async_queue_maxsize)
                self._async_queue = q

                def _run_worker(
                    work_q: queue.Queue[
                        tuple[Callable[[], Any], int, str | None, int] | None
                    ],
                ) -> None:
                    while True:
                        item = work_q.get()
                        if item is None:
                            work_q.task_done()
                            return
                        task, token_cost, charge_key, task_seq = item
                        self._current_worker_seq = task_seq
                        try:
                            task()
                        except Exception as exc:
                            logger.warning_once(
                                "Agentic telemetry async worker task failed: %s", exc
                            )
                        finally:
                            self._current_worker_seq = None
                            self._release_queued_tokens(token_cost, charge_key)
                            work_q.task_done()

                t = threading.Thread(
                    target=_run_worker,
                    args=(q,),
                    name="vllm-tpu-agentic-telemetry",
                    daemon=True,
                )
                t.start()
                self._worker_thread = t
            return self._async_queue

    def _record_async_drop(
        self,
        *,
        reason: str,
        tracker_session_id: str | None = None,
        turn_id: int | None = None,
        request_id: str | None = None,
        deferrable: bool = False,
    ) -> None:
        metric_reason = "prefill_deferred" if deferrable else reason
        pending_drops_full = False
        with self._queue_budget_lock:
            self._dropped_by_reason[metric_reason] = (
                self._dropped_by_reason.get(metric_reason, 0) + 1
            )
            if deferrable:
                self.deferred_async_events += 1
                total = self.deferred_async_events
            else:
                self.dropped_async_events += 1
                total = self.dropped_async_events
                if tracker_session_id:
                    if len(self._pending_drops) < _DROPPED_SESSIONS_MAXSIZE:
                        self._async_seq += 1
                        drop_seq = self._async_seq
                        self._pending_drops.append(
                            (tracker_session_id, turn_id, request_id, drop_seq)
                        )
                    else:
                        pending_drops_full = True
        if pending_drops_full:
            logger.warning_once(
                "Agentic telemetry pending-drop marker buffer reached capacity (%d); "
                "additional dropped sessions will not emit attribution_degraded.",
                _DROPPED_SESSIONS_MAXSIZE,
            )
        if total == 1 or total % 100 == 0:
            action = "deferred" if deferrable else "dropped"
            logger.warning(
                "Agentic telemetry async event %s (%s; total=%d, "
                "queue_maxsize=%d, max_queued_tokens=%d).",
                action,
                metric_reason,
                total,
                self._async_queue_maxsize,
                self._async_max_queued_tokens,
            )

    def _consume_dropped_sessions(
        self,
        *,
        current_req_id: str | None = None,
        task_seq: int | None = None,
    ) -> None:
        """Apply dropped-turn markers that occurred before the active worker task.

        Drops with ``drop_seq >= effective_seq`` (or matching ``current_req_id``)
        remain pending until a task enqueued strictly after the drop runs, so a
        dropped finish never degrades its own earlier-queued prefill even when
        ``turn_id`` is unset and another request's task runs in between.
        """
        if self.session_tracker is None or not self._pending_drops:
            return
        effective_seq = self._current_worker_seq if task_seq is None else task_seq
        with self._queue_budget_lock:
            if not self._pending_drops:
                return
            apply: list[tuple[str, int | None]] = []
            keep: list[tuple[str, int | None, str | None, int]] = []
            for sid, tid, drop_req_id, drop_seq in self._pending_drops:
                if (effective_seq is not None and drop_seq >= effective_seq) or (
                    current_req_id is not None
                    and drop_req_id is not None
                    and drop_req_id == current_req_id
                ):
                    keep.append((sid, tid, drop_req_id, drop_seq))
                else:
                    apply.append((sid, tid))
            self._pending_drops = keep
        for sid, tid in apply:
            self.session_tracker.mark_turn_dropped(sid, tid)

    def _enqueue_async(
        self,
        task: Callable[[], Any],
        *,
        token_cost: int = 0,
        request_id: str | None = None,
        drop_request_id: str | None = None,
        tracker_session_id: str | None = None,
        turn_id: int | None = None,
        deferrable: bool = False,
    ) -> bool:
        """Submit ``task`` without blocking; cap queue count and per-request tokens."""
        cost = max(0, token_cost)
        charge_key = request_id if (request_id and cost > 0) else None
        task_seq = 0
        with self._queue_budget_lock:
            if cost > 0:
                if charge_key is not None and charge_key in self._queued_req_refs:
                    charged, refs = self._queued_req_refs[charge_key]
                    self._queued_req_refs[charge_key] = (charged, refs + 1)
                    over_budget = False
                elif (
                    self._queued_tokens > 0
                    and (self._queued_tokens + cost) > self._async_max_queued_tokens
                ):
                    over_budget = True
                else:
                    self._queued_tokens += cost
                    if charge_key is not None:
                        self._queued_req_refs[charge_key] = (cost, 1)
                    over_budget = False
            else:
                over_budget = False
            if not over_budget:
                self._async_seq += 1
                task_seq = self._async_seq
        if over_budget:
            self._record_async_drop(
                reason="token_budget",
                tracker_session_id=tracker_session_id,
                turn_id=turn_id,
                request_id=drop_request_id or request_id,
                deferrable=deferrable,
            )
            return False
        q = self._ensure_worker()
        try:
            q.put_nowait((task, cost, charge_key, task_seq))
            return True
        except queue.Full:
            self._release_queued_tokens(cost, charge_key)
            self._record_async_drop(
                reason="queue_full",
                tracker_session_id=tracker_session_id,
                turn_id=turn_id,
                request_id=drop_request_id or request_id,
                deferrable=deferrable,
            )
            return False

    def flush_async(self, timeout: float = 5.0) -> bool:
        """Wait for all currently queued async telemetry tasks to complete."""
        q = self._async_queue
        if (
            q is None
            or self._worker_thread is None
            or not self._worker_thread.is_alive()
        ):
            return True
        done = threading.Event()
        with self._queue_budget_lock:
            self._async_seq += 1
            fence_seq = self._async_seq

        def _fence() -> None:
            self._consume_dropped_sessions(task_seq=fence_seq)
            done.set()

        try:
            q.put((_fence, 0, None, fence_seq), timeout=timeout)
        except queue.Full:
            return False
        return done.wait(timeout=timeout)

    def shutdown_async(self, timeout: float = 2.0) -> None:
        """Stop the background telemetry worker thread if running."""
        with self._worker_lock:
            q = self._async_queue
            t = self._worker_thread
            self._async_queue = None
            self._worker_thread = None
        if q is not None and t is not None and t.is_alive():
            with contextlib.suppress(queue.Full):
                q.put(None, timeout=timeout)
            t.join(timeout=timeout)

    def _snapshot_prefill_inputs(
        self, req_state: Any, engine_core_output: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        hdrs = _resolve_trace_headers(req_state, engine_core_output)
        hdrs_copy = dict(hdrs) if hdrs else None
        req_id = _extract_request_id(req_state, engine_core_output)
        num_cached = _resolve_num_cached_tokens(req_state, engine_core_output)
        ext_cached = _resolve_num_external_cached_tokens(req_state, engine_core_output)
        dp_rank = self._resolve_dp_rank(req_state, engine_core_output)
        prompt_ids, prompt_len, prompt_copied = _snapshot_prompt_token_ids(req_state)
        snap_req = SimpleNamespace(
            request_id=req_id,
            prompt_token_ids=prompt_ids,
            _agentic_prompt_len=prompt_len,
            _agentic_prompt_copied=prompt_copied,
            num_cached_tokens=num_cached,
            trace_headers=hdrs_copy,
            lora_name=getattr(req_state, "lora_name", None),
            _agentic_cache_salt=getattr(req_state, "_agentic_cache_salt", None),
            _agentic_external_cached_tokens=ext_cached,
            _agentic_dp_rank=dp_rank,
        )
        snap_out = SimpleNamespace(
            request_id=req_id,
            dp_rank=dp_rank,
            num_cached_tokens=num_cached,
            num_external_computed_tokens=ext_cached,
            prefill_stats=SimpleNamespace(
                num_cached_tokens=num_cached,
                num_external_cached_tokens=ext_cached,
            ),
            trace_headers=hdrs_copy,
        )
        return snap_req, snap_out

    def _snapshot_finish_inputs(
        self, req_state: Any, engine_core_output: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        hdrs = _resolve_trace_headers(req_state, engine_core_output)
        hdrs_copy = dict(hdrs) if hdrs else None
        req_id = _extract_request_id(req_state, engine_core_output)
        num_cached = _resolve_num_cached_tokens(req_state, engine_core_output)
        ext_cached = _resolve_num_external_cached_tokens(req_state, engine_core_output)
        dp_rank = self._resolve_dp_rank(req_state, engine_core_output)
        out_tokens = tuple(_extract_output_token_ids(req_state, engine_core_output))
        kv_params = getattr(engine_core_output, "kv_transfer_params", None)
        kv_params_copy = dict(kv_params) if isinstance(kv_params, Mapping) else None
        raw_recall = getattr(req_state, "_agentic_recall_telemetry", None)
        if raw_recall is None and kv_params_copy is not None:
            embedded = kv_params_copy.pop(RECALL_TELEMETRY_PARAM_KEY, None)
            if isinstance(embedded, Mapping):
                raw_recall = embedded
        recall_copy = dict(raw_recall) if isinstance(raw_recall, Mapping) else None
        raw_stats = getattr(req_state, "stats", None)
        stats_copy = (
            SimpleNamespace(
                first_token_latency=getattr(raw_stats, "first_token_latency", None),
                scheduled_ts=getattr(raw_stats, "scheduled_ts", 0.0),
                queued_ts=getattr(raw_stats, "queued_ts", 0.0),
                first_token_ts=getattr(raw_stats, "first_token_ts", 0.0),
                last_token_ts=getattr(raw_stats, "last_token_ts", 0.0),
            )
            if raw_stats is not None and self.span_log_path
            else None
        )
        prompt_ids, prompt_len, prompt_copied = _snapshot_prompt_token_ids(req_state)
        snap_req = SimpleNamespace(
            request_id=req_id,
            external_req_id=getattr(req_state, "external_req_id", None),
            prompt_token_ids=prompt_ids,
            _agentic_prompt_len=prompt_len,
            _agentic_prompt_copied=prompt_copied,
            num_cached_tokens=num_cached,
            trace_headers=hdrs_copy,
            lora_name=getattr(req_state, "lora_name", None),
            _agentic_cache_salt=getattr(req_state, "_agentic_cache_salt", None),
            detokenizer=SimpleNamespace(output_token_ids=out_tokens),
            stats=stats_copy,
            _agentic_external_cached_tokens=ext_cached,
            _agentic_dp_rank=dp_rank,
            _agentic_recall_telemetry=recall_copy,
        )
        snap_out = SimpleNamespace(
            request_id=req_id,
            dp_rank=dp_rank,
            num_cached_tokens=num_cached,
            num_external_computed_tokens=ext_cached,
            prefill_stats=SimpleNamespace(
                num_cached_tokens=num_cached,
                num_external_cached_tokens=ext_cached,
            ),
            new_token_ids=out_tokens,
            kv_transfer_params=kv_params_copy,
            trace_headers=hdrs_copy,
        )
        return snap_req, snap_out

    def enqueue_prefill_output(self, req_state: Any, engine_core_output: Any) -> bool:
        """Schedule `on_prefill_output` off the event loop when async is enabled."""
        snap_req, snap_out = self._snapshot_prefill_inputs(
            req_state, engine_core_output
        )
        charge_req_id = (
            None if snap_req._agentic_prompt_copied else (snap_req.request_id or None)
        )
        return self._enqueue_async(
            lambda: self.on_prefill_output(snap_req, snap_out),
            token_cost=snap_req._agentic_prompt_len,
            request_id=charge_req_id,
            drop_request_id=snap_req.request_id or None,
            deferrable=True,
        )

    def enqueue_request_finished(
        self,
        req_state: Any,
        engine_core_output: Any,
        *,
        emit_span_log: bool = False,
    ) -> bool:
        """Schedule turn finalization off the event loop when async is enabled."""
        snap_req, snap_out = self._snapshot_finish_inputs(req_state, engine_core_output)
        sid, _, turn_id = extract_agent_headers(snap_req.trace_headers)
        tracker_sid = _scoped_session_id(sid, snap_req._agentic_dp_rank)
        token_cost = snap_req._agentic_prompt_len
        charge_req_id = (
            None if snap_req._agentic_prompt_copied else (snap_req.request_id or None)
        )
        if emit_span_log:
            return self._enqueue_async(
                lambda: self.build_span_attributes(snap_req, snap_out),
                token_cost=token_cost,
                request_id=charge_req_id,
                drop_request_id=snap_req.request_id or None,
                tracker_session_id=tracker_sid,
                turn_id=turn_id,
            )
        return self._enqueue_async(
            lambda: self.on_request_finished(snap_req, snap_out),
            token_cost=token_cost,
            request_id=charge_req_id,
            drop_request_id=snap_req.request_id or None,
            tracker_session_id=tracker_sid,
            turn_id=turn_id,
        )

    def enqueue_discard_request(self, request_id: str | None) -> bool:
        """Schedule aborted/errored request cleanup off the event loop."""
        if not request_id:
            return True
        return self._enqueue_async(lambda: self.discard_request(request_id))

    def set_block_size(self, block_size: int, *, authoritative: bool = True) -> None:
        """Update tracked KV block size (runs on worker thread when async)."""
        if block_size <= 0:
            return
        if not authoritative and self._explicit_block_size:
            return
        if self.session_tracker is None:
            self.session_tracker = SessionTurnTracker(
                block_size=block_size, hash_key=self._hash_key
            )
        else:
            self.session_tracker.set_block_size(block_size)
        if authoritative:
            self._explicit_block_size = True
            self._block_size_checked = True

    def enqueue_set_block_size(
        self, block_size: int, *, authoritative: bool = True
    ) -> bool:
        """Schedule a thread-safe block size update onto the background worker."""
        if block_size <= 0:
            return True
        return self._enqueue_async(
            lambda: self.set_block_size(block_size, authoritative=authoritative)
        )

    def discard_request(self, request_id: str | None) -> None:
        """Drop in-flight bookkeeping for an aborted or rejected request."""
        if not request_id:
            return
        self.lookup_request_dp_rank(request_id, pop=True)
        inflight = self._inflight.pop(request_id)
        if (
            inflight is not None
            and inflight.tracker_session_id
            and self.session_tracker is not None
        ):
            self.session_tracker.discard_inflight(inflight.tracker_session_id)

    def _maybe_sync_vllm_block_size(self) -> None:
        """Auto-detect ``cache_config.block_size`` and ``max_model_len`` from IPC."""
        need_max_len = (
            not self._explicit_max_queued_tokens and _DETECTED_MAX_MODEL_LEN <= 0
        )
        if self._explicit_block_size and not need_max_len:
            return
        now = time.monotonic()
        if (
            self._block_size_checked
            and (now - self._last_block_size_check_ts) < _BLOCK_SIZE_RETRY_INTERVAL_S
        ):
            return
        self._block_size_checked = True
        self._last_block_size_check_ts = now
        if self._explicit_block_size:
            _read_published_block_size(self.replica_id, self.server_token)
            if _DETECTED_MAX_MODEL_LEN > 0:
                with self._queue_budget_lock:
                    self._async_max_queued_tokens = _resolve_default_max_queued_tokens()
            return
        resolved, authoritative = _detect_vllm_block_size(
            self.replica_id, self.server_token
        )
        if not self._explicit_max_queued_tokens and _DETECTED_MAX_MODEL_LEN > 0:
            with self._queue_budget_lock:
                self._async_max_queued_tokens = _resolve_default_max_queued_tokens()
        if resolved > 0:
            self.set_block_size(resolved, authoritative=authoritative)
            return
        if self.session_tracker is None:
            logger.warning_once(
                "Agentic telemetry could not detect vLLM cache_config.block_size; "
                "emitting per-request cache counts only until executor publishes it "
                "(or set VLLM_TPU_AGENTIC_BLOCK_SIZE)."
            )

    def on_prefill_output(
        self,
        req_state: Any,
        engine_core_output: Any,
    ) -> TokenBreakdown:
        """Classify prefill tokens on the first output step of a request."""
        req_id = _extract_request_id(req_state, engine_core_output)
        ext_cached = _resolve_num_external_cached_tokens(req_state, engine_core_output)
        dp_rank = self._resolve_dp_rank(req_state, engine_core_output)
        inflight = self._inflight.get(req_id) if req_id else None
        if ext_cached > 0:
            if req_id:
                if inflight is None:
                    inflight = _InFlightRequestState(dp_rank=dp_rank)
                    self._inflight.put(req_id, inflight)
                inflight.external_tokens = ext_cached
            with contextlib.suppress(AttributeError):
                req_state._agentic_external_cached_tokens = ext_cached
        if inflight is not None and inflight.breakdown is not None:
            return inflight.breakdown

        self._maybe_sync_vllm_block_size()
        self._consume_dropped_sessions(current_req_id=req_id or None)

        session_id, parent_session_id, turn_id = extract_agent_headers(
            _resolve_trace_headers(req_state, engine_core_output)
        )
        tracker_sid = _scoped_session_id(session_id, dp_rank)
        tracker_parent_sid = _scoped_session_id(parent_session_id, dp_rank)
        prompt_token_ids = _resolve_prompt_token_ids(req_state)
        num_cached = _resolve_num_cached_tokens(req_state, engine_core_output)
        cache_key = _resolve_cache_key(req_state)

        if self.session_tracker is None:
            total = len(prompt_token_ids)
            hit = min(max(int(num_cached), 0), total)
            breakdown = TokenBreakdown(
                cache_hit=hit,
                uncached_tokens=total - hit,
                session_attribution_available=False,
            )
        else:
            breakdown = self.session_tracker.classify_prefill(
                prompt_token_ids,
                num_cached,
                session_id=tracker_sid,
                turn_id=turn_id,
                parent_session_id=tracker_parent_sid,
                cache_key=cache_key,
            )

        if req_id:
            if inflight is None:
                inflight = _InFlightRequestState()
            inflight.tracker_session_id = tracker_sid
            inflight.breakdown = breakdown
            inflight.dp_rank = dp_rank
            self._inflight.put(req_id, inflight)
        return breakdown

    def on_request_finished(
        self, req_state: Any, engine_core_output: Any
    ) -> TokenBreakdown:
        """Finalize request state and persist hash-only session history."""
        req_id = _extract_request_id(req_state, engine_core_output)
        self._consume_dropped_sessions(current_req_id=req_id or None)
        inflight = self._inflight.pop(req_id) if req_id else None
        breakdown = inflight.breakdown if inflight is not None else None
        dp_rank = (
            inflight.dp_rank
            if inflight is not None
            else self._resolve_dp_rank(req_state, engine_core_output)
        )
        if breakdown is None:
            breakdown = self.on_prefill_output(req_state, engine_core_output)
            if req_id:
                popped = self._inflight.pop(req_id)
                if popped is not None:
                    dp_rank = popped.dp_rank
        self.lookup_request_dp_rank(req_id, pop=True)

        if self.session_tracker is not None:
            session_id, _, turn_id = extract_agent_headers(
                _resolve_trace_headers(req_state, engine_core_output)
            )
            tracker_sid = _scoped_session_id(session_id, dp_rank)
            if tracker_sid:
                prompt_token_ids = _resolve_prompt_token_ids(req_state)
                output_token_ids = _extract_output_token_ids(
                    req_state, engine_core_output
                )
                self.session_tracker.record_turn_completion(
                    tracker_sid,
                    prompt_token_ids,
                    output_token_ids,
                    turn_id=turn_id,
                    cache_key=_resolve_cache_key(req_state),
                )
        return breakdown

    def build_span_attributes(
        self,
        req_state: Any,
        engine_core_output: Any,
    ) -> dict[str, Any]:
        """Build 3P-safe agentic OTel span attributes for a completed request."""
        req_id = _extract_request_id(req_state, engine_core_output)
        prior_inflight = self._inflight.peek(req_id) if req_id else None
        ext_computed = prior_inflight.external_tokens if prior_inflight else 0
        if not ext_computed:
            ext_computed = _resolve_num_external_cached_tokens(
                req_state, engine_core_output
            )
        dp_rank = (
            prior_inflight.dp_rank
            if prior_inflight is not None
            else self._resolve_dp_rank(req_state, engine_core_output)
        )

        breakdown = self.on_request_finished(req_state, engine_core_output)

        attrs: dict[str, Any] = dict(breakdown.to_span_attributes())
        attrs["gen_ai.server.replica_id"] = self.replica_id
        attrs["vllm.server.dp_rank"] = dp_rank

        session_id, parent_session_id, turn_id = extract_agent_headers(
            _resolve_trace_headers(req_state, engine_core_output)
        )
        if session_id:
            attrs["gen_ai.session.id"] = self.hash_session_id(session_id)
        if turn_id is not None:
            attrs["gen_ai.session.turn_id"] = turn_id
        if parent_session_id:
            attrs["gen_ai.session.parent_id"] = self.hash_session_id(parent_session_id)

        kv_attrs = extract_kv_transfer_attributes(
            kv_transfer_params=getattr(engine_core_output, "kv_transfer_params", None),
            recall_telemetry=getattr(req_state, "_agentic_recall_telemetry", None),
            num_external_computed_tokens=ext_computed,
        )
        attrs.update(kv_attrs)
        if self.span_log_path:
            self._append_span_log(attrs, req_state, engine_core_output, breakdown)
        return attrs

    def _append_span_log(
        self,
        attrs: Mapping[str, Any],
        req_state: Any,
        engine_core_output: Any,
        breakdown: TokenBreakdown,
    ) -> None:
        log_record: dict[str, Any] = dict(attrs)
        trace_hdrs = _resolve_trace_headers(req_state, engine_core_output) or {}
        lowered_hdrs = {k.lower(): v for k, v in trace_hdrs.items() if v is not None}
        if "traceparent" in lowered_hdrs:
            log_record.setdefault("traceparent", lowered_hdrs["traceparent"])
        prompt_token_ids = _resolve_prompt_token_ids(req_state)
        output_token_ids = _extract_output_token_ids(req_state, engine_core_output)
        log_record.setdefault(
            "gen_ai.usage.prompt_tokens",
            len(prompt_token_ids) or breakdown.total_tokens,
        )
        log_record.setdefault("gen_ai.usage.completion_tokens", len(output_token_ids))
        ext_req_id = getattr(req_state, "external_req_id", None) or getattr(
            req_state, "request_id", None
        )
        if ext_req_id:
            log_record.setdefault("gen_ai.request.id", ext_req_id)
        stats = getattr(req_state, "stats", None)
        if stats is not None:
            ttft = getattr(stats, "first_token_latency", None)
            if isinstance(ttft, (int, float)):
                log_record.setdefault(
                    "gen_ai.latency.time_to_first_token", round(float(ttft), 6)
                )
            scheduled_ts = getattr(stats, "scheduled_ts", 0.0) or 0.0
            queued_ts = getattr(stats, "queued_ts", 0.0) or 0.0
            first_token_ts = getattr(stats, "first_token_ts", 0.0) or 0.0
            last_token_ts = getattr(stats, "last_token_ts", 0.0) or 0.0
            if scheduled_ts > 0 and queued_ts > 0:
                log_record.setdefault(
                    "gen_ai.latency.time_in_queue",
                    round(max(0.0, float(scheduled_ts - queued_ts)), 6),
                )
            if first_token_ts > 0 and scheduled_ts > 0:
                log_record.setdefault(
                    "gen_ai.latency.time_in_model_prefill",
                    round(max(0.0, float(first_token_ts - scheduled_ts)), 6),
                )
            if last_token_ts > 0 and first_token_ts > 0:
                decode_sec = max(0.0, float(last_token_ts - first_token_ts))
                log_record.setdefault(
                    "gen_ai.latency.time_in_model_decode",
                    round(decode_sec, 6),
                )
                if isinstance(ttft, (int, float)) and ttft > 0:
                    log_record.setdefault(
                        "gen_ai.latency.e2e",
                        round(float(ttft) + decode_sec, 6),
                    )
        try:
            with open(self.span_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_record, sort_keys=True) + "\n")
        except OSError as exc:
            logger.warning_once(
                "Failed to write agentic span log to %s: %s", self.span_log_path, exc
            )


class _AgenticDropMetricsCollector:
    """Prometheus custom collector for dropped/deferred async telemetry events."""

    def __init__(self, service: AgenticTelemetryService | None = None) -> None:
        self._service = service

    def describe(self):
        return []

    def collect(self):
        from prometheus_client.core import CounterMetricFamily

        svc = self._service if self._service is not None else _SERVICE
        metric = CounterMetricFamily(
            "vllm:agentic_telemetry_dropped_events",
            "Agentic telemetry async events dropped or deferred due to queue limits",
            labels=["replica_id", "reason"],
        )
        if svc is not None:
            rep = svc.replica_id
            for reason, count in sorted(svc.dropped_counts_snapshot().items()):
                metric.add_metric([rep, reason], float(count))
        yield metric


_REGISTERED_DROP_REGISTRIES: weakref.WeakSet[Any] = weakref.WeakSet()


def register_agentic_drop_collector(
    registry: Any = None,
    *,
    service: AgenticTelemetryService | None = None,
    mp_collector_cls: Any = None,
) -> None:
    """Register the async drop-counter collector on a Prometheus registry."""
    try:
        from prometheus_client import REGISTRY
    except ImportError:
        return

    target_registry: Any = REGISTRY if registry is None else registry
    if target_registry not in _REGISTERED_DROP_REGISTRIES:
        try:
            target_registry.register(_AgenticDropMetricsCollector(service=service))
            _REGISTERED_DROP_REGISTRIES.add(target_registry)
        except ValueError:
            _REGISTERED_DROP_REGISTRIES.add(target_registry)

    if mp_collector_cls is None:
        if registry is not None:
            return
        try:
            from prometheus_client.multiprocess import (
                MultiProcessCollector as mp_collector_cls,
            )
        except ImportError:
            return

    if getattr(mp_collector_cls, "_agentic_drop_mp_patched", False):
        return
    orig_collect = mp_collector_cls.collect

    @functools.wraps(orig_collect)
    def _wrapped_mp_collect(self: Any):
        yield from orig_collect(self)
        yield from _AgenticDropMetricsCollector(service=service).collect()

    mp_collector_cls.collect = _wrapped_mp_collect
    mp_collector_cls._agentic_drop_mp_patched = True


_SERVICE: AgenticTelemetryService | None = None


def get_telemetry_service() -> AgenticTelemetryService:
    """Return the process-local ``AgenticTelemetryService`` singleton."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = AgenticTelemetryService(async_worker=True)
    return _SERVICE


def reset_telemetry_service(
    service: AgenticTelemetryService | None = None,
) -> AgenticTelemetryService:
    """Reset or replace the process-local telemetry service (for testing)."""
    global _SERVICE, _DETECTED_VLLM_BLOCK_SIZE, _DETECTED_MAX_MODEL_LEN
    global _DETECTED_DP_RANK
    if _SERVICE is not None and _SERVICE is not service:
        _SERVICE.shutdown_async()
    _cleanup_published_block_size_file()
    _DETECTED_VLLM_BLOCK_SIZE = None
    _DETECTED_MAX_MODEL_LEN = 0
    _DETECTED_DP_RANK = None
    _SERVICE = service if service is not None else AgenticTelemetryService()
    return _SERVICE


def patch_trace_headers(
    tracing_utils_mod: Any = None,
    *,
    refresh_consumers: bool | None = None,
) -> None:
    """Extend ``vllm.tracing.utils.TRACE_HEADERS`` and refresh consumer bindings."""
    should_refresh = (
        (tracing_utils_mod is None) if refresh_consumers is None else refresh_consumers
    )
    if tracing_utils_mod is None:
        from vllm.tracing import utils as tracing_utils_mod

    headers: list[str] = tracing_utils_mod.TRACE_HEADERS
    for hdr in AGENT_TRACE_HEADERS:
        if hdr not in headers:
            headers.append(hdr)

    if not getattr(tracing_utils_mod, "_tpu_agentic_trace_patch", False):
        orig_contains = getattr(tracing_utils_mod, "contains_trace_headers", None)
        orig_extract = getattr(tracing_utils_mod, "extract_trace_headers", None)

        def _wrapped_contains_trace_headers(raw_headers: Mapping[str, str]) -> bool:
            lowered = {k.lower(): v for k, v in raw_headers.items()}
            matched = (
                bool(orig_contains(lowered))
                if callable(orig_contains)
                else any(h.lower() in lowered for h in tracing_utils_mod.TRACE_HEADERS)
            )
            if not matched:
                _ACTIVE_TRACE_HEADERS.set(None)
            return matched

        def _wrapped_extract_trace_headers(
            raw_headers: Mapping[str, str],
        ) -> Mapping[str, str]:
            lowered = {k.lower(): v for k, v in raw_headers.items()}
            extracted = (
                dict(orig_extract(lowered))
                if callable(orig_extract)
                else {
                    h: lowered[h.lower()]
                    for h in tracing_utils_mod.TRACE_HEADERS
                    if h.lower() in lowered
                }
            )
            _ACTIVE_TRACE_HEADERS.set(dict(extracted) if extracted else None)
            return extracted

        if callable(orig_contains):
            _wrapped_contains_trace_headers = functools.wraps(orig_contains)(
                _wrapped_contains_trace_headers
            )
            tracing_utils_mod.contains_trace_headers = _wrapped_contains_trace_headers
        if callable(orig_extract):
            _wrapped_extract_trace_headers = functools.wraps(orig_extract)(
                _wrapped_extract_trace_headers
            )
            tracing_utils_mod.extract_trace_headers = _wrapped_extract_trace_headers
        tracing_utils_mod._agentic_contains_fn = _wrapped_contains_trace_headers
        tracing_utils_mod._agentic_extract_fn = _wrapped_extract_trace_headers
        tracing_utils_mod._tpu_agentic_trace_patch = True

    if not should_refresh:
        return

    contains_fn = getattr(tracing_utils_mod, "_agentic_contains_fn", None)
    extract_fn = getattr(tracing_utils_mod, "_agentic_extract_fn", None)
    for mod_name in _TRACING_CONSUMER_MODULES:
        mod: Any = sys.modules.get(mod_name)
        if mod is not None:
            if contains_fn is not None and hasattr(mod, "contains_trace_headers"):
                mod.contains_trace_headers = contains_fn
            if extract_fn is not None and hasattr(mod, "extract_trace_headers"):
                mod.extract_trace_headers = extract_fn


def patch_engine_core_client(
    core_client_mod: Any = None,
    service: AgenticTelemetryService | None = None,
) -> None:
    """Wrap EngineCoreClient output readers to capture per-request ``dp_rank``."""
    if core_client_mod is None:
        import vllm.v1.engine.core_client as core_client_mod

    async_cls = getattr(core_client_mod, "AsyncMPClient", None)
    if async_cls is not None and not async_cls.__dict__.get(
        "_tpu_agentic_dp_patch", False
    ):
        orig_get_output_async = getattr(async_cls, "get_output_async", None)
        if callable(orig_get_output_async):

            @functools.wraps(orig_get_output_async)
            async def _wrapped_get_output_async(
                self: Any, *args: Any, **kwargs: Any
            ) -> Any:
                outputs = await orig_get_output_async(self, *args, **kwargs)
                try:
                    svc = service or get_telemetry_service()
                    svc.record_outputs_dp_rank(outputs)
                except Exception as exc:
                    logger.warning_once(
                        "Agentic telemetry DP rank capture failed: %s", exc
                    )
                return outputs

            async_cls.get_output_async = _wrapped_get_output_async
            async_cls._tpu_agentic_dp_patch = True

    for cls_name in ("SyncMPClient", "InprocClient"):
        sync_cls = getattr(core_client_mod, cls_name, None)
        if sync_cls is None or sync_cls.__dict__.get("_tpu_agentic_dp_patch", False):
            continue
        orig_get_output = getattr(sync_cls, "get_output", None)
        if not callable(orig_get_output):
            continue

        def _make_sync_wrapper(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig_fn)
            def _wrapped_get_output(self: Any, *args: Any, **kwargs: Any) -> Any:
                outputs = orig_fn(self, *args, **kwargs)
                try:
                    svc = service or get_telemetry_service()
                    svc.record_outputs_dp_rank(outputs)
                except Exception as exc:
                    logger.warning_once(
                        "Agentic telemetry DP rank capture failed: %s", exc
                    )
                return outputs

            return _wrapped_get_output

        sync_cls.get_output = _make_sync_wrapper(orig_get_output)
        sync_cls._tpu_agentic_dp_patch = True


def patch_recall_telemetry_strip(output_processor_cls: Any = None) -> None:
    """Install a lightweight fail-closed strip wrapper on ``OutputProcessor``.

    Runs unconditionally on API server startup even when
    ``VLLM_TPU_AGENTIC_TELEMETRY=0``, so private ``_tpu_agentic_recall``
    entries attached by an engine with the flag enabled can never leak into
    HTTP ``RequestOutput.kv_transfer_params`` responses.
    """
    if output_processor_cls is None:
        import vllm.v1.engine.output_processor as output_processor_mod

        output_processor_cls = output_processor_mod.OutputProcessor

    if output_processor_cls.__dict__.get("_tpu_agentic_output_patch", False):
        return
    if output_processor_cls.__dict__.get("_tpu_agentic_recall_strip_patch", False):
        return

    orig_process_outputs = output_processor_cls.process_outputs

    @functools.wraps(orig_process_outputs)
    def _strip_recall_process_outputs(
        self: Any,
        engine_core_outputs: list[Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        for out in engine_core_outputs:
            pop_recall_telemetry_from_output(out)
        return orig_process_outputs(self, engine_core_outputs, *args, **kwargs)

    output_processor_cls._tpu_agentic_orig_process_outputs = orig_process_outputs
    output_processor_cls.process_outputs = _strip_recall_process_outputs
    output_processor_cls._tpu_agentic_recall_strip_patch = True


def patch_output_processor(
    output_processor_cls: Any = None,
    output_processor_mod: Any = None,
    service: AgenticTelemetryService | None = None,
) -> None:
    """Wrap ``OutputProcessor`` to classify prefill turns and enrich OTel spans."""
    if output_processor_mod is None:
        import vllm.v1.engine.output_processor as output_processor_mod
    if output_processor_cls is None:
        output_processor_cls = output_processor_mod.OutputProcessor

    if output_processor_cls.__dict__.get("_tpu_agentic_output_patch", False):
        return

    orig_add_request = getattr(output_processor_cls, "add_request", None)
    orig_abort_requests = getattr(output_processor_cls, "abort_requests", None)
    orig_process_outputs = output_processor_cls.__dict__.get(
        "_tpu_agentic_orig_process_outputs", output_processor_cls.process_outputs
    )
    orig_do_tracing = output_processor_cls.do_tracing
    cached_instrument_fn: Any = None
    cached_supports_end_time: bool = False

    if orig_add_request is not None:

        @functools.wraps(orig_add_request)
        def _wrapped_add_request(
            self: Any,
            request: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            try:
                active_hdrs = _ACTIVE_TRACE_HEADERS.get()
                parent_req = args[1] if len(args) > 1 else kwargs.get("parent_req")
                req_idx = (
                    args[2] if len(args) > 2 else int(kwargs.get("request_index", 0))
                )
                if active_hdrs is not None and (
                    parent_req is None
                    or req_idx + 1 >= int(getattr(parent_req, "n", 1) or 1)
                ):
                    _ACTIVE_TRACE_HEADERS.set(None)
                if getattr(request, "trace_headers", None) is None and active_hdrs:
                    with contextlib.suppress(AttributeError):
                        request.trace_headers = dict(active_hdrs)
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry pre-add_request hook failed: %s", exc
                )

            res = orig_add_request(self, request, *args, **kwargs)

            try:
                req_states = getattr(self, "request_states", {})
                req_id = getattr(request, "request_id", None)
                req_state = req_states.get(req_id)
                if req_state is not None:
                    hdrs = getattr(request, "trace_headers", None)
                    if hdrs:
                        with contextlib.suppress(AttributeError):
                            req_state.trace_headers = dict(hdrs)
                    cache_salt = getattr(request, "cache_salt", None)
                    if cache_salt is not None:
                        with contextlib.suppress(AttributeError):
                            req_state._agentic_cache_salt = cache_salt
                    dp_rank = getattr(request, "data_parallel_rank", None)
                    if isinstance(dp_rank, int) and dp_rank >= 0:
                        with contextlib.suppress(AttributeError):
                            req_state._agentic_dp_rank = dp_rank
                        svc = service or get_telemetry_service()
                        svc.record_request_dp_rank(
                            str(req_id) if req_id is not None else None, dp_rank
                        )
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry post-add_request hook failed: %s", exc
                )
            return res

        output_processor_cls.add_request = _wrapped_add_request

    if orig_abort_requests is not None:

        @functools.wraps(orig_abort_requests)
        def _wrapped_abort_requests(
            self: Any,
            request_ids: Iterable[str],
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            aborted = orig_abort_requests(self, request_ids, *args, **kwargs)
            try:
                svc = service or get_telemetry_service()
                for req_id in aborted or ():
                    if svc.is_async:
                        svc.enqueue_discard_request(req_id)
                    else:
                        svc.discard_request(req_id)
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry abort_requests cleanup failed: %s", exc
                )
            return aborted

        output_processor_cls.abort_requests = _wrapped_abort_requests

    @functools.wraps(orig_process_outputs)
    def _wrapped_process_outputs(
        self: Any,
        engine_core_outputs: list[Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Always strip private recall payloads first, outside the telemetry
        # try-block, so an early exception or error output can never leak
        # `_tpu_agentic_recall` into HTTP RequestOutput.kv_transfer_params.
        stripped_recalls: list[tuple[Any, dict[str, Any]]] = []
        for out in engine_core_outputs:
            recall_payload = pop_recall_telemetry_from_output(out)
            if recall_payload is not None:
                stripped_recalls.append((out, recall_payload))

        svc: AgenticTelemetryService | None = None
        candidates_without_tracing: list[tuple[str | None, Any, Any]] = []
        errored_req_ids: list[str] = []
        try:
            svc = service or get_telemetry_service()
            use_async = svc.is_async
            req_states = getattr(self, "request_states", {})
            tracing_enabled = getattr(self, "tracing_enabled", False)

            for out, recall_payload in stripped_recalls:
                req_id = getattr(out, "request_id", None)
                req_state = req_states.get(req_id)
                if req_state is not None:
                    with contextlib.suppress(AttributeError):
                        req_state._agentic_recall_telemetry = recall_payload

            for out in engine_core_outputs:
                req_id = getattr(out, "request_id", None)
                if getattr(out, "error", None) is not None:
                    if req_id:
                        errored_req_ids.append(req_id)
                    continue
                req_state = req_states.get(req_id)
                if req_state is None:
                    continue
                if getattr(req_state, "is_prefilling", False):
                    if use_async:
                        svc.enqueue_prefill_output(req_state, out)
                    else:
                        svc.on_prefill_output(req_state, out)
                if not tracing_enabled:
                    candidates_without_tracing.append((req_id, req_state, out))
        except Exception as exc:
            logger.warning_once(
                "Agentic telemetry pre-process_outputs hook failed: %s", exc
            )

        result = orig_process_outputs(
            self,
            engine_core_outputs,
            *args,
            **kwargs,
        )

        if svc is not None:
            try:
                use_async = svc.is_async
                for req_id in errored_req_ids:
                    if use_async:
                        svc.enqueue_discard_request(req_id)
                    else:
                        svc.discard_request(req_id)
                post_states = getattr(self, "request_states", {})
                for req_id, req_state, out in candidates_without_tracing:
                    finished = getattr(out, "finish_reason", None) is not None or (
                        req_id is not None and req_id not in post_states
                    )
                    if not finished:
                        continue
                    if use_async:
                        svc.enqueue_request_finished(
                            req_state, out, emit_span_log=bool(svc.span_log_path)
                        )
                    elif svc.span_log_path:
                        svc.build_span_attributes(req_state, out)
                    else:
                        svc.on_request_finished(req_state, out)
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry post-process_outputs hook failed: %s", exc
                )

        return result

    @functools.wraps(orig_do_tracing)
    def _wrapped_do_tracing(
        self: Any,
        engine_core_output: Any,
        req_state: Any,
        iteration_stats: Any,
    ) -> None:
        svc: AgenticTelemetryService | None = None
        orig_instrument: Any = None
        try:
            svc = service or get_telemetry_service()
            orig_instrument = getattr(output_processor_mod, "instrument_manual", None)
        except Exception as exc:
            logger.warning_once("Agentic telemetry do_tracing hook failed: %s", exc)

        if svc is not None and svc.is_async and callable(orig_instrument):
            nonlocal cached_instrument_fn, cached_supports_end_time
            captured: list[tuple[str, int, int, dict[str, Any], Any, Any]] = []
            if orig_instrument is not cached_instrument_fn:
                try:
                    cached_supports_end_time = (
                        "end_time" in inspect.signature(orig_instrument).parameters
                    )
                except (TypeError, ValueError):
                    cached_supports_end_time = False
                cached_instrument_fn = orig_instrument
            supports_end_time = cached_supports_end_time

            @functools.wraps(orig_instrument)
            def _capturing_instrument_manual(
                span_name: str,
                start_time: int,
                end_time: int | None = None,
                attributes: dict[str, Any] | None = None,
                context: Any = None,
                kind: Any = None,
            ) -> None:
                captured.append(
                    (
                        span_name,
                        start_time,
                        end_time if end_time is not None else time.time_ns(),
                        dict(attributes or {}),
                        context,
                        kind,
                    )
                )

            output_processor_mod.instrument_manual = _capturing_instrument_manual
            try:
                orig_do_tracing(self, engine_core_output, req_state, iteration_stats)
            finally:
                output_processor_mod.instrument_manual = orig_instrument

            if not captured:
                return

            try:
                snap_req, snap_out = svc._snapshot_finish_inputs(
                    req_state, engine_core_output
                )

                def _emit_async_span() -> None:
                    extra: dict[str, Any] = {}
                    try:
                        extra = svc.build_span_attributes(snap_req, snap_out)
                    except Exception as exc:
                        logger.warning_once(
                            "Agentic telemetry async span enrichment failed: %s", exc
                        )
                    for s_name, s_start, s_end, base_attrs, s_ctx, s_kind in captured:
                        merged = dict(base_attrs)
                        if extra:
                            merged.update(extra)
                        if supports_end_time:
                            orig_instrument(
                                span_name=s_name,
                                start_time=s_start,
                                end_time=s_end,
                                attributes=merged,
                                context=s_ctx,
                                kind=s_kind,
                            )
                        else:
                            orig_instrument(
                                span_name=s_name,
                                start_time=s_start,
                                attributes=merged,
                                context=s_ctx,
                                kind=s_kind,
                            )

                sid, _, turn_id = extract_agent_headers(snap_req.trace_headers)
                tracker_sid = _scoped_session_id(sid, snap_req._agentic_dp_rank)
                charge_req_id = (
                    None
                    if snap_req._agentic_prompt_copied
                    else (snap_req.request_id or None)
                )
                if svc._enqueue_async(
                    _emit_async_span,
                    token_cost=snap_req._agentic_prompt_len,
                    request_id=charge_req_id,
                    drop_request_id=snap_req.request_id or None,
                    tracker_session_id=tracker_sid,
                    turn_id=turn_id,
                ):
                    return
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry async do_tracing enqueue failed: %s", exc
                )

            for s_name, s_start, s_end, base_attrs, s_ctx, s_kind in captured:
                if supports_end_time:
                    orig_instrument(
                        span_name=s_name,
                        start_time=s_start,
                        end_time=s_end,
                        attributes=base_attrs,
                        context=s_ctx,
                        kind=s_kind,
                    )
                else:
                    orig_instrument(
                        span_name=s_name,
                        start_time=s_start,
                        attributes=base_attrs,
                        context=s_ctx,
                        kind=s_kind,
                    )
            return

        extra_attrs: dict[str, Any] | None = None
        try:
            if svc is not None:
                extra_attrs = svc.build_span_attributes(req_state, engine_core_output)
        except Exception as exc:
            logger.warning_once("Agentic telemetry do_tracing hook failed: %s", exc)

        if not extra_attrs or not callable(orig_instrument):
            orig_do_tracing(self, engine_core_output, req_state, iteration_stats)
            return

        @functools.wraps(orig_instrument)
        def _enriched_instrument_manual(
            span_name: str,
            start_time: int,
            end_time: int | None = None,
            attributes: dict[str, Any] | None = None,
            context: Any = None,
            kind: Any = None,
        ) -> None:
            merged = dict(attributes or {})
            merged.update(extra_attrs)
            kwargs_out: dict[str, Any] = {
                "span_name": span_name,
                "start_time": start_time,
                "attributes": merged,
                "context": context,
                "kind": kind,
            }
            if end_time is not None:
                kwargs_out["end_time"] = end_time
            return orig_instrument(**kwargs_out)

        output_processor_mod.instrument_manual = _enriched_instrument_manual
        try:
            orig_do_tracing(self, engine_core_output, req_state, iteration_stats)
        finally:
            output_processor_mod.instrument_manual = orig_instrument

    output_processor_cls.process_outputs = _wrapped_process_outputs
    output_processor_cls.do_tracing = _wrapped_do_tracing
    output_processor_cls._tpu_agentic_output_patch = True


def sync_block_size_from_config(vllm_config: Any) -> None:
    """Sync executor-finalized TPU block size, `max_model_len`, and `dp_rank`."""
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        return
    global _DETECTED_VLLM_BLOCK_SIZE, _DETECTED_MAX_MODEL_LEN, _DETECTED_DP_RANK
    try:
        max_len = getattr(
            getattr(vllm_config, "model_config", None), "max_model_len", None
        )
        if isinstance(max_len, int) and max_len > 0:
            _DETECTED_MAX_MODEL_LEN = max_len
            if _SERVICE is not None and not _SERVICE._explicit_max_queued_tokens:
                with _SERVICE._queue_budget_lock:
                    _SERVICE._async_max_queued_tokens = (
                        _resolve_default_max_queued_tokens()
                    )

        pc = getattr(vllm_config, "parallel_config", None)
        if pc is not None:
            dp_idx = getattr(pc, "data_parallel_index", None)
            if isinstance(dp_idx, int) and dp_idx >= 0:
                _DETECTED_DP_RANK = dp_idx
            else:
                dp_r = getattr(pc, "data_parallel_rank", None)
                if isinstance(dp_r, int) and dp_r >= 0:
                    _DETECTED_DP_RANK = dp_r

        effective_bs = resolve_effective_block_size(vllm_config)
        if effective_bs <= 0:
            return

        _DETECTED_VLLM_BLOCK_SIZE = effective_bs
        replica_id = _SERVICE.replica_id if _SERVICE is not None else None
        server_token = _SERVICE.server_token if _SERVICE is not None else None
        _publish_block_size_sync(
            effective_bs,
            replica_id=replica_id,
            server_token=server_token,
            max_model_len=_DETECTED_MAX_MODEL_LEN,
        )
        if _SERVICE is not None and int(envs.VLLM_TPU_AGENTIC_BLOCK_SIZE or 0) <= 0:
            if _SERVICE.is_async:
                _SERVICE.enqueue_set_block_size(effective_bs, authoritative=True)
            else:
                _SERVICE.set_block_size(effective_bs, authoritative=True)
    except Exception as exc:
        logger.warning_once("Agentic telemetry block_size sync hook failed: %s", exc)


def install_agentic_telemetry_patches() -> None:
    """Install or refresh telemetry hooks when ``VLLM_TPU_AGENTIC_TELEMETRY=1``.

    When the flag is off, installs only the lightweight fail-closed strip
    wrapper on ``OutputProcessor.process_outputs`` so private recall wire
    payloads from a differently configured engine can never leak into HTTP
    responses.
    """
    global _PATCHES_LOGGED
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        # Intentional exception to default-off early return: strip private
        # `_tpu_agentic_recall` wire payloads fail-closed if the engine has
        # telemetry enabled while the API server does not.
        try:
            patch_recall_telemetry_strip()
        except ImportError as exc:
            logger.warning_once(
                "Skipping recall strip patch; OutputProcessor unavailable: %s",
                exc,
            )
        return

    ipc.ensure_server_token()
    patch_trace_headers()
    try:
        patch_output_processor()
    except ImportError as exc:
        logger.warning_once(
            "Skipping OutputProcessor telemetry patch; OutputProcessor unavailable: %s",
            exc,
        )
    try:
        patch_engine_core_client()
    except ImportError as exc:
        logger.warning_once(
            "Skipping EngineCoreClient DP telemetry patch; core_client unavailable: %s",
            exc,
        )
    register_agentic_drop_collector()
    if not _PATCHES_LOGGED:
        _PATCHES_LOGGED = True
        logger.info("Installed vllm-torchtpu agentic telemetry patches")
