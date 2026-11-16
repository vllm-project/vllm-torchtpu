# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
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
"""Flag-gated vLLM lifecycle hooks for multi-turn agentic serving telemetry."""

import atexit
import contextlib
import contextvars
import functools
import glob
import inspect
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.telemetry.eviction_tracker import (
    BlockEvictionTracker,
    extract_hardware_span_attributes,
)
from vllm_torchtpu.telemetry.lru import BoundedLRU
from vllm_torchtpu.telemetry.token_breakdown import (
    CATEGORIES,
    SessionTurnTracker,
    TokenBreakdown,
    compute_rolling_block_hashes,
)

logger = init_logger(__name__)

AGENT_TRACE_HEADERS: tuple[str, ...] = (
    "x-agent-session-id",
    "x-agent-parent-session-id",
    "x-agent-turn-id",
    "x-agent-turn-index",
)

SPAN_ATTRIBUTE_KEYS: tuple[str, ...] = (
    "gen_ai.session.id",
    "gen_ai.session.turn_id",
    "gen_ai.session.parent_id",
    "gen_ai.server.replica_id",
    *(f"vllm.usage.input_tokens.{cat}" for cat in CATEGORIES),
    "vllm.usage.attribution_degraded",
    "gen_ai.usage.mutation_offset_token_idx",
    "vllm.kv_cache.time_since_eviction_ms",
    "vllm.kv_cache.lru_horizon_ms",
    "vllm.kv_cache.session_evicted_at_ms",
    "vllm.kv_cache.dram_tokens",
    "vllm.kv_cache.dram_bytes",
    "vllm.kv_cache.dram_ms",
    "vllm.kv_cache.ssd_tokens",
    "vllm.kv_cache.ssd_bytes",
    "vllm.kv_cache.ssd_ms",
    "vllm.kv_cache.external_computed_tokens",
    "vllm.kv_cache.remote_tokens",
    "vllm.kv_cache.transfer_ms",
    "vllm.tpu.shape_padding_tokens",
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


def _ipc_base_dir() -> str:
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return tempfile.gettempdir()


def _sanitize_replica_id(replica_id: str) -> str:
    return "".join(
        c if c.isalnum() or c in ("-", "_", ".") else "_" for c in str(replica_id)
    )


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write `content` to `path`, cleaning up temp file on error."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)


def _resolve_default_dp_rank() -> int:
    try:
        from vllm.config.vllm import get_current_vllm_config

        cfg = get_current_vllm_config()
        pc = getattr(cfg, "parallel_config", None)
        return max(0, int(getattr(pc, "data_parallel_rank", 0) or 0))
    except Exception:
        return 0


def _proc_stat_fields(pid: int) -> tuple[str, str, int, int] | None:
    """Return `(comm, state, ppid, starttime_ticks)` from `/proc/<pid>/stat`."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            raw = f.read()
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        comm = raw[raw.find("(") + 1 : rparen]
        rest = raw[rparen + 2 :].split()
        return comm, rest[0], int(rest[1]), int(rest[19])
    except (OSError, ValueError, IndexError):
        return None


_LINEAGE_CACHE: tuple[int, int, list[int]] | None = None


def _current_process_lineage() -> tuple[int, int, list[int]]:
    """Return `(pid, proc_start_ticks, ancestor_pids)` cached per PID."""
    global _LINEAGE_CACHE
    pid = os.getpid()
    if _LINEAGE_CACHE is not None and _LINEAGE_CACHE[0] == pid:
        return _LINEAGE_CACHE
    stat = _proc_stat_fields(pid)
    proc_start = stat[3] if stat is not None else 0
    ancestors: list[int] = [pid]
    cur = stat[2] if stat is not None else os.getppid()
    for _ in range(16):
        if cur <= 1 or cur in ancestors:
            break
        ancestors.append(cur)
        cur_stat = _proc_stat_fields(cur)
        if cur_stat is None:
            break
        cur = cur_stat[2]
    _LINEAGE_CACHE = (pid, proc_start, ancestors)
    return _LINEAGE_CACHE


def _is_writer_alive(pid: int, expected_start: int = 0) -> bool:
    if pid <= 0:
        return False
    stat = _proc_stat_fields(pid)
    if stat is not None:
        _, state, _, start_ticks = stat
        if state == "Z":
            return False
        return not (expected_start > 0 and start_ticks != expected_start)
    if not os.path.isdir("/proc"):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    return False


def _belongs_to_current_server(ancestors: Sequence[int]) -> bool:
    if not ancestors:
        return True
    my_pid = os.getpid()
    if my_pid in ancestors:
        return True
    my_ppid = os.getppid()
    if my_ppid > 1 and my_ppid in ancestors:
        parent_stat = _proc_stat_fields(my_ppid)
        if parent_stat is not None and parent_stat[0].startswith(("python", "vllm")):
            return True
    return False


_IPC_UID_PREFIX = f"{_ipc_base_dir()}/.vllm_tpu_agentic_{os.getuid()}"
_BLOCK_SIZE_SYNC_PATH = f"{_IPC_UID_PREFIX}_block_size"
_EVICTION_SYNC_PATH = f"{_IPC_UID_PREFIX}_eviction_state"
_MAX_EVICTION_SYNC_BYTES = 524_288
_COMPACT_RECENT_SESSIONS = 1024
_EVICTION_FLUSH_INTERVAL_S = 0.02
_EVICTION_GLOB_INTERVAL_S = 2.0
_INFLIGHT_REQUESTS_MAXSIZE = 16384
_ASYNC_QUEUE_MAXSIZE = 512
_ASYNC_MAX_QUEUED_TOKENS = 16_000_000
_ASYNC_AUTO_MAX_QUEUED_TOKENS_CAP = 64_000_000
_DROPPED_SESSIONS_MAXSIZE = 16384
_FALLBACK_BLOCK_SIZE = 16
_BLOCK_SIZE_RETRY_INTERVAL_S = 5.0
_DETECTED_VLLM_BLOCK_SIZE: int | None = None
_CONFIG_FALLBACK_BLOCK_SIZE: int | None = None
_DETECTED_MAX_MODEL_LEN: int = 0
_CREATED_BLOCK_SIZE_SYNC_PATH: str | None = None
_BLOCK_SIZE_CLEANUP_REGISTERED: bool = False
_DROPPED_EVENTS_COUNTER: Any = None
_DROPPED_EVENTS_COUNTER_INIT: bool = False
_PATCHES_LOGGED: bool = False


def _inc_dropped_events_metric(replica_id: str, reason: str) -> None:
    """Increment Prometheus drop counter lazily when async events are dropped."""
    global _DROPPED_EVENTS_COUNTER, _DROPPED_EVENTS_COUNTER_INIT
    if not _DROPPED_EVENTS_COUNTER_INIT:
        _DROPPED_EVENTS_COUNTER_INIT = True
        try:
            from prometheus_client import Counter

            _DROPPED_EVENTS_COUNTER = Counter(
                "vllm:agentic_telemetry_dropped_events_total",
                "Agentic telemetry async events dropped due to queue or token limits",
                labelnames=["replica_id", "reason"],
            )
        except Exception:
            _DROPPED_EVENTS_COUNTER = None
    if _DROPPED_EVENTS_COUNTER is not None:
        with contextlib.suppress(Exception):
            _DROPPED_EVENTS_COUNTER.labels(
                replica_id=str(replica_id), reason=reason
            ).inc()


def _cleanup_published_block_size_file() -> None:
    global _CREATED_BLOCK_SIZE_SYNC_PATH
    path = _CREATED_BLOCK_SIZE_SYNC_PATH
    if path:
        _CREATED_BLOCK_SIZE_SYNC_PATH = None
        with contextlib.suppress(OSError):
            os.remove(path)


def _block_size_sync_prefix(replica_id: str | None = None) -> str:
    rep = replica_id or envs.VLLM_TPU_REPLICA_ID or socket.gethostname()
    return f"{_BLOCK_SIZE_SYNC_PATH}_{_sanitize_replica_id(rep)}"


def _publish_block_size_sync(block_size: int, replica_id: str | None = None) -> None:
    """Publish executor-resolved TPU block size once to `/dev/shm` for API servers."""
    global _CREATED_BLOCK_SIZE_SYNC_PATH, _BLOCK_SIZE_CLEANUP_REGISTERED
    if block_size <= 0:
        return
    prefix = _block_size_sync_prefix(replica_id)
    for sync_path in glob.glob(f"{prefix}_*"):
        if ".tmp." in sync_path:
            continue
        try:
            with open(sync_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, Mapping):
                continue
            pid = data.get("pid")
            proc_start = int(data.get("proc_start", 0) or 0)
            if isinstance(pid, int) and not _is_writer_alive(pid, proc_start):
                with contextlib.suppress(OSError):
                    os.unlink(sync_path)
        except (OSError, ValueError, TypeError):
            pass
    pid, proc_start, ancestors = _current_process_lineage()
    sync_path = f"{prefix}_{pid}"
    payload = {
        "block_size": block_size,
        "pid": pid,
        "proc_start": proc_start,
        "ancestors": ancestors,
        "started_at": time.monotonic(),
    }
    _atomic_write_text(sync_path, json.dumps(payload, separators=(",", ":")))
    _CREATED_BLOCK_SIZE_SYNC_PATH = sync_path
    if not _BLOCK_SIZE_CLEANUP_REGISTERED:
        _BLOCK_SIZE_CLEANUP_REGISTERED = True
        atexit.register(_cleanup_published_block_size_file)


def _read_published_block_size(replica_id: str | None = None) -> int:
    """Read live same-server executor block size published via `/dev/shm`."""
    prefix = _block_size_sync_prefix(replica_id)
    best_ts = -1.0
    best_bs = 0
    for sync_path in sorted(glob.glob(f"{prefix}_*")):
        if ".tmp." in sync_path:
            continue
        try:
            with open(sync_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, Mapping):
                continue
            pid = data.get("pid")
            proc_start = int(data.get("proc_start", 0) or 0)
            if isinstance(pid, int) and not _is_writer_alive(pid, proc_start):
                with contextlib.suppress(OSError):
                    os.unlink(sync_path)
                continue
            ancestors = data.get("ancestors")
            if isinstance(ancestors, list) and not _belongs_to_current_server(
                ancestors
            ):
                continue
            bs = int(data.get("block_size", 0) or 0)
            started_at = float(data.get("started_at", 0.0) or 0.0)
            if bs > 0 and started_at >= best_ts:
                best_ts = started_at
                best_bs = bs
        except (OSError, ValueError, TypeError):
            pass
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


def _detect_vllm_block_size(replica_id: str | None = None) -> tuple[int, bool]:
    """Resolve `(block_size, is_authoritative)` with executor IPC ahead of config."""
    global _DETECTED_VLLM_BLOCK_SIZE
    env_bs = int(envs.VLLM_TPU_AGENTIC_BLOCK_SIZE or 0)
    if env_bs > 0:
        return env_bs, True
    if _DETECTED_VLLM_BLOCK_SIZE and _DETECTED_VLLM_BLOCK_SIZE > 0:
        return _DETECTED_VLLM_BLOCK_SIZE, True
    published_bs = _read_published_block_size(replica_id)
    if published_bs > 0:
        _DETECTED_VLLM_BLOCK_SIZE = published_bs
        return published_bs, True
    if _CONFIG_FALLBACK_BLOCK_SIZE and _CONFIG_FALLBACK_BLOCK_SIZE > 0:
        return _CONFIG_FALLBACK_BLOCK_SIZE, False
    try:
        from vllm.config.vllm import get_current_vllm_config

        cfg = get_current_vllm_config()
        bs = getattr(getattr(cfg, "cache_config", None), "block_size", None)
        if isinstance(bs, int) and bs > 0:
            pc = getattr(cfg, "parallel_config", None)
            dcp = max(1, int(getattr(pc, "decode_context_parallel_size", 1) or 1))
            pcp = max(1, int(getattr(pc, "prefill_context_parallel_size", 1) or 1))
            return bs * dcp * pcp, False
    except Exception as exc:
        logger.debug("Skipping vllm_config block_size lookup: %s", exc)
    return 0, False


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
    session_id: str | None = None
    breakdown: TokenBreakdown | None = None
    external_tokens: int = 0
    prefill_ts: float | None = None
    eviction_metrics: tuple[float | None, int | None] | None = None
    eviction_ts: float | None = None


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
    """Extract `num_cached_tokens` from vLLM V1 `prefill_stats` or `RequestState`."""
    prefill_stats = getattr(engine_core_output, "prefill_stats", None)
    if prefill_stats is not None:
        return int(prefill_stats.num_cached_tokens)
    remote_cached = getattr(req_state, "remote_prefill_cached_tokens", None)
    if remote_cached is not None:
        return int(remote_cached)
    return int(getattr(req_state, "num_cached_tokens", 0) or 0)


def _resolve_num_external_cached_tokens(req_state: Any, engine_core_output: Any) -> int:
    """Extract external/DRAM cached tokens from `PrefillStats` or stashed state."""
    prefill_stats = getattr(engine_core_output, "prefill_stats", None)
    if prefill_stats is not None:
        return int(prefill_stats.num_external_cached_tokens)
    stashed = getattr(req_state, "_agentic_external_cached_tokens", None)
    return int(stashed or 0)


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


def _extract_request_session_id(
    request: Any, fallback_headers: Mapping[str, str] | None = None
) -> str | None:
    hdrs = getattr(request, "trace_headers", None) or fallback_headers
    sid, _, _ = extract_agent_headers(hdrs)
    return sid or getattr(request, "session_id", None) or None


class AgenticTelemetryService:
    """Coordinates session tracking, eviction age, and OTel span attributes."""

    def __init__(
        self,
        *,
        block_size: int | None = None,
        replica_id: str | None = None,
        dp_rank: int | None = None,
        span_log_path: str | None = None,
        session_tracker: SessionTurnTracker | None = None,
        eviction_tracker: BlockEvictionTracker | None = None,
        inflight_maxsize: int = _INFLIGHT_REQUESTS_MAXSIZE,
        async_worker: bool = False,
        async_queue_maxsize: int = _ASYNC_QUEUE_MAXSIZE,
        async_max_queued_tokens: int | None = None,
    ) -> None:
        self.replica_id = replica_id or envs.VLLM_TPU_REPLICA_ID or socket.gethostname()
        self.dp_rank = dp_rank
        self.span_log_path = (
            span_log_path
            if span_log_path is not None
            else envs.VLLM_TPU_AGENTIC_SPAN_LOG
        )
        auto_bs, bs_authoritative = (
            (0, True)
            if (block_size is not None or session_tracker is not None)
            else _detect_vllm_block_size(self.replica_id)
        )
        self._explicit_block_size = (
            block_size is not None
            or session_tracker is not None
            or (auto_bs > 0 and bs_authoritative)
        )
        self._block_size_checked = self._explicit_block_size
        self._last_block_size_check_ts: float = 0.0
        resolved_block_size = (
            block_size
            if block_size is not None
            else (auto_bs if auto_bs > 0 else _FALLBACK_BLOCK_SIZE)
        )
        self.session_tracker = session_tracker or SessionTurnTracker(
            block_size=resolved_block_size
        )
        self.eviction_tracker = eviction_tracker or BlockEvictionTracker()
        self.category_totals: dict[str, int] = {cat: 0 for cat in CATEGORIES}
        self._inflight: BoundedLRU[str, _InFlightRequestState] = BoundedLRU(
            inflight_maxsize
        )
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
            queue.Queue[tuple[Callable[[], Any], int, str | None] | None] | None
        ) = None
        self._worker_thread: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._queue_budget_lock = threading.Lock()
        self._queued_tokens: int = 0
        self._queued_req_refs: dict[str, tuple[int, int]] = {}
        self._dropped_sessions: set[str] = set()
        self._tokenizer_enqueued: bool = False
        self.dropped_async_events: int = 0
        self.deferred_async_events: int = 0
        self._eviction_sync_dirty: bool = False
        self._eviction_writer_initialized: bool = False
        self._eviction_sync_cursors: dict[str, tuple[int, int]] = {}
        self._eviction_sync_file_ok: dict[str, tuple[int, bool]] = {}
        self._eviction_flush_interval_s: float = _EVICTION_FLUSH_INTERVAL_S
        self._last_eviction_flush_ts: float = 0.0
        self._eviction_glob_prefix: str = ""
        self._eviction_sync_paths: list[str] = []
        self._last_eviction_glob_ts: float = 0.0
        self._created_eviction_sync_path: str | None = None

    @property
    def is_async(self) -> bool:
        """Whether hooks offload telemetry and IPC I/O onto a background thread."""
        return self._async_worker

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

    def _compute_worker_timeout(self) -> float | None:
        if self._eviction_sync_dirty and self._eviction_flush_interval_s > 0.0:
            elapsed = time.monotonic() - self._last_eviction_flush_ts
            return max(0.005, self._eviction_flush_interval_s - elapsed)
        return None

    def _flush_due_syncs(self) -> None:
        if self._eviction_sync_dirty and (
            self._eviction_flush_interval_s <= 0.0
            or (time.monotonic() - self._last_eviction_flush_ts)
            >= self._eviction_flush_interval_s
        ):
            self.flush_eviction_sync()

    def _ensure_worker(
        self,
    ) -> queue.Queue[tuple[Callable[[], Any], int, str | None] | None]:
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
                        tuple[Callable[[], Any], int, str | None] | None
                    ],
                ) -> None:
                    while True:
                        timeout = self._compute_worker_timeout()
                        try:
                            item = work_q.get(timeout=timeout)
                        except queue.Empty:
                            try:
                                self._flush_due_syncs()
                            except Exception as exc:
                                logger.warning_once(
                                    "Agentic telemetry eviction flush failed: %s",
                                    exc,
                                )
                            continue
                        if item is None:
                            try:
                                if self._eviction_sync_dirty:
                                    self.flush_eviction_sync()
                            finally:
                                work_q.task_done()
                            return
                        task, token_cost, charge_key = item
                        try:
                            task()
                            self._flush_due_syncs()
                        except Exception as exc:
                            logger.warning_once(
                                "Agentic telemetry async worker task failed: %s", exc
                            )
                        finally:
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
        session_id: str | None = None,
        deferrable: bool = False,
    ) -> None:
        metric_reason = "prefill_deferred" if deferrable else reason
        with self._queue_budget_lock:
            if deferrable:
                self.deferred_async_events += 1
                total = self.deferred_async_events
            else:
                self.dropped_async_events += 1
                total = self.dropped_async_events
                if (
                    session_id
                    and len(self._dropped_sessions) < _DROPPED_SESSIONS_MAXSIZE
                ):
                    self._dropped_sessions.add(session_id)
        _inc_dropped_events_metric(self.replica_id, metric_reason)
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

    def _consume_dropped_sessions(self) -> None:
        """Apply dropped-turn markers on the worker thread before classification."""
        if not self._dropped_sessions:
            return
        with self._queue_budget_lock:
            if not self._dropped_sessions:
                return
            dropped = self._dropped_sessions
            self._dropped_sessions = set()
        for sid in dropped:
            self.session_tracker.mark_turn_dropped(sid)

    def _enqueue_async(
        self,
        task: Callable[[], Any],
        *,
        token_cost: int = 0,
        request_id: str | None = None,
        session_id: str | None = None,
        deferrable: bool = False,
    ) -> bool:
        """Submit `task` without blocking; cap queue count and per-request tokens."""
        cost = max(0, token_cost)
        charge_key = request_id if (request_id and cost > 0) else None
        if cost > 0:
            with self._queue_budget_lock:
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
            if over_budget:
                self._record_async_drop(
                    reason="token_budget",
                    session_id=session_id,
                    deferrable=deferrable,
                )
                return False
        q = self._ensure_worker()
        try:
            q.put_nowait((task, cost, charge_key))
            return True
        except queue.Full:
            self._release_queued_tokens(cost, charge_key)
            self._record_async_drop(
                reason="queue_full",
                session_id=session_id,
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

        def _flush_and_signal() -> None:
            if self._eviction_sync_dirty:
                self.flush_eviction_sync()
            done.set()

        try:
            q.put((_flush_and_signal, 0, None), timeout=timeout)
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

    def _cleanup_eviction_sync_file(self) -> None:
        path = self._created_eviction_sync_path
        if path:
            self._created_eviction_sync_path = None
            with contextlib.suppress(OSError):
                os.remove(path)

    def _snapshot_prefill_inputs(
        self, req_state: Any, engine_core_output: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        hdrs = _resolve_trace_headers(req_state, engine_core_output)
        hdrs_copy = dict(hdrs) if hdrs else None
        req_id = _extract_request_id(req_state, engine_core_output)
        num_cached = _resolve_num_cached_tokens(req_state, engine_core_output)
        ext_cached = _resolve_num_external_cached_tokens(req_state, engine_core_output)
        prompt_ids, prompt_len, prompt_copied = _snapshot_prompt_token_ids(req_state)
        snap_req = SimpleNamespace(
            request_id=req_id,
            prompt_token_ids=prompt_ids,
            _agentic_prompt_len=prompt_len,
            _agentic_prompt_copied=prompt_copied,
            num_cached_tokens=num_cached,
            trace_headers=hdrs_copy,
            _agentic_external_cached_tokens=ext_cached,
        )
        snap_out = SimpleNamespace(
            request_id=req_id,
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
        out_tokens = tuple(_extract_output_token_ids(req_state, engine_core_output))
        kv_params = getattr(engine_core_output, "kv_transfer_params", None)
        kv_params_copy = dict(kv_params) if isinstance(kv_params, Mapping) else None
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
            detokenizer=SimpleNamespace(output_token_ids=out_tokens),
            stats=stats_copy,
            _agentic_external_cached_tokens=ext_cached,
        )
        snap_out = SimpleNamespace(
            request_id=req_id,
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
        prefill_now = time.monotonic()
        charge_req_id = (
            None if snap_req._agentic_prompt_copied else (snap_req.request_id or None)
        )
        return self._enqueue_async(
            lambda: self.on_prefill_output(snap_req, snap_out, prefill_now=prefill_now),
            token_cost=snap_req._agentic_prompt_len,
            request_id=charge_req_id,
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
        sid, _, _ = extract_agent_headers(snap_req.trace_headers)
        token_cost = snap_req._agentic_prompt_len
        charge_req_id = (
            None if snap_req._agentic_prompt_copied else (snap_req.request_id or None)
        )
        if emit_span_log:
            return self._enqueue_async(
                lambda: self.build_span_attributes(snap_req, snap_out),
                token_cost=token_cost,
                request_id=charge_req_id,
                session_id=sid,
            )
        return self._enqueue_async(
            lambda: self.on_request_finished(snap_req, snap_out),
            token_cost=token_cost,
            request_id=charge_req_id,
            session_id=sid,
        )

    def enqueue_discard_request(self, request_id: str | None) -> bool:
        """Schedule aborted/errored request cleanup off the event loop."""
        if not request_id:
            return True
        return self._enqueue_async(lambda: self.discard_request(request_id))

    def enqueue_configure_tokenizer(self, tokenizer: Any) -> bool:
        """Configure turn markers once on the worker thread to avoid data races."""
        if self._tokenizer_enqueued or tokenizer is None:
            return True
        self._tokenizer_enqueued = True
        if not self._enqueue_async(
            lambda: self.session_tracker.configure_from_tokenizer(tokenizer)
        ):
            self._tokenizer_enqueued = False
            return False
        return True

    def set_block_size(self, block_size: int, *, authoritative: bool = True) -> None:
        """Update tracked KV block size (call on worker thread when async)."""
        if block_size <= 0:
            return
        if not authoritative and self._explicit_block_size:
            return
        self.session_tracker.block_size = block_size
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

    def _record_batch_eviction_and_maybe_flush(
        self,
        session_ids: tuple[str, ...],
        now: float,
        wall_time_ms: int,
        block_hash: Any = None,
    ) -> None:
        if session_ids:
            for sid in session_ids:
                self.eviction_tracker.record_eviction(
                    None, now=now, wall_time_ms=wall_time_ms, session_id=sid
                )
        elif block_hash is not None:
            self.eviction_tracker.record_eviction(
                block_hash, now=now, wall_time_ms=wall_time_ms
            )
        else:
            self.eviction_tracker.merge_last_evicted(now, wall_time_ms)
        self._eviction_sync_dirty = True
        self._flush_due_syncs()

    def enqueue_batch_eviction(
        self,
        session_ids: tuple[str, ...],
        now: float,
        wall_time_ms: int,
        *,
        block_hash: Any = None,
    ) -> bool:
        """Schedule batch eviction bookkeeping and rate-limited IPC sync off-thread."""
        return self._enqueue_async(
            lambda: self._record_batch_eviction_and_maybe_flush(
                session_ids, now, wall_time_ms, block_hash
            )
        )

    def _safe_replica_id(self) -> str:
        return _sanitize_replica_id(self.replica_id)

    def _resolved_dp_rank(self) -> int:
        if self.dp_rank is None:
            self.dp_rank = _resolve_default_dp_rank()
        return self.dp_rank

    def _eviction_sync_prefix(self) -> str:
        return f"{_EVICTION_SYNC_PATH}_{self._safe_replica_id()}"

    def _eviction_sync_path(self, dp_rank: int | None = None) -> str:
        rank = self._resolved_dp_rank() if dp_rank is None else int(dp_rank)
        return f"{self._eviction_sync_prefix()}_dp{rank}_{os.getpid()}"

    def _prune_stale_eviction_files(self) -> None:
        prefix = f"{self._eviction_sync_prefix()}_dp"
        for sync_path in glob.glob(f"{prefix}*"):
            if ".tmp." in sync_path:
                continue
            try:
                with open(sync_path, encoding="utf-8") as f:
                    first_line = f.readline().strip()
                if not first_line or not first_line.startswith("{"):
                    continue
                data = json.loads(first_line)
                if not isinstance(data, Mapping):
                    continue
                pid = data.get("pid")
                proc_start = int(data.get("proc_start", 0) or 0)
                if isinstance(pid, int) and not _is_writer_alive(pid, proc_start):
                    with contextlib.suppress(OSError):
                        os.unlink(sync_path)
            except (OSError, ValueError, TypeError):
                pass

    def flush_eviction_sync(self) -> None:
        """Flush changed per-session eviction deltas to the per-DP IPC file."""
        if not self._eviction_sync_dirty or not envs.VLLM_TPU_AGENTIC_TELEMETRY:
            return
        self._eviction_sync_dirty = False
        self._last_eviction_flush_ts = time.monotonic()
        changed_sessions = self.eviction_tracker.pop_dirty_session_state()
        last_pair = self.eviction_tracker.last_evicted_pair()
        sync_path = self._eviction_sync_path()
        try:
            needs_replace = not self._eviction_writer_initialized
            if needs_replace:
                self._prune_stale_eviction_files()
            elif os.path.exists(sync_path):
                needs_replace = os.path.getsize(sync_path) >= _MAX_EVICTION_SYNC_BYTES
            if needs_replace:
                sessions_payload = (
                    changed_sessions
                    if not self._eviction_writer_initialized
                    else self.eviction_tracker.export_recent_session_state(
                        _COMPACT_RECENT_SESSIONS
                    )
                )
                pid, proc_start, ancestors = _current_process_lineage()
                payload: dict[str, Any] = {
                    "sessions": sessions_payload,
                    "last": last_pair,
                    "pid": pid,
                    "proc_start": proc_start,
                    "ancestors": ancestors,
                }
                _atomic_write_text(
                    sync_path,
                    json.dumps(payload, separators=(",", ":")) + "\n",
                )
                self._eviction_writer_initialized = True
                self._created_eviction_sync_path = sync_path
            else:
                payload = {
                    "sessions": changed_sessions,
                    "last": last_pair,
                }
                line = json.dumps(payload, separators=(",", ":")) + "\n"
                with open(sync_path, "a", encoding="utf-8") as f:
                    f.write(line)
        except OSError:
            pass

    def _apply_eviction_sync_record(
        self,
        raw_line: str,
        *,
        check_lineage: bool = False,
        sync_path: str | None = None,
    ) -> tuple[bool, bool | None]:
        """Parse and merge one eviction sync JSONL line.

        Returns `(applied, lineage_ok)` where `lineage_ok` is `False` when the
        file belongs to a dead or foreign server process and should be skipped.
        """
        if not raw_line or not raw_line.startswith("{"):
            return False, None
        try:
            data = json.loads(raw_line)
            if not isinstance(data, Mapping):
                return False, None
            if check_lineage:
                pid = data.get("pid")
                proc_start = int(data.get("proc_start", 0) or 0)
                if isinstance(pid, int) and not _is_writer_alive(pid, proc_start):
                    if sync_path:
                        with contextlib.suppress(OSError):
                            os.unlink(sync_path)
                    return False, False
                ancestors = data.get("ancestors")
                if isinstance(ancestors, list) and not _belongs_to_current_server(
                    ancestors
                ):
                    return False, False
            sessions = data.get("sessions")
            if isinstance(sessions, Mapping) and sessions:
                self.eviction_tracker.import_session_state(sessions)
            last = data.get("last")
            if (
                isinstance(last, list)
                and len(last) >= 2
                and last[0] is not None
                and last[1] is not None
            ):
                self.eviction_tracker.merge_last_evicted(float(last[0]), int(last[1]))
            return True, True
        except (ValueError, TypeError):
            return False, None

    def _sync_single_eviction_file(self, sync_path: str) -> None:
        try:
            st = os.stat(sync_path)
        except OSError:
            self._eviction_sync_cursors.pop(sync_path, None)
            self._eviction_sync_file_ok.pop(sync_path, None)
            return
        cached_meta = self._eviction_sync_file_ok.get(sync_path)
        if (
            cached_meta is not None
            and cached_meta[0] == st.st_ino
            and not cached_meta[1]
        ):
            return
        prev_ino, offset = self._eviction_sync_cursors.get(sync_path, (-1, 0))
        if prev_ino == st.st_ino and offset == st.st_size:
            return
        if prev_ino != st.st_ino or st.st_size < offset:
            offset = 0
        try:
            with open(sync_path, "rb") as f:
                f.seek(offset)
                chunk = f.read()
            if not chunk:
                self._eviction_sync_cursors[sync_path] = (st.st_ino, offset)
                return
            check_first = offset == 0
            last_nl = chunk.rfind(b"\n")
            if last_nl == -1:
                if offset == 0:
                    raw_text = chunk.decode("utf-8", errors="replace").strip()
                    applied, lineage_ok = self._apply_eviction_sync_record(
                        raw_text, check_lineage=True, sync_path=sync_path
                    )
                    if lineage_ok is False:
                        self._eviction_sync_file_ok[sync_path] = (st.st_ino, False)
                        return
                    if applied:
                        self._eviction_sync_file_ok[sync_path] = (st.st_ino, True)
                        offset = len(chunk)
                self._eviction_sync_cursors[sync_path] = (st.st_ino, offset)
                return
            complete = chunk[: last_nl + 1]
            new_offset = offset + len(complete)
            first_seen = True
            for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                _, lineage_ok = self._apply_eviction_sync_record(
                    line,
                    check_lineage=(check_first and first_seen),
                    sync_path=sync_path,
                )
                if check_first and first_seen:
                    first_seen = False
                    if lineage_ok is False:
                        self._eviction_sync_file_ok[sync_path] = (st.st_ino, False)
                        return
                    self._eviction_sync_file_ok[sync_path] = (st.st_ino, True)
            self._eviction_sync_cursors[sync_path] = (st.st_ino, new_offset)
        except OSError:
            pass

    def _maybe_sync_eviction_state(self, *, force_discover: bool = False) -> None:
        """Incrementally merge session eviction deltas across all DP engines."""
        if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
            return
        prefix = f"{self._eviction_sync_prefix()}_dp"
        if not self._async_worker or force_discover:
            sync_paths = [
                p for p in sorted(glob.glob(f"{prefix}*")) if ".tmp." not in p
            ]
            if self._async_worker:
                self._eviction_sync_paths = sync_paths
                self._eviction_glob_prefix = prefix
                self._last_eviction_glob_ts = time.monotonic()
        else:
            now = time.monotonic()
            refresh_interval = (
                _EVICTION_GLOB_INTERVAL_S if self._eviction_sync_paths else 0.05
            )
            if (
                self._eviction_glob_prefix != prefix
                or (now - self._last_eviction_glob_ts) >= refresh_interval
            ):
                self._eviction_sync_paths = [
                    p for p in sorted(glob.glob(f"{prefix}*")) if ".tmp." not in p
                ]
                self._eviction_glob_prefix = prefix
                self._last_eviction_glob_ts = now
            sync_paths = self._eviction_sync_paths
        for sync_path in sync_paths:
            self._sync_single_eviction_file(sync_path)

    def discard_request(self, request_id: str | None) -> None:
        """Drop in-flight bookkeeping for an aborted or rejected request."""
        if request_id:
            inflight = self._inflight.pop(request_id)
            if inflight is not None and inflight.session_id:
                self.session_tracker.discard_pending(inflight.session_id)

    def _maybe_sync_vllm_block_size(self) -> None:
        """Auto-detect `cache_config.block_size` from executor IPC or config."""
        if self._explicit_block_size:
            return
        now = time.monotonic()
        if self._block_size_checked and (
            not self._async_worker
            or (now - self._last_block_size_check_ts) < _BLOCK_SIZE_RETRY_INTERVAL_S
        ):
            return
        self._block_size_checked = True
        self._last_block_size_check_ts = now
        resolved, authoritative = _detect_vllm_block_size(self.replica_id)
        if resolved > 0:
            self.set_block_size(resolved, authoritative=authoritative)
            return
        logger.warning_once(
            "Agentic telemetry could not detect vLLM cache_config.block_size; "
            "using fallback=%d. Set VLLM_TPU_AGENTIC_BLOCK_SIZE if needed.",
            self.session_tracker.block_size,
        )

    def on_block_evicted(
        self,
        block_hash: Any,
        now: float | None = None,
        *,
        session_id: str | None = None,
        defer_sync: bool = False,
    ) -> None:
        """Record an HBM block eviction event (with optional deferred IPC flush)."""
        self.eviction_tracker.record_eviction(
            block_hash, now=now, session_id=session_id
        )
        self._eviction_sync_dirty = True
        if not defer_sync:
            self.flush_eviction_sync()

    def on_prefill_output(
        self,
        req_state: Any,
        engine_core_output: Any,
        *,
        prefill_now: float | None = None,
    ) -> TokenBreakdown:
        """Classify prefill tokens on the first output step of a request."""
        req_id = _extract_request_id(req_state, engine_core_output)
        ext_cached = _resolve_num_external_cached_tokens(req_state, engine_core_output)
        inflight = self._inflight.get(req_id) if req_id else None
        if ext_cached > 0:
            if req_id:
                if inflight is None:
                    inflight = _InFlightRequestState()
                    self._inflight.put(req_id, inflight)
                inflight.external_tokens = ext_cached
            with contextlib.suppress(AttributeError):
                req_state._agentic_external_cached_tokens = ext_cached
        if inflight is not None and inflight.breakdown is not None:
            return inflight.breakdown

        self._consume_dropped_sessions()
        self._maybe_sync_vllm_block_size()
        self._maybe_sync_eviction_state()
        eval_prefill_now = time.monotonic() if prefill_now is None else prefill_now

        session_id, parent_session_id, turn_id = extract_agent_headers(
            _resolve_trace_headers(req_state, engine_core_output)
        )
        prompt_token_ids = _resolve_prompt_token_ids(req_state)
        num_cached = _resolve_num_cached_tokens(req_state, engine_core_output)

        breakdown = self.session_tracker.classify_prefill(
            prompt_token_ids,
            num_cached,
            session_id=session_id,
            turn_id=turn_id,
            parent_session_id=parent_session_id,
        )
        for cat, count in breakdown.as_category_dict().items():
            self.category_totals[cat] += count
        if req_id:
            if inflight is None:
                inflight = _InFlightRequestState()
            inflight.session_id = session_id
            inflight.breakdown = breakdown
            inflight.prefill_ts = eval_prefill_now
            inflight.eviction_metrics = self._compute_eviction_snapshot(
                req_state,
                breakdown,
                session_id=session_id,
                eval_now=eval_prefill_now,
                ext_cached=ext_cached,
            )
            inflight.eviction_ts = self.eviction_tracker.session_evicted_ts(session_id)
            self._inflight.put(req_id, inflight)
        return breakdown

    def _compute_eviction_snapshot(
        self,
        req_state: Any,
        breakdown: TokenBreakdown,
        *,
        session_id: str | None,
        eval_now: float | None,
        ext_cached: int = 0,
    ) -> tuple[float | None, int | None]:
        eviction_age_ms: float | None = None
        session_evicted_wall: int | None = None
        if breakdown.affinity_honored_eviction > 0 or ext_cached > 0:
            if (
                session_id
                and (
                    breakdown.affinity_honored_eviction
                    >= self.session_tracker.block_size
                    or ext_cached > 0
                )
                and self.eviction_tracker.session_evicted_ts(session_id) is None
            ):
                self._maybe_sync_eviction_state(force_discover=True)
            missed_hashes: Sequence[int] = ()
            if len(self.eviction_tracker) > 0:
                prompt_token_ids = _resolve_prompt_token_ids(req_state)
                block_size = self.session_tracker.block_size
                t1_state = (
                    self.session_tracker.tier1.peek(session_id) if session_id else None
                )
                verified_len = self.session_tracker.get_verified_match_len(
                    session_id, prompt_token_ids
                )
                reusable_blocks = (
                    (verified_len // block_size)
                    if (t1_state is not None and verified_len is not None)
                    else 0
                )
                all_hashes = compute_rolling_block_hashes(
                    prompt_token_ids,
                    block_size,
                    prefix_hashes=(
                        t1_state.block_hashes if t1_state is not None else ()
                    ),
                    start_block=reusable_blocks,
                )
                hbm_hit = max(0, breakdown.cache_hit - max(0, int(ext_cached)))
                start_blk = hbm_hit // block_size
                missed_hashes = all_hashes[start_blk:]
            eviction_age_ms = self.eviction_tracker.time_since_eviction_ms(
                missed_hashes, now=eval_now, session_id=session_id
            )
            session_evicted_wall = self.eviction_tracker.session_evicted_at_ms(
                session_id
            )

        return eviction_age_ms, session_evicted_wall

    def on_request_finished(
        self, req_state: Any, engine_core_output: Any
    ) -> TokenBreakdown:
        """Finalize request state and update two-tier session history."""
        self._consume_dropped_sessions()
        req_id = _extract_request_id(req_state, engine_core_output)
        inflight = self._inflight.pop(req_id) if req_id else None
        breakdown = inflight.breakdown if inflight is not None else None
        if breakdown is None:
            breakdown = self.on_prefill_output(req_state, engine_core_output)
            if req_id:
                self._inflight.pop(req_id)

        session_id, _, turn_id = extract_agent_headers(
            _resolve_trace_headers(req_state, engine_core_output)
        )
        prompt_token_ids = _resolve_prompt_token_ids(req_state)
        output_token_ids = _extract_output_token_ids(req_state, engine_core_output)
        self.session_tracker.record_turn_completion(
            session_id,
            prompt_token_ids,
            output_token_ids,
            turn_id=turn_id if turn_id is not None else 1,
            return_hashes=False,
        )
        return breakdown

    def build_span_attributes(
        self,
        req_state: Any,
        engine_core_output: Any,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Build agentic OTel span attributes for a completed request."""
        req_id = _extract_request_id(req_state, engine_core_output)
        prior_inflight = self._inflight.peek(req_id) if req_id else None
        ext_computed = prior_inflight.external_tokens if prior_inflight else 0
        if not ext_computed:
            ext_computed = _resolve_num_external_cached_tokens(
                req_state, engine_core_output
            )

        snap_evict = prior_inflight.eviction_metrics if prior_inflight else None
        prefill_evict_ts = prior_inflight.eviction_ts if prior_inflight else None
        prefill_ts = prior_inflight.prefill_ts if prior_inflight else None

        if prior_inflight is None and req_id:
            self.on_prefill_output(req_state, engine_core_output)
            populated = self._inflight.peek(req_id)
            if populated is not None:
                snap_evict = populated.eviction_metrics
                prefill_evict_ts = populated.eviction_ts
                prefill_ts = populated.prefill_ts

        breakdown = self.on_request_finished(req_state, engine_core_output)
        eval_now = now if now is not None else prefill_ts

        attrs = breakdown.to_span_attributes()
        attrs["gen_ai.server.replica_id"] = self.replica_id

        session_id, parent_session_id, turn_id = extract_agent_headers(
            _resolve_trace_headers(req_state, engine_core_output)
        )
        if session_id:
            attrs["gen_ai.session.id"] = session_id
        if turn_id is not None:
            attrs["gen_ai.session.turn_id"] = turn_id
        if parent_session_id and "gen_ai.session.parent_id" not in attrs:
            attrs["gen_ai.session.parent_id"] = parent_session_id

        if snap_evict is not None and now is None:
            eviction_age_ms, session_evicted_wall = snap_evict
        else:
            self._maybe_sync_eviction_state()
            if prefill_evict_ts is None:
                prefill_evict_ts = self.eviction_tracker.session_evicted_ts(session_id)
            eviction_age_ms, session_evicted_wall = self._compute_eviction_snapshot(
                req_state,
                breakdown,
                session_id=session_id,
                eval_now=eval_now,
                ext_cached=ext_computed,
            )

        had_eviction = breakdown.affinity_honored_eviction > 0 or ext_computed > 0
        if (
            session_id
            and prefill_evict_ts is not None
            and (
                had_eviction
                or breakdown.cache_hit > 0
                or (turn_id is not None and turn_id > 1)
            )
        ):
            self.eviction_tracker.clear_session_eviction(
                session_id, up_to_ts=prefill_evict_ts
            )

        hw_attrs = extract_hardware_span_attributes(
            kv_transfer_params=getattr(engine_core_output, "kv_transfer_params", None),
            num_external_computed_tokens=ext_computed,
            time_since_eviction_ms=eviction_age_ms,
            lru_horizon_ms=None,
            session_evicted_at_ms=session_evicted_wall,
            tpu_shape_padding_tokens=None,
        )
        attrs.update(hw_attrs)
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
        log_record = dict(attrs)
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


_SERVICE: AgenticTelemetryService | None = None


def get_telemetry_service() -> AgenticTelemetryService:
    """Return the process-local `AgenticTelemetryService` singleton."""
    global _SERVICE
    if _SERVICE is None:
        svc = AgenticTelemetryService(async_worker=True)
        svc_ref = weakref.ref(svc)

        def _cleanup_on_exit() -> None:
            inst = svc_ref()
            if inst is not None:
                inst.shutdown_async(timeout=0.5)
                inst._cleanup_eviction_sync_file()

        atexit.register(_cleanup_on_exit)
        _SERVICE = svc
    return _SERVICE


def reset_telemetry_service(
    service: AgenticTelemetryService | None = None,
) -> AgenticTelemetryService:
    """Reset or replace the process-local telemetry service (for testing)."""
    global _SERVICE, _CONFIG_FALLBACK_BLOCK_SIZE, _DETECTED_MAX_MODEL_LEN
    if _SERVICE is not None and _SERVICE is not service:
        _SERVICE.shutdown_async()
    _cleanup_published_block_size_file()
    _CONFIG_FALLBACK_BLOCK_SIZE = None
    _DETECTED_MAX_MODEL_LEN = 0
    _SERVICE = service if service is not None else AgenticTelemetryService()
    return _SERVICE


def patch_trace_headers(
    tracing_utils_mod: Any = None,
    *,
    refresh_consumers: bool | None = None,
) -> None:
    """Extend `vllm.tracing.utils.TRACE_HEADERS` and refresh consumer bindings."""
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


def _tag_computed_blocks_for_session(
    block_pool: Any, new_computed_blocks: Any, session_id: str | None
) -> None:
    """Tag matched prefix-hit blocks at `allocate_slots` using a side dict."""
    if block_pool is None or new_computed_blocks is None or not session_id:
        return
    groups = getattr(new_computed_blocks, "blocks", None)
    if not groups:
        return
    blk_sessions = getattr(block_pool, "_agentic_block_session", None)
    if blk_sessions is None:
        blk_sessions = {}
        block_pool._agentic_block_session = blk_sessions
    for group_blocks in groups:
        if not group_blocks:
            continue
        # Fast-path for returning multi-turn sessions on long prefix hits:
        # if the deepest non-null block already belongs to `session_id`, only
        # a shared leading prefix could have been re-tagged by another session.
        if len(group_blocks) > 32:
            last_id = None
            for idx in range(len(group_blocks) - 1, -1, -1):
                tail_blk = group_blocks[idx]
                if not getattr(tail_blk, "is_null", False):
                    last_id = getattr(tail_blk, "block_id", None)
                    break
            if last_id is not None and blk_sessions.get(last_id) == session_id:
                for blk in group_blocks:
                    if getattr(blk, "is_null", False):
                        continue
                    blk_id = getattr(blk, "block_id", None)
                    if blk_id is None:
                        break
                    if blk_sessions.get(blk_id) == session_id:
                        break
                    blk_sessions[blk_id] = session_id
                continue
        for blk in group_blocks:
            if getattr(blk, "is_null", False):
                continue
            blk_id = getattr(blk, "block_id", None)
            if blk_id is not None:
                blk_sessions[blk_id] = session_id
            else:
                with contextlib.suppress(AttributeError):
                    blk._agentic_session_id = session_id


def patch_block_pool(
    block_pool_cls: Any = None,
    service: AgenticTelemetryService | None = None,
    *,
    kv_cache_manager_cls: Any = None,
) -> None:
    """Wrap `BlockPool` to track session block ownership and batch eviction sync."""
    is_default_cls = block_pool_cls is None
    if block_pool_cls is None:
        from vllm.v1.core.block_pool import BlockPool as block_pool_cls

    if not block_pool_cls.__dict__.get("_tpu_agentic_eviction_patch", False):
        orig_evict = block_pool_cls._maybe_evict_cached_block
        orig_cache_full = getattr(block_pool_cls, "cache_full_blocks", None)
        orig_get_new_blocks = getattr(block_pool_cls, "get_new_blocks", None)
        orig_evict_blocks = getattr(block_pool_cls, "evict_blocks", None)

        if orig_cache_full is not None:

            @functools.wraps(orig_cache_full)
            def _wrapped_cache_full_blocks(
                self: Any,
                request: Any,
                blocks: list[Any],
                num_cached_blocks: int,
                num_full_blocks: int,
                block_size: int,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                res = orig_cache_full(
                    self,
                    request,
                    blocks,
                    num_cached_blocks,
                    num_full_blocks,
                    block_size,
                    *args,
                    **kwargs,
                )
                try:
                    if num_cached_blocks >= num_full_blocks:
                        return res
                    sid = _extract_request_session_id(request)
                    if not sid:
                        return res
                    block_mask = kwargs.get("block_mask")
                    if block_mask is None and len(args) > 1:
                        block_mask = args[1]
                    blk_sessions = getattr(self, "_agentic_block_session", None)
                    if blk_sessions is None:
                        blk_sessions = {}
                        self._agentic_block_session = blk_sessions
                    end_idx = min(num_full_blocks, len(blocks))
                    for i in range(num_cached_blocks, end_idx):
                        blk = blocks[i]
                        if getattr(blk, "is_null", False):
                            continue
                        if block_mask is not None:
                            rel_idx = i - num_cached_blocks
                            if rel_idx < len(block_mask) and not block_mask[rel_idx]:
                                continue
                        blk_id = getattr(blk, "block_id", None)
                        if blk_id is not None:
                            blk_sessions[blk_id] = sid
                        else:
                            with contextlib.suppress(AttributeError):
                                blk._agentic_session_id = sid
                except Exception as exc:
                    logger.warning_once(
                        "Agentic telemetry cache_full_blocks hook failed: %s", exc
                    )
                return res

            block_pool_cls.cache_full_blocks = _wrapped_cache_full_blocks

        @functools.wraps(orig_evict)
        def _wrapped_maybe_evict_cached_block(self: Any, block: Any) -> bool:
            raw_hash = getattr(block, "block_hash", None)
            if raw_hash is None:
                return orig_evict(self, block)
            evicted = orig_evict(self, block)
            if evicted:
                try:
                    blk_id = getattr(block, "block_id", None)
                    blk_sessions = getattr(self, "_agentic_block_session", None)
                    if blk_id is not None:
                        evicted_sid = (
                            blk_sessions.pop(blk_id, None)
                            if blk_sessions is not None
                            else None
                        )
                    else:
                        evicted_sid = getattr(block, "_agentic_session_id", None)
                        if evicted_sid is not None:
                            with contextlib.suppress(AttributeError):
                                block._agentic_session_id = None
                    alloc_sid = getattr(self, "_agentic_allocating_session_id", None)
                    record_sid = (
                        None
                        if (evicted_sid is not None and evicted_sid == alloc_sid)
                        else evicted_sid
                    )
                    batch_sids = getattr(self, "_agentic_batch_sids", None)
                    if batch_sids is not None:
                        self._agentic_batch_evicted_any = True
                        if record_sid is not None:
                            batch_sids.add(record_sid)
                    else:
                        in_batch = bool(getattr(self, "_agentic_in_batch_evict", False))
                        svc = service or get_telemetry_service()
                        if svc.is_async:
                            svc.enqueue_batch_eviction(
                                (record_sid,) if record_sid is not None else (),
                                time.monotonic(),
                                int(time.time() * 1000),
                                block_hash=raw_hash,
                            )
                        else:
                            svc.on_block_evicted(
                                raw_hash,
                                session_id=record_sid,
                                defer_sync=in_batch,
                            )
                except Exception as exc:
                    logger.warning_once(
                        "Agentic telemetry block eviction hook failed: %s", exc
                    )
            return evicted

        block_pool_cls._maybe_evict_cached_block = _wrapped_maybe_evict_cached_block

        def _wrap_batch_evict_fn(orig_fn: Any) -> Any:
            @functools.wraps(orig_fn)
            def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
                if getattr(self, "_agentic_in_batch_evict", False):
                    return orig_fn(self, *args, **kwargs)
                svc = service or get_telemetry_service()
                use_async = svc.is_async
                batch_sids: set[str] | None = None
                if use_async:
                    batch_sids = set()
                    self._agentic_batch_sids = batch_sids
                    self._agentic_batch_evicted_any = False
                self._agentic_in_batch_evict = True
                try:
                    return orig_fn(self, *args, **kwargs)
                finally:
                    self._agentic_in_batch_evict = False
                    if use_async:
                        evicted_any = bool(
                            getattr(self, "_agentic_batch_evicted_any", False)
                        )
                        self._agentic_batch_sids = None
                        self._agentic_batch_evicted_any = False
                        if evicted_any and batch_sids is not None:
                            try:
                                svc.enqueue_batch_eviction(
                                    tuple(batch_sids),
                                    time.monotonic(),
                                    int(time.time() * 1000),
                                )
                            except Exception as exc:
                                logger.warning_once(
                                    "Agentic telemetry async eviction enqueue "
                                    "failed: %s",
                                    exc,
                                )
                    else:
                        try:
                            svc.flush_eviction_sync()
                        except Exception as exc:
                            logger.warning_once(
                                "Agentic telemetry batch eviction flush failed: %s", exc
                            )

            return _wrapped

        if orig_get_new_blocks is not None:
            block_pool_cls.get_new_blocks = _wrap_batch_evict_fn(orig_get_new_blocks)

        if orig_evict_blocks is not None:
            block_pool_cls.evict_blocks = _wrap_batch_evict_fn(orig_evict_blocks)

        block_pool_cls._tpu_agentic_eviction_patch = True

    if kv_cache_manager_cls is None and is_default_cls:
        try:
            from vllm.v1.core.kv_cache_manager import (
                KVCacheManager as kv_cache_manager_cls,
            )
        except ImportError as exc:
            logger.warning_once(
                "Skipping KVCacheManager allocate_slots telemetry patch: %s", exc
            )

    if kv_cache_manager_cls is not None and not kv_cache_manager_cls.__dict__.get(
        "_tpu_agentic_alloc_patch", False
    ):
        orig_allocate_slots = kv_cache_manager_cls.allocate_slots

        @functools.wraps(orig_allocate_slots)
        def _wrapped_allocate_slots(
            self: Any, request: Any, *args: Any, **kwargs: Any
        ) -> Any:
            bp = getattr(self, "block_pool", None)
            sid = _extract_request_session_id(request)
            if bp is not None:
                bp._agentic_allocating_session_id = sid
            try:
                res = orig_allocate_slots(self, request, *args, **kwargs)
            finally:
                if bp is not None:
                    bp._agentic_allocating_session_id = None
            if res is not None:
                try:
                    computed = (
                        args[2] if len(args) > 2 else kwargs.get("new_computed_blocks")
                    )
                    _tag_computed_blocks_for_session(bp, computed, sid)
                except Exception as exc:
                    logger.warning_once(
                        "Agentic telemetry allocate_slots tag failed: %s", exc
                    )
            return res

        kv_cache_manager_cls.allocate_slots = _wrapped_allocate_slots
        kv_cache_manager_cls._tpu_agentic_alloc_patch = True


def patch_output_processor(
    output_processor_cls: Any = None,
    output_processor_mod: Any = None,
    service: AgenticTelemetryService | None = None,
) -> None:
    """Wrap `OutputProcessor` to classify prefill turns and enrich OTel spans."""
    if output_processor_mod is None or output_processor_cls is None:
        import vllm.v1.engine.output_processor as output_processor_mod

        output_processor_cls = output_processor_mod.OutputProcessor

    if output_processor_cls.__dict__.get("_tpu_agentic_output_patch", False):
        return

    orig_add_request = getattr(output_processor_cls, "add_request", None)
    orig_abort_requests = getattr(output_processor_cls, "abort_requests", None)
    orig_process_outputs = output_processor_cls.process_outputs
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
                if not getattr(request, "session_id", None):
                    sid = _extract_request_session_id(request, active_hdrs)
                    if sid:
                        with contextlib.suppress(AttributeError):
                            request.session_id = sid
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry pre-add_request hook failed: %s", exc
                )

            res = orig_add_request(self, request, *args, **kwargs)

            try:
                req_states = getattr(self, "request_states", {})
                req_state = req_states.get(getattr(request, "request_id", None))
                if req_state is not None and getattr(request, "trace_headers", None):
                    with contextlib.suppress(AttributeError):
                        req_state.trace_headers = dict(request.trace_headers)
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
        svc: AgenticTelemetryService | None = None
        candidates_without_tracing: list[tuple[str | None, Any, Any]] = []
        errored_req_ids: list[str] = []
        req_states: Mapping[str, Any] = {}
        try:
            svc = service or get_telemetry_service()
            use_async = svc.is_async
            tok = getattr(self, "tokenizer", None)
            if tok is not None:
                if use_async:
                    svc.enqueue_configure_tokenizer(tok)
                else:
                    svc.session_tracker.configure_from_tokenizer(tok)
            req_states = getattr(self, "request_states", {})
            tracing_enabled = getattr(self, "tracing_enabled", False)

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

                sid, _, _ = extract_agent_headers(snap_req.trace_headers)
                charge_req_id = (
                    None
                    if snap_req._agentic_prompt_copied
                    else (snap_req.request_id or None)
                )
                if svc._enqueue_async(
                    _emit_async_span,
                    token_cost=snap_req._agentic_prompt_len,
                    request_id=charge_req_id,
                    session_id=sid,
                ):
                    return
            except Exception as exc:
                logger.warning_once(
                    "Agentic telemetry async do_tracing enqueue failed: %s", exc
                )

            # Fallback when queue is full or snapshot fails: emit base span immediately.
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
            attributes: dict[str, Any] | None = None,
            context: Any = None,
            kind: Any = None,
        ) -> None:
            merged = dict(attributes or {})
            merged.update(extra_attrs)
            return orig_instrument(
                span_name=span_name,
                start_time=start_time,
                attributes=merged,
                context=context,
                kind=kind,
            )

        output_processor_mod.instrument_manual = _enriched_instrument_manual
        try:
            orig_do_tracing(self, engine_core_output, req_state, iteration_stats)
        finally:
            output_processor_mod.instrument_manual = orig_instrument

    output_processor_cls.process_outputs = _wrapped_process_outputs
    output_processor_cls.do_tracing = _wrapped_do_tracing
    output_processor_cls._tpu_agentic_output_patch = True


def sync_block_size_from_config(vllm_config: Any, *, tentative: bool = False) -> None:
    """Sync `cache_config.block_size` into process state, IPC, and active service.

    Pass `tentative=True` from API-server config time (`check_and_update_config`)
    so user `--block-size` serves only as a fallback until the executor publishes
    its final post-`get_tpu_min_page_size` value.
    """
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        return
    global _DETECTED_VLLM_BLOCK_SIZE, _CONFIG_FALLBACK_BLOCK_SIZE
    global _DETECTED_MAX_MODEL_LEN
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

        cache_cfg = getattr(vllm_config, "cache_config", None)
        bs = getattr(cache_cfg, "block_size", None)
        if not (isinstance(bs, int) and bs > 0):
            return
        pc = getattr(vllm_config, "parallel_config", None)
        dcp = max(1, int(getattr(pc, "decode_context_parallel_size", 1) or 1))
        pcp = max(1, int(getattr(pc, "prefill_context_parallel_size", 1) or 1))
        effective_bs = bs * dcp * pcp

        if tentative:
            if not getattr(cache_cfg, "user_specified_block_size", False):
                return
            _CONFIG_FALLBACK_BLOCK_SIZE = effective_bs
            if (
                _SERVICE is not None
                and not _SERVICE._explicit_block_size
                and int(envs.VLLM_TPU_AGENTIC_BLOCK_SIZE or 0) <= 0
            ):
                if _SERVICE.is_async:
                    _SERVICE.enqueue_set_block_size(effective_bs, authoritative=False)
                else:
                    _SERVICE.set_block_size(effective_bs, authoritative=False)
            return

        _DETECTED_VLLM_BLOCK_SIZE = effective_bs
        replica_id = _SERVICE.replica_id if _SERVICE is not None else None
        _publish_block_size_sync(effective_bs, replica_id=replica_id)
        if _SERVICE is not None and int(envs.VLLM_TPU_AGENTIC_BLOCK_SIZE or 0) <= 0:
            if _SERVICE.is_async:
                _SERVICE.enqueue_set_block_size(effective_bs, authoritative=True)
            else:
                _SERVICE.set_block_size(effective_bs, authoritative=True)
    except Exception as exc:
        logger.warning_once("Agentic telemetry block_size sync hook failed: %s", exc)


def install_agentic_telemetry_patches() -> None:
    """Install or refresh telemetry hooks when `VLLM_TPU_AGENTIC_TELEMETRY=1`."""
    global _PATCHES_LOGGED
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        return

    patch_trace_headers()
    try:
        patch_block_pool()
    except ImportError as exc:
        logger.warning_once(
            "Skipping BlockPool telemetry patch; BlockPool unavailable: %s", exc
        )
    try:
        patch_output_processor()
    except ImportError as exc:
        logger.warning_once(
            "Skipping OutputProcessor telemetry patch; OutputProcessor unavailable: %s",
            exc,
        )
    if not _PATCHES_LOGGED:
        _PATCHES_LOGGED = True
        logger.info("Installed vllm-torchtpu agentic telemetry patches")
