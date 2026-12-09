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
"""TPU static bucket padding runner callbacks and Prometheus collector."""

from __future__ import annotations

import atexit
import contextlib
import functools
import glob
import os
import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.telemetry import ipc

logger = init_logger(__name__)

_DEFAULT_SYNC_INTERVAL_S = 0.25


class TpuPaddingCounterTracker:
    """Tracks server-level TPU static bucket padding across prompt and reply rounds."""

    KEYS: tuple[str, ...] = (
        "prompt_rounds",
        "prompt_real_tokens",
        "prompt_filler_tokens",
        "reply_rounds",
        "reply_real_tokens",
        "reply_filler_tokens",
    )

    def __init__(self) -> None:
        self.prompt_rounds: int = 0
        self.prompt_real_tokens: int = 0
        self.prompt_filler_tokens: int = 0
        self.reply_rounds: int = 0
        self.reply_real_tokens: int = 0
        self.reply_filler_tokens: int = 0

    def record_round(
        self,
        scheduled_tokens: int,
        padded_tokens: int,
        *,
        is_prompt_round: bool,
    ) -> None:
        """Accumulate real and filler tokens for one TPU execution round."""
        if scheduled_tokens <= 0 or padded_tokens <= 0:
            return
        real = int(scheduled_tokens)
        filler = max(0, int(padded_tokens) - real)
        if is_prompt_round:
            self.prompt_rounds += 1
            self.prompt_real_tokens += real
            self.prompt_filler_tokens += filler
        else:
            self.reply_rounds += 1
            self.reply_real_tokens += real
            self.reply_filler_tokens += filler

    def as_dict(self) -> dict[str, int]:
        return {key: getattr(self, key) for key in self.KEYS}


class TpuPaddingService:
    """Owns TPU bucket padding counters, async `/dev/shm` sync, and DP merge."""

    def __init__(
        self,
        *,
        replica_id: str | None = None,
        server_token: str | None = None,
        sync_interval_s: float = _DEFAULT_SYNC_INTERVAL_S,
        shm_dir: str | None = None,
    ) -> None:
        self.replica_id: str = ipc.resolve_replica_id(replica_id)
        self.server_token: str = (
            server_token if server_token else ipc.ensure_server_token()
        )
        self.padding_tracker = TpuPaddingCounterTracker()
        self._sync_interval_s: float = max(0.0, float(sync_interval_s))
        self._shm_dir_override: str | None = shm_dir

        self._io_lock = threading.Lock()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._dirty: bool = False
        self._closed: bool = False
        self._dp_rank: int = 0
        self._dp_size: int | None = None
        self._started_at: float = time.monotonic()
        self._last_sync_ts: float = 0.0
        self._flush_thread: threading.Thread | None = None
        self._atexit_registered: bool = False

    def _shm_dir(self) -> str:
        return self._shm_dir_override or ipc.shm_dir()

    def _file_prefix(self) -> str:
        return ipc.scoped_prefix("padding", self.replica_id, self.server_token)

    def _snapshot_path(self, dp_rank: int) -> str:
        filename = f"{self._file_prefix()}_dp{dp_rank}_{os.getpid()}.json"
        return os.path.join(self._shm_dir(), filename)

    def _ensure_flush_thread_locked(self) -> None:
        if self._flush_thread is not None and self._flush_thread.is_alive():
            return
        if self._closed:
            return
        t = threading.Thread(
            target=self._run_flush_loop,
            name="vllm-tpu-padding-sync",
            daemon=True,
        )
        t.start()
        self._flush_thread = t
        if not self._atexit_registered:
            # Register `/dev/shm` cleanup before `self.close` so Python's LIFO
            # atexit order stops the flush thread first and unlinks owned files
            # second (preventing a final flush from re-creating the file).
            ipc.ensure_cleanup_registered()
            atexit.register(self.close)
            self._atexit_registered = True

    def _write_if_dirty(self) -> bool:
        """Build and atomically write the latest snapshot under `_io_lock`."""
        with self._io_lock:
            with self._cond:
                if not self._dirty:
                    return True
                payload, path = self._build_snapshot_locked(time.monotonic())
            try:
                ipc.atomic_write_json(path, payload)
                return True
            except OSError as exc:
                logger.warning_once("Agentic padding IPC write failed: %s", exc)
                return False

    def _run_flush_loop(self) -> None:
        while True:
            with self._cond:
                if self._closed:
                    should_flush = self._dirty
                elif not self._dirty:
                    self._cond.wait()
                    continue
                else:
                    now = time.monotonic()
                    wait_s = (
                        0.0
                        if self._last_sync_ts == 0.0
                        else self._sync_interval_s - (now - self._last_sync_ts)
                    )
                    if wait_s > 0.0:
                        self._cond.wait(timeout=wait_s)
                        continue
                    should_flush = True
            if should_flush:
                self._write_if_dirty()
            if self._closed:
                return

    def _build_snapshot_locked(self, now: float) -> tuple[dict[str, Any], str]:
        self._dirty = False
        self._last_sync_ts = now
        payload: dict[str, Any] = {
            "replica_id": self.replica_id,
            "server_token": self.server_token,
            "pid": os.getpid(),
            "dp_rank": self._dp_rank,
            "dp_size": self._dp_size,
            "started_at": self._started_at,
            "counts": self.padding_tracker.as_dict(),
        }
        return payload, self._snapshot_path(self._dp_rank)

    def _prune_stale_files_locked(self, dp_rank: int, dp_size: int | None) -> None:
        pattern = os.path.join(self._shm_dir(), f"{self._file_prefix()}_dp*_*.json")
        for path in glob.glob(pattern):
            data = ipc.read_json_file(path)
            if data is None:
                with contextlib.suppress(OSError):
                    os.unlink(path)
                continue
            pid = data.get("pid")
            file_rank = data.get("dp_rank")
            if isinstance(pid, int) and not ipc.is_pid_alive(pid):
                with contextlib.suppress(OSError):
                    os.unlink(path)
                continue
            if (
                dp_rank == 0
                and isinstance(dp_size, int)
                and dp_size > 0
                and isinstance(file_rank, int)
                and file_rank >= dp_size
                and isinstance(data.get("dp_size"), int)
                and float(data.get("started_at", 0.0) or 0.0) < self._started_at
            ):
                with contextlib.suppress(OSError):
                    os.unlink(path)

    def init_padding_sync_writer(
        self,
        *,
        dp_rank: int = 0,
        dp_size: int | None = None,
    ) -> None:
        """Initialize the rank-0 `/dev/shm` writer and schedule an initial snapshot."""
        with self._cond:
            self._dp_rank = max(0, int(dp_rank))
            self._dp_size = (
                int(dp_size) if isinstance(dp_size, int) and dp_size > 0 else None
            )
            self._started_at = time.monotonic()
            self._prune_stale_files_locked(self._dp_rank, self._dp_size)
            self._dirty = True
            self._ensure_flush_thread_locked()
            self._cond.notify()

    def on_tpu_round_padded(
        self,
        scheduled_tokens: int,
        padded_tokens: int,
        *,
        is_prompt_round: bool,
        sync_ipc: bool = False,
        dp_rank: int = 0,
        dp_size: int | None = None,
    ) -> None:
        """Record one TPU execution round and wake the background IPC flusher."""
        with self._cond:
            self.padding_tracker.record_round(
                scheduled_tokens,
                padded_tokens,
                is_prompt_round=is_prompt_round,
            )
            if not sync_ipc:
                return
            self._dp_rank = max(0, int(dp_rank))
            if isinstance(dp_size, int) and dp_size > 0:
                self._dp_size = dp_size
            elif (
                self._dp_rank > 0
                and self._dp_size is not None
                and self._dp_size <= self._dp_rank
            ):
                self._dp_size = None
            was_dirty = self._dirty
            self._dirty = True
            self._ensure_flush_thread_locked()
            if not was_dirty:
                self._cond.notify()

    def flush(self) -> bool:
        """Synchronously flush pending padding counters to `/dev/shm`."""
        return self._write_if_dirty()

    def close(self, timeout: float = 2.0) -> None:
        """Flush pending counts and stop the background flusher thread."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            thread = self._flush_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

    def sync_padding_state(self) -> dict[str, int]:
        """Read and sum live DP-rank padding snapshots scoped to this server."""
        pattern = os.path.join(self._shm_dir(), f"{self._file_prefix()}_dp*_*.json")
        best_by_rank: dict[int, tuple[float, float, dict[str, int], int | None]] = {}
        any_collapsed_dp = False

        for path in glob.glob(pattern):
            data = ipc.read_json_file(path)
            if data is None:
                continue
            if (
                data.get("server_token") != self.server_token
                or data.get("replica_id") != self.replica_id
            ):
                continue
            pid = data.get("pid")
            if isinstance(pid, int) and not ipc.is_pid_alive(pid):
                with contextlib.suppress(OSError):
                    os.unlink(path)
                continue
            rank = data.get("dp_rank")
            counts = data.get("counts")
            if not isinstance(rank, int) or rank < 0 or not isinstance(counts, dict):
                continue
            started_at = float(data.get("started_at", 0.0) or 0.0)
            raw_dp_size = data.get("dp_size")
            file_dp_size = (
                int(raw_dp_size)
                if isinstance(raw_dp_size, int) and raw_dp_size > 0
                else None
            )
            if file_dp_size is None:
                any_collapsed_dp = True
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            parsed_counts = {
                key: int(counts.get(key, 0)) for key in TpuPaddingCounterTracker.KEYS
            }
            prev = best_by_rank.get(rank)
            if prev is None or (started_at, mtime) >= (prev[0], prev[1]):
                best_by_rank[rank] = (started_at, mtime, parsed_counts, file_dp_size)

        if not best_by_rank:
            with self._lock:
                return self.padding_tracker.as_dict()

        newest_dp_size: int | None = None
        if not any_collapsed_dp:
            newest_start = -1.0
            for started_at, _mtime, _counts, file_dp_size in best_by_rank.values():
                if file_dp_size is not None and started_at >= newest_start:
                    newest_start = started_at
                    newest_dp_size = file_dp_size

        totals = {key: 0 for key in TpuPaddingCounterTracker.KEYS}
        for rank, (_started_at, _mtime, counts, _dp_sz) in best_by_rank.items():
            if newest_dp_size is not None and rank >= newest_dp_size:
                continue
            for key in totals:
                totals[key] += counts[key]
        return totals


_service_lock = threading.Lock()
_padding_service: TpuPaddingService | None = None


def get_padding_service() -> TpuPaddingService:
    """Return the process-wide `TpuPaddingService` singleton."""
    global _padding_service
    with _service_lock:
        if _padding_service is None:
            _padding_service = TpuPaddingService()
        return _padding_service


def reset_padding_service(service: TpuPaddingService | None = None) -> None:
    """Replace or clear the singleton `TpuPaddingService` (for unit tests)."""
    global _padding_service
    with _service_lock:
        old = _padding_service
        _padding_service = service
    if old is not None and old is not service:
        old.close()


class _AgenticTpuPaddingCollector:
    """Prometheus collector exposing server-level TPU round padding counters."""

    _name = "agentic_tpu_padding"

    def __init__(self, service: TpuPaddingService | None = None) -> None:
        self._service = service

    def collect(self) -> Any:
        from prometheus_client.core import CounterMetricFamily

        svc = self._service or get_padding_service()
        counts = svc.sync_padding_state()
        rep = str(svc.replica_id)

        rounds_metric = CounterMetricFamily(
            "vllm:tpu_padding_rounds_total",
            "Total TPU model execution rounds by phase (prompt vs reply)",
            labels=["phase", "replica_id"],
        )
        rounds_metric.add_metric(["prompt", rep], float(counts["prompt_rounds"]))
        rounds_metric.add_metric(["reply", rep], float(counts["reply_rounds"]))
        yield rounds_metric

        tokens_metric = CounterMetricFamily(
            "vllm:tpu_padding_tokens_total",
            "Total TPU scheduled real vs static bucket filler tokens by phase",
            labels=["phase", "kind", "replica_id"],
        )
        tokens_metric.add_metric(
            ["prompt", "real", rep], float(counts["prompt_real_tokens"])
        )
        tokens_metric.add_metric(
            ["prompt", "filler", rep], float(counts["prompt_filler_tokens"])
        )
        tokens_metric.add_metric(
            ["reply", "real", rep], float(counts["reply_real_tokens"])
        )
        tokens_metric.add_metric(
            ["reply", "filler", rep], float(counts["reply_filler_tokens"])
        )
        yield tokens_metric


def _register_padding_collector_on_registry(
    registry: Any, service: TpuPaddingService | None = None
) -> None:
    if getattr(registry, "_agentic_padding_collector_registered", False):
        return
    try:
        registry.register(_AgenticTpuPaddingCollector(service=service))
        registry._agentic_padding_collector_registered = True
    except ValueError:
        pass


def _is_padding_sync_writer(runner: Any) -> bool:
    """Return True only for TPxPP rank 0 within each DP engine."""
    return int(runner.parallel_config.rank) == 0


def _runner_dp_rank(runner: Any) -> int:
    """Return the logical DP replica index, surviving dense-DP rank reset.

    Under dense (non-EP) DP, ``TPUWorker.init_device()`` collapses
    ``parallel_config.data_parallel_rank`` to ``0`` and preserves the replica
    index in ``parallel_config.data_parallel_index``.
    """
    pc = runner.parallel_config
    dp_index = pc.data_parallel_index
    if dp_index is not None:
        return max(0, int(dp_index))
    return max(0, int(pc.data_parallel_rank))


def _runner_dp_size(runner: Any) -> int | None:
    """Return the DP replica count, or ``None`` if collapsed on a non-zero rank."""
    # Deferred import keeps padding_metrics lightweight and avoids importing
    # vllm_torchtpu.utils (and its torch/TPU dependencies) on module load.
    from vllm_torchtpu.utils import get_dp_size

    dp_size = max(1, get_dp_size(runner.parallel_config))
    dp_rank = _runner_dp_rank(runner)
    if dp_rank > 0 and dp_size <= dp_rank:
        return None
    return dp_size


def _is_prompt_chunk(
    *,
    end_index: int,
    num_decode_reqs: int,
    num_windowed_reqs: int | None,
) -> bool:
    """Classify chunk as prompt vs reply (`[decode][spec-verify][prefill/mixed]`)."""
    reply_end = num_decode_reqs if num_windowed_reqs is None else num_windowed_reqs
    return end_index > reply_end


def finish_tpu_padding_warmup(
    runner: Any, service: TpuPaddingService | None = None
) -> None:
    """Mark `TPUModelRunner` warmup complete and initialize rank-0 `/dev/shm` writer."""
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        runner._agentic_padding_ready = False
        runner._agentic_padding_service = None
        return
    runner._agentic_padding_ready = True
    try:
        svc = get_padding_service() if service is None else service
        runner._agentic_padding_service = svc
        if _is_padding_sync_writer(runner):
            svc.init_padding_sync_writer(
                dp_rank=_runner_dp_rank(runner),
                dp_size=_runner_dp_size(runner),
            )
    except Exception as exc:
        logger.warning_once("Agentic telemetry padding writer init failed: %s", exc)


def record_tpu_round_padding(
    runner: Any,
    *,
    end_index: int,
    num_decode_reqs: int,
    real_tokens: int,
    padded_tokens: int,
    num_windowed_reqs: int | None = None,
    service: TpuPaddingService | None = None,
) -> None:
    """Record scheduled real vs static-bucket padded tokens for one TPU chunk."""
    if not getattr(runner, "_agentic_padding_ready", False):
        return
    try:
        real_tokens = int(real_tokens)
        padded_tokens = int(padded_tokens)
        if real_tokens <= 0 or padded_tokens <= 0:
            return

        svc = (
            service
            if service is not None
            else getattr(runner, "_agentic_padding_service", None)
        )
        if svc is None:
            if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
                return
            svc = get_padding_service()
            runner._agentic_padding_service = svc
        svc.on_tpu_round_padded(
            real_tokens,
            padded_tokens,
            is_prompt_round=_is_prompt_chunk(
                end_index=end_index,
                num_decode_reqs=num_decode_reqs,
                num_windowed_reqs=num_windowed_reqs,
            ),
            sync_ipc=_is_padding_sync_writer(runner),
            dp_rank=_runner_dp_rank(runner),
            dp_size=_runner_dp_size(runner),
        )
    except Exception as exc:
        logger.warning_once("Agentic telemetry TPU round padding hook failed: %s", exc)


def register_tpu_padding_collector(
    service: TpuPaddingService | None = None,
    *,
    prometheus_registry: Any = None,
    multiprocess_cls: Any = None,
) -> None:
    """Register the TPU bucket padding collector on Prometheus `/metrics`."""
    reg_target = prometheus_registry
    mp_target = multiprocess_cls
    try:
        if reg_target is None or mp_target is None:
            from prometheus_client import REGISTRY, multiprocess

            if reg_target is None:
                reg_target = REGISTRY
            if mp_target is None:
                mp_target = multiprocess.MultiProcessCollector

        _register_padding_collector_on_registry(reg_target, service=service)
        if not mp_target.__dict__.get("_tpu_agentic_mp_patch", False):
            orig_mp_collect = mp_target.collect

            @functools.wraps(orig_mp_collect)
            def _wrapped_mp_collect(self: Any) -> Any:
                yield from orig_mp_collect(self)
                yield from _AgenticTpuPaddingCollector(service=service).collect()

            mp_target.collect = _wrapped_mp_collect
            mp_target._tpu_agentic_mp_patch = True
    except Exception as exc:
        logger.warning_once(
            "Skipping prometheus_client padding collector registration: %s", exc
        )


def install_tpu_padding_metrics() -> None:
    """Initialize per-server IPC token and Prometheus collector when flag-enabled."""
    if not envs.VLLM_TPU_AGENTIC_TELEMETRY:
        return
    ipc.ensure_server_token()
    register_tpu_padding_collector()
