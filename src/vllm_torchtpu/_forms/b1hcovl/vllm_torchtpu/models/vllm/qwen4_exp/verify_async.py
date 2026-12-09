# SPDX-License-Identifier: Apache-2.0
"""The staged decode's landing verify without a blocking read-back (q38 SVGAP-3 VERIFY-ASYNC).

With QWEN4_EXP_PD_VERIFY_SPLIT_KEYS a staged consumer checks a repacked load
(the first ``VERIFY_FIRST_LOADS`` of each kind, then one in ``VERIFY_EVERY``):
``verify_split_keys`` and ``verify_main_pairs`` gather the load's staging rows
and pool rows on the device (``_read_rows_device``) and read them back with
``.cpu()`` once per ``VERIFY_CHUNK_ROWS`` chunk. Under LAND-OVERLAP that runs at
the landing point, after the step's forward and sampling dispatch, so each
read-back blocks the host until the device has finished that forward, the
landing programs and the gather; then the host compares and hashes the rows
(several MB per load) before it dispatches the draft. A failure only logs.

``VLLM_TPU_VERIFY_ASYNC=1`` (default off), every rank of a staged consumer:

- **Launch** (the same point as today, main thread): the same check rows, the
  same owner rotation (counted at launch), the same read-back programs on the
  same rows (``_read_rows_launch``); each output is copied to the host with
  ``.to("cpu", non_blocking=True)`` and one ``torch.tpu.Event`` is recorded
  behind them (``AsyncTPUCopyState``'s pattern). Nothing waits.
- **Finish** (one daemon thread per consumer, ``q38-verify-async``): waits for
  the event, then the same comparison, digests and 'split-key verify' /
  'packed-main verify' lines as today, in launch order. A full queue
  (``MAX_PENDING`` loads) makes the launch wait for room (counted).

What is the same as without the key (C): every program, its inputs and its
order on the device; the rows checked; the log lines and their content. What
differs: when the host waits for the read-back and compares (on the verify
thread, later), and so when the lines appear. Diagnostic only (a failure never
fails a load, as today). If VERIFY-THIN drops QWEN4_EXP_PD_VERIFY_SPLIT_KEYS,
nothing is verified and this key does nothing (the two are not additive).

Lines: ``q38 VERIFY_ASYNC bind ...`` once per consumer at build (every engine
start, warm compile cache included), and ``q38 VERIFY_ASYNC rank=...`` every
``STATS_EVERY`` finished verify jobs.
"""

import os
import queue
import threading
import time

import numpy as np

try:
    from vllm_torchtpu.logger import init_logger

    logger = init_logger(__name__)
except ImportError:  # loaded by path without the package
    import logging

    logger = logging.getLogger(__name__)

KEY = "VLLM_TPU_VERIFY_ASYNC"
MAX_PENDING = 32
STATS_EVERY = 64
CHECKS = ("verify_split_keys", "verify_main_pairs")

BIND = (
    "q38 VERIFY_ASYNC bind rank=%d tp_rank=%d tp_size=%d pid=%d key=%r async=%d verify=%d "
    "max_pending=%d"
)
STATS = (
    "q38 VERIFY_ASYNC rank=%d tp_rank=%d tp_size=%d pid=%d launched=%d finished=%d checks=%d "
    "failed=%d waited_full=%d pending=%d pending_max=%d lag_ms_mean=%.3f lag_ms_max=%.3f"
)
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off", "")


def enabled() -> bool:
    """The key (envs; read directly when this module is loaded by path)."""
    try:
        from vllm_torchtpu import envs

        return bool(envs.VLLM_TPU_VERIFY_ASYNC)
    except ImportError:
        raw = os.environ.get(KEY, "").strip().lower()
        if raw in _TRUE:
            return True
        if raw in _FALSE:
            return False
        raise ValueError(f"Invalid boolean value {raw!r} for {KEY}") from None


def key_set() -> bool:
    """The key is in the environment (any value): the bind line prints."""
    return KEY in os.environ


def bind_line(rank_fields, on: bool, verify: bool) -> str:
    """The engagement line; ``rank_fields`` = (rank, tp_rank, tp_size, pid). Log only."""
    line = BIND % (*rank_fields, os.environ.get(KEY), int(bool(on)), int(bool(verify)), MAX_PENDING)
    print(line, flush=True)
    return line


class DeviceRowRead:
    """One verify read-back in flight: per chunk ``(stage_dev, pool_dev,
    stage_host, pool_host, k)``, the host copies non-blocking, behind ``event``."""

    def __init__(self, parts, event):
        self._parts = parts
        self._event = event

    def result(self):
        """``(stage, pool)`` uint8 arrays, the bytes ``_read_rows_device`` returns."""
        if self._event is not None:
            self._event.synchronize()
        parts, self._parts, self._event = self._parts, None, None
        stage = np.concatenate([p[2].numpy()[: p[4]] for p in parts])
        pool = np.concatenate([p[3].numpy()[: p[4]] for p in parts])
        return stage, pool


class VerifyRunner:
    """The verify thread of one consumer and its counters."""

    def __init__(self, rank_fields, finish):
        # finish(job): the consumer's comparison and lines of one launched load.
        self._finish = finish
        self._rank = tuple(rank_fields)
        self._q: queue.Queue = queue.Queue(maxsize=MAX_PENDING)
        self._lock = threading.Lock()
        # Launched paired main-KV checks: the owner rotation (today: completed checks).
        self.main_launched = 0
        self.counts = dict(
            launched=0, finished=0, checks=0, failed=0, waited_full=0, pending_max=0,
            lag_ns=0, lag_max_ns=0,
        )
        self._thread = threading.Thread(target=self._loop, name="q38-verify-async", daemon=True)
        self._thread.start()

    def submit(self, job) -> None:
        """Main thread: one launched load ``(t_ns, uuid, num_tokens, skip, items)``."""
        with self._lock:
            self.counts["launched"] += 1
        try:
            self._q.put_nowait(job)
        except queue.Full:
            with self._lock:
                self.counts["waited_full"] += 1
            self._q.put(job)
        with self._lock:
            self.counts["pending_max"] = max(self.counts["pending_max"], self._q.qsize())

    def drain(self, timeout_s: float | None = None) -> bool:
        """Wait until every submitted job has finished (tests, shutdown)."""
        if timeout_s is None:
            self._q.join()
            return True
        end = time.monotonic() + timeout_s
        while self._q.unfinished_tasks:
            if time.monotonic() > end:
                return False
            time.sleep(0.005)
        return True

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            try:
                failed = self._finish(job)
                lag = time.perf_counter_ns() - job[0]
                with self._lock:
                    c = self.counts
                    c["finished"] += 1
                    c["checks"] += len(job[4])
                    c["failed"] += int(failed or 0)
                    c["lag_ns"] += lag
                    c["lag_max_ns"] = max(c["lag_max_ns"], lag)
                    log = c["finished"] % STATS_EVERY == 0
                if log:
                    logger.info("%s", self.stats_line())
            except Exception:  # noqa: BLE001 - the thread must outlive one bad job
                logger.exception("q38 VERIFY_ASYNC rank%d: a verify job failed", self._rank[1])
            finally:
                self._q.task_done()

    def stats_line(self) -> str:
        with self._lock:
            c = dict(self.counts)
        return STATS % (
            *self._rank, c["launched"], c["finished"], c["checks"], c["failed"],
            c["waited_full"], self._q.qsize(), c["pending_max"],
            c["lag_ns"] / max(1, c["finished"]) / 1e6, c["lag_max_ns"] / 1e6,
        )
