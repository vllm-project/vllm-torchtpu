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
"""Observe full MTP5 verification steps without changing scheduling decisions."""

import atexit
import contextlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import TextIO

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

_STOP = object()


class _StepWriter:
    """Write JSONL step records on a background thread with a single handle."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._queue: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._stopped = False
        self._error: Exception | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"glm54-step-writer-{path.stem}",
            daemon=True,
        )
        self._thread.start()
        atexit.register(self.close)

    def enqueue(self, record: list[object]) -> None:
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._closed or self._stopped:
                raise RuntimeError("Step writer is closed")
            self._queue.put(record)

    def flush(self) -> None:
        done: threading.Event | None = None
        with self._lock:
            if self._error is not None:
                raise self._error
            if not self._closed and not self._stopped:
                done = threading.Event()
                self._queue.put(done)
        if done is not None:
            done.wait()
        else:
            self._thread.join()
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        atexit.unregister(self.close)
        with self._lock:
            if not self._closed:
                self._closed = True
                if not self._stopped:
                    self._queue.put(_STOP)
        self._thread.join()
        if self._error is not None:
            raise self._error

    def _drain_batch(self) -> tuple[list[list[object]], list[threading.Event], bool]:
        item = self._queue.get()
        batch: list[list[object]] = []
        flushes: list[threading.Event] = []
        while True:
            if item is _STOP:
                return batch, flushes, True
            if isinstance(item, threading.Event):
                flushes.append(item)
            else:
                assert isinstance(item, list)
                batch.append(item)
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return batch, flushes, False

    def _run(self) -> None:
        pending_flushes: list[threading.Event] = []
        try:
            with contextlib.ExitStack() as stack:
                stream: TextIO | None = None
                while True:
                    batch, pending_flushes, stop = self._drain_batch()
                    if batch:
                        if stream is None:
                            self._path.parent.mkdir(parents=True, exist_ok=True)
                            stream = stack.enter_context(
                                self._path.open("a", encoding="utf-8")
                            )
                        stream.write("".join(json.dumps(row) + "\n" for row in batch))
                        stream.flush()
                    elif pending_flushes and stream is not None:
                        stream.flush()
                    for event in pending_flushes:
                        event.set()
                    pending_flushes = []
                    if stop:
                        break
        except Exception as exc:
            with self._lock:
                self._error = exc
        finally:
            with self._lock:
                self._stopped = True
                for event in pending_flushes:
                    event.set()
                while True:
                    try:
                        leftover = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(leftover, threading.Event):
                        leftover.set()


def _step_log_path(dp: int) -> Path:
    base = os.environ.get("GLM54_STEP_LOG_DIR", "").strip() or os.environ["RESULT_DIR"]
    return Path(base) / f"host-{os.environ['HOST_RANK']}" / f"steps-{dp}.jsonl"


class VerifyScheduler(AsyncScheduler):
    _full_steps = 0
    _step = 0
    _record = False
    _step_writer: _StepWriter | None = None

    def _get_step_writer(self) -> _StepWriter:
        writer = self._step_writer
        if writer is None:
            dp = self.parallel_config.data_parallel_rank
            writer = _StepWriter(_step_log_path(dp))
            self._step_writer = writer
        return writer

    def flush_step_log(self) -> None:
        if self._step_writer is not None:
            self._step_writer.flush()

    def shutdown(self) -> None:
        writer = self._step_writer
        self._step_writer = None
        try:
            if writer is not None:
                writer.close()
        finally:
            parent_shutdown = getattr(super(), "shutdown", None)
            if parent_shutdown is not None:
                parent_shutdown()

    def update_from_output(self, scheduler_output, model_runner_output):
        rows = scheduler_output.num_scheduled_tokens
        drafts = scheduler_output.scheduled_spec_decode_tokens
        full = (
            len(rows) == 8
            and all(n == 6 for n in rows.values())
            and all(len(drafts.get(key, ())) == 5 for key in rows)
        )
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        self._step += 1
        if self._record and any(
            "glm54-benchmark-" in key or "glm54-replay-" in key for key in rows
        ):
            # Timestamp completions, including partial batches, so the reducer
            # can reject gaps and never count a truncated final step.
            timestamp = time.time_ns()
            returned = {
                item.request_id: len(item.new_token_ids)
                for batch in outputs.values()
                for item in batch.outputs
                if item.request_id in rows
                and item.finish_reason is None
                and item.new_token_ids
            }
            self._get_step_writer().enqueue(
                [
                    self._step,
                    timestamp,
                    full,
                    {key: returned.get(key) for key in rows},
                ]
            )
        if full:
            counts = [
                len(item.new_token_ids)
                for batch in outputs.values()
                for item in batch.outputs
                if item.request_id in rows and item.new_token_ids
            ]
            self._full_steps += 1
            # Standalone script loggers can inherit WARNING in engine workers.
            # Sample long runs so diagnostics do not dominate the step time.
            if self._full_steps == 1 or self._full_steps % 100 == 0:
                sys.stdout.write(
                    f"GLM Loop verify rows=48 pid={os.getpid()} "
                    f"full_steps={self._full_steps} returned={counts}\n"
                )
                sys.stdout.flush()
        return outputs


class RecordingScheduler(VerifyScheduler):
    """Opt in to local JSONL output only on instrumented multihost runs."""

    _record = True
