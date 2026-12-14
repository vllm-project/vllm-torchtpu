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
"""Liveness of the pipeline wave driven by the engine's batch queue.

The engine side is the real push and settle wrapper (``pp_push``) around a
fake executor that broadcasts every call to one thread per stage and reads
the replies in call order, every worker's for ``execute_model`` and
``sample_tokens`` (a KV connector is attached) and the last stage's for a
push or settle. The engine loop follows vLLM's ``step_with_batch_queue``,
zero-token steps included. Each worker runs the real ``PPWave`` with every
stage draining before its hand-offs and stage 0 launching from its helper
thread. The devices are modelled by ``_Slice``: a launch completes once
every stage has issued the same launch number, a drain waits for the
caller's own launches up to its fence to complete and then joins one world
barrier, as ``_drain_slice`` does on a multi-chip stage.
"""

import queue
import random
import threading
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import pp_push, pp_wave

HIDDEN = 8
MAX_ROWS = 64
BUCKETS = (8, 16, 32, 64)
TIMEOUT_S = 20.0
_STOP = object()


class _Slice:
    def __init__(self, size: int):
        self.issued = [0] * size
        self.cv = threading.Condition()
        self.barrier = threading.Barrier(size, timeout=TIMEOUT_S)
        self.local = threading.local()

    def issue(self, rank: int) -> None:
        with self.cv:
            self.issued[rank] += 1
            self.cv.notify_all()

    def fence(self) -> tuple[int, int]:
        rank = self.local.rank
        with self.cv:
            return rank, self.issued[rank]

    def drain(self, fence: tuple[int, int] | None = None) -> None:
        rank, upto = fence if fence is not None else self.fence()
        with self.cv:
            if not self.cv.wait_for(
                lambda: min(self.issued) >= upto, timeout=TIMEOUT_S
            ):
                raise TimeoutError(
                    f"rank {rank}: launch {upto} never completed, issued {self.issued}"
                )
        self.barrier.wait()


class _Reply(Future):
    """One call's replies, read in call order like vLLM's FutureWrapper."""

    def __init__(self, executor, method: str, ranks: list[int]):
        super().__init__()
        self.executor = executor
        self.method = method
        self.ranks = ranks
        executor.futures.appendleft(self)

    def _wait_for_response(self) -> None:
        for rank in self.ranks:
            try:
                self.executor.replies[rank].get(timeout=TIMEOUT_S)
            except queue.Empty:
                self.set_exception(
                    TimeoutError(f"{self.method}: rank {rank} never replied")
                )
                return
        self.set_result(self.method)

    def result(self, timeout=None):
        while not self.done():
            self.executor.futures.pop()._wait_for_response()
        return super().result()


def _executor_class(size: int):
    class Executor:
        def __init__(self, worker_queues):
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(pipeline_parallel_size=size)
            )
            self.output_rank = size - 1
            self.worker_queues = worker_queues
            self.replies = [queue.Queue() for _ in range(size)]
            self.futures: deque = deque()

        def _call(self, method, payload, reply_rank):
            for q in self.worker_queues:
                q.put((method, payload, reply_rank))
            ranks = list(range(size)) if reply_rank is None else [reply_rank]
            return _Reply(self, method, ranks)

        def execute_model(self, scheduler_output, non_block=False):
            future = self._call("execute_model", scheduler_output, None)
            return future if non_block else future.result()

        def sample_tokens(self, grammar_output, non_block=False):
            future = self._call("sample_tokens", None, None)
            return future if non_block else future.result()

        def collective_rpc(self, method, non_block=False, unique_reply_rank=None):
            future = self._call(method, None, unique_reply_rank)
            return future if non_block else future.result()

    return Executor


class _Scheduler:
    """Random steps: a real step runs one or two forwards, a zero-token step
    none; requests arrive in bursts with idle gaps between them."""

    def __init__(self, rng: random.Random, bursts: int, p_empty: float):
        self.rng = rng
        self.bursts_left = bursts
        self.p_empty = p_empty
        self.left = 0

    def has_requests(self) -> bool:
        return self.left > 0

    def schedule(self):
        self.left -= 1
        if self.rng.random() < self.p_empty:
            return SimpleNamespace(total_num_scheduled_tokens=0, chunks=())
        chunks = tuple(
            self.rng.choice(BUCKETS) for _ in range(2 if self.rng.random() < 0.1 else 1)
        )
        return SimpleNamespace(total_num_scheduled_tokens=sum(chunks), chunks=chunks)

    def arrivals(self) -> bool:
        if self.bursts_left == 0:
            return False
        self.bursts_left -= 1
        self.left = self.rng.randint(1, 40)
        return True


def _engine(executor, scheduler: _Scheduler, batch_queue_size: int) -> int:
    """vLLM's step_with_batch_queue without structured output; returns the
    number of steps dispatched."""
    batch_queue: deque = deque()
    dispatched = 0
    while True:
        if scheduler.has_requests():
            scheduler_output = scheduler.schedule()
            dispatched += 1
            exec_future = executor.execute_model(scheduler_output, non_block=True)
            executed = scheduler_output.total_num_scheduled_tokens > 0
            future = (
                executor.sample_tokens(None, non_block=True)
                if executed
                else exec_future
            )
            batch_queue.appendleft(future)
            if len(batch_queue) < batch_queue_size and (
                executed or scheduler.has_requests()
            ):
                continue
        elif not batch_queue:
            if not scheduler.arrivals():
                return dispatched
            continue
        batch_queue.pop().result()


def _worker(rank, wave, calls, replies, devices, errors):
    devices.local.rank = rank
    try:
        while True:
            msg = calls.get()
            if msg is _STOP:
                return
            method, payload, reply_rank = msg
            if method == "execute_model":
                with wave.step():
                    for rows in payload.chunks:
                        wave.start_forward(rows)
                        if wave.rank == wave.last:
                            wave.end_forward(None, rows)
                        else:
                            outgoing = {
                                "hidden_states": torch.zeros(rows, HIDDEN),
                                "residual": torch.zeros(rows, HIDDEN),
                            }
                            wave.end_forward(outgoing, rows)
            elif method == "sample_tokens":
                with wave.step():
                    pass
            elif method == "pp_push":
                wave.push()
            elif method == "pp_settle":
                wave.settle()
            else:
                raise AssertionError(method)
            if reply_rank is None or reply_rank == rank:
                replies[rank].put(method)
    except BaseException as exc:  # reported by the test thread
        errors.append((rank, exc))


def _build(monkeypatch, size: int):
    devices = _Slice(size)
    current = {}
    monkeypatch.setattr(pp_wave, "stage_chips", lambda: 4)
    monkeypatch.setattr(pp_wave, "_drain_slice", devices.drain)
    monkeypatch.setattr(pp_wave, "_fence", devices.fence)
    monkeypatch.setattr(pp_wave, "_flush", lambda tensors: None)
    monkeypatch.setattr(pp_wave, "get_or_create_pp_mesh", lambda: None)

    def permute_op(mesh, num_tensors=1, rank=None):
        rank = current["rank"]

        def op(*xs):
            devices.issue(rank)
            return tuple(torch.zeros_like(x) for x in xs)

        return op

    monkeypatch.setattr(pp_wave, "pp_permute_op", permute_op)
    monkeypatch.setattr(pp_wave, "_launch_now", lambda op, carried: op(*carried))
    from vllm.distributed import parallel_state

    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=current["rank"], world_size=size),
    )
    template = {
        "hidden_states": ((HIDDEN,), torch.float32),
        "residual": ((HIDDEN,), torch.float32),
    }
    waves = []
    for rank in range(size):
        current["rank"] = rank
        waves.append(pp_wave.PPWave(torch.device("cpu"), MAX_ROWS, template))
    assert waves[0].async_handoff and all(w.drain_before_handoff for w in waves)

    from vllm.v1.executor import multiproc_executor

    executor_cls = _executor_class(size)
    monkeypatch.setattr(multiproc_executor, "MultiprocExecutor", executor_cls)
    monkeypatch.setattr(pp_push, "_widen_rpc_ring", lambda stages, extra=0: None)
    pp_push.patch_executor_for_pp_wave(
        SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=size))
    )
    calls = [queue.Queue() for _ in range(size)]
    executor = executor_cls(calls)
    return devices, waves, executor, calls


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("p_empty", [0.0, 0.3, 0.7])
@pytest.mark.parametrize("seed", range(4))
def test_the_engine_loop_never_waits_on_a_step_the_wave_cannot_finish(
    monkeypatch, size, p_empty, seed
):
    devices, waves, executor, calls = _build(monkeypatch, size)
    errors: list = []
    threads = [
        threading.Thread(
            target=_worker,
            args=(rank, waves[rank], calls[rank], executor.replies, devices, errors),
            daemon=True,
        )
        for rank in range(size)
    ]
    for t in threads:
        t.start()
    scheduler = _Scheduler(random.Random(seed * 101 + size), bursts=6, p_empty=p_empty)
    try:
        dispatched = _engine(executor, scheduler, batch_queue_size=size)
        # The last wait may have been on a zero-token step, which sends
        # nothing; close the burst so every stage ends level.
        settle = pp_push.wave_state(executor).settle(executor)
        if settle is not None:
            settle.result()
    finally:
        for q in calls:
            q.put(_STOP)
        for t in threads:
            t.join(timeout=TIMEOUT_S)
    assert not errors, errors
    assert not any(t.is_alive() for t in threads)
    assert dispatched > 0
    assert len({w.launches for w in waves}) == 1, [w.launches for w in waves]
    assert waves[0]._async_idle()
    assert devices.issued == [waves[0].launches] * size
