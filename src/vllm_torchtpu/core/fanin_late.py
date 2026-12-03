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
"""Reads non-output ranks' step RPC replies one call late in the engine core.

Controlled by ``VLLM_TPU_FANIN_LATE=1`` (default off: nothing patched).

With a KV connector, ``MultiprocExecutor.collective_rpc`` sends
``execute_model`` and ``sample_tokens`` with ``output_rank=None`` so every
worker replies and the aggregator merges ``kv_connector_output`` onto the
output rank's reply. Waiting for and unpickling all non-output ranks on the
critical path delays the next step dispatch.

With this flag enabled (when ``pipeline_parallel_size == 1``), a step RPC's
``get_response`` reads only the output rank's reply and returns it. The
remaining ranks' replies from that call are drained at the start of the next
``get_response`` (preserving FIFO order per rank) and aggregated onto the next
non-empty output-rank reply.

Refused cleanly (warning logged, nothing installed) if
``MultiprocExecutor.collective_rpc`` is already wrapped or its source differs
from the pinned vLLM v0.32.0 digest. Host-only; excluded from the compile key.
"""

from __future__ import annotations

import collections
import hashlib
import importlib
import inspect
import pickle
import time
from collections.abc import Sized
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LATE_METHODS = ("execute_model", "sample_tokens")
# sha256 of vLLM v0.32.0 MultiprocExecutor.collective_rpc source (blank lines
# dropped and lines right-stripped).
SOURCE_SHA256 = "e24890821c673f3e62b74979f59e267acc4c71a1ea057f010c2a034d0441c4ab"
LOG_EVERY = 5000
_FUTURE_HAS_HOOKS = False
_PATCH_FLAG = "_tpu_fanin_late_patch"

stats: dict[str, int] = {
    "late": 0,
    "full": 0,
    "drained": 0,
    "carried": 0,
    "dropped": 0,
    "drain_ns": 0,
    "drains": 0,
}


def enabled() -> bool:
    return bool(envs.VLLM_TPU_FANIN_LATE)


def source_sha256(fn: Any) -> str:
    src = inspect.getsource(fn)
    norm = "\n".join(line.rstrip() for line in src.splitlines() if line.strip())
    return hashlib.sha256(norm.encode()).hexdigest()


def _st(executor: Any) -> dict[str, Any]:
    st = executor.__dict__.get("_tpu_fanin_late")
    if st is None:
        # pending: (ranks still to read, keep their replies) in call order;
        # carry: drained late replies waiting to be aggregated.
        st = {"pending": collections.deque(), "carry": []}
        executor.__dict__["_tpu_fanin_late"] = st
    return st


def make_collective_rpc() -> Any:
    """Return vLLM v0.32.0 ``MultiprocExecutor.collective_rpc`` with late fan-in.

    v0.32.0 has no fault-tolerance statuses (``FAILURE_WITH_KV_OUTPUT``) and its
    ``FutureWrapper`` takes no readiness hooks; both are used only when present.
    """
    cloudpickle = importlib.import_module("cloudpickle")
    from vllm.v1.executor.multiproc_executor import FutureWrapper, WorkerProc
    from vllm.v1.outputs import KVConnectorOutput

    global _FUTURE_HAS_HOOKS
    _FUTURE_HAS_HOOKS = (
        "response_ready" in inspect.signature(FutureWrapper.__init__).parameters
    )

    def collective_rpc(
        self: Any,
        method: Any,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: Any = None,
        ec_output_aggregator: Any = None,
    ) -> Any:
        assert self.rpc_broadcast_mq is not None, (
            "collective_rpc should not be called on follower node"
        )
        if self.is_failed:
            raise RuntimeError("Executor failed.")
        deadline = None if timeout is None else time.monotonic() + timeout
        kwargs = kwargs or {}
        st = _st(self)
        aggregators = [a for a in (kv_output_aggregator, ec_output_aggregator) if a]
        rank = unique_reply_rank or 0
        output_rank = None if aggregators else unique_reply_rank
        pp = getattr(
            getattr(getattr(self, "vllm_config", None), "parallel_config", None),
            "pipeline_parallel_size",
            1,
        )
        late_ok = bool(aggregators) and method in LATE_METHODS and pp == 1

        if isinstance(method, str):
            send_method = method
        else:
            send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
        self.rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank))
        mqs = self.response_mqs

        def _ft_enabled() -> bool:
            pc = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
            return bool(getattr(pc, "enable_fault_tolerance", False)) and not (
                self.is_failed
            )

        def read(r: int) -> tuple[bool, Any, bool]:
            """Read rank ``r``'s reply.

            Returns ``(failed, payload, has_payload)``. Raises immediately when
            fault tolerance is disabled, matching upstream behavior.
            """
            dequeue_timeout = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            try:
                status, result = mqs[r].dequeue(timeout=dequeue_timeout)
            except TimeoutError as e:
                raise TimeoutError(f"RPC call to {method} timed out.") from e

            if status is not None and status == getattr(
                WorkerProc.ResponseStatus, "FAILURE_WITH_KV_OUTPUT", None
            ):
                if not _ft_enabled():
                    raise RuntimeError("Worker failed with KV connector output")
                assert isinstance(result, KVConnectorOutput)
                return True, result, True
            if status != WorkerProc.ResponseStatus.SUCCESS:
                if not _ft_enabled():
                    raise RuntimeError(
                        f"Worker failed with error '{result}', please check the"
                        " stack trace above for the root cause"
                    )
                return True, None, False
            return False, result, True

        def _raise_on_failures(responses: list[Any]) -> None:
            kv_connector_outputs: list[Any] = []
            for resp in responses:
                if isinstance(resp, KVConnectorOutput):
                    kv_connector_outputs.append(resp)
                elif resp is not None and hasattr(resp, "kv_connector_output"):
                    kv_output = resp.kv_connector_output
                    if kv_output is not None:
                        kv_connector_outputs.append(kv_output)
            if kv_connector_outputs and kv_output_aggregator is not None:
                kv_output_aggregator.ft_defer_kv_connector_outputs(kv_connector_outputs)
            raise RuntimeError("One or more workers failed")

        def drain() -> None:
            """Drain earlier calls' unread replies, oldest call first."""
            while st["pending"]:
                ranks, keep = st["pending"].popleft()
                drained_resps: list[Any] = []
                has_failure = False
                for r in ranks:
                    failed, result, has_payload = read(r)
                    stats["drained"] += 1
                    if failed:
                        has_failure = True
                        if has_payload:
                            drained_resps.append(result)
                        continue
                    drained_resps.append(result)
                    if keep and result:
                        st["carry"].append(result)
                        stats["carried"] += 1
                    elif result:
                        stats["dropped"] += 1
                if has_failure:
                    _raise_on_failures(drained_resps)

        def get_response() -> Any:
            if st["pending"]:
                t0 = time.perf_counter_ns()
                drain()
                stats["drain_ns"] += time.perf_counter_ns() - t0
                stats["drains"] += 1
            if output_rank is not None:
                failed, result, has_payload = read(output_rank)
                if failed:
                    _raise_on_failures([result] if has_payload else [])
                return result
            if late_ok:
                failed, result, has_payload = read(rank)
                if failed:
                    _raise_on_failures([result] if has_payload else [])
                st["pending"].append(
                    ([r for r in range(len(mqs)) if r != rank], bool(result))
                )
                stats["late"] += 1
                if stats["late"] % LOG_EVERY == 0:
                    logger.info(
                        "FANIN_LATE late=%d full=%d drained=%d carried=%d "
                        "dropped=%d drain_ms_mean=%.3f",
                        stats["late"],
                        stats["full"],
                        stats["drained"],
                        stats["carried"],
                        stats["dropped"],
                        stats["drain_ns"] / 1e6 / max(1, stats["drains"]),
                    )
                return [result]

            responses: list[Any] = []
            has_failure = False
            for r in range(len(mqs)):
                failed, result, has_payload = read(r)
                if failed:
                    has_failure = True
                    if has_payload:
                        responses.append(result)
                else:
                    responses.append(result)
            if has_failure:
                _raise_on_failures(responses)
            return responses

        if aggregators:

            def aggregate(outputs: Any) -> Any:
                idx = rank if len(outputs) == len(mqs) else 0
                if not outputs[idx]:
                    return outputs[idx]
                merged = list(outputs) + st["carry"]
                st["carry"] = []
                result = outputs[idx]
                for a in aggregators:
                    result = a.aggregate(merged, output_rank=idx)
                return result

        else:

            def aggregate(outputs: Any) -> Any:
                return outputs

        wait_mqs = (
            (mqs[output_rank],)
            if output_rank is not None
            else (mqs[rank],)
            if late_ok
            else mqs
        )

        def wait_for_response(pending: Sized, wait_deadline: float) -> None:
            for mq in wait_mqs:
                if not mq.readable():
                    mq.spin_until_readable(pending, wait_deadline)
                    return

        hooks: dict[str, Any] = {}
        if _FUTURE_HAS_HOOKS:
            hooks = {
                "response_ready": lambda: all(mq.readable() for mq in wait_mqs),
                "wait_for_response": wait_for_response,
            }
        future = FutureWrapper(
            self.futures_queue,
            get_response=get_response,
            aggregate=aggregate,
            **hooks,
        )
        return future if non_block else future.result()

    setattr(collective_rpc, _PATCH_FLAG, True)
    return collective_rpc


def engaged(executor: Any) -> str:
    """Return ``''`` when late reads apply to ``executor``, else the reason not."""
    if executor is None:
        return "no model executor"
    if not getattr(getattr(type(executor), "collective_rpc", None), _PATCH_FLAG, False):
        return (
            f"executor {type(executor).__name__} does not use patched "
            "MultiprocExecutor.collective_rpc"
        )
    if getattr(executor, "kv_output_aggregator", None) is None:
        return "no KV connector aggregator (every step RPC has a single reply)"
    pp = getattr(
        getattr(getattr(executor, "vllm_config", None), "parallel_config", None),
        "pipeline_parallel_size",
        1,
    )
    if pp != 1:
        return f"pipeline parallel size {pp}"
    return ""


def _patch_engine_core_proc() -> None:
    from vllm.v1.engine.core import EngineCoreProc

    init = EngineCoreProc.__init__
    if getattr(init, _PATCH_FLAG, False):
        return

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        ex: Any = getattr(self, "model_executor", None)
        why = engaged(ex)
        if why:
            logger.warning(
                "FANIN_LATE not engaged: %s; replies are read as before", why
            )
        else:
            assert ex is not None
            logger.info(
                "FANIN_LATE engaged: non-output ranks' step replies read one "
                "call late (%d workers, output rank %s, %s)",
                len(ex.response_mqs),
                getattr(ex, "output_rank", 0),
                type(ex).__name__,
            )

    setattr(__init__, _PATCH_FLAG, True)
    __init__.__dict__["__wrapped__"] = init
    EngineCoreProc.__init__ = __init__  # type: ignore[method-assign]


def patch_fanin_late() -> bool:
    """Install the engine_core patch; a no-op unless VLLM_TPU_FANIN_LATE=1."""
    if not enabled():
        return False
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    orig = MultiprocExecutor.collective_rpc
    if getattr(orig, _PATCH_FLAG, False):
        return True
    if getattr(
        orig, "__module__", ""
    ) != "vllm.v1.executor.multiproc_executor" or hasattr(orig, "__wrapped__"):
        logger.warning(
            "VLLM_TPU_FANIN_LATE refused: MultiprocExecutor.collective_rpc is "
            "already wrapped; replies are read as before"
        )
        return False
    sha = source_sha256(orig)
    if sha != SOURCE_SHA256:
        logger.warning(
            "VLLM_TPU_FANIN_LATE refused: MultiprocExecutor.collective_rpc "
            "source %s differs from %s; replies are read as before",
            sha[:12],
            SOURCE_SHA256[:12],
        )
        return False
    fn = make_collective_rpc()
    fn.__wrapped__ = orig
    MultiprocExecutor.collective_rpc = fn  # type: ignore[method-assign]
    _patch_engine_core_proc()
    logger.info(
        "VLLM_TPU_FANIN_LATE=1: step replies of non-output ranks are read one call late"
    )
    return True
