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
"""Reads non-output ranks' step RPC replies one call late in TpuMultiprocExecutor.

Controlled by ``additional_config['tpu_fanin_late']`` (bool, default off).
Engages only with ``kv_output_aggregator``, ``len(response_mqs) > 1``,
``pipeline_parallel_size == 1``, and non-sync-KV-load steps; drains before
idle and preserves unread ranks on timeout. Host-only; excluded from compile key.
"""

from __future__ import annotations

import collections
import importlib
import pickle
import time
from collections.abc import Sized
from typing import Any

from vllm_torchtpu.additional_config_flags import (
    FANIN_LATE_KEY,
    additional_config_bool,
)
from vllm_torchtpu.core import spin_wait
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TODO(https://github.com/vllm-project/vllm/issues/79385): Remove once vLLM
# supports late non-output-rank reply fan-in natively in MultiprocExecutor.

LATE_METHODS = ("execute_model", "sample_tokens")
# sha256 of vLLM v0.34.0 MultiprocExecutor.collective_rpc normalized source.
SOURCE_SHA256 = "f7678f5e63212be9a1bc11d2e32b51dd38aacd2fd7893a86199ef0c7c1884be1"
LOG_EVERY = 5000

stats: dict[str, int] = {
    "late": 0,
    "full": 0,
    "drained": 0,
    "carried": 0,
    "dropped": 0,
    "drain_ns": 0,
    "drains": 0,
}


def enabled(vllm_config: Any) -> bool:
    return additional_config_bool(vllm_config, FANIN_LATE_KEY)


def _st(executor: Any) -> dict[str, Any]:
    st = executor.__dict__.get("_tpu_fanin_late")
    if st is None:
        # pending: deque of (deque[int] remaining ranks, keep replies,
        # partial {resps, carry, failed, deadline} preserved across drain timeouts)
        st = {
            "pending": collections.deque(),
            "carry": [],
            "sync_kv_step": False,
        }
        executor.__dict__["_tpu_fanin_late"] = st
    return st


def _min_deadline(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _ft_on(executor: Any) -> bool:
    return (
        bool(executor.vllm_config.parallel_config.enable_fault_tolerance)
        and not executor.is_failed
    )


def _make_pending_entry(
    ranks: Any, keep: bool, deadline: float | None
) -> tuple[collections.deque[int], bool, dict[str, Any]]:
    return (
        collections.deque(ranks),
        keep,
        {"resps": [], "carry": [], "failed": False, "deadline": deadline},
    )


def _is_sync_kv_load_step(
    method: Any, args: tuple[Any, ...], st: dict[str, Any]
) -> bool:
    if method == "execute_model" and args:
        is_sync = bool(args[0].has_sync_kv_loads)
        st["sync_kv_step"] = is_sync
        return is_sync
    if method == "sample_tokens" and st["sync_kv_step"]:
        st["sync_kv_step"] = False
        return True
    return False


def _read_rank(
    executor: Any,
    mq: Any,
    method: Any,
    deadline: float | None,
    WorkerProc: Any,
    KVConnectorOutput: Any,
) -> tuple[bool, Any, bool]:
    ft_on = _ft_on(executor)
    dequeue_timeout = (
        None if deadline is None else max(0.0, deadline - time.monotonic())
    )
    try:
        status, result = mq.dequeue(timeout=dequeue_timeout)
    except TimeoutError as e:
        raise TimeoutError(f"RPC call to {method} timed out.") from e

    if status == WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT:
        if not ft_on:
            raise RuntimeError("Worker failed with KV connector output")
        assert isinstance(result, KVConnectorOutput)
        return True, result, True
    if status != WorkerProc.ResponseStatus.SUCCESS:
        if not ft_on:
            raise RuntimeError(
                f"Worker failed with error '{result}', please check the"
                " stack trace above for the root cause"
            )
        return True, None, False
    return False, result, True


def _defer_kv_outputs(
    executor: Any,
    responses: list[Any],
    KVConnectorOutput: Any,
) -> None:
    kv_connector_outputs: list[Any] = []
    for resp in responses:
        if isinstance(resp, KVConnectorOutput):
            kv_connector_outputs.append(resp)
        elif resp is not None and hasattr(resp, "kv_connector_output"):
            kv_output = resp.kv_connector_output
            if kv_output is not None:
                kv_connector_outputs.append(kv_output)
    agg = executor.kv_output_aggregator
    if kv_connector_outputs and agg is not None:
        agg.ft_defer_kv_connector_outputs(kv_connector_outputs)


def _raise_on_failures(
    executor: Any,
    responses: list[Any],
    KVConnectorOutput: Any,
) -> None:
    _defer_kv_outputs(executor, responses, KVConnectorOutput)
    raise RuntimeError("One or more workers failed")


def _salvage_after_drain_failure(
    executor: Any,
    expected_ranks: tuple[int, ...],
    method: Any,
    deadline: float | None,
    WorkerProc: Any,
    KVConnectorOutput: Any,
) -> None:
    """Drain/salvage remaining pending entries and the broadcast RPC on FT failure."""
    st = _st(executor)
    st["pending"].append(_make_pending_entry(expected_ranks, False, deadline))
    mqs = executor.response_mqs
    salvage: list[Any] = []
    while st["pending"]:
        ranks, _, partial = st["pending"][0]
        pending_deadlines = [
            p["deadline"] for _, _, p in st["pending"] if p.get("deadline") is not None
        ]
        eff_deadline = _min_deadline(
            deadline, min(pending_deadlines) if pending_deadlines else None
        )
        while ranks:
            r = ranks[0]
            try:
                _, result, has_payload = _read_rank(
                    executor,
                    mqs[r],
                    method,
                    eff_deadline,
                    WorkerProc,
                    KVConnectorOutput,
                )
            except TimeoutError:
                _defer_kv_outputs(executor, salvage, KVConnectorOutput)
                return
            ranks.popleft()
            stats["drained"] += 1
            if has_payload:
                salvage.append(result)
        st["pending"].popleft()
    _defer_kv_outputs(executor, salvage, KVConnectorOutput)


def drain_pending(
    executor: Any,
    *,
    method: Any = "idle_drain",
    deadline: float | None = None,
) -> None:
    """Drain unread late replies in FIFO order; preserves remaining ranks on timeout."""
    from vllm.v1.executor.multiproc_executor import WorkerProc
    from vllm.v1.outputs import KVConnectorOutput

    st = _st(executor)
    if not st["pending"]:
        return
    mqs = executor.response_mqs
    t0 = time.perf_counter_ns()
    while st["pending"]:
        ranks, keep, partial = st["pending"][0]
        pending_deadlines = [
            p["deadline"] for _, _, p in st["pending"] if p.get("deadline") is not None
        ]
        eff_deadline = _min_deadline(
            deadline, min(pending_deadlines) if pending_deadlines else None
        )
        drained_resps: list[Any] = partial["resps"]
        entry_carry: list[Any] = partial["carry"]
        while ranks:
            r = ranks[0]
            failed, result, has_payload = _read_rank(
                executor, mqs[r], method, eff_deadline, WorkerProc, KVConnectorOutput
            )
            ranks.popleft()
            stats["drained"] += 1
            if failed:
                partial["failed"] = True
                if has_payload:
                    drained_resps.append(result)
                continue
            drained_resps.append(result)
            if keep and result:
                entry_carry.append(result)
            elif result:
                stats["dropped"] += 1
        st["pending"].popleft()
        if partial["failed"]:
            _raise_on_failures(executor, drained_resps, KVConnectorOutput)
        if entry_carry:
            st["carry"].extend(entry_carry)
            stats["carried"] += len(entry_carry)
    stats["drain_ns"] += time.perf_counter_ns() - t0
    stats["drains"] += 1


def drain_on_idle(engine: Any) -> None:
    """Drain any pending late replies before the engine core blocks on idle."""
    ex = engine.model_executor
    st = ex.__dict__.get("_tpu_fanin_late")
    if st and st["pending"]:
        drain_pending(ex, method="idle_drain")


def collective_rpc_late(
    executor: Any,
    method: Any,
    timeout: float | None = None,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    non_block: bool = False,
    unique_reply_rank: int | None = None,
    kv_output_aggregator: Any = None,
    ec_output_aggregator: Any = None,
) -> Any:
    """``MultiprocExecutor.collective_rpc`` with late non-output-rank fan-in."""
    cloudpickle = importlib.import_module("cloudpickle")
    from vllm.v1.executor.multiproc_executor import FutureWrapper, WorkerProc
    from vllm.v1.outputs import KVConnectorOutput

    assert executor.rpc_broadcast_mq is not None, (
        "collective_rpc should not be called on follower node"
    )
    if executor.is_failed:
        raise RuntimeError("Executor failed.")
    deadline = None if timeout is None else time.monotonic() + timeout
    kwargs = kwargs or {}
    st = _st(executor)
    aggregators = [a for a in (kv_output_aggregator, ec_output_aggregator) if a]
    rank = unique_reply_rank or 0
    output_rank = None if aggregators else unique_reply_rank
    mqs = executor.response_mqs
    pp = executor.vllm_config.parallel_config.pipeline_parallel_size
    sync_kv = _is_sync_kv_load_step(method, args, st)
    late_ok = (
        kv_output_aggregator is not None
        and ec_output_aggregator is None
        and len(mqs) > 1
        and method in LATE_METHODS
        and pp == 1
        and not sync_kv
    )

    if isinstance(method, str):
        send_method = method
    else:
        send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
    executor.rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank))

    expected_ranks = (
        (output_rank,) if output_rank is not None else tuple(range(len(mqs)))
    )

    def get_response() -> Any:
        if st["pending"]:
            try:
                drain_pending(executor, method=method, deadline=deadline)
            except TimeoutError:
                st["pending"].append(
                    _make_pending_entry(expected_ranks, False, deadline)
                )
                raise
            except RuntimeError:
                if _ft_on(executor):
                    _salvage_after_drain_failure(
                        executor,
                        expected_ranks,
                        method,
                        deadline,
                        WorkerProc,
                        KVConnectorOutput,
                    )
                raise
        if output_rank is not None:
            failed, result, has_payload = _read_rank(
                executor,
                mqs[output_rank],
                method,
                deadline,
                WorkerProc,
                KVConnectorOutput,
            )
            if failed:
                _raise_on_failures(
                    executor, [result] if has_payload else [], KVConnectorOutput
                )
            return result
        if late_ok:
            failed, result, has_payload = _read_rank(
                executor, mqs[rank], method, deadline, WorkerProc, KVConnectorOutput
            )
            if failed:
                # Output rank failed with FT active; drain non-output ranks so
                # their replies are not orphaned and KV outputs are salvaged.
                fail_resps = [result] if has_payload else []
                for r in range(len(mqs)):
                    if r == rank:
                        continue
                    _, other_res, other_has = _read_rank(
                        executor,
                        mqs[r],
                        method,
                        deadline,
                        WorkerProc,
                        KVConnectorOutput,
                    )
                    if other_has:
                        fail_resps.append(other_res)
                _raise_on_failures(executor, fail_resps, KVConnectorOutput)
            st["pending"].append(
                _make_pending_entry(
                    (r for r in range(len(mqs)) if r != rank),
                    bool(result),
                    deadline,
                )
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

        stats["full"] += 1
        responses: list[Any] = []
        has_failure = False
        for r in range(len(mqs)):
            failed, result, has_payload = _read_rank(
                executor, mqs[r], method, deadline, WorkerProc, KVConnectorOutput
            )
            if failed:
                has_failure = True
                if has_payload:
                    responses.append(result)
            else:
                responses.append(result)
        if has_failure:
            _raise_on_failures(executor, responses, KVConnectorOutput)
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

    future = FutureWrapper(
        executor.futures_queue,
        get_response=get_response,
        aggregate=aggregate,
        response_ready=lambda: all(mq.readable() for mq in wait_mqs),
        wait_for_response=wait_for_response,
    )
    return future if non_block else future.result()


def engaged(executor: Any) -> str:
    """Return ``''`` when late reads apply to ``executor``, else the reason not."""
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    if executor is None:
        return "no model executor"
    if not enabled(executor.vllm_config):
        return "tpu_fanin_late is disabled"
    sha = spin_wait.source_sha256(MultiprocExecutor.collective_rpc)
    if sha != SOURCE_SHA256:
        return (
            f"MultiprocExecutor.collective_rpc source {sha[:12]} "
            f"differs from {SOURCE_SHA256[:12]}"
        )
    if len(executor.response_mqs) <= 1:
        return "single worker (len(response_mqs) <= 1)"
    if executor.kv_output_aggregator is None:
        return "no KV connector aggregator"
    if executor.ec_output_aggregator is not None:
        return "EC output aggregator is active"
    pp = executor.vllm_config.parallel_config.pipeline_parallel_size
    if pp != 1:
        return f"pipeline parallel size {pp}"
    return ""


def engage_on_engine_init(engine: Any) -> None:
    """Engage late fan-in once ``EngineCoreProc.__init__`` populates aggregators."""
    ex = getattr(engine, "model_executor", None)
    if ex is None or not hasattr(ex, "_fanin_late_active"):
        return
    if not enabled(ex.vllm_config):
        return
    why = engaged(ex)
    if why:
        ex._fanin_late_active = False
        logger.warning(
            "tpu_fanin_late not engaged: %s; replies are read as before",
            why,
        )
        return
    ex._fanin_late_active = True
    spin_wait.register_wait_hooks(on_idle=drain_on_idle)
    logger.info(
        "tpu_fanin_late engaged: non-output ranks' step replies read "
        "one call late (%d workers, output rank %s)",
        len(ex.response_mqs),
        ex.output_rank,
    )
