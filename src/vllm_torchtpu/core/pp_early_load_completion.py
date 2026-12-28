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
"""Engine step loop that notices finished async KV loads early under a
pipeline.

A pipeline engine runs vLLM's ``EngineCore.step_with_batch_queue``: it
schedules while the batch queue has room and, once the queue is full or
nothing is left to schedule, waits for its oldest step. The scheduler
returns a step without tokens whenever nothing is runnable, and the loop
queues it like any other. So while requests only wait for async KV loads,
the queue fills with such steps and the engine then waits for its oldest
step with tokens, up to a pipeline traversal, without calling
``schedule()``, which is where a connector such as the Raiden offload
connector polls its finished loads.

With ``TPU_PP_EARLY_LOAD_COMPLETION`` the engine core runs vLLM v0.29.0's
loop with two changes:

- While another step is in flight, a step without tokens that carries
  nothing for the workers (``_holds_nothing``) is dropped. The workers run
  their connector's per-step hooks on the step in flight, and the
  scheduler applies that step's result when it arrives. With no step in
  flight the step is sent, as vLLM sends it.
- After a dropped step, the engine reads the oldest step's result only if
  every reply it needs has arrived (``EarlyLoadCompletionStep._arrived``).
  Otherwise it returns, and ``schedule()``, with the connector's poll, runs
  again on the next iteration of vLLM's busy loop, which sleeps 1 ms after
  an iteration that runs no model.

A finished load still reaches the scheduler through the workers. The next
``schedule()`` puts it in the step's connector metadata, so that step is
sent; every worker echoes it in the step's result, and vLLM's KV output
aggregator reports the load once all of them have. Results are read one
call at a time in the order the calls were made, as vLLM reads them. With
``TPU_RAIDEN_SCHEDULER_COMPLETION`` the Raiden connector completes a
successful load on the scheduler at the start of the next ``schedule()``
instead (``core/raiden_scheduler_completion.py``).

The loop runs with no KV connector, or with one whose
``pp_empty_steps_droppable`` is True: the Raiden offloading connector, a
Raiden Stage-3 producer, or a TPUMultiConnector whose children all are, in
which case a step is dropped only when every child's metadata is empty.
It runs under the buffered hand-off only (``TPU_PP_HANDOFF=buffered``):
under the lockstep wave a step reaches the last stage only once later steps
or ``pp_push``'s pushes carry it, and the pushes are sent when the engine
waits for a result, which this loop does not do while it polls. Other
setups keep vLLM's loop.

While the engine waits for its oldest step's result it also runs the hooks
registered with ``add_wait_hook``, until every reply that step needs has
arrived. The Raiden offload connector streams paced host-tier loads from
there (``TPU_OFFLOAD_LOAD_INFLIGHT_BLOCKS``).

With ``TPU_STAGE_TIMING_LOG_INTERVAL`` set, a pipeline engine with a KV
connector also logs, once per interval and whatever the flag, how many
finished requests hold KV blocks waiting on the connector's
finished_sending and how long the freed ones held them (``_SendHoldLog``):
on a P/D producer, the time until every rank has reported the consumer's
pull.
"""

import dataclasses
import time
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import vllm.envs as vllm_envs
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
)

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# SchedulerOutput fields that a step without tokens sets too, holding
# nothing for the workers; connector metadata and cached requests are
# judged by their content.
_PER_STEP_FIELDS = frozenset(
    {
        "scheduled_cached_reqs",
        "num_common_prefix_blocks",
        "scheduled_encoder_input_stats",
        "num_spec_tokens_to_schedule",
        "skip_drafts",
        "kv_connector_metadata",
    }
)


# Work for the engine thread while it waits for a step's result: each hook
# returns when it wants to run again (a time.monotonic() value), or None when
# it has nothing left to do. Held weakly so a hook never keeps its owner alive.
_wait_hooks: list[weakref.WeakMethod] = []


def add_wait_hook(hook: Callable[[], float | None]) -> None:
    """Runs `hook()` while the engine waits for a step's result, until the
    result has arrived. `hook` must be a bound method: it is held through
    weakref.WeakMethod."""
    _wait_hooks.append(weakref.WeakMethod(hook))


def _run_wait_hooks() -> float | None:
    """Runs the live hooks; returns the earliest time one wants to run again,
    or None when none does."""
    wake = None
    for ref in list(_wait_hooks):
        hook = ref()
        if hook is None:
            _wait_hooks.remove(ref)
            continue
        again = hook()
        if again is not None:
            wake = again if wake is None else min(wake, again)
    return wake


def _metadata_empty(meta: Any) -> bool:
    """Whether connector metadata carries nothing for the workers: none at
    all, a dataclass whose fields are all empty, or a multi-connector's
    metadata whose children all carry nothing and that carries no extra
    async saves. Any other type counts as work."""
    if meta is None:
        return True
    if isinstance(meta, MultiKVConnectorMetadata):
        return not meta.extra_async_saves and all(
            _metadata_empty(child) for child in meta.metadata
        )
    return dataclasses.is_dataclass(meta) and not any(
        getattr(meta, f.name) for f in dataclasses.fields(meta)
    )


def _holds_nothing(scheduler_output: Any) -> bool:
    """Whether a step carries nothing for the workers: no tokens, no cached
    request updates, connector metadata that carries nothing, and no other
    field set (finished or preempted requests, block copies, ...)."""
    if scheduler_output.scheduled_cached_reqs.req_ids:
        return False
    if not _metadata_empty(scheduler_output.kv_connector_metadata):
        return False
    return not any(
        getattr(scheduler_output, f.name)
        for f in dataclasses.fields(scheduler_output)
        if f.name not in _PER_STEP_FIELDS
    )


def _reply_waiting(ring: Any) -> bool:
    """Whether a worker's next reply is on its ring, without reading it: a
    message on a remote ring's socket, or, in shared memory, the block the
    engine reads next written and not yet read by it."""
    if ring._is_remote_reader:
        return bool(ring.remote_socket.poll(0))
    with ring.buffer.get_metadata(ring.current_idx) as metadata:
        return bool(metadata[0]) and not metadata[ring.local_reader_rank + 1]


class EarlyLoadCompletionStep:
    """One engine core's step function; see the module docstring."""

    def __init__(self, core: Any):
        self.core = core
        executor = core.model_executor
        rings = executor.response_mqs
        # With an output aggregator every worker answers each step call,
        # otherwise only the output rank.
        if (
            executor.kv_output_aggregator is not None
            or executor.ec_output_aggregator is not None
        ):
            self.rings = list(rings)
        else:
            self.rings = [rings[executor.output_rank]]
        self.timeout = vllm_envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        self.waiting_on: Future | None = None
        self.waiting_since = 0.0

    def __call__(self) -> tuple[dict[int, Any] | None, bool]:
        """vLLM v0.29.0's ``step_with_batch_queue``, changed where marked."""
        core = self.core
        scheduler = core.scheduler
        executor = core.model_executor
        batch_queue = core.batch_queue
        assert batch_queue is not None
        assert len(batch_queue) < core.batch_queue_size

        model_executed = False
        # A step whose sampling waits for the previous step's output, and
        # its forward.
        deferred: tuple[Any, Future] | None = None
        if scheduler.has_requests():
            scheduler_output = scheduler.schedule(core._should_throttle_prefills())
            if batch_queue and _holds_nothing(scheduler_output):
                # Changed: drop the step, and wait for the oldest step only
                # once its result has arrived; else schedule again.
                if not self._arrived(batch_queue[-1][0]):
                    return None, False
            else:
                with core.log_error_detail(scheduler_output):
                    exec_future = executor.execute_model(
                        scheduler_output, non_block=True
                    )
                if core.is_ec_consumer:
                    model_executed = scheduler_output.total_num_scheduled_tokens > 0
                future: Future | None = None
                if core.is_pooling_model or not model_executed:
                    future = exec_future
                elif not scheduler_output.pending_structured_output_tokens:
                    grammar_output = scheduler.get_grammar_bitmask(scheduler_output)
                    future = executor.sample_tokens(grammar_output, non_block=True)
                else:
                    deferred = (scheduler_output, exec_future)
                if future is not None:
                    batch_queue.appendleft((future, scheduler_output, exec_future))
                    if len(batch_queue) < core.batch_queue_size and (
                        model_executed or scheduler.has_requests()
                    ):
                        return None, model_executed
        elif not batch_queue:
            return None, False

        future, scheduler_output, exec_model_fut = batch_queue.pop()
        with (
            core.capture_iteration_details(scheduler_output) as iteration_details,
            core.log_error_detail(scheduler_output),
        ):
            # Changed: run the wait hooks until the result has arrived.
            self._wait_with_hooks(future)
            model_output = future.result()
            if model_output is None:
                # None from sample_tokens() means execute_model() failed.
                exec_model_fut.result()
                raise RuntimeError("unexpected error")
        core._process_aborts_queue()
        engine_core_outputs = scheduler.update_from_output(
            scheduler_output, model_output
        )
        core._attach_iteration_details(engine_core_outputs, iteration_details)

        if deferred is not None:
            deferred_output, deferred_exec = deferred
            if core.check_for_draft_tokens:
                draft_token_ids = executor.take_draft_token_ids()
                if draft_token_ids is not None:
                    scheduler.update_draft_token_ids_in_output(
                        draft_token_ids, deferred_output
                    )
            grammar_output = scheduler.get_grammar_bitmask(deferred_output)
            future = executor.sample_tokens(grammar_output, non_block=True)
            batch_queue.appendleft((future, deferred_output, deferred_exec))

        return engine_core_outputs, model_executed

    def _wait_with_hooks(self, future: Future) -> None:
        """Runs the wait hooks until `future`'s replies have all arrived (or
        it timed out, see `_arrived`) or no hook wants to run again."""
        while _wait_hooks and not self._arrived(future):
            wake = _run_wait_hooks()
            if wake is None:
                return
            time.sleep(max(0.0, wake - time.monotonic()))

    def _arrived(self, future: Future) -> bool:
        """Whether the oldest step's result can be read without waiting.

        Reads the replies the workers have sent, oldest call first, as
        ``FutureWrapper.result()`` does, and stops at the first call whose
        reply is not on every ring it reads from. Also True once the step
        has waited past vLLM's RPC timeout, so that vLLM's read raises it.
        """
        calls = self.core.model_executor.futures_queue
        while not future.done() and all(_reply_waiting(r) for r in self.rings):
            calls.pop()._wait_for_response()
        if future.done():
            self.waiting_on = None
            return True
        now = time.monotonic()
        if future is not self.waiting_on:
            self.waiting_on, self.waiting_since = future, now
        return now - self.waiting_since > self.timeout


class _SendHoldLog:
    """Logs, once per interval, the finished requests whose KV blocks wait
    on the connector's finished_sending and how long the requests freed in
    the interval held them, from the scheduler's delayed free to the free.

    The free follows the last rank's report in the same call, when its
    step's result is read, so the hold time includes how late each rank
    noticed the consumer's pull. Blocks the scheduler still defers behind
    steps in flight are counted as well.
    """

    def __init__(self, scheduler: Any, interval: float):
        self.scheduler = scheduler
        self.interval = interval
        # Request id -> when its blocks started waiting on finished_sending.
        self.held: dict[str, float] = {}
        self.freed = 0
        self.hold_sum = 0.0
        self.hold_max = 0.0
        self.next_log = time.monotonic() + interval
        free_request = scheduler._free_request
        kv_xfer_finished = scheduler._update_from_kv_xfer_finished

        def _free_request(request: Any, *args: Any, **kwargs: Any) -> Any:
            result = free_request(request, *args, **kwargs)
            if request.request_id in scheduler.requests:
                self.held[request.request_id] = time.monotonic()
            return result

        def _update_from_kv_xfer_finished(kv_connector_output: Any) -> None:
            kv_xfer_finished(kv_connector_output)
            self._update(kv_connector_output)

        scheduler._free_request = _free_request
        scheduler._update_from_kv_xfer_finished = _update_from_kv_xfer_finished

    def _update(self, kv_connector_output: Any) -> None:
        now = time.monotonic()
        # A finished request whose load was in flight waits on
        # finished_recving instead; it is not a send hold.
        for req_id in kv_connector_output.finished_recving or ():
            self.held.pop(req_id, None)
        for req_id in kv_connector_output.finished_sending or ():
            start = self.held.pop(req_id, None)
            if start is not None:
                self.freed += 1
                self.hold_sum += now - start
                self.hold_max = max(self.hold_max, now - start)
        if now < self.next_log:
            return
        self.next_log = now + self.interval
        requests = self.scheduler.requests
        self.held = {r: t for r, t in self.held.items() if r in requests}
        if self.freed or self.held:
            logger.info(
                "Send holds: %d finished requests hold KV blocks waiting on "
                "finished_sending; %d freed in the last %.1f s, hold mean %.0f ms, "
                "max %.0f ms; %d block frees deferred behind steps in flight",
                len(self.held),
                self.freed,
                self.interval,
                1000.0 * self.hold_sum / max(self.freed, 1),
                1000.0 * self.hold_max,
                len(getattr(self.scheduler, "deferred_frees", ())),
            )
        self.freed = 0
        self.hold_sum = 0.0
        self.hold_max = 0.0


def _blocker(core: Any) -> str | None:
    """Why this engine core keeps vLLM's step loop, None if it need not."""
    parallel_config = core.vllm_config.parallel_config
    scheduler = core.scheduler
    connector = getattr(scheduler, "connector", None)
    if parallel_config.pipeline_parallel_size <= 1:
        return "no pipeline"
    from vllm_torchtpu.distributed.pp_engine import buffered_handoff

    if not buffered_handoff():
        return "the stages hand off with the lockstep wave (TPU_PP_HANDOFF=wave)"
    if core.batch_queue is None or core.async_scheduling:
        return "async scheduling or no batch queue"
    if parallel_config.data_parallel_size > 1:
        return "data parallelism"
    if getattr(scheduler, "ec_connector", None) is not None:
        return "an encoder cache connector"
    if connector is not None and not getattr(
        connector, "pp_empty_steps_droppable", False
    ):
        return f"the KV connector {type(connector).__name__} may need every step"
    if not hasattr(core.model_executor, "futures_queue"):
        return "an executor without vLLM's multiprocess replies"
    return None


def patch_engine_core_for_early_load_completion(vllm_config: Any) -> None:
    """Have every pipeline engine core run ``EarlyLoadCompletionStep`` when
    ``TPU_PP_EARLY_LOAD_COMPLETION`` is set, and log its send holds when
    ``TPU_STAGE_TIMING_LOG_INTERVAL`` is. Installed from the platform's
    config check (in-process engines) and from the engine-core process entry
    point; idempotent."""
    if vllm_config is None or vllm_config.parallel_config.pipeline_parallel_size <= 1:
        return
    early = envs.TPU_PP_EARLY_LOAD_COMPLETION
    interval = envs.TPU_STAGE_TIMING_LOG_INTERVAL
    if not early and interval <= 0:
        return
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_pp_early_load_patch", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if interval > 0 and getattr(self.scheduler, "connector", None) is not None:
            _SendHoldLog(self.scheduler, interval)
        if not early:
            return
        blocker = _blocker(self)
        if blocker is not None:
            logger.warning("TPU_PP_EARLY_LOAD_COMPLETION is off: %s.", blocker)
            return
        self.step_fn = EarlyLoadCompletionStep(self)
        logger.info(
            "TPU_PP_EARLY_LOAD_COMPLETION: the engine drops steps that carry "
            "nothing for the workers and reads results only once they arrive."
        )

    EngineCore.__init__ = __init__
    EngineCore._tpu_pp_early_load_patch = True
