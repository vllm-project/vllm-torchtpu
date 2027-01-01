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
"""Admits new requests while a pipeline engine's steps are in flight.

vLLM v0.34.0's engine core schedules a step whenever its scheduler holds
requests. With a pipeline, once every running request has a step in flight,
the steps it schedules are empty, and it queues them until the batch queue is
full; it then waits for the oldest step, so a request that arrives meanwhile
is scheduled only after that step returns.

``patch_engine_core_for_pp_admission`` keeps at most one empty step that no
request needs in flight. Until that step returns, a step with tokens
returns, or a request is added, the engine schedules no other step; with a
batch slot free it waits for the oldest step only until a request is added,
then schedules that request into the slot. While any empty step is in
flight, the engine schedules no other step unless the scheduler holds a
request a step could give tokens to, so a step with tokens that returns
meanwhile queues no further empty step. Engines with data parallelism,
whose busy loop runs dummy steps of its own, keep vLLM's loop.
"""

import time
from concurrent.futures import Future
from functools import wraps
from typing import Any

from vllm_torchtpu.core.spin_wait import source_sha256
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_pp_admission_patch"

# sha256 of vLLM v0.34.0's normalized EngineCore.step_with_batch_queue and
# EngineCoreProc._wait_for_output sources.
STEP_SOURCE_SHA256 = "7019871515d2288a6ed85c64a3e270c5c50199500569aa42aa551a074b38b567"
WAIT_SOURCE_SHA256 = "cc124163a25ae91fac49721bcc3e9bb1d98edafb38d7e5a96e74713760fd56fb"

# How often the engine checks for a new request once it stops spinning.
_INPUT_POLL_INTERVAL_S = 0.001


def _should_schedule(engine: Any) -> bool:
    if engine._tpu_idle_step is not None or not engine.scheduler.has_requests():
        return False
    return not (
        _empty_step_in_flight(engine.batch_queue)
        and not _has_work_to_schedule(engine.scheduler)
    )


def _empty_step_in_flight(batch_queue: Any) -> bool:
    return any(
        not scheduler_output.total_num_scheduled_tokens
        for _, scheduler_output, _ in batch_queue
    )


def _has_work_to_schedule(scheduler: Any) -> bool:
    """Whether the scheduler holds a request a step could give tokens to
    now: one in any of its waiting queues, or a running one with tokens left
    to compute as vLLM's scheduler counts them (the rest of its prompt, or
    its next token once the last one has returned)."""
    if scheduler.get_request_counts()[1]:
        return True
    return any(
        request.num_tokens_with_spec + request.num_output_placeholders
        > request.num_computed_tokens
        for request in scheduler.running
    )


def _note_queued(engine: Any, scheduler_output: Any) -> None:
    if not scheduler_output.total_num_scheduled_tokens:
        engine._tpu_idle_step = scheduler_output


def _note_returned(engine: Any, scheduler_output: Any) -> None:
    # A step with tokens can give the scheduler work again.
    if (
        scheduler_output.total_num_scheduled_tokens
        or scheduler_output is engine._tpu_idle_step
    ):
        engine._tpu_idle_step = None


def _wait_for_new_request(engine: Any, future: Future[Any]) -> bool:
    """Handle the engine core's inputs until the step behind ``future`` is
    done; True as soon as one of them adds a request."""
    # Adapted from vLLM v0.34.0's EngineCoreProc._wait_for_output (same probes
    # and spin). It returns once an input adds a request, and past the spin
    # deadline it keeps polling instead of blocking on the step, so a request
    # that arrives later still ends the wait; it never reads the step's output.
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine import core as engine_core

    poll = getattr(future, "poll", None)
    wait_briefly = getattr(future, "wait_briefly", None)
    if (
        not isinstance(engine, engine_core.EngineCoreProc)
        or poll is None
        or wait_briefly is None
    ):
        return False
    pending_inputs = engine.input_queue.queue
    spin_deadline = time.monotonic() + engine_core._INPUT_SPIN_DURATION_S
    while not engine._deferred_inputs and not poll():
        if pending_inputs:
            req = engine.input_queue.get_nowait()
            # Some kinds of request must wait until the step completes.
            if req[0] in engine_core._INPUTS_HANDLED_DURING_STEP:
                engine._handle_client_request(*req)
                if req[0] == EngineCoreRequestType.ADD:
                    return True
            else:
                engine._deferred_inputs.append(req)
        elif time.monotonic() < spin_deadline:
            wait_briefly(pending_inputs, spin_deadline)
        else:
            # Keep checking for a request without holding the GIL.
            time.sleep(_INPUT_POLL_INTERVAL_S)
    return False


def _collect_oldest(engine: Any) -> tuple[dict[int, Any], bool]:
    """Wait for the oldest step in the batch queue and update the scheduler
    from its output, as vLLM's step_with_batch_queue does."""
    future, scheduler_output, exec_model_fut = engine.batch_queue.pop()
    with (
        engine.capture_iteration_details(scheduler_output) as iteration_details,
        engine.log_error_detail(scheduler_output),
    ):
        model_output = engine._wait_for_output(future)
        if model_output is None:
            # None from sample_tokens() implies that the original execute_model()
            # call failed - raise that exception.
            exec_model_fut.result()
            raise RuntimeError("unexpected error")
    _note_returned(engine, scheduler_output)
    # Before processing the model output, process any aborts that happened
    # during the model execution.
    engine._process_aborts_queue()
    engine_core_outputs = engine.scheduler.update_from_output(
        scheduler_output, model_output
    )
    engine._attach_iteration_details(engine_core_outputs, iteration_details)
    engine._attach_weight_version(engine_core_outputs)
    return engine_core_outputs, False


def patch_engine_core_for_pp_admission(vllm_config: Any = None) -> None:
    """Install the admission in a pipeline's engine-core process; does nothing
    without a pipeline."""
    # TODO(vllm-project/vllm#68614): Remove with its patch_registry entry, under
    # the removal condition stated there.
    if vllm_config is None or vllm_config.parallel_config.pipeline_parallel_size <= 1:
        return
    # The engine-core process installs this before vLLM's run_engine_core,
    # which configures logging first thing; until then a spawned engine core
    # drops INFO records, this patch's included. Apply the engine's logging
    # config first, as run_engine_core does.
    if (logging_config := getattr(vllm_config, "logging_config", None)) is not None:
        from vllm.logger import configure_logging_if_needed

        configure_logging_if_needed(logging_config)
    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    original_step = EngineCore.step_with_batch_queue
    if getattr(original_step, _PATCH_FLAG, False):
        return
    if (
        source_sha256(original_step) != STEP_SOURCE_SHA256
        or source_sha256(EngineCoreProc._wait_for_output) != WAIT_SOURCE_SHA256
    ):
        logger.warning(
            "Pipeline admission not installed: vLLM's "
            "EngineCore.step_with_batch_queue or EngineCoreProc._wait_for_output "
            "is not v0.34.0's."
        )
        return
    original_add_request = EngineCore.add_request

    @wraps(original_add_request)
    def add_request(self: Any, request: Any, request_wave: int = 0) -> None:
        self._tpu_idle_step = None
        self._tpu_num_added += 1
        original_add_request(self, request, request_wave)

    @wraps(original_step)
    def step_with_batch_queue(self: Any) -> tuple[dict[int, Any] | None, bool]:
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            return original_step(self)
        batch_queue = self.batch_queue
        model_executed = False
        if _should_schedule(self):
            newest = batch_queue[0] if batch_queue else None
            oldest = batch_queue[-1] if batch_queue else None
            num_added = self._tpu_num_added
            outputs, model_executed = original_step(self)
            # original_step queues one step and may then wait for the oldest
            # step, which is the one it queued if the queue was empty; a
            # request added during that wait is scheduled in the next call.
            if (
                batch_queue
                and batch_queue[0] is not newest
                and self._tpu_num_added == num_added
            ):
                _note_queued(self, batch_queue[0][1])
            if outputs is not None:
                if oldest is not None:
                    _note_returned(self, oldest[1])
                return outputs, model_executed
            if model_executed or _should_schedule(self):
                return None, model_executed
        elif not batch_queue:
            return None, False
        if len(batch_queue) < self.batch_queue_size and _wait_for_new_request(
            self, batch_queue[-1][0]
        ):
            # Schedule the newly arrived request into the free slot.
            return None, model_executed
        return _collect_oldest(self)

    for fn in (add_request, step_with_batch_queue):
        setattr(fn, _PATCH_FLAG, True)
    # An empty step in flight that no request needs; while it is, the engine
    # schedules no other step.
    EngineCore._tpu_idle_step = None
    EngineCore._tpu_num_added = 0
    EngineCore.add_request = add_request
    EngineCore.step_with_batch_queue = step_with_batch_queue
    logger.info(
        "Applied TPU patch: a pipeline engine admits new requests while its "
        "steps are in flight."
    )
