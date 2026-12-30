# SPDX-License-Identifier: Apache-2.0
"""More than two steps in flight under async scheduling (VLLM_TPU_STEPS_IN_FLIGHT).

vLLM's async scheduling launches step n + 1 once step n - 1 has returned. The
engine core then has one step of device time to process that output, schedule
and send, and the worker to prepare and launch, or the device waits; under
EP-DP lockstep one late rank stalls every rank. At depth d the engine core
schedules step n + 1 once step n + 1 - d has returned, so its share of that
path (output processing, finishes, admissions, scheduling, IPC) gets d - 2
more steps and leaves the worker's budget.

Prefill: DeepSeek-V4.1 takes about 65 ms of host time, and a step without
decoder layers runs only 45 to 64 ms (12 to 36 ms bubbles in 4 of 20 traced
steps). Decode: 8 to 10 ms plus 2 to 19 for an admission, a finish or a long
context, against ~19 ms (2.1 to 2.8 of every 18 ms step lost on 16 ranks).

The scheduler then knows a running request up to d - 1 steps late. Its counts
stay upper bounds (it charges every unresolved step in full), and the runner
takes a running request's position and tokens from its own committed state
(`TPUModelRunner._update_states`), which never lags by more than the one step
whose rejections the device subtracts. A finished request runs d - 1 steps
that are discarded, and an admission waits behind d - 1 scheduled steps.
Structured outputs need the previous step's tokens before sampling, which the
engine core provides at depth 2 only: `TpuPlatform.validate_request` refuses them.

``VllmConfig.max_concurrent_batches`` sizes both the engine core's batch queue
and the KV pages reserved for steps in flight, so raising it keeps them in line.

A rank with nothing to schedule still owes its lockstep peers a dummy step. vLLM
sends it after waiting for the oldest result, and then waits for the results of
every step before it, so seven ranks wait about one device step for the eighth
(62 to 72 ms, on 12 to 15% of prefill steps: ~10% of prefill time, s235a). Here
the dummy leaves as soon as the schedule is empty, and is held only by the depth
that holds a step with tokens.
"""

import functools
from collections import deque

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    steps = envs.VLLM_TPU_STEPS_IN_FLIGHT
    if steps <= 2:
        return
    from vllm.config import VllmConfig

    stock = VllmConfig.max_concurrent_batches
    if getattr(stock.fget, "steps_in_flight", False):
        return

    def max_concurrent_batches(self) -> int:
        batches = stock.fget(self)
        return max(batches, steps) if batches > 1 else batches

    max_concurrent_batches.steps_in_flight = True
    VllmConfig.max_concurrent_batches = property(max_concurrent_batches)
    _send_dummies_ahead()
    logger.info("Async scheduling keeps up to %d steps in flight", steps)


def _send_dummies_ahead() -> None:
    from vllm.v1.engine.core import DPEngineCoreProc

    original_step = DPEngineCoreProc.step_with_batch_queue
    original_dummy = DPEngineCoreProc.execute_dummy_batch
    if getattr(original_step, "dummies_ahead", False):
        return

    def send_dummy(self) -> None:
        """Contribute this iteration's dummy step without waiting for it."""
        replies = self.__dict__.setdefault("_dummy_replies", deque())
        while len(replies) >= self.batch_queue_size - 1:
            replies.popleft().result()
        executor = self.model_executor
        replies.append(
            executor.collective_rpc(
                "execute_dummy_batch",
                non_block=True,
                unique_reply_rank=executor.output_rank,
            )
        )

    @functools.wraps(original_step)
    def step_with_batch_queue(self):
        # The busy loop follows an iteration without tokens by a dummy whenever
        # the engines run; otherwise it decides after this step.
        if (
            self.batch_queue_size <= 2
            or not self.engines_running
            or self.model_executor.is_sleeping
        ):
            return original_step(self)
        execute_model = self.model_executor.execute_model

        def execute_then_dummy(scheduler_output, non_block=False):
            future = execute_model(scheduler_output, non_block=non_block)
            if scheduler_output.total_num_scheduled_tokens == 0:
                send_dummy(self)
                self._dummy_sent = True
            return future

        if not self.scheduler.has_requests():
            send_dummy(self)
            self._dummy_sent = True
            return original_step(self)
        self.model_executor.execute_model = execute_then_dummy
        try:
            return original_step(self)
        finally:
            del self.model_executor.execute_model

    @functools.wraps(original_dummy)
    def execute_dummy_batch(self) -> None:
        if self.__dict__.pop("_dummy_sent", False):
            return
        if self.batch_queue is None or self.batch_queue_size <= 2:
            original_dummy(self)
        else:
            send_dummy(self)

    step_with_batch_queue.dummies_ahead = True
    DPEngineCoreProc.step_with_batch_queue = step_with_batch_queue
    DPEngineCoreProc.execute_dummy_batch = execute_dummy_batch
