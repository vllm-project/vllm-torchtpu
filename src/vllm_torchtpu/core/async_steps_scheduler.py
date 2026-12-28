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
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.core.bucket_fit import BucketFitScheduler
from vllm_torchtpu.distributed.pp_engine import async_extra_steps

SCHEDULER_CLS = "vllm_torchtpu.core.async_steps_scheduler.AsyncExtraStepsScheduler"


class AsyncExtraStepsScheduler(BucketFitScheduler, AsyncScheduler):
    """Async scheduler for an engine that keeps ``TPU_ASYNC_EXTRA_STEPS`` more
    steps in flight.

    A structured-output step computes its grammar bitmask once the engine has
    processed the oldest step in flight, so a request with two steps in
    flight would get a mask that misses its newest token. Such a request is
    scheduled at most once every ``1 + TPU_ASYNC_EXTRA_STEPS`` steps, as
    vLLM staggers decodes under a pipeline, which keeps one of its steps in
    flight when its mask is computed. Other requests run every step.
    A prefill step that a few rows spill into a larger token bucket leaves
    that many prompts' last tokens to the next step (``core.bucket_fit``).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._structured_output_stagger = 1 + async_extra_steps(self.vllm_config)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.use_structured_output and not request.is_prefill_chunk:
                request.next_decode_eligible_step = (
                    self.current_step + self._structured_output_stagger
                )
