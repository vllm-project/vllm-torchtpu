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
"""Start the decodes of a group of prompts that prefill together in one step.

Under chunked prefill a request decodes from the step after its last prompt
chunk, and every later step that carries another request's prefill chunk
delays its next token by that chunk's cost. When a group of prompts arrives
at an engine with nothing decoding, the members whose prefill finishes first
absorb the prefill of all the others into their time per output token, while
the time to first token of the last member does not depend on the order.

While no request decodes, this scheduler holds a running request whose next
chunk would complete its prompt until every other pending prefill (a chunk
still in flight, a non-final chunk, or admission from WAITING) has been
scheduled, so the group's last chunks run in one step. It holds only while
that other pending work is at most ``VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS``
prompt tokens, which bounds the time to first token a hold can add to the
cost of prefilling that many tokens, and for at most the steps that work
takes at ``max_num_batched_tokens`` per step, plus one. Held requests keep
their KV blocks; ``max_num_running_reqs`` and ``max_num_active_reqs`` are
lowered by the number held during the step so admission never exceeds
``max_num_seqs``.

A last chunk also waits for the request's previous chunk to run, so requests
that reach the engine while it runs join the group: under async scheduling
the next step is scheduled before the current one finishes. On an idle
engine this gives up the async overlap of one step per multi-chunk prompt,
even for a lone prompt: its last chunk is scheduled when the previous one
returns.

Selected by the TPU platform when ``VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS`` is set
and no other scheduler class is configured.
"""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class FirstTokenCoalescingScheduler(AsyncScheduler):
    """Hold last prefill chunks until a group's other prefills are scheduled."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hold_tokens = envs.VLLM_TPU_FIRST_TOKEN_HOLD_TOKENS
        budget = self.max_num_scheduled_tokens
        self.max_hold_steps = -(-self.hold_tokens // budget) + 1
        # Request id -> consecutive steps it has been held (see schedule()).
        self._held_steps: dict[str, int] = {}
        logger.info(
            "FirstTokenCoalescingScheduler active (hold_tokens=%d, max_hold_steps=%d)",
            self.hold_tokens,
            self.max_hold_steps,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        held = [] if throttle_prefills or not self.hold_tokens else self._select_held()
        held_ids = {r.request_id for r in held}
        self.running[:] = [r for r in self.running if r.request_id not in held_ids]
        self.max_num_running_reqs -= len(held)
        self.max_num_active_reqs -= len(held)
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.max_num_running_reqs += len(held)
            self.max_num_active_reqs += len(held)
            # Ahead of later arrivals, as their admission order puts them.
            self.running[:0] = held
        # A step that runs nothing while a chunk is in flight only waits for
        # that chunk, so it does not count towards max_hold_steps. With nothing
        # in flight the hold alone blocks progress (a waiting request that
        # cannot be admitted, e.g. for KV blocks a held request owns), so it
        # counts.
        ran = int(
            output.total_num_scheduled_tokens > 0
            or not any(r.num_in_flight_tokens for r in self.running)
        )
        self._held_steps = {rid: self._held_steps.get(rid, 0) + ran for rid in held_ids}
        return output

    def _next_chunk_is_final(self, request: Request) -> bool:
        # Approximates the chunk Scheduler.schedule() would give the request
        # (vLLM v0.34.0): the adaptive long-prefill threshold is not modelled.
        # A misclassified chunk only changes a hold decision, bounded by
        # max_hold_steps.
        remaining = request.num_prompt_tokens - request.num_computed_tokens
        if remaining > self.max_num_scheduled_tokens:
            return False
        lptt = self.scheduler_config.long_prefill_token_threshold
        if 0 < lptt < remaining:
            return False
        if self.need_mamba_block_aligned_split:
            return self._mamba_block_aligned_split(request, remaining) == remaining
        return True

    def _select_held(self) -> list[Request]:
        # Prompt tokens each request still has to schedule before its group's
        # last chunks can run together: all of them for a non-final chunk or a
        # request whose previous chunk is in flight, none for a ready last chunk.
        final: list[Request] = []
        pending: dict[str, int] = {}
        for r in self.running:
            if not r.is_prefill_chunk:
                return []  # a decode absorbs the group's prefill either way
            last = self._next_chunk_is_final(r)
            if last:
                final.append(r)
            if not last or r.num_in_flight_tokens > 0:
                pending[r.request_id] = r.num_prompt_tokens - r.num_computed_tokens
        if not final:
            return []
        total = sum(pending.values())
        # WAITING only: kv_holding_waiting requests wait on a transfer, which
        # a hold should not wait for. Admission as Scheduler.schedule() checks it.
        num_active = len(self.running) + self.num_waiting_for_streaming_input
        if num_active < self.max_num_active_reqs:
            total += sum(
                r.num_prompt_tokens - r.num_computed_tokens for r in self.waiting
            )
        held = []
        for r in final:
            others = total - pending.get(r.request_id, 0)
            if (
                (others > 0 or r.request_id in pending)
                and others <= self.hold_tokens
                and self._held_steps.get(r.request_id, 0) < self.max_hold_steps
            ):
                held.append(r)
        return held
