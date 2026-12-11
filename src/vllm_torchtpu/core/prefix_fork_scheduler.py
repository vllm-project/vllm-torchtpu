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
"""Zero-decode shared-prefix fork scheduler for TPU.

Groups eligible single-token scoring requests (``max_tokens == 1``) that share
a common prompt prefix into one ephemeral fork-prefill step without allocating
persistent KV-cache or recurrent-state blocks.

Mixed-traffic fallback: while a generative (``max_tokens > 1``) request is
active in ``self.running`` (or on alternating generative turns), ``schedule()``
delegates to ``AsyncScheduler.schedule()``, which may admit waiting eligible
requests on the standard paged KV path with KV blocks. Operators serving mixed
generative + fork workloads should size the KV-cache pool accordingly.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.additional_config_flags import fork_coalesce_ms
from vllm_torchtpu.core.fork_plan import (
    DEFAULT_FORK_LADDER as DEFAULT_FORK_LADDER,
)
from vllm_torchtpu.core.fork_plan import (
    DEFAULT_MAX_FORK_BRANCHES as DEFAULT_MAX_FORK_BRANCHES,
)
from vllm_torchtpu.core.fork_plan import (
    DEFAULT_MAX_FORK_PREFIXES as DEFAULT_MAX_FORK_PREFIXES,
)
from vllm_torchtpu.core.fork_plan import (
    DEFAULT_MIN_PREFIX_LEN as DEFAULT_MIN_PREFIX_LEN,
)
from vllm_torchtpu.core.fork_plan import (
    FORK_SCHEDULER_CLS,
)
from vllm_torchtpu.core.fork_plan import (
    ForkGroup as ForkGroup,
)
from vllm_torchtpu.core.fork_plan import (
    ForkSchedulerOutput as ForkSchedulerOutput,
)
from vllm_torchtpu.core.fork_plan import (
    ForkStepPlan as ForkStepPlan,
)
from vllm_torchtpu.core.fork_plan import (
    build_fork_step_plan as build_fork_step_plan,
)
from vllm_torchtpu.core.fork_plan import (
    longest_common_prefix_len as longest_common_prefix_len,
)
from vllm_torchtpu.core.fork_plan import (
    resolve_fork_bucket_ladder as resolve_fork_bucket_ladder,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SCHEDULER_CLS = FORK_SCHEDULER_CLS

DEFAULT_FORK_SCAN_WINDOW = 256
# Cap sliding idle-tail coalescing wait at max(fork_coalesce_ms * 25, 100) ms
# so sustained request streams cannot starve early arrivals indefinitely.
COALESCE_MAX_WAIT_MULTIPLIER = 25.0
COALESCE_MAX_WAIT_FLOOR_MS = 100.0


def _build_fork_scheduler_output(
    *,
    scheduled_new_reqs: list[NewRequestData],
    num_scheduled_tokens: dict[str, int],
    total_num_scheduled_tokens: int,
    finished_req_ids: set[str],
    preempted_req_ids: set[str] | None,
    fork_plan: ForkStepPlan,
) -> ForkSchedulerOutput:
    """Construct a ``ForkSchedulerOutput`` inheriting all base default fields."""
    base = SchedulerOutput.make_empty()
    base_kwargs = {
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(SchedulerOutput)
        if field.init
    }
    base_kwargs["scheduled_new_reqs"] = scheduled_new_reqs
    base_kwargs["num_scheduled_tokens"] = num_scheduled_tokens
    base_kwargs["total_num_scheduled_tokens"] = total_num_scheduled_tokens
    base_kwargs["finished_req_ids"] = finished_req_ids
    base_kwargs["preempted_req_ids"] = preempted_req_ids
    return ForkSchedulerOutput(**base_kwargs, fork_plan=fork_plan)


class PrefixForkScheduler(AsyncScheduler):
    """Scheduler that routes eligible zero-decode batches to fork prefill."""

    MIN_PREFIX_LEN = DEFAULT_MIN_PREFIX_LEN
    MAX_FORK_PREFIXES = DEFAULT_MAX_FORK_PREFIXES
    MAX_FORK_BRANCHES = DEFAULT_MAX_FORK_BRANCHES
    FORK_SCAN_WINDOW = DEFAULT_FORK_SCAN_WINDOW

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._fork_coalesce_ms: float = fork_coalesce_ms(self.vllm_config)
        self._fork_bucket_ladder: tuple[int, ...] = resolve_fork_bucket_ladder(
            self.vllm_config
        )
        self._max_fork_tokens: int = max(self._fork_bucket_ladder)
        max_reqs = max(1, int(self.max_num_running_reqs))
        self._max_fork_prefixes: int = min(self.MAX_FORK_PREFIXES, max_reqs)
        self._max_fork_branches: int = min(self.MAX_FORK_BRANCHES, max_reqs)
        self._in_flight_fork_req_ids: set[str] = set()
        self._fork_first_seen_time: dict[str, float] = {}
        self._last_step_was_fork: bool = False
        self._clock: Callable[[], float] = time.monotonic
        disabled_reasons: list[str] = []
        if self.connector is not None:
            disabled_reasons.append("KV connector is active")
        if self.policy != SchedulingPolicy.FCFS:
            disabled_reasons.append(
                f"scheduling policy is {self.policy.value!r} (requires FCFS)"
            )
        if self.kv_cache_manager.enable_caching:
            disabled_reasons.append(
                "prefix caching is enabled (requires --no-enable-prefix-caching)"
            )
        self._fork_enabled: bool = not disabled_reasons
        if self._fork_enabled:
            logger.info(
                "PrefixForkScheduler active (max_fork_tokens=%d, min_prefix_len=%d, "
                "fork_coalesce_ms=%.2f)",
                self._max_fork_tokens,
                self.MIN_PREFIX_LEN,
                self._fork_coalesce_ms,
            )
        else:
            logger.warning(
                "PrefixForkScheduler disabled (%s); routing all steps to "
                "AsyncScheduler.",
                "; ".join(disabled_reasons),
            )

    def _num_kv_cache_groups(self) -> int:
        return len(self.kv_cache_config.kv_cache_groups)

    def _is_fork_eligible(self, request: Request) -> bool:
        """Return True iff ``request`` is eligible for ephemeral fork prefill."""
        if not self._fork_enabled or request.kv_transfer_params is not None:
            return False
        if request.status != RequestStatus.WAITING:
            return False
        if request.resumable:
            return False
        sampling_params = request.sampling_params
        if sampling_params is None or sampling_params.max_tokens != 1:
            return False
        if request.num_computed_tokens != 0:
            return False
        if sampling_params.prompt_logprobs is not None:
            return False
        if request.prompt_embeds is not None:
            return False
        if request.mm_features:
            return False
        if request.lora_request is not None:
            return False
        if request.use_structured_output:
            return False
        if request.pooling_params is not None:
            return False
        prompt_token_ids = request.prompt_token_ids
        if not prompt_token_ids:
            return False
        return len(prompt_token_ids) <= self._max_fork_tokens

    def _has_active_generative(self) -> bool:
        return any(
            req.request_id not in self._in_flight_fork_req_ids for req in self.running
        )

    def _make_new_request_data(
        self, request: Request, empty_block_ids: tuple[list[int], ...]
    ) -> NewRequestData:
        return NewRequestData.from_request(
            request,
            empty_block_ids,
            request.prefill_token_ids,
            uses_mrope=self.model_uses_mrope,
        )

    def _schedule_generative(self, throttle_prefills: bool = False) -> SchedulerOutput:
        """Delegate to ``AsyncScheduler.schedule`` without exposing in-flight
        ephemeral fork requests (which hold no persistent KV blocks)."""
        self._last_step_was_fork = False
        if not self._in_flight_fork_req_ids:
            out = super().schedule(throttle_prefills)
            self._prune_non_waiting_fork_timestamps()
            return out

        stashed_fork = [
            req
            for req in self.running
            if req.request_id in self._in_flight_fork_req_ids
        ]
        if not stashed_fork:
            out = super().schedule(throttle_prefills)
            self._prune_non_waiting_fork_timestamps()
            return out

        orig_running = self.running
        gen_running = [
            req
            for req in orig_running
            if req.request_id not in self._in_flight_fork_req_ids
        ]
        self.running = gen_running
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self.running.extend(stashed_fork)
        self._prune_non_waiting_fork_timestamps()
        return out

    def _prune_non_waiting_fork_timestamps(self) -> None:
        if not self._fork_first_seen_time:
            return
        for req_id in list(self._fork_first_seen_time):
            req = self.requests.get(req_id)
            if (
                req is None
                or req.status != RequestStatus.WAITING
                or req_id in self.finished_req_ids
            ):
                self._fork_first_seen_time.pop(req_id, None)

    def _remove_from_waiting(self, selected_reqs: Sequence[Request]) -> None:
        self.waiting.remove_requests(selected_reqs)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if (
            not self._fork_enabled
            or self._pause_state != PauseState.UNPAUSED
            or throttle_prefills
        ):
            return self._schedule_generative(throttle_prefills)

        if self._has_active_generative():
            return self._schedule_generative(throttle_prefills)

        if not self.waiting:
            return self._schedule_generative(throttle_prefills)

        eligible: list[Request] = []
        # Treat queued KV-holding requests (async KV loads) as waiting
        # generative traffic so a sustained fork stream cannot starve them.
        has_waiting_generative = bool(self.kv_holding_waiting)
        for req in islice(self.waiting, self.FORK_SCAN_WINDOW):
            if self._is_fork_eligible(req):
                eligible.append(req)
            else:
                has_waiting_generative = True

        if not eligible:
            return self._schedule_generative(throttle_prefills)

        # Alternate fairly when both generative and fork requests are waiting.
        if has_waiting_generative and self._last_step_was_fork:
            return self._schedule_generative(throttle_prefills)

        # Unscheduled in-flight fork requests are evicted from the runner's
        # input_batch at the start of the next step, so the full per-step
        # request budget is available for pipelined fork batches (capped by
        # FORK_SCAN_WINDOW so a saturated window flushes immediately instead of
        # stalling on the coalescing hold).
        available_reqs = min(self.max_num_running_reqs, self.FORK_SCAN_WINDOW)
        if available_reqs <= 0:
            return SchedulerOutput.make_empty()

        now = self._clock()
        for req in eligible:
            self._fork_first_seen_time.setdefault(req.request_id, now)

        plan, selected_reqs = build_fork_step_plan(
            eligible,
            max_tokens=self._max_fork_tokens,
            max_reqs=available_reqs,
            min_prefix_len=self.MIN_PREFIX_LEN,
            max_prefixes=self._max_fork_prefixes,
            max_branches=self._max_fork_branches,
        )
        if not selected_reqs:
            return self._schedule_generative(throttle_prefills)

        # Micro-coalescing window: hold briefly while sibling requests sharing
        # the same prefix are actively streaming in (sliding idle-tail window
        # bounded by `max_coalesce_ms` so multi-question bundles coalesce while
        # bounding worst-case wait time). Skip holding when an earlier fork
        # step's async D2H is still in flight so `make_empty()` never stalls it.
        if (
            self._fork_coalesce_ms > 0.0
            and not has_waiting_generative
            and not self._in_flight_fork_req_ids
        ):
            ages_ms = [
                (now - self._fork_first_seen_time[req.request_id]) * 1000.0
                for req in selected_reqs
            ]
            oldest_age_ms = max(ages_ms)
            newest_age_ms = min(ages_ms)
            max_coalesce_ms = max(
                self._fork_coalesce_ms * COALESCE_MAX_WAIT_MULTIPLIER,
                COALESCE_MAX_WAIT_FLOOR_MS,
            )
            if (
                newest_age_ms < self._fork_coalesce_ms
                and oldest_age_ms < max_coalesce_ms
                and plan.total_packed_tokens < self._max_fork_tokens
                and plan.num_reqs < available_reqs
            ):
                return SchedulerOutput.make_empty()

        # Commit fork step: zero persistent KV/Mamba blocks allocated.
        self._remove_from_waiting(selected_reqs)
        empty_block_ids = tuple([] for _ in range(self._num_kv_cache_groups()))
        scheduled_new_reqs: list[NewRequestData] = []
        num_scheduled_tokens: dict[str, int] = {}
        total_num_scheduled_tokens = 0
        scheduled_timestamp = self._clock() if self.log_stats else 0.0

        for req in selected_reqs:
            req.status = RequestStatus.RUNNING
            if self.log_stats:
                req.record_event(EngineCoreEventType.SCHEDULED, scheduled_timestamp)
            prompt_len = int(req.num_prompt_tokens)
            if req.prefill_stats is not None:
                req.prefill_stats.set(
                    num_prompt_tokens=prompt_len,
                    num_local_cached_tokens=0,
                    num_external_cached_tokens=0,
                )
            self.running.append(req)
            self._in_flight_fork_req_ids.add(req.request_id)
            self._fork_first_seen_time.pop(req.request_id, None)
            scheduled_new_reqs.append(self._make_new_request_data(req, empty_block_ids))
            num_scheduled_tokens[req.request_id] = prompt_len
            total_num_scheduled_tokens += prompt_len

        finished_req_ids = self.finished_req_ids
        self.finished_req_ids = set()
        preempted_req_ids = (
            set(self.reset_preempted_req_ids) if self.reset_preempted_req_ids else None
        )

        scheduler_output = _build_fork_scheduler_output(
            scheduled_new_reqs=scheduled_new_reqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            finished_req_ids=finished_req_ids,
            preempted_req_ids=preempted_req_ids,
            fork_plan=plan,
        )
        self.current_step += 1
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        self._update_after_schedule(scheduler_output)
        self._last_step_was_fork = True
        return scheduler_output

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: Any,
    ) -> Any:
        output = super().update_from_output(scheduler_output, model_runner_output)
        if self._in_flight_fork_req_ids:
            running_ids = {req.request_id for req in self.running}
            finished = {
                req_id
                for req_id in self._in_flight_fork_req_ids
                if req_id not in running_ids or req_id in self.finished_req_ids
            }
            self._in_flight_fork_req_ids.difference_update(finished)
        self._prune_non_waiting_fork_timestamps()
        return output

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        if request_ids is None:
            self._in_flight_fork_req_ids.clear()
            self._fork_first_seen_time.clear()
        else:
            request_ids = (
                (request_ids,) if isinstance(request_ids, str) else tuple(request_ids)
            )
            for req_id in request_ids:
                self._in_flight_fork_req_ids.discard(req_id)
                self._fork_first_seen_time.pop(req_id, None)
        return super().finish_requests(request_ids, finished_status)
