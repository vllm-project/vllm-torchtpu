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
"""Scheduler that sizes prefill chunks against a per-step time budget.

vLLM's scheduler fills every step up to a token budget and clips each
request's chunk at one point, ``_mamba_block_aligned_split``. This subclass
routes every request through that point, clips prefill chunks to what the
step's remaining time holds (``core/pp_chunks.py``) and then applies the
base scheduler's mamba block alignment when the model has a mamba cache.
Decode requests count toward the step before any prefill chunk is sized,
whatever their position in the running queue. When the pending prefill
work cannot fill every stage with a full step, the step shrinks to that
work spread over the pipeline, so a lone prompt runs as one small step per
stage instead of trailing itself through the pipeline one full step at a
time; a busy server keeps full steps and first-come order. A step also holds
at most as many (query block, KV block) attention pairs as the batched
attention kernel can schedule, which bounds a chunk deep in a very long
prompt so the kernel never overruns its SMEM. The cost model
arrives after the engine core has built its executor and scheduler; until
then chunks are cut by token count alone.

A step holds at most ``Capabilities.max_step_seqs`` requests when that is
below ``--max-num-seqs``, so the requests running beyond it fill steps while
earlier last chunks cross the stages.

``TPU_PP_PREFILL_ORDER=remaining`` hands each step's prefill tokens to the
shortest remaining prefill first instead of in arrival order.

``TPU_PP_STEP_LOG=1`` logs every step: its requests' chunks, the running and
waiting queues, and when its output returns.
"""

import dataclasses
import math
import time
from typing import Any, cast

from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu import envs
from vllm_torchtpu.core.pp_chunks import StepCostModel, attended
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SCHEDULER_CLS = "vllm_torchtpu.core.pp_chunk_scheduler.TpuPipelineChunkScheduler"
# A hit lookup walks the request's block hashes: reuse it this long while it waits.
_HIT_REFRESH_S = 2.0
# Seconds after which a request goes ahead in arrival order under the remaining order.
_ORDER_AGE_S = 20.0


def uses_dynamic_chunks(vllm_config: Any) -> bool:
    """Whether this configuration sizes pipeline steps by time; the platform
    installs the scheduler class only when it does."""
    return (
        vllm_config is not None
        and vllm_config.parallel_config.pipeline_parallel_size > 1
        and vllm_config.scheduler_config.scheduler_cls == SCHEDULER_CLS
    )


def _prefill_end(request: Any) -> int:
    return max(request.num_prompt_tokens, request.num_tokens - 1)


def step_member_cap(vllm_config: Any) -> int | None:
    """``Capabilities.max_step_seqs`` when below ``--max-num-seqs``, else None."""
    from vllm_torchtpu.megakernel import backend

    capabilities = backend.capabilities(vllm_config)
    cap = None if capabilities is None else capabilities.max_step_seqs
    if cap is None or cap >= vllm_config.scheduler_config.max_num_seqs:
        return None
    return cap


class TpuPipelineChunkScheduler(Scheduler):
    _member_cap: int | None = None
    _order_remaining = False
    _step_log = False
    _log_id = 0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cost: StepCostModel | None = None
        self._step_limit: int | None = None
        self._pp_size = 1
        self._mamba_split = self.need_mamba_block_aligned_split
        self.need_mamba_block_aligned_split = True
        self._step_tokens = 0
        self._step_pairs = 0.0
        self._step_squares = 0.0
        self._step_prefill_tokens = 0
        self._step_schedule = 0
        self._step_rows = 0
        self._seeded: set[str] = set()
        self._clips = 0
        self._waits = 0
        self._member_cap = step_member_cap(self.vllm_config)
        self._step_members: set[str] = set()
        self._step_log = envs.TPU_PP_STEP_LOG
        self._log_ids: dict[int, int] = {}
        self._order_remaining = envs.TPU_PP_PREFILL_ORDER == "remaining"
        if self._order_remaining and self.policy != SchedulingPolicy.FCFS:
            raise ValueError(
                "TPU_PP_PREFILL_ORDER=remaining needs --scheduling-policy fcfs"
            )
        self._hits: dict[str, tuple[int, float]] = {}
        if self._order_remaining:
            logger.info("Pipeline chunk scheduler: shortest remaining prefill first")
        if self._member_cap is not None:
            logger.info(
                "Pipeline chunk scheduler: %d requests a step, %d running",
                self._member_cap,
                self.max_num_running_reqs,
            )
        logger.info("Pipeline chunk scheduler: waiting for the step cost model")

    @property
    def max_num_active_reqs(self) -> int:
        """vLLM's admission bound: 0 once the step holds its cap."""
        if self._member_cap is not None and len(self._step_members) >= self._member_cap:
            return 0
        return self._max_num_active_reqs

    @max_num_active_reqs.setter
    def max_num_active_reqs(self, value: int) -> None:
        self._max_num_active_reqs = value

    def _step_full(self, request: Any) -> bool:
        return (
            self._member_cap is not None
            and request.request_id not in self._step_members
            and len(self._step_members) >= self._member_cap
        )

    def _join(self, request: Any, tokens: int) -> int:
        if tokens > 0 and self._member_cap is not None:
            self._step_members.add(request.request_id)
        return tokens

    def install_cost_model(self, model: StepCostModel) -> None:
        self._cost = model
        self._pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        logger.info("Pipeline chunk scheduler: %s", model.describe())

    def _add_rows(self, tokens: int) -> None:
        if self._cost is not None and self._cost.rows is not None:
            page = self._cost.rows[0]
            self._step_rows += -(-tokens // page) * page

    def _row_room(self) -> int | None:
        """Tokens a sequence added to the step can take without pushing the
        step's rows past the window limit (a page multiple), or None."""
        if self._cost is None or self._cost.rows is None:
            return None
        return max(self._cost.rows[1] - self._step_rows, 0)

    def _attended(self, tokens: int, prefix: int) -> tuple[float, float]:
        if self._cost is None:
            return attended(tokens, prefix)
        return self._cost.attended(tokens, prefix)

    def _account(self, tokens: int, prefix: int) -> None:
        pairs, squares = self._attended(tokens, prefix)
        self._step_tokens += tokens
        self._step_pairs += pairs
        self._step_squares += squares

    def schedule(self, throttle_prefills: bool = False):
        self._step_tokens = 0
        self._step_pairs = 0.0
        self._step_squares = 0.0
        self._step_prefill_tokens = 0
        self._step_schedule = 0
        self._step_rows = 0
        self._seeded = set()
        self._step_members = set()
        if self._order_remaining:
            self._order_by_remaining_prefill()
        self._step_limit = self._pending_step_limit()
        # Every running request past its prefill with a token left to
        # compute takes it this step; count them before the loop sizes any
        # prefill chunk. A request whose last chunk is still in flight has
        # nothing to compute yet.
        for request in self.running:
            computed = request.num_computed_tokens
            if computed >= _prefill_end(request) and request.num_tokens > computed:
                self._account(1, computed)
                self._add_rows(1)
                self._seeded.add(request.request_id)
        output = super().schedule(throttle_prefills)
        if self._step_log:
            self._log_step(output)
        return output

    def _remaining_prefill(self, request: Any, now: float) -> int:
        """Prompt tokens a request still has to compute: exact once it runs,
        else the prompt minus its prefix-cache hit, looked up again after
        ``_HIT_REFRESH_S``."""
        if request.num_computed_tokens:
            return max(_prefill_end(request) - request.num_computed_tokens, 0)
        if not self.kv_cache_manager.prefix_cache_lookup_enabled(request):
            return _prefill_end(request)
        hit, seen = self._hits.get(request.request_id, (0, -math.inf))
        if now - seen > _HIT_REFRESH_S:
            _, hit, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
                request.block_hashes, request.num_tokens - 1
            )
            self._hits[request.request_id] = (hit, now)
        return max(_prefill_end(request) - hit, 0)

    def _order_by_remaining_prefill(self) -> None:
        """Hands the step's tokens to the shortest remaining prefill first, in
        the running and the waiting queue; a request older than
        ``_ORDER_AGE_S`` goes ahead in arrival order. Preemption still takes
        the running queue's last request, now the youngest longest prefill."""
        now = time.time()

        def key(request: Any) -> tuple[float, ...]:
            if now - request.arrival_time > _ORDER_AGE_S:
                return (0, request.arrival_time)
            return (1, self._remaining_prefill(request, now), request.arrival_time)

        self.running.sort(key=key)
        waiting = cast(FCFSRequestQueue, self.waiting)
        ordered = sorted(waiting, key=key)
        waiting.clear()
        waiting.extend(ordered)
        waiting_ids = {request.request_id for request in ordered}
        self._hits = {
            request_id: hit
            for request_id, hit in self._hits.items()
            if request_id in waiting_ids
        }

    def _log_step(self, output: Any) -> None:
        """One line per step: tokens, modelled ms, queues and each member as
        ``chunk@prefix/prompt:id``."""
        self._log_id += 1
        self._log_ids[id(output)] = self._log_id
        members = []
        for req_id, tokens in output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if request is None:
                continue
            prefix = request.num_computed_tokens - tokens
            members.append(
                f"{tokens}@{prefix}/{request.num_prompt_tokens}:{req_id[-8:]}"
            )
        estimate = self.step_estimate_ms(output)
        logger.info(
            "PP step %d t=%.3f n=%d est=%s run=%d wait=%d kvw=%d lim=%s "
            "clips=%d waits=%d m=%s",
            self._log_id,
            time.monotonic(),
            output.total_num_scheduled_tokens,
            "-" if estimate is None else f"{estimate:.1f}",
            len(self.running),
            len(self.waiting),
            len(self.kv_holding_waiting),
            self._step_limit,
            self._clips,
            self._waits,
            ",".join(members),
        )

    def update_from_output(self, scheduler_output, model_runner_output):
        if self._step_log:
            step = self._log_ids.pop(id(scheduler_output), -1)
            logger.info("PP done %d t=%.3f", step, time.monotonic())
        return super().update_from_output(scheduler_output, model_runner_output)

    def step_estimate_ms(self, scheduler_output: Any) -> float | None:
        """Modelled time on one stage of the step the last ``schedule``
        produced, in ms; None until the cost model is installed."""
        if self._cost is None:
            return None
        pairs = squares = 0.0
        for req_id, tokens in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            # schedule() already counted the step's tokens as computed.
            prefix = request.num_computed_tokens - tokens if request is not None else 0
            step_pairs, step_squares = self._cost.attended(tokens, prefix)
            pairs += step_pairs
            squares += step_squares
        buckets = self._cost.buckets
        total = scheduler_output.total_num_scheduled_tokens
        bucket = next((b for b in buckets if b >= total), buckets[-1])
        return self._cost.step_ms(bucket, pairs, squares)

    def _pending_step_limit(self) -> int | None:
        """The bucket a step is held to: the prefill work still to schedule
        spread over up to as many steps as the pipeline has stages, rounded
        up to a granule, at most a full step. Of those spreads the one that
        gets the work through the pipeline soonest is taken: a step of half
        the tokens that takes as long as the whole one only adds steps.
        None until the cost model is installed or when no prefill work is
        pending."""
        if self._cost is None:
            return None
        pending = 0
        for request in self.running:
            pending += max(_prefill_end(request) - request.num_computed_tokens, 0)
        # Requests holding KV blocks (including async KV loads) wait in a
        # separate queue. Count both queues before the base scheduler scans
        # them. deferred_waiting tracks a subset of these requests, so adding
        # it separately would double-count their remaining prompt work.
        for queue in (self.waiting, self.kv_holding_waiting):
            for request in queue:
                pending += max(_prefill_end(request) - request.num_computed_tokens, 0)
        if pending == 0:
            return None
        granularity = self._cost.granularity
        buckets = self._cost.buckets
        limit, soonest = buckets[-1], math.inf
        for spread in range(1, self._pp_size + 1):
            share = -(-pending // spread)
            share = -(-share // granularity) * granularity
            share = min(buckets[-1], max(granularity, share))
            bucket = next(b for b in buckets if b >= share)
            # The last of the work leaves the pipeline a stage count minus
            # one steps after its step enters.
            steps = -(-pending // share) + self._pp_size - 1
            done_ms = steps * self._cost.step_ms(bucket, *self._cost.attended(share, 0))
            if done_ms < soonest:
                limit, soonest = share, done_ms
        return limit

    def _mamba_block_aligned_split(
        self,
        request: Any,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        if num_new_tokens > 0 and self._step_full(request):
            return 0
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        if start >= _prefill_end(request):
            if request.request_id not in self._seeded:
                room = self._row_room()
                if room is not None and num_new_tokens > room:
                    # A step at its row limit has no window for one more page.
                    self._waits += 1
                    num_new_tokens = room
                self._account(num_new_tokens, start)
                self._add_rows(num_new_tokens)
            return self._join(request, num_new_tokens)
        if self._cost is not None and num_new_tokens > 0:
            cap = self._cost.chunk(
                start,
                num_new_tokens,
                self._step_tokens,
                self._step_pairs,
                self._step_squares,
                self._step_limit,
                self._step_schedule,
            )
            if cap == 0 and self._step_prefill_tokens == 0:
                # The first prefill chunk of a step always advances.
                cap = min(num_new_tokens, self._cost.granularity)
            if cap == 0:
                self._waits += 1
            elif cap < num_new_tokens:
                self._clips += 1
                logger.debug(
                    "Pipeline chunk: request %s prefix %d, %d -> %d tokens "
                    "(step holds %d)",
                    request.request_id,
                    start,
                    num_new_tokens,
                    cap,
                    self._step_tokens,
                )
            num_new_tokens = cap
        room = self._row_room()
        if room is not None and num_new_tokens > room:
            if room == 0:
                self._waits += 1
            else:
                self._clips += 1
            num_new_tokens = room
        if self._mamba_split and num_new_tokens > 0:
            num_new_tokens = super()._mamba_block_aligned_split(
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        self._account(num_new_tokens, start)
        self._add_rows(num_new_tokens)
        self._step_prefill_tokens += num_new_tokens
        if self._cost is not None:
            self._step_schedule += self._cost.pairs(num_new_tokens, start)
        return self._join(request, num_new_tokens)


def profile_and_install_cost_model(scheduler: Any, executor: Any) -> None:
    """Time every stage's forwards and hand the scheduler the model."""
    if not isinstance(scheduler, TpuPipelineChunkScheduler):
        return
    reports = executor.collective_rpc("profile_pipeline_chunks")
    granularity = max(int(report["granularity"]) for report in reports)
    schedules = [
        tuple(int(x) for x in report["schedule"])
        for report in reports
        if report.get("schedule") is not None
    ]
    topks = [int(report["topk"]) for report in reports if report.get("topk")]
    model = StepCostModel.fit(
        [[tuple(s) for s in report["samples"]] for report in reports],
        envs.TPU_PP_CHUNK_SLACK,
        granularity,
        # Each worker reports its kernel schedule as (pairs, bq, bkv).
        cast(tuple[int, int, int], min(schedules)) if schedules else None,
        # Sparse attention: the context tokens a query attends at most.
        max(topks) if topks else None,
    )
    layouts = [tuple(report["rows"]) for report in reports if report.get("rows")]
    if layouts:
        rows = (max(page for page, _ in layouts), min(limit for _, limit in layouts))
        model = dataclasses.replace(model, rows=rows)
    scheduler.install_cost_model(model)


def patch_engine_core_for_pp_chunks(vllm_config: Any) -> None:
    """Have the engine core time the stages once its executor and scheduler
    exist. Installed from the platform's config check (in-process engines)
    and from the engine-core process entry point; idempotent."""
    if not uses_dynamic_chunks(vllm_config):
        return
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_pp_chunks_patch", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        profile_and_install_cost_model(self.scheduler, self.model_executor)

    EngineCore.__init__ = __init__
    EngineCore._tpu_pp_chunks_patch = True
