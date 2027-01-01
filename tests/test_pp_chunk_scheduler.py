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
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.log_capture import captured_records
from tests.scheduler_test_utils import (
    _build_real_scheduler,
    _local_model_config,
    _make_real_request,
)
from vllm_torchtpu.core import pp_chunk_scheduler
from vllm_torchtpu.core.pp_chunk_scheduler import (
    SCHEDULER_CLS,
    TpuPipelineChunkScheduler,
    install_chunk_limits_from_workers,
    patch_engine_core_for_pp_chunks,
    uses_dynamic_chunks,
)
from vllm_torchtpu.core.pp_chunks import (
    StepCostModel,
    chunk_pairs,
    population_floor,
)

BUCKETS = [4096, 8192, 12288, 16384]
_EMPTY_STEP = SimpleNamespace(total_num_scheduled_tokens=0)


def _model(attn=1.5e-7, slack=0.1, granularity=4096) -> StepCostModel:
    linear = {b: 12.0 + 0.0109 * b for b in BUCKETS}
    full = linear[16384] + attn * 16384**2 / 2
    return StepCostModel(BUCKETS, linear, attn, full * (1 + slack), granularity)


def _scheduler(
    mamba_split=False,
    cost=None,
    running=(),
    waiting=(),
    step_limit=None,
    kv_holding_waiting=(),
    granularity=None,
    schedule=None,
    lone_prompt=True,
    equal_cost=True,
    step_floor=False,
) -> TpuPipelineChunkScheduler:
    """A scheduler as the engine hook leaves it: with ``cost``, after
    ``install_cost_model``; with only ``granularity``, after
    ``install_chunk_limits``."""
    scheduler = TpuPipelineChunkScheduler.__new__(TpuPipelineChunkScheduler)
    scheduler._lone_prompt = lone_prompt
    scheduler._equal_cost = equal_cost
    scheduler._step_floor = step_floor
    scheduler._cost = cost
    scheduler._granularity = cost.granularity if cost is not None else granularity
    scheduler._schedule = cost.schedule if cost is not None else schedule
    scheduler._step_limit = step_limit
    scheduler._pp_size = 8
    scheduler.waiting = list(waiting)
    scheduler.kv_holding_waiting = list(kv_holding_waiting)
    # An empty prefix cache.
    scheduler.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=lambda r: 0)
    scheduler.scheduler_config = SimpleNamespace(max_num_batched_tokens=16384)
    scheduler.vllm_config = SimpleNamespace(
        scheduler_config=scheduler.scheduler_config,
        parallel_config=SimpleNamespace(pipeline_parallel_size=8),
    )
    scheduler._mamba_split = mamba_split
    scheduler.need_mamba_block_aligned_split = True
    scheduler.running = list(running)
    # Room in the running batch for every request a test adds.
    scheduler.max_num_active_reqs = 256
    scheduler.num_waiting_for_streaming_input = 0
    scheduler._step_tokens = 0
    scheduler._step_pairs = 0.0
    scheduler._step_squares = 0.0
    scheduler._step_prefill_tokens = 0
    scheduler._step_schedule = 0
    scheduler._seeded = set()
    scheduler._clips = 0
    scheduler._waits = 0
    return scheduler


def _request(computed: int, prompt: int, req_id="r", num_tokens=None, in_flight=0):
    num_tokens = prompt if num_tokens is None else num_tokens
    return SimpleNamespace(
        num_computed_tokens=computed,
        num_prompt_tokens=prompt,
        num_tokens=num_tokens,
        request_id=req_id,
        # A prefix-cache hit leaves the last token to recompute.
        get_max_cache_hit_length=lambda: num_tokens - 1,
        # Tokens of its steps whose output has not returned.
        num_in_flight_tokens=in_flight,
        num_stale_output_tokens=0,
    )


def _decode(req_id: str, computed: int = 8192):
    return _request(computed, computed, req_id, num_tokens=computed + 1)


def test_without_a_model_chunks_pass_through():
    scheduler = _scheduler()
    assert scheduler._mamba_block_aligned_split(_request(0, 65536), 16384) == 16384
    assert scheduler._step_tokens == 16384
    assert scheduler._step_prefill_tokens == 16384


def test_prefix_free_first_chunk_is_untouched():
    scheduler = _scheduler(cost=_model())
    assert scheduler._mamba_block_aligned_split(_request(0, 65536), 16384) == 16384
    assert scheduler._clips == 0


def test_chunk_behind_a_prefix_is_clipped_and_accounted():
    scheduler = _scheduler(cost=_model())
    got = scheduler._mamba_block_aligned_split(_request(16384, 65536), 16384)
    assert got == 12288
    assert scheduler._step_tokens == 12288
    assert scheduler._step_pairs == pytest.approx(12288.0 * 16384)
    assert scheduler._step_squares == pytest.approx(12288.0**2)
    assert scheduler._clips == 1
    # The step is at its target: the next request waits for the next step.
    assert scheduler._mamba_block_aligned_split(_request(0, 65536, "s"), 16384) == 0
    assert scheduler._waits == 1
    assert scheduler._step_tokens == 12288


def test_a_light_chunk_leaves_room_for_the_next_request():
    scheduler = _scheduler(cost=_model())
    assert scheduler._mamba_block_aligned_split(_request(16384, 20480), 4096) == 4096
    assert scheduler._mamba_block_aligned_split(_request(0, 65536, "s"), 16384) == 12288
    assert scheduler._step_tokens == 16384


def test_the_first_prefill_of_a_step_advances_even_behind_decodes():
    # Decodes so deep in their contexts that they alone exceed the target.
    decodes = [_decode(f"d{i}", 40_000_000) for i in range(32)]
    scheduler = _scheduler(cost=_model(), running=decodes)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_tokens == 32
    assert scheduler._step_prefill_tokens == 0
    assert scheduler._cost.chunk(65536, 16384, 32, scheduler._step_pairs, 32.0) == 0
    # One granule for the first prompt anyway.
    assert scheduler._mamba_block_aligned_split(_request(65536, 131072), 16384) == 4096
    # A second prompt waits for the next step.
    assert (
        scheduler._mamba_block_aligned_split(_request(65536, 131072, "s"), 16384) == 0
    )
    assert scheduler._waits == 1


def test_decodes_are_counted_once_before_prefill_chunks_are_sized():
    decodes = [_decode(f"d{i}", 8192) for i in range(37)]
    scheduler = _scheduler(cost=_model(), running=decodes)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_tokens == 37
    assert scheduler._step_pairs == pytest.approx(37.0 * 8192)
    # The running loop visits the decodes: nothing is added twice.
    assert scheduler._mamba_block_aligned_split(decodes[0], 1) == 1
    assert scheduler._step_tokens == 37
    # A prefill chunk lands the step total on a granule multiple.
    assert (
        scheduler._mamba_block_aligned_split(_request(0, 65536), 16384 - 37)
        == 16384 - 37
    )
    assert scheduler._step_tokens == 16384


def test_a_prefill_still_in_flight_is_not_seeded_as_a_decode():
    in_flight = [_request(8192, 8192, f"p{i}") for i in range(6)]
    scheduler = _scheduler(cost=_model(), running=in_flight)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_tokens == 0 and not scheduler._seeded
    # Two whole 8K prompts still share one step.
    assert scheduler._mamba_block_aligned_split(_request(0, 8192, "a"), 8192) == 8192
    assert scheduler._mamba_block_aligned_split(_request(0, 8192, "b"), 8192) == 8192


def test_a_decode_admitted_after_the_seed_is_counted_when_visited():
    scheduler = _scheduler(cost=_model(attn=1e-2))
    scheduler._step_tokens = 4096
    scheduler._step_prefill_tokens = 4096
    assert scheduler._mamba_block_aligned_split(_decode("late"), 1) == 1
    assert scheduler._clips == 0
    assert scheduler._step_tokens == 4097
    assert scheduler._step_pairs == pytest.approx(8192.0)


def test_a_resumed_request_replaying_output_is_sized_like_prefill():
    scheduler = _scheduler(cost=_model())
    scheduler._step_tokens = 4096
    scheduler._step_prefill_tokens = 4096
    request = _request(65536, 65536, num_tokens=65540)
    assert scheduler._mamba_block_aligned_split(request, 3) == 3
    assert scheduler._clips == 0
    assert scheduler._step_prefill_tokens == 4099
    assert scheduler._step_pairs == pytest.approx(3.0 * 65536)


def test_external_and_local_computed_tokens_count_as_prefix():
    scheduler = _scheduler(cost=_model())
    got = scheduler._mamba_block_aligned_split(
        _request(0, 65536),
        16384,
        num_new_local_computed_tokens=8192,
        num_external_computed_tokens=8192,
    )
    assert got == 12288


def test_mamba_alignment_runs_after_the_clip_when_the_model_needs_it():
    scheduler = _scheduler(mamba_split=True, cost=_model())
    seen = {}

    def align(self, request, num_new_tokens, local=0, external=0):
        seen["tokens"] = num_new_tokens
        return num_new_tokens - 1

    with patch.object(Scheduler, "_mamba_block_aligned_split", align):
        got = scheduler._mamba_block_aligned_split(_request(16384, 65536), 16384)
    assert seen["tokens"] == 12288
    assert got == 12287
    assert scheduler._step_tokens == 12287


def test_a_limited_step_takes_one_small_chunk_and_fills_with_it():
    scheduler = _scheduler(cost=_model(granularity=2048), step_limit=4096)
    assert scheduler._mamba_block_aligned_split(_request(0, 65536), 16384) == 4096
    assert scheduler._clips == 1
    # The step is full: the next request waits for the next step.
    assert scheduler._mamba_block_aligned_split(_request(0, 65536, "s"), 16384) == 0
    assert scheduler._waits == 1


def test_the_step_limit_spreads_the_pending_prefill_over_the_stages():
    model = _model(granularity=2048)
    lone = [_request(0, 32768)]
    scheduler = _scheduler(cost=model, running=lone)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    # 32K over 8 stages: 4K steps.
    assert scheduler._step_limit == 4096
    # 8K left of a prompt: 2K steps pad to the 4K bucket and take as long
    # as 4K ones, so two 4K steps finish sooner than four.
    scheduler = _scheduler(cost=model, running=[_request(24576, 32768)])
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit == 4096
    # Waiting requests count; enough work keeps full steps.
    waiting = [_request(0, 65536, f"w{i}") for i in range(4)]
    scheduler = _scheduler(cost=model, running=lone, waiting=waiting)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit == 16384
    # Requests whose prefill is fully scheduled add nothing: no limit.
    scheduler = _scheduler(cost=model, running=[_decode("d")])
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit is None
    # Without a model there is no limit.
    scheduler = _scheduler(running=lone)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit is None


def test_lone_prompt_chunks_off_leaves_steps_unlimited():
    lone = [_request(0, 32768)]
    scheduler = _scheduler(cost=_model(granularity=2048), running=lone)
    scheduler._lone_prompt = False
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit is None
    # Equal-cost sizing still clips a chunk behind a prefix.
    got = scheduler._mamba_block_aligned_split(_request(16384, 65536), 16384)
    assert 0 < got < 16384


def test_without_a_cost_model_a_lone_prompt_spreads_over_every_stage():
    lone = [_request(0, 32768)]
    scheduler = _scheduler(granularity=2048, running=lone, equal_cost=False)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    # 32K over 8 stages: 4K steps.
    assert scheduler._step_limit == 4096
    # 8K left of a prompt: a granule per stage, with no cost model to say
    # that fewer, larger steps would finish sooner.
    scheduler = _scheduler(
        granularity=2048, running=[_request(24576, 32768)], equal_cost=False
    )
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit == 2048
    # Five prompts fill a full step on every stage: no limit.
    waiting = [_request(0, 32768, f"w{i}") for i in range(5)]
    scheduler = _scheduler(granularity=2048, waiting=waiting, equal_cost=False)
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    assert scheduler._step_limit is None
    assert scheduler._mamba_block_aligned_split(waiting[0], 16384) == 16384
    assert scheduler._clips == 0 and scheduler._waits == 0


def test_without_a_cost_model_a_limited_step_fills_with_one_chunk():
    scheduler = _scheduler(granularity=2048, step_limit=4096, equal_cost=False)
    assert scheduler._mamba_block_aligned_split(_request(0, 65536), 16384) == 4096
    assert scheduler._clips == 1
    # The step is full: the next request waits for the next step.
    assert scheduler._mamba_block_aligned_split(_request(0, 65536, "s"), 16384) == 0
    assert scheduler._waits == 1


def test_without_a_cost_model_the_pair_capacity_backs_a_deep_chunk_off():
    schedule = (10000, 256, 256)
    scheduler = _scheduler(granularity=2048, schedule=schedule, equal_cost=False)
    # 16K behind 48K needs 64 * 192 + 2080 pairs: over 10000.
    got = scheduler._mamba_block_aligned_split(_request(49152, 131072), 16384)
    assert got == 10240 and scheduler._clips == 1
    assert chunk_pairs(schedule, got, 49152) <= 10000
    assert chunk_pairs(schedule, got + 2048, 49152) > 10000
    assert scheduler._step_schedule == chunk_pairs(schedule, got, 49152)
    # Pairs already in the step leave less room, and the step total stays
    # on a granule multiple.
    got = scheduler._mamba_block_aligned_split(_request(0, 65536, "s"), 16384)
    assert got == 12288
    assert scheduler._step_tokens % 2048 == 0
    assert scheduler._step_schedule <= 10000


def test_kv_holding_queue_does_not_shrink_the_pending_work_budget():
    pending = [_request(0, 65536, f"w{i}") for i in range(4)]
    scheduler = _scheduler(cost=_model(granularity=2048), waiting=pending)
    assert scheduler._pending_step_limit() == 16384

    # Queue placement alone does not consume prompt tokens. Requests holding
    # KV blocks must contribute the same pending work as other waiting requests.
    scheduler.waiting = []
    scheduler.kv_holding_waiting = pending
    assert scheduler._pending_step_limit() == 16384

    # Splitting requests across both queues must preserve the same budget.
    scheduler.waiting = pending[:2]
    scheduler.kv_holding_waiting = pending[2:]
    assert scheduler._pending_step_limit() == 16384
    scheduler.waiting = []

    # Count only the remaining prompt work, even in the KV-holding queue.
    scheduler.kv_holding_waiting = [_request(24576, 32768)]
    assert scheduler._pending_step_limit() == 4096
    scheduler.kv_holding_waiting = [_decode("done")]
    assert scheduler._pending_step_limit() is None


def test_waiting_requests_past_a_full_pipeline_are_not_looked_up():
    waiting = [_request(0, 65536, f"w{i}") for i in range(4)]
    scheduler = _scheduler(cost=_model(granularity=2048), waiting=waiting)
    looked_up = []

    def no_hit(request):
        looked_up.append(request.request_id)
        return 0

    scheduler.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=no_hit)
    # Two uncached 64K prompts fill 8 stages with 16K steps; the other two
    # count whole.
    assert scheduler._pending_step_limit() == 16384
    assert looked_up == ["w0", "w1"]


def test_waiting_requests_past_the_free_running_slots_are_not_looked_up():
    waiting = [_request(0, 65536, f"w{i}") for i in range(4)]
    scheduler = _scheduler(granularity=2048, waiting=waiting, equal_cost=False)
    looked_up = []

    def hit(request):
        looked_up.append(request.request_id)
        return 61440

    scheduler.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=hit)
    # Four 4K tails over 8 stages: 2K steps.
    assert scheduler._pending_step_limit() == 2048
    # A step admits two of them at most; the other two count whole.
    looked_up.clear()
    scheduler.max_num_active_reqs = 2
    assert scheduler._pending_step_limit() is None
    assert looked_up == ["w0", "w1"]


def test_a_prompt_scoring_request_counts_its_prompt_past_its_hit_limit():
    # Prompt logprobs from token 32768 on: admission reads the prefix cache
    # no further.
    scoring = _request(0, 65536, "scoring")
    scoring.get_max_cache_hit_length = lambda: 32768
    scheduler = _scheduler(granularity=2048, waiting=[scoring], equal_cost=False)
    scheduler.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=lambda r: 61440)
    # 32K over 8 stages: 4K steps.
    assert scheduler._pending_step_limit() == 4096


def test_the_step_limit_keeps_a_prompt_whole_when_halves_are_no_faster():
    # A 4K step costs more than an 8K one: a lone 8K prompt on 4 stages
    # leaves sooner as one step (4 steps of 109 ms) than as two (5 of 118).
    buckets = [4096, 8192, 12288, 16384]
    linear = {4096: 118.0, 8192: 109.0, 12288: 133.0, 16384: 164.0}
    model = StepCostModel(buckets, linear, 3.3e-8, 330.0, 4096)
    scheduler = _scheduler(cost=model, running=[_request(0, 8192)])
    scheduler._pp_size = 4
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
        assert scheduler._step_limit == 8192
        # Two such prompts: one each per step, not both in one.
        scheduler.waiting = [_request(0, 8192, "w")]
        scheduler.schedule()
        assert scheduler._step_limit == 8192
        # Four: still one prompt per step, all four stages busy.
        scheduler.waiting = [_request(0, 8192, f"w{i}") for i in range(3)]
        scheduler.schedule()
        assert scheduler._step_limit == 8192


@pytest.mark.parametrize(
    ("work", "step", "floor"),
    [
        (0, 32768, 8192),
        # 0.5 granules per step round to the even 0: one granule at least.
        (20480, 32768, 8192),
        (40960, 32768, 8192),
        (57344, 32768, 8192),
        # 1.5 and 2.5 round to the even 2, 3.5 and 4.5 to the even 4.
        (61440, 32768, 16384),
        (65536, 32768, 16384),
        (102400, 32768, 16384),
        (143360, 32768, 32768),
        (184320, 32768, 32768),
        # 5.5 granules: held to the step.
        (225280, 32768, 32768),
        (143360, 24576, 24576),
    ],
)
def test_population_floor_rounds_the_work_per_step_to_granules(work, step, floor):
    assert population_floor(work, 5, 8192, step) == floor


def _pp4_model() -> StepCostModel:
    """The step cost model a 16-chip PP4xPCP8 stage fit at startup."""
    buckets = [4096, 8192, 16384, 24576, 32768]
    linear = {4096: 39.5, 8192: 65.9, 16384: 107.0, 24576: 151.0, 32768: 200.5}
    attn = 1.663e-8
    full = linear[32768] + attn * 32768**2 / 2
    return StepCostModel(buckets, linear, attn, full * 1.1, 8192)


def _pp4_scheduler(running=(), waiting=(), hit=0, step_floor=True, **kwargs):
    """Four stages of 32K steps in 8K granules, so the step floor spreads
    over five steps; waiting requests hit ``hit`` tokens of prefix cache."""
    scheduler = _scheduler(
        running=running, waiting=waiting, step_floor=step_floor, **kwargs
    )
    scheduler._pp_size = 4
    scheduler.scheduler_config.max_num_batched_tokens = 32768
    scheduler.kv_cache_manager = SimpleNamespace(get_num_cached_tokens=lambda r: hit)
    return scheduler


def _in_flight(count: int, prompt: int, new: int):
    """Requests with their whole prompt scheduled, ``new`` tokens of it (past
    a prefix hit) in flight."""
    return [_request(prompt, prompt, f"f{i}", in_flight=new) for i in range(count)]


def _waiting(count: int, prompt: int):
    return [_request(0, prompt, f"w{i}") for i in range(count)]


def test_the_step_floor_counts_the_prompts_in_flight_of_other_requests():
    """Six 8K prompts in flight and two waiting, on four stages: spread over
    the stages, the two waiting ones take 8K steps, but the 64K pending and in
    flight over five steps is 1.6 granules, so a step holds 16K. A lone 64K
    prompt with 48K of it in flight keeps 8K steps for its last 16K: its own
    tokens in flight do not count."""
    in_flight, waiting = _in_flight(6, 8192, 8192), _waiting(2, 8192)
    scheduler = _pp4_scheduler(in_flight, waiting, cost=_pp4_model(), step_floor=False)
    assert scheduler._pending_step_limit() == 8192
    scheduler = _pp4_scheduler(in_flight, waiting, cost=_pp4_model())
    assert scheduler._pending_step_limit() == 16384
    lone = [_request(49152, 65536, in_flight=49152)]
    assert _pp4_scheduler(lone, cost=_pp4_model())._pending_step_limit() == 8192
    # Decode tokens in flight are no prompt work.
    decodes = [
        _request(8193, 8192, f"d{i}", num_tokens=8193, in_flight=1) for i in range(6)
    ]
    assert _pp4_scheduler(decodes, cost=_pp4_model())._inflight_prefill_tokens() == 0


@pytest.mark.parametrize(
    ("running", "waiting", "hit", "spread_limit", "floored_limit"),
    [
        (_in_flight(4, 8192, 8192), [], 0, None, None),
        (_in_flight(5, 8192, 8192), _waiting(1, 8192), 0, 8192, 8192),
        (_in_flight(6, 8192, 8192), _waiting(4, 8192), 0, 8192, 16384),
        (_in_flight(7, 8192, 8192), _waiting(5, 8192), 0, 16384, 16384),
        (_in_flight(9, 8192, 8192), _waiting(5, 8192), 0, 16384, 24576),
        (_in_flight(13, 8192, 8192), _waiting(8, 8192), 0, 16384, 32768),
        (_in_flight(9, 131072, 8192), _waiting(5, 131072), 122880, 16384, 24576),
        ([], _waiting(1, 65536), 0, 16384, 16384),
    ],
)
def test_the_step_floor_only_ever_raises_the_spread_limit(
    running, waiting, hit, spread_limit, floored_limit
):
    """8K prompts, or 8K past a 120K prefix hit, in flight and waiting on
    four stages. Without TPU_PP_STEP_FLOOR a step holds what spreading the
    pending work over the stages gives; with it, at least the work pending and
    in flight over five steps, rounded to granules."""
    scheduler = _pp4_scheduler(
        running, waiting, hit, step_floor=False, cost=_pp4_model()
    )
    assert scheduler._pending_step_limit() == spread_limit
    scheduler = _pp4_scheduler(running, waiting, hit, cost=_pp4_model())
    assert scheduler._pending_step_limit() == floored_limit


def test_the_step_floor_needs_a_cost_model_and_lone_prompt_chunks():
    in_flight, waiting = _in_flight(6, 8192, 8192), _waiting(2, 8192)
    # Without a cost model: 16K pending over four stages.
    scheduler = _pp4_scheduler(in_flight, waiting, granularity=8192, equal_cost=False)
    assert scheduler._pending_step_limit() == 8192
    scheduler = _pp4_scheduler(in_flight, waiting, cost=_pp4_model(), lone_prompt=False)
    assert scheduler._pending_step_limit() is None


def test_the_startup_log_says_whether_steps_get_a_floor():
    """With a cost model the log names the spread and the stages; without
    one a warning says the floor does not apply."""
    with captured_records(pp_chunk_scheduler.logger) as records:
        _scheduler(step_floor=True).install_cost_model(_model())
        _scheduler(step_floor=True, equal_cost=False).install_chunk_limits(4096, None)
        _scheduler().install_cost_model(_model())
        _scheduler(equal_cost=False).install_chunk_limits(4096, None)
    floor = [r for r in records if "TPU_PP_STEP_FLOOR" in r.getMessage()]
    assert [r.levelno for r in floor] == [logging.INFO, logging.WARNING]
    assert "over 9 steps, with 8 stages" in floor[0].getMessage()


def test_schedule_resets_the_step_accounting():
    scheduler = _scheduler(cost=_model())
    scheduler._step_tokens = 5
    scheduler._step_pairs = 7.0
    scheduler._step_squares = 9.0
    scheduler._step_prefill_tokens = 5
    scheduler._seeded = {"x"}
    with patch.object(Scheduler, "schedule", return_value="out") as schedule:
        assert scheduler.schedule(throttle_prefills=True) == "out"
    schedule.assert_called_once_with(True)
    assert scheduler._step_tokens == 0 and scheduler._step_pairs == 0.0
    assert scheduler._step_squares == 0.0
    assert scheduler._step_prefill_tokens == 0 and not scheduler._seeded


def _config(pp=8, cls=SCHEDULER_CLS):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        scheduler_config=SimpleNamespace(scheduler_cls=cls),
    )


def test_uses_dynamic_chunks_follows_the_installed_scheduler_class():
    assert uses_dynamic_chunks(_config())
    assert not uses_dynamic_chunks(_config(pp=1))
    assert not uses_dynamic_chunks(_config(cls=None))
    assert not uses_dynamic_chunks(_config(cls="other.Scheduler"))
    assert not uses_dynamic_chunks(None)


class _Executor:
    def __init__(self, reports):
        self.reports = reports
        self.calls = []

    def collective_rpc(self, method):
        self.calls.append(method)
        return self.reports


def _report(offset: float, granularity=4096):
    return {
        "granularity": granularity,
        "samples": [(b, 0, offset + b * 0.01) for b in BUCKETS],
        "schedule": (14000 - int(offset), 256, 256),
    }


def test_equal_cost_chunks_install_a_model_merged_from_every_stage(monkeypatch):
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_CHUNK_SLACK", 0.1)
    executor = _Executor([_report(10.0), _report(20.0)])
    scheduler = _scheduler()
    install_chunk_limits_from_workers(scheduler, executor)
    assert executor.calls == ["profile_pipeline_chunks"]
    assert scheduler._cost.linear_ms[16384] == pytest.approx(20.0 + 163.84)
    assert scheduler._cost.target_ms == pytest.approx(1.1 * (20.0 + 163.84))
    assert scheduler._cost.granularity == 4096
    # The smallest stage capacity is kept.
    assert scheduler._cost.schedule == (13980, 256, 256)
    assert scheduler._granularity == 4096
    assert scheduler._schedule == (13980, 256, 256)


def test_without_equal_cost_chunks_the_stages_report_limits_untimed():
    executor = _Executor(
        [
            {"granularity": 4096, "schedule": (14000, 256, 256)},
            {"granularity": 4352, "schedule": (13980, 256, 256)},
            {"granularity": 4096, "schedule": None},
        ]
    )
    scheduler = _scheduler(equal_cost=False)
    scheduler._pp_size = 1
    install_chunk_limits_from_workers(scheduler, executor)
    assert executor.calls == ["pipeline_chunk_limits"]
    assert scheduler._cost is None
    # The largest granule and the smallest stage capacity are kept.
    assert scheduler._granularity == 4352
    assert scheduler._schedule == (13980, 256, 256)
    assert scheduler._pp_size == 8


def test_install_chunk_limits_skips_other_schedulers(monkeypatch):
    executor = _Executor([])
    install_chunk_limits_from_workers(object(), executor)
    assert executor.calls == []


def test_engine_core_patch_installs_after_init_of_subclasses(monkeypatch):
    from vllm.v1.engine import core as engine_core

    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_CHUNK_SLACK", 0.1)

    class FakeCore:
        def __init__(self, *args, **kwargs):
            self.scheduler = _scheduler()
            self.model_executor = _Executor([_report(10.0)])

    class FakeProc(FakeCore):
        def __init__(self):
            super().__init__()
            self.after_init = self.scheduler._cost

    monkeypatch.setattr(engine_core, "EngineCore", FakeCore)
    patch_engine_core_for_pp_chunks(_config())
    assert FakeCore._tpu_pp_chunks_patch
    assert FakeCore().scheduler._cost is not None
    assert FakeProc().after_init is not None
    # A second install is a no-op.
    init = FakeCore.__init__
    patch_engine_core_for_pp_chunks(_config())
    assert FakeCore.__init__ is init


def test_engine_core_patch_is_skipped_without_dynamic_chunks(monkeypatch):
    from vllm.v1.engine import core as engine_core

    class FakeCore:
        pass

    monkeypatch.setattr(engine_core, "EngineCore", FakeCore)
    patch_engine_core_for_pp_chunks(_config(cls=None))
    assert not hasattr(FakeCore, "_tpu_pp_chunks_patch")


def test_the_step_estimate_prices_the_step_the_cost_model_sees():
    cost = _model()
    scheduler = _scheduler(cost=cost)
    # schedule() has already counted the step's tokens as computed
    scheduler.requests = {
        "a": _request(12288, 32768, "a"),
        "d": _request(8193, 8192, "d", num_tokens=8193),
    }
    step = SimpleNamespace(
        num_scheduled_tokens={"a": 4096, "d": 1, "gone": 7},
        total_num_scheduled_tokens=4104,
    )
    pairs = 4096 * 8192 + 1 * 8192
    squares = 4096**2 + 1 + 49
    assert scheduler.step_estimate_ms(step) == cost.step_ms(8192, pairs, squares)
    # past the largest bucket the step is priced at that bucket
    step.total_num_scheduled_tokens = 20000
    assert scheduler.step_estimate_ms(step) == cost.step_ms(16384, pairs, squares)
    assert _scheduler().step_estimate_ms(step) is None


@pytest.mark.parametrize(("checkpoint_blocks", "chunk"), [(True, 8191), (False, 3072)])
def test_an_unclipped_mtp_prompt_runs_whole_with_internal_checkpoints(
    monkeypatch, checkpoint_blocks, chunk
):
    from vllm_torchtpu import _patch_vllm_mamba_split_scheduler_block_size

    monkeypatch.setattr(
        Scheduler, "_mamba_block_aligned_split", Scheduler._mamba_block_aligned_split
    )
    _patch_vllm_mamba_split_scheduler_block_size()
    # PP4xPCP8, --block-size 384, MTP: what the base split reads.
    scheduler = _scheduler(mamba_split=True, cost=_model())
    scheduler.cache_config = SimpleNamespace(block_size=384)
    scheduler.block_size = 3072
    scheduler.hash_block_size = 3072
    scheduler.use_eagle = True
    scheduler.use_eagle_block_drop = True
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.max_num_scheduled_tokens = 16384
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=16384)
    scheduler.mamba_has_prefill_checkpoint_blocks = checkpoint_blocks
    scheduler.mamba_prefill_checkpoint_alignment = 64 if checkpoint_blocks else None
    scheduler.mamba_partial_cache_hit = False
    scheduler.mamba_shared_prefix_checkpoint = False
    request = _request(0, 8191)
    request.shared_prefix_boundary = 0

    # The cost model passes the whole prompt; the base split decides the rest.
    assert scheduler._mamba_block_aligned_split(request, 8191) == chunk
    assert scheduler._clips == 0
    assert scheduler._step_prefill_tokens == chunk


def test_a_padded_last_prompt_token_is_cut_back_to_the_prompt_end():
    scheduler = _scheduler(cost=_model())
    request = _request(0, 2 * 2176 + 1)
    got = scheduler._mamba_block_aligned_split(
        request, 2, num_new_local_computed_tokens=2 * 2176
    )
    assert got == 1


@pytest.fixture(scope="module")
def model_config(tmp_path_factory):
    return _local_model_config(tmp_path_factory)


def test_the_real_waiting_loop_schedules_a_last_prompt_token_without_padding(
    model_config,
):
    """vLLM's own waiting loop on a real scheduler with a speculative draft:
    a waiting request with one prompt token left after its 48-token prefix
    hit arrives padded to 1 + num_spec_tokens rows. A pipeline runs the
    draft over the prompt only and refuses verify steps, so the chunk ends at
    the prompt and vLLM drops the padding: one token, no speculative rows."""
    scheduler, hasher = _build_real_scheduler(
        model_config,
        scheduler_cls=TpuPipelineChunkScheduler,
        num_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    # The one-token draft vLLM pads by. This is a one-stage scheduler on
    # CPU, not a pipeline producer.
    scheduler.num_spec_tokens = 1
    shared = list(range(500, 548))
    seed = _make_real_request("seed", 48, hasher, shared_prefix=shared)
    scheduler.add_request(seed)
    scheduler.schedule()
    assert seed.num_computed_tokens == 48
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)
    last = _make_real_request("last", 49, hasher, shared_prefix=shared)
    scheduler.add_request(last)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"last": 1}
    assert "last" not in out.scheduled_spec_decode_tokens


def test_waiting_requests_count_their_prompt_past_the_prefix_hit(model_config):
    """vLLM's own prefix cache on a real scheduler: four waiting requests
    share a cached 192-token prefix and have 16 tokens each past it. vLLM
    gives a waiting request its prefix hit only when it admits it, so the
    step limit, set before admission, counts the 64 tokens past the hits, not
    the 832 of the whole prompts: a 4-stage pipeline runs one 16-token step
    per request instead of one step holding all four."""
    scheduler, hasher = _build_real_scheduler(
        model_config,
        scheduler_cls=TpuPipelineChunkScheduler,
        num_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    shared = list(range(500, 692))
    seed = _make_real_request("seed", 192, hasher, shared_prefix=shared)
    scheduler.add_request(seed)
    for _ in range(3):
        scheduler.schedule()
    assert seed.num_computed_tokens == 192
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)
    # Blocks cached in a step hit once the next step starts, and the step
    # limit looks them up before its own step starts: start one first.
    scheduler.schedule()
    # Lone-prompt chunking on 4 stages, cutting chunks in 16-token granules.
    scheduler._lone_prompt = True
    scheduler.install_chunk_limits(16, None)
    scheduler._pp_size = 4
    waiting = [
        _make_real_request(f"w{i}", 208, hasher, seed=i + 1, shared_prefix=shared)
        for i in range(4)
    ]
    for request in waiting:
        scheduler.add_request(request)
    assert scheduler.kv_cache_manager.get_num_cached_tokens(waiting[0]) == 192
    free_blocks = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    assert scheduler._pending_step_limit() == 16
    # The lookups take no block references.
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_blocks
    out = scheduler.schedule()
    assert scheduler._step_limit == 16
    assert out.num_scheduled_tokens == {"w0": 16}


@pytest.mark.parametrize(
    ("lone_prompt", "value", "step_floor", "warns"),
    [
        ("1", "1", True, False),
        ("1", None, False, False),
        ("0", "1", False, True),
        ("0", None, False, False),
    ],
)
def test_the_step_floor_is_read_under_lone_prompt_chunks(
    model_config, monkeypatch, lone_prompt, value, step_floor, warns
):
    """TPU_PP_STEP_FLOOR applies only under lone-prompt chunking; set without
    it, a warning says steps get no floor."""
    if value is None:
        monkeypatch.delenv("TPU_PP_STEP_FLOOR", raising=False)
    else:
        monkeypatch.setenv("TPU_PP_STEP_FLOOR", value)
    monkeypatch.setenv("TPU_PP_LONE_PROMPT_CHUNKS", lone_prompt)
    with captured_records(pp_chunk_scheduler.logger) as records:
        scheduler, _ = _build_real_scheduler(
            model_config, scheduler_cls=TpuPipelineChunkScheduler
        )
    assert scheduler._step_floor is step_floor
    warnings = [
        r
        for r in records
        if r.levelno == logging.WARNING and "TPU_PP_STEP_FLOOR" in r.getMessage()
    ]
    assert len(warnings) == warns
    if warns:
        assert "TPU_PP_LONE_PROMPT_CHUNKS" in warnings[0].getMessage()


@pytest.mark.parametrize(
    ("step_floor", "scheduled"),
    [("0", {"w0": 16}), ("1", {"w0": 16, "w1": 16})],
)
def test_the_step_floor_sizes_the_step_vllm_schedules(
    model_config, monkeypatch, step_floor, scheduled
):
    """vLLM's own scheduler on four stages of 64-token steps in 16-token
    granules: six one-granule prompts are in flight and two wait. Spread
    over the stages, the 32 tokens pending run one prompt per step; with
    TPU_PP_STEP_FLOOR, the 128 tokens pending and in flight over five steps
    round to two granules, and the step takes both prompts."""
    monkeypatch.setenv("TPU_PP_LONE_PROMPT_CHUNKS", "1")
    monkeypatch.setenv("TPU_PP_STEP_FLOOR", step_floor)
    scheduler, hasher = _build_real_scheduler(
        model_config, scheduler_cls=TpuPipelineChunkScheduler, num_blocks=64
    )
    for i in range(6):
        scheduler.add_request(_make_real_request(f"f{i}", 16, hasher, seed=i + 1))
    # Until the limits arrive, the token budget alone cuts the steps.
    assert len(scheduler.schedule().num_scheduled_tokens) == 4
    assert len(scheduler.schedule().num_scheduled_tokens) == 2
    linear = {16: 65.9, 32: 107.0, 48: 151.0, 64: 200.5}
    model = StepCostModel(list(linear), linear, 0.0, linear[64] * 1.1, 16)
    scheduler.install_cost_model(model)
    scheduler._pp_size = 4
    for i in range(2):
        scheduler.add_request(_make_real_request(f"w{i}", 16, hasher, seed=i + 7))
    assert scheduler.schedule().num_scheduled_tokens == scheduled


def test_prompt_tokens_in_flight_follow_vllms_step_accounting(model_config):
    """vLLM's own scheduler counts a step's tokens in flight when it
    schedules the step and drops them when the step's output returns. The
    step floor counts a request's prompt tokens in flight once its whole
    prompt is scheduled, never its decode tokens, and none of an aborted,
    finished or preempted request; a request preempted and resumed counts its
    new steps only."""
    scheduler, hasher = _build_real_scheduler(
        model_config,
        scheduler_cls=TpuPipelineChunkScheduler,
        num_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    in_flight = scheduler._inflight_prefill_tokens
    scheduler.add_request(_make_real_request("a", 48, hasher, seed=1))
    scheduler.add_request(_make_real_request("b", 80, hasher, seed=2))
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"a": 48, "b": 16}
    # b has prompt left to schedule, which counts as pending work instead.
    assert in_flight() == 48
    second = scheduler.schedule()
    assert second.num_scheduled_tokens == {"b": 64}
    assert in_flight() == 48 + 80
    scheduler.update_from_output(
        first, ModelRunnerOutput(req_ids=["a", "b"], sampled_token_ids=[[7], []])
    )
    assert in_flight() == 64
    assert scheduler.schedule().num_scheduled_tokens == {"a": 1}
    assert in_flight() == 64
    scheduler.finish_requests("b", RequestStatus.FINISHED_ABORTED)
    assert in_flight() == 0

    # A one-token request finishes when its prompt's output returns.
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [900_000 + i for i in range(32)]
    scheduler.add_request(Request("c", prompt, params, None, block_hasher=hasher))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"c": 32}
    assert in_flight() == 32
    scheduler.update_from_output(
        step, ModelRunnerOutput(req_ids=["c"], sampled_token_ids=[[7]])
    )
    assert in_flight() == 0

    # A request preempted while its prompt is in flight, then resumed at once.
    scheduler.add_request(_make_real_request("p", 48, hasher, seed=3))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"p": 48}
    assert in_flight() == 48
    preempted = scheduler.requests["p"]
    scheduler.running.remove(preempted)
    scheduler._preempt_request(preempted, 0.0, drop_stale_output=True)
    assert in_flight() == 0
    resumed = scheduler.schedule().num_scheduled_tokens["p"]
    assert preempted.num_in_flight_tokens == 48 + resumed
    assert in_flight() == resumed
    scheduler.update_from_output(
        step, ModelRunnerOutput(req_ids=["p"], sampled_token_ids=[[7]])
    )
    assert in_flight() == resumed
