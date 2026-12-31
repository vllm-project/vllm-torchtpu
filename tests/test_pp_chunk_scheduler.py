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
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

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
from vllm_torchtpu.core.pp_chunks import StepCostModel, chunk_pairs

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
    spread_max_prefix=0,
) -> TpuPipelineChunkScheduler:
    """A scheduler as the engine hook leaves it: with ``cost``, after
    ``install_cost_model``; with only ``granularity``, after
    ``install_chunk_limits``."""
    scheduler = TpuPipelineChunkScheduler.__new__(TpuPipelineChunkScheduler)
    scheduler._lone_prompt = lone_prompt
    scheduler._equal_cost = equal_cost
    scheduler._spread_max_prefix = spread_max_prefix
    scheduler.cache_aware_window = 0
    scheduler.cache_aware_threshold = 0.5
    scheduler._init_warm_first(0.0)
    scheduler._cost = cost
    scheduler._granularity = cost.granularity if cost is not None else granularity
    scheduler._schedule = cost.schedule if cost is not None else schedule
    scheduler._step_limit = step_limit
    scheduler._pp_size = 8
    scheduler.waiting = list(waiting)
    scheduler.kv_holding_waiting = list(kv_holding_waiting)
    scheduler.scheduler_config = SimpleNamespace(max_num_batched_tokens=16384)
    scheduler.vllm_config = SimpleNamespace(
        scheduler_config=scheduler.scheduler_config,
        parallel_config=SimpleNamespace(pipeline_parallel_size=8),
    )
    scheduler._mamba_split = mamba_split
    scheduler.need_mamba_block_aligned_split = True
    scheduler.running = list(running)
    scheduler._step_tokens = 0
    scheduler._step_pairs = 0.0
    scheduler._step_squares = 0.0
    scheduler._step_prefill_tokens = 0
    scheduler._step_schedule = 0
    scheduler._seeded = set()
    scheduler._clips = 0
    scheduler._waits = 0
    return scheduler


def _request(computed: int, prompt: int, req_id="r", num_tokens=None):
    return SimpleNamespace(
        num_computed_tokens=computed,
        num_prompt_tokens=prompt,
        num_tokens=prompt if num_tokens is None else num_tokens,
        request_id=req_id,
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


def test_uses_dynamic_chunks_follows_the_installed_scheduler_class(monkeypatch):
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_LONE_PROMPT_CHUNKS", True)
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_EQUAL_COST_CHUNKS", True)
    assert uses_dynamic_chunks(_config())
    assert not uses_dynamic_chunks(_config(pp=1))
    assert not uses_dynamic_chunks(_config(cls=None))
    assert not uses_dynamic_chunks(_config(cls="other.Scheduler"))
    assert not uses_dynamic_chunks(None)
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_LONE_PROMPT_CHUNKS", False)
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_EQUAL_COST_CHUNKS", False)
    assert not uses_dynamic_chunks(_config())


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


def test_install_chunk_limits_skips_warm_first_only_scheduler():
    executor = _Executor([])
    scheduler = _scheduler(lone_prompt=False, equal_cost=False)
    install_chunk_limits_from_workers(scheduler, executor)
    assert executor.calls == []
    assert scheduler._granularity is None
    assert scheduler._cost is None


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


# Long-context sparse-attention serving shape: an 8,192-token step, a
# 3,200-token granule, buckets at 3,200 and 6,400, and a startup cost fit
# with prefix-free 3,200 -> 34.5 ms, 6,400 -> 72.9 ms, 8,192 -> 73.0 ms,
# attention 2.38e-9 ms per token pair.
_LONG_CONTEXT_BUCKETS = [3200, 6400, 8192]


def _long_context_model():
    linear = {3200: 34.5, 6400: 72.9, 8192: 73.0}
    attn = 2.38e-9
    full = linear[8192] + attn * 8192**2 / 2
    return StepCostModel(_LONG_CONTEXT_BUCKETS, linear, attn, full * 1.1, 3200)


def _long_context_limit(
    monkeypatch,
    running=(),
    waiting=(),
    kv_holding_waiting=(),
    max_prefix=None,
):
    if max_prefix is None:
        monkeypatch.delenv("TPU_PP_SPREAD_MAX_PREFIX", raising=False)
    else:
        monkeypatch.setenv("TPU_PP_SPREAD_MAX_PREFIX", str(max_prefix))
    scheduler = _scheduler(
        cost=_long_context_model(),
        running=running,
        waiting=waiting,
        kv_holding_waiting=kv_holding_waiting,
        spread_max_prefix=pp_chunk_scheduler.envs.TPU_PP_SPREAD_MAX_PREFIX,
    )
    with patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP):
        scheduler.schedule()
    return scheduler


def test_spread_without_max_prefix_splits_long_context_chunks_in_halves(monkeypatch):
    # Without TPU_PP_SPREAD_MAX_PREFIX, one 6,400-token turn behind a
    # 102,400-token cached prefix is held to 3,200-token steps.
    lone = [_request(102400, 108800)]
    assert _long_context_limit(monkeypatch, running=lone)._step_limit == 3200
    # Four such requests at once: still 3,200 (8 steps instead of 4).
    four = [_request(102400, 108800, f"r{i}") for i in range(4)]
    assert _long_context_limit(monkeypatch, running=four)._step_limit == 3200


@pytest.mark.parametrize("queue_name", ["running", "waiting", "kv_holding_waiting"])
def test_spread_max_prefix_keeps_long_context_chunks_whole(monkeypatch, queue_name):
    lone = [_request(102400, 108800)]
    scheduler = _long_context_limit(monkeypatch, **{queue_name: lone}, max_prefix=32768)
    assert scheduler._step_limit is None
    # The time budget alone then takes the whole 6,400-token turn in one step.
    assert scheduler._mamba_block_aligned_split(lone[0], 6400) == 6400
    four = [_request(102400, 108800, f"r{i}") for i in range(4)]
    assert (
        _long_context_limit(
            monkeypatch, **{queue_name: four}, max_prefix=32768
        )._step_limit
        is None
    )


@pytest.mark.parametrize("queue_name", ["running", "waiting", "kv_holding_waiting"])
def test_spread_max_prefix_still_spreads_short_context_requests(
    monkeypatch, queue_name
):
    # A fresh 12,800-token prompt still spreads over the stages.
    fresh = [_request(0, 12800)]
    assert (
        _long_context_limit(
            monkeypatch, **{queue_name: fresh}, max_prefix=32768
        )._step_limit
        == 3200
    )
    # The threshold is inclusive: a request at exactly max_prefix disables spread.
    edge = [_request(32768, 39168)]
    assert (
        _long_context_limit(
            monkeypatch, **{queue_name: edge}, max_prefix=32768
        )._step_limit
        is None
    )
    assert (
        _long_context_limit(
            monkeypatch, **{queue_name: edge}, max_prefix=32769
        )._step_limit
        == 3200
    )


def test_spread_max_prefix_mixed_long_and_short_workloads(monkeypatch):
    # Saturated long-context prefills alongside a small waiting prompt must not
    # collapse the step limit to the minimum granule (3200).
    long_running = [_request(102400, 108800, f"long-{i}") for i in range(10)]
    short_waiting = [_request(0, 100, "short-wait")]
    assert (
        _long_context_limit(
            monkeypatch,
            running=long_running,
            waiting=short_waiting,
            max_prefix=0,
        )._step_limit
        == 8192
    )
    assert (
        _long_context_limit(
            monkeypatch,
            running=long_running,
            waiting=short_waiting,
            max_prefix=32768,
        )._step_limit
        is None
    )
    # A decode-only long-context request (0 pending prefill tokens) does not
    # prevent a fresh short prompt from spreading.
    long_decode = [_request(102400, 102400, "decode")]
    fresh = [_request(0, 12800, "short")]
    assert (
        _long_context_limit(
            monkeypatch,
            running=long_decode + fresh,
            max_prefix=32768,
        )._step_limit
        == 3200
    )


def test_spread_max_prefix_init_wires_env(monkeypatch):
    monkeypatch.setenv("TPU_PP_SPREAD_MAX_PREFIX", "32768")

    def fake_init(self, *args, **kwargs):
        self.need_mamba_block_aligned_split = False

    with patch.object(Scheduler, "__init__", fake_init):
        sched = TpuPipelineChunkScheduler()
    assert sched._spread_max_prefix == 32768


def test_spread_max_prefix_rejects_negative_value(monkeypatch):
    monkeypatch.setenv("TPU_PP_SPREAD_MAX_PREFIX", "-1")
    with pytest.raises(ValueError, match="TPU_PP_SPREAD_MAX_PREFIX"):
        _ = pp_chunk_scheduler.envs.TPU_PP_SPREAD_MAX_PREFIX
