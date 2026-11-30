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
import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu.core import pp_chunk_scheduler
from vllm_torchtpu.core.pp_chunk_scheduler import (
    SCHEDULER_CLS,
    TpuPipelineChunkScheduler,
    patch_engine_core_for_pp_chunks,
    profile_and_install_cost_model,
    uses_dynamic_chunks,
)
from vllm_torchtpu.core.pp_chunks import StepCostModel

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
) -> TpuPipelineChunkScheduler:
    scheduler = TpuPipelineChunkScheduler.__new__(TpuPipelineChunkScheduler)
    scheduler._cost = cost
    scheduler._step_limit = step_limit
    scheduler._pp_size = 8
    scheduler.waiting = list(waiting)
    scheduler.kv_holding_waiting = list(kv_holding_waiting)
    scheduler.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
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
    scheduler._step_rows = 0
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


def test_no_step_takes_more_padded_rows_than_the_row_limit():
    import dataclasses
    import random

    rng = random.Random(0)
    for trial in range(200):
        page, limit = 512, rng.choice((4096, 8192, 16384))
        cost = dataclasses.replace(_model(attn=1e-12, slack=10.0), rows=(page, limit))
        scheduler = _scheduler(cost=cost)
        for i in range(rng.randint(1, 6)):
            if rng.random() < 0.3:
                scheduler._mamba_block_aligned_split(_decode(f"d{trial}-{i}"), 1)
            else:
                prompt = rng.randint(1, 40000)
                computed = rng.randint(0, prompt - 1)
                request = _request(computed, prompt, f"p{trial}-{i}")
                scheduler._mamba_block_aligned_split(
                    request, min(prompt - computed, limit)
                )
            assert scheduler._step_rows <= limit


def test_every_step_runs_in_one_stage_window_of_arena_groups():
    import dataclasses
    import random

    from vllm_torchtpu.megakernel.kimi_k3.prefill import (
        Piece,
        arena_groups,
        group_descriptor,
        pack_windows,
    )

    windows = (512, 1024, 2048, 4096, 8192)
    page, capacity, slots = 256, 1 << 20, 8
    rng = random.Random(1)
    split = 0
    for trial in range(300):
        cost = dataclasses.replace(
            _model(attn=1e-12, slack=10.0), rows=(page, windows[-1])
        )
        scheduler = _scheduler(cost=cost)
        pieces = []
        for i in range(rng.randint(1, slots)):
            computed = rng.randint(100_000, 700_000)
            prompt = computed + rng.randint(1, 4096)
            want = min(prompt - computed, rng.choice((256, 1024, 4096)))
            request = _request(computed, prompt, f"p{trial}-{i}")
            got = scheduler._mamba_block_aligned_split(request, want)
            if got:
                pieces.append(Piece(len(pieces), computed, computed + got, None, page))
        if not pieces:
            continue
        packed = pack_windows(pieces, windows, slots, len(pieces) * capacity)
        assert len(packed) == 1
        window, members = packed[0]
        groups = arena_groups([piece.start for piece, _ in members], capacity, page)
        assert sorted(i for group in groups for i in group) == list(range(len(members)))
        split += len(groups) > 1
        lengths = [0] * slots
        for group in groups:
            desc = group_descriptor(window, slots, members, group)
            assert desc[4 * slots - 1] + desc[5 * slots - 1] <= capacity
            for s in range(slots):
                lengths[s] += desc[slots + s]
        assert lengths[: len(members)] == [piece.length for piece, _ in members]
    assert split > 0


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


def test_profile_and_install_merges_every_stage(monkeypatch):
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_CHUNK_SLACK", 0.1)
    executor = _Executor([_report(10.0), _report(20.0)])
    scheduler = _scheduler()
    profile_and_install_cost_model(scheduler, executor)
    assert executor.calls == ["profile_pipeline_chunks"]
    assert scheduler._cost.linear_ms[16384] == pytest.approx(20.0 + 163.84)
    assert scheduler._cost.target_ms == pytest.approx(1.1 * (20.0 + 163.84))
    assert scheduler._cost.granularity == 4096
    # The smallest stage capacity is kept.
    assert scheduler._cost.schedule == (13980, 256, 256)


def test_profile_and_install_passes_the_reported_top_k(monkeypatch):
    monkeypatch.setattr(pp_chunk_scheduler.envs, "TPU_PP_CHUNK_SLACK", 0.1)
    reports = [dict(_report(10.0), topk=2048), dict(_report(20.0), topk=None)]
    scheduler = _scheduler()
    profile_and_install_cost_model(scheduler, _Executor(reports))
    assert scheduler._cost.topk == 2048
    scheduler = _scheduler()
    profile_and_install_cost_model(scheduler, _Executor([_report(10.0)]))
    assert scheduler._cost.topk is None


def test_profile_and_install_skips_other_schedulers(monkeypatch):
    executor = _Executor([])
    profile_and_install_cost_model(object(), executor)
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


def test_the_step_estimate_and_accounting_cap_context_at_the_top_k():
    cost = dataclasses.replace(_model(), topk=2048)
    scheduler = _scheduler(cost=cost)
    scheduler.requests = {"a": _request(12288, 32768, "a")}
    step = SimpleNamespace(
        num_scheduled_tokens={"a": 4096}, total_num_scheduled_tokens=4096
    )
    assert scheduler.step_estimate_ms(step) == cost.step_ms(4096, 4096 * 2048, 0)
    scheduler._step_tokens = 0
    scheduler._step_pairs = scheduler._step_squares = 0.0
    scheduler._account(4096, 100000)
    assert (scheduler._step_pairs, scheduler._step_squares) == (4096 * 2048, 0.0)


def test_a_step_holds_at_most_its_cap_while_more_requests_run():
    scheduler = _scheduler()
    scheduler._member_cap = 8
    scheduler._step_members = set()
    scheduler.max_num_active_reqs = 16
    requests = [_request(0, 4096, f"r{i}") for i in range(9)]
    for request in requests[:8]:
        assert scheduler.max_num_active_reqs == 16
        assert scheduler._mamba_block_aligned_split(request, 256) == 256
    assert scheduler.max_num_active_reqs == 0
    assert scheduler._mamba_block_aligned_split(requests[8], 256) == 0
    assert scheduler._mamba_block_aligned_split(requests[0], 256) == 256


def test_the_step_log_names_each_member_and_the_step_returning(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    scheduler = _scheduler()
    scheduler._step_log = True
    scheduler._log_ids = {}
    scheduler.requests = {"req-000a": _request(4096, 12288, "req-000a")}
    step = SimpleNamespace(
        num_scheduled_tokens={"req-000a": 4096}, total_num_scheduled_tokens=4096
    )
    monkeypatch.setattr(Scheduler, "schedule", lambda self, throttle=False: step)
    monkeypatch.setattr(Scheduler, "update_from_output", lambda self, so, mo: "out")
    lines = []
    monkeypatch.setattr(
        "vllm_torchtpu.core.pp_chunk_scheduler.logger.info",
        lambda fmt, *args: lines.append(fmt % args),
    )
    assert scheduler.schedule() is step
    assert scheduler.update_from_output(step, None) == "out"
    assert lines[0].startswith("PP step 1 ")
    assert " n=4096 est=- run=0 wait=0 kvw=0 " in lines[0]
    assert lines[0].endswith("m=4096@0/12288:req-000a")
    assert lines[1].startswith("PP done 1 ")


def _arriving(computed: int, prompt: int, req_id: str, arrival: float):
    request = _request(computed, prompt, req_id)
    request.arrival_time = arrival
    request.block_hashes = (req_id,)
    return request


def _scheduled_order(running, waiting, hits, order_remaining=True):
    """The running and waiting queues as the base scheduler sees them, at
    t = 100 s, with ``hits`` the prefix-cache hit of each waiting request."""
    scheduler = _scheduler(running=running, waiting=waiting)
    scheduler._order_remaining = order_remaining
    scheduler._hits = {}

    def lookup(hashes, _num_tokens):
        return (), hits[hashes[0]], 0

    scheduler.kv_cache_manager = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda request: True,
        coordinator=SimpleNamespace(find_longest_cache_hit=lookup),
    )
    with (
        patch.object(pp_chunk_scheduler.time, "time", return_value=100.0),
        patch.object(Scheduler, "schedule", return_value=_EMPTY_STEP),
    ):
        scheduler.schedule()
    return (
        [r.request_id for r in scheduler.running],
        [r.request_id for r in scheduler.waiting],
    )


def _queues():
    running = [
        _arriving(8192, 50000, "run_long", 90.0),
        _arriving(4096, 6000, "run_short", 91.0),
    ]
    waiting = [_arriving(0, 9000, "cold", 92.0), _arriving(0, 60000, "cached", 93.0)]
    return running, waiting, {"cold": 0, "cached": 58000}


def test_remaining_order_runs_the_shortest_remaining_prefill_first():
    order = _scheduled_order(*_queues())
    assert order == (["run_short", "run_long"], ["cached", "cold"])


def test_the_arrival_order_leaves_the_queues_alone():
    order = _scheduled_order(*_queues(), order_remaining=False)
    assert order == (["run_long", "run_short"], ["cold", "cached"])


def test_remaining_order_sends_a_request_past_the_age_first():
    waiting = [
        _arriving(0, 100000, "long", 95.0),
        _arriving(0, 9000, "short", 98.0),
        _arriving(0, 200000, "old", 70.0),
    ]
    order = _scheduled_order([], waiting, {"long": 0, "short": 0, "old": 0})
    assert order == ([], ["old", "short", "long"])
