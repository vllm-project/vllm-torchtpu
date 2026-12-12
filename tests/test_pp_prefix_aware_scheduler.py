# SPDX-License-Identifier: Apache-2.0
"""PrefixAwareScheduler with time-budget chunks under a pipeline.

The scheduler runs against a real vLLM KV cache manager in the pipelined
engine loop of tests/test_prefix_aware_scheduler.py: eight stages, twelve
steps in flight, no async scheduling, the comparator's prefix-aware flags.
"""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from tests.test_prefix_aware_scheduler import (
    BLOCK,
    BUDGET,
    PP_MAX_TOKENS,
    PP_STAGES,
    make_scheduler,
    pp_arrivals,
    pp_scheduler,
    prompt,
    run_pipeline,
)
from vllm_torchtpu.core import pipeline_prefix_aware_scheduler as prefix_aware_pp
from vllm_torchtpu.core.pipeline_prefix_aware_scheduler import (
    PREFIX_AWARE_CLS,
    SCHEDULER_CLS,
    PipelinePrefixAwareScheduler,
)
from vllm_torchtpu.core.pp_chunk_scheduler import (
    SCHEDULER_CLS as CHUNK_SCHEDULER_CLS,
)
from vllm_torchtpu.core.pp_chunk_scheduler import (
    TpuPipelineChunkScheduler,
    profile_and_install_cost_model,
    uses_dynamic_chunks,
)
from vllm_torchtpu.core.pp_chunks import StepCostModel, schedule_pairs
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.core.short_prompts_first import ShortPromptsFirstScheduler
from vllm_torchtpu.platforms import tpu_platform

# A cost model at the harness's scale: steps of up to BUDGET tokens in
# granules of a block, attention that makes a full chunk deep in a prompt
# overrun the step's time, and a kernel schedule of SCHEDULE_PAIRS (query
# block, KV block) pairs of one block each, which a full chunk deep in the
# longest prompts also overruns.
BUCKETS = [64, 128, BUDGET]
SCHEDULE_PAIRS = 100


def cost_model() -> StepCostModel:
    linear = {b: 1.0 + 0.01 * b for b in BUCKETS}
    attn = 1e-4
    full = linear[BUDGET] + attn * BUDGET**2 / 2
    return StepCostModel(
        BUCKETS,
        linear,
        attn,
        full * 1.1,
        BLOCK,
        (SCHEDULE_PAIRS, BLOCK, BLOCK),
    )


def merged_scheduler(monkeypatch):
    scheduler = pp_scheduler(monkeypatch, scheduler_cls=PipelinePrefixAwareScheduler)
    scheduler.install_cost_model(cost_model())
    return scheduler


def record_prefill_pairs(scheduler, tile: int = BLOCK) -> list[int]:
    """Have every schedule() append the attention pairs its prefill chunks
    need with ``tile``-token query and KV tiles, counted as the runner counts
    them. For a chunk scheduler, also check that its accounting holds the
    step that runs: the same tokens and, with a kernel schedule, the same
    pairs."""
    pairs: list[int] = []
    schedule = scheduler.schedule

    def recording_schedule(*args, **kwargs):
        out = schedule(*args, **kwargs)
        q_lens, kv_lens = [], []
        for request_id, tokens in out.num_scheduled_tokens.items():
            request = scheduler.requests[request_id]
            # schedule() already counted the step's tokens as computed.
            if request.num_computed_tokens - tokens < request.num_prompt_tokens:
                q_lens.append(tokens)
                kv_lens.append(request.num_computed_tokens)
        pairs.append(schedule_pairs(q_lens, kv_lens, tile, tile))
        if isinstance(scheduler, TpuPipelineChunkScheduler):
            assert scheduler._step_tokens == out.total_num_scheduled_tokens, (
                f"the chunk accounting holds {scheduler._step_tokens} tokens, "
                f"the step {out.total_num_scheduled_tokens}"
            )
            cost = scheduler._cost
            if cost is not None and cost.schedule is not None:
                _, bq, bkv = cost.schedule
                assert scheduler._step_schedule == schedule_pairs(
                    q_lens, kv_lens, bq, bkv
                ), "the chunk accounting holds other attention pairs than the step"
        return out

    scheduler.schedule = recording_schedule
    return pairs


def test_the_merged_class_puts_admission_before_chunk_sizing():
    assert PipelinePrefixAwareScheduler.__mro__[:6] == (
        PipelinePrefixAwareScheduler,
        PrefixAwareScheduler,
        ShortPromptsFirstScheduler,
        AsyncScheduler,
        TpuPipelineChunkScheduler,
        Scheduler,
    )


# --- A pipelined engine loop -------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_a_pipeline_keeps_every_step_within_the_attention_schedule(monkeypatch, seed):
    scheduler = merged_scheduler(monkeypatch)
    pairs = record_prefill_pairs(scheduler)
    run, decodes = run_pipeline(scheduler, pp_arrivals(seed))
    assert decodes > 0
    assert run.reads_checked > 0
    assert len(run.first_token_step) == sum(len(v) for v in pp_arrivals(seed).values())
    assert max(pairs) <= SCHEDULE_PAIRS
    # The cost model did shape the steps.
    assert scheduler._clips > 0


def test_prefix_aware_scheduler_alone_overruns_the_attention_schedule(monkeypatch):
    """The check above is not vacuous: without the chunk scheduler a full
    chunk deep in a long prompt needs more pairs than the kernel holds."""
    scheduler = pp_scheduler(monkeypatch)
    pairs = record_prefill_pairs(scheduler)
    run_pipeline(scheduler, pp_arrivals(0))
    assert max(pairs) > SCHEDULE_PAIRS


def test_without_the_correction_the_accounting_keeps_cut_chunks(monkeypatch):
    """The accounting check is not vacuous: short prompts first cuts running
    long prefills after the chunk scheduler has accounted them, and without
    the correction the step's totals keep the uncut chunk."""
    monkeypatch.setattr(
        PipelinePrefixAwareScheduler,
        "_reserve_prefill_lookahead",
        ShortPromptsFirstScheduler._reserve_prefill_lookahead,
    )
    scheduler = merged_scheduler(monkeypatch)
    record_prefill_pairs(scheduler)
    with pytest.raises(AssertionError, match="chunk accounting"):
        for seed in range(12):
            run_pipeline(scheduler, pp_arrivals(seed))
            scheduler = merged_scheduler(monkeypatch)
            record_prefill_pairs(scheduler)


def test_following_shared_prefixes_is_off_under_a_pipeline(monkeypatch):
    scheduler = pp_scheduler(
        monkeypatch, True, scheduler_cls=PipelinePrefixAwareScheduler
    )
    assert scheduler.follow_shared_prefix is False


# --- The step-fill estimate ----------------------------------------------------
#
# With one long prefill running and TPU_PREFIX_AWARE_STEP_FILL=1,
# PrefixAwareScheduler estimates the step before schedule() runs by walking
# the running requests through the split hook. In the merged class that hook
# is the chunk scheduler's, which adds every chunk it sizes to the step's
# accounting.

_ACCOUNTING = (
    "_step_tokens",
    "_step_pairs",
    "_step_squares",
    "_step_prefill_tokens",
    "_step_schedule",
    "_clips",
    "_waits",
)


def _accounting(scheduler) -> tuple:
    return tuple(getattr(scheduler, name) for name in _ACCOUNTING) + (
        frozenset(scheduler._seeded),
    )


def spy_step_fill(monkeypatch) -> list[dict]:
    """Record, for every step-fill estimate, the chunk accounting before and
    after it, how often it called the split hook and how often the chunk
    scheduler's sizing ran inside it."""
    calls: list[dict] = []
    current: list[dict] = []
    chunk_split = TpuPipelineChunkScheduler._mamba_block_aligned_split
    merged_split = PipelinePrefixAwareScheduler._mamba_block_aligned_split
    step_fill = PipelinePrefixAwareScheduler._step_fill_slots

    def counting_chunk_split(self, *args, **kwargs):
        if current:
            current[-1]["chunk_sizing"] += 1
        return chunk_split(self, *args, **kwargs)

    def counting_merged_split(self, *args, **kwargs):
        if current:
            current[-1]["split_calls"] += 1
        return merged_split(self, *args, **kwargs)

    def spying_step_fill(self, running_long, defer_prefills):
        call = {"before": _accounting(self), "split_calls": 0, "chunk_sizing": 0}
        current.append(call)
        try:
            result = step_fill(self, running_long, defer_prefills)
        finally:
            current.pop()
        call["after"] = _accounting(self)
        call["result"] = result
        calls.append(call)
        return result

    monkeypatch.setattr(
        TpuPipelineChunkScheduler, "_mamba_block_aligned_split", counting_chunk_split
    )
    monkeypatch.setattr(
        PipelinePrefixAwareScheduler,
        "_mamba_block_aligned_split",
        counting_merged_split,
    )
    monkeypatch.setattr(
        PipelinePrefixAwareScheduler, "_step_fill_slots", spying_step_fill
    )
    return calls


@pytest.mark.parametrize("seed", range(3))
def test_the_step_fill_estimate_sizes_chunks_by_tokens(monkeypatch, seed):
    calls = spy_step_fill(monkeypatch)
    run_pipeline(merged_scheduler(monkeypatch), pp_arrivals(seed))
    # The estimate did walk running requests through the split hook ...
    assert any(c["split_calls"] > 0 for c in calls)
    for call in calls:
        # ... without the chunk scheduler's sizing or accounting.
        assert call["chunk_sizing"] == 0
        assert call["after"] == call["before"]


def test_without_the_guard_the_estimate_sizes_against_the_last_steps_totals(
    monkeypatch,
):
    """Why the guard is there: the estimate runs before schedule() resets the
    chunk accounting, so without the guard the chunk scheduler sizes the
    estimate's chunks against the totals the last step left."""
    monkeypatch.setattr(
        PipelinePrefixAwareScheduler,
        "_step_fill_slots",
        PrefixAwareScheduler._step_fill_slots,
    )
    calls = spy_step_fill(monkeypatch)
    run_pipeline(merged_scheduler(monkeypatch), pp_arrivals(0))
    # _step_tokens is the first accounting field.
    assert any(c["chunk_sizing"] > 0 and c["before"][0] > 0 for c in calls)


def test_the_step_fill_estimate_matches_prefix_aware_scheduler_alone(monkeypatch):
    """The merged class estimates each step as PrefixAwareScheduler does
    without a split hook (no mamba cache): same extra slots, same budget."""
    calls = spy_step_fill(monkeypatch)
    scheduler = merged_scheduler(monkeypatch)
    step_fill = PipelinePrefixAwareScheduler._step_fill_slots
    compared: list[int] = []

    def comparing_step_fill(self, running_long, defer_prefills):
        result = step_fill(self, running_long, defer_prefills)
        self.need_mamba_block_aligned_split = False
        try:
            alone = PrefixAwareScheduler._step_fill_slots(
                self, running_long, defer_prefills
            )
        finally:
            self.need_mamba_block_aligned_split = True
        assert result == alone
        compared.append(1)
        return result

    monkeypatch.setattr(
        PipelinePrefixAwareScheduler, "_step_fill_slots", comparing_step_fill
    )
    run_pipeline(scheduler, pp_arrivals(1))
    assert compared
    assert any(c["split_calls"] > 0 for c in calls)


# --- Near the served limits --------------------------------------------------
#
# An eight-stage prefill server's settings: steps of 4096 tokens, chunks of at
# most 2048, 16 sequences, prompts past 100k tokens, and the step cost model
# its chunk scheduler fitted (512-token granules). That server's attention
# reports no kernel schedule; the capped case adds one with 256-token tiles
# whose capacity a 1024-token chunk past about 128k tokens of context
# overruns. The KV block stays the harness's 16 tokens.

SERVED_STEP = 4096
SERVED_LINEAR_MS = {
    512: 34.5,
    1024: 48.9,
    1536: 66.7,
    2048: 86.4,
    2560: 139.2,
    3072: 152.3,
    3584: 179.3,
    4096: 206.5,
}
SERVED_SCHEDULE = (2000, 256, 256)


def served_cost_model(schedule) -> StepCostModel:
    return StepCostModel(
        sorted(SERVED_LINEAR_MS), SERVED_LINEAR_MS, 2.144e-6, 247.0, 512, schedule
    )


def served_scheduler(monkeypatch, schedule, scheduler_cls=PipelinePrefixAwareScheduler):
    for name, value in {
        "TPU_PREFIX_AWARE_SHORT_PROMPTS": "first",
        "TPU_PREFIX_AWARE_SHORT_TOKENS": "2048",
        "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX": "1",
        "TPU_PREFIX_AWARE_MAX_LONG_RUNNING": "1",
        "TPU_PREFIX_AWARE_LONG_TOKENS": "8192",
        "TPU_PREFIX_AWARE_STEP_FILL": "1",
        # The harness model's own limit is 2048 tokens.
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    }.items():
        monkeypatch.setenv(name, value)
    scheduler = make_scheduler(
        False,
        num_blocks=24000,
        max_model_len=262144,
        budget=SERVED_STEP,
        max_num_seqs=16,
        async_scheduling=False,
        pipeline_parallel_size=PP_STAGES,
        scheduler_cls=scheduler_cls,
        chunk=2048,
    )
    if scheduler_cls is PipelinePrefixAwareScheduler:
        scheduler.install_cost_model(served_cost_model(schedule))
    return scheduler


def served_arrivals():
    """Two long prompts past 100k tokens, a sibling sharing most of the
    first, two mid-sized prompts and short prompts arriving while the long
    ones run. Each ends at least PP_MAX_TOKENS positions before a block
    boundary."""
    rng = random.Random(7)

    def length(tokens: int) -> int:
        return tokens - tokens % BLOCK + rng.randrange(BLOCK - PP_MAX_TOKENS)

    root = prompt(70, 140000 - 140000 % BLOCK)
    arrivals = {
        0: [("long-a", root + prompt(71, length(3000)))],
        2: [("long-b", prompt(72, length(110000)))],
        4: [
            (
                "long-a-sibling",
                root[: 136000 - 136000 % BLOCK] + prompt(73, length(2000)),
            )
        ],
        6: [("mid-a", prompt(74, length(12000))), ("mid-b", prompt(75, length(6000)))],
    }
    for n in range(8):
        arrivals.setdefault(8 + 15 * n, []).append(
            (f"short-{n}", prompt(80 + n, length(rng.randrange(200, 2000))))
        )
    return arrivals


@pytest.mark.parametrize("schedule", [None, SERVED_SCHEDULE])
def test_served_limits_keep_long_context_steps_within_the_attention_schedule(
    monkeypatch, schedule
):
    calls = spy_step_fill(monkeypatch)
    scheduler = served_scheduler(monkeypatch, schedule)
    pairs = record_prefill_pairs(scheduler, tile=256)
    arrivals = served_arrivals()
    run, decodes = run_pipeline(scheduler, arrivals)
    assert decodes > 0
    assert len(run.first_token_step) == sum(len(v) for v in arrivals.values())
    assert scheduler._clips > 0
    # The step-fill estimate ran with long prefills running and left the
    # chunk accounting alone.
    assert any(c["split_calls"] > 0 for c in calls)
    assert all(c["chunk_sizing"] == 0 and c["after"] == c["before"] for c in calls)
    if schedule is None:
        # Without a kernel schedule the time budget alone overruns the one
        # the capped case sets, so that case's cap does bind.
        assert max(pairs) > SERVED_SCHEDULE[0]
    else:
        assert max(pairs) <= SERVED_SCHEDULE[0]


# --- Wiring --------------------------------------------------------------------


def _config(pp=8, cls=SCHEDULER_CLS):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp, data_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(
            scheduler_cls=cls, enable_chunked_prefill=True
        ),
    )


def test_the_merged_class_uses_dynamic_chunks_by_name_or_class():
    assert uses_dynamic_chunks(_config())
    assert uses_dynamic_chunks(_config(cls=PipelinePrefixAwareScheduler))
    assert not uses_dynamic_chunks(_config(pp=1))
    assert not uses_dynamic_chunks(_config(cls=PREFIX_AWARE_CLS))
    assert not uses_dynamic_chunks(_config(cls=PrefixAwareScheduler))


def test_the_engine_hook_installs_the_cost_model_in_the_merged_class():
    scheduler = PipelinePrefixAwareScheduler.__new__(PipelinePrefixAwareScheduler)
    installed = []
    scheduler.install_cost_model = installed.append
    executor = SimpleNamespace(
        collective_rpc=lambda name: [
            {
                "granularity": BLOCK,
                "samples": [(b, 0, 0.0, 1.0 + 0.01 * b) for b in BUCKETS],
            }
        ]
    )
    with patch.object(StepCostModel, "fit", return_value="model"):
        profile_and_install_cost_model(scheduler, executor)
    assert installed == ["model"]


def _platform_env(monkeypatch, dynamic=True):
    monkeypatch.setattr(tpu_platform.envs, "TPU_PP_DYNAMIC_CHUNKS", dynamic)
    monkeypatch.setattr(tpu_platform.envs, "DP_SCHED_ENABLED", False)
    monkeypatch.setattr(tpu_platform.envs, "TPU_PP_CHUNK_SLACK", 0.1)


def _configure(config):
    with patch(
        "vllm_torchtpu.core.pp_chunk_scheduler.patch_engine_core_for_pp_chunks"
    ) as hook:
        tpu_platform._configure_pipeline_chunks(config)
    return hook


@pytest.mark.parametrize(
    "configured,runs",
    [
        (PREFIX_AWARE_CLS, SCHEDULER_CLS),
        (PrefixAwareScheduler, SCHEDULER_CLS),
        # The merged class configured by name or as a class stays as it is.
        (SCHEDULER_CLS, SCHEDULER_CLS),
        (PipelinePrefixAwareScheduler, PipelinePrefixAwareScheduler),
    ],
)
def test_a_pipeline_runs_prefix_aware_scheduler_as_the_merged_class(
    monkeypatch, configured, runs
):
    _platform_env(monkeypatch)
    config = _config(cls=configured)
    hook = _configure(config)
    assert config.scheduler_config.scheduler_cls == runs
    assert uses_dynamic_chunks(config)
    hook.assert_called_once_with(config)
    # A second config check (the engine-core process) keeps it.
    hook = _configure(config)
    assert config.scheduler_config.scheduler_cls == runs
    hook.assert_called_once_with(config)


def test_a_pipeline_without_a_scheduler_still_gets_the_chunk_scheduler(monkeypatch):
    _platform_env(monkeypatch)
    config = _config(cls=None)
    _configure(config)
    assert config.scheduler_config.scheduler_cls == CHUNK_SCHEDULER_CLS


def test_prefix_aware_scheduler_stays_when_chunk_sizing_is_off(monkeypatch):
    _platform_env(monkeypatch, dynamic=False)
    config = _config(cls=PREFIX_AWARE_CLS)
    hook = _configure(config)
    assert config.scheduler_config.scheduler_cls == PREFIX_AWARE_CLS
    hook.assert_not_called()


class _ChunkSchedulerSubclass(TpuPipelineChunkScheduler):
    pass


@pytest.mark.parametrize(
    "configured", [_ChunkSchedulerSubclass, f"{__name__}._ChunkSchedulerSubclass"]
)
def test_a_configured_chunk_scheduler_subclass_stays(monkeypatch, configured):
    _platform_env(monkeypatch)
    config = _config(cls=configured)
    hook = _configure(config)
    assert config.scheduler_config.scheduler_cls == configured
    assert uses_dynamic_chunks(config)
    hook.assert_called_once_with(config)


def test_a_subclass_of_prefix_aware_scheduler_turns_chunk_sizing_off(monkeypatch):
    class Custom(PrefixAwareScheduler):
        pass

    _platform_env(monkeypatch)
    config = _config(cls=Custom)
    hook = _configure(config)
    assert config.scheduler_config.scheduler_cls is Custom
    hook.assert_not_called()


def test_the_constants_name_the_classes():
    assert prefix_aware_pp.PipelinePrefixAwareScheduler is PipelinePrefixAwareScheduler
    module, _, name = SCHEDULER_CLS.rpartition(".")
    assert (module, name) == (prefix_aware_pp.__name__, "PipelinePrefixAwareScheduler")
    module, _, name = PREFIX_AWARE_CLS.rpartition(".")
    assert name == PrefixAwareScheduler.__name__
    assert module == PrefixAwareScheduler.__module__
