# SPDX-License-Identifier: Apache-2.0
"""PromptTailScheduler on a real vLLM scheduler, through schedule()."""

import pytest
from vllm.config import ModelConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from tests.test_srpt_prefill_scheduler import (
    MODEL,
    _build_real_scheduler,
    _make_real_request,
)
from vllm_torchtpu.core.prompt_tail_scheduler import PromptTailScheduler

WINDOW = 16


@pytest.fixture(scope="module")
def model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


def _scheduler(model_config, prompts):
    scheduler, hasher = _build_real_scheduler(
        model_config, scheduler_cls=AsyncScheduler, num_blocks=64
    )
    # The checks of __init__ need a sliding-window model and a KV connector.
    scheduler.__class__ = PromptTailScheduler
    scheduler.prefix_replay_tokens = WINDOW
    scheduler.need_mamba_block_aligned_split = True
    for i, (name, tokens) in enumerate(prompts.items()):
        request = _make_real_request(name, tokens, hasher, seed=i + 1)
        request.max_tokens = 1  # A prefill server only samples the first token.
        scheduler.add_request(request)
    return scheduler


def test_prompts_finish_only_on_open_steps_and_the_budget_moves_on(model_config):
    scheduler = _scheduler(model_config, {"a": 40, "b": 40, "c": 200})
    # Budget 64: a and b stop at their tails (24 each), c takes what is left.
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {"a": 24, "b": 24, "c": 16}
    # Held tails cost no budget.
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {"c": 64}
    # An open step runs each tail whole, in one chunk.
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"a": WINDOW, "b": WINDOW, "c": 32}


def test_an_open_step_runs_two_tails_and_never_part_of_one(model_config):
    scheduler = _scheduler(model_config, {"a": 20, "b": 20, "c": 20, "d": 100})
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"a": 20, "b": 20, "c": 4, "d": 20}
    # c's tail goes first; d's budget ends inside its tail, so it stops before it.
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"c": WINDOW, "d": 48}
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"d": 32}


def test_a_step_with_only_held_tails_is_empty(model_config):
    scheduler = _scheduler(model_config, {"a": 40})
    scheduler.schedule(throttle_prefills=True)
    assert scheduler.schedule(throttle_prefills=True).total_num_scheduled_tokens == 0
    assert scheduler.has_unfinished_requests()
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"a": WINDOW}
