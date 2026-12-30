# SPDX-License-Identifier: Apache-2.0
"""PromptTailScheduler on a real vLLM scheduler, through schedule()."""

from unittest.mock import MagicMock

import pytest
from vllm.config import ModelConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from tests.test_srpt_prefill_scheduler import (
    MODEL,
    _build_real_scheduler,
    _make_real_request,
)
from vllm_torchtpu.core.prompt_tail_scheduler import (
    NEW_PROMPT_TOKENS,
    PromptTailScheduler,
)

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

    def add(name, tokens, waited=0):
        request = _make_real_request(
            name, tokens, hasher, seed=len(scheduler.requests) + 1
        )
        request.max_tokens = 1  # A prefill server only samples the first token.
        request.arrival_time -= waited
        scheduler.add_request(request)

    scheduler.add = add
    for name, tokens in prompts.items():
        add(name, tokens)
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


def test_draft_slots_never_cut_a_tail(model_config):
    scheduler = _scheduler(model_config, {"a": 46, "b": 46})
    scheduler.vllm_config.speculative_config = MagicMock(
        max_num_new_slots_for_drafting=4
    )
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {"a": 30, "b": 26}
    scheduler.add("c", 40)
    # Budget 64: a and b take 16 + 4 and 20 + 4, c what is left without its draft slots.
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"a": 16, "b": 20, "c": 16}


def test_a_step_with_only_held_tails_is_empty(model_config):
    scheduler = _scheduler(model_config, {"a": 40})
    scheduler.schedule(throttle_prefills=True)
    assert scheduler.schedule(throttle_prefills=True).total_num_scheduled_tokens == 0
    assert scheduler.has_unfinished_requests()
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"a": WINDOW}


def test_the_prompt_with_the_fewest_tokens_left_goes_first(model_config):
    scheduler = _scheduler(model_config, {"long": 500})
    scheduler.schedule(throttle_prefills=True)
    scheduler.add("short", 100)
    # The base scheduler looks a new prompt up on the tokens set aside for one.
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {
        "long": 64 - NEW_PROMPT_TOKENS,
        "short": NEW_PROMPT_TOKENS,
    }
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {"short": 64}
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens == {"short": 20, "long": 44}


def test_a_long_prompt_goes_first_once_it_has_waited(model_config):
    scheduler = _scheduler(model_config, {})
    scheduler.add("long", 500, waited=1)
    scheduler.add("short", 100)
    scheduler.schedule(throttle_prefills=True)  # Admits long.
    scheduler.schedule(throttle_prefills=True)  # Admits short.
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {"long": 64}


def test_every_cached_prompt_starts_loading_whatever_waits_in_front(model_config):
    scheduler = _scheduler(model_config, {"long": 500})
    loading = []
    connector = scheduler.connector = MagicMock()
    # The host cache holds 32 tokens of every other prompt.
    connector.get_num_new_matched_tokens.side_effect = lambda r, n: (
        (0, False) if r.request_id == "long" else (32, True)
    )
    connector.update_state_after_alloc.side_effect = lambda r, blocks, n: (
        loading.append(r.request_id) if n else None
    )
    scheduler.schedule(throttle_prefills=True)
    scheduler.add("a", 100)
    scheduler.add("b", 90)
    scheduler.schedule(throttle_prefills=True)
    assert loading == ["a", "b"]
    scheduler.finished_recving_kv_req_ids |= {"a", "b"}
    scheduler.add("c", 100)
    # b has the fewest tokens left; a, loaded, waits; c behind it starts to load.
    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens == {"b": 64 - NEW_PROMPT_TOKENS}
    assert loading == ["a", "b", "c"]
