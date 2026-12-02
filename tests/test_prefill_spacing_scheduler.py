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
"""PrefillSpacingScheduler tests on a real scheduler, through schedule()."""

from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.config import ModelConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import Request

from tests.test_srpt_prefill_scheduler import _build_real_scheduler
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import prefill_spacing_scheduler as pss
from vllm_torchtpu.core.prefill_spacing_scheduler import PrefillSpacingScheduler
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

MODEL = "facebook/opt-125m"


@pytest.fixture(scope="module")
def model_config():
    return ModelConfig(model=MODEL, dtype="float16", seed=42, max_model_len=2048)


def _request(request_id: str, num_tokens: int, hasher, seed: int) -> Request:
    params = SamplingParams(max_tokens=256, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    return Request(request_id, prompt, params, None, block_hasher=hasher)


def _scheduler(model_config, scheduler_cls=PrefillSpacingScheduler, **kwargs):
    kwargs.setdefault("num_blocks", 64)
    return _build_real_scheduler(model_config, scheduler_cls=scheduler_cls, **kwargs)


@pytest.mark.parametrize(
    ("scheduler_cls", "expected"),
    [
        # Upstream runs the running chunk first; it takes the whole budget.
        (PrefixAwareScheduler, {"long": 32}),
        # The shorter waiting prompt is prefilled first, the chunk takes the rest.
        (PrefillSpacingScheduler, {"short": 16, "long": 16}),
    ],
)
def test_shorter_waiting_prompt_goes_before_running_chunk(
    model_config, scheduler_cls, expected
):
    scheduler, hasher = _scheduler(
        model_config, scheduler_cls, max_num_batched_tokens=32
    )
    scheduler.add_request(_request("long", 160, hasher, seed=1))
    assert scheduler.schedule().num_scheduled_tokens == {"long": 32}
    scheduler.add_request(_request("short", 16, hasher, seed=2))
    assert scheduler.schedule().num_scheduled_tokens == expected


def test_running_chunks_and_waiting_window_go_shortest_first(model_config):
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=64)
    for name, n, seed in (("w48", 48, 1), ("w16", 16, 2), ("w32", 32, 3)):
        scheduler.add_request(_request(name, n, hasher, seed=seed))
    paw_step = scheduler._paw_step
    assert scheduler.schedule().num_scheduled_tokens == {
        "w16": 16,
        "w32": 32,
        "w48": 16,
    }
    # The external-warmth refresh clock still advances once per step.
    assert scheduler._paw_step == paw_step + 1


def test_waiting_prompt_longer_than_the_chunk_gets_no_reserve(model_config):
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=32)
    scheduler.add_request(_request("long", 64, hasher, seed=1))
    scheduler.schedule()
    scheduler.add_request(_request("longer", 160, hasher, seed=2))
    assert scheduler.schedule().num_scheduled_tokens == {"long": 32}


def test_starved_chunk_is_no_longer_cut(model_config):
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=32)
    scheduler.max_starved_steps = 1
    scheduler.add_request(_request("long", 160, hasher, seed=1))
    scheduler.schedule()
    scheduler.add_request(_request("short", 32, hasher, seed=2))
    # The short prompt takes the whole budget; the chunk gets no block.
    assert scheduler.schedule().num_scheduled_tokens == {"short": 32}
    scheduler.add_request(_request("short2", 32, hasher, seed=3))
    # Starved for max_starved_steps: the chunk is not cut for short2.
    assert scheduler.schedule().num_scheduled_tokens == {"short": 1, "long": 31}


def _decoding_and_long(scheduler, hasher):
    """One request decoding and a long prompt with its first chunk run."""
    scheduler.add_request(_request("dec", 16, hasher, seed=1))
    scheduler.schedule()
    scheduler.add_request(_request("long", 320, hasher, seed=2))
    out = scheduler.schedule()
    assert "long" in out.num_scheduled_tokens and "dec" in out.num_scheduled_tokens
    return out


def test_long_chunk_is_followed_by_decode_only_steps(model_config):
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=64)
    scheduler.spacing_frac = 1.0
    scheduler.long_prompt_tokens = 128
    scheduler._step_s = {"long": 0.1, "decode": 0.04}
    _decoding_and_long(scheduler, hasher)
    assert scheduler._debt_s == pytest.approx(0.1)
    # 0.1 s owed at 0.04 s per decode-only step: three of them, then a chunk.
    for _ in range(3):
        assert set(scheduler.schedule().num_scheduled_tokens) == {"dec"}
    assert "long" in scheduler.schedule().num_scheduled_tokens


def test_no_spacing_after_a_short_prompt_or_without_decodes(model_config):
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=64)
    scheduler.spacing_frac = 1.0
    scheduler.long_prompt_tokens = 1000
    scheduler._step_s = {"long": 0.1, "decode": 0.04}
    _decoding_and_long(scheduler, hasher)
    assert scheduler._debt_s == 0
    assert "long" in scheduler.schedule().num_scheduled_tokens

    alone, hasher = _scheduler(model_config, max_num_batched_tokens=64)
    alone.spacing_frac = 1.0
    alone.long_prompt_tokens = 128
    alone._step_s = {"long": 0.1, "decode": 0.04}
    alone.add_request(_request("long", 320, hasher, seed=2))
    alone.schedule()
    assert alone._debt_s == 0
    assert "long" in alone.schedule().num_scheduled_tokens


def test_step_time_is_timed_only_back_to_back(model_config, monkeypatch):
    scheduler, _ = _scheduler(model_config)
    monkeypatch.setattr(AsyncScheduler, "update_from_output", lambda *args: {})
    clock = iter([10.0, 10.5, 10.6, 50.0])
    monkeypatch.setattr(pss.time, "monotonic", lambda: next(clock))
    a, b, c = (SimpleNamespace() for _ in range(3))
    scheduler._pending_kinds = {id(a): "long", id(b): "decode"}
    scheduler.update_from_output(a, None)  # t=10.0, b still queued
    scheduler._pending_kinds[id(c)] = "decode"
    scheduler.update_from_output(b, None)  # t=10.5: b took 0.5 s
    assert scheduler._step_s == {"decode": 0.5}
    scheduler.update_from_output(c, None)  # t=10.6: c took 0.1 s; nothing queued
    assert scheduler._step_s["decode"] == pytest.approx(0.5 + 0.2 * (0.1 - 0.5))
    d = SimpleNamespace()
    scheduler._pending_kinds[id(d)] = "decode"
    scheduler.update_from_output(d, None)  # t=50: after idle, not timed
    assert scheduler._step_s["decode"] == pytest.approx(0.42)


def _tpot_scheduler(model_config, monkeypatch, target_ms, long_s=0.1):
    """A scheduler deferring by the TPOT target only, on a settable clock."""
    clock = SimpleNamespace(t=100.0)
    monkeypatch.setattr(pss.time, "monotonic", lambda: clock.t)
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=64)
    scheduler.spacing_frac = 0.0
    scheduler.long_prompt_tokens = 128
    scheduler._step_s = {"long": long_s, "decode": 0.04}
    _decoding_and_long(scheduler, hasher)
    scheduler.tpot_target_s = target_ms / 1e3
    return scheduler, clock, hasher


# "dec" has 256 tokens left at >= 1 token per 0.04 s step: 10.24 s projected,
# against target x 255 tokens allowed.
@pytest.mark.parametrize(
    ("target_ms", "held"),
    [
        (40.3, True),  # 0.037 s of slack: a 0.06 s longer step does not fit
        (50.0, False),  # 2.5 s of slack: the chunk runs
        (30.0, False),  # already past the target: not protected
    ],
)
def test_tpot_target_defers_prefill_only_for_a_decoder_short_of_slack(
    model_config, monkeypatch, target_ms, held
):
    scheduler, _, _ = _tpot_scheduler(model_config, monkeypatch, target_ms)
    scheduled = set(scheduler.schedule().num_scheduled_tokens)
    assert scheduled == ({"dec"} if held else {"dec", "long"})


@pytest.mark.parametrize(("horizon", "held"), [(1.0, False), (1.5, True)])
def test_hold_horizon_scales_the_long_step_price(
    model_config, monkeypatch, horizon, held
):
    # 2.5 s of slack against a 1.96 s longer long-chunk step.
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON", str(horizon))
    scheduler, _, _ = _tpot_scheduler(
        model_config, monkeypatch, target_ms=50.0, long_s=2.0
    )
    assert scheduler.hold_horizon == horizon
    scheduled = set(scheduler.schedule().num_scheduled_tokens)
    assert scheduled == ({"dec"} if held else {"dec", "long"})


def test_tpot_target_defers_prefill_at_most_max_hold(model_config, monkeypatch):
    # 3 s of slack, a 4.96 s longer long-chunk step: held until max_hold_s.
    scheduler, clock, _ = _tpot_scheduler(
        model_config, monkeypatch, target_ms=(10.24 + 3.0) / 255 * 1e3, long_s=5.0
    )
    scheduler.max_hold_s = 1.0
    for t in (100.0, 100.5):
        clock.t = t
        assert set(scheduler.schedule().num_scheduled_tokens) == {"dec"}
    clock.t = 101.2
    assert "long" in scheduler.schedule().num_scheduled_tokens


@pytest.mark.parametrize(
    ("max_wait_s", "waited_s", "held"),
    [
        (0.0, 60.0, True),  # off: holds whatever the wait
        (5.0, 1.0, True),  # the oldest pending prefill waited 1 s of 5
        (5.0, 6.0, False),  # past 5 s: the chunk runs
    ],
)
def test_max_wait_stops_holding_a_long_pending_prefill(
    model_config, monkeypatch, max_wait_s, waited_s, held
):
    scheduler, _, _ = _tpot_scheduler(model_config, monkeypatch, target_ms=40.3)
    scheduler.max_wait_s = max_wait_s
    long = scheduler.requests["long"]
    monkeypatch.setattr(pss.time, "time", lambda: long.arrival_time + waited_s)
    scheduled = set(scheduler.schedule().num_scheduled_tokens)
    assert scheduled == ({"dec"} if held else {"dec", "long"})


def test_max_wait_ignores_blocked_and_already_answered_requests(
    model_config, monkeypatch
):
    scheduler, _, hasher = _tpot_scheduler(model_config, monkeypatch, target_ms=40.3)
    scheduler.max_wait_s = 5.0
    old = _request("old", 32, hasher, seed=3)
    old.arrival_time -= 60.0
    scheduler.waiting.add_request(old)
    monkeypatch.setattr(scheduler, "_is_blocked_waiting_status", lambda status: True)
    assert not scheduler._waited_too_long(scheduler.waiting)
    monkeypatch.setattr(scheduler, "_is_blocked_waiting_status", lambda status: False)
    assert scheduler._waited_too_long(scheduler.waiting)
    old.append_output_token_ids(7)  # preempted after its first token
    assert not scheduler._waited_too_long(scheduler.waiting)


@pytest.mark.parametrize(
    ("bin_s", "scheduled"),
    [
        # A 512-token step is 0.03 s longer than decode: fits the 0.037 s slack,
        # so the short prompt runs whole; the long chunk (cut by the budget) not.
        ({512: 0.07}, {"dec", "short"}),
        # 0.05 s longer: does not fit, the step stays decode-only.
        ({512: 0.09}, {"dec"}),
        # No short step timed yet: decode-only, as without pricing.
        ({}, {"dec"}),
    ],
)
@pytest.mark.parametrize("priced", [True, False])
def test_priced_hold_runs_only_whole_prefills_that_fit_the_slack(
    model_config, monkeypatch, bin_s, scheduled, priced
):
    scheduler, _, hasher = _tpot_scheduler(model_config, monkeypatch, target_ms=40.3)
    scheduler.priced = priced
    if not priced:  # flag off: decode-only whatever the bins say
        scheduled = {"dec"}
    scheduler._bin_s = dict(bin_s)
    scheduler.add_request(_request("short", 16, hasher, seed=3))
    assert set(scheduler.schedule().num_scheduled_tokens) == scheduled


@pytest.mark.parametrize(
    ("fit_horizon", "scheduled"), [(1.0, {"dec", "short"}), (1.5, {"dec"})]
)
def test_fit_horizon_scales_the_priced_step_price(
    model_config, monkeypatch, fit_horizon, scheduled
):
    # A 512-token step 0.03 s longer than decode against 0.037 s of slack.
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_FIT_HORIZON", str(fit_horizon))
    scheduler, _, hasher = _tpot_scheduler(model_config, monkeypatch, target_ms=40.3)
    assert scheduler.fit_horizon == fit_horizon
    name = "VLLM_TPU_PREFILL_TPOT_FIT_HORIZON"
    assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    scheduler.priced = True
    scheduler._bin_s = {512: 0.07}
    scheduler.add_request(_request("short", 16, hasher, seed=3))
    assert set(scheduler.schedule().num_scheduled_tokens) == scheduled


def test_short_prefill_steps_are_timed_by_token_bin(model_config, monkeypatch):
    scheduler, hasher = _scheduler(model_config)
    scheduler.priced = True
    monkeypatch.setattr(AsyncScheduler, "update_from_output", lambda *args: {})
    scheduler.add_request(_request("a", 300, hasher, seed=1))
    first = scheduler.schedule()
    assert scheduler._pending_bins[id(first)] == 512
    scheduler.add_request(_request("b", 300, hasher, seed=2))
    second = scheduler.schedule()  # "b" prefilled, queued behind the first
    assert scheduler._pending_bins[id(second)] == 512
    clock = iter([10.0, 10.25])
    monkeypatch.setattr(pss.time, "monotonic", lambda: next(clock))
    scheduler.update_from_output(first, None)  # t=10.0: not timed (no previous)
    scheduler.update_from_output(second, None)  # t=10.25
    assert scheduler._bin_s == {512: pytest.approx(0.25)}


@pytest.mark.parametrize(
    ("project_mean", "mean_step_s", "held"),
    [
        (False, 0.06, True),  # decode-only projection: 0.037 s of slack
        # 256 steps left at 0.06 s: 15.36 s projected, past the target.
        (True, 0.06, False),
        (True, None, True),  # no step timed yet: decode-only projection
        (True, 0.03, True),  # never below the decode-only step time
    ],
)
def test_project_mean_prices_steps_left_at_the_mean_step(
    model_config, monkeypatch, project_mean, mean_step_s, held
):
    scheduler, _, _ = _tpot_scheduler(model_config, monkeypatch, target_ms=40.3)
    scheduler.project_mean = project_mean
    scheduler._mean_step_s = mean_step_s
    scheduled = set(scheduler.schedule().num_scheduled_tokens)
    assert scheduled == ({"dec"} if held else {"dec", "long"})


def test_mean_step_times_every_kind_but_idle_gaps(model_config, monkeypatch):
    scheduler, _ = _scheduler(model_config)
    scheduler._step_s = {"long": 0.1}
    scheduler._time_mean_step(0.1)
    scheduler._time_mean_step(0.02)
    assert scheduler._mean_step_s == pytest.approx(0.1 + 0.01 * (0.02 - 0.1))
    scheduler._time_mean_step(5.0)  # idle: more than 4 long steps
    assert scheduler._mean_step_s == pytest.approx(0.0992)


@pytest.mark.parametrize(
    ("horizon", "target_ms", "spaced"),
    [
        (0.0, 50.0, True),  # off: the debt is paid whatever the slack
        # 2.5 s of slack vs 10 x 0.06 s: no protected decoder near the target.
        (10.0, 50.0, False),
        (50.0, 50.0, True),  # 2.5 s < 50 x 0.06 s: paid
        (10.0, 0.0, True),  # no TPOT target: nothing to gate on, paid
    ],
)
def test_spacing_slack_horizon_forgives_debt_nobody_needs(
    model_config, monkeypatch, horizon, target_ms, spaced
):
    clock = SimpleNamespace(t=100.0)
    monkeypatch.setattr(pss.time, "monotonic", lambda: clock.t)
    scheduler, hasher = _scheduler(model_config, max_num_batched_tokens=64)
    scheduler.spacing_frac = 1.0
    scheduler.long_prompt_tokens = 128
    scheduler._step_s = {"long": 0.1, "decode": 0.04}
    scheduler.spacing_slack_horizon = horizon
    scheduler.tpot_target_s = target_ms / 1e3
    scheduler.hold_horizon = 0.0  # the TPOT hold itself never defers here
    _decoding_and_long(scheduler, hasher)
    assert scheduler._debt_s == pytest.approx(0.1)
    scheduled = set(scheduler.schedule().num_scheduled_tokens)
    assert scheduled == ({"dec"} if spaced else {"dec", "long"})
    if not spaced:
        assert scheduler._debt_s == pytest.approx(0.1)  # the new chunk's debt


def test_new_scheduler_knobs_stay_out_of_the_compile_key():
    for name in (
        "VLLM_TPU_PREFILL_TPOT_PROJECT_MEAN",
        "VLLM_TPU_PREFILL_SPACING_SLACK_HORIZON",
    ):
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
