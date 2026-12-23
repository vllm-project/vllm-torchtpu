# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler short-prompt wait bound
(VLLM_TPU_PREFILL_SHORT_MAX_WAIT_S) on a real async vLLM scheduler over a CPU
KV cache, with the fake wall clock of the SRPT tests."""

import pytest

from tests.core.test_prefill_spacing_cadence import _req, _sched, _step
from tests.core.test_prefill_spacing_srpt import clock, model_config  # noqa: F401
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core.prefill_spacing_scheduler import fit_bins

_KEY = "VLLM_TPU_PREFILL_SHORT_MAX_WAIT_S"


def _held(model_config, monkeypatch, clock, wait_s, **kw):
    """One decoding request ("dec") and a cadence that still owes steps, so
    every step would be decode-only; largest priced bin 512 tokens."""
    monkeypatch.setenv(_KEY, str(wait_s))
    s, h = _sched(model_config, monkeypatch, cadence=8, max_wait=0.0, **kw)
    s.fit_bins = fit_bins(512)
    s.add_request(_req("dec", 16, h, 1, clock.t))
    assert _step(s) == {"dec": 16}
    s._cadence_left = 8
    return s, h


def test_env_default_off_and_skips_compile_cache(monkeypatch):
    monkeypatch.delenv(_KEY, raising=False)
    assert envs.VLLM_TPU_PREFILL_SHORT_MAX_WAIT_S == 0.0
    assert _KEY in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert _KEY not in tpu_compiler._tpu_compile_env_factors()


@pytest.mark.parametrize(
    ("wait_s", "waited", "runs"),
    [
        (0.5, 0.3, False),
        (0.5, 0.6, True),
        (0.0, 1000.0, False),
    ],
)
def test_overdue_short_prompt_runs_through_the_cadence(
    model_config, monkeypatch, clock, wait_s, waited, runs
):
    s, h = _held(model_config, monkeypatch, clock, wait_s)
    s.add_request(_req("short", 16, h, 2, clock.t - waited))
    assert ("short" in _step(s)) is runs
    assert s._overdue_steps == int(runs)


def test_only_overdue_prompts_prefill(model_config, monkeypatch, clock):
    """The overdue step runs the overdue prompt, not a fresh one, nor a long
    prompt's running chunk."""
    s, h = _held(
        model_config,
        monkeypatch,
        clock,
        0.5,
        max_num_batched_tokens=512,
        num_blocks=256,
    )
    s.add_request(_req("long", 1500, h, 2, clock.t))
    s._cadence_left = 0
    assert set(_step(s)) == {"dec", "long"}  # the long prompt starts chunking
    s._cadence_left = 8
    s.add_request(_req("fresh", 16, h, 3, clock.t))
    s.add_request(_req("old", 16, h, 4, clock.t - 1.0))
    assert _step(s) == {"dec": 1, "old": 16}
    # Nothing overdue left: the cadence holds the fresh prompt and the chunk.
    assert _step(s) == {"dec": 1, "old": 1}


def test_long_overdue_prompt_stays_held(model_config, monkeypatch, clock):
    """A prompt whose uncached tokens exceed the largest bin is not short."""
    s, h = _held(model_config, monkeypatch, clock, 0.5, max_num_batched_tokens=1024)
    s.add_request(_req("big", 600, h, 2, clock.t - 5.0))
    assert _step(s) == {"dec": 1}
    assert s._overdue_steps == 0


def test_overdue_step_replaces_a_smaller_priced_bin(model_config, monkeypatch, clock):
    """Under the priced TPOT hold, a step priced below the largest bin runs the
    overdue prompt whole up to the largest bin instead."""
    s, h = _held(model_config, monkeypatch, clock, 0.5, max_num_batched_tokens=2048)
    s.fit_bins = fit_bins(1024)
    s._cadence_left = 0
    s.tpot_target_s = 0.02
    s.priced = True
    monkeypatch.setattr(s, "_hold_for_tpot", lambda decoders, queue: True)
    monkeypatch.setattr(s, "_fit_tokens", lambda: 512)
    s.add_request(_req("mid", 700, h, 2, clock.t - 0.2))
    assert _step(s) == {"dec": 1}  # 700 > the 512 bin, not overdue yet
    clock.t += 0.4
    assert _step(s) == {"dec": 1, "mid": 700}
    assert s._overdue_steps == 1


@pytest.mark.parametrize(("aging", "out"), [(0.0, {}), (1000.0, {"old": 300})])
def test_overdue_prompt_runs_only_when_admitted_next(
    model_config, monkeypatch, clock, aging, out
):
    """A fresh shorter prompt sorts ahead of the overdue one: the hold keeps
    both. With SRPT aging the overdue prompt sorts first (300 - 1000 x 1 s)
    and runs alone."""
    s, h = _held(
        model_config,
        monkeypatch,
        clock,
        0.5,
        max_num_batched_tokens=512,
        srpt=aging > 0,
        aging=aging,
    )
    s.add_request(_req("old", 300, h, 2, clock.t - 1.0))
    s.add_request(_req("fresh", 32, h, 3, clock.t))
    assert _step(s) == {"dec": 1, **out}
    assert s._overdue_steps == len(out)


def test_overdue_run_at_the_head(model_config, monkeypatch, clock):
    """Overdue prompts at the head run together; a fresh one after them does
    not."""
    s, h = _held(model_config, monkeypatch, clock, 0.5, max_num_batched_tokens=512)
    s.add_request(_req("a", 16, h, 2, clock.t - 1.0))
    s.add_request(_req("b", 32, h, 3, clock.t - 2.0))
    s.add_request(_req("c", 48, h, 4, clock.t))
    assert _step(s) == {"dec": 1, "a": 16, "b": 32}
