# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler VLLM_TPU_PREFILL_LOF_EXEMPT_MIN_OUTPUT: running
prefill chunks of long-output requests skip the decode cadence, spacing debt
and TPOT holds, and only they prefill on such a step.

Budget 64 tokens, chunks of 16 (long_prefill_token_threshold), one decoding
request ("dec"); cadence 4 owes one decode-only step per 16-token chunk.
"""

import pytest

from tests.core.test_prefill_spacing_cadence import _req, _sched, _step
from tests.core.test_prefill_spacing_srpt import (  # noqa: F401
    T0,
    clock,
    model_config,
)
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler

_KEY = "VLLM_TPU_PREFILL_LOF_EXEMPT_MIN_OUTPUT"


def _setup(model_config, monkeypatch, clock, *, exempt, cadence=4, **kw):
    monkeypatch.setenv(_KEY, str(exempt))
    s, h = _sched(
        model_config,
        monkeypatch,
        cadence=cadence,
        max_wait=0.0,
        long_prefill_token_threshold=16,
        **kw,
    )
    s.add_request(_req("dec", 16, h, 1, clock.t))
    assert _step(s) == {"dec": 16}
    s._cadence_left = 0
    return s, h


def _start(s, h, rid, seed, max_tokens, clock):
    """Admit a 64-token prompt; its first 16-token chunk runs now."""
    s.add_request(_req(rid, 64, h, seed, clock.t, max_tokens=max_tokens))
    out = _step(s)
    assert out.get(rid) == 16
    return out


def test_env_default_off_and_skip_compile_cache(monkeypatch):
    monkeypatch.delenv(_KEY, raising=False)
    assert envs.VLLM_TPU_PREFILL_LOF_EXEMPT_MIN_OUTPUT == 0
    assert _KEY in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert _KEY not in tpu_compiler._tpu_compile_env_factors()


def test_env_is_read(model_config, monkeypatch, clock):
    s, _ = _setup(model_config, monkeypatch, clock, exempt=300)
    assert s.lof_exempt == 300


@pytest.mark.parametrize(("exempt", "back_to_back"), [(0, False), (300, True)])
def test_long_output_chunks_skip_cadence(
    model_config, monkeypatch, clock, exempt, back_to_back
):
    """Off, the cadence makes the step after each chunk decode-only; with the
    exemption the 400-token request's 4 chunks run on 4 steps in a row."""
    s, h = _setup(model_config, monkeypatch, clock, exempt=exempt)
    _start(s, h, "L", 2, 400, clock)
    nxt = _step(s)
    assert "dec" in nxt
    assert (nxt.get("L") == 16) is back_to_back
    if back_to_back:
        assert _step(s).get("L") == 16
        assert _step(s).get("L") == 16
        assert s._exempt_steps == 3


def test_short_output_chunk_still_held(model_config, monkeypatch, clock):
    """max_tokens 100 < 300: not exempt, the cadence holds it."""
    s, h = _setup(model_config, monkeypatch, clock, exempt=300)
    _start(s, h, "N", 2, 100, clock)
    assert set(_step(s)) == {"dec"}
    assert s._exempt_steps == 0


def test_exempt_step_runs_no_other_prefill(model_config, monkeypatch, clock):
    """On an exempt step a short-output running chunk and a waiting prompt
    get nothing; only the long-output chunk prefills."""
    s, h = _setup(model_config, monkeypatch, clock, exempt=300)
    s.add_request(_req("N", 64, h, 2, clock.t, max_tokens=8))
    s.add_request(_req("L", 64, h, 3, clock.t, max_tokens=400))
    out = _step(s)
    assert out.get("N") == 16 and out.get("L") == 16
    s.add_request(_req("W", 16, h, 4, clock.t, max_tokens=8))
    nxt = _step(s)
    assert set(nxt) == {"dec", "L"}
    assert nxt["L"] == 16


def test_throttled_step_still_defers(model_config, monkeypatch, clock):
    """The engine's throttle (DP balancing) is not overridden."""
    s, h = _setup(model_config, monkeypatch, clock, exempt=300)
    _start(s, h, "L", 2, 400, clock)
    s.prefill_capacity_bound = False
    out = dict(s.schedule(throttle_prefills=True).num_scheduled_tokens)
    assert "L" not in out


def test_spacing_debt_exempt(model_config, monkeypatch, clock):
    """Decode-only debt owed: the long-output chunk still runs."""
    s, h = _setup(
        model_config, monkeypatch, clock, exempt=300, cadence=0, spacing_frac=0.7
    )
    _start(s, h, "L", 2, 400, clock)
    s._debt_s = 1.0
    assert _step(s).get("L") == 16


@pytest.mark.parametrize(("exempt", "runs"), [(0, False), (300, True)])
def test_tpot_hold_exempt(model_config, monkeypatch, clock, exempt, runs):
    """TPOT hold (unpriced): the long-output chunk runs only when exempt."""
    s, h = _setup(model_config, monkeypatch, clock, exempt=exempt, cadence=0)
    _start(s, h, "L", 2, 400, clock)
    s.tpot_target_s = 0.02
    monkeypatch.setattr(s, "_hold_for_tpot", lambda decoders, queue: True)
    out = _step(s)
    assert "dec" in out
    assert ("L" in out) is runs
