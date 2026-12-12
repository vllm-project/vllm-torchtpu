# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler tail-aware prefill (VLLM_TPU_PREFILL_TAIL_* /
VLLM_TPU_PREFILL_OWN_CHUNK_MIN_TOKENS) on a real async vLLM scheduler over a
CPU KV cache: the tail guard, critical-first admission, the hold bypass for
short critical prompts, the own-chunk cadence exemption and the non-critical
cadence fraction. Scheduler-only: which tokens are scheduled when, never
which token ids.

The decode step is pinned at 10 ms per request token, so a request's
projected e2el is (now - arrival) + max_tokens x 0.01 s. With P = 2.5 s the
critical decoder window is [1.875, 3.75] s and the critical admission window
[1.5, 4.0] s.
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

_KEYS = (
    "VLLM_TPU_PREFILL_TAIL_TARGET_S",
    "VLLM_TPU_PREFILL_TAIL_LO",
    "VLLM_TPU_PREFILL_TAIL_HI",
    "VLLM_TPU_PREFILL_TAIL_WAIT_S",
    "VLLM_TPU_PREFILL_TAIL_WAIT_PER_TOKEN_S",
    "VLLM_TPU_PREFILL_TAIL_SLACK",
    "VLLM_TPU_PREFILL_TAIL_CRIT_LO",
    "VLLM_TPU_PREFILL_TAIL_CRIT_HI",
    "VLLM_TPU_PREFILL_TAIL_BYPASS_MAX_TOKENS",
    "VLLM_TPU_PREFILL_OWN_CHUNK_MIN_TOKENS",
    "VLLM_TPU_PREFILL_TAIL_NONCRIT_CADENCE_FRAC",
)


def _tail(model_config, monkeypatch, *, p=2.5, wait=1.0, slack=0.9, bypass=0,
          own=0, frac=1.0, wait_per_tok=0.0, **kw):
    monkeypatch.setenv("VLLM_TPU_PREFILL_TAIL_TARGET_S", str(p))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TAIL_WAIT_S", str(wait))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TAIL_WAIT_PER_TOKEN_S", str(wait_per_tok))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TAIL_SLACK", str(slack))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TAIL_BYPASS_MAX_TOKENS", str(bypass))
    monkeypatch.setenv("VLLM_TPU_PREFILL_OWN_CHUNK_MIN_TOKENS", str(own))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TAIL_NONCRIT_CADENCE_FRAC", str(frac))
    s, h = _sched(model_config, monkeypatch, **kw)
    s._step_s["decode"] = 0.01  # measured decode step (tail logic needs it)
    s._tokens_per_step = 1.0
    return s, h


def _with_decoder(model_config, monkeypatch, clock, dec_max_tokens=200, **kw):
    """One decoding request ("dec"; critical at P 2.5 with 200 max_tokens,
    not with 2000) and nothing owed."""
    s, h = _tail(model_config, monkeypatch, **kw)
    s.add_request(_req("dec", 16, h, 1, clock.t, max_tokens=dec_max_tokens))
    assert _step(s) == {"dec": 16}
    s._cadence_left = 0
    return s, h


def test_envs_default_off_and_skip_compile_cache(monkeypatch):
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
        assert k in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert k not in tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_PREFILL_TAIL_TARGET_S == 0.0
    assert envs.VLLM_TPU_PREFILL_TAIL_BYPASS_MAX_TOKENS == 0
    assert envs.VLLM_TPU_PREFILL_OWN_CHUNK_MIN_TOKENS == 0
    assert envs.VLLM_TPU_PREFILL_TAIL_NONCRIT_CADENCE_FRAC == 1.0


def _replay(s, h, clock):
    steps = []
    s.add_request(_req("a", 64, h, 1, clock.t - 3))
    s.add_request(_req("b", 16, h, 2, clock.t - 2, max_tokens=20))
    for i in range(12):
        if i in (2, 5):
            s.add_request(_req(f"c{i}", 16, h, 3 + i, clock.t, max_tokens=20))
            s.add_request(_req(f"d{i}", 40, h, 4 + i, clock.t))
        steps.append(_step(s))
        clock.t += 0.1
    return steps


def test_target_zero_is_identity(model_config, monkeypatch, clock):
    """P = 0 (default): every other tail knob set changes nothing."""
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
    s, h = _sched(model_config, monkeypatch, cadence=3, max_num_batched_tokens=24)
    ref = _replay(s, h, clock)
    clock.t = T0
    s, h = _tail(model_config, monkeypatch, p=0.0, bypass=4096, own=16, frac=0.5,
                 cadence=3, max_num_batched_tokens=24)
    assert _replay(s, h, clock) == ref
    assert (s._tail_skips, s._tail_exempt_steps, s._tail_cadence_cut) == (0, 0, 0)


def test_guard_defers_slack_prompt_until_wait(model_config, monkeypatch, clock):
    """A critical decoder decodes: a short-output prompt with slack (own
    projection 1.0 + 1.0 + 0.2 + 0.1 s < 0.9 x 2.5) sits out until it has
    waited WAIT_S (1 s), then runs."""
    s, h = _with_decoder(model_config, monkeypatch, clock)
    s.add_request(_req("slack", 16, h, 2, clock.t, max_tokens=20))
    assert _step(s) == {"dec": 1}
    clock.t += 0.5
    assert _step(s) == {"dec": 1}
    clock.t += 0.6  # waited 1.1 s >= WAIT_S
    assert _step(s) == {"dec": 1, "slack": 16}
    assert s._tail_skips == 2


def test_guard_negative_controls(model_config, monkeypatch, clock):
    """No guard without a critical decoder, nor for a prompt whose own
    projection is near the target (200 max_tokens: 3.1 s > 2.25 s)."""
    s, h = _with_decoder(model_config, monkeypatch, clock, dec_max_tokens=2000)
    s.add_request(_req("slack", 16, h, 2, clock.t, max_tokens=20))
    assert _step(s) == {"dec": 1, "slack": 16}
    clock.t = T0
    s, h = _with_decoder(model_config, monkeypatch, clock)
    s.add_request(_req("tight", 16, h, 3, clock.t, max_tokens=200))
    assert _step(s) == {"dec": 1, "tight": 16}
    assert s._tail_skips == 0


@pytest.mark.parametrize(("p", "expected"), [
    (2.5, {"crit": 48, "small": 16}),  # crit (own 2.05 s) first
    (0.0, {"small": 40, "crit": 24}),  # off: fewest uncached tokens first
])
def test_crit_first_admission(model_config, monkeypatch, clock, p, expected):
    s, h = _tail(model_config, monkeypatch, p=p)
    s.add_request(_req("crit", 48, h, 1, clock.t, max_tokens=200))
    s.add_request(_req("small", 40, h, 2, clock.t, max_tokens=2000))
    assert _step(s) == expected


@pytest.mark.parametrize(("bypass", "expected"), [
    (4096, {"dec": 1, "crit": 16}),  # only the short critical prompt
    (0, {"dec": 1}),                 # K2: the cadence holds everything
])
def test_bypass_admits_only_short_critical(
    model_config, monkeypatch, clock, bypass, expected
):
    s, h = _with_decoder(model_config, monkeypatch, clock, cadence=3, bypass=bypass)
    s._cadence_left = s._cadence_full = 3
    s.add_request(_req("crit", 16, h, 2, clock.t, max_tokens=200))
    s.add_request(_req("other", 16, h, 3, clock.t, max_tokens=2000))
    assert _step(s) == expected
    assert s._tail_exempt_steps == int(bool(bypass))


def test_bypass_respects_token_cap(model_config, monkeypatch, clock):
    """A critical prompt above BYPASS_MAX_TOKENS keeps waiting for the cadence."""
    s, h = _with_decoder(model_config, monkeypatch, clock, cadence=3, bypass=32)
    s._cadence_left = s._cadence_full = 3
    s.add_request(_req("crit", 48, h, 2, clock.t, max_tokens=200))
    assert _step(s) == {"dec": 1}


@pytest.mark.parametrize(("own", "runs_every_step"), [(100, True), (0, False)])
def test_own_chunks_skip_cadence(
    model_config, monkeypatch, clock, own, runs_every_step
):
    """A 200-token prompt (>= OWN_CHUNK_MIN_TOKENS) runs its chunks back to
    back under a cadence of 2; without the exemption it alternates."""
    s, h = _with_decoder(model_config, monkeypatch, clock, dec_max_tokens=2000,
                         cadence=2, own=own)
    s.add_request(_req("long", 200, h, 2, clock.t))
    pattern = [set(_step(s)) for _ in range(4)]
    if runs_every_step:
        assert pattern == [{"dec", "long"}] * 4
    else:
        assert pattern == [{"dec", "long"}, {"dec"}, {"dec"}, {"dec", "long"}]


@pytest.mark.parametrize(("p", "frac", "decode_only"), [
    (100.0, 0.5, 2),  # no critical decoder: half the cadence owed
    (100.0, 1.0, 4),  # fraction 1: the whole cadence
    (2.5, 0.5, 4),    # critical decoder: the whole cadence
])
def test_noncrit_cadence_fraction(
    model_config, monkeypatch, clock, p, frac, decode_only
):
    s, h = _with_decoder(model_config, monkeypatch, clock, p=p, cadence=4, frac=frac)
    s.add_request(_req("a", 63, h, 2, clock.t, max_tokens=2000))
    assert _step(s) == {"dec": 1, "a": 63}
    assert s._cadence_left == s._cadence_full == 4
    s.add_request(_req("b", 16, h, 3, clock.t, max_tokens=2000))
    n = 0
    while "b" not in _step(s):
        n += 1
        assert n < 10
    assert n == decode_only


def test_guard_wait_per_token_caps_short_output(model_config, monkeypatch, clock):
    """WAIT_PER_TOKEN_S 0.01: a 20-token prompt is held at most 0.2 s (not
    WAIT_S 1 s); a 200-token decoder keeps it critical meanwhile."""
    s, h = _with_decoder(model_config, monkeypatch, clock, wait_per_tok=0.01)
    s.add_request(_req("slack", 16, h, 2, clock.t, max_tokens=20))
    assert _step(s) == {"dec": 1}
    clock.t += 0.25  # waited 0.25 s >= 0.01 x 20
    assert _step(s) == {"dec": 1, "slack": 16}
    assert s._tail_skips == 1


def test_guard_wait_per_token_tiny_never_holds(model_config, monkeypatch, clock):
    """A per-token budget far below one step: the prompt runs on the first
    step after it arrived, as with the guard off."""
    s, h = _with_decoder(model_config, monkeypatch, clock, wait_per_tok=1e-5)
    clock.t += 0.01
    s.add_request(_req("slack", 16, h, 2, clock.t - 0.01, max_tokens=20))
    assert _step(s) == {"dec": 1, "slack": 16}
    assert s._tail_skips == 0


def test_guard_wait_per_token_long_output_keeps_flat_wait(
    model_config, monkeypatch, clock
):
    """The cap never lengthens the hold: 0.01 x 20 = 0.2 s, but with
    WAIT_S 0.1 s the prompt runs after 0.1 s."""
    s, h = _with_decoder(model_config, monkeypatch, clock, wait=0.1,
                         wait_per_tok=0.01)
    s.add_request(_req("slack", 16, h, 2, clock.t, max_tokens=20))
    assert _step(s) == {"dec": 1}
    clock.t += 0.15
    assert _step(s) == {"dec": 1, "slack": 16}
