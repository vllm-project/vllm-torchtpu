# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler VLLM_TPU_PREFILL_TPOT_LATE_S: a decoding request
slightly past its TPOT budget still holds prefill."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.core.prefill_spacing_scheduler import (
    _DECODE,
    _LONG,
    PrefillSpacingScheduler,
    fit_bins,
)


def _sched(target_ms=3.5, late_s=0.0, late_fit=0):
    s = PrefillSpacingScheduler.__new__(PrefillSpacingScheduler)
    s.tpot_target_s = target_ms / 1e3
    s.tpot_band = None
    s.tpot_late_s = late_s
    s.tpot_late_fit_tokens = late_fit
    s.fit_bins = fit_bins(4096)
    s.fit_horizon = 1.0
    s.hold_horizon = 1.0
    s._decode_t0 = {}
    s._tokens_per_step = 1.0
    s._slack_s = float("inf")
    s._step_s = {_DECODE: 0.004, _LONG: 0.054}
    return s


def _hold(s, now=100.0, age_s=0.3):
    # 50 of 100 tokens done in 0.3 s, 51 left at 4 ms -> projected 0.504 s.
    r = SimpleNamespace(request_id="r0", max_tokens=101, num_output_tokens=50)
    s._decode_t0[r.request_id] = now - age_s
    return s._short_of_slack([r], now)


def test_late_request_unprotected_by_default():
    # target 3.5 ms -> budget 0.35 s: 0.154 s past it.
    s = _sched(3.5)
    assert _hold(s) is False
    assert s._slack_s == float("inf")


def test_late_request_inside_late_s_holds_with_zero_slack():
    s = _sched(3.5, late_s=0.2)
    assert _hold(s) is True
    assert s._late_hold
    # Priced hold: no prefill bin fits zero slack, so the step is decode-only.
    s._bin_s = {512: 0.010, 4096: 0.030}
    assert s._fit_tokens() == 0


def test_late_hold_fits_short_prefills_only():
    s = _sched(3.5, late_s=0.2, late_fit=2048)
    assert _hold(s) is True
    s._bin_s = {512: 0.010, 4096: 0.030}
    assert s._fit_tokens() == 2048


def test_late_fit_does_not_change_holds_with_slack():
    # slack 0.046 s: the priced bins decide, as without the late knobs.
    s = _sched(5.5, late_s=1.0, late_fit=4096)
    assert _hold(s) is True
    s._bin_s = {512: 0.010, 1024: 0.060, 4096: 0.080}
    assert s._fit_tokens() == 512


def test_late_hold_keeps_an_on_time_decoders_bins():
    # One late decoder (0.154 s past) and one on time with 0.015 s slack: the
    # on-time one's bins (512 only) cap the step below the late budget.
    s = _sched(3.5, late_s=0.2, late_fit=2048)
    now = 100.0
    late = SimpleNamespace(request_id="late", max_tokens=101, num_output_tokens=50)
    ok = SimpleNamespace(request_id="ok", max_tokens=101, num_output_tokens=95)
    s._decode_t0 = {"late": now - 0.3, "ok": now - 0.311}
    assert s._short_of_slack([late, ok], now) is True
    assert s._slack_s == pytest.approx(0.015)
    s._bin_s = {512: 0.010, 1024: 0.060, 4096: 0.080}
    assert s._fit_tokens() == 512
    s.tpot_late_fit_tokens = 0
    assert s._fit_tokens() == 0


def test_late_request_beyond_late_s_unprotected():
    s = _sched(3.5, late_s=0.1)
    assert _hold(s) is False


def test_late_s_leaves_requests_with_slack_unchanged():
    # target 5.5 ms -> budget 0.55 s, slack 0.046 s: same with or without late_s.
    for late_s in (0.0, 1.0):
        s = _sched(5.5, late_s=late_s)
        assert _hold(s) is True
        assert s._slack_s == pytest.approx(0.046)


def test_env_default_and_read(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("VLLM_TPU_PREFILL_TPOT_LATE_S", raising=False)
    assert envs.VLLM_TPU_PREFILL_TPOT_LATE_S == 0.0
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_LATE_S", "0.5")
    assert envs.VLLM_TPU_PREFILL_TPOT_LATE_S == 0.5
    monkeypatch.delenv("VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS", raising=False)
    assert envs.VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS == 0
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS", "2048")
    assert envs.VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS == 2048
