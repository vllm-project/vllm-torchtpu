# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler VLLM_TPU_PREFILL_TPOT_BAND: a second TPOT target
used only while a given range of requests decode."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.core.prefill_spacing_scheduler import (
    _DECODE,
    _LONG,
    PrefillSpacingScheduler,
    parse_tpot_band,
)


def _sched(target_ms=5.5, band=None):
    s = PrefillSpacingScheduler.__new__(PrefillSpacingScheduler)
    s.tpot_target_s = target_ms / 1e3
    s.tpot_band = band
    s.hold_horizon = 1.0
    s._decode_t0 = {}
    s._tokens_per_step = 1.0
    s._slack_s = float("inf")
    s._step_s = {_DECODE: 0.004, _LONG: 0.054}
    return s


def _decoders(n, now, max_tokens=101, out=50, age_s=0.2):
    rs = []
    for i in range(n):
        r = SimpleNamespace(request_id=f"r{i}", max_tokens=max_tokens, num_output_tokens=out)
        rs.append(r)
    return rs


@pytest.mark.parametrize(
    "spec,want",
    [("", None), ("  ", None), ("4-5:3.5", (4, 5, 0.0035)), (" 1-16:4 ", (1, 16, 0.004))],
)
def test_parse(spec, want):
    got = parse_tpot_band(spec)
    if want is None:
        assert got is None
    else:
        assert got[:2] == want[:2] and got[2] == pytest.approx(want[2])


@pytest.mark.parametrize("spec", ["4-5", "a-5:3", "5-4:3", "0-4:3", "4-5:0", "4:3.5", "4-5:3:1"])
def test_parse_rejects(spec):
    with pytest.raises(ValueError, match="VLLM_TPU_PREFILL_TPOT_BAND"):
        parse_tpot_band(spec)


def test_target_inside_and_outside_band():
    s = _sched(5.5, band=(4, 5, 0.0035))
    assert s._tpot_target_for(3) == pytest.approx(0.0055)
    assert s._tpot_target_for(4) == pytest.approx(0.0035)
    assert s._tpot_target_for(5) == pytest.approx(0.0035)
    assert s._tpot_target_for(6) == pytest.approx(0.0055)


def test_no_band_keeps_one_target():
    s = _sched(5.5, band=None)
    assert all(s._tpot_target_for(n) == pytest.approx(0.0055) for n in range(1, 17))
    # objects built without the attribute (older pickles / __new__ helpers)
    del s.tpot_band
    assert s._tpot_target_for(4) == pytest.approx(0.0055)


def _hold(s, n, now=100.0, age_s=0.3):
    ds = _decoders(n, now)
    for r in ds:
        s._decode_t0[r.request_id] = now - age_s
    return s._short_of_slack(ds, now)


def test_band_changes_hold_only_in_band():
    # 50 of 100 tokens done in 0.3 s, 51 left at 4 ms -> projected 0.504 s.
    # target 5.5 ms -> budget 0.55 s, slack 0.046 < extra 0.05 -> hold.
    # target 3.5 ms -> budget 0.35 s, already past -> not protected -> no hold.
    # target 6.0 ms -> budget 0.60 s, slack 0.096 > 0.05 -> no hold.
    base = _sched(5.5)
    banded = _sched(5.5, band=(4, 5, 0.0035))
    assert _hold(base, 4) is True
    assert _hold(banded, 4) is False  # in band: the lower target
    assert _hold(banded, 3) is True  # outside: same as without the band
    assert _hold(banded, 6) is True
    loose = _sched(5.5, band=(2, 2, 0.006))
    assert _hold(loose, 2) is False and _hold(loose, 3) is True


def test_env_default_and_read(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("VLLM_TPU_PREFILL_TPOT_BAND", raising=False)
    assert envs.VLLM_TPU_PREFILL_TPOT_BAND == ""
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_BAND", "4-5:3.5")
    assert parse_tpot_band(envs.VLLM_TPU_PREFILL_TPOT_BAND) == (4, 5, pytest.approx(0.0035))
