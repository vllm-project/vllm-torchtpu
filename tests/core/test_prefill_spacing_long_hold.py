# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler long-prompt hold below the TPOT hold's decoder floor
(VLLM_TPU_PREFILL_TPOT_LONG_HOLD_MIN_DECODERS / _LONG_HOLD_TOKENS)."""

import time

import pytest

from tests.core.test_prefill_spacing_cadence import _req, _sched, _step
from tests.core.test_prefill_spacing_priced import _req as _ns_req
from tests.core.test_prefill_spacing_priced import _sched as _ns_sched
from tests.core.test_prefill_spacing_srpt import clock, model_config  # noqa: F401
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core.prefill_spacing_scheduler import _DECODE, _LONG

_KEYS = (
    "VLLM_TPU_PREFILL_TPOT_LONG_HOLD_MIN_DECODERS",
    "VLLM_TPU_PREFILL_TPOT_LONG_HOLD_TOKENS",
)


def test_envs_default_off_and_skip_compile_cache(monkeypatch):
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
        assert k in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert k not in tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_PREFILL_TPOT_LONG_HOLD_MIN_DECODERS is None
    assert envs.VLLM_TPU_PREFILL_TPOT_LONG_HOLD_TOKENS == 8192


@pytest.mark.parametrize(
    ("long_floor", "decoders", "hold", "long_only"),
    [
        (None, 2, False, False),  # unset: the floor is HOLD_MIN_DECODERS (2)
        (1, 1, False, False),
        (1, 2, True, True),
        (0, 1, True, True),
        (1, 3, True, False),  # above HOLD_MIN_DECODERS: the usual hold
        (5, 2, False, False),  # above HOLD_MIN_DECODERS: no lower floor
        (-1, 0, False, False),  # a negative floor counts as 0
    ],
)
def test_long_floor_sets_where_the_hold_applies(long_floor, decoders, hold, long_only):
    now = time.monotonic()
    s = _ns_sched(target_ms=6.0, horizon=24.0)
    s.max_hold_s = 10.0
    s._held_since = None
    s._step_s = {_DECODE: 0.005, _LONG: 0.165}
    s.running = [_ns_req("p", 10, 0, is_prefill_chunk=True)]
    decs = [
        _ns_req(f"d{i}", 1000, 100, is_prefill_chunk=False) for i in range(decoders)
    ]
    s._decode_t0 = {r.request_id: now - 0.5 for r in decs}
    s._seen_out = {r.request_id: r.num_output_tokens for r in decs}
    s.hold_min_decoders = 2
    s.long_hold_min_decoders = long_floor
    assert s._hold_for_tpot(decs, None) is hold
    assert s._long_only_hold is long_only


def _held(model_config, monkeypatch, clock, n_decoders, long_tokens):
    """n decoding requests, a TPOT hold whose slack is always short, the usual
    floor at 2 decoders and the long-prompt floor at 0."""
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_LONG_HOLD_MIN_DECODERS", "0")
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_LONG_HOLD_TOKENS", str(long_tokens))
    monkeypatch.setenv("VLLM_TPU_PREFILL_TPOT_HOLD_MIN_DECODERS", "2")
    s, h = _sched(
        model_config, monkeypatch, max_num_batched_tokens=1024, num_blocks=256
    )
    for i in range(n_decoders):
        s.add_request(_req(f"dec{i}", 16, h, 1 + i, clock.t))
    _step(s)
    s.tpot_target_s = 0.02
    monkeypatch.setattr(s, "_short_of_slack", lambda decoders, now: True)
    return s, h


def test_long_only_hold_runs_short_prompts_and_holds_long_ones(
    model_config, monkeypatch, clock
):
    s, h = _held(model_config, monkeypatch, clock, 1, long_tokens=512)
    s.add_request(_req("long", 1500, h, 7, clock.t))
    s.add_request(_req("short", 300, h, 8, clock.t))
    assert _step(s) == {"dec0": 1, "short": 300}
    assert s._long_only_steps == 1
    # "short" now decodes too and the long prompt stays held; with nothing
    # decoding the hold ends and it starts.
    assert _step(s) == {"dec0": 1, "short": 1}
    s.finish_requests(["dec0", "short"], s.requests["dec0"].status.FINISHED_ABORTED)
    assert _step(s) == {"long": 1024}


def test_long_hold_tokens_sets_what_is_long(model_config, monkeypatch, clock):
    s, h = _held(model_config, monkeypatch, clock, 1, long_tokens=2048)
    s.add_request(_req("long", 1500, h, 7, clock.t))
    assert _step(s) == {"dec0": 1, "long": 1023}


def test_more_decoders_keep_the_usual_hold(model_config, monkeypatch, clock):
    """Above HOLD_MIN_DECODERS the hold is the usual one: unpriced, decode-only."""
    s, h = _held(model_config, monkeypatch, clock, 3, long_tokens=512)
    s.add_request(_req("short", 300, h, 8, clock.t))
    assert _step(s) == {"dec0": 1, "dec1": 1, "dec2": 1}
    assert s._long_only_steps == 0
