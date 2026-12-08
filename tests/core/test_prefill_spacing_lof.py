# SPDX-License-Identifier: Apache-2.0
"""PrefillSpacingScheduler longest-output-first prefill priority
(VLLM_TPU_PREFILL_LOF_TOKENS_PER_OUTPUT) on a real async vLLM scheduler over a
CPU KV cache.

The aged prefill key becomes uncached tokens left - W * max_tokens - aging *
seconds waited. The fake wall clock makes the aging term deterministic.
"""

import pytest
from vllm import SamplingParams
from vllm.v1.request import Request, RequestStatus

from tests.core.test_prefill_spacing_srpt import (  # noqa: F401
    T0,
    _build,
    _replay,
    clock,
    model_config,
)
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler

_KEY = "VLLM_TPU_PREFILL_LOF_TOKENS_PER_OUTPUT"


def _lof(model_config, monkeypatch, *, lof: float, srpt: bool = True, **kw):
    monkeypatch.setenv(_KEY, str(lof))
    return _build(model_config, monkeypatch, srpt=srpt, **kw)


def _req(
    rid: str, num_tokens: int, hasher, seed: int, arrival: float, max_tokens: int
) -> Request:
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    r = Request(rid, prompt, params, None, block_hasher=hasher)
    r.arrival_time = arrival
    return r


def test_env_default_off_and_skip_compile_cache(monkeypatch):
    monkeypatch.delenv(_KEY, raising=False)
    assert envs.VLLM_TPU_PREFILL_LOF_TOKENS_PER_OUTPUT == 0.0
    assert _KEY in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert _KEY not in tpu_compiler._tpu_compile_env_factors()


@pytest.mark.parametrize(("srpt", "lof", "aged"), [(False, 0.0, False),
                                                    (False, 2.0, True),
                                                    (True, 0.0, True)])
def test_lof_turns_on_aged_key(model_config, monkeypatch, srpt, lof, aged):
    s, _ = _lof(model_config, monkeypatch, lof=lof, srpt=srpt)
    assert s.lof == lof
    assert s.srpt is aged


def test_equal_max_tokens_matches_srpt(model_config, monkeypatch, clock):
    """Every request asks for 8 tokens: LOF shifts all keys by the same 8,
    so the schedule is the SRPT one."""
    monkeypatch.setenv(_KEY, "0")
    srpt = _replay(model_config, monkeypatch, clock, srpt=True, aging=10.0)
    clock.t = T0
    monkeypatch.setenv(_KEY, "1")
    lof = _replay(model_config, monkeypatch, clock, srpt=True, aging=10.0)
    assert lof == srpt


@pytest.mark.parametrize(("lof", "first"), [(0.0, "short_out"), (1.0, "long_out")])
def test_waiting_window_longest_output_first(
    model_config, monkeypatch, clock, lof, first
):
    """Keys with W=1: short_out 16 - 8 = 8, long_out 32 - 64 = -32. Off, the
    shorter prompt goes first; with LOF the longer output does."""
    s, h = _lof(
        model_config, monkeypatch, lof=lof, aging=1.0, max_num_batched_tokens=16
    )
    s.add_request(_req("short_out", 16, h, 1, T0, max_tokens=8))
    s.add_request(_req("long_out", 32, h, 2, T0, max_tokens=64))
    assert s.schedule().num_scheduled_tokens == {first: 16}


def test_lof_without_srpt_flag(model_config, monkeypatch, clock):
    """LOF alone (SRPT env off) still orders by output length."""
    s, h = _lof(
        model_config,
        monkeypatch,
        lof=1.0,
        srpt=False,
        aging=1.0,
        max_num_batched_tokens=16,
    )
    s.add_request(_req("short_out", 16, h, 1, T0, max_tokens=8))
    s.add_request(_req("long_out", 32, h, 2, T0, max_tokens=64))
    assert s.schedule().num_scheduled_tokens == {"long_out": 16}


def test_short_output_not_starved(model_config, monkeypatch, clock):
    """Four fresh long-output prompts (16 tokens, max 40: key -24) fill the
    64-token budget every step. The short-output one (16 tokens, max 8: key
    8 - 10 * wait) runs once its key drops below -24: after 3.2 s, i.e. step
    ~32 at 0.1 s/step."""
    s, h = _lof(
        model_config, monkeypatch, lof=1.0, aging=10.0, max_num_batched_tokens=64
    )
    s.add_request(_req("short", 16, h, 1, T0, max_tokens=8))
    ran_at = None
    for step in range(60):
        for j in range(4):
            s.add_request(
                _req(f"l{step}_{j}", 16, h, 1000 + 4 * step + j, clock.t, 40)
            )
        out = s.schedule().num_scheduled_tokens
        if "short" in out:
            ran_at = step
            break
        assert len(out) == 4
        s.finish_requests(list(out), RequestStatus.FINISHED_ABORTED)
        clock.t += 0.1
    assert ran_at is not None
    assert 31 <= ran_at <= 34


def test_short_output_starves_without_aging(model_config, monkeypatch, clock):
    """Control for the test above: with aging 0 nothing bounds the wait."""
    s, h = _lof(
        model_config, monkeypatch, lof=1.0, aging=0.0, max_num_batched_tokens=64
    )
    s.add_request(_req("short", 16, h, 1, T0, max_tokens=8))
    for step in range(40):
        for j in range(4):
            s.add_request(
                _req(f"l{step}_{j}", 16, h, 1000 + 4 * step + j, clock.t, 40)
            )
        out = s.schedule().num_scheduled_tokens
        assert "short" not in out
        s.finish_requests(list(out), RequestStatus.FINISHED_ABORTED)
        clock.t += 0.1


def test_running_chunks_ordered_by_output(model_config, monkeypatch, clock):
    """Two 48-token prompts, aging 0. Off, the older goes first (tie on tokens);
    with LOF the one asking for 64 tokens leads the waiting window and then
    the running chunks (32 - 64 < 40 - 8)."""

    def run(lof):
        s, h = _lof(
            model_config,
            monkeypatch,
            lof=lof,
            aging=0.0,
            max_num_batched_tokens=24,
            long_prefill_token_threshold=16,
        )
        s.add_request(_req("a", 48, h, 1, T0 - 1, max_tokens=8))
        s.add_request(_req("b", 48, h, 2, T0, max_tokens=64))
        return s.schedule().num_scheduled_tokens, s.schedule().num_scheduled_tokens

    first_off, _ = run(0.0)
    assert first_off == {"a": 16, "b": 8}
    first_on, second_on = run(1.0)
    assert first_on == {"b": 16, "a": 8}
    assert list(second_on) == ["b", "a"]
    assert second_on == {"b": 16, "a": 8}


@pytest.mark.parametrize(("lof", "big_tokens"), [(0.0, 48), (1.0, 8)])
def test_reserve_follows_output_key(model_config, monkeypatch, clock, lof, big_tokens):
    """A running chunk (48 left, max 8: key 40) leaves budget to a fresh
    waiting prompt only if it ranks ahead: off, 56 tokens > 48 left, no
    reserve; with LOF its key 56 - 128 = -72 wins and the chunk is cut."""
    s, h = _lof(
        model_config,
        monkeypatch,
        lof=lof,
        aging=0.0,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=0,
    )
    s.add_request(_req("big", 112, h, 1, T0, max_tokens=8))
    assert s.schedule().num_scheduled_tokens == {"big": 64}
    s.add_request(_req("lo", 56, h, 2, T0, max_tokens=128))
    out = s.schedule().num_scheduled_tokens
    assert out.get("big", 0) == big_tokens
    if lof:
        assert out["lo"] == 56


@pytest.mark.parametrize(
    ("lof", "expected"), [(0.0, {"dec", "a"}), (1.0, {"dec", "b"})]
)
def test_priced_hold_fits_in_output_order(
    model_config, monkeypatch, clock, lof, expected
):
    """TPOT-priced hold (c16's path) runs whole prefills that fit the 32-token
    bin in scheduler order; a (16, max 8) and b (24, max 64) do not both fit.
    Off the shorter prompt runs; with LOF the longer output does."""
    s, h = _lof(
        model_config, monkeypatch, lof=lof, aging=0.0, max_num_batched_tokens=64
    )
    s.add_request(_req("dec", 16, h, 1, T0, max_tokens=8))
    s.schedule()
    s.add_request(_req("a", 16, h, 2, T0, max_tokens=8))
    s.add_request(_req("b", 24, h, 3, T0, max_tokens=64))
    s.tpot_target_s = 0.02
    s.priced = True
    monkeypatch.setattr(s, "_hold_for_tpot", lambda decoders, queue: True)
    monkeypatch.setattr(s, "_fit_tokens", lambda: 32)
    assert set(s.schedule().num_scheduled_tokens) == expected


@pytest.mark.parametrize("lof", [0.0, 1.0])
def test_spacing_debt_still_defers_all_prefill(model_config, monkeypatch, clock, lof):
    """LOF picks which prefill runs, never whether."""
    s, h = _lof(
        model_config,
        monkeypatch,
        lof=lof,
        aging=0.0,
        spacing_frac=0.7,
        max_num_batched_tokens=64,
    )
    s.add_request(_req("dec", 16, h, 1, T0, max_tokens=8))
    s.schedule()
    s.add_request(_req("b", 24, h, 3, T0, max_tokens=64))
    s._debt_s = 1.0
    assert set(s.schedule().num_scheduled_tokens) == {"dec"}
