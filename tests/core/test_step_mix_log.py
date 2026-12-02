# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_STEP_MIX_LOG: PrefillSpacingScheduler's per-step prefill-mix log
(host only), as `step_mix` sums and as STEP_MIX lines of a real scheduler."""

import logging

import pytest
from vllm import SamplingParams
from vllm.v1.request import Request

from tests.core.test_prefill_spacing_srpt import (  # noqa: F401
    _build,
    clock,
    model_config,
)
from vllm_torchtpu.core.prefill_spacing_scheduler import step_mix


def test_step_mix_repeat_cached_tails():
    seen = {}
    # a: first chunk after a 100-token prefix hit; b: a short new prompt.
    m = step_mix([("a", 100, 64), ("b", 0, 8)], seen, num_decode=3, tail_tokens=16)
    assert (m.reqs, m.tokens, m.ctx, m.repeat, m.cached) == (2, 72, 172, 0, 100)
    assert (m.tails, m.tail_ctx, m.num_decode) == (1, 8, 3)
    assert seen == {"a": 164, "b": 8}
    # a's second chunk re-covers its 164 tokens.
    m = step_mix([("a", 164, 10)], seen, num_decode=0, tail_tokens=16)
    assert (m.ctx, m.repeat, m.cached, m.tails, m.tail_ctx) == (174, 164, 0, 1, 174)
    assert "174:10:164" in str(m)
    # A preempted request recomputed from 0 repeats at most its new context.
    m = step_mix([("a", 0, 50)], seen, num_decode=0, tail_tokens=16)
    assert (m.ctx, m.repeat) == (50, 50)


def _req(rid, num_tokens, hasher, seed):
    params = SamplingParams(max_tokens=4, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(num_tokens)]
    return Request(rid, prompt, params, None, block_hasher=hasher)


def _lines(caplog, prefix):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


@pytest.mark.parametrize("on", [0, 1])
def test_scheduler_logs_chunks(model_config, monkeypatch, clock, caplog, on):
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_LOG", str(on))
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_TAIL_TOKENS", "32")
    s, h = _build(model_config, monkeypatch, srpt=False, max_num_batched_tokens=64)
    s.add_request(_req("long", 100, h, 1))
    caplog.set_level(logging.INFO)
    out1 = s.schedule()
    out2 = s.schedule()
    assert dict(out1.num_scheduled_tokens) == {"long": 64}
    assert dict(out2.num_scheduled_tokens) == {"long": 36}
    lines = _lines(caplog, "STEP_MIX ")
    if not on:
        assert lines == []
        return
    assert len(lines) == 2
    assert "pf_reqs=1 pf_tok=64 ctx=64 repeat=0 cached_first=0 tails=0" in lines[0]
    assert "pf_reqs=1 pf_tok=36 ctx=100 repeat=64 cached_first=0 tails=0" in lines[1]
    # the prompt is done: the request leaves the map
    assert "long" not in s._mix_seen


def test_min_tokens_filters(model_config, monkeypatch, clock, caplog):
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_LOG", "50")
    s, h = _build(model_config, monkeypatch, srpt=False, max_num_batched_tokens=64)
    s.add_request(_req("long", 100, h, 1))
    caplog.set_level(logging.INFO)
    s.schedule()
    s.schedule()  # 36 tokens < 50: not logged
    lines = _lines(caplog, "STEP_MIX ")
    assert len(lines) == 1 and "pf_tok=64" in lines[0]


def test_file_sink(model_config, monkeypatch, clock, tmp_path):
    import json

    path = tmp_path / "step_mix.jsonl"
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_LOG", "1")
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_FILE", str(path))
    s, h = _build(model_config, monkeypatch, srpt=False, max_num_batched_tokens=64)
    s.add_request(_req("long", 100, h, 1))
    s.schedule()
    s.schedule()
    assert not path.exists()  # batched
    s.shutdown()
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    assert [(r["pf_tok"], r["ctx"], r["repeat"]) for r in recs] == [(64, 64, 0), (36, 100, 64)]
    assert recs[1]["reqs"] == [[100, 36, 64]]


def test_file_sink_bad_path_does_not_raise(model_config, monkeypatch, clock, tmp_path):
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_LOG", "1")
    monkeypatch.setenv("VLLM_TPU_STEP_MIX_FILE", str(tmp_path / "no" / "dir" / "x.jsonl"))
    s, h = _build(model_config, monkeypatch, srpt=False, max_num_batched_tokens=64)
    s.add_request(_req("long", 100, h, 1))
    s.schedule()
    s.shutdown()
    assert s._mix_sink.failed
