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
"""PrefillSpacingScheduler long-prompt lane (VLLM_TPU_PREFILL_LONG_LANE_TOKENS /
_LONG_LANE_CADENCE) on a real async vLLM scheduler over a CPU KV cache, with
the fake wall clock of the SRPT tests. Budget 64 tokens per step; a decoding
request takes 1 of them."""

import pytest

from tests.core.test_prefill_spacing_cadence import _req, _sched, _step
from tests.core.test_prefill_spacing_srpt import clock, model_config  # noqa: F401
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler

_KEYS = ("VLLM_TPU_PREFILL_LONG_LANE_TOKENS", "VLLM_TPU_PREFILL_LONG_LANE_CADENCE")


def _lane(model_config, monkeypatch, clock, tokens=100, lane_cadence=2, **kw):
    """One decoding request ("dec"); prompts with >= ``tokens`` uncached
    tokens left are in the lane."""
    monkeypatch.setenv(_KEYS[0], str(tokens))
    monkeypatch.setenv(_KEYS[1], str(lane_cadence))
    s, h = _sched(model_config, monkeypatch, **kw)
    s.add_request(_req("dec", 16, h, 1, clock.t))
    assert _step(s) == {"dec": 16}
    return s, h


def test_envs_default_off_and_skip_compile_cache(monkeypatch):
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
        assert k in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert k not in tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_PREFILL_LONG_LANE_TOKENS == 0
    assert envs.VLLM_TPU_PREFILL_LONG_LANE_CADENCE == 0.0


def test_lane_waits_after_its_chunk(model_config, monkeypatch, clock):
    """A 63-token lane chunk owes ceil(2 * 63 / 64) = 2 steps; once fewer than
    100 tokens are left the prompt is out of the lane and chunks freely."""
    s, h = _lane(model_config, monkeypatch, clock)
    s.add_request(_req("long", 200, h, 2, clock.t))
    pattern = [set(_step(s)) for _ in range(5)]
    assert pattern == [
        {"dec", "long"},
        {"dec"},
        {"dec"},
        {"dec", "long"},
        {"dec", "long"},
    ]
    assert s._long_hold_steps == 3  # the lane waits after the 4th step too


def test_short_prompt_runs_while_the_lane_waits(model_config, monkeypatch, clock):
    s, h = _lane(model_config, monkeypatch, clock)
    s.add_request(_req("long", 200, h, 2, clock.t))
    assert set(_step(s)) == {"dec", "long"}
    s.add_request(_req("short", 16, h, 3, clock.t))
    assert _step(s) == {"dec": 1, "short": 16}
    assert _step(s) == {"dec": 1, "short": 1}


def test_waiting_long_prompt_is_skipped_not_a_stop(model_config, monkeypatch, clock):
    """A lane prompt that sorts first in the waiting queue is skipped while the
    lane waits; the shorter prompt behind it still starts."""
    s, h = _lane(model_config, monkeypatch, clock)
    s.add_request(_req("long", 200, h, 2, clock.t))
    assert set(_step(s)) == {"dec", "long"}
    s.add_request(_req("long2", 300, h, 3, clock.t - 5.0))
    s.add_request(_req("short", 16, h, 4, clock.t))
    out = _step(s)
    assert "long2" not in out and out["short"] == 16


def test_lane_free_while_nothing_decodes(model_config, monkeypatch, clock):
    monkeypatch.setenv(_KEYS[0], "100")
    monkeypatch.setenv(_KEYS[1], "8")
    s, h = _sched(model_config, monkeypatch)
    s.add_request(_req("long", 192, h, 1, clock.t))
    assert [_step(s) for _ in range(3)] == [{"long": 64}] * 3
    assert s._long_hold_steps == 0


def test_lane_wait_scales_with_decoders(model_config, monkeypatch, clock):
    """Reference 1 decoder: with "dec" and "dec2" decoding the 2 steps owed
    become 4."""
    monkeypatch.setenv("VLLM_TPU_PREFILL_CADENCE_REF_DECODERS", "1")
    s, h = _lane(model_config, monkeypatch, clock)
    s.add_request(_req("dec2", 16, h, 5, clock.t))
    assert _step(s) == {"dec": 1, "dec2": 16}
    s.add_request(_req("long", 300, h, 2, clock.t))
    assert set(_step(s)) == {"dec", "dec2", "long"}
    held = 0
    while set(_step(s)) == {"dec", "dec2"}:
        held += 1
    assert held == 4


@pytest.mark.parametrize("tokens", [0, 1000])
def test_lane_off_or_above_every_prompt_changes_nothing(
    model_config, monkeypatch, clock, tokens
):
    s, h = _lane(model_config, monkeypatch, clock, tokens=tokens)
    s.add_request(_req("long", 200, h, 2, clock.t))
    assert [set(_step(s)) for _ in range(4)] == [{"dec", "long"}] * 4


def test_held_chunk_is_not_counted_starved(model_config, monkeypatch, clock):
    """Steps the lane holds a chunk do not count toward the SRPT starvation
    bound, so the chunk is still cut for shorter prompts once it runs."""
    s, h = _lane(model_config, monkeypatch, clock, lane_cadence=8)
    s.add_request(_req("long", 300, h, 2, clock.t))
    assert set(_step(s)) == {"dec", "long"}
    for _ in range(4):
        assert set(_step(s)) == {"dec"}
    assert "long" not in s._starved
