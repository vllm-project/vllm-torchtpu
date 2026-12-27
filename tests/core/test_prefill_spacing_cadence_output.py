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
"""PrefillSpacingScheduler decoder-scaled cadence weighted by output length
(VLLM_TPU_PREFILL_CADENCE_OUTPUT_TOKENS / _OUTPUT_MIN_WEIGHT / _MAX_WEIGHT)
on a real async vLLM scheduler over a CPU KV cache. Budget 64 tokens per step;
a decoding request takes 1 of them."""

import pytest
from vllm.v1.request import RequestStatus

from tests.core.test_prefill_spacing_cadence import _req, _sched, _step
from tests.core.test_prefill_spacing_srpt import clock, model_config  # noqa: F401
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler

_KEYS = (
    "VLLM_TPU_PREFILL_CADENCE_OUTPUT_TOKENS",
    "VLLM_TPU_PREFILL_CADENCE_OUTPUT_MIN_WEIGHT",
    "VLLM_TPU_PREFILL_CADENCE_OUTPUT_MAX_WEIGHT",
)


def _decoders(
    model_config, monkeypatch, clock, max_tokens, *, output_tokens, ref=1, **kw
):
    """One decoding request per entry of ``max_tokens``, cadence 2 at
    reference ``ref``, nothing owed."""
    monkeypatch.setenv("VLLM_TPU_PREFILL_CADENCE_REF_DECODERS", str(ref))
    monkeypatch.setenv(_KEYS[0], str(output_tokens))
    s, h = _sched(model_config, monkeypatch, cadence=2, **kw)
    for i, m in enumerate(max_tokens):
        s.add_request(_req(f"dec{i}", 16, h, 1 + i, clock.t, max_tokens=m))
    assert _step(s) == {f"dec{i}": 16 for i in range(len(max_tokens))}
    s._cadence_left, s._cadence_base = 0, 0.0
    return s, h


def _held_after_chunk(s, h, clock):
    """Decode-only steps after the first chunk of a long prompt."""
    s.add_request(_req("long", 300, h, 9, clock.t))
    first = set(_step(s))
    assert "long" in first
    held = 0
    while "long" not in _step(s):
        held += 1
    return held


def test_envs_default_off_and_skip_compile_cache(monkeypatch):
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
        assert k in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        assert k not in tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_PREFILL_CADENCE_OUTPUT_TOKENS == 0
    assert envs.VLLM_TPU_PREFILL_CADENCE_OUTPUT_MIN_WEIGHT == 0.1
    assert envs.VLLM_TPU_PREFILL_CADENCE_OUTPUT_MAX_WEIGHT == 3.0


@pytest.mark.parametrize(
    "max_tokens, output_tokens, held",
    [
        # Off: two decoders at reference 1 owe ceil(2 * 62 / 64 * 2) = 4.
        ((100, 100), 0, 4),
        # 50 / 100 = 0.5 each: ceil(2 * 62 / 64 * 1) = 2.
        ((100, 100), 50, 2),
        # 200 / 100 = 2 each: ceil(2 * 62 / 64 * 4) = 8.
        ((100, 100), 200, 8),
        # Short and long outputs: 100/50 + 100/400 = 2.25 -> ceil(4.36) = 5.
        ((50, 400), 100, 5),
    ],
)
def test_decoders_weighted_by_output(
    model_config, monkeypatch, clock, max_tokens, output_tokens, held
):
    s, h = _decoders(
        model_config, monkeypatch, clock, max_tokens, output_tokens=output_tokens
    )
    assert _held_after_chunk(s, h, clock) == held


def test_weights_clamped(model_config, monkeypatch, clock):
    """1000 / 20 = 50 is cut to the max weight 3 and 1000 / 50000 = 0.02 is
    raised to the min weight 0.5: 3.5 decoders -> ceil(2 * 62 / 64 * 3.5) = 7."""
    monkeypatch.setenv(_KEYS[1], "0.5")
    s, h = _decoders(model_config, monkeypatch, clock, (20, 50000), output_tokens=1000)
    assert s._scaled_decoders(list(s.running)) == pytest.approx(3.5)
    assert _held_after_chunk(s, h, clock) == 7


def test_reevaluated_as_short_output_finishes(model_config, monkeypatch, clock):
    """The weight of a finishing short output leaves the scale at once: 8 steps
    owed with weights 2 + 2 fall to ceil(2 * 62 / 64 * 2) = 4 once one ends."""
    s, h = _decoders(model_config, monkeypatch, clock, (100, 100), output_tokens=200)
    s.add_request(_req("long", 300, h, 9, clock.t))
    assert "long" in _step(s)
    for _ in range(4):
        assert "long" not in _step(s)
    s.finish_requests("dec1", RequestStatus.FINISHED_ABORTED)
    assert "long" in _step(s)


def test_lane_scales_with_weighted_decoders(model_config, monkeypatch, clock):
    """The long-prompt lane (2 steps per full step at reference 1) owes
    ceil(2 * 63 / 64 * 4) = 8 steps with two decoders weighted 2 each."""
    monkeypatch.setenv("VLLM_TPU_PREFILL_LONG_LANE_TOKENS", "100")
    monkeypatch.setenv("VLLM_TPU_PREFILL_LONG_LANE_CADENCE", "2")
    s, h = _decoders(model_config, monkeypatch, clock, (100, 100), output_tokens=200)
    s.cadence = 0
    s.add_request(_req("long", 300, h, 9, clock.t))
    assert "long" in _step(s)
    held = 0
    while "long" not in _step(s):
        held += 1
    assert held == 8


@pytest.mark.parametrize("lo, hi", [(0.0, 3.0), (2.0, 1.0)])
def test_bad_weights_refused(model_config, monkeypatch, clock, lo, hi):
    monkeypatch.setenv(_KEYS[1], str(lo))
    monkeypatch.setenv(_KEYS[2], str(hi))
    with pytest.raises(ValueError, match="OUTPUT_MIN_WEIGHT"):
        _decoders(model_config, monkeypatch, clock, (100,), output_tokens=100)


def test_without_reference_refused(model_config, monkeypatch, clock):
    monkeypatch.setenv("VLLM_TPU_PREFILL_CADENCE_REF_DECODERS", "0")
    monkeypatch.setenv(_KEYS[0], "100")
    with pytest.raises(ValueError, match="CADENCE_REF_DECODERS"):
        _sched(model_config, monkeypatch, cadence=2)
