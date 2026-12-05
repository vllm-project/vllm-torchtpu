# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The platform on the megakernel backend: requests may use only the
sampling parameters the program declares."""

from types import SimpleNamespace

import pytest
from vllm.sampling_params import SamplingParams

from vllm_torchtpu.megakernel.program import Capabilities
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("params", "refused"),
    [
        ({"temperature": 0.0}, None),
        ({"temperature": 0.8}, "temperature"),
        ({"temperature": 0.0, "logprobs": 1}, "logprobs"),
        ({"temperature": 0.0, "min_tokens": 2}, "min_tokens"),
        ({"temperature": 0.0, "seed": 3}, None),  # greedy: the seed is moot
        ({"temperature": 0.8, "top_k": 20}, "top_k"),
        ({"temperature": 0.0, "structured_outputs": {"json": {}}}, "structured"),
    ],
)
def test_a_greedy_program_refuses_what_it_does_not_sample(monkeypatch, params, refused):
    greedy = Capabilities(sampling=frozenset(), speculation=None)
    monkeypatch.setattr(TpuPlatform, "_megakernel_capabilities", greedy)
    request = SamplingParams(**params)
    if refused is None:
        TpuPlatform.validate_request(None, request)
        return
    with pytest.raises(ValueError, match=f"does not support {refused}"):
        TpuPlatform.validate_request(None, request)


def test_a_sampling_program_takes_its_parameters(monkeypatch):
    sampling = Capabilities(
        sampling=frozenset({"temperature", "seed"}), speculation=None
    )
    monkeypatch.setattr(TpuPlatform, "_megakernel_capabilities", sampling)
    TpuPlatform.validate_request(None, SamplingParams(temperature=0.7, seed=1))


def test_a_temperature_program_without_seeds_refuses_them(monkeypatch):
    sampled = Capabilities(sampling=frozenset({"temperature"}), speculation=None)
    monkeypatch.setattr(TpuPlatform, "_megakernel_capabilities", sampled)
    with pytest.raises(ValueError, match="does not support seed"):
        TpuPlatform.validate_request(None, SamplingParams(temperature=0.7, seed=3))


@pytest.mark.parametrize(
    ("params", "refused"),
    [
        ({"temperature": 1.0}, None),
        ({"temperature": 0.7, "seed": 3}, None),
        ({"temperature": 1.0, "top_p": 0.9}, "top_p"),
        ({"temperature": 1.0, "top_k": 20}, "top_k"),
        ({"temperature": 1.0, "min_p": 0.1}, "min_p"),
    ],
)
def test_the_dsv41_program_samples_temperature_and_seeds(monkeypatch, params, refused):
    from vllm_torchtpu.megakernel.deepseek_v41 import program

    monkeypatch.setattr(program, "check", lambda config: None)
    capabilities = program.FAMILY.capabilities(SimpleNamespace(loader_options={}))
    monkeypatch.setattr(TpuPlatform, "_megakernel_capabilities", capabilities)
    request = SamplingParams(**params)
    if refused is None:
        TpuPlatform.validate_request(None, request)
        return
    with pytest.raises(ValueError, match=f"does not support {refused}"):
        TpuPlatform.validate_request(None, request)


@pytest.mark.parametrize("method", ["dspark", None])
def test_the_dsv41_prefill_runs_with_or_without_dspark(monkeypatch, method):
    from vllm_torchtpu.megakernel.deepseek_v41 import program

    monkeypatch.setattr(program, "check", lambda config: None)
    config = SimpleNamespace(
        loader_options={"prefill": True}, speculative_method=method
    )
    assert program.FAMILY.capabilities(config).prefills
