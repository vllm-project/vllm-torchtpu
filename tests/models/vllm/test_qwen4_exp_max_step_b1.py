# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_QWEN4_MAX_STEP_TOKENS: the token budget the model admits."""

import pytest

from tests.models.vllm.test_qwen4_exp_parallel import config
from vllm_torchtpu.models.vllm.qwen4_exp.config import validate_config


@pytest.mark.parametrize("tokens", [8193, 12800, 16384])
def test_default_cap_refuses_steps_above_8192(monkeypatch, tokens):
    monkeypatch.delenv("VLLM_TPU_QWEN4_MAX_STEP_TOKENS", raising=False)
    cfg = config()
    cfg.scheduler_config.max_num_batched_tokens = tokens
    with pytest.raises(ValueError, match="step<=8192"):
        validate_config(cfg)


@pytest.mark.parametrize("tokens", [8192, 12800, 16000, 16384])
def test_raised_cap_admits_steps_up_to_it(monkeypatch, tokens):
    monkeypatch.setenv("VLLM_TPU_QWEN4_MAX_STEP_TOKENS", "16384")
    cfg = config()
    cfg.scheduler_config.max_num_batched_tokens = tokens
    validate_config(cfg)


def test_raised_cap_refuses_steps_above_it(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_QWEN4_MAX_STEP_TOKENS", "12800")
    cfg = config()
    cfg.scheduler_config.max_num_batched_tokens = 12801
    with pytest.raises(ValueError, match="step<=12800"):
        validate_config(cfg)


@pytest.mark.parametrize("cap", ["4096", "16385"])
def test_cap_outside_its_range_is_refused(monkeypatch, cap):
    monkeypatch.setenv("VLLM_TPU_QWEN4_MAX_STEP_TOKENS", cap)
    cfg = config()
    with pytest.raises(ValueError, match="VLLM_TPU_QWEN4_MAX_STEP_TOKENS"):
        validate_config(cfg)
