# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_ENVS_FREEZE: frozen knob reads equal the lazy reads they replace."""

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.core import envs_freeze


@pytest.fixture
def thawed():
    """Removes the module attributes a freeze sets, so later tests read lazily."""
    yield
    for name in envs.environment_variables:
        envs.__dict__.pop(name, None)


def test_frozen_values_equal_lazy_reads(monkeypatch, thawed):
    monkeypatch.setenv("VLLM_TPU_HOST_PHASES", "200")
    monkeypatch.setenv("VLLM_TPU_GLUE_FOLD", "1")
    monkeypatch.setenv("VLLM_TPU_CPU_PIN", "slice")
    lazy = {name: getattr(envs, name) for name in envs.environment_variables if name != "VLLM_TPU_DECHOST_SPIN_US"}
    frozen, left = envs.freeze_envs()
    assert frozen + left == len(envs.environment_variables)
    for name, value in lazy.items():
        assert getattr(envs, name) == value, name
    assert envs.__dict__["VLLM_TPU_HOST_PHASES"] == 200


def test_frozen_read_ignores_later_environ(monkeypatch, thawed):
    monkeypatch.setenv("VLLM_TPU_HOST_PHASES", "200")
    envs.freeze_envs()
    monkeypatch.setenv("VLLM_TPU_HOST_PHASES", "7")
    assert envs.VLLM_TPU_HOST_PHASES == 200


def test_raising_knob_stays_lazy(monkeypatch, thawed):
    monkeypatch.setenv("VLLM_TPU_DECHOST_SPIN_US", "-1")
    frozen, left = envs.freeze_envs()
    assert left >= 1
    assert "VLLM_TPU_DECHOST_SPIN_US" not in envs.__dict__
    with pytest.raises(ValueError):
        envs.VLLM_TPU_DECHOST_SPIN_US
    monkeypatch.setenv("VLLM_TPU_DECHOST_SPIN_US", "5")
    assert envs.VLLM_TPU_DECHOST_SPIN_US == 5


def test_freeze_is_off_by_default(monkeypatch, thawed):
    monkeypatch.delenv("VLLM_TPU_ENVS_FREEZE", raising=False)
    envs_freeze.freeze("test")
    assert "VLLM_TPU_HOST_PHASES" not in envs.__dict__
    monkeypatch.setenv("VLLM_TPU_ENVS_FREEZE", "1")
    envs_freeze.freeze("test")
    assert "VLLM_TPU_HOST_PHASES" in envs.__dict__
