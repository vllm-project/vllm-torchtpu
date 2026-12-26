# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PREFILL_STEPS_IN_FLIGHT deepens the batch queue of prefill servers only."""

from types import SimpleNamespace

import pytest
from vllm.config import VllmConfig

from vllm_torchtpu.core import prefill_steps_in_flight


@pytest.mark.parametrize(
    ("steps", "async_scheduling", "role", "expected"),
    [
        ("2", True, "kv_producer", 2),
        ("3", True, "kv_producer", 3),
        ("3", False, "kv_producer", 1),
        ("3", True, "kv_consumer", 2),
        ("3", True, "kv_both", 2),
        ("3", True, None, 2),
    ],
)
def test_depth(monkeypatch, steps, async_scheduling, role, expected):
    monkeypatch.setenv("VLLM_TPU_PREFILL_STEPS_IN_FLIGHT", steps)
    # Restores the stock property after the test.
    monkeypatch.setattr(
        VllmConfig, "max_concurrent_batches", VllmConfig.max_concurrent_batches
    )
    prefill_steps_in_flight.install_if_enabled()
    kv = role and SimpleNamespace(
        is_kv_producer=role != "kv_consumer", is_kv_consumer=role != "kv_producer"
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        use_v2_model_runner=False,
        kv_transfer_config=kv,
    )
    assert VllmConfig.max_concurrent_batches.fget(config) == expected
