# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Without ``--load-format megakernel`` the platform, the worker and the KV
budget take the stock path."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.sampling_params import SamplingParams

from vllm_torchtpu import utils
from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.runner import MegakernelModelRunner
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker import tpu_worker
from vllm_torchtpu.worker.tpu_worker import TPUWorker

from .megakernel_fakes import register, vllm_config

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _fake_family(monkeypatch):
    register(monkeypatch)


def test_the_platform_keeps_the_stock_sampling_checks(monkeypatch):
    assert backend.capabilities(vllm_config(load_format="auto")) is None
    monkeypatch.setattr(TpuPlatform, "_megakernel_capabilities", None)
    with pytest.raises(ValueError, match="JAX does not support per-request seed"):
        TpuPlatform.validate_request(None, SamplingParams(temperature=0.7, seed=3))
    # Parameters a megakernel program refuses are the stock sampler's to take.
    TpuPlatform.validate_request(
        None, SamplingParams(temperature=0.7, top_k=20, top_p=0.9, logprobs=1)
    )


@pytest.mark.parametrize(
    ("load_format", "runner"),
    [("auto", TPUModelRunner), ("megakernel", MegakernelModelRunner)],
)
def test_the_worker_builds_the_stock_runner(load_format, runner):
    config = vllm_config(load_format=load_format)
    assert tpu_worker._model_runner_class(config) is runner


@pytest.mark.parametrize("load_format", ["auto", "megakernel"])
def test_only_a_megakernel_runner_plans_the_kv_budget(monkeypatch, load_format):
    available = 7 * utils.GBYTES
    budget = utils.HbmBudget(total_limit=0, total_used=0, cap=0, available=available)
    monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
    worker = TPUWorker.__new__(TPUWorker)
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None, gpu_memory_utilization=0.9
    )
    worker.parallel_config = SimpleNamespace(
        data_parallel_size=1, enable_expert_parallel=False
    )
    worker.vllm_config = vllm_config(load_format=load_format)
    worker.devices = []
    worker.model_runner = MagicMock(spec=MegakernelModelRunner, max_num_tokens=1)
    worker.model_runner.plan_kv_cache.return_value = available // 2
    monkeypatch.setattr(
        TPUWorker, "_reserve_deepseek_v41_scale_companion", lambda self, b: b
    )

    got = worker.determine_available_memory()

    if load_format == "megakernel":
        assert got == available // 2
        worker.model_runner.plan_kv_cache.assert_called_once()
    else:
        assert got == available
        worker.model_runner.plan_kv_cache.assert_not_called()
