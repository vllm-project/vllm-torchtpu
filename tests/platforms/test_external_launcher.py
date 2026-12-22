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
"""Externally launched DP/TP cohorts keep their existing bootstrap."""

import json
import os
from pathlib import Path

import pytest
from vllm.config import (
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)


@pytest.mark.parametrize("rank", [0, 8, 16, 24])
def test_actual_config_keeps_external_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    """Verify external_launcher keeps its external bootstrap and executor backend."""
    from vllm_torchtpu.distributed import tpu_mp_multihost
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "vocab_size": 256,
                "max_position_embeddings": 2048,
                "dtype": "bfloat16",
            }
        )
    )
    bootstrap = {
        "RANK": str(rank),
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "32",
        "MASTER_ADDR": "192.0.2.1",
        "MASTER_PORT": "29001",
        "TORCH_TPU_TOPOLOGY": "2,2,4,2",
        "TORCH_TPU_XPROF_SESSION_ID": "external-cohort-test",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
            f"192.0.2.{host}:{18000 + core}"
            for host in range(1, 5)
            for core in range(8)
        ),
    }
    for name, value in bootstrap.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TPU_MULTIHOST_BACKEND", "mp")
    # Upstream disables multiprocessing for this executor. Keep that setting
    # local to this test when the surrounding process has not configured it.
    monkeypatch.setenv(
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1"),
    )

    def reject_preparation(*args, **kwargs):
        pytest.fail("An external launcher already prepared its rendezvous")

    monkeypatch.setattr(
        tpu_mp_multihost, "prepare_mp_multihost_env", reject_preparation
    )
    monkeypatch.setattr(
        tpu_mp_multihost, "prepare_mp_multihost_dp_env", reject_preparation
    )
    monkeypatch.setattr(TpuPlatform, "_prepare_singlehost_tpu_env", reject_preparation)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=128,
        ),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            data_parallel_size=4,
            distributed_executor_backend="external_launcher",
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            is_encoder_decoder=False,
            enable_chunked_prefill=False,
        ),
    )
    assert config.parallel_config.distributed_executor_backend == "external_launcher"
    assert config.parallel_config.world_size == 32
    assert config.parallel_config.data_parallel_rank == rank // 8
    assert (
        config.parallel_config.worker_cls == "vllm_torchtpu.worker.tpu_worker.TPUWorker"
    )
    assert {name: os.environ[name] for name in bootstrap} == bootstrap
