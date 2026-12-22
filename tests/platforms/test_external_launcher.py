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
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)


def _write_tiny_model(tmp_path: Path) -> Path:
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
    return tmp_path


def _make_vllm_config(
    model_dir: Path,
    *,
    tensor_parallel_size: int = 8,
    data_parallel_size: int = 4,
    pipeline_parallel_size: int = 1,
    nnodes: int = 1,
    additional_config: dict | None = None,
    load_format: str = "auto",
) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(
            model=str(model_dir),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=128,
        ),
        device_config=DeviceConfig(device="cpu"),
        load_config=LoadConfig(load_format=load_format),
        parallel_config=ParallelConfig(
            tensor_parallel_size=tensor_parallel_size,
            data_parallel_size=data_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            nnodes=nnodes,
            distributed_executor_backend="external_launcher",
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=1,
            is_encoder_decoder=False,
            enable_chunked_prefill=False,
            async_scheduling=False,
        ),
        additional_config=additional_config or {},
    )


@pytest.mark.parametrize("rank", [0, 8, 16, 24])
def test_actual_config_keeps_external_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    """Verify external_launcher keeps its external bootstrap and executor backend."""
    from vllm_torchtpu.distributed import tpu_mp_multihost
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    model_dir = _write_tiny_model(tmp_path)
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
    config = _make_vllm_config(model_dir)
    assert config.parallel_config.distributed_executor_backend == "external_launcher"
    assert config.parallel_config.world_size == 32
    assert config.parallel_config.data_parallel_rank == rank // 8
    assert config.parallel_config.data_parallel_index == rank // 8
    assert (
        config.parallel_config.worker_cls == "vllm_torchtpu.worker.tpu_worker.TPUWorker"
    )
    assert {name: os.environ[name] for name in bootstrap} == bootstrap


def test_external_launcher_rejects_ray_multihost_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """external_launcher fails fast when combined with TPU_MULTIHOST_BACKEND=ray."""
    model_dir = _write_tiny_model(tmp_path)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("TPU_MULTIHOST_BACKEND", "ray")
    monkeypatch.setenv(
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1"),
    )
    with pytest.raises(NotImplementedError, match="TPU_MULTIHOST_BACKEND=ray"):
        _make_vllm_config(model_dir, tensor_parallel_size=1, data_parallel_size=1)


def test_external_launcher_rejects_pp_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """external_launcher fails fast when combined with pp_slices."""
    model_dir = _write_tiny_model(tmp_path)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
    monkeypatch.setenv(
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1"),
    )
    with pytest.raises(NotImplementedError, match="pp_slices"):
        _make_vllm_config(
            model_dir,
            tensor_parallel_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=4,
            nnodes=2,
            additional_config={"pp_slices": 2},
        )


def test_external_launcher_skips_pre_worker_runai_memory_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """external_launcher defers Run:AI cap to worker load and resolves from
    LOCAL_WORLD_SIZE without double-multiplying dp_size."""
    from vllm_torchtpu.model_loader_patches import (
        TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY,
        _default_runai_memory_limit,
        _resolve_auto_runai_memory_limit,
    )

    model_dir = _write_tiny_model(tmp_path)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
    monkeypatch.delenv("RUNAI_STREAMER_MEMORY_LIMIT", raising=False)
    monkeypatch.setenv(
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1"),
    )
    # 4 hosts x 8 cores (world_size=32): driver defers, worker caps for 8 local ranks.
    config = _make_vllm_config(
        model_dir,
        tensor_parallel_size=8,
        data_parallel_size=4,
        load_format="runai_streamer",
    )
    assert TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY not in config.additional_config
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert _resolve_auto_runai_memory_limit(config) == _default_runai_memory_limit(8)

    # Small job (DP=2 x TP=2 = 4) must clamp by job_ranks=4 (not 4 * 2 = 8).
    small_config = _make_vllm_config(
        model_dir,
        tensor_parallel_size=2,
        data_parallel_size=2,
        load_format="runai_streamer",
    )
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert _resolve_auto_runai_memory_limit(
        small_config
    ) == _default_runai_memory_limit(4)
