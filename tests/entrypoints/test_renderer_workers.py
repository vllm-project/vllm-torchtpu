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
"""VLLM_TPU_RENDERER_NUM_WORKERS sizes the API server's renderer pool and
leaves ModelConfig.compute_hash(), part of the compile cache key, unchanged."""

import copy
import json
import pickle
from types import SimpleNamespace

import pytest
from vllm.config import ModelConfig

from vllm_torchtpu import patch_registry
from vllm_torchtpu.renderer_workers import (
    ORIG_ATTR,
    apply_renderer_num_workers,
    patch_model_config_hash,
)

pytestmark = pytest.mark.cpu_test

ENV = "VLLM_TPU_RENDERER_NUM_WORKERS"
STAMP = "_tpu_renderer_workers_hash_patch"


@pytest.fixture(autouse=True)
def upstream_compute_hash(monkeypatch):
    """Start each test from vLLM's compute_hash and restore it afterwards: the
    wrapper is installed on the class, process-wide."""
    monkeypatch.setattr(ModelConfig, "compute_hash", ModelConfig.compute_hash)
    monkeypatch.setattr(ModelConfig, STAMP, False, raising=False)
    monkeypatch.delenv(ENV, raising=False)
    return ModelConfig.compute_hash


def model_config(tmp_path) -> ModelConfig:
    """A real ModelConfig from a local config.json: nothing is downloaded."""
    model = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "num_key_value_heads": 4,
        "vocab_size": 256,
        "max_position_embeddings": 128,
    }
    (tmp_path / "config.json").write_text(json.dumps(model))
    return ModelConfig(
        model=str(tmp_path),
        dtype="bfloat16",
        max_model_len=128,
        skip_tokenizer_init=True,
    )


@pytest.mark.parametrize("value", [None, "0"])
def test_default_is_a_no_op(monkeypatch, upstream_compute_hash, value):
    if value is not None:
        monkeypatch.setenv(ENV, value)
    config = SimpleNamespace(renderer_num_workers=3)
    apply_renderer_num_workers(config)
    assert config.renderer_num_workers == 3
    assert not hasattr(config, ORIG_ATTR)
    assert patch_model_config_hash() is False
    assert ModelConfig.compute_hash is upstream_compute_hash
    assert getattr(ModelConfig, STAMP) is False


def test_positive_value_sets_the_pool_size(monkeypatch, upstream_compute_hash):
    monkeypatch.setenv(ENV, "4")
    config = SimpleNamespace(renderer_num_workers=1)
    apply_renderer_num_workers(config)
    assert config.renderer_num_workers == 4
    assert getattr(config, ORIG_ATTR) == 1
    assert ModelConfig.compute_hash is not upstream_compute_hash
    # Idempotent: a second install keeps the one wrapper.
    wrapper = ModelConfig.compute_hash
    assert patch_model_config_hash() is True
    assert ModelConfig.compute_hash is wrapper


def test_recorded_value_is_the_first_one_replaced(monkeypatch):
    monkeypatch.setenv(ENV, "2")
    config = SimpleNamespace(renderer_num_workers=1)
    apply_renderer_num_workers(config)
    config.renderer_num_workers = 5
    apply_renderer_num_workers(config)
    assert config.renderer_num_workers == 2
    assert getattr(config, ORIG_ATTR) == 1


def test_negative_value_raises(monkeypatch):
    monkeypatch.setenv(ENV, "-1")
    config = SimpleNamespace(renderer_num_workers=1)
    with pytest.raises(ValueError, match=ENV):
        apply_renderer_num_workers(config)
    assert config.renderer_num_workers == 1


def test_no_model_config(monkeypatch):
    monkeypatch.setenv(ENV, "4")
    apply_renderer_num_workers(None)


@pytest.mark.parametrize(
    ("workers", "runner_type", "cache_gb", "raises"),
    [
        ("2", "pooling", 4.0, True),
        ("2", "pooling", 0.0, False),
        ("2", "generate", 4.0, False),
        ("1", "pooling", 4.0, False),
    ],
)
def test_pooling_with_the_mm_processor_cache(
    monkeypatch, workers, runner_type, cache_gb, raises
):
    """vLLM's own check, repeated for the overridden value: the multimodal
    processor cache is not thread-safe, and pooling preprocessing runs on
    the renderer workers."""
    monkeypatch.setenv(ENV, workers)
    config = SimpleNamespace(
        renderer_num_workers=3,
        runner_type=runner_type,
        multimodal_config=SimpleNamespace(mm_processor_cache_gb=cache_gb),
    )
    if raises:
        with pytest.raises(ValueError, match="mm-processor-cache-gb"):
            apply_renderer_num_workers(config)
        assert config.renderer_num_workers == 3
    else:
        apply_renderer_num_workers(config)
        assert config.renderer_num_workers == int(workers)


def test_override_keeps_the_model_config_hash(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, "2")
    config = model_config(tmp_path)
    before = config.compute_hash()
    # The premise: vLLM hashes the pool size, so a bare override changes it.
    bare = copy.copy(config)
    bare.renderer_num_workers = 2
    assert bare.compute_hash() != before

    apply_renderer_num_workers(config)
    assert config.renderer_num_workers == 2
    assert config.compute_hash() == before
    # Workers receive the config pickled and hash it there.
    assert pickle.loads(pickle.dumps(config)).compute_hash() == before
    # Only a recorded override is undone, and other fields still count.
    assert bare.compute_hash() != before
    config.max_model_len = 64
    assert config.compute_hash() != before


def test_every_process_installs_the_hash_patch():
    """Workers never rerun the platform hook that applies the override, so
    the registry installs the wrapper at worker initialization too."""
    target = "vllm_torchtpu.renderer_workers:patch_model_config_hash"
    patch = next(p for p in patch_registry.PATCHES if p.target == target)
    assert {"platform_activation", "worker_init"} <= set(patch.stages)


def test_env_is_ignored_by_compile_cache_factors(monkeypatch):
    from vllm_torchtpu.compilation.tpu_compiler import (
        _TPU_COMPILE_ENV_IGNORED,
        _tpu_compile_env_factors,
    )

    monkeypatch.setenv(ENV, "2")
    assert ENV in _TPU_COMPILE_ENV_IGNORED
    assert ENV not in _tpu_compile_env_factors()
