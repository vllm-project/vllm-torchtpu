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
"""A model directory registers a --kv-cache-dtype for its architectures."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import kv_cache_dtypes
from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr(kv_cache_dtypes, "_REGISTERED", {})
    saved = dict(attention.TPU_STR_DTYPE_TO_TORCH_DTYPE)
    yield
    attention.TPU_STR_DTYPE_TO_TORCH_DTYPE.clear()
    attention.TPU_STR_DTYPE_TO_TORCH_DTYPE.update(saved)


def test_unregistered_dtype_is_unsupported():
    cfg = SimpleNamespace(architectures=["ArchA"])
    assert not TpuPlatform.is_kv_cache_dtype_supported("int4_x", cfg)
    assert "int4_x" not in attention.TPU_STR_DTYPE_TO_TORCH_DTYPE


def test_registered_dtype_only_for_its_architectures():
    kv_cache_dtypes.register_model_kv_cache_dtype("int4_x", "float8_e4m3fn", "ArchA")
    assert TpuPlatform.is_kv_cache_dtype_supported(
        "int4_x", SimpleNamespace(architectures=["ArchA"])
    )
    assert not TpuPlatform.is_kv_cache_dtype_supported(
        "int4_x", SimpleNamespace(architectures=["ArchB"])
    )
    # The attention module is loaded, so the storage dtype is there at once.
    assert attention.TPU_STR_DTYPE_TO_TORCH_DTYPE["int4_x"] is torch.float8_e4m3fn
    with pytest.raises(ValueError, match="already stores"):
        kv_cache_dtypes.register_model_kv_cache_dtype("int4_x", "uint8", "ArchB")
