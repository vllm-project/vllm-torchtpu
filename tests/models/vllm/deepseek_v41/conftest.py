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
"""Shared pytest fixtures for DeepSeek-V4.1 model unit tests."""

from __future__ import annotations

import pytest
import torch
from vllm.platforms import current_platform

from tests.models.vllm.deepseek_v41.dsv41_test_utils import install_cpu_cache_ops
from vllm_torchtpu.models.vllm.deepseek_v41 import ROW_WORDS


@pytest.fixture
def cpu_dist_ctx(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")


@pytest.fixture
def mock_cache_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install shared CPU cache-op stubs with constant FP8 sentinel packing."""

    def _pack_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        return (
            torch.ones((n, ROW_WORDS), dtype=torch.int32),
            torch.ones((n, 32), dtype=torch.int32) * 2,
        )

    install_cpu_cache_ops(monkeypatch, pack_fp8=_pack_fp8)


@pytest.fixture
def cpu_cache_ops(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Install shared CPU cache-op stubs encoding latent values in FP8 rows."""

    def _pack_fp8(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = latents[:, 0].float().nan_to_num(0.0).to(torch.int32)
        nope = base.unsqueeze(1).expand(-1, ROW_WORDS).contiguous()
        rope = (base + 1000).unsqueeze(1).expand(-1, 32).contiguous()
        return nope, rope

    return install_cpu_cache_ops(monkeypatch, pack_fp8=_pack_fp8)
