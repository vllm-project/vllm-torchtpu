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
"""Tests for optimization barrier custom op."""

import pytest
import torch

pytestmark = pytest.mark.tpu_test


class TestOptimizationBarrierOnTpu:
    """Verify pallas::optimization_barrier executes on TPU and preserves values."""

    def test_optimization_barrier_on_tpu(self) -> None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier,
        )

        torch.manual_seed(42)
        x_tpu = torch.randn(16, 128, dtype=torch.bfloat16, device="tpu")
        out = optimization_barrier(x_tpu)
        assert out.device.type == "tpu"
        assert out.dtype == torch.bfloat16
        assert torch.equal(out.cpu(), x_tpu.cpu())

    def test_optimization_barrier_pair_on_tpu(self) -> None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_pair,
        )

        torch.manual_seed(42)
        x_tpu = torch.randn(16, 128, dtype=torch.float32, device="tpu")
        y_tpu = torch.randn(32, 128, dtype=torch.float32, device="tpu")
        out_x, out_y = optimization_barrier_pair(x_tpu, y_tpu)
        assert out_x.device.type == "tpu"
        assert out_y.device.type == "tpu"
        assert out_x.dtype == torch.float32
        assert out_y.dtype == torch.float32
        assert torch.equal(out_x.cpu(), x_tpu.cpu())
        assert torch.equal(out_y.cpu(), y_tpu.cpu())
