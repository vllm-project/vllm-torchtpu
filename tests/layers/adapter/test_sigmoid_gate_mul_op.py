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
"""TPU numerical accuracy tests for fused_sigmoid_gate_mul_tpu."""

import pytest
import torch

from vllm_torchtpu.layers.adapter.custom_ops.sigmoid_gate_mul_op import (
    fused_sigmoid_gate_mul_tpu,
)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(16, 16384), (256, 16384)])
@pytest.mark.parametrize("use_compile", [False, True])
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_matches_reference(dtype, shape, use_compile):
    torch.manual_seed(0)
    attn_cpu = torch.randn(shape, dtype=dtype)
    gate_cpu = torch.randn(shape, dtype=dtype) * 4.0

    ref_fp32 = (attn_cpu.float() * torch.sigmoid(gate_cpu.float())).to(dtype)

    device = torch.device("tpu")
    attn_tpu = attn_cpu.to(device)
    gate_tpu = gate_cpu.to(device)

    fn = (
        torch.compile(fused_sigmoid_gate_mul_tpu, backend="tpu", fullgraph=True)
        if use_compile
        else fused_sigmoid_gate_mul_tpu
    )
    out_tpu = fn(attn_tpu, gate_tpu).cpu()
    native_tpu = (attn_tpu * torch.sigmoid(gate_tpu)).cpu()

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(out_tpu, ref_fp32, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_tpu, native_tpu, atol=atol, rtol=rtol)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_fused_sigmoid_gate_mul_edge_values(dtype):
    gate_vals = torch.tensor(
        [-80.0, -20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0, 80.0], dtype=dtype
    )
    attn_vals = torch.tensor(
        [-3.5, 2.0, -1.0, 0.5, 1.0, -0.5, 1.0, -2.0, 3.5], dtype=dtype
    )
    ref = (attn_vals.float() * torch.sigmoid(gate_vals.float())).to(dtype)

    device = torch.device("tpu")
    out = fused_sigmoid_gate_mul_tpu(
        attn_vals.to(device), gate_vals.to(device)
    ).cpu()

    assert torch.isfinite(out).all().item()
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
