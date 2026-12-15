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
"""Quantization of blocks whose scale is zero or a float32 subnormal."""

import pytest
import torch

from vllm_torchtpu.layers.core.quantization import (
    E8M0_MIN_EXP,
    _safe_inverse_scale,
    e8m0_to_fp32,
    quantize_tensor,
    quantize_tensor_to_fp4,
)

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
TINY = torch.finfo(torch.float32).tiny


def test_quantize_tensor_uses_reciprocal_multiply_scale_rounding():
    tensor = torch.tensor([[0.0010000200709328055]], device="cpu", dtype=torch.float32)
    dtype_max = float(torch.finfo(torch.float8_e4m3fn).max)
    expected_scale = tensor.abs().amax(dim=-1, keepdim=True) * torch.tensor(
        1.0 / dtype_max, dtype=torch.float32
    )

    _, scale = quantize_tensor(
        tensor, quant_dtype=torch.float8_e4m3fn, axis=-1, block_size=None
    )

    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)


@pytest.mark.tpu_test
def test_quantize_tensor_to_fp4_keeps_zero_blocks_finite(device):
    tensor = torch.tensor(
        [[0.0, 0.0, 1.0, -1.0], [2.0, -2.0, 0.0, 0.0]],
        device=device,
        dtype=torch.float32,
    )

    indices, scale = quantize_tensor_to_fp4(tensor, axis=-1, block_size=2)
    dequantized = indices.float()

    assert not torch.isnan(dequantized).any()
    assert not torch.isinf(dequantized).any()
    assert torch.equal(indices[0, :2], torch.zeros_like(indices[0, :2]))
    assert torch.equal(indices[1, 2:], torch.zeros_like(indices[1, 2:]))
    assert torch.allclose(
        scale,
        torch.tensor(
            [[0.0, 1.0 / 6.0], [2.0 / 6.0, 0.0]], device=device, dtype=torch.float32
        ),
    )


def test_safe_inverse_scale_zeroes_only_overflowing_reciprocals():
    smallest_e8m0 = 2.0**E8M0_MIN_EXP  # a subnormal whose reciprocal is finite
    scale = torch.tensor(
        [0.0, -0.0, 1e-41, -1e-41, smallest_e8m0, 0.5, -4.0], dtype=torch.float32
    )

    inverse = _safe_inverse_scale(scale)

    expected = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 1.0 / smallest_e8m0, 2.0, -0.25], dtype=torch.float32
    )
    torch.testing.assert_close(inverse, expected, rtol=0, atol=0)


def test_safe_inverse_scale_propagates_nan():
    assert torch.isnan(_safe_inverse_scale(torch.tensor([float("nan")]))).all()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("tpu", marks=pytest.mark.tpu_test)]
)
def test_quantize_tensor_zero_and_subnormal_scale_rows_stay_finite(device):
    tensor = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            # absmax / FP8_MAX is a float32 subnormal: 1 / scale overflows.
            [1e-38, 0.0, -1e-38, 0.0],
            [3e-36, 0.0, 0.0, 0.0],
            [1.0, -2.0, 3.0, -4.0],
        ],
        dtype=torch.float32,
    )

    quantized, scale = quantize_tensor(
        tensor.to(device), quant_dtype=torch.float8_e4m3fn, axis=-1, block_size=None
    )
    quantized, scale = quantized.cpu().float(), scale.cpu()

    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scale).all()
    # All-zero blocks keep an exact zero scale and quantize to zeros.
    assert scale[0].item() == 0.0
    assert torch.equal(quantized[0], torch.zeros(4))
    # Zero elements next to a tiny non-zero one stay zero rather than NaN.
    assert torch.equal(quantized[1, 1::2], torch.zeros(2))
    torch.testing.assert_close(quantized[3] * scale[3], tensor[3], rtol=0.07, atol=0.0)


def test_quantize_tensor_keeps_smallest_ue8m0_scale():
    # A block whose scale rounds to the smallest e8m0 exponent: that scale is
    # a float32 subnormal, but its reciprocal is finite and must be used.
    value = FP8_MAX * 2.0**E8M0_MIN_EXP
    assert value / FP8_MAX < TINY
    tensor = torch.tensor([[value, -value / 2, 0.0, 0.0]], dtype=torch.float32)

    quantized, scale_bits = quantize_tensor(
        tensor, torch.float8_e4m3fn, axis=-1, block_size=None, use_ue8m0=True
    )

    scale = e8m0_to_fp32(scale_bits)
    assert scale.item() == 2.0**E8M0_MIN_EXP
    torch.testing.assert_close(quantized.float() * scale, tensor, rtol=0, atol=0)


@pytest.mark.tpu_test
def test_quantize_tensor_smallest_ue8m0_scale_stays_finite_on_tpu():
    # The TPU flushes float32 subnormals to zero, so the 2^-127 scale is 0 on
    # the device and the block quantizes to zeros instead of round-tripping
    # as on CPU. It must still be finite and keep the same scale byte.
    value = FP8_MAX * 2.0**E8M0_MIN_EXP
    tensor = torch.tensor([[value, -value / 2, 0.0, 0.0]], dtype=torch.float32)
    cpu_q, cpu_bits = quantize_tensor(
        tensor, torch.float8_e4m3fn, axis=-1, block_size=None, use_ue8m0=True
    )

    quantized, scale_bits = quantize_tensor(
        tensor.to("tpu"), torch.float8_e4m3fn, axis=-1, block_size=None, use_ue8m0=True
    )
    quantized, scale_bits = quantized.cpu().float(), scale_bits.cpu()

    assert torch.isfinite(quantized).all()
    assert torch.equal(scale_bits, cpu_bits)
    assert torch.equal(quantized, cpu_q.float()) or not quantized.any()


@pytest.mark.parametrize("value", [1e-38, 3e-36])
def test_quantize_tensor_block_scales_with_subnormal_scale_stay_finite(value):
    tensor = torch.zeros(2, 8, dtype=torch.float32)
    tensor[0, 0] = value
    tensor[1] = torch.arange(8, dtype=torch.float32)

    quantized, scale = quantize_tensor(
        tensor, torch.float8_e4m3fn, axis=-1, block_size=4
    )

    assert torch.isfinite(quantized.float()).all()
    assert torch.isfinite(scale).all()
    assert torch.equal(quantized[0, 1:].float(), torch.zeros(7))
    # The normal row round-trips within FP8 tolerance, one scale per block.
    dequantized = quantized[1].float().reshape(2, 4) * scale[1].reshape(2, 1)
    torch.testing.assert_close(dequantized.reshape(8), tensor[1], rtol=0.07, atol=0.0)
