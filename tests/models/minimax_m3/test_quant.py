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
"""CPU unit tests for MiniMax-M3.1 MXFP8 and NVFP4 quantization math."""

from __future__ import annotations

import pytest
import torch

from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.models.minimax_m3.quant import (
    MXFP8_BLOCK_SIZE,
    dequantize_mxfp8_to_bf16,
    nvfp4_global_scale_to_scale2,
)


def test_e8m0_to_fp32_bits_values() -> None:
    u8 = torch.tensor([0, 1, 126, 127, 128, 130, 254], dtype=torch.uint8)
    decoded = e8m0_to_fp32_bits(u8)
    expected = torch.tensor(
        [2.0**-127, 2.0**-126, 0.5, 1.0, 2.0, 8.0, 2.0**127],
        dtype=torch.float32,
    )
    assert decoded.dtype == torch.float32
    torch.testing.assert_close(decoded, expected, rtol=0.0, atol=0.0)


def test_dequantize_mxfp8_to_bf16() -> None:
    torch.manual_seed(0)
    n, k = 16, MXFP8_BLOCK_SIZE * 4
    w_fp8 = torch.randn(n, k).to(torch.float8_e4m3fn)
    exponents = torch.randint(120, 134, (n, k // MXFP8_BLOCK_SIZE), dtype=torch.uint8)

    got = dequantize_mxfp8_to_bf16(w_fp8, exponents)
    assert got.dtype == torch.bfloat16
    assert got.shape == (n, k)

    scale = (2.0 ** (exponents.to(torch.float32) - 127.0)).repeat_interleave(
        MXFP8_BLOCK_SIZE, dim=1
    )
    expected = (w_fp8.to(torch.float32) * scale).to(torch.bfloat16)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="uint8"):
        dequantize_mxfp8_to_bf16(w_fp8, exponents.to(torch.int32))


def test_nvfp4_global_scale_to_scale2() -> None:
    gs = torch.tensor([2.0, 0.25, 4.0], dtype=torch.float32)
    s2 = nvfp4_global_scale_to_scale2(gs)
    torch.testing.assert_close(
        s2, torch.tensor([0.5, 4.0, 0.25], dtype=torch.float32), rtol=0.0, atol=0.0
    )

    with pytest.raises(ValueError, match="non-zero"):
        nvfp4_global_scale_to_scale2(torch.tensor([1.0, 0.0], dtype=torch.float32))
