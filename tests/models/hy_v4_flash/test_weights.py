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
"""Hy4-Flash weight helpers."""

import pytest
import torch

from vllm_torchtpu.models.hy_v4_flash.model import dequantize_block_fp8


@pytest.mark.parametrize("shape", [(256, 384), (200, 130)])
def test_dequantize_block_fp8(shape):
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(shape, generator=generator).to(torch.float8_e4m3fn)
    blocks = (-(-shape[0] // 128), -(-shape[1] // 128))
    scale = torch.rand(blocks, generator=generator) + 0.5
    out = dequantize_block_fp8(weight, scale)
    for i in range(shape[0]):
        for j in (0, shape[1] // 2, shape[1] - 1):
            expected = weight[i, j].float() * scale[i // 128, j // 128]
            assert out[i, j] == expected.to(torch.bfloat16)
    assert out.dtype == torch.bfloat16 and out.shape == shape
