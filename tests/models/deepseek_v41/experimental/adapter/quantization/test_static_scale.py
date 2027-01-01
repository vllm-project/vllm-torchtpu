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
"""`materialize_static_scale`, the load-time scale helper of the V4.1 copies."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.adapter.quantization.static_scale import (  # noqa: E501
    materialize_static_scale,
)


@pytest.mark.parametrize("shape", [(3, 16, 128), (3, 8, 128), (128, 1, 1)])
def test_materialize_static_scale_preserves_bits(shape):
    """Load-time layout materialization preserves all FP32 bits and dimensions."""
    bits = torch.tensor(
        [0, -2147483648, 1065353216, 2139095040, -8388608, 2143289345],
        dtype=torch.int32,
    )
    count = int(np.prod(shape))
    source = bits.repeat((count + len(bits) - 1) // len(bits))[:count]
    scale = source.view(torch.float32).reshape(shape).transpose(0, -1)
    result = materialize_static_scale(scale)
    assert result.shape == scale.shape
    assert result.dtype == scale.dtype
    assert result.device == scale.device
    assert result.is_contiguous()
    assert torch.equal(result.view(torch.int32), scale.contiguous().view(torch.int32))
