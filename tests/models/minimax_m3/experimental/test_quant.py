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
"""MiniMax M3 checkpoint quant config on CPU."""

import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental.quant import (
    MiniMaxM3QuantConfig,
    dequantize_mxfp8,
    requantize_mxfp8_per_channel,
)

_LM = "language_model.model"


def _quant_dict() -> dict:
    return {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "group_size": 16,
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": [
            f"{_LM}.layers.1.block_sparse_moe.gate",
            "language_model.lm_head",
            f"{_LM}.embed_tokens",
            "vision_tower",
        ],
    }


def test_dequantize_mxfp8_applies_power_of_two_block_scales() -> None:
    weight = torch.tensor([[1.0, -2.0] * 32]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[127 + 3, 127 - 1]], dtype=torch.uint8)
    out = dequantize_mxfp8(weight, scale)
    assert out.dtype == torch.bfloat16
    expected = torch.tensor([[8.0, -16.0] * 16 + [0.5, -1.0] * 16])
    torch.testing.assert_close(out.float(), expected)


def test_requantize_mxfp8_per_channel_matches_dequantized() -> None:
    """Blocks shifted onto each channel's largest block scale: e4m3 [k, n]
    times a per-channel power of two equals the bf16 dequantized weight."""
    n, k = 4, 64
    g = torch.Generator().manual_seed(0)
    values = torch.tensor([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -1.0, -3.0, -6.0])
    weight = values[torch.randint(len(values), (n, k), generator=g)]
    weight = weight.to(torch.float8_e4m3fn)
    # A different e8m0 scale per block and row; the top block alternates.
    scale = torch.tensor(
        [[127 + r, 127 + r - 2] if r % 2 else [127 - r - 1, 127 - r] for r in range(n)],
        dtype=torch.uint8,
    )
    w8, channel_scale, changed = requantize_mxfp8_per_channel(weight, scale)
    assert changed == 0
    assert w8.dtype == torch.float8_e4m3fn and w8.shape == (k, n)
    torch.testing.assert_close(
        w8.T.float() * channel_scale[:, None],
        dequantize_mxfp8(weight, scale).float(),
        rtol=0,
        atol=0,
    )


def test_requantize_mxfp8_per_channel_counts_changed_elements() -> None:
    """A block shifted below e4m3's normal range changes value."""
    weight = torch.full((1, 64), 1.5 * 2.0**-6).to(torch.float8_e4m3fn)
    scale = torch.tensor([[127 + 3, 127]], dtype=torch.uint8)
    _, _, changed = requantize_mxfp8_per_channel(weight, scale)
    assert changed > 0


def test_quant_config_rejects_other_schemes() -> None:
    config = _quant_dict() | {"moe_quant_algo": "MXFP4"}
    with pytest.raises(NotImplementedError):
        MiniMaxM3QuantConfig.from_config(config)
