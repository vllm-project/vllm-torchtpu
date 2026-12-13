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
"""Tests for `quantize_kv_fp4_per_token`, the per-token FP4 KV cache quantizer.

The batched RPA kernel reads the cache back as `float4_e2m1fn`, so the
quantizer must write exactly the codes a `float4_e2m1fn` cast would: round to
nearest, ties to even, with the sign in bit 3. The reference below gets those
codes from `ml_dtypes`, independently of the quantizer's midpoint table.
"""

import ml_dtypes
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.core.quantization import quantize_kv_fp4_per_token

SCALE_DTYPES = [torch.bfloat16, torch.float32]


def _quantize(x: torch.Tensor, scale_dtype: torch.dtype):
    """Quantizes `x` as both K and V; returns the K half."""
    k_packed, v_packed, k_scale, v_scale = quantize_kv_fp4_per_token(
        x, x, scale_dtype=scale_dtype
    )
    assert torch.equal(k_packed, v_packed)
    assert torch.equal(k_scale, v_scale)
    return k_packed, k_scale


def _reference(x: torch.Tensor, scale_dtype: torch.dtype):
    """Packed codes and scales from an `ml_dtypes.float4_e2m1fn` cast."""
    x32 = x.to(torch.float32)
    scale = (x32.abs().amax(-1, keepdim=True) / 6.0).to(scale_dtype).to(torch.float32)
    inverse = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    scaled = (x32 * inverse).clamp(-6.0, 6.0).numpy()
    codes = scaled.astype(ml_dtypes.float4_e2m1fn).view(np.uint8) & 0xF
    codes = torch.from_numpy(codes.astype(np.uint8))
    # Even elements in the low nibble, odd elements in the high nibble.
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale.to(scale_dtype)


def _row(values: list[float], head_dim: int = 128) -> torch.Tensor:
    """A `[1 token, 1 KV head, head_dim]` row of `values`, repeated."""
    assert head_dim % len(values) == 0
    return torch.tensor(values * (head_dim // len(values))).reshape(1, 1, head_dim)


def _codes(packed: torch.Tensor) -> list[int]:
    """Unpacks bytes back into the 4-bit codes, in element order."""
    flat = packed.flatten()
    return torch.stack([flat & 0xF, flat >> 4], dim=-1).flatten().tolist()


def _outlier_rows() -> torch.Tensor:
    torch.manual_seed(0)
    x = torch.randn(32, 4, 128)
    return x * torch.where(torch.rand(32, 4, 128) < 0.01, 50.0, 1.0)


@pytest.mark.parametrize("scale_dtype", SCALE_DTYPES)
@pytest.mark.parametrize(
    "make_input",
    [
        pytest.param(
            lambda: torch.randn(
                64, 8, 128, generator=torch.Generator().manual_seed(0)
            ).to(torch.bfloat16),
            id="random_bf16_hd128",
        ),
        pytest.param(
            lambda: torch.randn(64, 8, 256, generator=torch.Generator().manual_seed(1)),
            id="random_fp32_hd256",
        ),
        pytest.param(_outlier_rows, id="rare_large_outliers"),
    ],
)
def test_matches_float4_e2m1fn_cast(make_input, scale_dtype):
    x = make_input()

    packed, scale = _quantize(x, scale_dtype)
    expected_packed, expected_scale = _reference(x, scale_dtype)

    assert packed.dtype == torch.uint8
    assert packed.shape == (*x.shape[:-1], x.shape[-1] // 2)
    assert scale.dtype == scale_dtype
    assert scale.shape == (*x.shape[:-1], 1)
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale, expected_scale)


@pytest.mark.parametrize("scale_dtype", SCALE_DTYPES)
def test_exact_ties_round_to_even(scale_dtype):
    """With 6.0 in the row the scale is exactly 1, so these values land
    exactly on the midpoints between FP4 magnitudes. Each rounds to the
    neighbour whose code ends in 0: 0, 1, 2 or 4."""
    ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
    # 0.25->0.0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0,
    # 5.0->4.0, 6.0->6.0, as codes; negatives add the sign bit (8).
    expected = [0, 2, 2, 4, 4, 6, 6, 7]
    x = _row(ties + [-t for t in ties])

    packed, scale = _quantize(x, scale_dtype)

    assert scale.float().item() == 1.0
    assert _codes(packed)[:16] == expected + [c | 8 for c in expected]
    assert torch.equal(packed, _reference(x, scale_dtype)[0])


@pytest.mark.parametrize("scale_dtype", SCALE_DTYPES)
def test_nibble_order_puts_even_elements_in_the_low_nibble(scale_dtype):
    # 1.0 is code 2 and 6.0 is code 7, so the byte is 0x72.
    packed, _ = _quantize(_row([1.0, 6.0]), scale_dtype)

    assert packed[0, 0, 0].item() == 0x72


@pytest.mark.parametrize("scale_dtype", SCALE_DTYPES)
def test_small_negatives_encode_as_negative_zero(scale_dtype):
    """-0.1 scales below the first midpoint, so it rounds to zero but keeps
    its sign: code 8, as a float4_e2m1fn cast writes it."""
    packed, _ = _quantize(_row([-0.1, 6.0]), scale_dtype)

    assert _codes(packed)[:2] == [8, 7]


def test_bf16_scale_rounding_saturates_the_largest_value():
    """6.02 / 6 rounds down to 1.0 in bf16 (whose neighbours of 1.0 are
    1/128 apart), so the largest value scales to 6.02, past the top FP4
    magnitude. It must saturate to 6.0 (code 7), not wrap or overflow into the
    sign bit."""
    packed, scale = _quantize(_row([6.02, 1.0]), torch.bfloat16)

    assert scale.item() == 1.0
    assert _codes(packed)[:2] == [7, 2]


@pytest.mark.parametrize("scale_dtype", SCALE_DTYPES)
def test_all_zero_rows_quantize_to_zero(scale_dtype):
    x = torch.zeros(4, 2, 128)
    x[1, 1] = torch.linspace(-3.0, 3.0, 128)  # One non-zero row among zeros.

    packed, scale = _quantize(x, scale_dtype)

    zero_rows = torch.ones(4, 2, dtype=torch.bool)
    zero_rows[1, 1] = False
    assert torch.equal(packed[zero_rows], torch.zeros_like(packed[zero_rows]))
    assert torch.equal(
        scale[zero_rows].float(), torch.zeros_like(scale[zero_rows]).float()
    )
    assert torch.isfinite(scale.float()).all()
    assert torch.equal(packed, _reference(x, scale_dtype)[0])


def test_odd_head_dim_is_rejected():
    x = torch.ones(1, 1, 127)

    with pytest.raises(ValueError, match="even head_dim"):
        quantize_kv_fp4_per_token(x, x)
