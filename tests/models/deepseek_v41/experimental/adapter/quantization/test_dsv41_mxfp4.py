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
"""DeepSeek-V4.1's MXFP4 routed-expert method: weight preparation on CPU.

Covers the steps before the fused EP kernel takes the weights: dequantize and
pad (intermediate 2,304 -> 2,560), the fused EP admission arguments, the
row-padded flat scale table, and the per-row image bias.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.models.deepseek_v41.experimental.adapter.quantization import mxfp4
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.fused_moe_v2.host import (
    fp4_scale_rows,
)

# DeepSeek-V4.1-Flash's expert intermediate size, which the block-512 FP4
# form pads to 2,560; a small hidden size keeps the test fast.
INTER = 2304
HIDDEN = 512
EXPERTS = 2


def _method():
    method = object.__new__(mxfp4.VllmDeepseekV4Mxfp4MoEMethod)
    method.intermediate_size = INTER
    return method


def _packed_layer(seed=0):
    """MXFP4 checkpoint tensors: w13 packs w1|w3 along dim 1, two values a byte,
    one e8m0 scale per 32 values of the contraction axis."""
    g = torch.Generator().manual_seed(seed)

    def packed(rows, k):
        return torch.randint(0, 256, (EXPERTS, rows, k // 2), generator=g).to(
            torch.uint8
        )

    def scale(rows, k):
        return torch.randint(118, 130, (EXPERTS, rows, k // 32), generator=g).to(
            torch.uint8
        )

    return SimpleNamespace(
        w13_weight=packed(2 * INTER, HIDDEN),
        w13_weight_scale=scale(2 * INTER, HIDDEN),
        w2_weight=packed(HIDDEN, INTER),
        w2_weight_scale=scale(HIDDEN, INTER),
    )


@pytest.mark.parametrize("device_dequant", [True, False])
def test_dequantize_and_pad_reaches_whole_512_blocks(plan_features, device_dequant):
    plan_features(VLLM_TPU_MXFP4_DEVICE_DEQUANT=device_dequant)
    layer = _packed_layer()

    w13, w2, b13, b2, logical = _method()._dequantize_and_pad(layer)

    # lcm(128, 512) alignment: 2,304 -> 2,560 for both halves of w13 and w2's K.
    assert logical == INTER
    assert w13.shape == (EXPERTS, HIDDEN, 2 * 2560)
    assert w2.shape == (EXPERTS, 2560, HIDDEN)
    assert b13 is None and b2 is None
    w1_ref = dequantize_mxfp4_packed(
        layer.w13_weight[:, :INTER],
        layer.w13_weight_scale[:, :INTER],
        axis=2,
        out_dtype=torch.bfloat16,
    ).transpose(1, 2)
    w3_ref = dequantize_mxfp4_packed(
        layer.w13_weight[:, INTER:],
        layer.w13_weight_scale[:, INTER:],
        axis=2,
        out_dtype=torch.bfloat16,
    ).transpose(1, 2)
    w2_ref = dequantize_mxfp4_packed(
        layer.w2_weight, layer.w2_weight_scale, axis=2, out_dtype=torch.bfloat16
    ).transpose(1, 2)
    torch.testing.assert_close(w13[:, :, :INTER], w1_ref, rtol=0, atol=0)
    torch.testing.assert_close(w13[:, :, 2560 : 2560 + INTER], w3_ref, rtol=0, atol=0)
    torch.testing.assert_close(w2[:, :INTER], w2_ref, rtol=0, atol=0)
    # The padding is zero, so the padded channels contribute nothing.
    assert not w13[:, :, INTER:2560].any()
    assert not w13[:, :, 2560 + INTER :].any()
    assert not w2[:, INTER:].any()


@pytest.mark.parametrize("inter,logical", [(2304, 2304), (2560, None)])
def test_prebuild_certifies_the_trailing_padding(inter, logical):
    padded = 2560
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            experts_per_token=6,
            moe_parallel_config=SimpleNamespace(use_ep=True),
        ),
        renormalize=True,
    )
    w13 = torch.empty((EXPERTS, HIDDEN, 2 * padded), device="meta")
    w2 = torch.empty((EXPERTS, padded, HIDDEN), device="meta")
    with patch.object(mxfp4, "prebuild_fused_moe_ep", return_value="op") as build:
        op = _method()._prebuild_w4a8(layer, "silu_and_mul_with_clamp", w13, w2, inter)
    assert op == "op"
    kwargs = build.call_args.kwargs
    assert kwargs["logical_intermediate_size"] == logical
    assert kwargs["rhs_qb"] == 512
    assert kwargs["weight_format"] == "fp4"
    assert kwargs["supplies_hash_ids"] is True
    assert kwargs["row_score_bias"] is False
    # The meta weights describe the requantized layout: two FP4 values per
    # element on the last axis, f32 scales one row per 512-block of K.
    w1, w2_meta, s1, s2 = kwargs["weights"]
    assert w1.shape == (EXPERTS, HIDDEN, padded)
    assert w2_meta.shape == (EXPERTS, padded, HIDDEN // 2)
    assert s1.shape == (EXPERTS, HIDDEN // 512, 1, 2 * padded)
    assert s2.shape == (EXPERTS, padded // 512, 1, HIDDEN)


def test_prebuild_refuses_instead_of_falling_back_to_gmm():
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(use_ep=False))
    )
    with pytest.raises(ValueError, match="expert parallelism"):
        _method()._prebuild_w4a8(layer, "silu", None, None, INTER)


@pytest.mark.parametrize("blocks", [5, 10])
def test_row_padded_flat_block_scale(blocks):
    n = 256
    scale = torch.arange(EXPERTS * blocks * n, dtype=torch.float32).reshape(
        EXPERTS, blocks, 1, n
    )

    flat = mxfp4._row_padded_flat_block_scale(scale)

    rows = fp4_scale_rows(blocks, 1, padded=True)
    assert rows >= blocks
    assert flat.shape == (EXPERTS * rows, n)
    assert flat.is_contiguous()
    per_expert = flat.reshape(EXPERTS, rows, n)
    torch.testing.assert_close(per_expert[:, :blocks], scale.squeeze(2))
    assert not per_expert[:, blocks:].any()


def test_image_bias_replaces_the_bias_on_image_rows_only():
    bias = torch.zeros(4)
    bias_vl = torch.ones(4)
    layer = SimpleNamespace(bias_vl=bias_vl, image_sentinel_lo=10, image_sentinel_hi=15)
    ids = torch.tensor([9, 10, 14, 15])

    rows = mxfp4._with_image_bias(layer, bias, ids, rows=4)

    assert rows.shape == (4, 4)
    assert rows.dtype == torch.float32
    assert not rows[0].any() and not rows[3].any()
    assert rows[1].eq(1).all() and rows[2].eq(1).all()


def test_image_bias_keeps_the_bias_without_bias_vl():
    bias = torch.arange(4.0)
    assert mxfp4._with_image_bias(SimpleNamespace(), bias, None, rows=3) is bias
