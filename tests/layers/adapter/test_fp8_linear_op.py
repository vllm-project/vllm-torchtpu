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
"""Tests for `fp8_linear_op` custom ops on CPU and TPU."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op


@pytest.mark.parametrize(
    "x",
    [
        torch.zeros((2, 4, 8), dtype=torch.bfloat16),
        torch.zeros((4, 8), dtype=torch.float32),
    ],
    ids=["non_2d", "non_bf16"],
)
def test_quantize_fp8_activations_rejects_non_2d_or_non_bf16(x: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="2-D bfloat16"):
        fp8_linear_op.quantize_fp8_activations(x)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"x_q": torch.zeros((1, 4, 8), dtype=torch.uint8)}, "2-D uint8 or packed"),
        ({"x_q": torch.zeros((4, 8), dtype=torch.float32)}, "2-D uint8 or packed"),
        # Packed pairs hold two bytes each: k is twice their columns.
        ({"x_q": torch.zeros((4, 8), dtype=torch.bfloat16)}, r"k \(16\)"),
        # 1-D x_scale of length m would otherwise broadcast across columns when
        # m == n.
        (
            {"x_scale": torch.ones((4,), dtype=torch.float32)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"x_scale": torch.ones((4, 1), dtype=torch.bfloat16)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"x_scale": torch.ones((3, 1), dtype=torch.float32)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"x_scale": torch.ones((4, 2), dtype=torch.float32)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"weight": torch.zeros((6, 4), dtype=torch.float8_e4m3fn)},
            r"shape\[0\] == the activations' k \(8\)",
        ),
        ({"weight": torch.zeros((8,), dtype=torch.float8_e4m3fn)}, "2-D weight"),
    ],
    ids=[
        "x_q_ndim",
        "x_q_dtype",
        "x_q_packed_k",
        "x_scale_1d",
        "x_scale_dtype",
        "x_scale_rows",
        "x_scale_cols",
        "weight_k",
        "weight_ndim",
    ],
)
def test_prequantized_fp8_matmul_validates_inputs(
    overrides: dict[str, torch.Tensor], match: str
) -> None:
    args = {
        "x_q": torch.zeros((4, 8), dtype=torch.uint8),
        "x_scale": torch.ones((4, 1), dtype=torch.float32),
        "weight": torch.zeros((8, 4), dtype=torch.float8_e4m3fn),
        "weight_scale": torch.ones((4,), dtype=torch.float32),
    } | overrides
    with pytest.raises(ValueError, match=match):
        fp8_linear_op.prequantized_fp8_matmul(**args)


def test_quantize_fp8_activations_packed_rejects_unaligned_k() -> None:
    with pytest.raises(ValueError, match="k % 256 == 0"):
        fp8_linear_op.quantize_fp8_activations(
            torch.zeros((4, 128), dtype=torch.bfloat16), packed=True
        )


def test_fp8_pairs_round_trip_every_e4m3fn_byte_pair() -> None:
    """Every pair of finite e4m3fn bytes packs to a finite normal bf16 (which
    no flush-to-zero alters) and unpacks to the same bytes."""
    finite = np.array([b for b in range(256) if b & 0x7F != 0x7F], dtype=np.uint8)
    lo, hi = np.meshgrid(finite, finite)  # row i, column j: (finite[j], finite[i])
    x_q = jnp.asarray(np.concatenate([lo, hi], axis=1))
    packed = fp8_linear_op._pack_fp8_pairs(x_q)
    values = np.asarray(packed.astype(jnp.float32))
    assert np.isfinite(values).all()
    assert (np.abs(values) >= np.finfo(jnp.bfloat16).smallest_normal).all()
    np.testing.assert_array_equal(
        np.asarray(fp8_linear_op._unpack_fp8_pairs(packed)), np.asarray(x_q)
    )


@pytest.mark.tpu_test
def test_fp8_linear_custom_ops_match_quantized_matmul() -> None:
    """Sharded FP8 quantize + pre-quantized matmul match the fused FP8 matmul."""
    fp8_linear_op.register_fp8_linear_ops()
    gen = torch.Generator().manual_seed(7)
    x_cpu = (torch.randn((32, 64), generator=gen) * 3.0).to(torch.bfloat16)
    x_cpu[5] = 0
    w_cpu = torch.randn((64, 48), generator=gen).to(torch.float8_e4m3fn)
    ws_cpu = torch.rand((48,), generator=gen, dtype=torch.float32) * 0.09 + 0.01

    x_tpu = x_cpu.to("tpu")
    w_tpu = w_cpu.to("tpu")
    ws_tpu = ws_cpu.to("tpu")

    shards = [
        fp8_linear_op.quantize_fp8_activations(s) for s in torch.chunk(x_tpu, 4, dim=0)
    ]
    x_q = torch.cat([q for q, _ in shards], dim=0)
    x_scale = torch.cat([s for _, s in shards], dim=0)
    assert x_q.dtype == torch.uint8 and x_q.shape == (32, 64)
    assert x_scale.dtype == torch.float32 and x_scale.shape == (32, 1)

    out = fp8_linear_op.prequantized_fp8_matmul(x_q, x_scale, w_tpu, ws_tpu)
    fused = linear_common.quantized_matmul(x_tpu, w_tpu, ws_tpu, w8a16_max_rows=0)
    assert torch.equal(out.cpu(), fused.cpu())


@pytest.mark.tpu_test
def test_fp8_linear_packed_ops_match_unpacked() -> None:
    """Quantizing to byte pairs and contracting them gives the unpacked result."""
    fp8_linear_op.register_fp8_linear_ops()
    gen = torch.Generator().manual_seed(11)
    x = (torch.randn((32, 512), generator=gen) * 3.0).to(torch.bfloat16).to("tpu")
    w = torch.randn((512, 48), generator=gen).to(torch.float8_e4m3fn).to("tpu")
    ws = (torch.rand((48,), generator=gen, dtype=torch.float32) * 0.09 + 0.01).to("tpu")

    x_q, x_scale = fp8_linear_op.quantize_fp8_activations(x)
    x_p, p_scale = fp8_linear_op.quantize_fp8_activations(x, packed=True)
    assert x_p.dtype == torch.bfloat16 and x_p.shape == (32, 256)
    assert torch.equal(p_scale.cpu(), x_scale.cpu())
    offset = fp8_linear_op._PAIR_EXPONENT_OFFSET
    pairs = ((x_p.cpu().view(torch.int16).to(torch.int32) & 0xFFFF) - offset) & 0xFFFF
    bytes_ = torch.cat([pairs & 0xFF, pairs >> 8], dim=1).to(torch.uint8)
    assert torch.equal(bytes_, x_q.cpu())
    out = fp8_linear_op.prequantized_fp8_matmul(x_p, p_scale, w, ws)
    ref = fp8_linear_op.prequantized_fp8_matmul(x_q, x_scale, w, ws)
    assert torch.equal(out.cpu(), ref.cpu())


@pytest.mark.tpu_test
def test_fp8_linear_packed_matmul_at_pair_kernel_shape() -> None:
    """At a shape fp8_pair_prequant takes (the packed matmul's default path),
    contracting byte pairs matches the unpacked matmul bit for bit."""
    fp8_linear_op.register_fp8_linear_ops()
    gen = torch.Generator().manual_seed(13)
    x = (torch.randn((512, 1024), generator=gen) * 3.0).to(torch.bfloat16).to("tpu")
    w = torch.randn((1024, 256), generator=gen).to(torch.float8_e4m3fn).to("tpu")
    ws = (torch.rand((256,), generator=gen, dtype=torch.float32) * 0.09 + 0.01).to(
        "tpu"
    )

    x_q, x_scale = fp8_linear_op.quantize_fp8_activations(x)
    x_p, p_scale = fp8_linear_op.quantize_fp8_activations(x, packed=True)
    out = fp8_linear_op.prequantized_fp8_matmul(x_p, p_scale, w, ws)
    ref = fp8_linear_op.prequantized_fp8_matmul(x_q, x_scale, w, ws)
    assert torch.equal(out.cpu(), ref.cpu())
