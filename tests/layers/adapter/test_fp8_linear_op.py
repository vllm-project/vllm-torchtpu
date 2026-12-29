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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.quantized_matmul import util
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
        ({"x_q": torch.zeros((1, 4, 8), dtype=torch.uint8)}, "2-D uint8 x_q"),
        ({"x_q": torch.zeros((4, 8), dtype=torch.bfloat16)}, "2-D uint8 x_q"),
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
            r"shape\[0\] == x_q\.shape\[1\]",
        ),
        ({"weight": torch.zeros((8,), dtype=torch.float8_e4m3fn)}, "2-D weight"),
    ],
    ids=[
        "x_q_ndim",
        "x_q_dtype",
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


@pytest.mark.parametrize("scale_dtype", [None, "float32", "bfloat16"])
def test_quantize_fp8_activations_fake_op_accepts_scale_dtype(
    scale_dtype: str | None,
) -> None:
    fp8_linear_op.register_fp8_linear_ops()
    with torch.device("meta"):
        x = torch.empty((16, 64), dtype=torch.bfloat16)
        x_q, x_scale = fp8_linear_op.quantize_fp8_activations(x, scale_dtype)
    assert x_q.shape == (16, 64) and x_q.dtype == torch.uint8
    assert x_scale.shape == (16, 1) and x_scale.dtype == torch.float32


@pytest.mark.parametrize("scale_dtype", [None, "float32", "bfloat16"])
def test_fp8_linear_jax_ops_match_xla_quantized_matmul_scale_dtype(
    scale_dtype: str | None,
) -> None:
    """Split JAX ops match `xla_quantized_matmul` bit for bit for each scale dtype."""
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((32, 64)) * 3.0, dtype=jnp.bfloat16)
    x = x.at[5].set(0.0)
    w = jnp.asarray(rng.standard_normal((64, 48)), dtype=jnp.float8_e4m3fn)
    ws = jnp.asarray(rng.uniform(0.01, 0.1, size=(48,)), dtype=jnp.float32)

    lowered = jax.jit(
        lambda a: fp8_linear_op._quantize_fp8_activations_jax(a, scale_dtype)
    ).lower(x)
    hlo = lowered.as_text("hlo")
    if scale_dtype == "bfloat16":
        assert "bf16[32,64]{1,0} divide(" in hlo
        assert "f32[32,64]{1,0} divide(" not in hlo
    else:
        assert "f32[32,64]{1,0} divide(" in hlo

    x_q, x_scale = fp8_linear_op._quantize_fp8_activations_jax(x, scale_dtype)
    assert x_q.dtype == jnp.uint8 and x_q.shape == (32, 64)
    assert x_scale.dtype == jnp.float32 and x_scale.shape == (32, 1)
    if scale_dtype == "bfloat16":
        _, fp32_scale = fp8_linear_op._quantize_fp8_activations_jax(x, "float32")
        assert not jnp.array_equal(x_scale, fp32_scale)

    split_out = fp8_linear_op._prequantized_fp8_matmul_jax(x_q, x_scale, w, ws)
    fused_out = util.xla_quantized_matmul(x, w, ws, act_quant_scale_dtype=scale_dtype)
    assert jnp.array_equal(split_out, fused_out)


@pytest.mark.tpu_test
@pytest.mark.parametrize("scale_dtype", ["float32", "bfloat16"])
def test_fp8_linear_custom_ops_match_quantized_matmul(scale_dtype: str) -> None:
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
        fp8_linear_op.quantize_fp8_activations(s, scale_dtype)
        for s in torch.chunk(x_tpu, 4, dim=0)
    ]
    x_q = torch.cat([q for q, _ in shards], dim=0)
    x_scale = torch.cat([s for _, s in shards], dim=0)
    assert x_q.dtype == torch.uint8 and x_q.shape == (32, 64)
    assert x_scale.dtype == torch.float32 and x_scale.shape == (32, 1)

    out = fp8_linear_op.prequantized_fp8_matmul(x_q, x_scale, w_tpu, ws_tpu)
    fused = linear_common.quantized_matmul(
        x_tpu,
        w_tpu,
        ws_tpu,
        w8a16_max_rows=0,
        act_quant_scale_dtype=scale_dtype,
    )
    assert torch.equal(out.cpu(), fused.cpu())
