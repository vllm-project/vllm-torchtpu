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
"""Block choice, lowering and TPU parity of the fused PCP GDN gated norm +
FP8 quantize kernel (TPU_GDN_NORM_QUANT_FUSED=kernel)."""

import functools

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh

from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import norm_quant
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

_EPS = 1e-6
_WIDTH = 128 * 128  # Qwen3.8: 128 value heads of 128 on every PCP rank


@pytest.fixture(scope="module")
def v7x_vmem() -> int:
    return int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )


@pytest.mark.parametrize("num_tokens", [512, 1024, 2048, 3072, 4096])
def test_stage_buckets_take_128_row_blocks(num_tokens, v7x_vmem):
    assert norm_quant.select_block_rows(num_tokens, _WIDTH, v7x_vmem) == 128


def test_block_rows_divide_the_tokens_and_fit_vmem(v7x_vmem):
    assert norm_quant.select_block_rows(96, _WIDTH, v7x_vmem) == 32
    assert norm_quant.select_block_rows(100, _WIDTH, v7x_vmem) is None
    # No block fits a VMEM budget below one 32-row block's buffers.
    assert norm_quant.select_block_rows(1024, _WIDTH, 8 << 20) is None


def _lower(num_tokens: int, width: int = _WIDTH, head_dim: int = 128) -> str:
    shapes = (
        jax.ShapeDtypeStruct((num_tokens, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((head_dim,), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
    )
    fn = functools.partial(
        norm_quant.gated_norm_fp8_quantize, eps=_EPS, vmem_capacity_bytes=64 << 20
    )
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with jax.sharding.use_abstract_mesh(mesh):
        traced = jax.jit(fn).trace(*shapes)
        out_shapes = [(o.shape, o.dtype) for o in traced.out_info]
        text = traced.lower(lowering_platforms=("tpu",)).as_text()
    assert out_shapes == [
        ((num_tokens, width), jnp.float8_e4m3fn),
        ((num_tokens, 1), jnp.float32),
    ]
    return text


def test_kernel_lowers_for_tpu_under_its_name():
    text = _lower(1024)
    assert "gdn_pcp_gated_norm_fp8_h128_d128_b128" in text
    assert text.count("tpu_custom_call") == 1


@pytest.mark.parametrize(
    ("x_shape", "z_shape", "weight_shape", "match"),
    [
        ((64, 256), (64, 256, 1), (128,), "token-major"),
        ((64, 256), (64, 512), (128,), "token-major"),
        ((64, 384), (64, 384), (128,), "even number of heads"),
        ((64, 256), (64, 256), (64,), "multiple of 128"),
        ((100, 256), (100, 256), (128,), "divides 100 tokens"),
    ],
)
def test_kernel_refuses_shapes_it_does_not_compute(
    x_shape, z_shape, weight_shape, match
):
    x = jnp.zeros(x_shape, jnp.bfloat16)
    z = jnp.zeros(z_shape, jnp.bfloat16)
    with pytest.raises(ValueError, match=match):
        norm_quant.gated_norm_fp8_quantize(
            x,
            z,
            jnp.ones(weight_shape, jnp.float32),
            jnp.array([x_shape[0]], jnp.int32),
            eps=_EPS,
            vmem_capacity_bytes=64 << 20,
        )


def _inputs(num_tokens: int, width: int, seed: int = 0):
    kx, kz, kw, kq = jax.random.split(jax.random.key(seed), 4)
    x = (2.0 * jax.random.normal(kx, (num_tokens, width))).astype(jnp.bfloat16)
    z = (3.0 * jax.random.normal(kz, (num_tokens, width))).astype(jnp.bfloat16)
    weight = 1.0 + 0.2 * jax.random.normal(kw, (128,), jnp.float32)
    w = 0.02 * jax.random.normal(kq, (width, 512), jnp.float32)
    w_q, w_s = quantize_tensor(w.T, jnp.float8_e4m3fn)
    return x, z, weight.astype(jnp.bfloat16), w_q.T, w_s.reshape(-1)


def test_reference_matches_the_token_major_norm_and_quantize_tensor():
    from vllm_torchtpu.layers.core.gdn_attention import gated_rms_norm_token_major

    x, z, weight, w_q, w_s = _inputs(64, 1024)
    live = 64 - 5
    masked_z = jnp.where(jnp.arange(64)[:, None] < live, z, jnp.zeros((), z.dtype))
    y = gated_rms_norm_token_major(x, masked_z, weight, head_dim=128, eps=_EPS)
    x_q, x_s = norm_quant.gated_norm_fp8_quantize_reference(
        x, z, weight, jnp.array([live], jnp.int32), eps=_EPS
    )
    np.testing.assert_array_equal(
        np.asarray(xla_prequantized_matmul(x_q, x_s, w_q, w_s, jnp.bfloat16)),
        np.asarray(xla_quantized_matmul(y, w_q, w_s)),
    )


# Mosaic and XLA can round the last bit of the kernel's exp, rsqrt and division
# differently; a value on an FP8 rounding boundary then lands one FP8 step (the
# neighbouring float8_e4m3fn value) away. That moved up to 6 in 10^7 values on
# v7 with jax 0.12.0 and libtpu 0.0.50. A wrong eps, gate, weight, mask or
# scale moves far more.
_MAX_ONE_STEP_FRACTION = 1e-5


def _fp8_steps(q: jax.Array) -> np.ndarray:
    """Each float8_e4m3fn value's place on the format's number line (+0 and -0
    both at 0), so that neighbouring values are one apart."""
    codes = np.asarray(jax.lax.bitcast_convert_type(q, jnp.uint8)).astype(np.int32)
    return np.where(codes < 128, codes, 128 - codes)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dead_rows", [0, 77])
@pytest.mark.parametrize("num_tokens", [1024, 3072])
def test_kernel_matches_the_xla_path_within_one_fp8_step(num_tokens, dead_rows):
    """The layout path's XLA ops' scales bit for bit, and their FP8 values to
    one FP8 step on at most _MAX_ONE_STEP_FRACTION of them."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")
    x, z, weight, _, _ = _inputs(num_tokens, _WIDTH, seed=1)
    # eps changes a head's output only where the head's mean square is near it:
    # two heads of every 8th row at ~4e-6 (the others at ~4) make a wrong eps
    # move thousands of values.
    x = x.at[::8, : 2 * 128].multiply(1e-3)
    live = jnp.array([num_tokens - dead_rows], jnp.int32)
    # Rows at or past live_rows hold garbage in the fused kernel's z.
    z = z.at[num_tokens - dead_rows :].set(jnp.inf)
    x_q, x_s = jax.jit(functools.partial(norm_quant.gated_norm_fp8_quantize, eps=_EPS))(
        x, z, weight.astype(jnp.float32), live
    )
    r_q, r_s = jax.jit(
        functools.partial(norm_quant.gated_norm_fp8_quantize_reference, eps=_EPS)
    )(x, z, weight, live)
    assert not np.isnan(np.asarray(x_q.astype(jnp.float32))).any()
    steps = _fp8_steps(x_q) - _fp8_steps(r_q)
    assert np.abs(steps).max() <= 1
    assert np.count_nonzero(steps) <= _MAX_ONE_STEP_FRACTION * steps.size
    # Both scale a row by its largest BF16 |y| times float32(1 / 448).
    np.testing.assert_array_equal(np.asarray(x_s), np.asarray(r_s))
