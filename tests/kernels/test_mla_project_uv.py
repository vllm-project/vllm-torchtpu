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
"""`fused_project_uv_quant` (bit for bit) and `mla_uv_o_proj` against the
bmm + o_proj they replace."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import project_uv
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

F8 = jnp.float8_e4m3fn


def _inputs(tokens, heads=64, latent=512, v=256, n=6144, seed=0):
    """The attention output with per-row magnitudes spread over e^-3..e^3 and
    one all-zero row (scale 0 -> 1), W_UV, and o_proj's fp8 weight and scale."""
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    rows = jnp.exp(jax.random.uniform(k2, (tokens, 1, 1), minval=-3, maxval=3))
    attn = (jax.random.normal(k1, (tokens, heads, latent)) * rows).at[5].set(0)
    w_uv = jax.random.normal(k3, (heads, latent, v)) * 0.04
    w_o = jnp.clip(jax.random.normal(k4, (heads * v, n)) * 64, -440, 440).astype(F8)
    w_s = jax.random.uniform(k5, (n,), minval=1e-4, maxval=1e-3)
    return attn.astype(jnp.bfloat16), w_uv.astype(jnp.bfloat16), w_o, w_s


def _bmm_rows(attn, w_uv):
    """The call site's projection: head-major bmm, back to token-major rows."""
    out = jnp.matmul(jnp.swapaxes(attn, 0, 1), w_uv)
    return jnp.swapaxes(out, 0, 1).reshape(attn.shape[0], -1)


def _bits(x: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def _served_jit(fn, *args):
    """``fn`` compiled without excess precision, so every bf16 rounding written
    in it stays, as the served graph's bf16 bmm output does in HBM."""
    return (
        jax.jit(fn)
        .lower(*args)
        .compile(compiler_options={"xla_allow_excess_precision": False})(*args)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [16, 64, 128, 384, 1024, 2048])
def test_uv_o_proj_matches_bmm_and_o_proj(tokens):
    """`mla_uv_o_proj` equals the o_proj the wrapper ran before. Decode buckets
    run the same XLA ops, bit for bit. On the kernel's buckets the fp8 rows and
    scales are bit-identical (below) and the output is checked against XLA's
    prequantized matmul of the reference's own rows and scales: within 2^-7 of
    the row's largest output, since XLA picks the fp8 matmul's f32
    accumulation order by its operand's layout."""
    attn, w_uv, w_o, w_s = _inputs(tokens)
    latent = attn.reshape(tokens, -1)
    got = np.asarray(
        _served_jit(project_uv.mla_uv_o_proj, latent, w_uv, w_o, w_s), np.float32
    )
    if not project_uv.can_use_fused_project_uv_quant(tokens, 64, 512, 256):
        want = _served_jit(
            lambda a, w, wo, ws: xla_quantized_matmul(_bmm_rows(a, w), wo, ws),
            attn,
            w_uv,
            w_o,
            w_s,
        )
        np.testing.assert_array_equal(got, np.asarray(want, np.float32))
        return
    # The served graph writes the bmm rows to HBM as bf16 before o_proj's
    # quant reads them; unfused here too, XLA cannot widen them.
    want_q, want_scale = _served_jit(
        lambda a, w: quantize_tensor(jax.lax.optimization_barrier(_bmm_rows(a, w)), F8),
        attn,
        w_uv,
    )
    want = np.asarray(
        _served_jit(
            lambda q, s, wo, ws: xla_prequantized_matmul(q, s, wo, ws, jnp.bfloat16),
            want_q,
            want_scale,
            w_o,
            w_s,
        ),
        np.float32,
    )
    row_max = np.abs(want).max(axis=1, keepdims=True)
    assert np.all(np.abs(got - want) <= 2.0**-7 * row_max)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("tokens", "heads", "latent", "v"),
    [
        (128, 64, 512, 256),  # one 128-token block: no step with both phases
        (384, 64, 512, 256),  # three 128-token blocks
        (1024, 64, 512, 256),
        (2048, 64, 512, 256),  # eight 256-token blocks: the input ring wraps
        (768, 48, 128, 128),  # three blocks of three head slices: the ring wraps
        (256, 8, 128, 128),  # one slice of four head pairs
    ],
)
def test_uv_quant_matches_quantize_tensor_of_bmm(tokens, heads, latent, v):
    """x_q and x_scale equal `quantize_tensor` of the bmm rows, bit for bit."""
    attn, w_uv, w_o, _ = _inputs(tokens, heads=heads, latent=latent, v=v)
    x_q, x_scale = jax.jit(project_uv.fused_project_uv_quant, static_argnums=2)(
        attn, w_uv, w_o.dtype
    )
    want_q, want_scale = _served_jit(
        lambda a, w: quantize_tensor(jax.lax.optimization_barrier(_bmm_rows(a, w)), F8),
        attn,
        w_uv,
    )
    assert float(x_scale[5, 0]) == 1.0
    np.testing.assert_array_equal(_bits(x_q), _bits(want_q))
    np.testing.assert_array_equal(np.asarray(x_scale), np.asarray(want_scale))


@pytest.mark.tpu_test
def test_bit_for_bit_check_catches_a_one_ulp_scale():
    """Positive control: the comparison above fails on a scale off by one ulp in
    a single row."""
    attn, w_uv, w_o, _ = _inputs(128)
    _, x_scale = project_uv.fused_project_uv_quant(attn, w_uv, w_o.dtype)
    _, want_scale = _served_jit(
        lambda a, w: quantize_tensor(jax.lax.optimization_barrier(_bmm_rows(a, w)), F8),
        attn,
        w_uv,
    )
    np.testing.assert_array_equal(np.asarray(x_scale), np.asarray(want_scale))
    bumped = x_scale.at[7].set(jnp.nextafter(x_scale[7], jnp.inf))
    assert not np.array_equal(np.asarray(bumped), np.asarray(want_scale))


@pytest.fixture
def tpu7x_info(monkeypatch):
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )


def test_uv_quant_refuses_a_32_bit_input(tpu7x_info):
    """Heads are read in pairs from 32-bit words of the bf16 input."""
    attn = jax.ShapeDtypeStruct((256, 64, 512), jnp.float32)
    w_uv = jax.ShapeDtypeStruct((64, 512, 256), jnp.float32)
    with pytest.raises(ValueError, match="16-bit"):
        jax.eval_shape(
            lambda a, w: project_uv.fused_project_uv_quant(a, w, F8), attn, w_uv
        )


def test_uv_quant_plan_refuses_a_32_bit_input(tpu7x_info):
    assert project_uv._uv_quant_plan(1024, 64, 512, 256, itemsize=4) is None
    assert not project_uv.can_use_fused_project_uv_quant(1024, 64, 512, 256, 4)


@pytest.mark.parametrize(
    ("shape", "plan"),
    [
        ((4096, 64, 512, 256), (256, 16)),
        ((1024, 64, 512, 256), (256, 16)),
        ((384, 64, 512, 256), (128, 16)),
        ((512, 8, 512, 256), (256, 8)),  # all heads in one slice
        ((64, 64, 512, 256), None),  # decode: under one token block
        ((300, 64, 512, 256), None),  # not whole blocks
        ((4096, 60, 512, 256), None),  # not whole 8-head groups
        ((4096, 64, 576, 256), None),  # latent not lane-aligned
        ((512, 160, 512, 256), None),  # W_UV alone 40 MiB: over VMEM
    ],
)
def test_uv_quant_plan(tpu7x_info, shape, plan):
    assert project_uv._uv_quant_plan(*shape) == plan
    assert project_uv.can_use_fused_project_uv_quant(*shape) is (plan is not None)


def test_uv_o_proj_keeps_xla_under_one_token_block(tpu7x_info):
    """A decode bucket lowers to the XLA bmm and quantized matmul, a prefill
    bucket to the kernel and the prequantized matmul."""
    s = jax.ShapeDtypeStruct

    def jaxpr(tokens):
        args = (
            s((tokens, 64 * 512), jnp.bfloat16),
            s((64, 512, 256), jnp.bfloat16),
            s((64 * 256, 6144), F8),
            s((6144,), jnp.float32),
        )
        return str(jax.make_jaxpr(project_uv.mla_uv_o_proj)(*args))

    assert "pallas_call" not in jaxpr(64)
    assert "pallas_call" in jaxpr(1024)


def test_uv_quant_blocks_step_down_when_256_does_not_fit():
    assert project_uv._uv_quant_blocks(4096, 56, lambda b, g: b < 256) == (128, 56)
