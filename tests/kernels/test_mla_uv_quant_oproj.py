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
"""TPU_PREFILL_UV_QUANT_OPROJ's kernels vs the bmm + o_proj they replace:
`fused_project_uv_quant` (W_UV and o_proj's activation quant) and
`prequantized_matmul_pallas` (o_proj)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.project_uv import (
    _uv_quant_blocks,
    can_use_fused_project_uv_quant,
    fused_project_uv_quant,
)
from vllm_torchtpu.kernels.quantized_matmul.fp8_prequant import (
    _blocks,
    can_use_prequantized_matmul_pallas,
    prequantized_matmul_pallas,
)
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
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
    """``fn`` compiled as torch_tpu compiles the served graph: without excess
    precision, so every bf16 rounding written in it stays."""
    return (
        jax.jit(fn)
        .lower(*args)
        .compile(compiler_options={"xla_allow_excess_precision": False})(*args)
    )


def _want_quant(attn, w_uv):
    return _served_jit(lambda a, w: quantize_tensor(_bmm_rows(a, w), F8), attn, w_uv)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_uv_quant_oproj_matches_bmm_and_o_proj_bit_for_bit(tokens):
    """Both kernels together equal `xla_quantized_matmul(bmm rows)`, the
    o_proj the bucket ran before, bit for bit, at every prefill bucket."""
    attn, w_uv, w_o, w_s = _inputs(tokens)

    def both(attn, w_uv, w_o, w_s):
        want = xla_quantized_matmul(_bmm_rows(attn, w_uv), w_o, w_s)
        x_q, x_scale = fused_project_uv_quant(attn, w_uv, w_o.dtype)
        got = prequantized_matmul_pallas(x_q, x_scale, w_o, w_s, attn.dtype)
        # Keep XLA from fusing either side into the other's consumer.
        return jax.lax.optimization_barrier((got, want))

    got, want = _served_jit(both, attn, w_uv, w_o, w_s)
    np.testing.assert_array_equal(
        np.asarray(got, np.float32), np.asarray(want, np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("tokens", "heads", "latent", "v"),
    [
        (128, 64, 512, 256),  # one 128-token block: no step with both phases
        (384, 64, 512, 256),  # three 128-token blocks
        (512, 64, 512, 256),
        (1024, 64, 512, 256),
        (2048, 64, 512, 256),
        (2560, 64, 512, 256),
        (3072, 64, 512, 256),
        (3584, 64, 512, 256),
        (4096, 64, 512, 256),
        (768, 48, 128, 128),  # three blocks of three head slices: the ring wraps
        (256, 8, 128, 128),  # one slice of four head pairs
    ],
)
def test_uv_quant_matches_quantize_tensor_of_bmm(tokens, heads, latent, v):
    """x_q and x_scale equal `quantize_tensor` of the bmm rows, bit for bit."""
    attn, w_uv, w_o, _ = _inputs(tokens, heads=heads, latent=latent, v=v)
    x_q, x_scale = jax.jit(fused_project_uv_quant, static_argnums=2)(
        attn, w_uv, w_o.dtype
    )
    want_q, want_scale = _want_quant(attn, w_uv)
    assert float(x_scale[5, 0]) == 1.0
    np.testing.assert_array_equal(_bits(x_q), _bits(want_q))
    np.testing.assert_array_equal(np.asarray(x_scale), np.asarray(want_scale))


@pytest.mark.tpu_test
def test_served_jit_keeps_bf16_roundings():
    """Positive control for `_served_jit`: a written bf16 rounding between two
    f32 multiplies is dropped by a default jit and kept by `_served_jit`."""
    a = jnp.linspace(1.0, 2.0, 4096, dtype=jnp.float32).astype(jnp.bfloat16)
    b = jnp.float32(1.0 + 2**-12)

    def f(a, b):
        return (a.astype(jnp.float32) * b).astype(jnp.bfloat16).astype(jnp.float32) * b

    strict = np.asarray(_served_jit(f, a, b))
    rounded = np.asarray(
        (np.asarray(a, np.float32) * np.float32(b)).astype(jnp.bfloat16), np.float32
    ) * np.float32(b)
    np.testing.assert_array_equal(strict, rounded)
    assert not np.array_equal(np.asarray(jax.jit(f)(a, b)), strict)


@pytest.mark.tpu_test
def test_bit_for_bit_check_catches_a_one_ulp_scale():
    """Positive control: the comparison above fails on a scale off by one ulp in
    a single row."""
    attn, w_uv, w_o, w_s = _inputs(512)
    x_q, x_scale = fused_project_uv_quant(attn, w_uv, w_o.dtype)
    bumped = x_scale.at[7].set(jnp.nextafter(x_scale[7], jnp.inf))
    got = prequantized_matmul_pallas(x_q, bumped, w_o, w_s, attn.dtype)
    want = xla_quantized_matmul(_bmm_rows(attn, w_uv), w_o, w_s)
    assert not np.array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


def _on_host(monkeypatch):
    """Run the kernels in interpret mode on the host, sized for tpu7x."""
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams()
        return pallas_call(*args, **kwargs)

    monkeypatch.setattr(pl, "pallas_call", interpreted)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )


def test_uv_quant_refuses_a_32_bit_input():
    """Heads are read in pairs from 32-bit words of the bf16 input."""
    attn = jax.ShapeDtypeStruct((256, 64, 512), jnp.float32)
    w_uv = jax.ShapeDtypeStruct((64, 512, 256), jnp.float32)
    with pytest.raises(ValueError, match="16-bit"):
        jax.eval_shape(lambda a, w: fused_project_uv_quant(a, w, F8), attn, w_uv)


def test_prequantized_matmul_on_host(monkeypatch):
    """Interpret mode: ``(x_q @ w_q) * x_scale * w_scale`` over several row and
    column blocks."""
    _on_host(monkeypatch)
    k1, k2, k3, k4 = jax.random.split(jax.random.key(1), 4)
    m, k, n = 1024, 256, 1536
    x_q = jnp.clip(jax.random.normal(k1, (m, k)) * 32, -440, 440).astype(F8)
    w_q = jnp.clip(jax.random.normal(k2, (k, n)) * 32, -440, 440).astype(F8)
    x_s = jax.random.uniform(k3, (m, 1), minval=1e-3, maxval=1e-2)
    w_s = jax.random.uniform(k4, (n,), minval=1e-3, maxval=1e-2)
    got = prequantized_matmul_pallas(x_q, x_s, w_q, w_s, jnp.float32)
    want = (
        (np.asarray(x_q, np.float64) @ np.asarray(w_q, np.float64))
        * np.asarray(x_s)
        * np.asarray(w_s)[None]
    )
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize(
    ("shape", "ok"),
    [
        ((4096, 64, 512, 256), True),
        ((512, 64, 512, 256), True),
        ((64, 64, 512, 256), False),  # under one token block
        ((300, 64, 512, 256), False),  # not whole blocks
        ((4096, 60, 512, 256), False),  # not whole 8-head groups
        ((4096, 64, 576, 256), False),  # latent not lane-aligned
    ],
)
def test_uv_quant_gate(shape, ok):
    assert can_use_fused_project_uv_quant(*shape) is ok


def test_uv_quant_blocks():
    """256-token blocks where the bucket divides them, else 128; 16-head input
    slices (whole bf16 tiles), else all heads in one."""
    assert _uv_quant_blocks(4096, 64) == (256, 16)
    assert _uv_quant_blocks(384, 64) == (128, 16)
    assert _uv_quant_blocks(512, 8) == (256, 8)
    # A large block whose VMEM does not fit steps down rather than refusing.
    assert _uv_quant_blocks(4096, 56, lambda b, g: b < 256) == (128, 56)


def test_uv_quant_refuses_what_vmem_cannot_hold(monkeypatch):
    """128 heads x 512 x 256 (W_UV alone 32 MiB) does not fit beside the
    blocks: a clear error, not a Mosaic one."""
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    attn = jax.ShapeDtypeStruct((512, 128, 512), jnp.bfloat16)
    w_uv = jax.ShapeDtypeStruct((128, 512, 256), jnp.bfloat16)
    with pytest.raises(ValueError, match="VMEM"):
        jax.eval_shape(lambda a, w: fused_project_uv_quant(a, w, F8), attn, w_uv)


def test_prequantized_matmul_blocks():
    """o_proj at 64 x 256 heads into 6144 takes the measured 512 x 1024 blocks;
    a bucket of 128 rows takes 128-row blocks; a weight no block fits refuses."""
    vmem = 56 * 1024 * 1024
    assert _blocks(4096, 16384, 6144, 1, vmem) == (512, 1024)
    assert _blocks(128, 16384, 6144, 1, vmem) == (128, 1024)
    # Half the VMEM: the column block steps down to one that fits.
    assert _blocks(4096, 16384, 6144, 1, vmem // 2) == (512, 256)
    assert can_use_prequantized_matmul_pallas(4096, 16384, 6144)
    assert not can_use_prequantized_matmul_pallas(4100, 16384, 6144)
    with pytest.raises(ValueError, match="fits"):
        _blocks(4096, 1 << 20, 6144, 1, vmem)
