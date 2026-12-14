# SPDX-License-Identifier: Apache-2.0
"""The fused Engram gate is as close to an exact reference as the XLA path;
the gate alone is within one BF16 rounding step of XLA's."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.engram_gate import (
    engram_gate,
    engram_kv_gate,
    engram_kv_gate_reference,
)
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

EPS, CLAMP = 1e-20, 1e-6


def _xla_path(x, w, w_scale, hidden, q_weight, k_weight, mask):
    """The module's forward (common/engram.py) as XLA computes it."""
    heads, dim = hidden.shape[1:]
    kv = xla_quantized_matmul(x, w, w_scale)
    keys = kv[:, : heads * dim].reshape(-1, heads, dim).astype(jnp.float32)
    values = kv[:, heads * dim :].astype(jnp.float32)
    h = hidden.astype(jnp.float32)
    dot = (h * q_weight * k_weight * keys).sum(-1)
    dot *= jax.lax.rsqrt(jnp.square(h).mean(-1) + EPS)
    dot *= jax.lax.rsqrt(jnp.square(keys).mean(-1) + EPS) * dim**-0.5
    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), CLAMP))
    gate = jax.nn.sigmoid(jnp.where(dot < 0, -magnitude, magnitude)) * mask[:, None]
    return (h + gate[:, :, None] * values[:, None, :]).astype(hidden.dtype)


def _exact(x, w, w_scale, hidden, q_weight, k_weight, mask):
    """FP64 math on the module's rounded tensors: FP8 activations, BF16 kv."""
    heads, dim = hidden.shape[1:]
    a = np.asarray(x, np.float64)
    scale = np.abs(a).max(1, keepdims=True) / 448.0
    scale[scale == 0] = 1
    xq = np.asarray(
        jnp.asarray(np.clip(a / scale, -448, 448), jnp.float32).astype(
            jnp.float8_e4m3fn
        ),
        np.float64,
    )
    kv = (xq @ np.asarray(w, np.float64)) * scale * np.asarray(w_scale, np.float64)
    kv = np.asarray(jnp.asarray(kv, jnp.float32).astype(jnp.bfloat16), np.float64)
    keys = kv[:, : heads * dim].reshape(-1, heads, dim)
    values = kv[:, heads * dim :]
    h = np.asarray(hidden, np.float64)
    qk = np.asarray(q_weight, np.float64) * np.asarray(k_weight, np.float64)
    dot = (h * qk * keys).sum(-1)
    dot /= np.sqrt((h * h).mean(-1) + EPS)
    dot /= np.sqrt((keys * keys).mean(-1) + EPS) * dim**0.5
    magnitude = np.sqrt(np.maximum(np.abs(dot), CLAMP))
    gate = 1 / (1 + np.exp(-np.where(dot < 0, -magnitude, magnitude)))
    return h + (gate * np.asarray(mask)[:, None])[:, :, None] * values[:, None, :]


@pytest.mark.parametrize(
    "tokens,heads,dim,k_dim,window,tile,max_tokens",
    [
        pytest.param(128, 2, 256, 256, 128, 64, 64, id="small-interpret"),
        pytest.param(100, 2, 256, 256, 128, 64, 64, id="ragged-interpret"),
        # Two token tiles: the first head runs tile-major and quantizes the
        # second tile under the first, its last block clamped; ragged tail.
        pytest.param(136, 2, 256, 256, 128, 128, 2048, id="fused-interpret"),
        pytest.param(2048, 4, 5120, 6144, 1280, 512, 1024, id="prefill"),
    ],
)
def test_engram_gate_error_no_worse_than_xla(
    tokens, heads, dim, k_dim, window, tile, max_tokens
):
    interpret = jax.default_backend() != "tpu"
    if not interpret and tokens < 2048 or interpret and tokens >= 2048:
        pytest.skip("small shape interprets on CPU; the prefill shape runs on TPU")
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((tokens, k_dim)), jnp.bfloat16)
    w = jnp.asarray(
        rng.standard_normal((k_dim, (heads + 1) * dim)) * 30, jnp.float8_e4m3fn
    )
    w_scale = jnp.asarray(rng.uniform(1e-3, 2e-3, (heads + 1) * dim), jnp.float32)
    hidden = jnp.asarray(rng.standard_normal((tokens, heads, dim)), jnp.bfloat16)
    q_weight = jnp.asarray(1 + 0.1 * rng.standard_normal((heads, dim)), jnp.bfloat16)
    k_weight = jnp.asarray(1 + 0.1 * rng.standard_normal((heads, dim)), jnp.bfloat16)
    mask = jnp.asarray(rng.random(tokens) > 0.1, jnp.float32)
    args = (x, w, w_scale, hidden, q_weight, k_weight, mask)

    fused = engram_gate(
        *args,
        eps=EPS,
        clamp=CLAMP,
        window=window,
        token_tile=tile,
        quant_rows=min(64, tokens),
        max_tokens=max_tokens,
        interpret=interpret,
    )
    xla = jax.jit(_xla_path)(*args)
    exact = _exact(*args)
    fused_err = np.abs(np.asarray(fused, np.float64) - exact)
    xla_err = np.abs(np.asarray(xla, np.float64) - exact)
    assert fused_err.mean() <= xla_err.mean() * 1.05
    assert fused_err.max() <= xla_err.max() * 1.05 + 1e-6
    masked = ~np.asarray(mask, bool)
    np.testing.assert_array_equal(np.asarray(fused)[masked], np.asarray(hidden)[masked])


@pytest.mark.parametrize("tokens", [288, 2048])
def test_engram_gate_packed_rows_match_bf16_rows(tokens):
    """Packed staging words give the bits of the rows dequant_fp8_rows builds,
    including -0 bytes, byte-255 (invalid) and byte-0 scales and zero rows."""
    if jax.default_backend() != "tpu":
        pytest.skip("the packed prologue is validated on TPU")
    from vllm_torchtpu.models.vllm.deepseek_v41.common.engram_hbm import dequant

    heads, dim, k_dim, block = 4, 5120, 6144, 32
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, (tokens, k_dim), dtype=np.uint8)
    raw[(raw & 0x7F) == 0x7F] = 0x80
    raw[5] = 0
    scale = (127 + rng.integers(-12, 12, (tokens, k_dim // block))).astype(np.uint8)
    scale[rng.random(scale.shape) < 0.02] = 255
    scale[7] = 255
    scale[9, :3] = 0
    w = jnp.asarray(
        rng.standard_normal((k_dim, (heads + 1) * dim)) * 30, jnp.float8_e4m3fn
    )
    w_scale = jnp.asarray(rng.uniform(1e-3, 2e-3, (heads + 1) * dim), jnp.float32)
    hidden = jnp.asarray(rng.standard_normal((tokens, heads, dim)), jnp.bfloat16)
    q_weight = jnp.asarray(1 + 0.1 * rng.standard_normal((heads, dim)), jnp.bfloat16)
    k_weight = jnp.asarray(1 + 0.1 * rng.standard_normal((heads, dim)), jnp.bfloat16)
    mask = jnp.asarray(rng.random(tokens) > 0.1, jnp.float32)
    rest = (w, w_scale, hidden, q_weight, k_weight, mask)
    rows = dequant(jnp.asarray(raw), jnp.asarray(scale), block)
    expected = engram_gate(rows, *rest, eps=EPS, clamp=CLAMP)
    words = (jnp.asarray(raw.view(np.int32)), jnp.asarray(scale.view(np.int32)))
    actual = engram_gate(words, *rest, eps=EPS, clamp=CLAMP, block_size=block)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint16), np.asarray(expected).view(np.uint16)
    )


def test_engram_gate_empty_tokens():
    heads, dim, k_dim = 2, 256, 256
    x = jnp.zeros((0, k_dim), jnp.bfloat16)
    w = jnp.zeros((k_dim, (heads + 1) * dim), jnp.float8_e4m3fn)
    w_scale = jnp.ones(((heads + 1) * dim,), jnp.float32)
    hidden = jnp.zeros((0, heads, dim), jnp.bfloat16)
    q_weight = jnp.ones((heads, dim), jnp.bfloat16)
    k_weight = jnp.ones((heads, dim), jnp.bfloat16)
    mask = jnp.ones((0,), jnp.float32)
    out = engram_gate(
        x,
        w,
        w_scale,
        hidden,
        q_weight,
        k_weight,
        mask,
        eps=EPS,
        clamp=CLAMP,
        window=128,
    )
    assert out.shape == (0, heads, dim)
    assert out.dtype == jnp.bfloat16


M, D = 4, 5120


def _kv_gate_inputs(tokens: int, seed: int = 0):
    ks = jax.random.split(jax.random.PRNGKey(seed), 5)
    hidden = (jax.random.normal(ks[0], (tokens, M * D)) * 2).astype(jnp.bfloat16)
    kv = (jax.random.normal(ks[1], (tokens, (M + 1) * D)) * 0.3).astype(jnp.bfloat16)
    q = (1 + 0.1 * jax.random.normal(ks[2], (M, D))).astype(jnp.bfloat16)
    k = (1 + 0.1 * jax.random.normal(ks[3], (M, D))).astype(jnp.bfloat16)
    mask = jax.random.uniform(ks[4], (tokens,)) > 0.2
    return hidden, kv, q, k, mask


@pytest.mark.parametrize("tokens", [6, 16, 144, 200, 1024])
@pytest.mark.parametrize("masked", [False, True])
def test_kv_gate_matches_xla_gate_within_one_rounding(tokens, masked):
    hidden, kv, q, k, mask = _kv_gate_inputs(tokens)
    mask = mask if masked else None
    interpret = jax.default_backend() != "tpu"
    got = engram_kv_gate(
        hidden, kv, q, k, mask, eps=EPS, clamp=CLAMP, interpret=interpret
    )
    ref = engram_kv_gate_reference(hidden, kv, q, k, mask, eps=EPS, clamp=CLAMP)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    got32, ref32 = np.asarray(got, np.float32), np.asarray(ref, np.float32)
    # Reassociated sums and Mosaic transcendentals move the FP32 gate by a few
    # ulps: the output is at most one BF16 step off, plus that FP32 slack where
    # stream and gated value cancel.
    value = np.asarray(kv[:, M * D :], np.float32)
    operands = np.abs(np.asarray(hidden, np.float32)) + np.tile(np.abs(value), M)
    bound = np.abs(ref32) * 2.0**-7 + operands * 1e-5
    assert np.all(np.abs(got32 - ref32) <= bound)
    assert np.mean(got32 != ref32) < 1e-3
    if masked:
        closed = ~np.asarray(mask)
        np.testing.assert_array_equal(
            got32[closed], np.asarray(hidden, np.float32)[closed]
        )
