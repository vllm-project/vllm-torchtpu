# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for shared_gate_up (FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP).

On a TPU, at GLM-5.2's shared-expert shapes, the kernel's fp8 rows and scales are
bit for bit the XLA chain it replaces: ``xla_prequantized_matmul`` (the shared
gate_up_proj on the norm's rows), the runner's SiluAndMul and ``quantize_tensor``.
On CPU, in interpret mode at a small shape, every row tile and column chunk lands
where the same arithmetic (one rounding of silu * up) puts it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
    shared_gate_up as sgu,
)
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
)

FP8 = jnp.float8_e4m3fn
ZERO_ROWS = 7


def _on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


@pytest.fixture
def tpu():
    """A TPU to run on (asked at run time: a backend started at collection
    would claim the TPU for the whole session)."""
    if not _on_tpu():
        pytest.skip("needs a TPU")


def _operands(tokens, hidden, inter, seed=0):
    """The norm's fp8 rows and scales (the last rows zero, as padded tokens
    leave them) and a per-channel fp8 gate/up weight."""
    rng = np.random.default_rng(seed)
    x = np.clip(rng.standard_normal((tokens, hidden), np.float32) * 64, -448, 448)
    x[-ZERO_ROWS:] = 0
    x_scale = rng.uniform(1e-3, 2e-2, (tokens, 1)).astype(np.float32)
    w = np.clip(rng.standard_normal((hidden, 2 * inter), np.float32) * 64, -448, 448)
    w_scale = rng.uniform(1e-6, 2e-5, (2 * inter,)).astype(np.float32)
    return (
        jnp.asarray(x).astype(FP8),
        jnp.asarray(x_scale),
        jnp.asarray(w).astype(FP8),
        jnp.asarray(w_scale),
    )


@jax.jit
def _reference(x_q, x_scale, w, w_scale):
    inter = w.shape[1] // 2
    gate_up = xla_prequantized_matmul(x_q, x_scale, w, w_scale, jnp.bfloat16)
    mid = sgu.silu_and_mul(gate_up[:, :inter], gate_up[:, inter:])
    return quantize_tensor(mid, FP8)


def _assert_bits_equal(got, want):
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype
        size = jnp.dtype(g.dtype).itemsize
        as_int = {1: jnp.uint8, 4: jnp.uint32}[size]
        diff = np.asarray(
            jax.lax.bitcast_convert_type(g, as_int)
            != jax.lax.bitcast_convert_type(w, as_int)
        )
        assert not diff.any(), f"{diff.sum()} of {diff.size} elements differ"


@pytest.mark.parametrize("tokens", [1024, 2048, 2560, 3072, 3584, 4096])
def test_bitwise_xla_chain_glm52(tpu, tokens):
    operands = _operands(tokens, 6144, 2048, seed=tokens)
    got = jax.jit(sgu.shared_gate_up_quant)(*operands)
    _assert_bits_equal(got, _reference(*operands))
    assert np.all(np.asarray(got[1])[-ZERO_ROWS:] == 1.0)


def test_one_ulp_off_is_caught(tpu):
    """Positive control: a scale one ulp off changes the rows."""
    operands = _operands(1024, 6144, 2048)
    x_q, x_scale, w, w_scale = operands
    bumped = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(x_scale, jnp.uint32) + 1, jnp.float32
    )
    got = jax.jit(sgu.shared_gate_up_quant)(x_q, bumped, w, w_scale)
    with pytest.raises(AssertionError):
        _assert_bits_equal(got, _reference(*operands))


def test_interpret_tiles_and_chunks():
    """Two row tiles and two column chunks, zero rows included, bit for bit the
    kernel's arithmetic written over the whole array."""
    x_q, x_scale, w, w_scale = _operands(1024, 256, 1024)
    got = sgu.shared_gate_up_quant(x_q, x_scale, w, w_scale, interpret=True)
    acc = jnp.dot(x_q, w, preferred_element_type=jnp.float32)
    gate_up = (acc * x_scale * w_scale[None, :]).astype(jnp.bfloat16)
    mid = sgu._silu_and_mul_f32(gate_up[:, :1024], gate_up[:, 1024:])
    amax = jnp.max(jnp.abs(mid), axis=-1, keepdims=True).astype(jnp.float32)
    scale = amax * jnp.float32(1.0 / 448.0)
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    q = jnp.clip(mid.astype(jnp.float32) / scale, -448.0, 448.0).astype(FP8)
    _assert_bits_equal(got, (q, scale))
    assert np.all(np.asarray(got[1])[-ZERO_ROWS:] == 1.0)


def test_unsupported_shapes():
    assert sgu.unsupported_reason(1000, 6144, 2048) is not None
    assert sgu.unsupported_reason(4096, 6144, 2000) is not None
