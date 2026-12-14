# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for fused_add_rmsnorm.rms_norm_quant (TPU_PREFILL_QA_NORM_QUANT, and
without y for TPU_PREFILL_QA_NORM_QB_ROPE).

`(y, y_q, scale)` must be bit for bit the served graph's: `rms_norm`'s ops on
the q latent columns of the qkv_a output, then `quantize_tensor` of the bf16
result, compiled as torch_tpu compiles it (no XLA excess precision). On a TPU
at GLM-5.2's buckets with the kernel's own sum of squares; on CPU in interpret
mode with the statistic handed in (the CPU sum need not add in TPU order).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_add_rmsnorm import rms_norm_quant
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

FP8 = jnp.float8_e4m3fn
# GLM-5.2's q/kv_a projection output: q latent, kv latent, rope key.
Q_RANK, WIDTH = 2048, 2624
EPS = 1e-6


def _on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


def _operands(tokens, seed=0):
    rng = np.random.default_rng(seed)
    qkv = rng.standard_normal((tokens, WIDTH), np.float32)
    qkv[:, :Q_RANK] *= 0.02 * (1 + 30 * rng.random((tokens, 1)))
    w = 1 + 0.3 * rng.standard_normal(Q_RANK).astype(np.float32)
    return jnp.asarray(qkv, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16)


def _inv_rms(qkv):
    x = qkv[:, :Q_RANK].astype(jnp.float32)
    return jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)


def _served(qkv, w, inv=None):
    """`rms_norm` (vllm.ir) then `quantize_tensor`, op for op."""
    x = qkv[:, :Q_RANK].astype(jnp.float32)
    if inv is None:
        inv = _inv_rms(qkv)
    y = (x * inv).astype(jnp.bfloat16) * w
    return (y, *quantize_tensor(y, FP8))


def _served_jit(fn, *args):
    return (
        jax.jit(fn)
        .lower(*args)
        .compile(compiler_options={"xla_allow_excess_precision": False})(*args)
    )


def _differing(a, b):
    def bits(x):
        it = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32}[jnp.dtype(x.dtype).itemsize]
        return jax.lax.bitcast_convert_type(x, it)

    return [int(jnp.sum(bits(x) != bits(y))) for x, y in zip(a, b)]


def _kernel(emit_y, *args, flat_scale=False, **kw):
    """rms_norm_quant's outputs in `_served`'s order; without y, (y_q, scale)."""
    y, y_q, scale = rms_norm_quant(
        *args, eps=EPS, emit_y=emit_y, flat_scale=flat_scale, **kw
    )
    if flat_scale:
        scale = scale.reshape(-1, 1)
    return (y, y_q, scale) if emit_y else (y_q, scale)


def _want(emit_y, outs):
    return outs if emit_y else outs[1:]


@pytest.mark.tpu_test
@pytest.mark.parametrize("emit_y,flat_scale", [(True, False), (False, True)])
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 2560, 3072, 3584, 4096])
def test_bitwise_served_graph_glm52(tokens, emit_y, flat_scale):
    if not _on_tpu():
        pytest.skip("needs a TPU")
    qkv, w = _operands(tokens, seed=tokens)
    want = _want(emit_y, _served_jit(_served, qkv, w))
    got = _served_jit(lambda q, v: _kernel(emit_y, q, v, flat_scale=flat_scale), qkv, w)
    assert _differing(got, want) == [0] * len(want)


@pytest.mark.tpu_test
def test_one_ulp_off_is_caught():
    if not _on_tpu():
        pytest.skip("needs a TPU")
    qkv, w = _operands(1024)
    want = _served_jit(_served, qkv, w)
    w_ulp = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(w, jnp.uint16) ^ jnp.uint16(1), jnp.bfloat16
    )
    got = _served_jit(
        lambda q, v: rms_norm_quant(q, v, eps=EPS, emit_y=True), qkv, w_ulp
    )
    assert _differing(got, want)[0] > 0


@pytest.mark.parametrize("emit_y,flat_scale", [(True, False), (False, True)])
@pytest.mark.parametrize("tokens", [256, 512, 1024])
def test_interpret_matches_served_graph(tokens, emit_y, flat_scale):
    if _on_tpu():
        pytest.skip("interpret mode is a host-only check")
    qkv, w = _operands(tokens, seed=tokens)
    inv = _served_jit(_inv_rms, qkv)
    want = _want(emit_y, _served_jit(_served, qkv, w, inv))
    got = _served_jit(
        lambda q, v, i: _kernel(emit_y, q, v, i, flat_scale=flat_scale, interpret=True),
        qkv,
        w,
        inv,
    )
    assert _differing(got, want) == [0] * len(want)
