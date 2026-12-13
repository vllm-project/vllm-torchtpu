# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""indexer_qprep.indexer_qb_q_prep (wq_b matmul + q prep in one kernel) vs
the two ops it replaces: `xla_prequantized_matmul` then `indexer_q_prep`.

On CPU the kernel runs in interpret mode with integer-valued fp8 operands, so
every dot is exact whatever its summation order and the test checks the
layout, head order and scale plumbing. On a TPU the operands are random and
the dot's f32 summation order is part of the comparison."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import indexer_qprep as K
from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

H, D, R, QR = 32, 128, 64, 2048  # GLM-5.2 indexer heads, head dim, rope, q_lora
FP8 = jnp.float8_e4m3fn


def _operands(t, seed, exact):
    rng = np.random.default_rng(seed)
    if exact:
        x = rng.integers(-4, 5, (t, QR)).astype(np.float32)
        w = rng.integers(-4, 5, (QR, H * D)).astype(np.float32)
    else:
        x = np.clip(rng.standard_normal((t, QR), np.float32) * 100, -448, 448)
        w = np.clip(rng.standard_normal((QR, H * D), np.float32) * 60, -448, 448)
    x[-1] = 0.0  # padding token: every head's scale 0
    xs = rng.uniform(1e-3, 2e-2, (t, 1)).astype(np.float32)
    ws = rng.uniform(1e-6, 2e-5, (H * D,)).astype(np.float32)
    ang = rng.integers(0, 1 << 19, (t, 1)) / (10000 ** (np.arange(0, R, 2) / R))
    cos, sin = np.cos(ang), np.sin(ang)
    c = np.concatenate([cos, cos, np.ones((t, D - R))], -1)
    s = np.concatenate([-sin, sin, np.zeros((t, D - R))], -1)
    return (
        jnp.asarray(x, FP8),
        jnp.asarray(xs),
        jnp.asarray(w, FP8),
        jnp.asarray(ws),
        jnp.asarray(c, jnp.bfloat16),
        jnp.asarray(s, jnp.bfloat16),
    )


def _bits(x):
    it = {1: jnp.uint8, 4: jnp.uint32}[jnp.dtype(x.dtype).itemsize]
    return np.asarray(jax.lax.bitcast_convert_type(x, it))


@pytest.mark.parametrize("t", [256, 640, 2048])
def test_qb_q_prep_matches_separate_ops(t):
    on_tpu = jax.devices()[0].platform == "tpu"
    x8, xs, w8, ws, c, s = _operands(t, seed=t, exact=not on_tpu)
    assert K.supports_qb_q_prep(t, QR, H * D, H, D, R)
    got = K.indexer_qb_q_prep(
        x8, xs, w8, ws, c, s, n_head=H, rope_dim=R, interpret=not on_tpu
    )
    q = xla_prequantized_matmul(x8, xs, w8, ws)
    want = K.indexer_q_prep(q, c, s, n_head=H, rope_dim=R, interpret=not on_tpu)
    for g, w in zip(got, want):
        assert g.shape == w.shape
        assert int((_bits(g) != _bits(w)).sum()) == 0
