# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""indexer_qprep's "dmajor" body vs the "bf16" body it replaced as the
default: the same ops on the same bf16 values, so (q8, scale) agree bit for
bit. On CPU both run in interpret mode; on a TPU, compiled (the served
comparison against the torch path is test_indexer_qprep.py's
test_variants_bit_exact)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import indexer_qprep as K

H, D, R = 32, 128, 64  # GLM-5.2 indexer: index_n_heads, index_head_dim, rope


def _operands(t, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((t, H * D), np.float32)
    q *= 10.0 ** rng.uniform(-2, 2, (t, 1)).astype(np.float32)
    q[0, 3 * D : 4 * D] = 0.0  # all-zero (token, head) row: scale 0
    q[-1] = 0.0  # padding token
    ang = rng.integers(0, 1 << 19, (t, 1)) / (10000 ** (np.arange(0, R, 2) / R))
    cos, sin = np.cos(ang), np.sin(ang)
    c = np.concatenate([cos, cos, np.ones((t, D - R))], -1)
    s = np.concatenate([-sin, sin, np.zeros((t, D - R))], -1)
    return tuple(jnp.asarray(a, jnp.bfloat16) for a in (q, c, s))


def _bits(x):
    it = {1: jnp.uint8, 4: jnp.uint32}[jnp.dtype(x.dtype).itemsize]
    return np.asarray(jax.lax.bitcast_convert_type(x, it))


@pytest.mark.parametrize("t", [128, 384, 1024, 2048])
def test_dmajor_matches_bf16_body(t):
    interpret = jax.devices()[0].platform != "tpu"
    args = _operands(t, seed=t)
    got = K.indexer_q_prep(
        *args, n_head=H, rope_dim=R, variant="dmajor", interpret=interpret
    )
    want = K.indexer_q_prep(
        *args, n_head=H, rope_dim=R, variant="bf16", interpret=interpret
    )
    for g, w in zip(got, want):
        assert g.shape == w.shape
        assert int((_bits(g) != _bits(w)).sum()) == 0
