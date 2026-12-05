# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The orders of ``kernels/xla_forms.py`` in plain JAX, for checks."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels.xla_forms import (
    BF16,
    F32,
    LANES,
    block_tiles,
)


def reference_lane_sum(x):
    """:func:`lane_sum` in plain JAX: FP32 ``[r, 128]`` -> ``[r, 1]``."""
    w = x.reshape(x.shape[0], LANES // 8, 8)
    acc = w[:, 0]
    for i in range(1, LANES // 8):
        acc = acc + w[:, i]
    for h in (4, 2, 1):
        acc = acc[:, :h] + acc[:, h : 2 * h]
    return acc


def reference_row_sum(x, rows: int | None = None):
    """:func:`row_sum` in plain JAX: FP32 ``[r, n]`` -> ``[r, 1]``."""
    per = block_tiles(x.shape[1], rows)
    tiles = [x[:, j : j + LANES] for j in range(0, x.shape[1], LANES)]
    total = None
    for b in range(0, len(tiles), per):
        acc = tiles[b]
        for t in tiles[b + 1 : b + per]:
            acc = acc + t
        block = reference_lane_sum(acc)
        total = block if total is None else total + block
    return total


def reference_rms_norm(values, gamma, eps, rows: int | None = None):
    """:func:`native_rms_norm` in plain JAX (the inner BF16 rounding forced:
    XLA drops an ``astype`` pair under excess precision)."""
    n = values.shape[-1]
    mean = reference_row_sum(values * values, rows) * jnp.float32(1.0 / n)
    normalized = lax.reduce_precision(
        values * lax.rsqrt(mean + eps), exponent_bits=8, mantissa_bits=7
    )
    return (normalized * gamma.astype(F32)).astype(BF16)
