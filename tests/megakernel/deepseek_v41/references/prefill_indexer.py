# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/prefill_indexer.py``: queries and scores."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels.prefill_indexer import (
    F32,
    FP8,
    HEADS,
)

from . import indexer as indexer_ref


def reference_query(qr, wq_b, wq_b_scale, x, weights_proj, rope):
    """(q8 values FP32 [rows, 32, 128], folded weights FP32 [rows, 32]);
    ``wq_b_scale`` in any shape of the 4096 column scales."""
    scale = jnp.asarray(wq_b_scale).reshape(-1)
    return indexer_ref.reference_query(qr, wq_b, scale, x, weights_proj, rope)


def reference_scores(q8, weights, keys, key_scales):
    """FP32 [rows, n] scores with this phase's head-sum order: per-head FP32
    logits (the kernel's FP8 x FP8 dot: on a TPU the MXU's, not the exact
    products) rounded to BF16, ReLU, times the BF16 weights, four partial sums
    over ``h % 4``, ``(s0 + s1) + (s2 + s3)``, times the key scale."""
    logits = lax.dot_general(
        jnp.asarray(q8, F32).astype(FP8),
        jnp.asarray(keys, F32).astype(FP8),
        (((2,), (1,)), ((), ())),
        preferred_element_type=F32,
    )
    # The BF16 rounding forced (XLA's excess precision drops a convert pair).
    relu = jnp.maximum(
        lax.reduce_precision(logits, exponent_bits=8, mantissa_bits=7), 0.0
    )
    terms = relu * jnp.asarray(weights, F32)[:, :, None]
    partial = [terms[:, a] for a in range(4)]
    for h in range(4, HEADS):
        partial[h % 4] = partial[h % 4] + terms[:, h]
    total = (partial[0] + partial[1]) + (partial[2] + partial[3])
    return total * jnp.asarray(key_scales, F32)[None, :]
