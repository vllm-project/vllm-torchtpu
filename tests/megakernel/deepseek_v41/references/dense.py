# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/dense.py``: the stock FP8 product."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels.dense import (
    F32,
    quantize_rows,
)


def reference(x, weight, scale, quant: str, row_scale_override=None):
    """The stock product in plain JAX: ``x`` [rows, k], ``weight`` FP8 [k, n],
    ``scale`` FP32 [n]; FP32 result before the output rounding."""
    q, factor = quantize_rows(jnp.asarray(x), quant, row_scale_override)
    acc = lax.dot_general(
        q, jnp.asarray(weight), (((1,), (0,)), ((), ())), preferred_element_type=F32
    )
    return (acc * factor) * jnp.asarray(scale)[None, :]
