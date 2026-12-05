# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/attn_output.py``: the grouped output projection."""

from __future__ import annotations

import jax.numpy as jnp

from vllm_torchtpu.megakernel.deepseek_v41.kernels.attn_output import (
    BF16,
    GROUP_HEADS,
    GROUP_IN,
    O_LORA,
)

from . import collectives as collectives_ref
from . import dense as dense_ref


def reference(attn, wo_a, wo_a_scale, wo_b, wo_b_scale, ranks: int, algorithm: str):
    """Plain-JAX model of this layout's numerics: ``y`` per group from the
    stock group quantization (``wo_a_projection``'s numerics; pass the stock
    kernel's ``y`` to avoid XLA's BF16 division), rank-local wo_b rows, the
    all-reduce reference. ``attn`` [rows, 64, 512] BF16 or ``y`` [rows,
    8192] BF16."""
    rows = attn.shape[0]
    if attn.ndim == 3:
        groups = []
        for g in range(ranks):
            x = attn[:, g * GROUP_HEADS : (g + 1) * GROUP_HEADS]
            x = x.reshape(rows, GROUP_IN)
            cols = slice(g * O_LORA, (g + 1) * O_LORA)
            y = dense_ref.reference(x, wo_a[:, cols], wo_a_scale[cols], "group")
            groups.append(y.astype(BF16))
        y = jnp.concatenate(groups, axis=1)
    else:
        y = attn
    partials = []
    for g in range(ranks):
        cols = slice(g * O_LORA, (g + 1) * O_LORA)
        partials.append(
            dense_ref.reference(y[:, cols], wo_b[cols, :], wo_b_scale, "reciprocal")
        )
    return collectives_ref.reference_all_reduce(jnp.stack(partials), algorithm)
