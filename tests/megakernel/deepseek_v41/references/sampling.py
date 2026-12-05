# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/sampling.py``: one sampled token per row."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels.sampling import (
    ACCEPT_U,
    EXCLUDE,
    F32,
    I32,
    INV_T,
    KEY,
    gumbel,
)


def reference_sample(logits, table) -> np.ndarray:
    """The head's rule over full FP32 ``logits`` [rows, vocab] and the
    per-row ``table`` (NumPy view of :func:`row_table`), in XLA on the
    host: greedy rows the lowest-id argmax, sampled rows the Gumbel-max
    with the excluded token removed, tested rows their excluded token when
    ``log p_T > log u``."""
    logits = jnp.asarray(logits, F32)
    table = jnp.asarray(table, I32)
    rows, vocab = logits.shape
    inv_t = lax.bitcast_convert_type(table[:rows, INV_T], F32)[:, None]
    key = table[:rows, KEY][:, None]
    exclude = table[:rows, EXCLUDE][:, None]
    accept_u = lax.bitcast_convert_type(table[:rows, ACCEPT_U], F32)
    ids = jnp.arange(vocab, dtype=I32)[None, :]
    scaled = logits * inv_t
    noisy = jnp.where(ids == exclude, -jnp.inf, scaled + gumbel(key, ids))
    value = jnp.where(inv_t > 0, noisy, logits)
    pick = jnp.argmax(value, axis=1).astype(I32)
    lse = jax.nn.logsumexp(scaled, axis=1)
    at = jnp.take_along_axis(scaled, jnp.maximum(exclude, 0), axis=1)[:, 0]
    tested = (inv_t[:, 0] > 0) & (accept_u > 0) & (exclude[:, 0] >= 0)
    accept = tested & (at - lse > jnp.log(jnp.where(accept_u > 0, accept_u, 1.0)))
    return np.asarray(jnp.where(accept, exclude[:, 0], pick))
