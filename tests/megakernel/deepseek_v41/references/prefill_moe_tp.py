# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/prefill_moe_tp.py``: the expert-TP prefill MoE."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels.prefill_moe_tp import (
    BF16,
    F32,
    ROUTE_SCALE,
    PrefillMoETPSpec,
)

from . import experts as experts_ref
from . import prefill_moe as prefill_moe_ref


def reference_moe_tp(spec: PrefillMoETPSpec, x, router, blobs, valid, *, shared=None):
    """The kernel's numerics in plain JAX on window rows ``x`` [W, H]: the
    generic router, per rank the FP32 partial of its group's experts (``blobs``
    [ranks, local_experts, blob_rows, blob_lanes]; experts in ascending order),
    the FP32 sum over each chip's two ranks, the BF16 wire, the owner's FP32
    sum over the chips, then the EP form's
    combine. Returns (y BF16 [W, H], weights [W, 8], ids [W, 8])."""
    weights, ids = prefill_moe_ref.reference_route(x, router[0], router[1], valid)
    w_np, i_np = np.asarray(weights).T, np.asarray(ids).T
    es = spec.expert_spec()
    rows_n, hidden = x.shape
    xb = jnp.asarray(x, BF16)
    total = jnp.zeros((rows_n, hidden), F32)
    pair = jnp.zeros((rows_n, hidden), F32)
    for r in range(spec.ranks):
        shard = spec.shard(r)
        first = shard // spec.split * spec.local_experts
        partial = jnp.zeros((rows_n, hidden), F32)
        for e in range(first, first + spec.local_experts):
            rows, slots = np.nonzero(i_np[:, : spec.topk] == e)
            if len(rows) == 0:
                continue
            term = experts_ref.reference_tp_term(
                es, shard, blobs[r][e - first], xb[rows], jnp.asarray(w_np[rows, slots])
            )
            partial = partial.at[rows].add(term)
        pair = partial if r % 2 == 0 else pair + partial
        if r % 2:
            total = total + prefill_moe_ref._bf16(pair)
    y = prefill_moe_ref._bf16(prefill_moe_ref._bf16(total) * ROUTE_SCALE)
    if shared is not None:
        y = prefill_moe_ref._bf16(y + jnp.asarray(shared, BF16).astype(F32))
    return y.astype(BF16), weights.T, ids.T
