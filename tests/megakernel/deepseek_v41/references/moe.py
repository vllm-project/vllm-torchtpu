# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/moe.py``: routing and every rank's MoE partial."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels import dense
from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    dot_f32,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.moe import (
    BF16,
    F32,
    SWIGLU_LIMIT,
    MoESpec,
)

from . import experts as experts_ref


def _bf16(x):
    """Round to BF16 in a way XLA cannot fold away (a bare f32 -> bf16 -> f32
    round trip can be dropped by compiled XLA)."""
    return lax.reduce_precision(x.astype(F32), exponent_bits=8, mantissa_bits=7)


def reference_route(spec: MoESpec, x, gate_weight, bias, valid_rows, *, scale=None):
    """Router in plain JAX, as the kernel computes it: (weights, ids)."""
    logits = lax.dot_general(
        jnp.asarray(x, BF16),
        jnp.asarray(gate_weight, BF16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=F32,
    )
    valid = jnp.arange(x.shape[0])[:, None] < valid_rows
    return routed.route(
        _bf16(logits),
        jnp.asarray(bias, F32).reshape(1, -1),
        topk=spec.topk,
        scale=spec.route_scale if scale is None else scale,
        valid=valid,
    )


def _shared_terms(spec: MoESpec, x, w13, s13, w2, s2):
    """Every rank's shared down partial [ranks, rows, H] FP32 (the down input
    quantized with the rank's or the ranks' row maxima, ``spec.shared_rowmax``)."""
    s, sw = spec.shared, spec.shared_width
    q, xs = dense.quantize_rows(jnp.asarray(x, BF16), "reciprocal")
    h = _bf16((dot_f32(q, jnp.asarray(w13)) * xs) * jnp.asarray(s13, F32)[None, :])
    gate, up = h[:, :s].astype(BF16), h[:, s:].astype(BF16)
    gate = jnp.minimum(gate, jnp.bfloat16(SWIGLU_LIMIT))
    up = jnp.clip(up, jnp.bfloat16(-SWIGLU_LIMIT), jnp.bfloat16(SWIGLU_LIMIT))
    sig = _bf16(1.0 / (jnp.exp(-gate.astype(F32)) + 1.0))
    mid = _bf16(_bf16(gate.astype(F32) * sig) * up.astype(F32))
    parts = []
    whole = dense.row_scale(dense.row_amax(mid), "reciprocal")
    for r in range(spec.ranks):
        cols = slice(r * sw, (r + 1) * sw)
        scale = whole if spec.shared_rowmax == "global" else None
        hq, hs = dense.quantize_rows(mid[:, cols], "reciprocal", scale)
        acc = dot_f32(hq, jnp.asarray(w2)[cols])
        parts.append((acc * hs) * jnp.asarray(s2, F32)[None, :])
    return jnp.stack(parts)


def reference_partials(spec: MoESpec, x, router, shared, stock_experts, valid_rows):
    """Every rank's FP32 partial as the kernel forms it, in plain JAX.

    ``router`` = (gate [E, H], bias [E]); ``shared`` = stock (w13, s13, w2,
    s2); ``stock_experts`` = (w13 FP4 [E, H, 2I], w1s [E, H/512, 2I], w2 FP4
    [E, I, H], w2s [E, I/512, H]). Returns [ranks, rows, H] FP32.
    """
    weights, ids = reference_route(spec, x, router[0], router[1], valid_rows)
    weights, ids = np.asarray(weights), np.asarray(ids)
    xb = jnp.asarray(x, BF16)
    out = np.array(_shared_terms(spec, xb, *shared))
    rw13, rw1s, rw2, rw2s = stock_experts
    es = spec.expert_spec
    for e in np.unique(ids[ids < spec.experts]):
        e = int(e)
        w_e = np.where(ids == e, weights, 0.0).sum(axis=1).astype(np.float32)
        if spec.layout == "ep":
            term = experts_ref.reference_expert(
                xb,
                w_e,
                rw13[e],
                rw1s[e],
                rw2[e],
                rw2s[e],
                logical=spec.logical,
                fp8_wire=False,
            )
            out[e // spec.local_experts] += np.asarray(term)
            continue
        group = e // es.local_experts * spec.split
        for r in range(group, group + spec.split):
            blob = routed.pack_tp(
                es,
                r,
                np.asarray(rw13[e : e + 1]),
                np.asarray(rw1s[e : e + 1]),
                np.asarray(rw2[e : e + 1]),
                np.asarray(rw2s[e : e + 1]),
            )
            out[r] += np.asarray(experts_ref.reference_tp_term(es, r, blob[0], xb, w_e))
    return out
