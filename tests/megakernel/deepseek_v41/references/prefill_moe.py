# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/prefill_moe.py``: routing, routed and shared experts."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl

from vllm_torchtpu.megakernel.deepseek_v41.kernels import dense, prefill_build
from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    dot_f32,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.prefill_moe import (
    BF16,
    F32,
    FP8,
    FP8_MAX,
    ROUTE_SCALE,
    ROUTER_ROWS,
    SLOTS,
    in_spans,
    select_routes,
    xla_sigmoid,
)


def _bf16(x):
    """Round to BF16 in a way XLA cannot fold away."""
    return lax.reduce_precision(x.astype(F32), exponent_bits=8, mantissa_bits=7)


def reference_route(x, gate_weight, bias, valid):
    """The router in plain JAX on window rows ``x`` [W, H], ``valid`` [2 n]
    the live rows' spans (:func:`in_spans`): (weights [8, W], ids [8, W]) as
    :func:`select_routes`. The logits take the kernel's form:
    one sequential pass over the contraction per row (XLA's product of
    zero-padded :data:`ROUTER_ROWS`-row blocks). Config A's compiled gate
    accumulates in other orders at some row counts and then differs in a few
    BF16 logits per window."""
    xb, w = jnp.asarray(x, BF16), jnp.asarray(gate_weight, BF16)
    n = xb.shape[0]
    if n % ROUTER_ROWS:
        pad = jnp.zeros((ROUTER_ROWS - n % ROUTER_ROWS, xb.shape[1]), BF16)
        xb = jnp.concatenate([xb, pad])
    logits = jnp.concatenate(
        [
            lax.dot_general(
                xb[i : i + ROUTER_ROWS],
                w,
                (((1,), (1,)), ((), ())),
                preferred_element_type=F32,
            )
            for i in range(0, xb.shape[0], ROUTER_ROWS)
        ]
    )[:n]
    rows = in_spans(jnp.arange(n)[:, None], jnp.asarray(valid))
    return select_routes(
        _bf16(logits), jnp.asarray(bias, F32).reshape(1, -1), rows, topk=6
    )


@prefill_build.jit
def swiglu_in_kernel(gate, up):
    """``experts.swiglu`` in a Pallas kernel, where the stock fused EP kernel
    forms its intermediate: XLA's logistic differs from Mosaic's in the last
    FP32 bits, which can move a BF16 intermediate across a rounding midpoint."""

    def kernel(g_ref, u_ref, o_ref):
        o_ref[...] = routed.swiglu(g_ref[...], u_ref[...])

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(gate.shape, F32))(
        gate, up
    )


def rowquant_reference(x):
    """``experts.rowquant_fp8`` with every BF16 rounding explicit (compiled
    XLA may drop a BF16 rounding between two ops): (q FP8, scale [rows, 1])."""
    x = _bf16(x)
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale = amax / FP8_MAX
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    inverse = _bf16(jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0))
    q = jnp.where(usable, _bf16(x * inverse), 0.0).astype(FP8)
    return q, scale


def expert_wire(x_rows, w13, w1s, w2, w2s, *, logical, swiglu=routed.swiglu):
    """One expert's stock FP8 wire rows for ``x_rows`` [rows, H] BF16 in plain
    JAX (``w13`` / ``w2`` FP4 contraction-major, block scales): (q [rows, H]
    FP8, scale [rows, 1] FP32). ``swiglu`` evaluates ``experts.swiglu`` (on
    TPU, in a Pallas kernel: XLA's logistic differs from Mosaic's)."""
    block = routed.BLOCK
    q, s = rowquant_reference(jnp.asarray(x_rows, BF16))
    w13, w2 = jnp.asarray(w13).astype(FP8), jnp.asarray(w2).astype(FP8)
    w1s, w2s = jnp.asarray(w1s, F32), jnp.asarray(w2s, F32)
    hidden, n = w13.shape
    inter = n // 2
    # the kernel's column chunks (live columns only; a product's bits can
    # depend on its shape off TPU)
    live = min(inter, -(-logical // 256) * 256)
    chunks = [
        (base + c0, base + min(c0 + 1024, live))
        for base in (0, inter)
        for c0 in range(0, live, 1024)
    ]
    acc1 = jnp.zeros((q.shape[0], n), F32)
    for c0, c1 in chunks:
        acc = functools.reduce(
            jnp.add,
            [
                dot_f32(
                    q[:, b * block : (b + 1) * block],
                    w13[b * block : (b + 1) * block, c0:c1],
                )
                * w1s[b][None, c0:c1]
                for b in range(hidden // block)
            ],
        )
        acc1 = acc1.at[:, c0:c1].set(acc)
    mid = []
    for c0 in range(0, logical, block):
        c1 = min(c0 + block, logical)
        gate, up = acc1[:, c0:c1] * s, acc1[:, inter + c0 : inter + c1] * s
        mid.append(_bf16(swiglu(gate, up)))
    mq, ms = rowquant_reference(jnp.concatenate(mid, axis=1))
    acc2 = functools.reduce(
        jnp.add,
        [
            dot_f32(
                mq[:, b * block : min((b + 1) * block, logical)],
                w2[b * block : min((b + 1) * block, logical)],
            )
            * w2s[b][None]
            for b in range(-(-logical // block))
        ],
    )
    return rowquant_reference(acc2 * ms)


def reference_moe(
    x, router, stock_experts, valid, *, logical, shared=None, swiglu=routed.swiglu
):
    """Config A's prefill MoE in plain JAX on window rows ``x`` [W, H]: the
    generic router, each route's stock FP8 wire row, the owner's combine
    ``sum_k fp8 * (scale * weight)`` in FP32 slot order to BF16, times 1.5 in
    BF16, plus ``shared`` (BF16 [W, H]) in BF16. ``router`` = (gate [E, H],
    bias [E]); ``stock_experts`` = (w13 FP4 [E, H, 2I], w1s [E, H/512, 2I],
    w2 FP4 [E, I, H], w2s [E, I/512, H]). Returns (y [W, H] BF16, weights
    [W, 8], ids [W, 8])."""
    weights, ids = reference_route(x, router[0], router[1], valid)
    w_np, i_np = np.asarray(weights).T, np.asarray(ids).T
    rows_n, hidden = x.shape
    n_experts = router[0].shape[0]
    xb = jnp.asarray(x, BF16)
    wire = np.zeros((rows_n, SLOTS, hidden), np.float32)
    scale = np.zeros((rows_n, SLOTS), np.float32)
    rw13, rw1s, rw2, rw2s = stock_experts
    for e in np.unique(i_np[i_np < n_experts]):
        e = int(e)
        rows, slots = np.nonzero(i_np[:, :6] == e)
        # Zero rows up to a power of two, so op-by-op evaluation compiles once
        # per bucket (a row's bits do not depend on the other rows).
        n = len(rows)
        xr = jnp.zeros((1 << max(3, (n - 1).bit_length()), hidden), BF16)
        q, s = expert_wire(
            xr.at[:n].set(xb[rows]),
            rw13[e],
            rw1s[e],
            rw2[e],
            rw2s[e],
            logical=logical,
            swiglu=swiglu,
        )
        wire[rows, slots] = np.asarray(q.astype(F32))[:n]
        scale[rows, slots] = np.asarray(s)[:n, 0]
    wire, scale = jnp.asarray(wire), jnp.asarray(scale)
    coef = scale * jnp.asarray(w_np)
    acc = None
    for k in range(6):
        term = wire[:, k] * coef[:, k : k + 1]
        acc = term if acc is None else acc + term
    y = _bf16(_bf16(acc) * ROUTE_SCALE)
    if shared is not None:  # the shared expert's BF16 output [W, H]
        y = _bf16(y + jnp.asarray(shared, BF16).astype(F32))
    return y.astype(BF16), weights.T, ids.T


def pallas_dot(a, b):
    """``a @ b`` (FP8 x FP8 -> FP32) in one Pallas kernel: the MXU's form of
    the kernel's products of the same shapes."""

    def kernel(a_ref, b_ref, o_ref):
        o_ref[...] = dot_f32(a_ref[...], b_ref[...])

    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((a.shape[0], b.shape[1]), F32)
    )(a, b)


def kernel_form_dot(rows: int, cols: int):
    """The kernel's shared products: row chunks of ``rows``, column chunks of
    ``cols``, each a :func:`pallas_dot` on TPU (XLA's product elsewhere, where
    the kernel's interpret mode runs XLA's)."""
    on_tpu = jax.devices()[0].platform == "tpu"
    inner = pallas_dot if on_tpu else dot_f32

    def dot(a, b):
        out = []
        for r0 in range(0, a.shape[0], rows):
            out.append(
                jnp.concatenate(
                    [
                        inner(a[r0 : r0 + rows], b[:, c0 : c0 + cols])
                        for c0 in range(0, b.shape[1], cols)
                    ],
                    axis=1,
                )
            )
        return jnp.concatenate(out, axis=0)

    return dot


def shared_reference(x, w13, s13, w2, s2, *, sigmoid=xla_sigmoid, dot=None, dot2=None):
    """Config A's shared expert in plain JAX (op by op), every BF16 rounding
    explicit: x [rows, H] BF16, ``w13`` FP8 [H, 2 S] with ``s13`` [2 S],
    ``w2`` FP8 [S, H] with ``s2`` [H]. ``dot`` (FP8 x FP8 -> FP32) defaults
    to XLA's."""
    dot = dot or dot_f32
    dot2 = dot2 or dot
    si = w2.shape[0]
    q, xs = dense.quantize_rows(jnp.asarray(x, BF16), "divide")
    s13 = jnp.asarray(s13, F32).reshape(1, -1)
    acc = dot(q, jnp.asarray(w13))
    h = _bf16((acc * xs) * s13)
    lim = 10.0
    gate = jnp.minimum(h[:, :si], lim)
    up = jnp.clip(h[:, si:], -lim, lim) + 0.0
    sig = _bf16(sigmoid(gate))
    mid = _bf16(_bf16(gate * sig) * up)
    hq, hs = dense.quantize_rows(mid, "divide")
    acc = dot2(hq, jnp.asarray(w2))
    return _bf16((acc * hs) * jnp.asarray(s2, F32).reshape(1, -1)).astype(BF16)
