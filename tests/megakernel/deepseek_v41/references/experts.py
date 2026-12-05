# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/experts.py``: one routed expert, EP and expert-TP."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    dot_f32,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.experts import (
    BF16,
    BLOCK,
    F32,
    FP8,
    LANES,
    PACK,
    SWIGLU_LIMIT,
    ExpertSpec,
    rowquant_fp8,
    swiglu,
    tp_columns,
    unfold_tail,
)


def reference_expert(
    x_rows, weights, w13, w1s, w2, w2s, *, logical, layout="ep", fp8_wire=True
):
    """One expert's stock term for rows ``x_rows`` [rows, H] (BF16) and routing
    ``weights`` [rows] in plain JAX (``w13``/``w2`` FP4 K-major, block scales).
    ``layout="tp"`` or no ``fp8_wire`` returns the term without the FP8 output
    wire."""
    q, s = rowquant_fp8(jnp.asarray(x_rows))
    w13 = jnp.asarray(w13).astype(FP8)
    w2 = jnp.asarray(w2).astype(FP8)
    hidden, n = w13.shape
    parts = []
    for b in range(hidden // BLOCK):
        part = dot_f32(
            q[:, b * BLOCK : (b + 1) * BLOCK], w13[b * BLOCK : (b + 1) * BLOCK]
        )
        parts.append(part * jnp.asarray(w1s)[b][None])
    acc1 = functools.reduce(jnp.add, parts)
    inter = n // 2
    chunks = []
    for c0 in range(0, logical, BLOCK):
        c1 = min(c0 + BLOCK, logical)
        gate, up = acc1[:, c0:c1] * s, acc1[:, inter + c0 : inter + c1] * s
        chunks.append(swiglu(gate, up).astype(BF16))
    mid = jnp.concatenate(chunks, axis=1)
    mq, ms = rowquant_fp8(mid)
    parts = []
    for b in range(-(-logical // BLOCK)):
        k1 = min((b + 1) * BLOCK, logical)
        part = dot_f32(mq[:, b * BLOCK : k1], w2[b * BLOCK : k1])
        parts.append(part * jnp.asarray(w2s)[b][None])
    acc2 = functools.reduce(jnp.add, parts)
    weights = jnp.asarray(weights, F32)[:, None]
    if layout == "tp" or not fp8_wire:
        return (acc2 * ms) * weights
    yq, ys = rowquant_fp8((acc2 * ms).astype(BF16))
    return yq.astype(F32) * (ys * weights)


def exact_term(spec: ExpertSpec, x_rows, weights, w13, w1s, w2, w2s, rank=None):
    """One expert's term in FP64 from its stock arrays: the rows quantized to
    FP8 as the kernel does (evaluated on the CPU), then dequantized weights and
    exact SwiGLU without further rounding; with ``rank`` (expert-TP) only that
    rank's intermediate columns."""
    f64 = np.float64
    with jax.default_device(jax.devices("cpu")[0]):
        q, scale = rowquant_fp8(jnp.asarray(x_rows))
        x = np.asarray(q.astype(F32), f64) * np.asarray(scale, f64)
    i = spec.intermediate
    lo, hi = 0, spec.logical
    if rank is not None:
        lo = rank % spec.split * spec.width
        hi = min(lo + spec.width, spec.logical)
    w13 = np.asarray(w13).astype(f64) * np.repeat(np.asarray(w1s, f64), BLOCK, axis=0)
    w2 = np.asarray(w2).astype(f64) * np.repeat(np.asarray(w2s, f64), BLOCK, axis=0)
    gate = np.minimum(x @ w13[:, lo:hi], SWIGLU_LIMIT)
    up = np.clip(x @ w13[:, i + lo : i + hi], -SWIGLU_LIMIT, SWIGLU_LIMIT)
    mid = gate / (1.0 + np.exp(-gate)) * up
    return (mid @ w2[lo:hi]) * np.asarray(weights, f64)[:, None]


def reference_tp_term(spec: ExpertSpec, rank: int, blob, x_rows, weights):
    """One TP visit's term in plain JAX from rank ``rank``'s packed ``blob``, as
    the kernel computes it: this rank's row maximum for the intermediate, no
    output wire."""
    words, w1s, down, seg = unpack_tp(spec, blob)
    w13 = unpack_fp4(words)
    w2 = jnp.asarray(unpack_fp4(down)).astype(FP8)
    lo = rank % spec.split * spec.width
    split = min(spec.width, (lo // BLOCK + 1) * BLOCK - lo)
    q, s = rowquant_fp8(jnp.asarray(x_rows))
    parts = []
    for b in range(spec.gate_up_blocks):
        block = slice(b * BLOCK, (b + 1) * BLOCK)
        parts.append(dot_f32(q[:, block], jnp.asarray(w13[block]).astype(FP8)) * w1s[b])
    acc1 = functools.reduce(jnp.add, parts)
    gate, up = acc1[:, : spec.width] * s, acc1[:, spec.width :] * s
    mq, ms = rowquant_fp8(swiglu(gate, up).astype(BF16))
    column = jnp.arange(spec.width)[None, :]
    zero = jnp.zeros_like(mq)
    before = dot_f32(jnp.where(column < split, mq, zero), w2)
    after = dot_f32(jnp.where(column < split, zero, mq), w2)
    acc2 = before * seg[0] + after * seg[1]
    return (acc2 * ms) * jnp.asarray(weights, F32)[:, None]


def unpack_fp4(words: np.ndarray) -> np.ndarray:
    """The inverse of :func:`pack_fp4`, as FP32 values."""
    codes = (
        np.asarray(words)[..., :, None, :] >> (4 * np.arange(PACK))[None, :, None]
    ) & 15
    table = np.array(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32
    )
    *lead, rows, _, n = codes.shape
    return table[codes].reshape(*lead, rows * PACK, n)


def unpack_tp(spec: ExpertSpec, blob):
    """One expert's blob -> its gate/up u32 words and scales in column order
    (``[H / 8, 2 width]``, ``[blocks, 2 width]`` FP32) and its down words and
    segment scales (``[width / 8, H]``, ``[2, H]`` FP32)."""
    blob = np.asarray(blob)
    lanes, blocks, tiles = (
        spec.blob_lanes,
        spec.gate_up_blocks,
        spec.blob_lanes // LANES,
    )
    words = blob[: spec.tail_at]
    scales = blob[spec.scales_at : spec.scales_at + blocks]
    if spec.tail_lanes:
        tail = unfold_tail(spec, blob[spec.tail_at : spec.scales_at])
        words = np.concatenate([words, tail], axis=1)
        tail_scales = np.stack(
            [
                blob[spec.scales_at + blocks + b // tiles][
                    b % tiles * LANES : b % tiles * LANES + spec.tail_lanes
                ]
                for b in range(blocks)
            ]
        )
        scales = np.concatenate([scales, tail_scales], axis=1)
    local = tp_columns(spec, 0)
    local = np.where(
        local >= spec.intermediate, local - spec.intermediate + spec.width, local
    )
    order = np.argsort(local)
    k = spec.width // PACK
    groups = [
        blob[spec.down_at + c * spec.down_group_rows :][: k + 2]
        for c in range(spec.hidden // lanes)
    ]
    down = np.concatenate(groups, axis=1)
    return (
        words[:, order],
        np.ascontiguousarray(scales[:, order]).view(np.float32),
        down[:k],
        np.ascontiguousarray(down[k:]).view(np.float32),
    )
