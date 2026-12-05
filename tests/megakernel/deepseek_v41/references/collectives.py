# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/collectives.py``: the all-reduce sum orders."""

from __future__ import annotations

import jax.numpy as jnp

from vllm_torchtpu.megakernel.deepseek_v41.kernels.collectives import (
    BF16,
    F32,
)


def reference_all_reduce(partials, algorithm: str):
    """The BF16 result every rank holds: ``partials`` FP32 [ranks, rows, hidden]."""
    partials = jnp.asarray(partials, F32)
    wire = partials.astype(BF16).astype(F32)
    if algorithm == "mesh2d":
        return _reference_mesh2d(wire)
    if algorithm in ("oneshot", "rsag"):
        total = wire[0]
        for r in range(1, wire.shape[0]):
            total = total + wire[r]
        return total.astype(BF16)
    pairs = [
        (wire[2 * q] + wire[2 * q + 1]).astype(BF16) for q in range(len(wire) // 2)
    ]
    total = pairs[0].astype(F32)
    for value in pairs[1:]:
        total = total + value.astype(F32)
    return total.astype(BF16)


def _reference_mesh2d(wire):
    """``mesh2d``'s sum order: per column half (core 0's: x then y, core 1's: y
    then x), the core pair, then the first and second chip dimension, each step
    in coordinate order and rounded to BF16."""

    def add(u, v):
        return (u.astype(F32) + v.astype(F32)).astype(BF16)

    pairs = [add(wire[2 * chip], wire[2 * chip + 1]) for chip in range(4)]

    def at(x, y):
        return pairs[x + 2 * y]

    hidden = wire.shape[-1]
    x_first = add(add(at(0, 0), at(1, 0)), add(at(0, 1), at(1, 1)))
    y_first = add(add(at(0, 0), at(0, 1)), add(at(1, 0), at(1, 1)))
    return jnp.concatenate(
        [x_first[:, : hidden // 2], y_first[:, hidden // 2 :]], axis=1
    )
