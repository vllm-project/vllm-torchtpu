# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Decode-sized Inkling2 attention query inputs: q, the relative states and
the sink logits of a layer, from one matmul.

The weight stacks this rank's ``wq_du | wr_du | attn_sink_proj`` columns,
each block padded to whole lane tiles (``stacked_columns``); the fp32 scale
row ``q_scale | r_scale | 1`` is laid out alike. Per row, in fp32 up to one
bf16 rounding of each output:

    y    = (x @ w) * scale
    q_h  = bf16(y_h * min(qk_clip / (|y_h| + 1e-6), 1) [* tau])
    r_h  = the same with rel_clip
    sink = bf16(y_sink)

``model.py:Inkling2Attention.forward`` also rounds the projections and, on
global layers, the clipped heads before ``tau``; XLA keeps those fp32 inside
its fusions on TPU, and so does this kernel (its error against float64 is
that of the XLA ops).

The outputs are fp32: q ``[T, 1, H * D]``, the operand the attention kernel
(``kernels/rel_sink_attention.py``) reads, so its wrapper's reshape and cast
are free; and ``rel | sink`` ``[T, 1, H * (R + 1)]``, which the model splits
for the attention op and its wrapper concatenates again. Heads of whole lane
tiles (q's, at 128) are normed by lane sums of their tiles, narrower ones
(rel's) by masked lane sums.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

_LANES = 128
_ROW_TILE = 16  # bf16 sublane tile of x
_EPS = 1e-6  # model.py:l2_clip


def _lane_tiles(n: int) -> int:
    return -(-n // _LANES) * _LANES


def stacked_columns(
    num_heads: int, head_dim: int, d_rel: int
) -> tuple[int, int, int, int]:
    """The first columns of q, rel and sink in the stacked weight, and its
    width: q, then rel | sink, each in whole lane tiles."""
    rel = _lane_tiles(num_heads * head_dim)
    sink = rel + num_heads * d_rel
    return 0, rel, sink, rel + _lane_tiles(num_heads * (d_rel + 1))


def supports(num_rows: int, hidden: int) -> bool:
    return num_rows % _ROW_TILE == 0 and hidden % _LANES == 0


def _bf16(v: jax.Array) -> jax.Array:
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _clip_factor(sq_sum: jax.Array, threshold: float) -> jax.Array:
    """``l2_clip``'s factor, computed as XLA computes it."""
    return jnp.minimum(threshold * (1.0 / (jnp.sqrt(sq_sum) + _EPS)), 1.0)


def _clip_heads(
    y: jax.Array, num_heads: int, width: int, threshold: float
) -> jax.Array:
    """``y`` ``[T, L]`` with the heads at lanes ``[h * width, (h + 1) * width)``
    l2-clipped; other lanes kept."""
    if width % _LANES == 0:
        heads = [y[:, h * width : (h + 1) * width] for h in range(num_heads)]
        heads = [
            v * _clip_factor(jnp.sum(v * v, axis=-1, keepdims=True), threshold)
            for v in heads
        ]
        rest = y.shape[1] - num_heads * width
        return jnp.concatenate([*heads, y[:, -rest:]] if rest else heads, axis=1)
    lane = jax.lax.broadcasted_iota(jnp.int32, y.shape, 1)
    sq = y * y
    factor = jnp.ones_like(y)
    for h in range(num_heads):
        head = (lane >= h * width) & (lane < (h + 1) * width)
        sq_sum = jnp.sum(jnp.where(head, sq, 0.0), axis=-1, keepdims=True)
        factor = jnp.where(head, _clip_factor(sq_sum, threshold), factor)
    return y * factor


def _column(row: jax.Array) -> jax.Array:
    """``[1, T] -> [T, 1]``, exactly: the diagonal of the row broadcast down."""
    rows = row.shape[1]
    square = jnp.broadcast_to(row, (rows, rows))
    diagonal = jax.lax.broadcasted_iota(jnp.int32, square.shape, 0) == (
        jax.lax.broadcasted_iota(jnp.int32, square.shape, 1)
    )
    return jnp.sum(jnp.where(diagonal, square, 0.0), axis=1, keepdims=True)


def _kernel(
    x_ref,
    w_ref,
    scale_ref,
    *refs,
    num_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
):
    *tau_refs, q_ref, aux_ref = refs
    tau = _column(tau_refs[0][...]) if tau_refs else None
    y = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    y = y * scale_ref[...]
    q_cols = _lane_tiles(num_heads * head_dim)

    q = _clip_heads(y[:, :q_cols], num_heads, head_dim, qk_clip)
    if tau is not None:
        q = q * tau
    q_ref[...] = _bf16(q)[:, None, : q_ref.shape[-1]]

    # rel, then the sinks: unclipped and not scaled by tau.
    aux = y[:, q_cols:]
    rel = _clip_heads(aux, num_heads, d_rel, rel_clip)
    if tau is not None:
        lane = jax.lax.broadcasted_iota(jnp.int32, aux.shape, 1)
        rel = jnp.where(lane < num_heads * d_rel, rel * tau, rel)
    aux_ref[...] = _bf16(rel)[:, None, : aux_ref.shape[-1]]


def q_rel_sink(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    tau: jax.Array | None = None,
    *,
    num_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns fp32 q ``[T, 1, H * D]`` and ``rel | sink`` ``[T, 1, H * (R + 1)]``.

    Every operand is a VMEM block of the whole array: XLA stages the weight
    ahead of the call, behind the ops before it.

    Args:
      x: bf16 ``[T, hidden]``.
      weight: bf16 ``[hidden, width]``: the q, rel and sink projections'
        columns where ``stacked_columns(H, D, R)`` puts them, zeros elsewhere.
      scale: fp32 ``[1, width]``: ``q_scale``, ``r_scale``, 1 for the sinks,
        zeros elsewhere.
      tau: fp32 ``[1, T]`` (lane-dense: a bitcast of ``[T]``), the global
        layers' log scaling of q and rel.
    """
    rows, hidden = x.shape
    width = stacked_columns(num_heads, head_dim, d_rel)[-1]
    if weight.shape != (hidden, width) or scale.shape != (1, width):
        raise ValueError(f"Bad stacked shapes {weight.shape}, {scale.shape}.")
    if not supports(rows, hidden):
        raise ValueError(f"Unsupported x {x.shape}.")
    kernel = functools.partial(
        _kernel,
        num_heads=num_heads,
        head_dim=head_dim,
        d_rel=d_rel,
        qk_clip=qk_clip,
        rel_clip=rel_clip,
    )
    f32 = jnp.float32
    cost = pl.CostEstimate(
        flops=2 * rows * hidden * width + 8 * rows * width,
        transcendentals=2 * rows * num_heads,
        bytes_accessed=2 * (rows * hidden + hidden * width) + 4 * rows * 2 * width,
    )
    return tuple(
        pl.pallas_call(
            kernel,
            out_shape=[
                jax.ShapeDtypeStruct((rows, 1, num_heads * head_dim), f32),
                jax.ShapeDtypeStruct((rows, 1, num_heads * (d_rel + 1)), f32),
            ],
            cost_estimate=cost,
            interpret=interpret,
        )(x, weight, scale, *(() if tau is None else (tau,)))
    )
