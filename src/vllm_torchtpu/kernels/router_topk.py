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
"""Sort-free top-k expert selection for the MoE router (Pallas).

``torch.topk`` lowers to a full ``stablehlo.sort`` of every expert plus a
slice, so at 512 experts it runs a 45-stage bitonic network over three arrays
to keep 10 values. This kernel selects the same 10 with ``k`` max-and-mask
passes over one VMEM-resident block: ``O(k*N)`` instead of ``O(N*log^2 N)``.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# Clamp floor. Below any real routing score (softmax, sigmoid and sqrtsoftplus
# are all >= 0) and strictly above the dtype minimum used to mask a selected
# column, so a row's maximum is always above the mask.
NEG = -3.0e38

# Rows per grid step, measured fastest at 512 experts. The grid rounds up, so
# this does not have to divide the row count.
MAX_BLOCK_ROWS = 512


def _select_kernel(x_ref, w_ref, i_ref, *, topk: int, n: int):
    """One block of rows: top ``topk`` by repeated max-and-mask.

    Scores at or below ``NEG`` are clamped up to it first, so every row has a
    maximum some column equals and every index written is a real expert. Ties
    go to the lowest id.

    The clamp tests ``x > NEG`` rather than ``isnan(x)`` to catch all three
    spellings of the hazard -- NaN, ``-inf``, ``-FLT_MAX`` -- any of which a
    whole row can be made of. Without it such a row would stay tied with the
    ``finfo.min`` mask and every pass would return column 0.
    """
    x = jnp.where(x_ref[...] > NEG, x_ref[...], NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        # Lowest column attaining the max; the rest fill with the last expert
        # so the min never selects a phantom.
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1)
        w_ref[:, j] = m[:, 0]
        i_ref[:, j] = idx.astype(jnp.int32)
        x = jnp.where(iota == idx[:, None], masked, x)
    # No score above the sentinel means no real maximum: keep the row
    # poisonous rather than letting renormalization make it plausible.
    w_ref[...] = jnp.where(w_ref[:, :1] <= NEG, jnp.nan, w_ref[...])


def select(
    scores: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k over ``[rows, experts]`` f32 scores, values descending.

    Returns ``(weights f32, indices int32)`` of shape ``[rows, topk]``, values
    descending. ``interpret`` runs the kernel on the host, for tests without a
    TPU.

    The last grid step reads a partial block when ``rows`` is not a multiple
    of the block; Mosaic discards the stores past ``rows``, and every
    reduction is along the expert axis, so surplus rows cannot perturb a real
    one.
    """
    rows, n = scores.shape
    block = min(MAX_BLOCK_ROWS, rows)
    return pl.pallas_call(
        functools.partial(_select_kernel, topk=topk, n=n),
        grid=(pl.cdiv(rows, block),),
        in_specs=[pl.BlockSpec((block, n), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((block, topk), lambda i: (i, 0)),
            pl.BlockSpec((block, topk), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, topk), jnp.float32),
            jax.ShapeDtypeStruct((rows, topk), jnp.int32),
        ],
        interpret=interpret,
    )(scores)


def router_topk(scores: jax.Array, topk: int) -> tuple[jax.Array, jax.Array]:
    """``select`` with a jax_op-compatible signature (arrays, then statics)."""
    return select(scores, topk)


# Rows per grid step of the biased kernel, measured fastest at 128 experts.
BIASED_BLOCK_ROWS = 1024
# Expert counts the biased kernel was measured at; beyond them its transposed
# block outgrows the register file and the incumbent path may be faster.
BIASED_MAX_EXPERTS = 128


def supports_biased(num_experts: int, topk: int) -> bool:
    """Whether ``select_biased`` serves this router shape."""
    return num_experts % 8 == 0 and topk <= num_experts <= BIASED_MAX_EXPERTS


def _select_biased_kernel(x_ref, b_ref, w_ref, i_ref, *, topk: int, n: int):
    """One block of rows: top ``topk`` of ``x + b``, weights read from ``x``.

    The block is transposed so experts run down sublanes and rows across
    lanes: each pass is then an elementwise argmax tree over the 8-expert
    sublane groups plus one 8-sublane reduction, instead of two cross-lane
    reductions per row. The tree carries (choice score, expert id, score) with
    lower ids on the left, so ties keep the lowest id, as in ``select``; the
    score rides along, so the weight is the selected score, bit for bit.
    """
    x = x_ref[...]
    c = x + b_ref[...]
    c = jnp.where(c > NEG, c, NEG)
    xt = x.T
    ct = c.T
    rows = ct.shape[1]
    masked = jnp.finfo(c.dtype).min
    expert = jax.lax.broadcasted_iota(jnp.int32, ct.shape, 0)
    sublane = jax.lax.broadcasted_iota(jnp.int32, (8, rows), 0)
    weights, ids = [], []
    for _ in range(topk):
        level = [(ct[g : g + 8], sublane + g, xt[g : g + 8]) for g in range(0, n, 8)]
        while len(level) > 1:
            merged = [
                tuple(jnp.where(hi[0] > lo[0], b, a) for a, b in zip(lo, hi))
                for lo, hi in zip(level[0::2], level[1::2])
            ]
            level = merged + level[len(merged) * 2 :]
        c8, i8, x8 = level[0]
        m = jnp.max(c8, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(c8 == m, i8, n - 1), axis=0, keepdims=True)
        weights.append(
            jnp.max(jnp.where(i8 == idx, x8, -jnp.inf), axis=0, keepdims=True)
        )
        ids.append(idx)
        ct = jnp.where(expert == idx, masked, ct)
    # Back to rows on sublanes through one n-row transpose.
    pad = n - topk
    w = jnp.concatenate(weights + [jnp.zeros((pad, rows), jnp.float32)], axis=0)
    i = jnp.concatenate(ids + [jnp.zeros((pad, rows), jnp.int32)], axis=0)
    w_ref[...] = w.T[:, :topk]
    i_ref[...] = i.T[:, :topk]


def select_biased(
    scores: jax.Array, bias: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k experts by ``scores + bias``, weighted by ``scores``.

    The selection-bias routing (sigmoid scores plus a correction bias) of
    ``layers/adapter/moe_routing.select_experts``: indices are ``select``'s on
    ``scores + bias`` (same clamp, same tie rule), and the weights are the
    unbiased ``scores`` at those indices, as its gather returns them. Returns
    ``(weights f32, indices int32)`` of shape ``[rows, topk]``.

    The router shape must pass ``supports_biased``.
    """
    rows, n = scores.shape
    if not supports_biased(n, topk):
        raise ValueError(f"biased router top-k does not serve {n} experts, top-{topk}")
    block = min(BIASED_BLOCK_ROWS, rows)
    return pl.pallas_call(
        functools.partial(_select_biased_kernel, topk=topk, n=n),
        grid=(pl.cdiv(rows, block),),
        in_specs=[
            pl.BlockSpec((block, n), lambda i: (i, 0)),
            pl.BlockSpec((1, n), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, topk), lambda i: (i, 0)),
            pl.BlockSpec((block, topk), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, topk), jnp.float32),
            jax.ShapeDtypeStruct((rows, topk), jnp.int32),
        ],
        interpret=interpret,
    )(scores, bias.reshape(1, n))


def router_topk_biased(
    scores: jax.Array, bias: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select_biased`` with a jax_op-compatible signature."""
    return select_biased(scores, bias, topk)
