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

``select_biased`` is the same selection for a router with a per-expert
correction bias (top-k of ``scores + bias``, weights gathered from
``scores``), laid out with tokens on lanes.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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


# Tokens per grid step of select_biased, and per inner slab (one lane width).
BIASED_BLOCK_TOKENS = 512
_SLAB = 128


def biased_supported(experts: int, topk: int) -> bool:
    """Whether ``select_biased`` takes this router shape."""
    return experts % 8 == 0 and 0 < topk <= 8


def _select_biased_slab(s_ref, bias, lanes, *, topk: int):
    """Top ``topk`` of ``s + b`` for one slab of tokens, tokens on lanes.

    Vreg ``k`` holds experts ``8k..8k+7`` on its sublanes. Each pick is one
    pass over the ``n / 8`` vregs keeping the running per-sublane (max, vreg,
    score), where a later vreg wins only when strictly greater, then a
    three-step sublane butterfly where the lower expert id wins a tie: the
    same picks, in the same order, as ``_select_kernel`` on ``s + b``. The
    picked expert is masked before the next pass. Returns ``(scores at the
    picks, ids)`` as ``[8, lanes]`` with pick ``j`` in sublane ``j``.
    """
    width = lanes.size
    masked = jnp.finfo(jnp.float32).min
    sub = lax.broadcasted_iota(jnp.int32, (8, width), 0)
    s_rows = [s_ref[pl.ds(8 * k, 8), lanes] for k in range(len(bias))]
    choice = []
    for s_k, b_k in zip(s_rows, bias):
        c = s_k + b_k
        choice.append(jnp.where(c > NEG, c, NEG))
    picked_s = jnp.zeros((8, width), jnp.float32)
    picked_i = jnp.zeros((8, width), jnp.int32)
    # Winner id minus sublane: equals 8k exactly in vreg k's winning sublane.
    won = None
    for j in range(topk):
        if won is not None:
            choice = [jnp.where(won == 8 * k, masked, c) for k, c in enumerate(choice)]
        m, vreg, s = choice[0], jnp.zeros((8, width), jnp.int32), s_rows[0]
        for k in range(1, len(choice)):
            gt = choice[k] > m
            m = jnp.where(gt, choice[k], m)
            vreg = jnp.where(gt, k, vreg)
            s = jnp.where(gt, s_rows[k], s)
        e = vreg * 8 + sub
        for shift in (4, 2, 1):
            m2 = pltpu.roll(m, shift, 0)
            e2 = pltpu.roll(e, shift, 0)
            s2 = pltpu.roll(s, shift, 0)
            take = (m2 > m) | ((m2 == m) & (e2 < e))
            m = jnp.where(take, m2, m)
            e = jnp.where(take, e2, e)
            s = jnp.where(take, s2, s)
        won = e - sub
        picked_s = jnp.where(sub == j, s, picked_s)
        picked_i = jnp.where(sub == j, e, picked_i)
    return picked_s, picked_i


def _select_biased_kernel(s_ref, b_ref, w_ref, i_ref, *, topk: int, n: int):
    """One block of tokens (lanes), slab by slab."""
    block = s_ref.shape[1]
    slab = min(_SLAB, block)
    bias = [
        jnp.broadcast_to(b_ref[pl.ds(8 * k, 8), :], (8, slab)) for k in range(n // 8)
    ]
    for c in range(block // slab):
        lanes = pl.ds(c * slab, slab)
        w, i = _select_biased_slab(s_ref, bias, lanes, topk=topk)
        w_ref[:, lanes] = w[:topk]
        i_ref[:, lanes] = i[:topk]


def _biased_block(rows: int) -> int:
    """Tokens per grid step: whole 128-lane slabs, or every row when fewer."""
    if rows < _SLAB:
        return rows
    return min(BIASED_BLOCK_TOKENS, rows - rows % _SLAB)


def select_biased(
    scores: jax.Array, bias: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k of ``scores + bias`` over ``[rows, experts]``, weights from ``scores``.

    Returns ``(scores at the picks f32, indices int32)``, each
    ``[rows, topk]`` in descending ``scores + bias`` order: exactly
    ``select(scores + bias)``'s indices and ``scores`` gathered at them.
    The kernel reads the scores transposed, tokens on lanes, so a pick
    reduces across vregs instead of across lanes; XLA folds the transpose
    into the op that produces the scores. ``experts`` must be a multiple of
    8 and ``topk`` at most 8.

    The last grid step reads a partial block when ``rows`` is not a multiple
    of the block; every reduction is along the expert axis, so surplus
    tokens cannot perturb a real one, and their stores are discarded.
    """
    rows, n = scores.shape
    if not biased_supported(n, topk):
        raise ValueError(
            f"select_biased takes a multiple of 8 experts and top-k <= 8, "
            f"got {n} experts and top-k {topk}"
        )
    block = _biased_block(rows)
    w, i = pl.pallas_call(
        functools.partial(_select_biased_kernel, topk=topk, n=n),
        grid=(pl.cdiv(rows, block),),
        in_specs=[
            pl.BlockSpec((n, block), lambda t: (0, t)),
            pl.BlockSpec((n, 1), lambda t: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((topk, block), lambda t: (0, t)),
            pl.BlockSpec((topk, block), lambda t: (0, t)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((topk, rows), jnp.float32),
            jax.ShapeDtypeStruct((topk, rows), jnp.int32),
        ],
        interpret=interpret,
    )(scores.T, bias.reshape(n, 1).astype(jnp.float32))
    return w.T, i.T


def router_topk_biased(
    scores: jax.Array, bias: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select_biased`` with a jax_op-compatible signature."""
    return select_biased(scores, bias, topk)
