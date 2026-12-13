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

``select_bias`` selects on ``scores + bias`` (the score-correction bias) and
returns the unbiased scores at the chosen ids, so the router needs no
separate gather.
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


def _select_bias_kernel(s_ref, b_ref, w_ref, i_ref, *, topk: int, n: int):
    """``_select_kernel`` on ``scores + bias``, returning the unbiased scores.

    The ids are exactly those ``_select_kernel`` picks from the f32 sum
    ``scores + bias`` (same clamp, same lowest-id tie rule). The weights are
    ``scores`` read at those ids -- what ``scores.gather(-1, ids)`` returns --
    so the caller needs no gather. The one-hot that masks the chosen column
    also selects its unbiased score: a max over one live lane is exact.
    No NaN poisoning: the gather it replaces does not poison either.
    """
    s = s_ref[...]
    x = s + b_ref[...]
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1)
        sel = iota == idx[:, None]
        w_ref[:, j] = jnp.max(jnp.where(sel, s, -jnp.inf), axis=1)
        i_ref[:, j] = idx.astype(jnp.int32)
        x = jnp.where(sel, masked, x)


def _select_bias_t_kernel(s_ref, b_ref, w_ref, i_ref, *, topk: int, n: int):
    """``_select_bias_kernel`` on a transposed block: experts on sublanes.

    The block is transposed once in VMEM, so each pass's max, argmin and
    score pick reduce over sublanes (elementwise vreg ops plus one 8-way
    step) instead of across lanes. The argmin runs on float ids (exact below
    2^24): one f32 min per vreg where int32 takes a compare and a select.
    Same comparisons on the same f32 values, so the ids and weights are
    bit-identical. The bias arrives lane-dense ``[1, n]`` and is turned into
    a column here, which costs less than an XLA relayout on every call. The
    ``[topk, block]`` results are transposed back so the outputs keep the
    ``[rows, topk]`` layout.
    """
    s = s_ref[...].T
    x = s + jnp.broadcast_to(b_ref[...], (8, n)).T[:, :1]
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0).astype(jnp.float32)
    weights, ids = [], []
    for _ in range(topk):
        m = jnp.max(x, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=0, keepdims=True)
        sel = iota == idx
        weights.append(jnp.max(jnp.where(sel, s, -jnp.inf), axis=0, keepdims=True))
        ids.append(idx)
        x = jnp.where(sel, masked, x)
    # Whole sublane tiles for the transpose back.
    pad = -topk % 8
    weights += [jnp.zeros_like(weights[0])] * pad
    ids += [jnp.zeros_like(ids[0])] * pad
    w_ref[...] = jnp.concatenate(weights, 0).T[:, :topk]
    i_ref[...] = jnp.concatenate(ids, 0).astype(jnp.int32).T[:, :topk]


# Rows per grid step of the transposed kernel: the largest multiple of T_ALIGN
# that divides the rows, up to T_BLOCK_SCORES scores (2048 rows at 256
# experts, measured fastest on v7x), so no step computes a partial block. It
# takes blocks whose rows and experts are both multiples of T_ALIGN (whole
# tiles either way round); others keep the row kernel.
T_BLOCK_SCORES = 2048 * 256
T_ALIGN = 128


def _t_block(rows: int, n: int) -> int | None:
    if rows % T_ALIGN or n % T_ALIGN:
        return None
    tiles = rows // T_ALIGN
    cap = max(1, T_BLOCK_SCORES // n // T_ALIGN)
    return T_ALIGN * max(d for d in range(1, min(tiles, cap) + 1) if tiles % d == 0)


def select_bias(
    scores: jax.Array, bias: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k ids of ``scores + bias``; weights are ``scores`` at those ids.

    ``scores`` is ``[rows, experts]`` f32, ``bias`` is ``[1, experts]`` f32
    (the routing score-correction bias). Returns ``(weights f32, indices
    int32)`` of shape ``[rows, topk]``, ordered by descending biased score.
    """
    rows, n = scores.shape
    block = _t_block(rows, n)
    kernel = _select_bias_t_kernel
    if block is None:
        block = min(MAX_BLOCK_ROWS, rows)
        kernel = _select_bias_kernel
    return pl.pallas_call(
        functools.partial(kernel, topk=topk, n=n),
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


def router_topk_bias(
    scores: jax.Array, bias: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select_bias`` with a jax_op-compatible signature."""
    return select_bias(scores, bias, topk)
