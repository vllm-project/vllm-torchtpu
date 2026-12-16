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


# Elements per block of `select_gather`: 2048 rows of 128 experts, the fastest
# of 512 / 1024 / 2048 rows at 8192 rows on tpu7x (24.6 / 23.9 / 23.3 us).
GATHER_BLOCK_ELEMENTS = 2048 * 128


def _select_gather_kernel(c_ref, s_ref, w_ref, i_ref, *, topk: int, n: int):
    """``_select_kernel`` on ``choice``, returning ``scores`` at the chosen
    columns instead of the maxima, transposed: output row ``j`` is pass ``j``.

    The block is transposed first, so experts sit on sublanes and rows on
    lanes: each pass's reductions over experts are elementwise across vregs
    plus one sublane reduce instead of cross-lane reductions, and each pass
    stores one lane-dense output row.
    """
    c = c_ref[...].T
    s = s_ref[...].T
    x = jnp.where(c > NEG, c, NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    for j in range(topk):
        m = jnp.max(x, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=0, keepdims=True)
        hit = iota == idx
        # Exactly one expert hits, so the max is that expert's score.
        w_ref[j : j + 1, :] = jnp.max(
            jnp.where(hit, s, -jnp.inf), axis=0, keepdims=True
        )
        i_ref[j : j + 1, :] = idx
        x = jnp.where(hit, masked, x)


def select_gather(
    choice: jax.Array, scores: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k of ``choice`` (``select``'s indices), with ``scores`` gathered at
    them: ``(take_along_axis(scores, idx), idx)`` in one kernel.

    The bias-corrected routers select on ``scores + bias`` and weight by
    ``scores``. The separate XLA gather of those weights cost more than the
    selection at decode sizes.
    """
    rows, n = choice.shape
    if scores.shape != choice.shape:
        raise ValueError(f"scores {scores.shape} and choice {choice.shape} differ")
    # A partial block's rows are output lanes: whole 128-lane tiles.
    block = min(rows, max(128, GATHER_BLOCK_ELEMENTS // n // 128 * 128))
    row_block = pl.BlockSpec((block, n), lambda i: (i, 0))
    out_block = pl.BlockSpec((topk, block), lambda i: (0, i))
    w, idx = pl.pallas_call(
        functools.partial(_select_gather_kernel, topk=topk, n=n),
        grid=(pl.cdiv(rows, block),),
        in_specs=[row_block, row_block],
        out_specs=[out_block, out_block],
        out_shape=[
            jax.ShapeDtypeStruct((topk, rows), scores.dtype),
            jax.ShapeDtypeStruct((topk, rows), jnp.int32),
        ],
        interpret=interpret,
    )(choice, scores)
    return w.T, idx.T


def router_topk_gather(
    choice: jax.Array, scores: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select_gather`` with a jax_op-compatible signature."""
    return select_gather(choice, scores, topk)
