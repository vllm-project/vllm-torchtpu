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


def select_rows(
    x: jax.Array, values: jax.Array | None, w_ref, i_ref, topk: int
) -> jax.Array:
    """Top ``topk`` of each row of ``x`` by repeated max-and-mask, into
    ``w_ref`` (the scores, or ``values`` at the selected columns) and
    ``i_ref``; returns the rows' maxima. Inside a kernel, on a block that
    holds every expert.

    Scores at or below ``NEG`` are clamped up to it first, so every row has a
    maximum some column equals and every index written is a real expert. Ties
    go to the lowest id.

    The clamp tests ``x > NEG`` rather than ``isnan(x)`` to catch all three
    spellings of the hazard -- NaN, ``-inf``, ``-FLT_MAX`` -- any of which a
    whole row can be made of. Without it such a row would stay tied with the
    ``finfo.min`` mask and every pass would return column 0. A maximum at or
    below ``NEG`` marks such a row.
    """
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(x.dtype).min
    n = x.shape[1]
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    top = None
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        top = m if top is None else top
        # Lowest column attaining the max; the rest fill with the last expert
        # so the min never selects a phantom.
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1)
        hit = iota == idx[:, None]
        if values is not None:
            # The one selected value, bit for bit (a sum would turn -0.0
            # into +0.0).
            w_ref[:, j] = jnp.max(jnp.where(hit, values, -jnp.inf), axis=1)
        else:
            w_ref[:, j] = m[:, 0]
        i_ref[:, j] = idx.astype(jnp.int32)
        x = jnp.where(hit, masked, x)
    assert top is not None  # topk >= 1
    return top


def _select_kernel(x_ref, *refs, topk: int):
    """One block of rows: top ``topk`` (`select_rows`).

    ``refs`` are the outputs ``(w_ref, i_ref)``, after a ``values`` input
    when one is given: the weights are then each row's values at the selected
    columns instead of its scores there.
    """
    *v_ref, w_ref, i_ref = refs
    values = v_ref[0][...] if v_ref else None
    top = select_rows(x_ref[...], values, w_ref, i_ref, topk)
    # No score above the sentinel means no real maximum: keep the row
    # poisonous rather than letting renormalization make it plausible.
    w_ref[...] = jnp.where(top <= NEG, jnp.nan, w_ref[...])


def select(
    scores: jax.Array,
    topk: int,
    values: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Top-k over ``[rows, experts]`` f32 scores, by descending score.

    Returns ``(weights f32, indices int32)`` of shape ``[rows, topk]``, by
    descending score. With ``values`` (f32, the shape of ``scores``) the
    weights are instead ``values`` at the selected experts, in the scores'
    order: the bias-corrected routing that chooses on biased scores and
    weights by unbiased ones, without a gather. ``interpret`` runs the
    kernel on the host, for tests without a TPU.

    The last grid step reads a partial block when ``rows`` is not a multiple
    of the block; Mosaic discards the stores past ``rows``, and every
    reduction is along the expert axis, so surplus rows cannot perturb a real
    one.
    """
    rows, n = scores.shape
    block = min(MAX_BLOCK_ROWS, rows)
    inputs = (scores,) if values is None else (scores, values)
    return pl.pallas_call(
        functools.partial(_select_kernel, topk=topk),
        grid=(pl.cdiv(rows, block),),
        in_specs=[pl.BlockSpec((block, n), lambda i: (i, 0))] * len(inputs),
        out_specs=[
            pl.BlockSpec((block, topk), lambda i: (i, 0)),
            pl.BlockSpec((block, topk), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, topk), jnp.float32),
            jax.ShapeDtypeStruct((rows, topk), jnp.int32),
        ],
        interpret=interpret,
    )(*inputs)


def router_topk(scores: jax.Array, topk: int) -> tuple[jax.Array, jax.Array]:
    """``select`` with a jax_op-compatible signature (arrays, then statics)."""
    return select(scores, topk)


def router_topk_values(
    scores: jax.Array, values: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select`` with ``values``, in a jax_op-compatible signature."""
    return select(scores, topk, values)
