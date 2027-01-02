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

The passes themselves (``topk_passes``) and the rounding of routing weights
to the caller's top-k weight dtype (``round_topk_weights``) are shared with
the MoE kernels that route inside their own body
(``kernels/experimental/moe_tp_decode`` and
``kernels/experimental/moe_lowtok``), so the clamp, the mask and the tie rule
exist once.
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


def clamp_scores(x: jax.Array) -> jax.Array:
    """``x`` with every value at or below ``NEG`` raised to ``NEG``.

    The test is ``x > NEG`` rather than ``isnan(x)`` to catch all three
    spellings of the hazard -- NaN, ``-inf``, ``-FLT_MAX`` -- any of which a
    whole row can be made of. Without it such a row would stay tied with the
    ``finfo.min`` mask and every pass would return column 0.
    """
    return jnp.where(x > NEG, x, NEG)


def topk_passes(
    x: jax.Array, topk: int
) -> tuple[list[tuple[jax.Array, jax.Array]], jax.Array]:
    """The router's ``topk`` max-and-mask passes over ``[rows, n]`` scores.

    The scores are clamped first (``clamp_scores``), so every row has a
    maximum some column equals and every column picked is a real one. Each
    pass takes the row maximum, then the lowest column equal to it, so ties
    go to the lowest id at every row count, and masks that column with
    ``finfo(dtype).min``, below the clamp floor.

    Returns ``(picks, picked)``: ``picks`` holds one ``(maximum, column)``
    pair per pass in pick order, both ``[rows, 1]`` (the column int32), and
    ``picked`` is the ``[rows, n]`` boolean mask of the picked columns. Plain
    JAX, so it runs inside a Pallas kernel body or outside one.
    """
    x = clamp_scores(x)
    masked = jnp.finfo(x.dtype).min
    n = x.shape[1]
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    picks = []
    for _ in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        # Lowest column attaining the max; the rest fill with the last column
        # so the min never selects a phantom.
        idx = jnp.min(jnp.where(x == m, lane, n - 1), axis=1, keepdims=True)
        picks.append((m, idx))
        x = jnp.where(lane == idx, masked, x)
    # Unpicked values are at or above NEG, above the mask.
    return picks, x == masked


def round_topk_weights(weights: jax.Array, topk_weights_dtype) -> jax.Array:
    """float32 routing weights as the caller's top-k weight dtype carries
    them: rounded through bfloat16 when that dtype is bfloat16, unchanged when
    it is float32 (additional_config ``tpu_moe_topk_weights_float32``).
    Static in the dtype."""
    dtype = jnp.dtype(topk_weights_dtype)
    if dtype == jnp.bfloat16:
        return weights.astype(jnp.bfloat16).astype(jnp.float32)
    if dtype != jnp.float32:
        raise ValueError(f"top-k weights are bfloat16 or float32, not {dtype}")
    return weights


def _select_kernel(*refs, topk: int):
    """One block of rows: top ``topk`` by ``topk_passes``, values and
    columns in pick order. Ties go to the lowest id.

    An optional second input holds the weights to read at the chosen
    columns, so a biased router skips a separate HBM gather.
    """
    x_ref, *g_ref, w_ref, i_ref = refs
    assert len(g_ref) <= 1
    picks, _ = topk_passes(x_ref[...], topk)
    if g_ref:
        # Bitcast to int32 so the one-hot masked sum moves raw IEEE-754 bits
        # (keeping -0.0, NaN, -inf, and subnormals with a single reduction).
        g_bits = jax.lax.bitcast_convert_type(g_ref[0][...], jnp.int32)
        lane = jax.lax.broadcasted_iota(jnp.int32, g_bits.shape, 1)
        for j, (_, idx) in enumerate(picks):
            bits = jnp.sum(jnp.where(lane == idx, g_bits, jnp.int32(0)), axis=1)
            w_ref[:, j] = jax.lax.bitcast_convert_type(bits, jnp.float32)
            i_ref[:, j] = idx[:, 0]
        return
    for j, (m, idx) in enumerate(picks):
        w_ref[:, j] = m[:, 0]
        i_ref[:, j] = idx[:, 0]
    # No score above the sentinel means no real maximum: keep the row
    # poisonous rather than letting renormalization make it plausible.
    w_ref[...] = jnp.where(w_ref[:, :1] <= NEG, jnp.nan, w_ref[...])


def _call(
    inputs: tuple[jax.Array, ...], topk: int, interpret: bool
) -> tuple[jax.Array, jax.Array]:
    rows, n = inputs[0].shape
    block = min(MAX_BLOCK_ROWS, rows)
    in_spec = pl.BlockSpec((block, n), lambda i: (i, 0))
    return pl.pallas_call(
        functools.partial(_select_kernel, topk=topk),
        grid=(pl.cdiv(rows, block),),
        in_specs=[in_spec] * len(inputs),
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
    return _call((scores,), topk, interpret)


def select_with_weights(
    choice: jax.Array, weights: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k ids by ``choice`` with ``weights`` read at those ids.

    Bit-identical to ``take_along_axis(weights, select(choice)[1], -1)``.
    """
    return _call((choice, weights), topk, interpret)


def router_topk(scores: jax.Array, topk: int) -> tuple[jax.Array, jax.Array]:
    """``select`` with a jax_op-compatible signature (arrays, then statics)."""
    return select(scores, topk)


def router_topk_with_weights(
    choice: jax.Array, weights: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select_with_weights`` with a jax_op-compatible signature."""
    return select_with_weights(choice, weights, topk)
