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


# Rows up to which `select_gather` takes them all in one block, on lanes.
GATHER_LANE_ROWS = 128


def _argmax_rows(x, index, value):
    """Per lane, the (``x`` max, lowest ``index``) of ``[n, lanes]`` slabs,
    with ``value`` at it, on every sublane of ``[8, lanes]`` results.

    Adjacent sublane tiles meet pairwise (the earlier tile holds the lower
    ids, so it keeps a tie), then the 8 sublanes of the last tile meet by
    rotation, ties broken on the id explicitly.
    """
    tiles = [
        (x[i : i + 8], index[i : i + 8], value[i : i + 8])
        for i in range(0, x.shape[0], 8)
    ]
    while len(tiles) > 1:
        paired = []
        for a, b in zip(tiles[::2], tiles[1::2]):
            take = b[0] > a[0]
            paired.append(tuple(jnp.where(take, bi, ai) for ai, bi in zip(a, b)))
        tiles = paired + tiles[len(paired) * 2 :]
    m, i, v = tiles[0]
    for shift in (4, 2, 1):
        om, oi, ov = (pltpu.roll(t, shift, 0) for t in (m, i, v))
        take = (om > m) | ((om == m) & (oi < i))
        m, i, v = (jnp.where(take, o, t) for o, t in ((om, m), (oi, i), (ov, v)))
    return m, i, v


def _top_rows(x, index, value, topk: int):
    """Per lane, the top ``topk`` of ``x`` over its rows by repeated argmax
    and mask, as ``[8, lanes]`` (score, id, value) whose row ``j`` is pass
    ``j``. Every tile of ``index`` holds higher ids than the tiles above it,
    each id once per lane."""
    masked = jnp.finfo(x.dtype).min
    row = jax.lax.broadcasted_iota(jnp.int32, (8, x.shape[1]), 0)
    top = [jnp.zeros((8, x.shape[1]), t.dtype) for t in (x, index, value)]
    for j in range(topk):
        picked = _argmax_rows(x, index, value)
        top = [jnp.where(row == j, p, t) for p, t in zip(picked, top)]
        x = jnp.where(index == jnp.tile(picked[1], (x.shape[0] // 8, 1)), masked, x)
    return top


def _merge_slices(slices, topk: int):
    """The (ids, values) of the top ``topk`` of per-slice top lists
    (``_top_rows`` results on the same lanes, slice ``i``'s ids all below
    slice ``i + 1``'s), ranked at once: a candidate's place is its place in
    its own list plus the other lists' candidates that beat it (higher
    score, or equal and a lower id).
    """
    row = jax.lax.broadcasted_iota(jnp.int32, slices[0][0].shape, 0)

    def bcast(t, j):
        return jnp.broadcast_to(t[j : j + 1], t.shape)

    places = []
    for i, (m, _, _) in enumerate(slices):
        beaten = [
            (bcast(other[0], j) >= m) if o < i else (bcast(other[0], j) > m)
            for o, other in enumerate(slices)
            if o != i
            for j in range(topk)
        ]
        places.append(row + sum(b.astype(jnp.int32) for b in beaten))
    # Exactly one candidate lands on each place: sum the winners' bits.
    out = []
    for k in (1, 2):
        dtype = slices[0][k].dtype
        terms = [
            jnp.where(
                row == bcast(place, j),
                jax.lax.bitcast_convert_type(bcast(cand[k], j), jnp.int32),
                0,
            )
            for place, cand in zip(places, slices)
            for j in range(topk)
        ]
        out.append(jax.lax.bitcast_convert_type(sum(terms), dtype))
    return out


def _renormalize(w: jax.Array, scale: float, total: jax.Array) -> jax.Array:
    """The router's ``w / clamp(total, min=1e-20) * scale`` (a NaN total
    passes the clamp, as in torch)."""
    w = w / jnp.where(total < 1e-20, 1e-20, total)
    return w * scale if scale != 1.0 else w


def select_gather_lanes(
    choice: jax.Array,
    scores: jax.Array,
    *,
    topk: int,
    renormalize: bool,
    scale: float,
) -> tuple[jax.Array, jax.Array]:
    """``_select_gather_kernel`` on all the rows at once, inside a kernel:
    ``(weights, ids)`` of ``[rows, n]`` values (``rows <= GATHER_LANE_ROWS``,
    ``topk <= 8``), as ``[8, 128]`` with pass ``j`` on row ``j`` and input
    row ``r`` on lane ``r``.

    The rows sit on the lanes of one tile, so a pass is elementwise over the
    experts' sublane tiles: each pass carries (score, id, gathered weight)
    through one argmax tree instead of separate max, lowest-id and gather
    reductions.

    When the experts' 128-lane tiles fit side by side on the lanes (stacked
    before the transpose), a pass covers that many times fewer sublane
    tiles; each slice's top ``topk`` (which hold the row's top ``topk``) are
    then rotated onto the row's lanes and ranked against each other.

    ``renormalize`` (top-8 only) sums each row's 8 weights halves-folded
    (``w[j] + w[j + 4]`` first), the order of XLA's reduce over them on
    tpu7x (checked bitwise): the weights the caller would renormalize itself.
    """
    rows, n = choice.shape
    slices = n // 128 if n % 128 == 0 and n // 128 * rows <= 128 else 1

    def lanes_of(x):
        if slices == 1:
            return x.T
        tiles = [x[:, i * 128 : (i + 1) * 128] for i in range(slices)]
        if slices * rows < 128:
            tiles.append(jnp.zeros((128 - slices * rows, 128), x.dtype))
        return jnp.concatenate(tiles, axis=0).T

    c = lanes_of(choice)
    x = jnp.where(c > NEG, c, NEG)
    index = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    if slices > 1:
        lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
        index += 128 * sum(
            (lane >= i * rows).astype(jnp.int32) for i in range(1, slices)
        )
    _, idx, w = top = _top_rows(x, index, lanes_of(scores), topk)
    if slices > 1:
        idx, w = _merge_slices(
            [
                [pltpu.roll(t, 128 - i * rows, 1) if i else t for t in top]
                for i in range(slices)
            ],
            topk,
        )
    if renormalize:
        if topk != 8:
            raise ValueError(
                f"the in-kernel renormalization sums 8 weights, not {topk}"
            )
        halves = [w[j : j + 1] for j in range(8)]
        while len(halves) > 1:
            halves = [
                a + b
                for a, b in zip(halves[: len(halves) // 2], halves[len(halves) // 2 :])
            ]
        w = _renormalize(w, scale, halves[0])
    elif scale != 1.0:
        w = w * scale
    return w, idx


def _select_gather_lanes_kernel(
    c_ref, s_ref, w_ref, i_ref, *, topk: int, renormalize: bool, scale: float
):
    """``select_gather_lanes``, written ``[rows, topk]``: the passes' results
    are transposed once at the end."""
    rows = c_ref.shape[0]
    w, idx = select_gather_lanes(
        c_ref[...], s_ref[...], topk=topk, renormalize=renormalize, scale=scale
    )
    w_ref[...] = w.T[:rows, :topk]
    i_ref[...] = idx.T[:rows, :topk]


def select_gather(
    choice: jax.Array,
    scores: jax.Array,
    topk: int,
    renormalize: bool = False,
    scale: float = 1.0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Top-k of ``choice`` (``select``'s indices), with ``scores`` gathered at
    them: ``(take_along_axis(scores, idx), idx)`` in one kernel.

    The bias-corrected routers select on ``scores + bias`` and weight by
    ``scores``. The separate XLA gather of those weights cost more than the
    selection at decode sizes. ``renormalize`` divides each row's weights by
    their sum (clamped to 1e-20), and ``scale`` multiplies them, as the
    router would after the gather.
    """
    rows, n = choice.shape
    if scores.shape != choice.shape:
        raise ValueError(f"scores {scores.shape} and choice {choice.shape} differ")
    if rows <= GATHER_LANE_ROWS and topk <= 8 and n % 8 == 0:
        # The kernel renormalizes top-8 rows (its sum's order is checked for 8).
        if renormalize and topk == 8:
            return _select_gather_lanes(choice, scores, topk, True, scale, interpret)
        w, idx = _select_gather_lanes(choice, scores, topk, False, 1.0, interpret)
    else:
        w, idx = _select_gather_blocks(choice, scores, topk, interpret)
    if renormalize:
        w = _renormalize(w, scale, jnp.sum(w, axis=-1, keepdims=True))
    elif scale != 1.0:
        w = w * scale
    return w, idx


def _select_gather_lanes(choice, scores, topk, renormalize, scale, interpret):
    rows, n = choice.shape
    return pl.pallas_call(
        functools.partial(
            _select_gather_lanes_kernel,
            topk=topk,
            renormalize=renormalize,
            scale=scale,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, topk), scores.dtype),
            jax.ShapeDtypeStruct((rows, topk), jnp.int32),
        ],
        interpret=interpret,
    )(choice, scores)


def _select_gather_blocks(choice, scores, topk, interpret):
    rows, n = choice.shape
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
    choice: jax.Array, scores: jax.Array, topk: int, renormalize: bool, scale: float
) -> tuple[jax.Array, jax.Array]:
    """``select_gather`` with a jax_op-compatible signature."""
    return select_gather(choice, scores, topk, renormalize, scale)
