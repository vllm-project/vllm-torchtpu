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


def _select_kernel(*refs, topk: int, n: int):
    """One block of rows: top ``topk`` by repeated max-and-mask.

    Scores at or below ``NEG`` are clamped up to it first, so every row has a
    maximum some column equals and every index written is a real expert. Ties
    go to the lowest id.

    The clamp tests ``x > NEG`` rather than ``isnan(x)`` to catch all three
    spellings of the hazard -- NaN, ``-inf``, ``-FLT_MAX`` -- any of which a
    whole row can be made of. Without it such a row would stay tied with the
    ``finfo.min`` mask and every pass would return column 0.

    An optional second input holds the weights to read at the chosen
    columns, so a biased router skips a separate HBM gather.
    """
    x_ref, *g_ref, w_ref, i_ref = refs
    assert len(g_ref) <= 1
    # Bitcast to int32 so the one-hot masked sum moves raw IEEE-754 bits
    # (keeping -0.0, NaN, -inf, and subnormals with a single reduction).
    g_bits = jax.lax.bitcast_convert_type(g_ref[0][...], jnp.int32) if g_ref else None
    x = jnp.where(x_ref[...] > NEG, x_ref[...], NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        # Lowest column attaining the max; the rest fill with the last expert
        # so the min never selects a phantom.
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1)
        hit = iota == idx[:, None]
        if g_bits is not None:
            bits = jnp.sum(jnp.where(hit, g_bits, jnp.int32(0)), axis=1)
            w_ref[:, j] = jax.lax.bitcast_convert_type(bits, jnp.float32)
        else:
            w_ref[:, j] = m[:, 0]
        i_ref[:, j] = idx.astype(jnp.int32)
        x = jnp.where(hit, masked, x)
    if g_bits is None:
        # No score above the sentinel means no real maximum: keep the row
        # poisonous rather than letting renormalization make it plausible.
        w_ref[...] = jnp.where(w_ref[:, :1] <= NEG, jnp.nan, w_ref[...])


def _call(
    inputs: tuple[jax.Array, ...],
    topk: int,
    interpret: bool,
    *,
    block_rows: int | None = None,
    mode: str = "rowmax",
) -> tuple[jax.Array, jax.Array]:
    rows, n = inputs[0].shape
    if block_rows is not None and block_rows <= 0:
        raise ValueError(f"block_rows must be positive, got {block_rows}")
    max_block = MAX_BLOCK_ROWS if block_rows is None else block_rows
    if len(inputs) > 1:
        if mode != "rowmax":
            raise ValueError(
                f"select_with_weights only supports mode='rowmax', got {mode!r}"
            )
        kernel = functools.partial(_select_kernel, topk=topk, n=n)
    elif mode == "rowmax":
        kernel = functools.partial(_select_kernel, topk=topk, n=n)
    elif mode == "rowmax_chunk128":
        if _can_use_chunk128(n, topk):
            kernel = functools.partial(_select_kernel_chunk128, topk=topk, n=n)
        else:
            kernel = functools.partial(
                _select_kernel_argmax, topk=topk, n=n, row_tile=0
            )
    elif mode == "rowmax_argmax":
        kernel = functools.partial(_select_kernel_argmax, topk=topk, n=n, row_tile=0)
    elif mode == "rowmax_argmax_rt32":
        kernel = functools.partial(_select_kernel_argmax, topk=topk, n=n, row_tile=32)
    else:
        raise ValueError(f"Unsupported router_topk mode: {mode!r}")
    block = min(max_block, rows)
    in_spec = pl.BlockSpec((block, n), lambda i: (i, 0))
    return pl.pallas_call(
        kernel,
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


def _select_argmax_tile(raw: jax.Array, topk: int) -> tuple[jax.Array, jax.Array]:
    """Single-load, stacked-store top-k using native Mosaic ``arg_max``."""
    x = jnp.where(raw > NEG, raw, NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    ws = []
    is_ = []
    for j in range(topk):
        # XLA/Mosaic argmax lowers to tpu.reduce_index<arg_max> and breaks ties
        # toward the lowest index. Avoid take_along_axis, which fails Mosaic
        # lowering with "Multiple source vregs along gather dimension" for n > 128.
        m = jnp.max(x, axis=1, keepdims=True)
        idx = jnp.argmax(x, axis=1).astype(jnp.int32)
        ws.append(m)
        is_.append(idx[:, None])
        if j < topk - 1:
            x = jnp.where(iota == idx[:, None], masked, x)
    w = jnp.concatenate(ws, axis=1)
    i = jnp.concatenate(is_, axis=1)
    w = jnp.where(w[:, :1] <= NEG, jnp.nan, w)
    return w, i


def _select_kernel_argmax(x_ref, w_ref, i_ref, *, topk: int, n: int, row_tile: int = 0):
    """Opt-in v2 argmax kernel with optional inner ``fori_loop`` row tiling."""
    del n
    block = x_ref.shape[0]
    if row_tile > 0 and block >= row_tile and block % row_tile == 0:

        def _body(t, _):
            r0 = t * row_tile
            ow, oi = _select_argmax_tile(x_ref[pl.ds(r0, row_tile), :], topk)
            w_ref[pl.ds(r0, row_tile), :] = ow
            i_ref[pl.ds(r0, row_tile), :] = oi
            return None

        jax.lax.fori_loop(0, block // row_tile, _body, None)
        return
    ow, oi = _select_argmax_tile(x_ref[...], topk)
    w_ref[...] = ow
    i_ref[...] = oi


def _select_kernel_chunk128(x_ref, w_ref, i_ref, *, topk: int, n: int):
    """Opt-in v2 2-stage chunked-128 top-k kernel (``[B, C, 128] -> C*k -> k``).

    Stage 1 runs ``topk`` passes per 128-wide (single-VREG-width) chunk with
    local lowest-column tie-break, placing chunk ``c`` pass ``j`` at slot
    ``c * topk + j``. Because every global id in chunk ``c0`` is strictly less
    than every id in chunk ``c1 > c0``, and ties within a chunk are emitted in
    ascending column order, Stage 2 slot order is strictly order-isomorphic to
    global expert id among unmasked ties -- so ``argmax`` on ``cand_w`` preserves
    exact lowest-global-id tie-break parity with ``_select_kernel``.
    """
    tb = x_ref.shape[0]
    num_chunks = n // 128
    masked = jnp.finfo(jnp.float32).min
    iota_c = jax.lax.broadcasted_iota(jnp.int32, (tb, 128), 1)
    c_ws = []
    c_is = []
    for c in range(num_chunks):
        raw_c = x_ref[:, c * 128 : (c + 1) * 128]
        xc = jnp.where(raw_c > NEG, raw_c, NEG)
        offset = c * 128
        ws = []
        is_ = []
        for j in range(topk):
            m = jnp.max(xc, axis=1, keepdims=True)
            idx = jnp.argmax(xc, axis=1).astype(jnp.int32)
            ws.append(m)
            is_.append((idx + offset)[:, None])
            if j < topk - 1:
                xc = jnp.where(iota_c == idx[:, None], masked, xc)
        c_ws.append(jnp.concatenate(ws, axis=1))
        c_is.append(jnp.concatenate(is_, axis=1))
    cand_w = jnp.concatenate(c_ws, axis=1)
    cand_i = jnp.concatenate(c_is, axis=1)
    cand_n = num_chunks * topk
    iota_s = jax.lax.broadcasted_iota(jnp.int32, (tb, cand_n), 1)
    out_ws = []
    out_is = []
    for j in range(topk):
        m = jnp.max(cand_w, axis=1, keepdims=True)
        pos = jnp.argmax(cand_w, axis=1).astype(jnp.int32)
        mask = iota_s == pos[:, None]
        gid = jnp.sum(jnp.where(mask, cand_i, 0), axis=1, keepdims=True)
        out_ws.append(m)
        out_is.append(gid)
        if j < topk - 1:
            cand_w = jnp.where(mask, masked, cand_w)
    ow = jnp.concatenate(out_ws, axis=1)
    oi = jnp.concatenate(out_is, axis=1)
    w_ref[...] = jnp.where(ow[:, :1] <= NEG, jnp.nan, ow)
    i_ref[...] = oi


def _can_use_chunk128(n: int, topk: int) -> bool:
    return n >= 256 and n % 128 == 0 and 1 <= topk <= 128 and (n // 128) * topk <= 128


def select(
    scores: jax.Array,
    topk: int,
    interpret: bool = False,
    *,
    block_rows: int | None = None,
    mode: str = "rowmax",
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
    return _call((scores,), topk, interpret, block_rows=block_rows, mode=mode)


def select_with_weights(
    choice: jax.Array, weights: jax.Array, topk: int, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Top-k ids by ``choice`` with ``weights`` read at those ids.

    Bit-identical to ``take_along_axis(weights, select(choice)[1], -1)``.
    """
    return _call((choice, weights), topk, interpret)


def router_topk(
    scores: jax.Array,
    topk: int,
    *,
    mode: str = "rowmax",
    block_rows: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``select`` with a jax_op-compatible signature (arrays, then statics)."""
    return select(scores, topk, block_rows=block_rows, mode=mode)


def router_topk_with_weights(
    choice: jax.Array, weights: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array]:
    """``select_with_weights`` with a jax_op-compatible signature."""
    return select_with_weights(choice, weights, topk)
