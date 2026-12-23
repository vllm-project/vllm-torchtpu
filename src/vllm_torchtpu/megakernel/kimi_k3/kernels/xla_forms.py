# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Pallas kernels that compute a dot or a row sum in the order XLA's TPU
fusion of it sums on device, so the values do not depend on how a compiler
setting would tile the fusion.

A *dot form* is the fusion's K windows (``k_windows``): within a window the
MXU chains 256-deep passes (a 128-deep remainder is one more pass, last, its
other half zero) and is popped into one F32 sum, the windows in ascending K,
the first added to zeros. Some fusions also pop a window part way, in some
of their output tiles (``Product.split``), each part added to the sum in
turn. A fusion's output column window (``Product.columns``) is cut into MXU
tiles from its own first column, its remainder a narrower tile. A *row sum*
of a ``[rows, width]`` block is XLA's reduction over its lanes: per row, the
128-lane tiles of each window added in order, then each window folded
(``fold128``) and added to a zeroed sum in ascending window order.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ROWS = 1024  # rows a grid step: MXUS x ACCUMULATORS accumulators of CHUNK rows
MXUS = 2  # each MXU takes half the rows, its own copy of the step's weights
ACCUMULATORS = 4  # per MXU
CHUNK = 128  # rows per MXU accumulator
COLUMNS = 256  # output columns a step: one MXU tile, the weight block it holds
DEPTH = 256  # K of one MXU pass
LANES = 128  # lanes of a vector tile
DOTS_VMEM = 40 * 1024**2  # the rows (14 MiB), two weight blocks (7 MiB), two F32 step sums (2 MiB)
SUM_ROWS = 128  # rows a grid step of the row sum kernel
SPLIT_ROWS = 16  # row granularity of an accumulator: the BF16 LHS tile's rows


def k_windows(depth: int, window: int) -> list[int]:
    """K windows of ``window`` over ``depth``, the remainder last."""
    sizes = [window] * (depth // window)
    return sizes + ([depth % window] if depth % window else [])


def fold128(block):
    """``[1, r]``: the sums of the rows of ``block`` (``[r, 128]`` F32) as
    XLA's TPU reduction folds a lane tile: transposed, the 16 groups of 8
    lanes added in order, then the 8 lane residues as a sublane tree (4, 2, 1
    apart)."""
    t = block.T
    r = t[0:8]
    for j in range(1, LANES // 8):
        r = r + t[8 * j:8 * j + 8]
    return ((r[0:1] + r[4:5]) + (r[2:3] + r[6:7])) + ((r[1:2] + r[5:6]) + (r[3:4] + r[7:8]))


@dataclasses.dataclass(frozen=True)
class Product:
    """One product of ``dots``: ``x @ weights[layer]`` (``[rows, width]`` F32)
    in K windows of ``window``. ``sums``: also the rows' sums of the
    product's squares (``"squares"``) or of its values rounded to BF16
    (``"rounded"``), in column windows of ``sum_window`` (a fused reduction's
    output window). ``split``: in the output tiles ``split_tiles`` names, each
    ``(first column, end column, first row)`` (to the last row), a window is
    also popped after its first ``split`` K. ``columns``: the output column
    window whose MXU tiles start at its own first column (0: the whole width).
    ``scale``: the product is written times ``scale``, rounded to BF16,
    instead."""

    window: int
    sums: str | None = None
    sum_window: int = 0
    split: int = 0
    split_tiles: tuple[tuple[int, int, int], ...] = ()
    columns: int = 0
    scale: float | None = None

    def splits(self, column, rows):
        """Whether the tile at ``column`` of rows ``rows`` (``(start, end)``) pops its windows at ``split``."""
        return any(c0 <= column < c1 and rows[0] >= r0 for c0, c1, r0 in self.split_tiles)

    def column_steps(self, width):
        """``(first column, width)`` of each ``COLUMNS``-wide MXU tile, in order."""
        window = self.columns or width
        return [(c, min(COLUMNS, w0 + window - c, width - c))
                for w0 in range(0, width, window) for c in range(w0, min(w0 + window, width), COLUMNS)]


def _dots_kernel(table, x_hbm, *refs, products, widths, depth):
    """Each product's ``x @ w[table[0]]`` in its dot form for the grid step's
    ``ROWS`` rows, one ``COLUMNS`` step after another (the next step's weights
    copied under this one), the rows copied once, window by window under the
    first step. A step
    pushes each 256-deep weight block to both MXUs, each taking half the rows,
    and pops the accumulators into the step's F32 sum after each K window (and
    each split). An MXU's rows are split into accumulators at every split's
    first row too, so each accumulator's rows pop together."""
    count = len(products)
    weights, outs = refs[:count], refs[count:2 * count]
    sum_refs = refs[2 * count:2 * count + sum(p.sums is not None for p in products)]
    x_vmem, wbuf, total, rounded, partial, xsem, wsem, osem = refs[2 * count + len(sum_refs):]
    layer = table[0]
    first_row = pl.program_id(0) * ROWS
    x_windows = k_windows(depth, products[0].window)
    x_starts = [sum(x_windows[:i]) for i in range(len(x_windows))]
    steps = [(p, c) for p in range(count) for c in products[p].column_steps(widths[p])]
    sum_of = {}
    for p in range(count):
        if products[p].sums is not None:
            sum_of[p] = sum_refs[len(sum_of)]

    def windows_of(p):
        sizes = k_windows(depth, products[p].window)
        return [(sum(sizes[:i]), sum(sizes[:i + 1])) for i in range(len(sizes))]

    def cols(g):
        return steps[g][1]

    def x_copy(i):
        part = pl.ds(x_starts[i], x_windows[i])
        return pltpu.make_async_copy(x_hbm.at[pl.ds(first_row, ROWS), part], x_vmem.at[:, part], xsem.at[i])

    def w_copy(g, i):
        p = steps[g][0]
        start, end = windows_of(p)[i]
        c0, width = cols(g)
        return pltpu.make_async_copy(weights[p].at[layer, pl.ds(start, end - start), pl.ds(c0, width)],
                                     wbuf.at[g % 2, pl.ds(start, end - start), pl.ds(0, width)], wsem.at[g % 2, i])

    def out_copy(g):
        p = steps[g][0]
        c0, width = cols(g)
        source = total if products[p].scale is None else rounded
        return pltpu.make_async_copy(source.at[g % 2, :, pl.ds(0, width)],
                                     outs[p].at[pl.ds(first_row, ROWS), pl.ds(c0, width)], osem.at[g % 2])

    pieces = _accumulator_rows(products)

    for i in range(len(x_windows)):  # in K order, each window's rows then its first weights
        x_copy(i).start()
        w_copy(0, i).start()

    def body(*flat):
        accs = [flat[sum(map(len, pieces[:m])):sum(map(len, pieces[:m + 1]))] for m in range(MXUS)]

        def pop(slot, m, a):
            rows = pl.ds(pieces[m][a][0], pieces[m][a][1] - pieces[m][a][0])
            total[slot, rows] = total[slot, rows] + pltpu.matmul_pop(accs[m][a])

        for acc in flat:  # the accumulators are not cleared at a call's entry
            pltpu.matmul_pop(acc)
        rows_landed = [False] * len(x_windows)
        for g, (p, c) in enumerate(steps):
            slot = g % 2
            if g + 1 < len(steps):
                for i in range(len(windows_of(steps[g + 1][0]))):
                    w_copy(g + 1, i).start()
            if g >= 2:
                out_copy(g - 2).wait()
            total[slot] = jnp.zeros(total.shape[1:], total.dtype)  # XLA adds the first window to a zeroed sum
            passes = 0
            split = [[products[p].splits(c[0], rows) for rows in pieces[m]] for m in range(MXUS)]
            for i, (start, end) in enumerate(windows_of(p)):
                for xi, xs in enumerate(x_starts):  # the rows this window reads
                    if not rows_landed[xi] and xs < end:
                        x_copy(xi).wait()
                        rows_landed[xi] = True
                w_copy(g, i).wait()
                for k0 in range(start, end, DEPTH):
                    deep = min(DEPTH, end - k0)
                    rhs = wbuf[slot, k0:k0 + deep, :]  # columns past a narrow step's width: unread
                    if deep < DEPTH:
                        rhs = jnp.concatenate([rhs, jnp.zeros((DEPTH - deep, COLUMNS), rhs.dtype)], axis=0)
                    j = passes % 2  # the MXU staging registers alternate pass by pass
                    for m in range(MXUS):
                        pltpu.matmul_push_rhs(rhs, j, m)
                    for m in range(MXUS):
                        for a, (r0, r1) in enumerate(pieces[m]):
                            lhs = x_vmem[r0:r1, k0:k0 + deep]
                            if deep < DEPTH:
                                lhs = jnp.concatenate([lhs, jnp.zeros((r1 - r0, DEPTH - deep), lhs.dtype)], axis=1)
                            pltpu.matmul_acc_lhs(accs[m][a], lhs, j if a == 0 else None)
                    passes += 1
                    if k0 + deep == start + products[p].split < end:
                        for m in range(MXUS):
                            for a in range(len(pieces[m])):
                                if split[m][a]:
                                    pop(slot, m, a)
                for m in range(MXUS):
                    for a in range(len(pieces[m])):
                        pop(slot, m, a)
            if products[p].scale is not None:
                rounded[slot] = (total[slot] * products[p].scale).astype(rounded.dtype)
            out_copy(g).start()
            if p in sum_of:
                _step_sums(products[p], total, slot, cols(g), partial, sum_of[p], widths[p])
        for g in range(max(0, len(steps) - 2), len(steps)):
            out_copy(g).wait()

    pl.run_scoped(body, *[pltpu.ACC(m)((r1 - r0, COLUMNS), jnp.float32)
                          for m in range(MXUS) for r0, r1 in pieces[m]])


def _accumulator_rows(products):
    """Per MXU, the ``(start, end)`` rows of each accumulator: ``CHUNK`` rows, split at the products' split rows."""
    cuts = {r0 for p in products for _, _, r0 in p.split_tiles}
    pieces = []
    for m in range(MXUS):
        first, end = m * ROWS // MXUS, (m + 1) * ROWS // MXUS
        starts = sorted({first + a * CHUNK for a in range(ACCUMULATORS)} | {r for r in cuts if first < r < end})
        pieces.append(list(zip(starts, starts[1:] + [end], strict=True)))
    return pieces


def _step_sums(product, total, slot, cols, partial, sums, width):
    """Adds a step's lane tiles to its sum window's partial; folds a finished window into ``sums``."""
    c0, step_width = cols
    tiles = product.sum_window // LANES
    for h in range(step_width // LANES):
        tile = c0 // LANES + h
        value = total[slot, :, h * LANES:(h + 1) * LANES]
        if product.sums == "squares":
            value = value * value
        else:
            value = value.astype(jnp.bfloat16).astype(jnp.float32)
        if tile == 0:
            sums[...] = jnp.zeros(sums.shape, sums.dtype)
        if tile % tiles:
            value = partial[...] + value
        if tile % tiles == tiles - 1 or tile == width // LANES - 1:
            sums[...] = fold128(value) + sums[...]
        else:
            partial[...] = value


def dots(x, weights, layer, products):
    """``(x @ w[layer], sums)`` for each of ``weights`` in the dot form of its
    ``products`` entry (F32, ``[rows, N]``) with the row sums (``[rows]`` F32)
    its ``Product.sums`` names (else None), in one Pallas call (``_dots_kernel``,
    a grid step per ``ROWS`` rows). ``x``: ``[rows, K]`` BF16, ``rows`` a
    multiple of ``ROWS`` (just ``ROWS`` with row sums); ``weights``: stacked
    ``[L, K, N]`` BF16 layers. TPU only (explicit MXU ops)."""
    rows, depth = x.shape
    widths = [w.shape[2] for w in weights]
    if x.dtype != jnp.bfloat16 or any(w.dtype != jnp.bfloat16 or w.shape[1] != depth for w in weights):
        raise ValueError("the dot form kernel takes BF16 rows and [L, K, N] BF16 weights over the rows' K")
    if rows % ROWS or len(weights) != len(products) or any(width % LANES for width in widths):
        raise ValueError(f"the dot form kernel takes {ROWS}-row blocks, one product per weight and whole lane tiles")
    for product, width in zip(products, widths, strict=True):
        if any(window % LANES for window in k_windows(depth, product.window)):
            raise ValueError("the dot form kernel takes K windows of whole 128-deep halves")
        if product.sums not in (None, "squares", "rounded") or (
                product.sums and (product.sum_window % LANES or width % product.sum_window)):
            raise ValueError("a dot form's row sums are of squares or rounded values over whole lane tiles")
        if product.columns % LANES:
            raise ValueError("a dot form's output column window is whole lane tiles")
        edges = {e for c0, w in product.column_steps(width) for e in (c0, c0 + w)}
        if product.split_tiles and (not 0 < product.split < product.window or product.split % DEPTH or any(
                c0 not in edges or c1 not in edges or r0 % SPLIT_ROWS for c0, c1, r0 in product.split_tiles)):
            raise ValueError("a dot form splits windows at whole passes, in whole column steps from whole row groups")
    summed = [p for p in products if p.sums is not None]
    if summed and rows != ROWS:
        raise ValueError(f"the dot form kernel sums the rows of one {ROWS}-row block")
    hbm, vmem = pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM)
    windows = max(len(k_windows(depth, p.window)) for p in products)
    out = pl.pallas_call(
        lambda *refs: _dots_kernel(*refs, products=tuple(products), widths=tuple(widths), depth=depth),
        out_shape=[jax.ShapeDtypeStruct((rows, width), jnp.float32 if p.scale is None else jnp.bfloat16)
                   for p, width in zip(products, widths, strict=True)]
        + [jax.ShapeDtypeStruct((1, rows), jnp.float32) for _ in summed],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // ROWS,),
            in_specs=[hbm] * (1 + len(weights)),
            out_specs=[hbm] * len(weights) + [vmem] * len(summed),
            scratch_shapes=(
                pltpu.VMEM((ROWS, depth), jnp.bfloat16),
                pltpu.VMEM((2, depth, COLUMNS), jnp.bfloat16),
                pltpu.VMEM((2, ROWS, COLUMNS), jnp.float32),
                pltpu.VMEM((2, ROWS, COLUMNS), jnp.bfloat16),
                pltpu.VMEM((ROWS, LANES), jnp.float32),
                pltpu.SemaphoreType.DMA((len(k_windows(depth, products[0].window)),)),
                pltpu.SemaphoreType.DMA((2, windows)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=DOTS_VMEM),
        name="kimi_prefill_stage_dot_forms",
    )(jnp.asarray(layer, jnp.int32).reshape(1), x, *weights)
    sums = iter(out[len(weights):])
    return [(value, next(sums)[0] if p.sums is not None else None)
            for value, p in zip(out[:len(weights)], products, strict=True)]


def _row_sums_kernel(x, out, *, window):
    width = x.shape[1]
    total = jnp.zeros((1, SUM_ROWS), jnp.float32)
    for start in range(0, width, window):
        part = None
        for tile in range(start // LANES, min(width, start + window) // LANES):
            value = x[:, tile * LANES:(tile + 1) * LANES]
            part = value * value if part is None else part + value * value
        total = fold128(part) + total
    out[...] = total


def row_square_sums(x, window):
    """``jnp.sum(x * x, axis=1)`` (``x``: ``[rows, width]`` F32) as XLA's TPU
    reduction fusion of it sums with lane windows of ``window``: per row the
    window's squared lane tiles in order, folded (``fold128``), the windows
    added to a zeroed sum in order."""
    rows, width = x.shape
    if x.dtype != jnp.float32 or rows % SUM_ROWS or width % LANES or window % LANES:
        raise ValueError("the row sum kernel takes F32 rows of whole tiles and whole-tile windows")
    out = pl.pallas_call(
        lambda x_ref, out_ref: _row_sums_kernel(x_ref, out_ref, window=window),
        out_shape=jax.ShapeDtypeStruct((1, rows), jnp.float32),
        grid=(rows // SUM_ROWS,),
        in_specs=[pl.BlockSpec((SUM_ROWS, width), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((1, SUM_ROWS), lambda i: (0, i)),
        name="kimi_prefill_stage_row_square_sums",
    )(x)
    return out[0]
