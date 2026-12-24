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
"""The stage KDA layer's products as explicit MXU weight pushes, row
streams and pops (a Mosaic kernel cannot mix them with high-level dots, so
a kernel that issues one this way issues every product this way).

Each form computes what Mosaic's lowering of the high-level product it
replaces computes, operand for operand, in the same accumulation order:

* BF16 x BF16 (`Mxu.stream`): the 256-row K tiles in ascending order
  accumulated in the result buffer, popped once per 256-column tile.
* FP32 x FP32 at default precision (`Mxu.products`): one pass of the FP32
  left operand against the right operand rounded to BF16.
* FP32 x FP32 at HIGHEST (`Mxu.highest`): Mosaic's six passes of
  truncated BF16 pieces, in its order, into one result buffer.

The MXU takes 256 x 256 weights, so a product with K or N below 256 is
zero padded; with ``pair``, two such products share a weight latch
block-diagonally (the other's rows and columns are zero for each), which
leaves every output element the same sum of the same nonzero terms.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TILE = 256  # the MXU's weight tile (K and N)
HALF = TILE // 2
WAVE = 4  # FP32 product latches in flight before their pops
ACC_ENTRIES = 96  # of an MXU's 128 result-buffer entries, for one `Mxu.stream` group
ACC_ENTRY_VALUES = 2048  # FP32 values per result-buffer entry
BEHIND_ENTRIES = 64  # of an MXU's result-buffer entries, for a `Mxu.behind` stream
MRB_ENTRIES = 128  # an MXU's result-buffer entries
# Mosaic's HIGHEST passes (left piece, right piece), in its order.
HIGHEST_PASSES = (("lo", "hi"), ("hi", "lo"), ("r1", "r1"), ("mid", "hi"), ("hi", "mid"), ("hi", "hi"))


def _pad(x, rows, columns):
    return jnp.pad(x, ((0, rows - x.shape[0]), (0, columns - x.shape[1])))


def _truncate(x):  # x with its low 16 mantissa bits cleared: exactly a BF16 value
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _weight_tile(weight, kt, nt, k_tile=TILE):
    """K tile ``kt`` (``k_tile`` rows) x column tile ``nt`` of the ``[K, N]``
    ref ``weight``, zero padded to one 256 x 256 latch."""
    k0, n0 = kt * k_tile, nt * TILE
    k, n = min(k_tile, weight.shape[0] - k0), min(TILE, weight.shape[1] - n0)
    return _pad(weight[pl.ds(k0, k), pl.ds(n0, n)], TILE, TILE)


def _pieces(x):
    """The FP32 split Mosaic's HIGHEST product uses: ``hi`` + ``mid`` +
    ``lo`` truncations and the first remainder ``r1``."""
    hi = _truncate(x)
    r1 = x - hi
    mid = _truncate(r1)
    return {"hi": hi, "r1": r1, "mid": mid, "lo": _truncate(r1 - mid)}


def _diagonal(a, b):
    """``a``, ``b`` (``[K, N]``, both at most 128 x 128, ``b`` may be None)
    as the two diagonal blocks of one BF16 weight tile."""
    zero = jnp.zeros((HALF, HALF), jnp.bfloat16)
    a = _pad(a.astype(jnp.bfloat16), HALF, HALF)
    b = zero if b is None else _pad(b.astype(jnp.bfloat16), HALF, HALF)
    return jnp.concatenate((jnp.concatenate((a, zero), 1), jnp.concatenate((zero, b), 1)), 0)


def _beside(a, b, rows):
    """Left operands ``a``, ``b`` (``[M, K]``, K at most 128) at lanes 0 and
    128 of one ``[rows, 256]`` operand."""
    a = _pad(a, rows, HALF)
    return jnp.concatenate((a, jnp.zeros_like(a) if b is None else _pad(b, rows, HALF)), 1)


class Mxu:
    """Issues products on the core's two MXUs in program order: each latch
    on the next MXU in turn, alternating each MXU's two staging registers.

    ``pair``: two products with K and N of at most 128 share a latch.
    ``r1_rhs``: how HIGHEST's ``r1`` right operand becomes BF16 (``"rne"``
    rounds, ``"truncate"`` clears its low bits). ``k_tile``: the K rows of
    each `stream` latch (256, or 128 with the other half zero)."""

    def __init__(self, *, pair=True, r1_rhs="rne", k_tile=TILE):
        if r1_rhs not in ("rne", "truncate") or k_tile not in (TILE, HALF):
            raise ValueError(f"unknown explicit form: r1_rhs={r1_rhs}, k_tile={k_tile}")
        self._mxu = 1
        self._staging = [1, 1]
        self._pair = pair
        self._r1_rhs = r1_rhs
        self._k_tile = k_tile
        self._behind = None  # (latches, latches per wave) of a `behind` product
        self._held = None  # {mxu: accumulators} `holding` allocated for `behind`

    def _issue_behind(self, every=False):
        """Issue the `behind` product's next latches for one wave (``every``: all left)."""
        if self._behind is None:
            return
        steps, per_wave = self._behind
        for _ in itertools.count() if every else range(per_wave):
            if next(steps, False) is False:
                self._behind = None
                return

    def holding(self, body, *, rows):
        """``body()``, with the accumulators of every `behind` product of
        ``rows`` rows in it allocated around it, so the pops it leaves
        (``pop_first``) may follow in a later iteration of a loop in ``body``.
        Products outside `behind` take the result buffers' other entries."""
        per_mxu = BEHIND_ENTRIES // (rows * TILE // ACC_ENTRY_VALUES)

        def scoped(*accs):
            self._held = {"rows": rows, 0: accs[:per_mxu], 1: accs[per_mxu:]}
            try:
                return body()
            finally:
                self._held = None

        return pl.run_scoped(scoped, *[pltpu.ACC(m)((rows, TILE), jnp.float32) for m in (0, 1)
                                       for _ in range(per_mxu)])

    def _scoped(self, body, shapes):
        """``pl.run_scoped(body, *shapes)`` of accumulators."""
        if self._held is not None:
            # jax 0.11.2 restores the accumulator offsets by rebinding the lowering
            # context's list, so in a branch body, which shares its parent's list,
            # the scope's offsets leak to the parent: an empty scope first gives
            # the body its own list.
            pl.run_scoped(lambda: None)
        return pl.run_scoped(body, *shapes)

    def _entries(self):  # result-buffer entries a product outside `behind` takes
        return ACC_ENTRIES if self._held is None else min(ACC_ENTRIES, MRB_ENTRIES - BEHIND_ENTRIES)

    def _toggle(self, mxu):  # the MXU's other staging register
        self._staging[mxu] ^= 1
        return self._staging[mxu]

    def _next(self):
        self._mxu ^= 1
        return self._mxu, self._toggle(self._mxu)

    def products(self, pairs):
        """``x @ y`` (FP32 ``[M, K]`` x ``[K, N]``, default precision) of each
        pair: the left operand in FP32 against the right one rounded to
        BF16. With ``pair``, pairs with K and N at most 128 share latches two
        by two, and such a product left over shares its latch with itself:
        its first rows against ``y`` beside its last rows against ``y``."""
        latches, folded = [], []
        index = 0
        while index < len(pairs):
            x, y = pairs[index]
            small = x.shape[1] <= HALF and y.shape[1] <= HALF
            folded.append(False)
            if small and self._pair and index + 1 < len(pairs) and pairs[index + 1][0].shape == x.shape \
                    and pairs[index + 1][1].shape == y.shape:
                latches.append((pairs[index], pairs[index + 1]))
                index += 2
            elif small and self._pair and x.shape[0] % (2 * 8) == 0:  # halves of whole sublane tiles
                half = x.shape[0] // 2
                latches.append(((x[:half], y), (x[half:], y)))
                folded[-1] = True
                index += 1
            else:
                latches.append((pairs[index],) if not small else (pairs[index], None))
                index += 1
        flat = iter(self._run(latches, highest=False))
        results = []
        for latch, fold in zip(latches, folded, strict=True):
            popped = [next(flat) for _ in range(2 if len(latch) == 2 and latch[1] is not None else 1)]
            results += [jnp.concatenate(popped, axis=0)] if fold else popped
        return results

    def highest(self, pairs):
        """``x @ y`` of each pair at HIGHEST precision, as `products`."""
        if any(x.shape[1] > HALF or y.shape[1] > HALF for x, y in pairs):
            raise ValueError("HIGHEST products take K and N of at most 128")
        step = 2 if self._pair else 1
        latches = [tuple(pairs[i:i + step]) + ((None,) if len(pairs[i:i + step]) == 1 else ())
                   for i in range(0, len(pairs), step)]
        return self._run(latches, highest=True)

    def weight_pieces(self, y):
        """HIGHEST's right-operand pieces of ``y`` as the BF16 values each
        pass pushes (``hi``, ``mid``, ``lo`` exactly; ``r1`` per ``r1_rhs``)."""
        return {name: piece.astype(jnp.bfloat16) for name, piece in self._rhs_pieces(y).items()}

    def highest_tiles(self, products):
        """``x @ y`` at HIGHEST precision of each ``(x, pieces)`` (FP32 ``x``
        ``[M, 256]``; ``pieces``, the `weight_pieces` of a 256 x 256 ``y``),
        one latch each, in `highest`'s six passes."""
        results = []
        for first in range(0, len(products), WAVE):
            wave = products[first:first + WAVE]
            plan = [self._next() for _ in wave]

            def scoped(*accs, wave=wave, plan=plan):
                for (x, pieces), acc, (mxu, staging) in zip(wave, accs, plan, strict=True):
                    left = _pieces(x)
                    for i, (lhs_piece, rhs_piece) in enumerate(HIGHEST_PASSES):
                        if i:
                            staging = self._toggle(mxu)
                        pltpu.matmul_push_rhs(pieces[rhs_piece], staging, mxu)
                        pltpu.matmul_acc_lhs(acc, left[lhs_piece], staging)
                self._issue_behind()
                return tuple(pltpu.matmul_pop(acc) for acc in accs)

            shapes = [pltpu.ACC(mxu)((x.shape[0], TILE), jnp.float32)
                      for (x, _), (mxu, _) in zip(wave, plan, strict=True)]
            results += list(self._scoped(scoped, shapes))
        return results

    def _rhs_pieces(self, y):
        pieces = _pieces(y)
        if self._r1_rhs == "truncate":
            pieces["r1"] = _truncate(pieces["r1"])
        return pieces

    def _run(self, latches, *, highest):
        results = []
        for first in range(0, len(latches), WAVE):  # bounded in flight: fewer live operands
            results += self._wave(latches[first:first + WAVE], highest=highest)
        return results

    def _wave(self, latches, *, highest):
        rows = [-(-latch[0][0].shape[0] // 8) * 8 for latch in latches]
        plan = [self._next() for _ in latches]
        shapes = [pltpu.ACC(mxu)((r, TILE), jnp.float32) for (mxu, _), r in zip(plan, rows, strict=True)]

        def scoped(*accs):
            for latch, acc, r, (mxu, staging) in zip(latches, accs, rows, plan, strict=True):
                if len(latch) == 1:  # one product with K or N above 128
                    (x, y), = latch
                    k, n = y.shape
                    if k > TILE or n > TILE:
                        raise ValueError("FP32 products take K and N of at most 256")
                    weight = _pad(y.astype(jnp.bfloat16), TILE, TILE)
                    pltpu.matmul_push_rhs(weight, staging, mxu)
                    pltpu.matmul_acc_lhs(acc, _pad(x, r, TILE), staging)
                    continue
                (x0, y0), second = latch
                x1, y1 = second if second is not None else (None, None)
                if not highest:
                    pltpu.matmul_push_rhs(_diagonal(y0, y1), staging, mxu)
                    pltpu.matmul_acc_lhs(acc, _beside(x0, x1, r), staging)
                    continue
                px = [_pieces(x0), None if x1 is None else _pieces(x1)]
                py = [self._rhs_pieces(y0), None if y1 is None else self._rhs_pieces(y1)]
                for i, (left, right) in enumerate(HIGHEST_PASSES):
                    if i:
                        staging = self._toggle(mxu)
                    pltpu.matmul_push_rhs(
                        _diagonal(py[0][right], None if y1 is None else py[1][right]), staging, mxu)
                    pltpu.matmul_acc_lhs(
                        acc, _beside(px[0][left], None if x1 is None else px[1][left], r), staging)
            self._issue_behind()
            results = []
            for latch, acc in zip(latches, accs, strict=True):
                popped = pltpu.matmul_pop(acc)
                m, n = latch[0][0].shape[0], latch[0][1].shape[1]
                results.append(popped[:m, :n])
                if len(latch) == 2 and latch[1] is not None:
                    results.append(popped[:m, HALF:HALF + n])
            return tuple(results)

        return list(self._scoped(scoped, shapes))

    def stream(self, lhs, weight, store, *, rows, interject=None):
        """The BF16 product of ``lhs(k)`` (the ``[rows, 256]`` left operand
        of K tile ``k`` of ``k_tile`` rows, zero padded past them) with ``weight`` (a ``[K, N]``
        BF16 ref): ``store(column, value)`` with each 256-column tile's FP32
        result (zero columns past N). Column tiles alternate MXUs, in groups
        whose accumulators fit both MXUs' result buffers at once, so each
        group reads every left tile once. ``interject``: ``(latches, work)``,
        call ``work()`` after the product's first ``latches`` latches and
        return its result."""
        k_tile = self._k_tile
        k_tiles = -(-weight.shape[0] // k_tile)
        n_tiles = -(-weight.shape[1] // TILE)
        group = 2 * max(1, self._entries() // (rows * TILE // ACC_ENTRY_VALUES))
        after, work = interject if interject is not None else (None, None)
        if after is not None and not 0 <= after <= k_tiles * n_tiles:
            raise ValueError(f"interject after {after} of the product's {k_tiles * n_tiles} latches")
        issued, result = itertools.count(), None

        def latched():  # after each latch: whether ``work`` is due
            return next(issued) + 1 == after

        if after == 0:
            result = work()
        for first in range(0, n_tiles, group):
            columns = range(first, min(first + group, n_tiles))
            plan = [self._next() for _ in columns]

            def scoped(*accs, columns=columns, plan=plan):
                due = None
                for kt in range(k_tiles):
                    left = lhs(kt)
                    for acc, (mxu, staging), nt in zip(accs, plan, columns, strict=True):
                        if kt:
                            staging = self._toggle(mxu)
                        pltpu.matmul_push_rhs(_weight_tile(weight, kt, nt, k_tile), staging, mxu)
                        pltpu.matmul_acc_lhs(acc, left, staging)
                        if latched():
                            due = (work(),)
                for acc, nt in zip(accs, columns, strict=True):
                    store(nt, pltpu.matmul_pop(acc))
                return due

            due = self._scoped(scoped, [pltpu.ACC(mxu)((rows, TILE), jnp.float32) for mxu, _ in plan])
            if due is not None:
                result, = due
        return result

    def narrow(self, lhs, weight, store, *, rows):
        """`stream` for a ``weight`` of at most 128 columns, summed as Mosaic
        sums a product that narrow: each 256-row K tile's two 128-row
        windows side by side in one latch (block-diagonal), the two results
        popped and added, and each tile's sum added to the running FP32
        total in ascending K. ``store(0, total)`` with the ``[rows, 128]``
        total (zero columns past N)."""
        depth, columns = weight.shape
        if depth % TILE or columns > HALF:
            raise ValueError(f"narrow products take whole 256-row K tiles and at most 128 columns, not {weight.shape}")
        total = None
        wave = 2 * max(1, self._entries() // (rows * TILE // ACC_ENTRY_VALUES))  # both MXUs' result buffers
        for first in range(0, depth // TILE, wave):
            tiles = range(first, min(first + wave, depth // TILE))
            plan = [self._next() for _ in tiles]

            def scoped(*accs, tiles=tiles, plan=plan):
                for acc, (mxu, staging), kt in zip(accs, plan, tiles, strict=True):
                    k0 = kt * TILE
                    pltpu.matmul_push_rhs(
                        _diagonal(weight[pl.ds(k0, HALF), :], weight[pl.ds(k0 + HALF, HALF), :]), staging, mxu)
                    pltpu.matmul_acc_lhs(acc, lhs(kt), staging)
                return tuple(pltpu.matmul_pop(acc) for acc in accs)

            for popped in self._scoped(scoped, [pltpu.ACC(mxu)((rows, TILE), jnp.float32) for mxu, _ in plan]):
                window = popped[:, :HALF] + popped[:, HALF:]
                total = window if total is None else window + total
        store(0, total)

    def behind(self, lhs, weight, store, body, *, rows, per_wave, lead=0, pop_first=None):
        """``body()``, with `stream`'s product of ``lhs`` and ``weight`` (256-row
        K tiles) issued in its instruction stream: ``lead`` of the product's
        latches before ``body``, ``per_wave`` after each product wave ``body``
        issues (before that wave's pops), the rest after ``body``. MXU
        operations run in program order, so the product fills the MXUs while
        ``body``'s chain of dependent products waits for its pops. The product's
        accumulators take ``BEHIND_ENTRIES`` of each MXU's result buffer;
        ``body``'s products the rest. Returns ``body()``'s result. Within
        `holding`, the accumulators are its; with ``pop_first``, the product's
        last column group pops only its first ``pop_first`` tiles, and this
        returns ``(body(), pop_rest)``: ``pop_rest()`` pops the others, until
        the next `behind` product of the same accumulators."""
        if self._k_tile != TILE:
            raise ValueError("a product behind a chain takes 256-row K tiles")
        k_tiles = -(-weight.shape[0] // TILE)
        n_tiles = -(-weight.shape[1] // TILE)
        group = min(n_tiles, 2 * max(1, BEHIND_ENTRIES // (rows * TILE // ACC_ENTRY_VALUES)))
        plan = [self._next()[0] for _ in range(group)]
        if pop_first is not None and self._held is None:
            raise ValueError("pops left for later take `holding`'s accumulators")
        rest = []  # the last column group's pops left for later

        def latches(accs):  # one latch per step; each column group's pops after its last
            for first in range(0, n_tiles, group):
                columns = range(first, min(first + group, n_tiles))
                for kt in range(k_tiles):
                    for acc, mxu, nt in zip(accs, plan, columns, strict=False):
                        staging = self._toggle(mxu)
                        pltpu.matmul_push_rhs(_weight_tile(weight, kt, nt), staging, mxu)
                        pltpu.matmul_acc_lhs(acc, lhs(kt), staging)  # loaded in the scope of the wave it follows
                        yield
                tiles = list(zip(accs, columns, strict=False))
                if pop_first is not None and first + group >= n_tiles:
                    tiles, rest[:] = tiles[:pop_first], tiles[pop_first:]
                for acc, nt in tiles:
                    store(nt, pltpu.matmul_pop(acc))

        def pop_rest():
            for acc, nt in rest:
                store(nt, pltpu.matmul_pop(acc))

        def scoped(*accs):
            if self._behind is not None:
                raise ValueError("one product at a time behind a chain")
            steps = latches(accs)
            for _ in itertools.islice(steps, lead):
                pass
            self._behind = (steps, per_wave)
            result = body()
            self._issue_behind(every=True)
            return result

        if self._held is None:
            return pl.run_scoped(scoped, *[pltpu.ACC(mxu)((rows, TILE), jnp.float32) for mxu in plan])
        if rows != self._held["rows"]:
            raise ValueError(f"`holding` holds accumulators of {self._held['rows']} rows, not {rows}")
        free = {m: iter(self._held[m]) for m in (0, 1)}
        result = scoped(*[next(free[mxu]) for mxu in plan])
        return result if pop_first is None else (result, pop_rest)
