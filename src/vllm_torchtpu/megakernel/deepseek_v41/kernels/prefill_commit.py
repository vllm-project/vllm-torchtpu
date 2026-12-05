# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The non-communicating commit of one prefill window's cache rows (AT-03).

The window's ops read every pool read-only and hand the window's cache
content out in the window scratch; this
kernel aliases vLLM's pool banks (``stack.BoundPool``) and writes, per piece
of the window (``prefill_plan.Window``, descriptor fields ``FIELDS``):

* SWA rows a later reader can see: positions ``[swa_first,
  end)`` of every encoder layer, ``[decoder_swa_first, end)`` of every
  decoder layer when the piece has decoder rows, ``[draft_first, end)`` of
  the three DSpark draft layers. ``win_swa[l][k, p % 128]`` holds row ``p``
  (``draft_swa`` the same for the draft layers). A page's token pairs are
  built from the rows by pair (even token in the low halves, stock
  ``paged_swa``); a page only partly written is read, merged by half-word
  and written back, a whole one written without a read.
* Compressed records: ids ``[lo, hi)`` per source from ``win_rec[s]`` slots
  ``id - shift``, into pool rows ``block * block_rows + records[s] + id %
  P`` (runs within a page, copied HBM to HBM in power-of-two pieces).
* Index-key pages and record scales: window key page ``pb + m`` is pool
  page ``pg + m``; its rows ``[0, 33 parts)`` are the stock key page and rows
  ``33 parts + h`` the 128 scales of part ``h``. Pages whose ids are all the
  window's are copied whole; a partial page (the piece's first or last) is
  merged lane by lane with the pool's bits, so ids outside ``[lo, hi)`` keep
  the pool's.
* Compressor ring rows (L2, L8, L14): ``win_ring[s][k, p % 8]`` for ``p`` in
  ``[ring_first, end)`` into ring record ``ring_base + p % 8``.

Unit or block id 0 (vLLM's null block) is never written.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import layered, prefill_build, stack
from . import prefill_window as plan

BF16, F32, I32, U32 = jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint32
LANES = 128
KV_DIM = 512
PAIR_ROWS = KV_DIM // LANES  # pool rows of one token pair
PAGE_TOKENS = plan.SWA_PAGE
PAGE_PAIRS = PAGE_TOKENS // 2
UNIT_ROWS = 2 * PAGE_TOKENS  # 128-row SWA page unit
TAIL = 128  # win_swa rows per piece: [k, p % 128]
COLUMNS = plan.SWA_COLUMNS
SLOTS = plan.SLOTS
RATIOS = (2, 2, 2, 1)  # KV sources L2, L8, L14, L20
INDEX_FIELDS = 33
RING_ROWS = plan.RING_ROWS
RING_RECORD_ROWS = 8  # 128-lane rows of one FP32 [kv | score] record
DRAFT_LAYERS = plan.DRAFT_LAYERS
F = plan.FIELD
VMEM_LIMIT = 48 << 20


def key_rows(ratio: int) -> int:
    """Rows of one window key page: 33 parts key rows, parts scale rows,
    padded to whole sublane tiles (40 at ratio 2, 72 at ratio 1)."""
    parts = plan.BLOCK_TOKENS // ratio // LANES
    return -(-(INDEX_FIELDS + 1) * parts // 8) * 8


@dataclasses.dataclass(frozen=True)
class CommitSpec:
    """The commit of a ``window``-row window over vLLM's ``pool``: ``layers``
    target SWA layers (the first ``encoder_layers`` of them encoder layers),
    ``draft_layers`` DSpark draft SWA layers, ``block_columns`` entries of
    each piece's compressed-group table."""

    window: int
    pool: stack.BoundPool
    block_columns: int
    layers: int = stack.LAYERS
    encoder_layers: int = 20
    draft_layers: int = DRAFT_LAYERS

    @property
    def key_pages(self) -> int:
        return plan.key_pages(self.window)

    @property
    def swa_layers(self) -> int:
        return self.layers + self.draft_layers

    @property
    def banks(self) -> int:
        return len(self.pool.bank_rows)

    def pool_shapes(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        out: dict[str, tuple[tuple[int, ...], Any]] = {}
        for k, n in enumerate(self.pool.bank_rows):
            out[f"pool_bank{k}"] = ((n, LANES), I32)
        for k, n in enumerate(self.pool.bank_rows):
            out[f"scale_bank{k}"] = ((n,), F32)
        return out

    def handoff_shapes(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        """The window scratch the commit reads."""
        out: dict[str, tuple[tuple[int, ...], Any]] = {
            "win_swa": ((self.layers, SLOTS, TAIL, KV_DIM), BF16),
        }
        if self.draft_layers:
            out["draft_swa"] = ((self.draft_layers, SLOTS, TAIL, KV_DIM), BF16)
        for s, r in enumerate(RATIOS):
            out[f"win_rec{s}"] = ((self.window // r, LANES), I32)
        for s, r in enumerate(RATIOS):
            out[f"win_key{s}"] = ((self.key_pages, key_rows(r), LANES), I32)
        out["win_ring"] = (
            (len(stack.RATIO2_SOURCES), SLOTS, RING_ROWS, RING_RECORD_ROWS, LANES),
            F32,
        )
        return out

    def scalar_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "desc": (len(plan.FIELDS) * SLOTS,),
            "swa_write": (self.layers * SLOTS * COLUMNS,),
            "draft_write": (max(self.draft_layers, 1) * SLOTS * COLUMNS,),
            "blocks": (SLOTS * self.block_columns,),
        }


def _pieces(total: int) -> list[int]:
    """Power-of-two copy sizes covering any run of up to ``total`` rows."""
    out, size = [], 1
    while size <= total:
        out.append(size)
        size *= 2
    return out[::-1]


def _commit(spec: CommitSpec, s, banks, scales, hand, sc) -> None:
    pool = spec.pool
    words = layered.Banked(tuple(banks), pool.bank_rows)
    units = layered.Banked(tuple(banks), pool.units, unit_rows=UNIT_ROWS)
    scale_pool = layered.Banked(tuple(scales), pool.bank_rows)

    def field(name, k):
        return s["desc"][F[name] * SLOTS + k]

    # -- SWA rows (target layers, then the draft layers) ---------------------
    nl = spec.swa_layers

    def bounds(layer, k):
        """``[lo, hi)``: the positions of piece ``k`` committed in ``layer``."""
        end = field("start", k) + field("length", k)
        encoder = field("swa_first", k)
        decoder = jnp.where(
            field("decoder_length", k) > 0, field("decoder_swa_first", k), end
        )
        draft = field("draft_first", k)
        lo = jnp.where(
            layer < spec.encoder_layers,
            encoder,
            jnp.where(layer < spec.layers, decoder, draft),
        )
        live = field("length", k) > 0
        return jnp.where(live, lo, end), end

    def unit(layer, k, c):
        draft = jnp.maximum(layer - spec.layers, 0)
        target = s["swa_write"][
            (jnp.minimum(layer, spec.layers - 1) * SLOTS + k) * COLUMNS + c
        ]
        if spec.draft_layers:
            other = s["draft_write"][(draft * SLOTS + k) * COLUMNS + c]
            return jnp.where(layer < spec.layers, target, other)
        return target

    def page_span(layer, k, c):
        """Page column ``c``: its first position, whether any of its rows
        and whether all of them are committed, and its pool unit."""
        lo, hi = bounds(layer, k)
        q0 = (field("swa_first", k) // PAGE_TOKENS + c) * PAGE_TOKENS
        a, b = jnp.maximum(lo, q0), jnp.minimum(hi, q0 + PAGE_TOKENS)
        u = unit(layer, k, c)
        any_rows = (a < b) & (u > 0)
        whole = (lo <= q0) & (hi >= q0 + PAGE_TOKENS)
        return q0, lo, hi, any_rows, whole, u

    def tail_copy(layer, k, par):
        def src(ref, index):
            return pltpu.make_async_copy(
                ref.at[index, k], sc["tail"].at[par, k], sc["tail_sem"].at[par]
            )

        if not spec.draft_layers:
            return src(hand["win_swa"], layer), None
        return (
            src(hand["win_swa"], jnp.minimum(layer, spec.layers - 1)),
            src(hand["draft_swa"], jnp.maximum(layer - spec.layers, 0)),
        )

    def tail_action(layer, k, par, start):
        target, draft = tail_copy(layer, k, par)
        if draft is None:
            (target.start if start else target.wait)()
            return
        pl.when(layer < spec.layers)(target.start if start else target.wait)
        pl.when(layer >= spec.layers)(draft.start if start else draft.wait)

    def page_copy(layer, k, c, par, into):
        u = page_span(layer, k, c)[5]
        sem = sc["page_sem"].at[1 if into else 0, par]
        return layered.copy(units, u, (), sc["page"].at[par, k, c], sem, into=into)

    def layer_live(layer, k):
        lo, hi = bounds(layer, k)
        return lo < hi

    def loads(layer, start):
        par = lax.rem(layer, 2)

        @pl.loop(0, SLOTS)
        def _(k):
            @pl.when(layer_live(layer, k))
            def _():
                tail_action(layer, k, par, start)
                for c in range(COLUMNS):
                    _, _, _, any_rows, whole, _ = page_span(layer, k, c)

                    @pl.when(any_rows & jnp.logical_not(whole))
                    def _(c=c):
                        copy = page_copy(layer, k, c, par, into=False)
                        (copy.start if start else copy.wait)()

    def writes(layer, start):
        par = lax.rem(layer, 2)

        @pl.loop(0, SLOTS)
        def _(k):
            for c in range(COLUMNS):

                @pl.when(page_span(layer, k, c)[3])
                def _(c=c):
                    copy = page_copy(layer, k, c, par, into=True)
                    (copy.start if start else copy.wait)()

    def merge(layer, k, par):
        """Piece ``k``'s pages of ``layer`` from its tail rows (loaded)."""
        # The BF16 rows as 32-bit words of two rows: pair j = p % 128 // 2
        # (the even position in the low half), the pool's token pair. Bits
        # move as they are (no float conversion: NaN payloads survive).
        pairs = pltpu.bitcast(sc["tail"][par, k], U32)  # [64, 512]
        for r in range(PAIR_ROWS):
            sc["pairs"][r] = pairs[:, r * LANES : (r + 1) * LANES]
        m = lax.broadcasted_iota(I32, (PAGE_PAIRS, 1), 0)
        for c in range(COLUMNS):
            q0, lo, hi, any_rows, _, _ = page_span(layer, k, c)

            @pl.when(any_rows)
            def _(c=c, q0=q0, lo=lo, hi=hi):
                q = q0 + 2 * m
                low = (q >= lo) & (q < hi)
                high = (q + 1 >= lo) & (q + 1 < hi)
                keep = jnp.where(low, U32(0xFFFF), U32(0)) | jnp.where(
                    high, U32(0xFFFF0000), U32(0)
                )
                first = pl.multiple_of(lax.rem(q0, TAIL) // 2, PAGE_PAIRS)
                page = sc["page"].at[par, k, c]
                for r in range(PAIR_ROWS):
                    new = sc["pairs"][r, pl.ds(first, PAGE_PAIRS), :]
                    at = pl.ds(r, PAGE_PAIRS, stride=PAIR_ROWS)
                    old = lax.bitcast_convert_type(page[at, :], U32)
                    out = (new & keep) | (old & ~keep)
                    page[at, :] = lax.bitcast_convert_type(out, I32)

    loads(0, start=True)

    @pl.loop(0, nl)
    def _(layer):
        # Layer l - 1's writes free the other parity for layer l + 1's loads.
        @pl.when(layer > 0)
        def _():
            writes(layer - 1, start=False)

        @pl.when(layer + 1 < nl)
        def _():
            loads(layer + 1, start=True)

        loads(layer, start=False)
        par = lax.rem(layer, 2)

        @pl.loop(0, SLOTS)
        def _(k):
            pl.when(layer_live(layer, k))(lambda: merge(layer, k, par))

        writes(layer, start=True)

    writes(nl - 1, start=False)

    # -- records, index-key pages and scales ---------------------------------
    for source, ratio in enumerate(RATIOS):
        per = plan.BLOCK_TOKENS // ratio
        parts = per // LANES
        krows = INDEX_FIELDS * parts
        win_rec, win_key = hand[f"win_rec{source}"], hand[f"win_key{source}"]
        sizes = _pieces(per)

        def ids(k, m, ratio=ratio, per=per):
            lo, hi = field(f"lo{ratio}", k), field(f"hi{ratio}", k)
            page = field(f"pg{ratio}", k) + m
            a = jnp.maximum(lo, page * per)
            b = jnp.minimum(hi, (page + 1) * per)
            block = s["blocks"][
                k * spec.block_columns + jnp.minimum(page, spec.block_columns - 1)
            ]
            return page, a, b, block

        def record_copies(
            k,
            m,
            start,
            ratio=ratio,
            per=per,
            sizes=sizes,
            source=source,
            win_rec=win_rec,
        ):
            page, a, b, block = ids(k, m)
            shift = field(f"shift{ratio}", k)
            base = block * pool.block_rows + pool.records[source]
            offset = jnp.int32(0)
            for size in sizes:
                take = ((b - a) & size) != 0

                @pl.when(take & (block > 0))
                def _(size=size, offset=offset):
                    copy = layered.rows(
                        words,
                        base + (a + offset) % per,
                        size,
                        win_rec.at[pl.ds(a + offset - shift, size)],
                        sc["rec_sem"],
                        into=True,
                    )
                    (copy.start if start else copy.wait)()

                offset = offset + jnp.where(take, size, 0)

        def each_page(fn, ratio=ratio):
            @pl.loop(0, SLOTS)
            def _(k):
                @pl.loop(0, field(f"pn{ratio}", k))
                def _(m):
                    fn(k, m)

        each_page(lambda k, m, f=record_copies: f(k, m, True))
        each_page(lambda k, m, f=record_copies: f(k, m, False))

        def page_parts(k, m, ratio=ratio, per=per, source=source, ids=ids):
            page, a, b, block = ids(k, m)
            whole = (a == page * per) & (b == (page + 1) * per)
            live = block > 0
            wp = field(f"pb{ratio}", k) + m  # the window page: a VMEM slot
            key_base = pl.multiple_of(block * pool.block_rows + pool.keys[source], 8)
            scale_base = block * pool.block_rows + pool.records[source]
            return whole, live, wp, key_base, scale_base, a, b, page

        def key_copies(
            k,
            m,
            ratio=ratio,
            krows=krows,
            parts=parts,
            win_key=win_key,
            page_parts=page_parts,
        ):
            """This page's copies by pass: (loads, whole-page copy, writes)."""
            whole, live, wp, key_base, scale_base, _, _, _ = page_parts(k, m)
            partial = live & jnp.logical_not(whole)
            new = sc["key_new"].at[wp]
            old = sc["key_old"].at[wp]
            loads: list[tuple[Any, Any]] = [
                (
                    live,
                    pltpu.make_async_copy(
                        win_key.at[wp], new.at[pl.ds(0, key_rows(ratio))], sc["in_sem"]
                    ),
                )
            ]
            loads.append(
                (
                    partial,
                    layered.rows(
                        words, key_base, krows, old.at[pl.ds(0, krows)], sc["in_sem"]
                    ),
                )
            )
            writes = [
                (
                    partial,
                    layered.rows(
                        words,
                        key_base,
                        krows,
                        old.at[pl.ds(0, krows)],
                        sc["out_sem"],
                        into=True,
                    ),
                )
            ]
            for h in range(parts):
                loads.append(
                    (
                        partial,
                        layered.rows(
                            scale_pool,
                            scale_base + h * LANES,
                            LANES,
                            sc["scale_old"].at[wp, h],
                            sc["in_sem"],
                        ),
                    )
                )
                writes.append(
                    (
                        live,
                        layered.rows(
                            scale_pool,
                            scale_base + h * LANES,
                            LANES,
                            sc["scale_out"].at[wp, h],
                            sc["out_sem"],
                            into=True,
                        ),
                    )
                )
            whole_copy = (
                live & whole,
                layered.rows(
                    words,
                    key_base,
                    krows,
                    win_key.at[wp, pl.ds(0, krows)],
                    sc["whole_sem"],
                    into=True,
                ),
            )
            return loads, whole_copy, writes

        def run(copies, start):
            for flag, copy in copies:
                pl.when(flag)(copy.start if start else copy.wait)

        def merge_page(k, m, per=per, parts=parts, krows=krows, page_parts=page_parts):
            whole, live, wp, _, _, a, b, page = page_parts(k, m)
            new = sc["key_new"].at[wp]

            @pl.when(live)
            def _():
                lane = lax.broadcasted_iota(I32, (1, LANES), 1)
                for h in range(parts):
                    idx = page * per + h * LANES + lane
                    ours = (idx >= a) & (idx < b)
                    value = lax.bitcast_convert_type(new[pl.ds(krows + h, 1), :], F32)
                    old = sc["scale_old"][wp, pl.ds(h, 1), :]
                    sc["scale_out"][wp, pl.ds(h, 1), :] = jnp.where(ours, value, old)

            @pl.when(live & jnp.logical_not(whole))
            def _():
                row = lax.broadcasted_iota(I32, (krows, LANES), 0)
                lane = lax.broadcasted_iota(I32, (krows, LANES), 1)
                idx = page * per + (row % parts) * LANES + lane
                ours = (idx >= a) & (idx < b)
                old = sc["key_old"].at[wp]
                old[pl.ds(0, krows), :] = jnp.where(
                    ours, new[pl.ds(0, krows), :], old[pl.ds(0, krows), :]
                )

        # Every page's loads (and whole-page copies), then their waits, the
        # merges and every write: no page waits on another's latency. Each
        # pass waits only its own semaphore's copies, all of them.
        def loads_start(k, m, f=key_copies):
            loads, whole, _ = f(k, m)
            run(loads, True)
            run([whole], True)

        def loads_wait(k, m, f=key_copies):
            run(f(k, m)[0], False)

        def writes_start(k, m, f=key_copies):
            run(f(k, m)[2], True)

        def writes_wait(k, m, f=key_copies):
            _, whole, writes = f(k, m)
            run(writes, False)
            run([whole], False)

        for step in (loads_start, loads_wait, merge_page, writes_start, writes_wait):
            each_page(step)

    # -- compressor ring rows -------------------------------------------------
    ring = hand["win_ring"]

    def ring_live(k, e):
        end = field("start", k) + field("length", k)
        first = field("ring_first", k)
        # The position of residue e in [first, end), if any.
        p = first + lax.rem(e - lax.rem(first, RING_ROWS) + RING_ROWS, RING_ROWS)
        return (field("length", k) > 0) & (p < end)

    for source in range(len(stack.RATIO2_SOURCES)):

        def ring_in(k, e, source=source):
            return pltpu.make_async_copy(
                ring.at[source, k, e], sc["ring_buf"].at[e], sc["ring_sem"]
            )

        def ring_out(k, e, source=source):
            row = pool.rings[source] + (field("ring_base", k) + e) * RING_RECORD_ROWS
            return layered.rows(
                words,
                pl.multiple_of(row, RING_RECORD_ROWS),
                RING_RECORD_ROWS,
                sc["ring_bits"].at[e],
                sc["ring_sem"],
                into=True,
            )

        @pl.loop(0, SLOTS)
        def _(k, ring_in=ring_in, ring_out=ring_out):
            live = field("length", k) > 0

            @pl.when(live)
            def _():
                for e in range(RING_ROWS):
                    pl.when(ring_live(k, e))(lambda e=e: ring_in(k, e).start())
                for e in range(RING_ROWS):
                    pl.when(ring_live(k, e))(lambda e=e: ring_in(k, e).wait())
                sc["ring_bits"][...] = lax.bitcast_convert_type(
                    sc["ring_buf"][...], I32
                )
                for e in range(RING_ROWS):
                    pl.when(ring_live(k, e))(lambda e=e: ring_out(k, e).start())
                for e in range(RING_ROWS):
                    pl.when(ring_live(k, e))(lambda e=e: ring_out(k, e).wait())


SCALARS = ("desc", "swa_write", "draft_write", "blocks")


def commit_kernel(spec: CommitSpec, *, interpret=None, side_effects: bool = True):
    """The per-rank commit ``pallas_call``: ``f(desc, swa_write, draft_write,
    blocks, *pools, *handoffs)`` (scalars as :meth:`CommitSpec.scalar_shapes`,
    pools in :meth:`CommitSpec.pool_shapes` order, aliased to the outputs;
    handoffs in :meth:`CommitSpec.handoff_shapes` order) -> the pools."""
    pool_shapes = spec.pool_shapes()
    hand_shapes = spec.handoff_shapes()
    pool_names, hand_names = list(pool_shapes), list(hand_shapes)
    ns, npool, nh = len(SCALARS), len(pool_names), len(hand_names)
    max_key_rows = key_rows(1)
    scratch = {
        "tail": pltpu.VMEM((2, SLOTS, TAIL, KV_DIM), BF16),
        "pairs": pltpu.VMEM((PAIR_ROWS, TAIL // 2, LANES), U32),
        "page": pltpu.VMEM((2, SLOTS, COLUMNS, UNIT_ROWS, LANES), I32),
        # One slot per window key page (pages of every piece at once).
        "key_new": pltpu.VMEM((spec.key_pages, max_key_rows, LANES), I32),
        "key_old": pltpu.VMEM((spec.key_pages, max_key_rows, LANES), I32),
        "scale_old": pltpu.VMEM((spec.key_pages, 2, LANES), F32),
        "scale_out": pltpu.VMEM((spec.key_pages, 2, LANES), F32),
        "ring_buf": pltpu.VMEM((RING_ROWS, RING_RECORD_ROWS, LANES), F32),
        "ring_bits": pltpu.VMEM((RING_ROWS, RING_RECORD_ROWS, LANES), I32),
        "tail_sem": pltpu.SemaphoreType.DMA((2,)),
        "page_sem": pltpu.SemaphoreType.DMA((2, 2)),
        "rec_sem": pltpu.SemaphoreType.DMA(()),
        "in_sem": pltpu.SemaphoreType.DMA(()),
        "whole_sem": pltpu.SemaphoreType.DMA(()),
        "out_sem": pltpu.SemaphoreType.DMA(()),
        "ring_sem": pltpu.SemaphoreType.DMA(()),
    }
    scratch_names = list(scratch)

    def kernel(*args):
        s = dict(zip(SCALARS, args[:ns]))
        hand = dict(zip(hand_names, args[ns + npool : ns + npool + nh]))
        pools = dict(zip(pool_names, args[ns + npool + nh : ns + 2 * npool + nh]))
        sc = dict(zip(scratch_names, args[ns + 2 * npool + nh :]))
        nb = spec.banks
        banks = [pools[f"pool_bank{k}"] for k in range(nb)]
        scales = [pools[f"scale_bank{k}"] for k in range(nb)]
        _commit(spec, s, banks, scales, hand, sc)

    any_space = pl.BlockSpec(memory_space=pltpu.HBM)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=ns,
        grid=(),
        in_specs=[any_space] * (npool + nh),
        out_specs=[any_space] * npool,
        scratch_shapes=[scratch[n] for n in scratch_names],
    )
    return pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct(*pool_shapes[n]) for n in pool_names],
        grid_spec=grid_spec,
        input_output_aliases={ns + i: i for i in range(npool)},
        compiler_params=prefill_build.compiler_params(
            side_effects=side_effects,
            disable_bounds_checks=True,
            vmem_limit_bytes=VMEM_LIMIT,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_prefill_commit_w{spec.window}",
    )
