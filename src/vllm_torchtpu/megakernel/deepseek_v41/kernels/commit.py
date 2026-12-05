# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The non-communicating commit of one decode step's cache content (AT-03).

The stack (``stack.py``) reads every pool read-only, because XLA copies each
operand a communicating kernel updates in place; it hands this step's cache
content out through small HBM outputs, and this kernel aliases the pools and
writes them, by read-modify-write of the 512-byte pieces HBM DMAs move:

* SWA rows (every layer): the BF16 row of position ``p`` into its 64-token
  page (``caches.py``: a token pair shares 4 rows of 128 words, the even token
  in the low halves), at ``swa_pages[b, p // 64 - swa_first[b]]``;
* compressed records (sources L2/8/14 ratio 2 at odd ``p``, L20 ratio 1 at
  every ``p``): record ``p // ratio`` (CSA2 words, one 128-word row) in page
  ``blocks[b, p // 256]``, and its FP32 scale in the 128-float block holding
  it;
* index keys (same sources and positions): the 33 fields of the key, one
  lane of 33 rows of the page's ``33 * parts`` rows (pages start every
  ``KEY_PAGE_ROWS`` rows of the source's key pool);
* ratio-2 compressor ring rows (L2/8/14, every ``p``): the FP32 ``[kv |
  score]`` row (8 rows of 128) into ring record ``ring_pages[b] * 8 + p % 8``
  (``compressor.CompressorRefs.ring_pool``).

Bound to vLLM's pool (``CommitSpec.pool``) every write goes to its banks:
SWA pages as 128-row units, a source's records, scales and key pages at its
row offset in the request's block, ring records at the ring's offset in the
ring group's block.

Verify rows (``group`` consecutive positions per request): two rows that
share an SWA token pair are merged into one read-modify-write; records,
scales and index keys go one row per request at a time (all requests
together), each pass's pieces retired before the next's. The Engram n-gram
history is not cached here: the step inputs carry it (``prior``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import layered

BF16, F32, I32, U32 = jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint32
LANES = 128
SWA_PAGE = 64
KV_DIM = 512
PAIR_ROWS = KV_DIM // LANES  # 4 rows of a token pair
BLOCK_TOKENS = 256
RATIOS = (2, 2, 2, 1)  # compressor sources L2, L8, L14, L20
INDEX_FIELDS = 33
INDEX_PART = 128
RING_ROWS = 8  # ring records per request
RING_RECORD_ROWS = 8  # 128-lane rows of one [kv | score] ring record
KEY_PAGE_ROWS = 72  # key-pool rows per page (66 used, whole sublane tiles)


@dataclasses.dataclass(frozen=True)
class CommitSpec:
    rows: int
    padded: int
    layers: int
    ranks: int = 8
    group: int = 1  # rows per request (consecutive positions)
    swa_columns: int = 8
    block_columns: int = 64
    swa_pages: int = 0  # physical SWA pages per layer (page 0 is the null page)
    record_pages: int = 0  # physical compressed pages per source
    # The bound vLLM SWA pool (``StackSpec.swa_banks``): page units per bank,
    # with every layer's own units in ``swa_pages`` ([layers, requests, columns]).
    swa_banks: tuple[int, ...] = ()
    # vLLM's whole pool bound (``stack.BoundPool``): every cache written in
    # place in its banks; ``blocks`` / ``ring_pages`` hold its block ids.
    pool: Any = None
    # Verify rows: each request's SWA rows of a layer go as one span of
    # token pairs (read only when an end pair is half this step's), and a
    # pair whose two tokens are both this step's is written without a read
    # (False: one read-modify-write per pair, every pair read).
    batched: bool = True
    # SWA rows only (the DSpark draft's layers): no records, keys or rings.
    swa_only: bool = False

    @classmethod
    def for_stack(cls, spec) -> CommitSpec:
        return cls(
            rows=spec.rows,
            padded=spec.padded,
            layers=spec.layers,
            ranks=spec.ranks,
            group=spec.group,
            swa_columns=spec.swa_columns,
            block_columns=spec.block_columns,
            swa_pages=spec.swa_pool_pages,
            record_pages=spec.record_rows // BLOCK_TOKENS,
            swa_banks=spec.swa_banks,
            pool=spec.pool,
        )

    @property
    def requests(self) -> int:
        return self.rows // self.group

    @property
    def sources(self) -> int:
        return len(RATIOS)

    def pool_shapes(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        """Per-rank pools (replicated KV): name -> (shape, dtype)."""
        if self.pool is not None:
            out: dict[str, tuple[tuple[int, ...], Any]] = {}
            for k, n in enumerate(self.pool.bank_rows):
                out[f"pool_bank{k}"] = ((n, LANES), I32)
            if self.swa_only:
                return out
            for k, n in enumerate(self.pool.bank_rows):
                out[f"scale_bank{k}"] = ((n,), F32)
            return out
        rp = self.record_pages
        records = rp * BLOCK_TOKENS  # flat record rows: page * per_page + column
        swa: dict[str, tuple[tuple[int, ...], Any]] = (
            {
                f"swa_bank{k}": ((n, 2 * SWA_PAGE, LANES), I32)
                for k, n in enumerate(self.swa_banks)
            }
            if self.swa_banks
            else {"swa": ((self.layers, self.swa_pages, 2 * SWA_PAGE, LANES), I32)}
        )
        if self.swa_only:
            return swa
        return swa | {
            "records": ((self.sources, records, LANES), I32),
            "scales": ((self.sources, records), F32),
            "index_keys": ((self.sources, rp * KEY_PAGE_ROWS, LANES), I32),
            "rings": ((3, self.requests * RING_ROWS * RING_RECORD_ROWS, LANES), F32),
        }

    def handoff_shapes(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        """The stack's outputs this kernel reads (``stack.StackSpec.output_shapes``)."""
        p = self.padded
        swa_rows = ((self.layers, p, KV_DIM), BF16)
        if self.swa_only:
            return {"swa_rows": swa_rows}
        return {
            "swa_rows": swa_rows,
            "records": ((self.sources, p, LANES), I32),
            "record_scales": ((self.sources, p, LANES), F32),
            "index_keys": ((self.sources, p, LANES), I32),
            # The FP32 rows as int32 bits when written into a bound pool.
            "ring_rows": (
                (3, p * RING_RECORD_ROWS, LANES),
                F32 if self.pool is None else I32,
            ),
        }


SCALARS = ("positions", "swa_pages", "swa_first", "blocks", "ring_pages")


def _commit(spec: CommitSpec, s, pools, hand, sc) -> None:
    t_rows = spec.rows
    sem = sc["sem"]
    rows_in = pltpu.make_async_copy(hand["swa_rows"], sc["swa_rows"], sem.at[0])
    rows_in.start()
    side = () if spec.swa_only else ("record_scales", "index_keys")
    for name in side:
        pltpu.make_async_copy(hand[name], sc[name], sem.at[0]).start()
    rows_in.wait()
    for name in side:
        pltpu.make_async_copy(hand[name], sc[name], sem.at[0]).wait()

    def pick(block, t):
        """Row ``t`` of a [rows, n] value as [1, n] (exact: one-hot sum)."""
        row = lax.broadcasted_iota(I32, block.shape, 0)
        zero = jnp.zeros_like(block)
        return jnp.sum(jnp.where(row == t, block, zero), axis=0, keepdims=True)

    def swa_row(layer, t):
        """Row ``t`` of layer ``layer``'s BF16 SWA rows as FP32 [1, 512]: its
        16-row tile, then a one-hot pick (no one-row BF16 slices)."""
        first = pl.multiple_of((t // 16) * 16, 16)
        tile = sc["swa_rows"][layer, pl.ds(first, 16), :].astype(F32)
        return pick(tile, t - first)

    # SWA rows: every layer, every row. A request's rows sit at consecutive
    # positions, so two of them can share a token pair: the row holding the
    # pair's first token in the step (an even position, or the request's first
    # row) reads, merges both halves and writes it; the other row skips. Layer
    # l + 1's reads are in flight while layer l merges (buffers by parity).
    group = spec.group

    def swa_unit(layer, b, p):
        """Request ``b``'s SWA page of position ``p`` in layer ``layer``: the
        pool to index and the page (a bank unit when bound)."""
        column = jnp.clip(p // SWA_PAGE - s["swa_first"][b], 0, spec.swa_columns - 1)
        table = layer * spec.requests * spec.swa_columns if spec.swa_banks else 0
        page = s["swa_pages"][table + b * spec.swa_columns + column]
        if spec.swa_banks:
            return pools["swa"], page
        return pools["swa"].at[layer], page

    def swa_window(layer, t):
        p = s["positions"][t]
        pool, page = swa_unit(layer, t // group, p)
        return pool, page, (pl.ds((p % SWA_PAGE) // 2 * PAIR_ROWS, PAIR_ROWS),)

    def leads(t):
        # Padding rows (position -1) write nothing.
        first = ((s["positions"][t] % 2) == 0) | ((t % group) == 0)
        return first & (s["positions"][t] >= 0)

    def whole(t):
        """Both tokens of row ``t``'s pair are this step's (it and the next
        row)."""
        if group == 1:
            return jnp.bool_(False)
        nxt = jnp.minimum(t + 1, t_rows - 1)
        return (
            ((s["positions"][t] % 2) == 0)
            & ((t % group) != group - 1)
            & (t + 1 < t_rows)
            & (s["positions"][nxt] >= 0)
        )

    def each_read(layer, start):
        """Start (or wait for) the reads of ``layer``'s pairs; a whole pair is
        written without a read (``whole_pairs``)."""

        def one(t):
            copy = read(layer, t)
            action = copy.start if start else copy.wait
            if spec.batched:
                pl.when(jnp.logical_not(whole(t)))(action)
            else:
                action()

        return one

    def merge(old, layer, t):
        half = (s["positions"][t] % 2).astype(U32)
        row = swa_row(layer, t)  # [1, 512]
        bits = (lax.bitcast_convert_type(row, U32) >> 16).reshape(PAIR_ROWS, LANES)
        keep = jnp.where(half == 0, U32(0xFFFF0000), U32(0x0000FFFF))
        return (old & keep) | (bits << (16 * half))

    def bits_table(layer):
        """``batched``: this layer's SWA rows as BF16 bits (the low halves of
        U32) for the merges, page row ``r`` of step row ``t`` at
        ``swa_bits[r, t]``: no per-row pick."""
        rows_p = sc["swa_rows"].shape[1]
        for c in range(0, rows_p, 64):
            n = min(64, rows_p - c)
            rows = sc["swa_rows"][layer, pl.ds(c, n), :].astype(F32)
            bits = lax.bitcast_convert_type(rows, U32) >> 16
            for r in range(PAIR_ROWS):
                sc["swa_bits"][r, pl.ds(c, n), :] = bits[:, r * LANES : (r + 1) * LANES]

    def merge_rows(buf, row0, t, half):
        """Step row ``t``'s bits into half ``half`` (static or traced) of the
        pair at rows ``row0 ..`` of ``buf``, one page row at a time."""
        if isinstance(half, int):
            keep = U32(0xFFFF0000) if half == 0 else U32(0x0000FFFF)
            shift = U32(16 * half)
        else:
            h = half.astype(U32)
            keep = jnp.where(h == 0, U32(0xFFFF0000), U32(0x0000FFFF))
            shift = 16 * h
        for r in range(PAIR_ROWS):
            at = pl.ds(row0 + r, 1)
            old = lax.bitcast_convert_type(buf[at, :], U32)
            bits = sc["swa_bits"][r, pl.ds(t, 1), :]
            buf[at, :] = lax.bitcast_convert_type((old & keep) | (bits << shift), I32)

    def read(layer, t):
        par = lax.rem(layer, 2)
        pool, page, index = swa_window(layer, t)
        return layered.copy(
            pool, page, index, sc["swa_buf"].at[par, t], sc["row_sem"].at[0, par, t]
        )

    def write(layer, t):
        par = lax.rem(layer, 2)
        pool, page, index = swa_window(layer, t)
        return layered.copy(
            pool,
            page,
            index,
            sc["swa_buf"].at[par, t],
            sc["row_sem"].at[1, par, t],
            into=True,
        )

    # Spans (verify, ``batched``): a request whose rows stay in one page
    # writes its pairs as one span: positions p0 .. p0 + g - 1 cover pairs
    # p0 // 2 .. of parity o = p0 % 2, the pair of token k at (o + k) // 2,
    # half (o + k) % 2. Only an end pair that is half this step's needs the
    # page's bits (one read of the span). Other requests take the pair path.
    spans = spec.batched and group > 1

    def span_pairs(o):
        return (o + group - 1) // 2 + 1

    def span_reads(o):
        return o == 1 or (o + group) % 2 == 1

    def one_page(b):
        p0 = s["positions"][b * group]
        return (p0 // SWA_PAGE) == ((p0 + group - 1) // SWA_PAGE)

    def span_copy(layer, b, o, out):
        par = lax.rem(layer, 2)
        t0 = b * group
        p0 = s["positions"][t0]
        pool, page = swa_unit(layer, b, p0)
        n = span_pairs(o) * PAIR_ROWS
        index = (pl.ds(((p0 % SWA_PAGE) // 2) * PAIR_ROWS, n),)
        buf = sc["span_buf"].at[par, b, pl.ds(0, n)]
        sem = sc["row_sem"].at[1 if out else 0, par, t0]
        return layered.copy(pool, page, index, buf, sem, into=out)

    def span_each(layer, b, out, start):
        for o in (0, 1):
            if out or span_reads(o):
                copy = span_copy(layer, b, o, out)
                parity = s["positions"][b * group] % 2
                pl.when(parity == o)(copy.start if start else copy.wait)

    def span_update(layer, b):
        par = lax.rem(layer, 2)
        span_each(layer, b, out=False, start=False)
        for o in (0, 1):

            @pl.when(s["positions"][b * group] % 2 == o)
            def _(o=o):
                # Without a read every pair gets both halves (old bits unused).
                buf = sc["span_buf"].at[par, b]
                for k in range(group):
                    j, half = divmod(o + k, 2)
                    merge_rows(buf, j * PAIR_ROWS, b * group + k, half)

        span_each(layer, b, out=True, start=True)

    def each_unit(span_fn, row_fn):
        """``span_fn(b)`` for the requests that write one span, ``row_fn(t)``
        for the pair leads of every other row."""
        if not spans:

            @pl.loop(0, t_rows)
            def _(t):
                pl.when(leads(t))(lambda: row_fn(t))

            return

        @pl.loop(0, spec.requests)
        def _(b):
            single = one_page(b)
            pl.when(single)(lambda: span_fn(b))

            @pl.when(jnp.logical_not(single))
            def _():
                for k in range(group):
                    t = b * group + k
                    pl.when(leads(t))(lambda t=t: row_fn(t))

    each_unit(
        lambda b: span_each(0, b, out=False, start=True), each_read(0, start=True)
    )

    @pl.loop(0, spec.layers)
    def _(layer):
        # Layer l - 1's writes free the other parity for layer l + 1's reads.
        @pl.when(layer > 0)
        def _():
            each_unit(
                lambda b: span_each(layer - 1, b, out=True, start=False),
                lambda t: write(layer - 1, t).wait(),
            )

        @pl.when(layer + 1 < spec.layers)
        def _():
            each_unit(
                lambda b: span_each(layer + 1, b, out=False, start=True),
                each_read(layer + 1, start=True),
            )

        par = lax.rem(layer, 2)

        def update(t):
            each_read(layer, start=False)(t)
            if spec.batched:
                # A whole pair's old bits are all replaced (both halves).
                buf = sc["swa_buf"].at[par, t]
                merge_rows(buf, 0, t, s["positions"][t] % 2)
                if group > 1:  # the pair's second token is the next row
                    nxt = jnp.minimum(t + 1, t_rows - 1)
                    pl.when(whole(t))(lambda: merge_rows(buf, 0, nxt, 1))
                write(layer, t).start()
                return
            old = lax.bitcast_convert_type(sc["swa_buf"][par, t], U32)
            new = merge(old, layer, t)
            if group > 1:
                # The pair's second token, when it is this step's next row.
                nxt = jnp.minimum(t + 1, t_rows - 1)
                new = jnp.where(whole(t), merge(new, layer, nxt), new)
            sc["swa_buf"][par, t] = lax.bitcast_convert_type(new, I32)
            write(layer, t).start()

        if spec.batched:
            bits_table(layer)
        each_unit(lambda b: span_update(layer, b), update)

    each_unit(
        lambda b: span_each(spec.layers - 1, b, out=True, start=False),
        lambda t: write(spec.layers - 1, t).wait(),
    )
    if spec.swa_only:
        return

    # Compressed records, scales and index keys: the rows of different
    # requests touch different pages, so each pass takes row j of every
    # request at once (all reads, then the merges and writes, then their
    # waits); a request's rows go in order, one pass each, since consecutive
    # records can share a scale block or a key page.
    requests = spec.requests
    bound = spec.pool
    for source, ratio in enumerate(RATIOS):
        per_page = BLOCK_TOKENS // ratio
        parts = per_page // INDEX_PART
        key_rows = INDEX_FIELDS * parts
        if bound is None:
            words_pool = pools["records"].at[source]
            scale_pool = pools["scales"].at[source]
            key_pool = pools["index_keys"].at[source]
        else:
            words_pool = key_pool = pools["words"]
            scale_pool = pools["scale"]

        def place(t, ratio=ratio, per_page=per_page, source=source):
            p = s["positions"][t]
            record = p // ratio
            emits = ((p % ratio) == ratio - 1) & (p >= 0)
            page = s["blocks"][(t // group) * spec.block_columns + record // per_page]
            column = record % per_page
            if bound is None:
                row = page * per_page + column
            else:
                row = page * bound.block_rows + bound.records[source] + column
            return emits & (page > 0), page, column, row

        def copy(
            b,
            t,
            name,
            source=source,
            key_rows=key_rows,
            place=place,
            words_pool=words_pool,
            scale_pool=scale_pool,
            key_pool=key_pool,
        ):
            _, page, _, row = place(t)
            block = pl.multiple_of(row & ~(LANES - 1), LANES)
            if bound is None:
                key_row = pl.multiple_of(page * KEY_PAGE_ROWS, 8)
            else:
                key_row = pl.multiple_of(
                    page * bound.block_rows + bound.keys[source], 8
                )
            key_buf = sc["key_buf"].at[b, pl.ds(0, key_rows)]
            if name == "words":  # HBM -> HBM, one 512-byte row
                return layered.rows(
                    words_pool,
                    row,
                    1,
                    hand["records"].at[source, pl.ds(t, 1)],
                    sem.at[3],
                    into=True,
                )
            local, start, size, pool, i, into = {
                "scale_in": (sc["scale_buf"].at[b], block, LANES, scale_pool, 4, False),
                "key_in": (key_buf, key_row, key_rows, key_pool, 5, False),
                "scale_out": (sc["scale_buf"].at[b], block, LANES, scale_pool, 1, True),
                "key_out": (key_buf, key_row, key_rows, key_pool, 2, True),
            }[name]
            return layered.rows(pool, start, size, local, sem.at[i], into=into)

        def each_request(fn, j, place=place):
            @pl.loop(0, requests)
            def _(b):
                t = b * group + j
                pl.when(place(t)[0])(lambda: fn(b, t))

        def merge_row(b, t, source=source, parts=parts, key_rows=key_rows, place=place):
            _, _, column, row = place(t)
            lane = lax.broadcasted_iota(I32, (1, LANES), 1)
            value = sc["record_scales"][source, pl.ds(t, 1), :][:, 0:1]
            scale_row = sc["scale_buf"][pl.ds(b, 1), :]
            sc["scale_buf"][pl.ds(b, 1), :] = jnp.where(
                lane == row % LANES, value, scale_row
            )
            fields = sc["index_keys"][source, pl.ds(t, 1), :]  # lanes 0..32
            rows = lax.broadcasted_iota(I32, (key_rows, LANES), 0)
            lanes = lax.broadcasted_iota(I32, (key_rows, LANES), 1)
            field = rows // parts
            hit = ((rows % parts) == column // INDEX_PART) & (
                lanes == column % INDEX_PART
            )
            spread = jnp.zeros((key_rows, LANES), I32)
            for f in range(INDEX_FIELDS):
                spread = jnp.where(field == f, fields[:, f : f + 1], spread)
            key_buf = sc["key_buf"].at[b, pl.ds(0, key_rows)]
            key_buf[...] = jnp.where(hit, spread, key_buf[...])

        for j in range(group):

            def issue(b, t, copy=copy):
                for name in ("words", "scale_in", "key_in"):
                    copy(b, t, name).start()

            def wait_reads(b, t, copy=copy):
                copy(b, t, "scale_in").wait()
                copy(b, t, "key_in").wait()

            def write_back(b, t, copy=copy, merge_row=merge_row):
                merge_row(b, t)
                copy(b, t, "scale_out").start()
                copy(b, t, "key_out").start()

            def wait_writes(b, t, copy=copy):
                for name in ("words", "scale_out", "key_out"):
                    copy(b, t, name).wait()

            for fn in (issue, wait_reads, write_back, wait_writes):
                each_request(fn, j)

        if ratio != 2:
            continue

        def ring(t, source=source):
            p = s["positions"][t]
            record = s["ring_pages"][t // group] * RING_ROWS + p % RING_ROWS
            rows = RING_RECORD_ROWS
            if bound is None:
                pool, base = pools["rings"].at[source], 0
            else:
                pool, base = pools["words"], bound.rings[source]
            return layered.rows(  # HBM -> HBM, one tile
                pool,
                pl.multiple_of(base + record * rows, rows),
                rows,
                hand["ring_rows"].at[
                    source, pl.ds(pl.multiple_of(t * rows, rows), rows)
                ],
                sem.at[6],
                into=True,
            )

        def live(t):
            return s["positions"][t] >= 0

        @pl.loop(0, t_rows)
        def _(t, ring=ring):
            pl.when(live(t))(lambda: ring(t).start())

        @pl.loop(0, t_rows)
        def _(t, ring=ring):
            pl.when(live(t))(lambda: ring(t).wait())


def commit_kernel(spec: CommitSpec, *, interpret=None, side_effects: bool = True):
    """The per-rank commit ``pallas_call``: ``f(positions, swa_pages, swa_first,
    blocks, ring_pages, *pools, *handoffs)`` (pools in
    :meth:`CommitSpec.pool_shapes` order, aliased to the outputs; handoffs in
    :meth:`CommitSpec.handoff_shapes` order) -> the updated pools."""
    pool_shapes = spec.pool_shapes()
    hand_shapes = spec.handoff_shapes()
    pool_names, hand_names = list(pool_shapes), list(hand_shapes)
    ns, npool, nh = len(SCALARS), len(pool_names), len(hand_names)
    p = spec.padded
    scratch = {
        "swa_rows": pltpu.VMEM((spec.layers, p, KV_DIM), BF16),
        "swa_buf": pltpu.VMEM((2, spec.rows, PAIR_ROWS, LANES), I32),
        # BF16 bits of a layer's rows by page row (``batched``).
        "swa_bits": pltpu.VMEM((PAIR_ROWS, p, LANES), U32),
        # One span of token pairs per request (verify, ``batched``).
        "span_buf": pltpu.VMEM(
            (2, spec.requests, ((spec.group + 2) // 2) * PAIR_ROWS, LANES), I32
        ),
        "sem": pltpu.SemaphoreType.DMA((7,)),
        "row_sem": pltpu.SemaphoreType.DMA((2, 2, spec.rows)),
    }
    if not spec.swa_only:
        scratch |= {
            "record_scales": pltpu.VMEM((spec.sources, p, LANES), F32),
            "index_keys": pltpu.VMEM((spec.sources, p, LANES), I32),
            "scale_buf": pltpu.VMEM((spec.requests, LANES), F32),
            "key_buf": pltpu.VMEM((spec.requests, 2 * INDEX_FIELDS, LANES), I32),
        }
    scratch_names = list(scratch)

    def kernel(*args):
        s = dict(zip(SCALARS, args[:ns]))
        pools_in = args[ns : ns + npool]
        hand = dict(zip(hand_names, args[ns + npool : ns + npool + nh]))
        pools = dict(zip(pool_names, args[ns + npool + nh : ns + 2 * npool + nh]))
        if spec.pool is not None:
            n = len(spec.pool.bank_rows)
            words = tuple(pools.pop(f"pool_bank{k}") for k in range(n))
            pools["swa"] = layered.Banked(words, spec.pool.units, unit_rows=128)
            if not spec.swa_only:
                scales = tuple(pools.pop(f"scale_bank{k}") for k in range(n))
                pools["words"] = layered.Banked(words, spec.pool.bank_rows)
                pools["scale"] = layered.Banked(scales, spec.pool.bank_rows)
        elif spec.swa_banks:
            banks = [pools.pop(f"swa_bank{k}") for k in range(len(spec.swa_banks))]
            pools["swa"] = layered.Banked(tuple(banks), spec.swa_banks)
        sc = dict(zip(scratch_names, args[ns + 2 * npool + nh :]))
        del pools_in  # aliased to ``pools``
        _commit(spec, s, pools, hand, sc)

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
        compiler_params=pltpu.CompilerParams(
            has_side_effects=side_effects,
            disable_bounds_checks=True,
            # The step's SWA rows sit in VMEM: 15 MiB at 384 rows.
            vmem_limit_bytes=48 << 20,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_commit{'_swa' if spec.swa_only else ''}_t{spec.rows}",
    )
