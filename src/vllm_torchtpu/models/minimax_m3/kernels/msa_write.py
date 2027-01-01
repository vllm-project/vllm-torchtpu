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
"""In-place row writes into the packed MSA caches.

An XLA scatter into the packed layout ``[pages, S / p, p, W]`` cannot index
the packed axis in place: XLA relayouts the whole cache to ``[rows, W]`` and
back around it, two full-cache copies per cache per layer. This kernel
instead rewrites only the pages that receive rows: per token run
(consecutive tokens of one request landing in one page) it copies the page in
as 32-bit words, merges the run's rows into their packing slots and copies
the page back over the aliased cache. One call writes every cache of a layer
(K/V rows, index keys, scales) per run, with up to `_DEPTH` runs' copies in
flight (`_FP4_DEPTH` for `write_fp4_runs`' own kernel).
"""

import dataclasses
import functools
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

_UINT_BY_BITS = {16: jnp.uint16, 8: jnp.uint8}
# Runs whose page copies are in flight at once: a run's merge is a few
# hundred bundles, so its copies' latency, not their bytes, bounds a
# one-run-at-a-time pipeline (~0.5 us per run and cache in the c48 twins,
# j-efdac848). At 4 a 4-bit decode run still took ~0.37 us for a ~360-bundle
# body (c48 decode twin j-c22c589e: 37 runs, 13.9 us per layer).
_DEPTH = 8
# Rows of an 8-bit sublane tile: row windows start at a multiple.
_ROW_ALIGN = 32
_LANES = 128
# Batches `write_fp4_runs` stages whole in VMEM: the bf16 keys, their group
# words and nibbles and the lane-major scales, ~2 MiB at G = 4 and 512 tokens,
# beside its 64-page ring (~5 MiB).
_FP4_MAX_TOKENS = 512


class Rows(NamedTuple):
    """One token row per slot of a packed ``[pages, S / p (+ 1), p, W]`` cache.

    ``rows [T, W]`` are in the cache dtype, or uint8 nibbles below 16 with
    ``bits=4`` (the 4-bit caches of `msa_fp4`, 8 slots per 32-bit word).
    `scales` (f32 ``[T]``) go to the last word row of a page with folded
    scales (`msa_fp4.scales_in_page`), lane = slot.
    """

    cache: jax.Array
    rows: jax.Array
    bits: int | None = None
    scales: jax.Array | None = None


class SlotValues(NamedTuple):
    """Per-slot f32 ``values [T, n]`` into rows ``[row0, row0 + n)`` of an f32
    ``[pages, rows, S]`` cache, lane = slot; the page's other rows keep their
    values (a scale page shared by several layers)."""

    cache: jax.Array
    values: jax.Array
    row0: int = 0


class _RowsSpec(NamedTuple):
    bits: int
    folds: int  # 128-lane blocks of a row
    data_rows: int  # word rows holding slots
    scale_lane: int | None  # lane of the lane values holding folded scales


class _ValuesSpec(NamedTuple):
    num_values: int  # lanes [row0, row0 + num_values) of the lane values
    row0: int = 0  # = their first row in the page


def _kernel(
    # Scalar prefetch
    num_runs_ref,  # [1]
    run_page_ref,  # [R] page of each run
    run_lo_ref,  # [R] first slot of each run within its page
    run_hi_ref,  # [R] one past the last slot
    run_tok0_ref,  # [R] first token of each run
    *refs,
    specs: tuple,
    page_size: int,
    num_tokens: int,
    window: int,
    has_lanes: bool,
    prologue=None,
    stage=None,
    first_page=None,
    source=None,
    fold=None,
):
    """In (HBM): each `Rows` target's rows ``[T, W]`` as unsigned ints of its
    slot width (8 bits for 4-bit slots), the lane values ``[T, 128]`` (if
    any), then the caches; out: the caches, aliased.

    A run's tokens ``tok0 + i`` take slots ``lo + i`` of its page: slot ``s``
    reads batch row ``tok0 - lo + s``. Each run copies in a `window` of
    ``S + 32`` batch rows (the whole batch, if shorter) holding all of its
    tokens (clamped into the batch; rows past its tokens are never selected),
    widened to 32 bits at row ``S`` of a ``[W / 128, 2S + window + 8, 128]``
    staging buffer (Mosaic's strided loads need 32-bit 128-lane rows), so
    slot 0's row there is ``S + tok0 - lo - start`` >= 1.

    With `stage` there are no row inputs and the batch is one window:
    ``stage(staging, lane_window)`` fills slot 0 of both once, before the
    first merge, and runs copy only their pages.

    With a `source` (`_RunSource`) there are no row inputs either: each run
    copies its window of the source's inputs (``source.copies``) and
    ``source.fill(slot, staging, lane_window, start)`` writes slot 0 of the
    staging and lane window from them at the run's merge (`start`: the
    window's first batch row).

    `prologue()` runs first when there are runs, and ``first_page(i)``, if
    given, is the page of run ``i < _DEPTH`` for the copies started before
    `stage` (`msa_dcp_owner_write`: its run tables are still in flight then).

    With a `fold` (`_QueryFold`), its steps run interleaved with the runs,
    step ``i`` before run ``i``, so each one's copies are in flight while
    the other computes.

    Every index is in bounds by construction (run pages are the valid ones
    the run finders keep, slots stay in the page, staging reads in its
    rows), so the calls drop Mosaic's per-copy bounds checks: scalar issue
    slots on each run's six page copies (T128 decode, 16 runs on this rank:
    6.1 -> 5.3 us per call on one tpu7x TensorCore)."""
    num_rows = sum(isinstance(s, _RowsSpec) for s in specs)
    staged = stage is not None
    no_rows = staged or source is not None
    it = iter(refs)
    words_hbm = [] if no_rows else [next(it) for _ in range(num_rows)]
    lanes_hbm = next(it) if has_lanes and not no_rows else None
    for _ in specs:  # the aliased inputs: `caches` below are the same buffers
        next(it)
    caches = [next(it) for _ in specs]
    windows = [] if no_rows else [next(it) for _ in range(num_rows)]
    staging = [next(it) for _ in range(num_rows)]
    lane_window = next(it) if has_lanes else None
    in_bufs = [next(it) for _ in specs]
    out_bufs = [next(it) for _ in specs]
    in_sem, out_sem = next(it), next(it)

    def placement(r):  # start is 0 when the window is the whole batch
        base = run_tok0_ref[r] - run_lo_ref[r]
        start = jnp.minimum(
            jnp.maximum(base, 0) // _ROW_ALIGN * _ROW_ALIGN, num_tokens - window
        )
        return pl.multiple_of(start, _ROW_ALIGN), page_size + base - start

    def in_copies(r, slot, page=None):
        page = run_page_ref[r] if page is None else page
        copies = []
        if source is not None:
            copies += source.copies(placement(r)[0], slot, in_sem.at[slot])
        elif not staged:  # staged runs copy only their page (no first-slot reads)
            start, _ = placement(r)
            rows = pl.ds(start, window)
            copies += [
                pltpu.make_async_copy(w.at[rows], buf.at[slot], in_sem.at[slot])
                for w, buf in zip(words_hbm, windows)
            ]
            if has_lanes:
                copies.append(
                    pltpu.make_async_copy(
                        lanes_hbm.at[rows],
                        lane_window.at[slot, pl.ds(page_size, window)],
                        in_sem.at[slot],
                    )
                )
        copies += [
            pltpu.make_async_copy(cache.at[page], buf.at[slot], in_sem.at[slot])
            for cache, buf in zip(caches, in_bufs)
        ]
        return copies

    def out_copies(r, slot):
        page = run_page_ref[r]
        return [
            pltpu.make_async_copy(buf.at[slot], cache.at[page], out_sem.at[slot])
            for cache, buf in zip(caches, out_bufs)
        ]

    def merge(r, slot):
        lo, hi = run_lo_ref[r], run_hi_ref[r]
        start, row0 = placement(r)
        if source is not None:
            source.fill(slot, staging, lane_window.at[slot], start)
        # [lane value, slot]: the run's lane values, one row per value.
        by_slot = None
        if has_lanes:
            lane_rows = lane_window.at[0 if staged else slot]
            by_slot = lane_rows[pl.ds(row0, page_size), :].T
        staging_left = iter(staging)
        windows_left = iter(windows)
        for spec, in_buf, out_buf in zip(specs, in_bufs, out_bufs):
            if isinstance(spec, _ValuesSpec):
                page = in_buf[slot]
                rows, lanes = page.shape
                row = jax.lax.broadcasted_iota(jnp.int32, page.shape, 0)
                lane = jax.lax.broadcasted_iota(jnp.int32, page.shape, 1)
                take = (row < spec.row0 + spec.num_values) & (lane >= lo) & (lane < hi)
                if spec.row0:
                    take &= row >= spec.row0
                values = pltpu.bitcast(by_slot[:rows], jnp.float32)
                out_buf[slot] = jnp.where(take, values, page)
                continue
            buf = next(staging_left)
            if not no_rows:
                new_rows = next(windows_left)[slot].astype(jnp.uint32)
                if spec.bits == 4:
                    new_rows = new_rows & 0xF
                for f in range(spec.folds):
                    buf[f, pl.ds(page_size, window)] = new_rows[
                        :, f * _LANES : (f + 1) * _LANES
                    ]
            whole = functools.partial(
                _merge_page, spec, buf, in_buf, out_buf, slot, lo, hi, row0, by_slot
            )
            if _windowed(spec):
                packing = 32 // spec.bits
                first = lo // packing
                narrow = (hi - 1) // packing - first <= 1
                first = jnp.minimum(first, spec.data_rows - 2)
                run = (lo, hi, row0, first, by_slot)
                rows = functools.partial(
                    _merge_word_rows, spec, buf, in_buf, out_buf, slot, *run
                )
                pl.when(narrow)(rows)
                pl.when(jnp.logical_not(narrow))(whole)
            else:
                whole()

    num_runs = num_runs_ref[0]

    def start(r, slot, page=None):
        for c in in_copies(r, slot, page):
            c.start()

    def first_start(i):
        start(i, i, None if first_page is None else first_page(i))

    if fold is not None:
        fold.start()
    if prologue is not None:
        pl.when(num_runs > 0)(prologue)
    for i in range(_DEPTH):
        pl.when(i < num_runs)(functools.partial(first_start, i))
    if staged:  # behind the first runs' page copies
        pl.when(num_runs > 0)(functools.partial(stage, staging, lane_window))

    def body(r, carry):
        slot = r % _DEPTH
        for c in in_copies(r, slot):
            c.wait()

        @pl.when(r >= _DEPTH)
        def _():  # the out buffer's previous run
            for c in out_copies(r - _DEPTH, slot):
                c.wait()

        merge(r, slot)
        for c in out_copies(r, slot):
            c.start()

        pl.when(r + _DEPTH < num_runs)(functools.partial(start, r + _DEPTH, slot))

        return carry

    if fold is None:
        jax.lax.fori_loop(0, num_runs, body, 0)
    else:

        def interleaved(i, carry):
            pl.when(i < fold.steps)(functools.partial(fold.step, i))

            @pl.when(i < num_runs)
            def _():
                body(i, carry)

            return carry

        jax.lax.fori_loop(0, jnp.maximum(num_runs, fold.steps), interleaved, 0)

    def drain(r, carry):
        for c in out_copies(r, r % _DEPTH):
            c.wait()
        return carry

    jax.lax.fori_loop(jnp.maximum(num_runs - _DEPTH, 0), num_runs, drain, 0)
    if fold is not None:
        fold.finish()


def _windowed(spec) -> bool:
    """Whether a run of at most two word rows of `spec`'s page merges only
    those rows (and its folded scale row; `_merge_word_rows`): 4-bit rows."""
    return isinstance(spec, _RowsSpec) and spec.bits == 4 and spec.data_rows >= 2


def _merge_page(spec, buf, in_buf, out_buf, slot, lo, hi, row0, by_slot):
    """`_kernel`'s merge of slots ``[lo, hi)`` of a `_RowsSpec` target from
    its staging `buf` (slot ``s`` at row ``row0 + s``) into the whole page."""
    words = in_buf.bitcast(jnp.uint32)[slot, :, 0, :]
    rows, width = words.shape
    packing = 32 // spec.bits
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, width), 0)
    for j in range(packing):
        slot_j = row * packing + j  # past the data rows: >= S, never taken
        take = (slot_j >= lo) & (slot_j < hi)
        keep = jnp.uint32(~(((1 << spec.bits) - 1) << (spec.bits * j)) & 0xFFFFFFFF)
        # Slots j, p + j, ...: rows at stride p.
        new = jnp.concatenate(
            [
                buf.at[f][pl.ds(row0 + j, spec.data_rows, stride=packing)]
                for f in range(spec.folds)
            ],
            axis=1,
        )
        if spec.data_rows < rows:
            new = jnp.pad(new, ((0, rows - spec.data_rows), (0, 0)))
        merged = (words & keep) | (new << jnp.uint32(spec.bits * j))
        words = jnp.where(take, merged, words)
    if spec.scale_lane is not None:  # last word row: one scale per slot (lane)
        bits = by_slot[spec.scale_lane : spec.scale_lane + 1]
        if width > _LANES:
            bits = jnp.pad(bits, ((0, 0), (0, width - _LANES)))
        lane = jax.lax.broadcasted_iota(jnp.int32, (rows, width), 1)
        take = (row == rows - 1) & (lane >= lo) & (lane < hi)
        words = jnp.where(take, bits[:, :width], words)
    out_buf.bitcast(jnp.uint32)[slot, :, 0, :] = words


def _merge_word_rows(spec, buf, in_buf, out_buf, slot, lo, hi, row0, first, by_slot):
    """`_merge_page` of a run inside word rows ``first, first + 1``: the page
    copied as is, then only those rows merged (`_windowed`). Each row's ``p``
    slots are ``p`` consecutive staging rows, shifted into their bits and
    OR-ed over the sublanes, instead of ``p`` strided passes over the whole
    page (a decode run's 8 tokens: 2 of a 16-row page's rows). The OR needs
    the staging to hold slot values of `spec.bits` bits, as every fill
    writes them."""
    packing = 32 // spec.bits
    sub = jax.lax.broadcasted_iota(jnp.int32, (packing, _LANES), 0)
    shift = (sub * spec.bits).astype(jnp.uint32)
    out_buf[slot] = in_buf[slot]
    words_in = in_buf.bitcast(jnp.uint32)
    words_out = out_buf.bitcast(jnp.uint32)
    for i in range(2):
        row = first + i
        slots = row * packing + sub
        take = (slots >= lo) & (slots < hi)

        def packed(x, take=take):  # [p, 128] -> [1, 128]: row j at bits of slot j
            x = jnp.where(take, x, jnp.uint32(0)) << shift
            k = packing // 2
            while k:
                x = x | pltpu.roll(x, k, 0)
                k //= 2
            return x[:1]

        mask = packed(jnp.full((packing, _LANES), (1 << spec.bits) - 1, jnp.uint32))
        new = jnp.concatenate(
            [
                packed(buf.at[f][pl.ds(row0 + row * packing, packing), :])
                for f in range(spec.folds)
            ],
            axis=1,
        )
        keep = ~jnp.concatenate([mask] * spec.folds, axis=1)
        words_out[slot, row] = (words_in[slot, row] & keep) | new
    if spec.scale_lane is not None:  # the folded scale row, as `_merge_page`
        last = in_buf.shape[1] - 1
        bits = by_slot[spec.scale_lane : spec.scale_lane + 1]
        width = words_in.shape[-1]
        if width > _LANES:
            bits = jnp.pad(bits, ((0, 0), (0, width - _LANES)))
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, width), 1)
        take = (lane >= lo) & (lane < hi)
        words_out[slot, last] = jnp.where(take, bits[:, :width], words_in[slot, last])


def _runs_kernel(pages_ref, slots_ref, *refs, num_pages: int, max_runs: int, **kw):
    """`_kernel` with the token runs (`token_runs`) found in the kernel: a
    scalar pass over the tokens' ``(page, slot)`` (SMEM) fills the run
    tables in SMEM scratch, then the run loop reads them. The last five
    refs are those tables (count, page, first slot, end slot, first token)."""
    *refs, n_ref, page_ref, lo_ref, hi_ref, tok0_ref = refs
    num_tokens = pages_ref.shape[0]

    def token(t, carry):
        n, prev_page, prev_slot, live = carry
        page, slot = pages_ref[t], slots_ref[t]
        valid = (page >= 0) & (page < num_pages)
        start = valid & ((page != prev_page) | (slot != prev_slot + 1))
        new = start & (n < max_runs)
        # `live`: the token's run is recorded (runs past `max_runs` are not).
        live = jnp.where(start, new, live)
        r = jnp.where(new, n, n - 1)

        @pl.when(new)
        def _():
            page_ref[r] = page
            lo_ref[r] = slot
            tok0_ref[r] = t

        @pl.when(valid & live)
        def _():  # one past the run's last token's slot so far
            hi_ref[r] = slot + 1

        return n + new.astype(jnp.int32), page, slot, live

    n, _, _, _ = jax.lax.fori_loop(
        0,
        num_tokens,
        token,
        (jnp.int32(0), jnp.int32(-1), jnp.int32(-2), jnp.bool_(False)),
        unroll=8,  # a decode request's 8 rows per loop step
    )
    n_ref[0] = n
    _kernel(n_ref, page_ref, lo_ref, hi_ref, tok0_ref, *refs, **kw)


def _window(page_size: int) -> int:
    """Batch rows a run copies: its page's slots and the alignment slack,
    a multiple of `_ROW_ALIGN` so that a window clamped to the batch's end
    starts aligned too."""
    return -(-page_size // _ROW_ALIGN) * _ROW_ALIGN + _ROW_ALIGN


def _slot_words(target: Rows) -> tuple[jax.Array, _RowsSpec, int]:
    """A `Rows` target's rows ``[T, W]`` as unsigned ints of its slot width
    (uint8 nibbles for 4-bit slots; the kernel widens a run's window to 32
    bits, so XLA moves the rows at their own width), its spec (no scale lane
    yet) and its page's slot count."""
    cache = target.cache
    _, rows_per_page, word_bytes, width = cache.shape
    bits = target.bits or 32 // word_bytes
    folded = target.scales is not None
    if folded and not (
        bits == 4 and msa_fp4.scales_in_page(rows_per_page, cache.dtype)
    ):
        raise ValueError(
            f"scales need a 4-bit cache with a scale row, got {cache.shape}"
        )
    if width % _LANES:
        raise ValueError(f"cache rows must be whole 128-lane blocks, got {cache.shape}")
    if bits == 4:
        words = target.rows.astype(jnp.uint8)
    else:
        words = jax.lax.bitcast_convert_type(target.rows, _UINT_BY_BITS[bits])
    data_rows = rows_per_page - 1 if folded else rows_per_page
    spec = _RowsSpec(bits, width // _LANES, data_rows, None)
    return words, spec, data_rows * 32 // bits


def write_runs(
    targets: Sequence[Rows | SlotValues],
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    interpret: bool = False,
    runs_in_kernel: bool = False,
) -> list[jax.Array]:
    """Write token ``t``'s rows / values of every target at ``(pages[t],
    slots[t])`` of its cache; returns the caches in `targets` order.
    `runs_in_kernel`: the kernel finds the token runs itself (`_runs_kernel`)
    instead of XLA (`token_runs`); the same writes.

    The caches share the page geometry (same pages, slots per page). Tokens
    with a page outside the caches are dropped. Consecutive tokens of a run
    must take consecutive slots of one page, as a request's new tokens do;
    a run boundary is wherever that breaks, and no two runs may share a page
    (the kernel copies a run's page in while earlier runs' pages are still
    being written back; tokens map to pages by whole blocks, so a request's
    tokens in one page are one run).
    `max_runs` bounds the number of runs (see `max_write_runs`).
    """
    num_tokens = pages.shape[0]
    num_pages = targets[0].cache.shape[0]
    if any(t.cache.shape[0] != num_pages for t in targets):
        raise ValueError("write_runs targets must share their pages")
    if not runs_in_kernel:
        num_runs, run_page, run_lo, run_hi, run_tok0 = token_runs(
            pages, slots, num_pages, max_runs
        )
    words, specs, scale_lanes = [], [], []
    lane_values = None
    page_size = None
    for target in targets:
        if isinstance(target, SlotValues):
            if lane_values is not None:
                raise ValueError("write_runs takes at most one SlotValues target")
            n = target.values.shape[1]
            if target.row0 + n > min(target.cache.shape[1], _LANES):
                raise ValueError(
                    f"rows [{target.row0}, {target.row0 + n}) past the "
                    f"{target.cache.shape[1]} rows of {target.cache.shape}"
                )
            specs.append(_ValuesSpec(n, target.row0))
            lane_values = jax.lax.bitcast_convert_type(
                target.values.astype(jnp.float32), jnp.uint32
            )
            if target.row0:  # value i at lane (= page row) row0 + i
                lane_values = jnp.pad(lane_values, ((0, 0), (target.row0, 0)))
            size = target.cache.shape[2]
        else:
            w, spec, size = _slot_words(target)
            if target.scales is not None:  # folded scales from the last lanes down
                lane = _LANES - 1 - len(scale_lanes)
                bits = jax.lax.bitcast_convert_type(
                    target.scales.astype(jnp.float32), jnp.uint32
                )
                scale_lanes.append((lane, bits))
                spec = spec._replace(scale_lane=lane)
            words.append(w)
            specs.append(spec)
        if page_size not in (None, size):
            raise ValueError("write_runs targets must share their page size")
        page_size = size
    has_lanes = lane_values is not None or bool(scale_lanes)
    if has_lanes and page_size != _LANES:
        raise ValueError(f"per-slot values need {_LANES}-slot pages, got {page_size}")
    padded = max(-(-num_tokens // _ROW_ALIGN) * _ROW_ALIGN, _ROW_ALIGN)
    # A batch shorter than a window is every run's window: no rows to pad.
    window = min(_window(page_size), padded)
    pad = ((0, padded - num_tokens), (0, 0))
    inputs = [jnp.pad(w, pad) for w in words]
    if has_lanes:  # one elementwise fusion: no column concatenates
        if lane_values is None:
            lanes = jnp.zeros((num_tokens, _LANES), jnp.uint32)
        else:
            lanes = jnp.pad(lane_values, ((0, 0), (0, _LANES - lane_values.shape[1])))
        lane = jnp.arange(_LANES, dtype=jnp.int32)
        for i, bits in scale_lanes:
            lanes = jnp.where(lane == i, bits[:, None], lanes)
        inputs.append(jnp.pad(lanes, pad))
    caches = [t.cache for t in targets]
    buffer_rows = 2 * page_size + window + 8
    scratch = [pltpu.VMEM((_DEPTH, window) + w.shape[1:], w.dtype) for w in words]
    scratch += [
        pltpu.VMEM((w.shape[1] // _LANES, buffer_rows, _LANES), jnp.uint32)
        for w in words
    ]
    if has_lanes:
        scratch.append(pltpu.VMEM((_DEPTH, buffer_rows, _LANES), jnp.uint32))
    pages_scratch = [pltpu.VMEM((_DEPTH,) + c.shape[1:], c.dtype) for c in caches]
    scratch += pages_scratch + pages_scratch
    scratch += [pltpu.SemaphoreType.DMA((_DEPTH,))] * 2
    vmem_bytes = sum(
        (_DEPTH * window * w.dtype.itemsize + buffer_rows * 4) * w.shape[1]
        for w in words
    )
    vmem_bytes += _DEPTH * buffer_rows * _LANES * 4 * has_lanes
    vmem_bytes += 2 * sum(_DEPTH * c[0].size * c.dtype.itemsize for c in caches)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    kernel_kw = dict(
        specs=tuple(specs),
        page_size=page_size,
        num_tokens=padded,
        window=window,
        has_lanes=has_lanes,
    )
    if runs_in_kernel:
        kernel = functools.partial(
            _runs_kernel, num_pages=num_pages, max_runs=max_runs, **kernel_kw
        )
        scalars = (pages.astype(jnp.int32), slots.astype(jnp.int32))
        scratch += [pltpu.SMEM((1,), jnp.int32)] + [
            pltpu.SMEM((max_runs,), jnp.int32) for _ in range(4)
        ]
    else:
        kernel = functools.partial(_kernel, **kernel_kw)
        scalars = (num_runs[None], run_page, run_lo, run_hi, run_tok0)
    first_cache = len(scalars) + len(inputs)
    return tight_vmem.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            grid=(1,),
            in_specs=[any_spec] * (len(inputs) + len(caches)),
            out_specs=[any_spec] * len(caches),
            scratch_shapes=scratch,
        ),
        out_shape=[jax.ShapeDtypeStruct(c.shape, c.dtype) for c in caches],
        input_output_aliases={first_cache + i: i for i in range(len(caches))},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=max(32 << 20, vmem_bytes + (16 << 20)),
            disable_bounds_checks=True,  # in bounds: see `_kernel`
        ),
        interpret=interpret,
        name="minimax_m3_msa_write_runs",
    )(*scalars, *inputs, *caches)


def _hadamard(n: int) -> jax.Array:
    """`msa_fp4.hadamard` (``H[i, j] = (-1)^popcount(i & j)``) built in-kernel."""
    i = jax.lax.broadcasted_iota(jnp.int32, (n, n), 0)
    v = i & jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)
    shift = 1
    while shift < n:
        v ^= v >> shift
        shift *= 2
    return jnp.where((v & 1) == 1, -1.0, 1.0).astype(jnp.bfloat16)


def _quantize(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`msa_fp4.quantize` of f32 rows, bit for bit: (uint32 nibbles, f32
    ``[T, 1]`` scales)."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale = amax / msa_fp4.INT4_MAX
    inv = jnp.where(amax > 0, msa_fp4.INT4_MAX / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.clip(jnp.round(x * inv), -msa_fp4.INT4_MAX, msa_fp4.INT4_MAX)
    return (q.astype(jnp.int32) & 0xF).astype(jnp.uint32), scale


def _stage_fp4(staging, lane_rows, row, kv, index_keys, row0: int) -> None:
    """Rotate and quantize one batch of keys into `_kernel`'s staging from
    its row `row` on: `kv` loads the bf16 ``[n, D]`` K / V rows of head ``g``
    as items ``2g`` / ``2g + 1`` (nibbles into those folds of ``staging[0]``,
    scales into lanes ``row0 + 2g`` / ``row0 + 2g + 1`` of `lane_rows`),
    `index_keys` the index keys (nibbles into ``staging[1]``, scale into lane
    127)."""
    ik = index_keys()
    num_tokens, width = ik.shape
    h = _hadamard(width)
    rows = pl.ds(row, num_tokens)
    lane = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, _LANES), 1)
    lanes = jnp.zeros((num_tokens, _LANES), jnp.uint32)

    def rotated(x):
        return jnp.dot(x, h, preferred_element_type=jnp.float32)

    for i, load in enumerate(kv):
        nib, scale = _quantize(rotated(load()))
        staging[0][i, rows] = nib
        lanes = jnp.where(lane == row0 + i, pltpu.bitcast(scale, jnp.uint32), lanes)
    nib, scale = _quantize(rotated(ik))
    staging[1][0, rows] = nib
    lanes = jnp.where(lane == _LANES - 1, pltpu.bitcast(scale, jnp.uint32), lanes)
    lane_rows[rows, :] = lanes


@dataclasses.dataclass(frozen=True)
class _Column:
    """A column of a flat ``[columns * rows]`` SMEM table ref, read like a ref."""

    table: Any
    offset: int

    def __getitem__(self, index):
        return self.table[self.offset + index]


# `write_fp4_runs`' group words: word ``g`` holds the nibbles of tokens ``8g
# .. 8g + 7`` (token ``8g + j`` in bits ``4j .. 4j + 3``), behind this many
# groups of zeros, since a run's slot 0 sits up to a page before its first
# token; the lane values (scales) likewise sit a lane tile in.
_GROUP_PAD = _LANES // msa_fp4.TOKENS_PER_WORD
_LANE_PAD = _LANES
# Runs whose page copies `write_fp4_runs` keeps in flight: its merge is short,
# so the copies' latency sets the pace (T512 decode, 64 runs: 8.1 -> 7.3 us
# per call from 16 to 32 on one tpu7x TensorCore).
_FP4_DEPTH = 32
# `_fp4_run_params` rows.
_PAGE, _LO, _HI, _NARROW, _FIRST, _GROUP, _SHIFT, _BITS0, _BITS1, _COL = range(10)
_NUM_PARAMS = 10


def _group_rows(num_tokens: int) -> int:
    """Rows of `write_fp4_runs`' group words: the pad, the batch's groups and
    the 17 words a whole page past the last token reads."""
    rows = _GROUP_PAD + num_tokens // msa_fp4.TOKENS_PER_WORD + 2 * _GROUP_PAD + 1
    return -(-rows // 8) * 8


def _windows(groups, fold, group, shift, rows: int):
    """Word rows ``i < rows`` of the nibbles of 8 consecutive tokens each,
    starting `shift` / 4 tokens into group ``group + i`` of `groups`."""
    lo = groups[fold, pl.ds(group, rows), :]
    hi = groups[fold, pl.ds(group + 1, rows), :]
    up = jnp.where(shift > 0, hi << (32 - shift), jnp.uint32(0))
    return (lo >> shift) | up


def _slot_bits(row, lo, hi):
    """The nibble bits of slots ``[lo, hi)`` in word row(s) `row` of a 4-bit
    page (uint32, same shape as `row`)."""
    packing = msa_fp4.TOKENS_PER_WORD
    first = jnp.clip(lo - packing * row, 0, packing)
    count = jnp.clip(hi - packing * row, 0, packing) - first
    ones = jnp.uint32(0xFFFFFFFF) >> (32 - 4 * count).astype(jnp.uint32)
    return jnp.where(count > 0, ones << (4 * first).astype(jnp.uint32), jnp.uint32(0))


def _fp4_run_params(page, lo, hi, tok0, data_rows: int) -> jax.Array:
    """`_fp4_kernel`'s per-run scalars (``[_NUM_PARAMS, R]`` int32), in XLA:
    page, slots ``[lo, hi)``, whether the run lies in two word rows, the rows
    ``first, first + 1`` every run merges and their nibble bits ``bits0,
    bits1`` (a longer run has ``first`` 0 and then merges every row), the
    group word and bit shift of row ``first``'s window, and the lane of
    ``lanes_t`` holding slot 0's value."""
    packing = msa_fp4.TOKENS_PER_WORD
    base = tok0 - lo  # slot s takes token s + base
    narrow = (hi - 1) // packing - lo // packing <= 1
    first = jnp.where(narrow, jnp.minimum(lo // packing, data_rows - 2), 0)
    window = base + packing * (_GROUP_PAD + first)
    bits = [
        jax.lax.bitcast_convert_type(_slot_bits(first + i, lo, hi), jnp.int32)
        for i in range(2)
    ]
    return jnp.stack(
        [
            page,
            lo,
            hi,
            narrow.astype(jnp.int32),
            first,
            window // packing,
            4 * (window % packing),
            *bits,
            base + _LANE_PAD,
        ]
    ).astype(jnp.int32)


def _fp4_kernel(
    num_runs_ref,
    pages_vmem,
    tables_hbm,
    k_hbm,
    v_hbm,
    ik_hbm,
    *refs,
    row0: int,
    max_runs: int,
    num_tokens: int,
):
    """`write_fp4`'s three caches written by token run (`token_runs`),
    rotating and quantizing the step's keys in the kernel: K/V nibbles of
    head ``g`` into folds ``2g`` / ``2g + 1`` of the K/V page, their scales
    into scale-page rows ``row0 + 2g`` / ``row0 + 2g + 1``, the index-key
    nibbles into the index page and their scales into its last word row.

    The keys are staged once, as group words (`_GROUP_PAD`) per fold and the
    scales transposed to one lane per token (``lanes_t``), so a run's merge
    reads each word row it writes as two group words shifted into place
    (`_windows`) and its slots' scales by one lane rotate, whatever its first
    slot. Its scalars come precomputed (`_fp4_run_params`). Pages are merged
    in place in a ring of ``2 * _FP4_DEPTH`` buffers, with ``_FP4_DEPTH``
    runs' page copies in flight.

    Only the run count is scalar-prefetched. The run tables are copied into
    SMEM beside the keys' copies, and only by a call with runs; the first
    runs' page copies take their pages from ``pages_vmem`` (``[1, lanes]``,
    the page column in VMEM) instead, so the tables' copy lands behind them
    rather than ahead of them. The staging
    leaves its pads unset: a merge reads them only under its slot bits'
    complement. Every index is in bounds by construction, so the call drops
    Mosaic's per-copy bounds checks."""
    caches = refs[3:6]  # refs[:3] are the aliased inputs: the same buffers
    k_buf, v_buf, ik_buf, tables, sem, nib, lanes_t = refs[6:13]
    kv_groups, ix_groups, kv_bufs, ix_bufs, sc_bufs, in_sem, out_sem = refs[13:]
    bufs = (kv_bufs, ix_bufs, sc_bufs)
    kv_words, ix_words = (x.bitcast(jnp.uint32) for x in (kv_bufs, ix_bufs))
    width = ik_buf.shape[1]
    num_items = kv_groups.shape[0]
    data_rows = kv_bufs.shape[1]
    packing = msa_fp4.TOKENS_PER_WORD
    ring = 2 * _FP4_DEPTH
    key_copies = [
        pltpu.make_async_copy(src, dst, sem.at[0])
        for src, dst in ((k_hbm, k_buf), (v_hbm, v_buf), (ik_hbm, ik_buf))
    ]
    table_copy = pltpu.make_async_copy(tables_hbm, tables, sem.at[1])

    def param(i, r):
        return tables[i * max_runs + r]

    def stage():
        for c in key_copies:
            c.wait()
        h = _hadamard(width)
        items = [
            (buf, g * width, kv_groups, 2 * g + j, row0 + 2 * g + j)
            for g in range(num_items // 2)
            for j, buf in enumerate((k_buf, v_buf))
        ] + [(ik_buf, 0, ix_groups, 0, _LANES - 1)]
        # One nibble buffer per item, so that the items' packs overlap.
        for c0 in range(0, num_tokens, _LANES):
            size = min(_LANES, num_tokens - c0)
            for item, (buf, col, groups, fold, value) in enumerate(items):
                x = buf[pl.ds(c0, size), pl.ds(col, width)]
                q, _ = _quantize(jnp.dot(x, h, preferred_element_type=jnp.float32))
                item_nib = nib.at[item]
                item_nib[pl.ds(0, size), :] = q
                words = item_nib[pl.ds(0, size // packing, stride=packing), :]
                for j in range(1, packing):
                    part = item_nib[pl.ds(j, size // packing, stride=packing), :]
                    words = words | (part << jnp.uint32(4 * j))
                group0 = _GROUP_PAD + c0 // packing
                groups[fold, pl.ds(group0, size // packing), :] = words
                # The same dots with tokens on lanes (H is symmetric): the
                # scales come out one per lane, with no transpose. Their bits
                # match the nibbles' scales because the MXU sums both forms'
                # products in one order (checked on tpu7x down to sums that
                # round: elements 2^-20 .. 2^20 within a row).
                rotated_t = jax.lax.dot_general(
                    h, x, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                amax = jnp.max(jnp.abs(rotated_t), axis=0, keepdims=True)
                scale = pltpu.bitcast(amax / msa_fp4.INT4_MAX, jnp.uint32)
                lanes_t[value : value + 1, pl.ds(_LANE_PAD + c0, size)] = scale

    def copies(b, r, out, page=None):
        """Run `r`'s page copies into (out of) buffer `b`."""
        sem = (out_sem if out else in_sem).at[b]
        page = param(_PAGE, r) if page is None else page
        pairs = [(cache.at[page], buf.at[b]) for cache, buf in zip(caches, bufs)]
        return [
            pltpu.make_async_copy(*(pair[::-1] if out else pair), sem) for pair in pairs
        ]

    def start(cs):
        for c in cs:
            c.start()

    def wait(cs):
        for c in cs:
            c.wait()

    def merge(r, b, whole=False):
        lo, hi = param(_LO, r), param(_HI, r)
        first, group = param(_FIRST, r), param(_GROUP, r)
        shift = param(_SHIFT, r).astype(jnp.uint32)

        def merge_rows(words, groups, row, rows, bits):
            folds = groups.shape[0]
            new = jnp.concatenate(
                [
                    _windows(groups, f, group + (row - first), shift, rows)
                    for f in range(folds)
                ],
                axis=1,
            )
            bits = jnp.concatenate([bits] * folds, axis=1)
            if rows == 1:
                old = words[b, row]
                words[b, row] = (old & ~bits) | (new & bits)
            else:
                old = words[b, :rows, 0, :]
                words[b, :rows, 0, :] = (old & ~bits) | (new & bits)

        if whole:
            row = jax.lax.broadcasted_iota(jnp.int32, (data_rows, _LANES), 0)
            bits = _slot_bits(row, lo, hi)
            for words, groups in ((kv_words, kv_groups), (ix_words, ix_groups)):
                merge_rows(words, groups, first, data_rows, bits)
            return
        # Rows `first, first + 1` (a longer run then merges every row again).
        for i in range(2):
            bits = jax.lax.bitcast_convert_type(param(_BITS0 + i, r), jnp.uint32)
            bits = jnp.full((1, _LANES), bits, jnp.uint32)
            for words, groups in ((kv_words, kv_groups), (ix_words, ix_groups)):
                merge_rows(words, groups, first + i, 1, bits)

        # The slots' lane values: slot s's at lane s + col of lanes_t.
        col = param(_COL, r)
        block = pl.multiple_of(col // _LANES * _LANES, _LANES)
        split = _LANES - col % _LANES
        rot = split % _LANES
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, _LANES), 1)
        take = (lane >= lo) & (lane < hi)

        def slot_values(r0):
            pair = lanes_t[pl.ds(r0, 8), pl.ds(block, 2 * _LANES)]
            left = pltpu.roll(pair[:, :_LANES], rot, 1)
            right = pltpu.roll(pair[:, _LANES:], rot, 1)
            return jnp.where(lane < split, left, right)

        sc = sc_bufs.at[b]
        for r0 in range(0, sc.shape[0], 8):  # scale-page row = lane value
            row = r0 + jax.lax.broadcasted_iota(jnp.int32, (8, _LANES), 0)
            values = pltpu.bitcast(slot_values(r0), jnp.float32)
            sc_take = take & (row >= row0) & (row < row0 + num_items)
            sc[pl.ds(r0, 8), :] = jnp.where(sc_take, values, sc[pl.ds(r0, 8), :])
        ix_scales = slot_values(_LANES - 8)[7:8]
        last = ix_words.shape[1] - 1
        ix_words[b, last, :, :] = jnp.where(
            take[:1], ix_scales, ix_words[b, last, :, :]
        )

    num_runs = num_runs_ref[0]

    @pl.when(num_runs > 0)
    def _():
        table_copy.start()
        for c in key_copies:
            c.start()

    first_pages = pages_vmem[...]  # one block: the extractions overlap
    first_pages = [first_pages[0, i] for i in range(_FP4_DEPTH)]
    for i in range(_FP4_DEPTH):
        pl.when(i < num_runs)(lambda i=i: start(copies(i, i, False, first_pages[i])))
    pl.when(num_runs > 0)(stage)
    pl.when(num_runs > 0)(table_copy.wait)  # it lands while the keys are staged

    def process(runs):
        """Runs `runs` (one or two): two runs' merges overlap."""
        for r in runs:
            wait(copies(r % ring, r, False))

        @pl.when(runs[0] >= _FP4_DEPTH)
        def _():  # the buffers the runs `_FP4_DEPTH` ahead copy into
            for r in runs:
                prev = r - _FP4_DEPTH
                wait(copies(prev % ring, prev, True))

        for r in runs:
            merge(r, r % ring)
        for r in runs:
            longer = param(_NARROW, r) == 0
            pl.when(longer)(functools.partial(merge, r, r % ring, whole=True))
        for r in runs:
            start(copies(r % ring, r, True))
        for r in runs:
            nxt = r + _FP4_DEPTH
            pl.when(nxt < num_runs)(
                functools.partial(lambda n: start(copies(n % ring, n, False)), nxt)
            )

    def pair(i, carry):
        process((2 * i, 2 * i + 1))
        return carry

    jax.lax.fori_loop(0, num_runs // 2, pair, 0)
    pl.when(num_runs % 2 == 1)(lambda: process((num_runs - 1,)))

    def drain(r, carry):
        wait(copies(r % ring, r, True))
        return carry

    jax.lax.fori_loop(jnp.maximum(num_runs - _FP4_DEPTH, 0), num_runs, drain, 0)


def fp4_fits(kv_cache, scale_pages, row0, k, v, index_k) -> bool:
    """Whether `write_fp4_runs` takes these writes: a decode-sized batch of
    whole bf16 tiles, 128-wide bf16 heads, the K/V scale rows inside the page."""
    num_tokens, num_heads, width = k.shape
    return (
        0 < num_tokens <= _FP4_MAX_TOKENS
        and num_tokens % 16 == 0
        and kv_cache.shape[1] * msa_fp4.TOKENS_PER_WORD == _LANES  # 128-slot pages
        and width == index_k.shape[-1] == _LANES
        and all(x.dtype == jnp.bfloat16 for x in (k, v, index_k))
        and row0 + 2 * num_heads <= min(scale_pages.shape[1], _LANES)
    )


def write_fp4_runs(
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_pages: jax.Array,
    row0: int,
    k: jax.Array,
    v: jax.Array,
    index_k: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    interpret: bool = False,
) -> list[jax.Array]:
    """`write_runs` of `msa.write_fp4`'s targets (``Rows(kv_cache, K/V
    nibbles)``, ``Rows(index_cache, index nibbles, 4, index scales)``,
    ``SlotValues(scale_pages, K/V scales, row0)``) from the bf16 ``k`` / ``v``
    ``[T, G, D]`` and ``index_k [T, D]``, rotated and quantized in the kernel:
    the same cache bytes. For a batch that `fp4_fits`."""
    num_tokens, num_heads, width = k.shape
    num_pages = kv_cache.shape[0]
    if not fp4_fits(kv_cache, scale_pages, row0, k, v, index_k):
        raise ValueError(
            f"write_fp4_runs takes <= {_FP4_MAX_TOKENS} tokens (a multiple of 16) "
            f"of bf16 {_LANES}-wide heads, got k {k.shape} {k.dtype}"
        )
    if index_cache.shape[1] != kv_cache.shape[1] + 1:
        raise ValueError(
            f"write_fp4_runs needs an index page of the K/V page's word rows and "
            f"a scale row, got {index_cache.shape} for {kv_cache.shape}"
        )
    caches = [kv_cache, index_cache, scale_pages]
    inputs = [k.reshape(num_tokens, -1), v.reshape(num_tokens, -1), index_k]
    group_rows = _group_rows(num_tokens)
    lane_cols = 2 * _LANE_PAD + -(-num_tokens // _LANES) * _LANES
    scratch = [pltpu.VMEM(x.shape, x.dtype) for x in inputs]
    scratch += [pltpu.SMEM((_NUM_PARAMS * max_runs,), jnp.int32)]
    scratch += [pltpu.SemaphoreType.DMA((2,))]
    scratch += [
        pltpu.VMEM((2 * num_heads + 1, _LANES, _LANES), jnp.uint32),  # nibbles
        pltpu.VMEM((_LANES, lane_cols), jnp.uint32),
        pltpu.VMEM((2 * num_heads, group_rows, _LANES), jnp.uint32),
        pltpu.VMEM((1, group_rows, _LANES), jnp.uint32),
    ]
    scratch += [pltpu.VMEM((2 * _FP4_DEPTH,) + c.shape[1:], c.dtype) for c in caches]
    scratch += [pltpu.SemaphoreType.DMA((2 * _FP4_DEPTH,))] * 2
    vmem_bytes = sum(x.size * x.dtype.itemsize for x in inputs)
    vmem_bytes += (2 * num_heads + 1 + lane_cols // _LANES) * _LANES * _LANES * 4
    vmem_bytes += (2 * num_heads + 1) * group_rows * _LANES * 4
    vmem_bytes += sum(2 * _FP4_DEPTH * c[0].size * c.dtype.itemsize for c in caches)
    kernel = functools.partial(
        _fp4_kernel, row0=row0, max_runs=max_runs, num_tokens=num_tokens
    )
    # XLA's run tables: every layer's write of a step shares one computation
    # (the same pages). Scalar-prefetching the tables cost every call an SMEM
    # copy round trip (~0.5 us measured) before its first page copy, runs or
    # not; only the count is a scalar operand (`_fp4_kernel`).
    num_runs, *run_tables = token_runs(pages, slots, num_pages, max_runs)
    tables = _fp4_run_params(*run_tables, kv_cache.shape[1]).reshape(-1)
    lanes = -(-max_runs // _LANES) * _LANES
    run_pages = jnp.pad(run_tables[0], (0, lanes - max_runs))[None, :]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    first_cache = 3 + len(inputs)
    return tight_vmem.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[vmem_spec] + [any_spec] * (1 + len(inputs) + len(caches)),
            out_specs=[any_spec] * len(caches),
            scratch_shapes=scratch,
        ),
        out_shape=[jax.ShapeDtypeStruct(c.shape, c.dtype) for c in caches],
        input_output_aliases={first_cache + i: i for i in range(len(caches))},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=max(32 << 20, vmem_bytes + (16 << 20)),
            disable_bounds_checks=True,  # in bounds: see `_fp4_kernel`
            # Every copy started is waited for: no exit check of the semaphores.
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
        name="minimax_m3_msa_write_runs",
    )(num_runs[None], run_pages, tables, *inputs, *caches)


@dataclasses.dataclass(frozen=True)
class _RunSource:
    """`_kernel`'s `source` for `write_fp4_window_runs`: each run copies its
    window of the bf16 keys (head-major ``k`` / ``v`` ``[G, T, C]``, head
    ``g``'s rows at lanes ``[col, col + D)``, or with `token_major` rows
    ``[T, G * C]``, head ``g`` at lanes ``[g * C + col, g * C + col + D)``,
    and ``index_k [T, D]``) and rotates and quantizes it into the staging at
    its merge."""

    k_hbm: Any
    v_hbm: Any
    ik_hbm: Any
    k_buf: Any  # [_DEPTH, G, window, D]
    v_buf: Any
    ik_buf: Any  # [_DEPTH, window, D]
    k_col: int
    v_col: int
    row0: int
    page_size: int
    token_major: bool = False

    def copies(self, start, slot, sem):
        _, heads, window, width = self.k_buf.shape
        rows = pl.ds(start, window)

        def head(src, g, col):
            if self.token_major:
                return src.at[rows, pl.ds(g * (src.shape[1] // heads) + col, width)]
            return src.at[g, rows, pl.ds(col, width)]

        copies = [
            pltpu.make_async_copy(head(src, g, col), dst.at[slot, g], sem)
            for g in range(heads)
            for src, col, dst in (
                (self.k_hbm, self.k_col, self.k_buf),
                (self.v_hbm, self.v_col, self.v_buf),
            )
        ]
        copies.append(
            pltpu.make_async_copy(self.ik_hbm.at[rows], self.ik_buf.at[slot], sem)
        )
        return copies

    def fill(self, slot, staging, lane_rows, start):
        del start  # the window's rows are staged from row `page_size` on
        heads = [
            lambda g=g, buf=buf: buf[slot, g]
            for g in range(self.k_buf.shape[1])
            for buf in (self.k_buf, self.v_buf)
        ]
        index_keys = lambda: self.ik_buf[slot]  # noqa: E731
        _stage_fp4(staging, lane_rows, self.page_size, heads, index_keys, self.row0)


def _fp4_window_kernel(
    num_runs_ref,
    run_page_ref,
    run_lo_ref,
    run_hi_ref,
    run_tok0_ref,
    k_hbm,
    v_hbm,
    ik_hbm,
    *refs,
    k_col: int,
    v_col: int,
    row0: int,
    token_major: bool = False,
    **kw,
):
    """`_kernel` over `write_fp4`'s three caches with a `_RunSource`: refs
    are the caches (aliased inputs, then outputs), the source's three window
    buffers, then `_kernel`'s scratch."""
    caches, (k_buf, v_buf, ik_buf), rest = refs[:6], refs[6:9], refs[9:]
    source = _RunSource(
        k_hbm,
        v_hbm,
        ik_hbm,
        k_buf,
        v_buf,
        ik_buf,
        k_col,
        v_col,
        row0,
        kw["page_size"],
        token_major,
    )
    _kernel(
        num_runs_ref,
        run_page_ref,
        run_lo_ref,
        run_hi_ref,
        run_tok0_ref,
        *caches,
        *rest,
        source=source,
        **kw,
    )


def fp4_window_fits(
    kv_cache,
    scale_pages,
    row0,
    k,
    v,
    index_k,
    k_col: int = 0,
    v_col: int = 0,
    *,
    head_dim: int,
    token_major: bool = False,
) -> bool:
    """Whether `write_fp4_window_runs` takes these writes: head-major bf16
    ``k`` / ``v`` ``[G, T, C]`` (or ``[T, G, C]`` with `token_major`) with
    `head_dim` (128) wide heads at lanes `k_col` / `v_col` (128-aligned), more
    tokens than `write_fp4_runs` stages (its decode-sized batches keep that
    kernel), whole row windows, 128-slot pages and the K/V scale rows inside
    the page."""
    num_heads, num_tokens, _ = k.shape
    if token_major:
        num_tokens, num_heads = num_heads, num_tokens
    page_size = kv_cache.shape[1] * 32 // 4
    return (
        num_tokens > _FP4_MAX_TOKENS
        and num_tokens % _ROW_ALIGN == 0
        and num_tokens >= _window(page_size)
        and page_size == _LANES
        and head_dim == _LANES
        and v.shape[:2] == k.shape[:2]
        and all(
            col % _LANES == 0 and col + _LANES <= x.shape[2]
            for x, col in ((k, k_col), (v, v_col))
        )
        and index_k.shape == (num_tokens, _LANES)
        and all(x.dtype == jnp.bfloat16 for x in (k, v, index_k))
        and row0 + 2 * num_heads <= min(scale_pages.shape[1], _LANES)
    )


# The group KV all-gather's 4-bit form (`pack_kv4_rows`, read by
# `write_fp4_packed_runs`): a rank's replica part of ``P`` tokens as
# ``[P + P * 68 / 128, 128]`` bf16 rows: its index queries (rows ``[0, P)``),
# then per group of `_PACK_GROUP` tokens a nibble record of K's then V's
# rotated int4 values (`_PACK_WORDS` 32-bit word rows each, token ``16 j + r``
# of the group in bits ``4j..4j+3`` of word row ``r``), then the f32 K / V
# scales, word rows ``2c`` / ``2c + 1`` of a block per `_PACK_SCALE_GROUPS`
# groups (lane = token of group ``c``). Word rows cross as bf16 row pairs
# (`pltpu.bitcast`). 392 of the 768 bytes per token of ``[k | v | index_q]``
# bf16; the same values `_stage_fp4` quantizes.
_PACK_GROUP = 128
_PACK_WORDS = _PACK_GROUP // msa_fp4.TOKENS_PER_WORD
_PACK_RECORD_ROWS = 2 * 2 * _PACK_WORDS  # K and V words as bf16 row pairs
_PACK_SCALE_GROUPS = 4  # 8 word rows: one 16-row bf16 tile per block
_PACK_BLOCK = _PACK_GROUP * _PACK_SCALE_GROUPS  # tokens per pack grid step


def kv4_packed_rows(part: int) -> int:
    """Rows of `pack_kv4_rows`'s output for a part of `part` tokens."""
    groups = part // _PACK_GROUP
    return part + groups * _PACK_RECORD_ROWS + groups // _PACK_SCALE_GROUPS * 16


def kv4_pack_ok(num_tokens: int, replicas: int, head_dim: int) -> bool:
    """Whether a step's group KV all-gather of `num_tokens` tokens split over
    `replicas` can cross in `pack_kv4_rows`'s form: whole pack blocks per
    replica part and the 128-wide heads and 128-slot pages
    `write_fp4_packed_runs` writes (`fp4_window_fits`)."""
    return (
        head_dim == _LANES
        and num_tokens > _FP4_MAX_TOKENS
        and num_tokens % (replicas * _PACK_BLOCK) == 0
    )


def kv4_packed_part(rows: int) -> int:
    """The part (tokens) of `pack_kv4_rows`'s output of `rows` rows."""
    part = (
        rows
        * _PACK_GROUP
        // (_PACK_GROUP + _PACK_RECORD_ROWS + 16 // _PACK_SCALE_GROUPS)
    )
    if kv4_packed_rows(part) != rows:
        raise ValueError(f"{rows} rows are no pack_kv4_rows output")
    return part


def is_kv4_packed(kvq: jax.Array) -> bool:
    """Whether a group KV gather is `pack_kv4_rows`'s form (``[dcp, rows,
    128]``) rather than the bf16 head-major ``[G, T, 3 * D]``."""
    return kvq.shape[-1] % 3 != 0


def _words_as_bf16(words: jax.Array) -> jax.Array:
    """32-bit word rows ``[n, 128]`` -> bf16 rows ``[2n, 128]`` (in-kernel)."""
    return pltpu.bitcast(words, jnp.bfloat16)


def _pack_kernel(rank_ref, k_ref, v_ref, words_ref, scales_ref):
    """One `_PACK_BLOCK` of a replica part: ``k`` / ``v [B, 128]`` bf16 rows
    -> the block's nibble records and its scale block (`pack_kv4_rows`)."""
    del rank_ref  # read by the index maps
    h = _hadamard(_LANES)
    lane = jax.lax.broadcasted_iota(jnp.int32, (_PACK_GROUP, _LANES), 1)
    # [token in group, 2 c + item]: the block's scales, transposed once to
    # lane = token (scale-block row 2 c + item).
    by_token = jnp.zeros((_PACK_GROUP, _LANES), jnp.uint32)
    for item, x_ref in enumerate((k_ref, v_ref)):
        nib, scale = _quantize(
            jnp.dot(x_ref[...], h, preferred_element_type=jnp.float32)
        )
        bits = pltpu.bitcast(scale, jnp.uint32)  # [B, 1]
        for c in range(_PACK_SCALE_GROUPS):
            group = nib[c * _PACK_GROUP : (c + 1) * _PACK_GROUP]
            words = group[:_PACK_WORDS]
            for j in range(1, msa_fp4.TOKENS_PER_WORD):
                part = group[j * _PACK_WORDS : (j + 1) * _PACK_WORDS]
                words = words | (part << jnp.uint32(4 * j))
            rows = pl.ds(
                c * _PACK_RECORD_ROWS + item * 2 * _PACK_WORDS, 2 * _PACK_WORDS
            )
            words_ref[rows, :] = _words_as_bf16(words)
            col = bits[c * _PACK_GROUP : (c + 1) * _PACK_GROUP]
            by_token = jnp.where(lane == 2 * c + item, col, by_token)
    scales_ref[...] = _words_as_bf16(by_token.T[:8])


def pack_kv4_rows(
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    rank: jax.Array,
    replicas: int,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Replica ``rank % replicas``'s part of a step's ``k`` / ``v`` /
    ``index_q`` rows (``[T, 128]`` bf16 each) in the 4-bit all-gather form
    (see `_PACK_GROUP`): K / V rotated and quantized as `_stage_fp4` does (the
    same in-kernel code, so the same cache bytes), the index queries as they
    are (the output's concatenate reads them in place: the kernel takes
    only K / V, and no concatenate of the three goes before it). For steps
    that `kv4_pack_ok`."""
    num_tokens = k.shape[0]
    part = num_tokens // replicas
    if not (
        k.shape == v.shape == index_q.shape == (num_tokens, _LANES)
        and kv4_pack_ok(num_tokens, replicas, _LANES)
    ):
        raise ValueError(
            f"pack_kv4_rows: k {k.shape}, v {v.shape}, index_q {index_q.shape} "
            f"over {replicas} replicas"
        )
    steps = part // _PACK_BLOCK
    words_rows = _PACK_SCALE_GROUPS * _PACK_RECORD_ROWS
    replica = jnp.asarray(rank, jnp.int32).reshape(1) % replicas
    rows_spec = pl.BlockSpec((_PACK_BLOCK, _LANES), lambda i, r: (r[0] * steps + i, 0))
    words, scales = pl.pallas_call(
        _pack_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(steps,),
            in_specs=[rows_spec, rows_spec],
            out_specs=[
                pl.BlockSpec((words_rows, _LANES), lambda i, r: (i, 0)),
                pl.BlockSpec((16, _LANES), lambda i, r: (i, 0)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((steps * words_rows, _LANES), jnp.bfloat16),
            jax.ShapeDtypeStruct((steps * 16, _LANES), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_kv4_pack",
    )(replica, k, v)
    iq = jax.lax.dynamic_slice_in_dim(index_q, replica[0] * part, part)
    return jnp.concatenate([iq, words, scales])


@dataclasses.dataclass(frozen=True)
class _PackedRunSource:
    """`_kernel`'s `source` for `write_fp4_packed_runs`: each run copies the
    nibble records and scale blocks of the two `_PACK_GROUP`-token groups of
    every head that hold its window (the window, 32-aligned and
    ``page_size + 32`` rows long, lies in them; a group never straddles a
    replica part) and the window of the index keys, and unpacks them into
    the staging at its merge (index keys rotated and quantized there as
    `_stage_fp4` does)."""

    kv_hbm: Any  # [G, replicas, kv4_packed_rows(part), 128] bf16
    ik_hbm: Any
    words_buf: Any  # [_DEPTH, 2, G, _PACK_RECORD_ROWS, 128] bf16
    scales_buf: Any  # [_DEPTH, 2, G, 16, 128] bf16
    ik_buf: Any  # [_DEPTH, window, D]
    part: int
    replicas: int
    row0: int
    page_size: int

    def _group(self, start, i):
        """Replica part and group in it of group ``i`` (0 / 1) of a window."""
        groups = self.part // _PACK_GROUP
        g = start // _PACK_GROUP + i
        m = sum((g >= r * groups).astype(jnp.int32) for r in range(1, self.replicas))
        return m, g - m * groups

    def copies(self, start, slot, sem):
        groups = self.part // _PACK_GROUP
        scales0 = self.part + groups * _PACK_RECORD_ROWS
        copies = []
        for i in range(2):
            # Every head's rows of the group in one copy (a run's copies,
            # not their bytes, bound the kernel: its scalar issue slots).
            m, g = self._group(start, i)
            words = pl.multiple_of(self.part + g * _PACK_RECORD_ROWS, 16)
            scales = pl.multiple_of(scales0 + g // _PACK_SCALE_GROUPS * 16, 16)
            copies.append(
                pltpu.make_async_copy(
                    self.kv_hbm.at[:, m, pl.ds(words, _PACK_RECORD_ROWS)],
                    self.words_buf.at[slot, i],
                    sem,
                )
            )
            copies.append(
                pltpu.make_async_copy(
                    self.kv_hbm.at[:, m, pl.ds(scales, 16)],
                    self.scales_buf.at[slot, i],
                    sem,
                )
            )
        rows = pl.ds(start, self.ik_buf.shape[1])
        copies.append(
            pltpu.make_async_copy(self.ik_hbm.at[rows], self.ik_buf.at[slot], sem)
        )
        return copies

    def fill(self, slot, staging, lane_rows, start):
        heads = self.words_buf.shape[2]
        window = self.ik_buf.shape[1]
        # Staging row of the window's first group's token 0 (the window
        # starts at row `page_size`).
        base = pl.multiple_of(self.page_size - start % _PACK_GROUP, _ROW_ALIGN)
        row = jax.lax.broadcasted_iota(jnp.int32, (_LANES, _LANES), 0)
        word_row = jax.lax.broadcasted_iota(jnp.int32, (8, _LANES), 0)
        for i in range(2):
            group_row = base + i * _PACK_GROUP
            block_row = 2 * ((start // _PACK_GROUP + i) % _PACK_SCALE_GROUPS)
            # [value, token]: the group's K / V scales (>= 0, so a max over
            # zeros picks a row exactly), transposed into the lane rows.
            by_value = jnp.zeros((_LANES, _LANES), jnp.float32)
            for h in range(heads):
                words = pltpu.bitcast(self.words_buf[slot, i, h], jnp.uint32)
                scales = pltpu.bitcast(self.scales_buf[slot, i, h], jnp.float32)
                for item in range(2):
                    item_words = words[item * _PACK_WORDS : (item + 1) * _PACK_WORDS]
                    for j in range(msa_fp4.TOKENS_PER_WORD):
                        rows = pl.ds(group_row + j * _PACK_WORDS, _PACK_WORDS)
                        staging[0][2 * h + item, rows] = (
                            item_words >> jnp.uint32(4 * j)
                        ) & jnp.uint32(0xF)
                    picked = jnp.where(word_row == block_row + item, scales, 0.0)
                    values = jnp.max(picked, axis=0, keepdims=True)
                    by_value = jnp.where(
                        row == self.row0 + 2 * h + item, values, by_value
                    )
            lane_rows[pl.ds(group_row, _PACK_GROUP), :] = pltpu.bitcast(
                by_value.T, jnp.uint32
            )
        ik = self.ik_buf[slot]
        nib, scale = _quantize(
            jnp.dot(ik, _hadamard(ik.shape[1]), preferred_element_type=jnp.float32)
        )
        rows = pl.ds(self.page_size, window)
        staging[1][0, rows] = nib
        lane = jax.lax.broadcasted_iota(jnp.int32, (window, _LANES), 1)
        lane_rows[rows, :] = jnp.where(
            lane == _LANES - 1, pltpu.bitcast(scale, jnp.uint32), lane_rows[rows, :]
        )


# Tokens per `_QueryFold` step (at most; a divisor of the replica part):
# 1 MiB of index-query rows at 4 heads, three steps' copies in flight.
_FOLD_BLOCK = 1024
_FOLD_DEPTH = 3


@dataclasses.dataclass(frozen=True)
class _QueryFold:
    """`write_fp4_packed_runs`'s `fold_queries`: the index-query rows of the
    gather's replica parts rotated into token-major rows ``[T * G, 128]``
    (`msa_fp4.rotate_packed_head_major_queries`' bits), `block` tokens a step
    (`_kernel`'s `fold`), each step's rows copied in from the gather in HBM
    and out to `o_hbm` while the runs compute. In VMEM, XLA would copy the
    whole gather in ahead of the kernel."""

    x_hbm: Any  # [G, replicas, kv4_packed_rows(part), 128] bf16
    o_hbm: Any  # [T * G, 128] bf16
    x_buf: Any  # [depth, G, block, 128]
    o_buf: Any  # [depth, block * G, 128]
    h_buf: Any  # [128, 128] bf16: `msa_fp4.hadamard`
    in_sem: Any
    out_sem: Any
    block: int
    blocks: int  # steps per replica part
    steps: int
    interpret: bool

    def _copy_in(self, i, slot):
        row = pl.multiple_of(i % self.blocks * self.block, self.block)
        return pltpu.make_async_copy(
            self.x_hbm.at[:, i // self.blocks, pl.ds(row, self.block)],
            self.x_buf.at[slot],
            self.in_sem.at[slot],
        )

    def _copy_out(self, i, slot):
        rows = self.o_buf.shape[1]
        return pltpu.make_async_copy(
            self.o_buf.at[slot],
            self.o_hbm.at[pl.ds(pl.multiple_of(i * rows, rows), rows)],
            self.out_sem.at[slot],
        )

    def start(self):
        for i in range(min(self.x_buf.shape[0], self.steps)):
            self._copy_in(i, i).start()
        self.h_buf[...] = _hadamard(self.h_buf.shape[0])

    def step(self, i):
        depth = self.x_buf.shape[0]
        slot = i % depth
        self._copy_in(i, slot).wait()

        @pl.when(i >= depth)
        def _():  # the out buffer's previous step
            self._copy_out(i - depth, slot).wait()

        msa_fp4.store_rotated_head_pairs(
            self.x_buf.at[slot], self.h_buf[...], self.o_buf.at[slot], self.interpret
        )
        self._copy_out(i, slot).start()

        @pl.when(i + depth < self.steps)
        def _():
            self._copy_in(i + depth, slot).start()

    def finish(self):
        depth = self.x_buf.shape[0]
        for i in range(max(self.steps - depth, 0), self.steps):
            self._copy_out(i, i % depth).wait()


def _fold_block(part: int) -> int:
    return math.gcd(part, _FOLD_BLOCK)


def fold_queries_ok(num_tokens: int, replicas: int, heads: int) -> bool:
    """Whether `write_fp4_packed_runs` can fold a step's index queries
    (`fold_queries`): head pairs, and parts of whole `_PACK_BLOCK`s (every
    `kv4_pack_ok` step), whose `_fold_block` steps are whole bf16 row tiles.
    Dynamo traces it on symbolic token counts: plain arithmetic only."""
    return heads % 2 == 0 and num_tokens % (replicas * _PACK_BLOCK) == 0


def _fp4_packed_kernel(
    num_runs_ref,
    run_page_ref,
    run_lo_ref,
    run_hi_ref,
    run_tok0_ref,
    kv_hbm,
    ik_hbm,
    *refs,
    part: int,
    replicas: int,
    row0: int,
    fold_block: int = 0,
    interpret: bool = False,
    **kw,
):
    """`_kernel` over `write_fp4`'s three caches with a `_PackedRunSource`:
    refs are the caches (aliased inputs, then outputs), the source's three
    buffers, then `_kernel`'s scratch. With a `fold_block`, the folded
    queries follow the cache outputs and the `_QueryFold` buffers the
    source's."""
    caches, refs = refs[:6], refs[6:]
    if fold_block:
        o_hbm, refs = refs[0], refs[1:]
    bufs, rest = refs[:3], refs[3:]
    fold = None
    if fold_block:
        fold_bufs, rest = rest[:5], rest[5:]
        fold = _QueryFold(
            kv_hbm,
            o_hbm,
            *fold_bufs,
            block=fold_block,
            blocks=part // fold_block,
            steps=part * replicas // fold_block,
            interpret=interpret,
        )
    source = _PackedRunSource(
        kv_hbm, ik_hbm, *bufs, part, replicas, row0, kw["page_size"]
    )
    _kernel(
        num_runs_ref,
        run_page_ref,
        run_lo_ref,
        run_hi_ref,
        run_tok0_ref,
        *caches,
        *rest,
        source=source,
        fold=fold,
        **kw,
    )


def write_fp4_packed_runs(
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_pages: jax.Array,
    row0: int,
    kv_packed: jax.Array,
    index_k: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    fold_queries: bool = False,
    interpret: bool = False,
) -> list[jax.Array]:
    """`write_fp4_window_runs` from the group KV all-gather in its 4-bit form
    (``kv_packed [dcp, kv4_packed_rows(T / replicas), 128]``, rank ``h *
    replicas + j``'s block = `pack_kv4_rows` of part ``j`` of KV head
    ``h``): each run unpacks its window's nibbles and scales into the
    staging instead of rotating and quantizing bf16 keys; the same cache
    bytes. The heads ``G`` come from the KV cache's row width.

    `fold_queries` (a step that `fold_queries_ok`): the same call also
    returns the gather's index queries rotated into token-major rows ``[T *
    G, 128]`` (`msa_fp4.rotate_packed_head_major_queries`' bits) after the
    caches, folded while the runs' copies are in flight (`_QueryFold`)."""
    num_tokens = index_k.shape[0]
    num_pages, rows_per_page = kv_cache.shape[:2]
    page_size = rows_per_page * 32 // 4
    num_heads = kv_cache.shape[-1] // (2 * _LANES)
    dcp = kv_packed.shape[0]
    replicas = dcp // num_heads
    part = num_tokens // replicas
    window = _window(page_size)
    if not (
        num_heads * replicas == dcp
        and kv4_pack_ok(num_tokens, replicas, _LANES)
        and kv_packed.shape[1:] == (kv4_packed_rows(part), _LANES)
        and kv_packed.dtype == jnp.bfloat16
        and page_size == _PACK_GROUP
        and index_k.shape == (num_tokens, _LANES)
        and index_k.dtype == jnp.bfloat16
        and row0 + 2 * num_heads <= min(scale_pages.shape[1], _LANES)
        and (not fold_queries or fold_queries_ok(num_tokens, replicas, num_heads))
    ):
        raise ValueError(
            f"write_fp4_packed_runs: kv {kv_packed.shape} {kv_packed.dtype}, index "
            f"keys {index_k.shape}, {num_heads} heads of {page_size}-slot pages"
        )
    width = index_k.shape[1]
    specs = (
        _RowsSpec(4, 2 * num_heads, rows_per_page, None),
        _RowsSpec(4, 1, msa_fp4.data_rows(index_cache.shape[1]), _LANES - 1),
        _ValuesSpec(2 * num_heads, row0),
    )
    caches = [kv_cache, index_cache, scale_pages]
    buffer_rows = 2 * page_size + window + 8
    pages_scratch = [pltpu.VMEM((_DEPTH,) + c.shape[1:], c.dtype) for c in caches]
    source_bufs = [
        pltpu.VMEM((_DEPTH, 2, num_heads, _PACK_RECORD_ROWS, _LANES), jnp.bfloat16),
        pltpu.VMEM((_DEPTH, 2, num_heads, 16, _LANES), jnp.bfloat16),
        pltpu.VMEM((_DEPTH, window, width), index_k.dtype),
    ]
    fold_block = _fold_block(part) if fold_queries else 0
    fold_rows = fold_block * num_heads
    if fold_queries:  # `_QueryFold`'s, after the source's
        source_bufs += [
            pltpu.VMEM((_FOLD_DEPTH, num_heads, fold_block, _LANES), jnp.bfloat16),
            pltpu.VMEM((_FOLD_DEPTH, fold_rows, _LANES), jnp.bfloat16),
            pltpu.VMEM((_LANES, _LANES), jnp.bfloat16),
        ] + [pltpu.SemaphoreType.DMA((_FOLD_DEPTH,))] * 2
    scratch = source_bufs + [
        pltpu.VMEM((2 * num_heads, buffer_rows, _LANES), jnp.uint32),
        pltpu.VMEM((1, buffer_rows, _LANES), jnp.uint32),
        pltpu.VMEM((_DEPTH, buffer_rows, _LANES), jnp.uint32),
    ]
    scratch += pages_scratch + pages_scratch
    scratch += [pltpu.SemaphoreType.DMA((_DEPTH,))] * 2
    vmem_bytes = _DEPTH * num_heads * 2 * (_PACK_RECORD_ROWS + 16) * _LANES * 2
    vmem_bytes += _DEPTH * window * width * 2
    vmem_bytes += (2 * _FOLD_DEPTH * fold_rows + _LANES) * _LANES * 2 * fold_queries
    vmem_bytes += (2 * num_heads + 1 + _DEPTH) * buffer_rows * _LANES * 4
    vmem_bytes += 2 * sum(_DEPTH * c[0].size * c.dtype.itemsize for c in caches)
    kernel = functools.partial(
        _fp4_packed_kernel,
        part=part,
        replicas=replicas,
        row0=row0,
        fold_block=fold_block,
        interpret=interpret,
        specs=specs,
        page_size=page_size,
        num_tokens=num_tokens,
        window=window,
        has_lanes=True,
    )
    num_runs, run_page, run_lo, run_hi, run_tok0 = token_runs(
        pages, slots, num_pages, max_runs
    )
    scalars = (num_runs[None], run_page, run_lo, run_hi, run_tok0)
    # Rank h * replicas + j's block at [h, j].
    kv_heads = kv_packed.reshape(num_heads, replicas, *kv_packed.shape[1:])
    if not interpret:
        # Runs read a few rows of it: in VMEM XLA copies the whole gather
        # in ahead of the kernel.
        kv_heads = pltpu.with_memory_space_constraint(kv_heads, pltpu.HBM)
    inputs = [kv_heads, index_k]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    first_cache = len(scalars) + len(inputs)
    out_shape = [jax.ShapeDtypeStruct(c.shape, c.dtype) for c in caches]
    if fold_queries:
        out_shape.append(
            jax.ShapeDtypeStruct((num_tokens * num_heads, _LANES), jnp.bfloat16)
        )
    return tight_vmem.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            grid=(1,),
            in_specs=[any_spec] * (len(inputs) + len(caches)),
            out_specs=[any_spec] * len(out_shape),
            scratch_shapes=scratch,
        ),
        out_shape=out_shape,
        input_output_aliases={first_cache + i: i for i in range(len(caches))},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=max(32 << 20, vmem_bytes + (16 << 20)),
            disable_bounds_checks=True,  # in bounds: see `_kernel`
        ),
        interpret=interpret,
        name="minimax_m3_msa_write_runs",
    )(*scalars, *inputs, *caches)


def write_fp4_window_runs(
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_pages: jax.Array,
    row0: int,
    k: jax.Array,
    v: jax.Array,
    index_k: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    k_col: int = 0,
    v_col: int = 0,
    token_major: bool = False,
    interpret: bool = False,
) -> list[jax.Array]:
    """`write_fp4_runs` for prefill-sized batches: each run rotates and
    quantizes only its own window of rows in the kernel, so a rank's write
    reads and quantizes only the tokens it stores, instead of XLA quantizing
    (and relaying out) every token of the group. ``k`` / ``v``: head-major
    ``[G, T, C]``, head ``g``'s rows at lanes ``[col, col + 128)`` (one
    ``[G, T, 3D]`` group gather can be both: `k_col` 0, `v_col` 128), or
    with `token_major` ``[T, G, C]`` (strided per-head DMA without pre-kernel
    transpose); ``index_k [T, 128]``. The same cache bytes as `msa.write_fp4`'s
    XLA quantization. For a batch that `fp4_window_fits`."""
    num_heads, num_tokens, _ = k.shape
    if token_major:
        num_tokens, num_heads = num_heads, num_tokens
    num_pages, rows_per_page = kv_cache.shape[:2]
    page_size = rows_per_page * 32 // 4
    if not fp4_window_fits(
        kv_cache,
        scale_pages,
        row0,
        k,
        v,
        index_k,
        k_col,
        v_col,
        head_dim=_LANES,
        token_major=token_major,
    ):
        raise ValueError(
            f"write_fp4_window_runs takes > {_FP4_MAX_TOKENS} tokens (a multiple of "
            f"{_ROW_ALIGN}) of bf16 {_LANES}-wide heads, got k {k.shape} {k.dtype}"
        )
    width = index_k.shape[1]
    window = _window(page_size)
    specs = (
        _RowsSpec(4, 2 * num_heads, rows_per_page, None),
        _RowsSpec(4, 1, msa_fp4.data_rows(index_cache.shape[1]), _LANES - 1),
        _ValuesSpec(2 * num_heads, row0),
    )
    caches = [kv_cache, index_cache, scale_pages]
    buffer_rows = 2 * page_size + window + 8
    pages_scratch = [pltpu.VMEM((_DEPTH,) + c.shape[1:], c.dtype) for c in caches]
    key_bufs = [
        pltpu.VMEM((_DEPTH, num_heads, window, width), k.dtype),
        pltpu.VMEM((_DEPTH, num_heads, window, width), v.dtype),
        pltpu.VMEM((_DEPTH, window, width), index_k.dtype),
    ]
    scratch = key_bufs + [
        pltpu.VMEM((2 * num_heads, buffer_rows, _LANES), jnp.uint32),
        pltpu.VMEM((1, buffer_rows, _LANES), jnp.uint32),
        pltpu.VMEM((_DEPTH, buffer_rows, _LANES), jnp.uint32),
    ]
    scratch += pages_scratch + pages_scratch
    scratch += [pltpu.SemaphoreType.DMA((_DEPTH,))] * 2
    vmem_bytes = _DEPTH * window * width * 2 * (2 * num_heads + 1)
    vmem_bytes += (2 * num_heads + 1 + _DEPTH) * buffer_rows * _LANES * 4
    vmem_bytes += 2 * sum(_DEPTH * c[0].size * c.dtype.itemsize for c in caches)
    kernel = functools.partial(
        _fp4_window_kernel,
        k_col=k_col,
        v_col=v_col,
        row0=row0,
        token_major=token_major,
        specs=specs,
        page_size=page_size,
        num_tokens=num_tokens,
        window=window,
        has_lanes=True,
    )
    num_runs, run_page, run_lo, run_hi, run_tok0 = token_runs(
        pages, slots, num_pages, max_runs
    )
    scalars = (num_runs[None], run_page, run_lo, run_hi, run_tok0)
    if token_major:
        k, v = (x.reshape(num_tokens, -1) for x in (k, v))
    inputs = [k, v, index_k]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    first_cache = len(scalars) + len(inputs)
    return tight_vmem.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            grid=(1,),
            in_specs=[any_spec] * (len(inputs) + len(caches)),
            out_specs=[any_spec] * len(caches),
            scratch_shapes=scratch,
        ),
        out_shape=[jax.ShapeDtypeStruct(c.shape, c.dtype) for c in caches],
        input_output_aliases={first_cache + i: i for i in range(len(caches))},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=max(32 << 20, vmem_bytes + (16 << 20)),
            disable_bounds_checks=True,  # in bounds: see `_kernel`
        ),
        interpret=interpret,
        name="minimax_m3_msa_write_runs",
    )(*scalars, *inputs, *caches)


def token_runs(pages: jax.Array, slots: jax.Array, num_pages: int, max_runs: int):
    """Token runs: maximal spans of consecutive tokens writing one page;
    ``(count, page, first slot, end slot, first token)`` (unset past `count`).

    Compares of every run against every token (``[max_runs, T]``, fused into
    reductions) and two small gathers: XLA's scatters of each token to its run
    cost ~27 us each per step at 8K tokens (twins j-a4c2ab21, j-0a66fa2e).
    """
    num_tokens = pages.shape[0]
    if num_tokens == 0:
        zeros = jnp.zeros((max_runs,), jnp.int32)
        return jnp.int32(0), zeros, zeros, zeros, zeros
    valid = (pages >= 0) & (pages < num_pages)
    prev_page = jnp.concatenate([jnp.full((1,), -1, pages.dtype), pages[:-1]])
    prev_slot = jnp.concatenate([jnp.full((1,), -2, slots.dtype), slots[:-1]])
    start = valid & ((pages != prev_page) | (slots != prev_slot + 1))
    # Starts up to each token: token t is in run starts[t] - 1 (if valid).
    starts = jnp.cumsum(start.astype(jnp.int32))
    num_runs = jnp.minimum(starts[-1], max_runs)
    run = jnp.arange(max_runs, dtype=jnp.int32)[:, None]
    # Run r starts after every token with at most r starts up to it.
    run_tok0 = jnp.sum(starts[None, :] <= run, axis=1, dtype=jnp.int32)
    count = jnp.sum(
        valid[None, :] & (starts[None, :] == run + 1), axis=1, dtype=jnp.int32
    )
    first = jnp.minimum(run_tok0, num_tokens - 1)
    run_lo = slots[first].astype(jnp.int32)
    return num_runs, pages[first].astype(jnp.int32), run_lo, run_lo + count, run_tok0


@functools.partial(jax.jit, static_argnames=("max_runs", "bits", "interpret"))
def write_rows(
    cache: jax.Array,
    rows: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    bits: int | None = None,
    scales: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """`write_runs` of one packed cache's `Rows`."""
    return write_runs(
        [Rows(cache, rows, bits, scales)],
        pages,
        slots,
        max_runs=max_runs,
        interpret=interpret,
    )[0]


@functools.partial(jax.jit, static_argnames=("max_runs", "interpret"))
def write_slot_scales(
    scale_cache: jax.Array,
    values: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    interpret: bool = False,
) -> jax.Array:
    """`write_runs` of one f32 scale cache's `SlotValues`."""
    return write_runs(
        [SlotValues(scale_cache, values)],
        pages,
        slots,
        max_runs=max_runs,
        interpret=interpret,
    )[0]


def max_write_runs(num_tokens: int, max_num_seqs: int, page_size: int) -> int:
    """Runs of a batch: a request's q tokens span at most
    ``(q - 1) // page_size + 2`` pages."""
    return max(1, min(num_tokens, num_tokens // page_size + 2 * max_num_seqs))
