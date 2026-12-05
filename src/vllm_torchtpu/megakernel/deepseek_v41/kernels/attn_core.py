# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse attention of one rank's query heads in the stock CSA2 numerics.

Per query row the keys are the sliding window ``[p - 127, p]`` of BF16 SWA
rows and (compressed layers) the row's selected compressed records: K = V =
the 512-d latent. The arithmetic is the stock CSA2 kernel's
(``kernels/deepseek_v41/csa2/csa2.py``) row by row, so the output is bit for
bit the stock output of these heads:

* the window is 256 keys from the 64-token page holding ``max(0, p0 - 127)``
  (``p0`` the first row of the request), its words masked to the request's
  visible range ``[left, p0 + rows)``; each row masks its own causal range;
* window logits ``(q . k) * (scale * log2 e)``; record logits ``(q . k) *
  (record_scale * (scale * log2 e))`` for the first ``count`` records;
* one softmax over [512 records | 256 window keys] in base 2 with the head's
  sink in the maximum and the denominator; record weights times their scale
  and window weights rounded to BF16; one K = 768 product over [records |
  window], the stock single MRB accumulation (two separate products summed in
  FP32 are not bit-identical), divided by the denominator (an SWA-only layer
  normalizes before its PV, as the stock kernel does);
* the output's last 128 lanes (64 NoPE + 64 RoPE) rotated back at ``p``.

Records are CSA2 words: byte ``g`` of word lane ``l`` is feature ``g * 128 +
l`` in E4M3, one FP32 scale per record in a separate array. ``source``
"pool" gathers a row's records from the cache pool: one 512-byte DMA per
record for its words and one for the 512-byte block of the scale array that
holds its scale (HBM DMAs move whole 512-byte pieces), priorities alternating
so two DMA threads issue; "gathered" reads the rows an earlier layer of the
same index group gathered (``keep``). The pools are read only; this step's
SWA rows come from VMEM (``kv_new``) and are merged into the window.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import layered
from .common import dot_f32

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
LANES = 128
HEAD_DIM = 512
TOPK = 512
WINDOW = 128  # sliding window of the model
SPAN = 256  # keys of the attended window (stock CSA2)
SWA_PAGE = 64  # tokens per SWA page
SWA_PAGE_ROWS = 2 * SWA_PAGE  # 128-word rows per SWA page (two tokens per word)
SWA_BLOCKS = SPAN // SWA_PAGE
SOURCES = ("pool", "gathered")
RESOLVE = ("physical", "logical")
LOG2_E = math.log2(math.e)
VMEM_LIMIT = 60 << 20


@dataclasses.dataclass(frozen=True)
class CoreSpec:
    """One attention core call: ``rows`` query rows in requests of ``group``
    consecutive rows (1 plain decode, 6 DSpark verify), ``heads`` query heads
    of this rank, compress ``ratio`` (0: SWA only).

    Rows run in bundles of ``bundle_rows``: ``interleave`` requests of one
    row each (plain decode) or one request's ``group`` rows, computed in one
    straight-line block so their latency chains overlap; each bundle's
    windows and records are fetched during the previous bundle.

    ``resolve`` "physical": the selections arrive as physical records;
    "logical": as logical ids, resolved through the request's compressed page
    table while issuing. Entries past a row's count must hold any valid id.

    ``new_records`` (pool source, logical ids): the records this step's rows
    emit are not in the pool yet (the commit writes them after the step).
    They arrive as ``new_words`` / ``new_scales`` (the compressor's words and
    scales, one row per step row: a row's record if it emits one), and a
    selected id that one of the request's rows emitted this step reads them
    instead of the pool. A row selects only ids below its own visible length,
    so it sees exactly the records of its causal prefix, as stock does after
    writing the step's records.
    """

    rows: int
    group: int = 1
    heads: int = 8
    ratio: int = 2
    main_page: int = 128  # records per compressed-cache page
    # Pages of the record pool per ``main_pages`` entry: a page table entry
    # ``k`` is pool page ``k * page_scale + page_base`` (``page_base`` an
    # optional scalar; vLLM's pool holds one page of each source per block).
    page_scale: int = 1
    swa_columns: int = SWA_BLOCKS  # SWA page-table columns per request
    main_columns: int = 64  # compressed page-table columns per request
    source: str = "pool"
    resolve: str = "physical"
    keep: bool = False  # pool: also write the gathered rows for later layers
    interleave: int = 2  # requests per bundle when group == 1
    # A request whose visible records fit ``scale_table`` 128-record blocks,
    # and at most ``table_blocks_per_row`` blocks per row of the request,
    # fetches its scale blocks once (shared by its rows) instead of one block
    # per selected record; 0 always fetches per record. Static, so a kernel
    # built for long contexts only can turn it off.
    scale_table: int = 128
    table_blocks_per_row: int = 64
    # Records issued per loop step (and per bank branch, per byte-counted
    # wait): a step's scalar loads and address math overlap only within it.
    issue_unroll: int = 32
    scale: float = HEAD_DIM**-0.5
    # Attention DP: requests are dealt to ``owners`` ranks round robin; this
    # call holds the requests ``rank, rank + owners, ...`` (its ``rows``
    # rows); ``global_rows`` is the step's row count (RoPE rows, kv_new).
    owners: int = 1
    global_rows: int | None = None
    new_records: bool = False

    def __post_init__(self):
        if self.rows % self.bundle_rows:
            raise ValueError("rows must be whole bundles of requests")
        if self.source not in SOURCES or self.resolve not in RESOLVE:
            raise ValueError(f"source in {SOURCES}, resolve in {RESOLVE}")
        if self.keep and self.source != "pool":
            raise ValueError("keep writes rows gathered from the pool")
        if self.heads % 8 or not 8 <= self.heads <= 128:
            raise ValueError("heads must be a multiple of 8 in [8, 128]")
        page = self.main_page
        if page < LANES or page & (page - 1):
            raise ValueError("main_page must be a power of two >= 128")
        if self.group > SPAN - WINDOW - SWA_PAGE:
            raise ValueError("a request's rows must fit the 256-key window")
        if TOPK % self.issue_unroll:
            raise ValueError("issue_unroll must divide 512")
        if self.scale_table % 8:
            raise ValueError("scale_table must be a multiple of 8 blocks")
        if self.new_records and (self.source != "pool" or self.resolve != "logical"):
            raise ValueError("new_records patches pool gathers of logical ids")

    @property
    def requests(self) -> int:
        return self.rows // self.group

    @property
    def new_per_request(self) -> int:
        """Records a request's rows can emit in one step (one per ``ratio``
        positions)."""
        return -(-self.group // max(self.ratio, 1))

    @property
    def all_rows(self) -> int:
        return self.rows if self.global_rows is None else self.global_rows

    @property
    def per_bundle(self) -> int:
        """Requests per bundle."""
        return self.interleave if self.group == 1 else 1

    @property
    def bundle_rows(self) -> int:
        return self.per_bundle * self.group

    @property
    def has_main(self) -> bool:
        return self.ratio > 0

    @property
    def uses_table(self) -> bool:
        return self.has_main and self.source == "pool" and self.scale_table > 0

    @property
    def window_row(self) -> int:
        """First row of the window in a row's key buffer."""
        return TOPK if self.has_main else 0

    def scratch(self) -> dict[str, Any]:
        per, rows = self.per_bundle, self.bundle_rows
        refs = {
            "swa_buf": pltpu.VMEM(
                (2, per, SWA_BLOCKS, SWA_PAGE_ROWS, LANES), jnp.int32
            ),
            "swa_sem": pltpu.SemaphoreType.DMA((2, per, SWA_BLOCKS)),
            # Per bundle row: its records (compressed layers), then its window.
            "kv": pltpu.VMEM((rows, self.window_row + SPAN, HEAD_DIM), BF16),
            "rope_cos": pltpu.VMEM((self.all_rows, LANES), F32),
            "rope_sin": pltpu.VMEM((self.all_rows, LANES), F32),
        }
        if self.has_main:
            pool = self.source == "pool"
            refs |= {
                "words": pltpu.VMEM((2, rows, TOPK, LANES), jnp.int32),
                "word_sem": pltpu.SemaphoreType.DMA((2, rows)),
                "scale_buf": pltpu.VMEM(
                    (2, rows, TOPK, LANES) if pool else (2, rows, 8, TOPK), F32
                ),
                "scale_sem": pltpu.SemaphoreType.DMA((2, rows)),
                # The record QK pushes FP8 weights as the stock kernel does
                # (BF16-widened weights are not bit-identical).
                "keys": pltpu.VMEM((rows, TOPK, HEAD_DIM), FP8),
            }
            if self.uses_table:
                refs |= {
                    "table": pltpu.VMEM((2, per, self.scale_table, LANES), F32),
                    "table_sem": pltpu.SemaphoreType.DMA((2, per)),
                }
            if self.keep:
                refs |= {
                    "picked": pltpu.VMEM((rows, 8, TOPK), F32),
                    "keep_sem": pltpu.SemaphoreType.DMA((rows, 2)),
                }
            if self.new_records:
                step = -(-self.all_rows // 8) * 8
                refs |= {
                    "new_w": pltpu.VMEM((step, LANES), jnp.int32),
                    "new_s": pltpu.VMEM((step, LANES), F32),
                    "new_sem": pltpu.SemaphoreType.DMA((2,)),
                }
        return refs

    def vmem_bytes(self) -> int:
        """Static scratch bytes; the caller's q, out ([rows, heads, 512] BF16,
        heads padded to 16 rows) and kv_new ([rows, 512] FP32) come on top."""
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch().items()
            if not name.endswith("_sem")
        )


def inverse_coefficients(rope_rows):
    """``[rows, 64]`` packed ``[cos | sin]`` rows -> ``(cos, sin)`` [rows, 128]
    for the inverse rotation of an output's last 128 lanes: the stock CSA2
    inverse table (identity on the 64 NoPE lanes, pairs ``l`` and ``l ^ 1``,
    sin positive on even lanes)."""
    rotary = rope_rows.shape[-1]
    half = rotary // 2
    lane = lax.broadcasted_iota(jnp.int32, (rope_rows.shape[0], LANES), 1)
    channel = lane - (LANES - rotary)
    is_rot = channel >= 0
    freq = jnp.maximum(channel, 0) >> 1
    cos = jnp.take_along_axis(rope_rows, freq, axis=1, mode="promise_in_bounds")
    sin = jnp.take_along_axis(rope_rows, half + freq, axis=1, mode="promise_in_bounds")
    sign = jnp.where((lane & 1) == 0, 1.0, -1.0)
    return jnp.where(is_rot, cos, 1.0), jnp.where(is_rot, sin * sign, 0.0)


def _unpack_words(words, keys, wide, count):
    """CSA2 words [512, 128] (ref) -> E4M3 [512, 512] in ``keys`` (the stock
    unpack) and the same values as BF16 in ``wide``; records at or past
    ``count`` become zero, as stock gathers zero them."""
    for row in range(0, TOPK, 64):
        block = words[pl.ds(row, 64), :]
        for subrow in range(0, 64, 32):
            sub = block[subrow : subrow + 32]
            index = lax.broadcasted_iota(jnp.int32, sub.shape, 0) + (row + subrow)
            sub = jnp.where(index < count, sub, 0)
            halves = (
                sub.astype(jnp.uint16),
                lax.shift_right_logical(sub, 16).astype(jnp.uint16),
            )
            for group in range(4):
                half = halves[group // 2]
                if group % 2:
                    pairs = pltpu.bitcast(half, jnp.uint32)
                    pairs = lax.shift_right_logical(pairs, jnp.uint32(8))
                    half = pltpu.bitcast(pairs, jnp.uint16)
                values = lax.bitcast_convert_type(half.astype(jnp.uint8), FP8)
                place = (pl.ds(row + subrow, 32), pl.ds(group * LANES, LANES))
                keys[place] = values
                wide[place] = values.astype(BF16)


def _dot_nt(a, b):
    return lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=F32)


class AttentionCore:
    """The attention of ``spec`` over its scratch ``refs``.

    Scalars (SMEM refs): ``positions`` [rows]; ``live`` [1] live requests
    (rows past ``live * group`` give zeros); ``swa_pages`` [requests *
    swa_columns], the physical pages (of the [pages, 128, 128] word view) of
    logical pages ``swa_first[b] .. swa_first[b] + swa_columns - 1`` (page
    ``c`` holds positions ``64 c .. 64 c + 63``) of each request, as the
    stock SWA metadata; ``swa_first`` [requests]; ``swa_min`` [requests], the
    first visible position; compressed layers:
    ``counts`` [rows] valid selections; pool source: ``records`` [rows * 512]
    the selections (physical records, or logical ids for ``resolve``
    "logical"), ``main_pages`` [requests * main_columns] the compressed page
    table (logical resolve or the scale table).
    HBM refs: ``swa`` [pages, 128, 128] int32; ``words`` [records, 128] int32
    and ``scales`` [records] FP32; ``kept_words`` [rows, 512, 128] int32 and
    ``kept_scales`` [rows, 1, 512] FP32 (written with ``keep``, read with
    source "gathered"); with ``new_records``: ``new_words`` [>= step rows, 128]
    int32 and ``new_scales`` [>= step rows, 128] FP32 (the scale in lane 0),
    row ``t`` holding the record step row ``t`` emits (the commit's handoff
    rows; staged once per call).
    """

    def __init__(self, spec: CoreSpec, refs: dict, scalars: dict, hbm: dict, rank=0):
        self.spec, self.refs, self.s, self.hbm = spec, refs, scalars, hbm
        self.rank = rank
        self._ring = False

    # -- the owner's requests and rows ----------------------------------------

    def _gb(self, b):
        """Global request of this call's request ``b`` (an owner's padding
        requests read the last request's scalars; their rows give zeros)."""
        spec = self.spec
        if spec.owners == 1:
            return b
        last = spec.all_rows // spec.group - 1
        return jnp.minimum(b * spec.owners + self.rank, last)

    def _gt(self, t):
        """Global row of this call's row ``t``."""
        spec = self.spec
        if spec.owners == 1:
            return t
        return self._gb(t // spec.group) * spec.group + t % spec.group

    def _live(self):
        """This call's live requests (of the step's ``live``)."""
        owners, live = self.spec.owners, self.s["live"][0]
        if owners == 1:
            return live
        return jnp.maximum(live - self.rank + owners - 1, 0) // owners

    # -- sliding window ------------------------------------------------------

    def _window_bounds(self, b):
        spec, s = self.spec, self.s
        g = self._gb(b)
        p0 = s["positions"][g * spec.group]
        left = jnp.maximum(p0 - (WINDOW - 1), 0)
        anchor = left // SWA_PAGE * SWA_PAGE
        left = jnp.maximum(left, s["swa_min"][g])
        return anchor, left, p0 + spec.group

    def _page_copies(self, b, bank, lane):
        """``(needed, copy)`` for the 4 pages of request ``b``'s window."""
        spec, s = self.spec, self.s
        anchor, left, right = self._window_bounds(b)
        out = []
        for block in range(SWA_BLOCKS):
            start = anchor + block * SWA_PAGE
            column = jnp.clip(
                start // SWA_PAGE - s["swa_first"][self._gb(b)], 0, spec.swa_columns - 1
            )
            page = s["swa_pages"][self._gb(b) * spec.swa_columns + column]
            copy = layered.copy(
                self.hbm["swa"],
                page,
                (),
                self.refs["swa_buf"].at[bank, lane, block],
                self.refs["swa_sem"].at[bank, lane, block],
            )
            out.append(((start < right) & (start + SWA_PAGE > left), copy))
        return out

    def _start_window(self, b, bank, lane) -> None:
        for needed, copy in self._page_copies(b, bank, lane):
            pl.when(needed)(copy.start)

    def _prepare_window(self, b, bank, lane, kv_new) -> None:
        """Wait for request ``b``'s pages, mask them to its visible range (the
        stock word mask), merge this step's rows and store the window in the
        key buffers of the request's bundle rows."""
        spec, refs = self.spec, self.refs
        for needed, copy in self._page_copies(b, bank, lane):
            pl.when(needed)(copy.wait)
        anchor, left, right = self._window_bounds(b)
        # The stock [4, 128, 128] -> [128, 512] word view, by strided loads:
        # word row 32p + i, lanes 128c.. = page block p, page row 4i + c.
        pages = refs["swa_buf"].at[bank, lane]
        words = jnp.concatenate(
            [
                jnp.concatenate(
                    [
                        pages[p, pl.ds(c, SWA_PAGE_ROWS // 4, stride=4), :]
                        for c in range(4)
                    ],
                    axis=1,
                )
                for p in range(SWA_BLOCKS)
            ],
            axis=0,
        )
        # Word row i holds keys anchor + 2i (low half) and anchor + 2i + 1.
        pair = lax.broadcasted_iota(jnp.int32, (SPAN // 2, 1), 0)
        positions = anchor + 2 * pair
        low = (positions >= left) & (positions < right)
        high = (positions + 1 >= left) & (positions + 1 < right)
        mask = jnp.where(low, 0xFFFF, 0) | jnp.where(high, ~0xFFFF, 0)
        words = words & mask
        for r in range(spec.group):
            t = b * spec.group + r
            key = self.s["positions"][self._gt(t)] - anchor
            bits = lax.bitcast_convert_type(
                kv_new[pl.ds(self._gt(t), 1), :].astype(BF16), jnp.uint16
            ).astype(jnp.int32)
            merged = jnp.where(
                (key & 1) == 1,
                (words & 0xFFFF) | (bits << 16),
                (words & ~0xFFFF) | bits,
            )
            words = jnp.where(pair == key >> 1, merged, words)
        window = pltpu.bitcast(words, BF16)
        for r in range(spec.group):
            refs["kv"][lane * spec.group + r, pl.ds(spec.window_row, SPAN), :] = window

    def _for_bundle_windows(self, k, fn) -> None:
        """``fn(b, lane)`` for the live requests of bundle ``k``."""
        spec = self.spec
        for lane in range(spec.per_bundle):
            b = k * spec.per_bundle + lane
            pl.when(b < self._live())(lambda b=b, lane=lane: fn(b, lane))

    # -- selected records ----------------------------------------------------

    def _page(self, index):
        """Record-pool page of page-table entry ``index``."""
        page = self.s["main_pages"][index]
        if self.spec.page_scale != 1:
            page = page * self.spec.page_scale
        if "page_base" in self.s:
            page = page + self.s["page_base"]
        return page

    def _table_blocks(self, b):
        """128-record blocks holding request ``b``'s visible records."""
        spec = self.spec
        last = self.s["positions"][self._gb(b) * spec.group + spec.group - 1]
        return ((last + 1) // spec.ratio + LANES - 1) // LANES

    def _paged(self, b):
        """Whether request ``b`` takes its scales from the per-request table."""
        spec = self.spec
        if not spec.uses_table:
            return False
        limit = min(
            spec.scale_table,
            spec.table_blocks_per_row * spec.group,
            spec.main_columns * (spec.main_page // LANES),  # the page table's width
        )
        return self._table_blocks(b) <= limit

    def _table_unit(self, bank, lane):
        return layered.rows(
            self.hbm["scales"],
            0,
            LANES,
            self.refs["table"].at[bank, lane, 0],
            self.refs["table_sem"].at[bank, lane],
        )

    def _start_table(self, b, bank, lane) -> None:
        """Issue request ``b``'s scale blocks (logical block order)."""
        spec, refs = self.spec, self.refs
        if not spec.uses_table:
            return
        per_page = spec.main_page // LANES
        shift = per_page.bit_length() - 1
        table = self._gb(b) * spec.main_columns

        @pl.when(self._paged(b))
        def _():
            @pl.loop(0, self._table_blocks(b))
            def _(block):
                page = self._page(table + (block >> shift))
                start = page * spec.main_page + (block & (per_page - 1)) * LANES
                layered.rows(
                    self.hbm["scales"],
                    pl.multiple_of(start, LANES),
                    LANES,
                    refs["table"].at[bank, lane, block],
                    refs["table_sem"].at[bank, lane],
                ).start(priority=1)

    def _wait_table(self, b, bank, lane) -> None:
        if not self.spec.uses_table:
            return

        @pl.when(self._paged(b))
        def _():
            unit = self._table_unit(bank, lane)
            pl.loop(0, self._table_blocks(b))(lambda _: unit.wait())

    def _start_records(self, t, bank, r) -> None:
        """Issue row ``t``'s record words (and, outside the scale table, the
        scale block of each record) into ``(bank, r)``."""
        spec, refs, hbm, s = self.spec, self.refs, self.hbm, self.s
        if spec.source == "gathered":
            for copy in self._kept_copies(t, bank, r):
                copy.start()
            return
        unroll = spec.issue_unroll
        groups = (s["counts"][t] + unroll - 1) // unroll
        shift = spec.main_page.bit_length() - 1
        table = self._gb(t // spec.group) * spec.main_columns
        words, scales = refs["words"].at[bank, r], refs["scale_buf"].at[bank, r]
        word_sem, scale_sem = (
            refs["word_sem"].at[bank, r],
            refs["scale_sem"].at[bank, r],
        )

        def resolved(j):
            record = self._selection(t, j)
            if spec.resolve == "logical":
                page = self._page(table + (record >> shift))
                record = (page << shift) | (record & (spec.main_page - 1))
            return record

        def start(pools, record, j, k, with_scales):
            layered.rows(pools[0], record, 1, words.at[pl.ds(j, 1)], word_sem).start(
                priority=k % 2
            )
            if with_scales:
                block = pl.multiple_of(record & ~(LANES - 1), LANES)
                layered.rows(pools[1], block, LANES, scales.at[j], scale_sem).start(
                    priority=1 - k % 2
                )

        def issue(with_scales):
            pools = (hbm["words"], hbm["scales"])

            @pl.loop(0, groups)
            def _(g):
                first = g * unroll
                records = [resolved(first + k) for k in range(unroll)]

                def one_bank(refs, rows):
                    for k, row in enumerate(rows):
                        start(refs, row, first + k, k, with_scales)

                def mixed():
                    @pl.loop(0, unroll // 2)
                    def _(pair):
                        for k in range(2):
                            j = first + 2 * pair + k
                            start(pools, resolved(j), j, k, with_scales)

                layered.by_bank(pools, records, one_bank, mixed)

        if not spec.uses_table:
            issue(True)
            return
        paged = self._paged(t // spec.group)
        pl.when(paged)(lambda: issue(False))
        pl.when(jnp.logical_not(paged))(lambda: issue(True))

    def _selection(self, t, j):
        """Row ``t``'s selection ``j``: ``records`` is flat [rows * 512] or
        [rows, 512] (read by row and column: the flat index of a 2-D SMEM
        ref costs scalar work per load)."""
        records = self.s["records"]
        if len(records.shape) == 2:
            return records[t, j]
        return records[t * TOPK + j]

    def _kept_copies(self, t, bank, r):
        refs, hbm = self.refs, self.hbm
        return (
            pltpu.make_async_copy(
                hbm["kept_words"].at[t],
                refs["words"].at[bank, r],
                refs["word_sem"].at[bank, r],
            ),
            pltpu.make_async_copy(
                hbm["kept_scales"].at[t],
                refs["scale_buf"].at[bank, r, pl.ds(0, 1)],
                refs["scale_sem"].at[bank, r],
            ),
        )

    def _wait_records(self, t, bank, r):
        spec, refs, hbm = self.spec, self.refs, self.hbm
        if spec.source == "gathered":
            for copy in self._kept_copies(t, bank, r):
                copy.wait()
            return
        unroll = spec.issue_unroll
        groups = (self.s["counts"][t] + unroll - 1) // unroll
        # Byte-counted: one wait per issued group of words and of scales.
        words, scales = (
            layered.rows(
                hbm["words"],
                0,
                unroll,
                refs["words"].at[bank, r, pl.ds(0, unroll)],
                refs[name].at[bank, r],
            )
            for name in ("word_sem", "scale_sem")
        )

        def both(_):
            words.wait()
            scales.wait()

        if not spec.uses_table:
            pl.loop(0, groups)(both)
            return
        paged = self._paged(t // spec.group)
        pl.when(paged)(lambda: pl.loop(0, groups)(lambda _: words.wait()))
        pl.when(jnp.logical_not(paged))(lambda: pl.loop(0, groups)(both))

    def _for_bundle_rows(self, k, fn) -> None:
        """``fn(t, r)`` for the live rows of bundle ``k``."""
        spec = self.spec
        rows_live = self._live() * spec.group
        for r in range(spec.bundle_rows):
            t = k * spec.bundle_rows + r
            pl.when(t < rows_live)(lambda t=t, r=r: fn(t, r))

    def _record_scales(self, t, bank, r, ids, count):
        """[1, 512] FP32 scales of the row's records (zero past ``count``);
        ``ids`` [1, 512] the row's logical selections."""
        spec, refs = self.spec, self.refs
        if spec.source == "gathered":
            return refs["scale_buf"][bank, r, pl.ds(0, 1), :]
        lanes = ids & (LANES - 1)
        index = lax.broadcasted_iota(jnp.int32, (1, TOPK), 1)

        def pick(columns):
            # Record j's scale is lane (id & 127) of column j of [128, 512].
            sub = lax.broadcasted_iota(jnp.int32, columns.shape, 0)
            picked = jnp.max(
                jnp.where(sub == lanes, columns, 0.0), axis=0, keepdims=True
            )
            return jnp.where(index < count, picked, 0.0)

        def per_record():
            return pick(refs["scale_buf"][bank, r].T)

        if not spec.uses_table:
            return per_record()

        def from_table():
            # Column j = table block (id >> 7): a one-hot product, exact on the
            # three BF16 parts of each FP32 scale (8 + 8 + 8 mantissa bits).
            # Blocks past the request's fetched ones hold whatever the VMEM
            # held (NaN would survive 0 x NaN in the product): zero them.
            table = refs["table"][bank, r // spec.group].T  # [128, blocks]
            block = lax.broadcasted_iota(jnp.int32, table.shape, 1)
            fetched = self._table_blocks(t // spec.group)
            keep = block < fetched
            if spec.new_records:
                # The records this step emits are not written yet: their pool
                # scales are stale (the patch supplies them).
                first, end = self._new_span(t // spec.group)
                record = block * LANES + lax.broadcasted_iota(jnp.int32, table.shape, 0)
                keep = keep & ((record < first) | (record >= end))
            table = jnp.where(keep, table, 0.0)
            hi = table.astype(BF16)
            rest = table - hi.astype(F32)
            mid = rest.astype(BF16)
            lo = (rest - mid.astype(F32)).astype(BF16)
            blocks = lax.broadcasted_iota(jnp.int32, (spec.scale_table, TOPK), 0)
            onehot = (blocks == (ids >> 7)).astype(BF16)
            parts = dot_f32(jnp.concatenate((hi, mid, lo), axis=0), onehot)
            return pick((parts[:LANES] + parts[LANES : 2 * LANES]) + parts[2 * LANES :])

        # Both picks: control flow inside the bundle's straight-line block
        # would serialize its rows.
        return jnp.where(self._paged(t // spec.group), from_table(), per_record())

    def _new_span(self, b):
        """[first, end) record ids request ``b``'s rows emit this step."""
        spec, s = self.spec, self.s
        first_row = self._gb(b) * spec.group
        first = s["positions"][first_row] // spec.ratio
        end = (s["positions"][first_row + spec.group - 1] + 1) // spec.ratio
        return first, end

    def _new_entries(self, t):
        """Row ``t``'s last ``new_per_request`` selections (selections ascend,
        and the ids its request emits this step are the request's largest):
        per entry (slot, emitted this step, the emitting step row)."""
        spec, s = self.spec, self.s
        group, ratio = spec.group, spec.ratio
        first_row = self._gb(t // group) * group
        p0 = s["positions"][first_row]
        count = s["counts"][t]
        entries = []
        for i in range(spec.new_per_request):
            k = jnp.maximum(count - 1 - i, 0)
            record = self._selection(t, k)
            new = (count - 1 - i >= 0) & (record >= p0 // ratio)
            # Emitted at position record * ratio + ratio - 1.
            offset = record * ratio + ratio - 1 - p0
            entries.append((k, new, first_row + jnp.clip(offset, 0, group - 1)))
        return entries

    def _patch_words(self, t, bank, r) -> None:
        """This step's records' words over the gathered (stale) rows, before
        the bundle's compute (a store inside it would order every row's
        loads behind it)."""
        refs = self.refs
        words = refs["words"].at[bank, r]
        for k, new, src in self._new_entries(t):
            row = words[pl.ds(k, 1), :]
            words[pl.ds(k, 1), :] = jnp.where(new, refs["new_w"][pl.ds(src, 1), :], row)

    def _patch_scales(self, t, scales):
        """This step's records' scales into the row's picked scales."""
        index = lax.broadcasted_iota(jnp.int32, (1, TOPK), 1)
        for k, new, src in self._new_entries(t):
            value = self.refs["new_s"][pl.ds(src, 1), pl.ds(0, 1)]
            scales = jnp.where(new & (index == k), value, scales)
        return scales

    def _new_copies(self):
        refs, hbm = self.refs, self.hbm
        rows = self.spec.all_rows
        return [
            pltpu.make_async_copy(
                hbm[name].at[pl.ds(0, rows)],
                refs[dst].at[pl.ds(0, rows)],
                refs["new_sem"].at[i],
            )
            for i, (name, dst) in enumerate(
                (("new_words", "new_w"), ("new_scales", "new_s"))
            )
        ]

    def _keep(self, t, bank, r):
        """Copies of row ``t``'s gathered words and picked scales to HBM."""
        refs, hbm = self.refs, self.hbm
        copies = (
            pltpu.make_async_copy(
                refs["words"].at[bank, r],
                hbm["kept_words"].at[t],
                refs["keep_sem"].at[r, 0],
            ),
            pltpu.make_async_copy(
                refs["picked"].at[r, pl.ds(0, 1)],
                hbm["kept_scales"].at[t],
                refs["keep_sem"].at[r, 1],
            ),
        )
        return copies

    # -- one row -------------------------------------------------------------

    def _scores(self, t, bank, r, q, lanes_vmem, bounds):
        """Stage 1 of row ``t`` (bundle row ``r``): unpack its records and the
        QK products. Returns the state the later stages need."""
        spec, refs = self.spec, self.refs
        anchor, left, right = bounds
        c = spec.scale * LOG2_E
        position = self.s["positions"][self._gt(t)]
        query = q[t]  # [heads, 512] BF16
        kv = refs["kv"].at[r]
        window = kv[pl.ds(spec.window_row, SPAN), :]
        keys = anchor + lax.broadcasted_iota(jnp.int32, (1, SPAN), 1)
        start = jnp.maximum(left, position - (WINDOW - 1))
        end = jnp.minimum(right, position + 1)
        valid = (keys >= start) & (keys < end)
        swa_logits = jnp.where(valid, _dot_nt(query, window) * c, -jnp.inf)
        if not spec.has_main:
            return {"swa": swa_logits}
        count = self.s["counts"][t]
        ids = lanes_vmem[pl.ds(t, 1), :] if spec.source == "pool" else None
        scales = self._record_scales(t, bank, r, ids, count)
        if spec.new_records:
            scales = self._patch_scales(t, scales)
        _unpack_words(refs["words"].at[bank, r], refs["keys"].at[r], kv, count)
        index = lax.broadcasted_iota(jnp.int32, (1, TOPK), 1)
        qk = _dot_nt(query, refs["keys"][r])
        main_logits = jnp.where(index < count, qk * (scales * c), -jnp.inf)
        return {"swa": swa_logits, "main": main_logits, "scales": scales}

    def _weights(self, state, sink):
        """Stage 2: the softmax weights (BF16) and the row's inverse."""
        sink = sink[...] * LOG2_E
        if not self.spec.has_main:
            logits = state["swa"]
        else:
            logits = jnp.concatenate((state["main"], state["swa"]), axis=1)
        maximum = jnp.maximum(sink, jnp.max(logits, axis=1, keepdims=True))
        exponentials = jnp.exp2(logits - maximum)
        denominator = jnp.exp2(sink - maximum) + jnp.sum(
            exponentials, axis=1, keepdims=True
        )
        if not self.spec.has_main:
            # SWA-only layers normalize before the PV, as the stock kernel.
            return (exponentials * (1.0 / denominator)).astype(BF16), None
        inverse = 1.0 / denominator
        main_p = (exponentials[:, :TOPK] * state["scales"]).astype(BF16)
        swa_p = exponentials[:, TOPK:].astype(BF16)
        return jnp.concatenate((main_p, swa_p), axis=1), inverse

    def _out_row(self, t):
        """Row of ``out`` holding row ``t``: ``t``, or its slot in a ring of
        two bundles (``out_ring``)."""
        if not self._ring:
            return t
        rows = self.spec.bundle_rows
        return lax.rem(t // rows, 2) * rows + t % rows

    def _finish(self, t, output, out, valid_row) -> None:
        """Stage 4: inverse RoPE of the last 128 lanes and the store."""
        refs = self.refs
        tail = output[:, HEAD_DIM - LANES :]
        partner = jnp.take_along_axis(
            tail,
            jnp.broadcast_to((jnp.arange(LANES) ^ 1)[None, :], tail.shape),
            axis=1,
            mode="promise_in_bounds",
        )
        cos = refs["rope_cos"][pl.ds(self._gt(t), 1), :]
        sin = refs["rope_sin"][pl.ds(self._gt(t), 1), :]
        rotated = tail * cos + partner * sin
        head = jnp.where(valid_row, output[:, : HEAD_DIM - LANES], 0.0)
        row = self._out_row(t)
        out[row, :, pl.ds(0, HEAD_DIM - LANES)] = head.astype(BF16)
        out[row, :, pl.ds(HEAD_DIM - LANES, LANES)] = jnp.where(
            valid_row, rotated, 0.0
        ).astype(BF16)

    def _bundle(self, k, bank, q, sink, out, lanes_vmem) -> None:
        """The rows of bundle ``k`` stage by stage, so each MXU's in-order
        stream holds every row's QK before any row's PV."""
        spec, refs = self.spec, self.refs
        rows_live = self._live() * spec.group
        rows = []
        for r in range(spec.bundle_rows):
            t = k * spec.bundle_rows + r
            b = jnp.minimum(t // spec.group, spec.requests - 1)
            rows.append((t, r, self._window_bounds(b)))
        states = [
            self._scores(t, bank, r, q, lanes_vmem, bounds) for t, r, bounds in rows
        ]
        weights = [self._weights(state, sink) for state in states]
        outputs = []
        for (t, r, _), (w, inverse) in zip(rows, weights):
            kv = refs["kv"].at[r]
            if spec.has_main:
                assert inverse is not None
                outputs.append(dot_f32(w, kv[...]) * inverse)
            else:
                outputs.append(dot_f32(w, kv[pl.ds(spec.window_row, SPAN), :]))
        for (t, r, _), output in zip(rows, outputs):
            self._finish(t, output, out, t < rows_live)
        if spec.keep:
            # Started together; waited before their slots are refilled.
            for (t, r, _), state in zip(rows, states):
                refs["picked"][r] = jnp.broadcast_to(state["scales"], (8, TOPK))

                @pl.when(t < rows_live)
                def _(t=t, r=r):
                    for copy in self._keep(t, bank, r):
                        copy.start()

    def _wait_kept(self, k, bank) -> None:
        """Wait for bundle ``k``'s keep copies (its slots in ``bank``)."""
        if not self.spec.keep:
            return

        def wait(t, r):
            for copy in self._keep(t, bank, r):
                copy.wait()

        self._for_bundle_rows(k, wait)

    # -- the call ------------------------------------------------------------

    def prefetch(self, records: bool) -> None:
        """Issue the first bundle's SWA pages and scale tables (and with
        ``records`` its records) ahead of the call, e.g. before the layer's
        input chain: the pools hold nothing this step writes. Then call with
        ``prefetched``."""
        spec = self.spec
        self._for_bundle_windows(0, lambda b, lane: self._start_window(b, 0, lane))
        self._for_bundle_windows(0, lambda b, lane: self._start_table(b, 0, lane))
        if spec.has_main and records:
            self._for_bundle_rows(0, lambda t, r: self._start_records(t, 0, r))

    def __call__(
        self,
        q,
        kv_new,
        rope_rows,
        sink,
        out,
        lanes_vmem=None,
        *,
        prefetched=None,
        after_bundle=None,
        out_ring=False,
    ) -> None:
        """``out`` [rows, heads, 512] BF16 = attention of ``q`` [rows, heads,
        512] BF16 (refs, VMEM). ``kv_new`` [all_rows, 512] FP32 holds this
        step's BF16 SWA rows; ``rope_rows`` [all_rows, 64] FP32 the layer's
        RoPE rows at the row positions; ``sink`` [heads, 1] FP32;
        ``lanes_vmem`` [rows, 512] int32 the logical selections (pool source:
        they place each scale in its block and its table row).
        ``prefetched``: None, or the ``records`` argument of the
        :meth:`prefetch` already issued. ``after_bundle(k)`` runs once bundle
        ``k``'s rows of ``out`` are final (every bundle, traced ``k``); with
        ``out_ring`` ``out`` holds two bundles of rows, bundle ``k`` in slot
        ``k % 2``, which ``after_bundle`` must consume."""
        spec, refs = self.spec, self.refs
        self._ring = out_ring
        if out_ring and after_bundle is None:
            raise ValueError("out_ring needs after_bundle")
        live = self._live()
        new_copies = self._new_copies() if spec.new_records else []
        for copy in new_copies:
            copy.start()
        n = spec.all_rows
        rows = rope_rows[pl.ds(0, n), :]
        if n % 8:  # Mosaic lane gathers want whole sublane tiles
            rows = jnp.concatenate((rows, jnp.zeros((-n % 8, rows.shape[1]), F32)))
        cos, sin = inverse_coefficients(rows)
        refs["rope_cos"][...] = cos[:n]
        refs["rope_sin"][...] = sin[:n]
        for copy in new_copies:
            copy.wait()
        bundles = (live + spec.per_bundle - 1) // spec.per_bundle
        if prefetched is None:
            self._for_bundle_windows(0, lambda b, lane: self._start_window(b, 0, lane))
            self._for_bundle_windows(0, lambda b, lane: self._start_table(b, 0, lane))
        if spec.has_main and not prefetched:
            self._for_bundle_rows(0, lambda t, r: self._start_records(t, 0, r))

        @pl.loop(0, bundles)
        def _(k):
            bank = lax.rem(k, 2)
            self._for_bundle_windows(
                k, lambda b, lane: self._prepare_window(b, bank, lane, kv_new)
            )
            self._for_bundle_windows(
                k + 1, lambda b, lane: self._start_window(b, 1 - bank, lane)
            )
            if spec.has_main:
                self._for_bundle_windows(
                    k, lambda b, lane: self._wait_table(b, bank, lane)
                )
                self._for_bundle_rows(k, lambda t, r: self._wait_records(t, bank, r))
                if spec.new_records:
                    self._for_bundle_rows(k, lambda t, r: self._patch_words(t, bank, r))
                pl.when(k > 0)(lambda: self._wait_kept(k - 1, 1 - bank))
                self._for_bundle_windows(
                    k + 1, lambda b, lane: self._start_table(b, 1 - bank, lane)
                )
                self._for_bundle_rows(
                    k + 1, lambda t, r: self._start_records(t, 1 - bank, r)
                )
            self._bundle(k, bank, q, sink, out, lanes_vmem)
            if after_bundle is not None:
                after_bundle(k)

        pl.when(bundles > 0)(
            lambda: self._wait_kept(bundles - 1, lax.rem(bundles - 1, 2))
        )

        if after_bundle is None:

            @pl.loop(bundles * spec.bundle_rows, spec.rows)
            def _(t):
                out[t] = jnp.zeros(out.shape[1:], out.dtype)

            return

        @pl.loop(bundles, spec.rows // spec.bundle_rows)
        def _(k):
            for r in range(spec.bundle_rows):
                row = self._out_row(k * spec.bundle_rows + r)
                out[row] = jnp.zeros(out.shape[1:], out.dtype)
            after_bundle(k)


# -- standalone wrapper -------------------------------------------------------


def core_call(spec: CoreSpec, *, interpret=None):
    """Standalone wrapper for tests and timing.

    Returns ``(f, scalar_names, vmem_names, hbm_names)``; ``f(iterations,
    *scalars, *vmem, *hbm)`` runs the core ``iterations`` times on the same
    inputs and returns ``out`` [rows, heads, 512] BF16, plus ``kept_words``
    and ``kept_scales`` with ``keep``.
    """
    scratch = spec.scratch()
    names = list(scratch)
    scalar_names = [
        "iterations",
        "positions",
        "live",
        "swa_pages",
        "swa_first",
        "swa_min",
    ]
    hbm_names = ["swa"]
    if spec.has_main:
        scalar_names += ["counts"]
        if spec.source == "pool":
            scalar_names += ["records"]
            if spec.resolve == "logical" or spec.uses_table:
                scalar_names += ["main_pages"]
            hbm_names += ["words", "scales"]
            if spec.new_records:
                hbm_names += ["new_words", "new_scales"]
        else:
            hbm_names += ["kept_words", "kept_scales"]
    vmem_names = ["q", "kv_new", "rope_rows", "lanes", "sink"]

    def kernel(*args):
        n_s, n_v, n_h = len(scalar_names), len(vmem_names), len(hbm_names)
        scalars = dict(zip(scalar_names, args[:n_s]))
        vm = dict(zip(vmem_names, args[n_s : n_s + n_v]))
        hbm = dict(zip(hbm_names, args[n_s + n_v : n_s + n_v + n_h]))
        out, *rest = args[n_s + n_v + n_h :]
        if spec.keep:
            hbm["kept_words"], hbm["kept_scales"], *rest = rest
        refs = dict(zip(names, rest))
        core = AttentionCore(spec, refs, scalars, hbm)

        @pl.loop(0, scalars["iterations"][0])
        def _(i):
            core(vm["q"], vm["kv_new"], vm["rope_rows"], vm["sink"], out, vm["lanes"])

    vmem = pltpu.MemorySpace.VMEM
    in_specs = [pl.BlockSpec(memory_space=pltpu.SMEM) for _ in scalar_names]
    in_specs += [pl.BlockSpec(memory_space=vmem) for _ in vmem_names]
    in_specs += [pl.BlockSpec(memory_space=pltpu.HBM) for _ in hbm_names]
    out_shape = [jax.ShapeDtypeStruct((spec.rows, spec.heads, HEAD_DIM), BF16)]
    out_specs = [pl.BlockSpec(memory_space=vmem)]
    if spec.keep:
        out_shape += [
            jax.ShapeDtypeStruct((spec.rows, TOPK, LANES), jnp.int32),
            jax.ShapeDtypeStruct((spec.rows, 1, TOPK), F32),
        ]
        out_specs += [pl.BlockSpec(memory_space=pltpu.HBM)] * 2
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(out_shape),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=[scratch[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_attn_core_r{spec.ratio}_{spec.source}",
    )
    return jax.jit(call), scalar_names, vmem_names, hbm_names
