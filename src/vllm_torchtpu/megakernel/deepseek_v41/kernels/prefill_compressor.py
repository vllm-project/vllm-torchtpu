# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressor of a KV-source layer over one prefill window, and the exchange.

A window of ``W`` rows is split into 8 contiguous stripes; rank ``k`` runs the
compressor on its own rows ``[k W / 8, (k + 1) W / 8)`` in the stock fused
compressor's numerics (``compressor.py``: BF16 x BF16 -> FP32 projection in
128-row tiles, pair softmax, RMSNorm with one BF16 rounding, RoPE at the group
position, CSA2 encode; the index key ``RoPE(k_norm(wk(latent)))`` with the
power-of-two scale) and fills the window scratch every phase reads:

* ``win_rec`` ``[W / r, 128]`` int32: the CSA2 words of the record emitted by
  window row ``w`` at slot ``w // r`` (zero where nothing is emitted), and
  ``win_rec_scale`` ``[W / r / 128, 128]`` FP32 its scale (slot ``j`` at
  ``[j // 128, j % 128]``);
* ``xp_key`` ``[W / r + 512, 128]`` int32, the key rows in transit: row
  ``256 + w // r`` holds the 33 key fields in lanes 0..32 and the record's FP32
  scale bits in lane 33;
* ``win_key`` ``[pages, rows, 128]`` int32: each piece's window pages of index
  keys in the stock page format (field ``f`` of part ``h`` at row ``f * parts
  + h``), the record scales at row ``33 * parts + h``, lanes below the
  piece's first emitted id taken from the pool's page;
* ``win_ring`` ``[16, 8, 8, 128]`` FP32 (ratio 2): entry ``[k, p % 8]`` the
  FP32 ``[kv | score]`` projection row of piece ``k``'s position ``p`` among
  its last 8, as one 8-row ring record.

Ratio-2 pairs: row ``p`` pools with row ``p - 1``: the previous window row of
the same piece, the previous rank's last row across a stripe edge (a one-row
halo), or the piece's ring record ``(p - 1) % 8`` at its first row. Each pair
``(2j, 2j + 1)`` of window rows belongs to one piece and holds one odd
position, so slot ``j`` takes the odd-position row's record; the epilogue runs
on those rows only. Replayed rows (``[window_start, replay_end)``) emit
nothing but keep their ring rows.

After its tiles a rank sends its stripe's slots of ``win_rec`` and
``xp_key`` and its ring entries to every rank, then every rank builds all
window key pages from the exchanged key rows (one transpose per 128 ids).

The piece table is the window descriptor (``prefill_window.FIELDS``, one row
per field, ``SLOTS`` columns, flat in SMEM).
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
from jax.sharding import PartitionSpec as P

from . import collectives, layered, prefill_build, xla_forms
from .common import dot_f32, round_up
from .compressor import (
    DIM,
    INDEX_DIM,
    KEY_FIELDS,
    encode_index_keys,
    encode_record,
    rope_coefficients,
    rotate_tail,
)

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
LANES = 128
SLOTS = 16  # pieces per window
RING_ROWS = 8  # ring records per request
RECORD_ROWS = 2 * DIM // LANES  # 128-lane rows of one FP32 [kv | score] record
BLOCK_TOKENS = 256
PAD = (
    256  # rows of xp_key before slot 0 and after the last (a page's ids reach that far)
)
SCALE_ROW = KEY_FIELDS  # field row of the record scale in the transported key rows
VMEM_LIMIT = 60 << 20
PUB_ROWS = 32  # residual rows per publication input piece (4 copy DMAs)
# Rows of the index-key product: Mosaic matches XLA's (the stock key writer's)
# BF16 product bits from 512 rows; smaller products round some rows apart.
KEY_DOT_ROWS = 512

# Descriptor rows read here (``prefill_window.FIELDS`` names).
FIELD_NAMES = (
    "offset",
    "length",
    "start",
    "replay_end",
    "ring_first",
    "ring_base",
)


@dataclasses.dataclass(frozen=True)
class PrefillCompressorSpec:
    """The compressor of one ratio over a ``window``-row prefill window.

    ``fields``: the descriptor's field names in row order (``prefill_window.FIELDS``).
    The pool (vLLM's, read in place): ``bank_rows`` banks of int32 [rows, 128]
    (low first; empty: one array) with FP32 [rows] scale banks. Addressing
    (static, in pool rows): the index-K page of block ``b`` starts at row
    ``b * key_stride + key_offset``; the record scales of block ``b`` at
    scale ``b * rec_stride + rec_offset`` (128-aligned); ring record ``q``
    (FP32 bits) is rows ``ring_offset + 8 q``. ``blocks`` columns per piece
    in the page table (one block of 256 positions per column).
    """

    window: int
    ratio: int
    fields: tuple[str, ...]
    ranks: int = 8
    hidden: int = 5120
    eps: float = 1e-20
    row_tile: int = 128
    key_stride: int = 72
    key_offset: int = 0
    rec_stride: int = 256
    rec_offset: int = 0
    ring_offset: int = 0
    block_columns: int = 64
    bank_rows: tuple[int, ...] = ()
    # Layer 20's publication under CED: the input rows are computed here from
    # the layer-19 output (``x`` is the residual [stripe, 4 * hidden],
    # copy-major: copy ``c`` = columns ``c * hidden ..``, and
    # ``pre`` the layer-19 FFN pre-mix [stripe, 4]) as the stock's
    # ``attn_norm_20(collapse(...))``.
    publication: bool = False

    def __post_init__(self):
        if self.ratio not in (1, 2):
            raise ValueError("ratio 1 or 2")
        if self.publication and self.ratio != 1:
            raise ValueError("the publication is layer 20's (ratio 1)")
        if self.window % (self.ranks * 16):
            raise ValueError("stripes of whole 16-row tiles")
        if self.stripe % self.tile or self.tile % 16:
            raise ValueError("row tiles must divide the stripe")
        if self.rec_stride % LANES or self.rec_offset % LANES:
            raise ValueError("record scale blocks must be 128-aligned")
        for name in (
            *FIELD_NAMES,
            *(f"{n}{self.ratio}" for n in ("lo", "hi", "shift", "pg", "pn", "pb")),
        ):
            if name not in self.fields:
                raise ValueError(f"descriptor lacks {name}")

    @property
    def stripe(self) -> int:
        return self.window // self.ranks

    @property
    def tile(self) -> int:
        return min(self.row_tile, self.stripe)

    @property
    def pub_rows(self) -> int:
        """Residual rows per publication input piece."""
        return min(PUB_ROWS, self.tile)

    @property
    def tiles(self) -> int:
        return self.stripe // self.tile

    @property
    def slots(self) -> int:
        return self.window // self.ratio

    @property
    def stripe_slots(self) -> int:
        return self.stripe // self.ratio

    @property
    def tile_slots(self) -> int:
        return self.tile // self.ratio

    @property
    def width(self) -> int:
        return self.ratio * DIM

    @property
    def page_ids(self) -> int:
        return BLOCK_TOKENS // self.ratio

    @property
    def parts(self) -> int:
        return self.page_ids // LANES

    @property
    def key_rows(self) -> int:
        """Rows of one window key page: the stock page rows, then the scales."""
        return round_up((KEY_FIELDS + 1) * self.parts, 8)

    @property
    def key_pages(self) -> int:
        return self.window // BLOCK_TOKENS + 2 * SLOTS

    def field(self, name: str) -> int:
        return self.fields.index(name)

    def out_shapes(self) -> dict[str, jax.ShapeDtypeStruct]:
        shapes = {
            "win_rec": jax.ShapeDtypeStruct((self.slots, LANES), I32),
            "win_rec_scale": jax.ShapeDtypeStruct((self.slots // LANES, LANES), F32),
            "xp_key": jax.ShapeDtypeStruct((self.slots + 2 * PAD, LANES), I32),
            "win_key": jax.ShapeDtypeStruct(
                (self.key_pages, self.key_rows, LANES), I32
            ),
        }
        if self.ratio == 2:
            shapes["win_ring"] = jax.ShapeDtypeStruct(
                (SLOTS, RING_ROWS, RECORD_ROWS, LANES), F32
            )
        return shapes

    def scratch(self) -> dict[str, Any]:
        t, s = self.tile, self.tile_slots
        dma = pltpu.SemaphoreType.DMA
        refs = {
            "weight": pltpu.VMEM((self.hidden, self.width), BF16),
            "norms": pltpu.VMEM((16, DIM), BF16),
            "wk": pltpu.VMEM((DIM, INDEX_DIM), BF16),
            "w_sem": dma((3,)),
            "x": pltpu.VMEM(
                (2, 4, self.pub_rows, self.hidden)
                if self.publication
                else (2, t, self.hidden),
                BF16,
            ),
            "x_sem": dma((2,)),
            "rope": pltpu.VMEM((self.stripe, 64), F32),
            "rope_sem": dma(()),
            # The projection as lane chunks [width / 128, stripe, 128] (strided
            # row loads need a 128-lane base).
            "product": pltpu.VMEM((self.width // LANES, self.stripe, LANES), F32),
            "coef": pltpu.VMEM((2, t, LANES), F32),
            "words": pltpu.VMEM((s, LANES), I32),
            "keyrows": pltpu.VMEM((LANES, LANES), I32),
            "latent": pltpu.VMEM((self.stripe_slots, DIM), BF16),
            "slot_cos": pltpu.VMEM((self.stripe_slots, LANES), F32),
            "slot_sin": pltpu.VMEM((self.stripe_slots, LANES), F32),
            "slot_scale": pltpu.VMEM((self.stripe_slots, LANES), I32),
            "slot_valid": pltpu.VMEM((self.stripe_slots, LANES), I32),
            "out_sem": dma((2,)),
            "xchg_send": dma(()),
            "xchg_recv": dma(()),
            "page": pltpu.VMEM((self.key_rows, LANES), I32),
            "page_scales": pltpu.VMEM((self.parts, LANES), F32),
            "page_in": pltpu.VMEM((LANES, LANES), I32),
            "page_sem": dma((3,)),
            "slot_scales": pltpu.VMEM((self.slots // LANES, LANES), F32),
        }
        if self.publication:
            refs |= {
                "xpub": pltpu.VMEM((t, self.hidden), BF16),
                "squares": pltpu.VMEM((self.pub_rows, self.hidden), F32),
                "pre": pltpu.VMEM((self.stripe, 4), F32),
                "norm_weight": pltpu.VMEM((1, self.hidden), BF16),
                "pub_sem": dma((2,)),
            }
        if self.ratio == 2:
            refs |= {
                "ring_in": pltpu.VMEM((SLOTS, RECORD_ROWS, LANES), I32),
                "ring_in_sem": dma(()),
                "previous": pltpu.VMEM((s, self.width), F32),
                "halo": pltpu.VMEM((RECORD_ROWS, LANES), F32),
                "halo_out": pltpu.VMEM((RECORD_ROWS, LANES), F32),
                "halo_send": dma(()),
                "halo_recv": dma(()),
                "ring_out": pltpu.VMEM((t * RECORD_ROWS, LANES), F32),
                "ring_sem": dma(()),
                "ring_send": dma(()),
                "ring_recv": dma(()),
            }
        return refs

    def vmem_bytes(self) -> int:
        total = 0
        for ref in self.scratch().values():
            if not hasattr(ref, "dtype") or type(ref).__name__.startswith("Semaphore"):
                continue
            try:
                total += math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            except TypeError:
                continue
        return total


@dataclasses.dataclass
class PrefillCompressorRefs:
    """Operands of one call (caller-owned refs).

    SMEM: ``desc`` int32 [len(fields) * 16] (field ``f`` of piece ``k`` at
    ``f * 16 + k``), ``blocks`` int32 [16 * block_columns] (each piece's
    compressed-group blocks). HBM: ``x`` BF16 [stripe, hidden] (own rows;
    publication: the residual [stripe, 4 * hidden], copy-major),
    ``rope`` FP32 [stripe, 64] (cos | sin at each row's group position),
    ``weight`` [layers, hidden, width], ``norms`` [layers, 16, 512], ``wk``
    [layers, 512, 128]; ``banks`` the pool's int32 [rows, 128] (a
    ``layered.Banked`` or one ref: key pages, ring records) and
    ``scale_banks`` its FP32 [rows] scales (the same banking). Outputs
    (HBM): ``win_rec``, ``xp_key``, ``win_key``, ``win_ring``.
    """

    desc: Any
    blocks: Any
    x: Any
    rope: Any
    weight: Any
    norms: Any
    wk: Any
    banks: Any
    scale_banks: Any
    win_rec: Any
    win_rec_scale: Any
    xp_key: Any
    win_key: Any
    win_ring: Any = None
    pre: Any = None  # publication: FP32 [stripe, 4]
    norm_weight: Any = None  # publication: BF16 [layers, 1, hidden]


def collapse_sum(products):
    """The stock collapse as TorchTPU compiles it (``(x.float() * pre).sum(-2)
    .to(bf16)`` in one fusion): each copy's FP32 product rounded to BF16, then
    summed in FP32 as ``(c0 + c1) + (c2 + c3)``; the caller rounds to BF16."""
    c = [p.astype(BF16).astype(F32) for p in products]
    return (c[0] + c[1]) + (c[2] + c[3])


class _Copies:
    """Several DMAs started and waited together."""

    def __init__(self, copies):
        self.copies = copies

    def start(self):
        for copy in self.copies:
            copy.start()

    def wait(self):
        for copy in self.copies:
            copy.wait()


def _record_row(stage):
    """An 8-row ring record [8, 128] -> its FP32 [1, 1024] row."""
    return jnp.concatenate([stage[c : c + 1, :] for c in range(RECORD_ROWS)], axis=1)


class PrefillCompressor:
    """The phase, callable inside a larger kernel (``rank`` traced)."""

    def __init__(
        self, spec: PrefillCompressorSpec, refs: PrefillCompressorRefs, scratch, rank
    ):
        self.spec, self.refs, self.sc, self.rank = spec, refs, scratch, rank

    # -- descriptor ---------------------------------------------------------

    def get(self, name: str, k):
        return self.refs.desc[self.spec.field(name) * SLOTS + k]

    def get_r(self, name: str, k):
        return self.get(f"{name}{self.spec.ratio}", k)

    def _row_meta(self, rows):
        """Per window row ``rows`` [n, 1]: (position, emits). Padding rows get
        position -1 and never emit."""
        spec = self.spec
        position = jnp.full(rows.shape, -1, I32)
        emits = jnp.zeros(rows.shape, jnp.bool_)
        for k in range(SLOTS):
            offset, length = self.get("offset", k), self.get("length", k)
            start = self.get("start", k)
            first = jnp.maximum(start, self.get("replay_end", k))
            inside = (rows >= offset) & (rows < offset + length)
            p = start + rows - offset
            position = jnp.where(inside, p, position)
            emits = emits | (inside & (lax.rem(p + 1, spec.ratio) == 0) & (p >= first))
        return position, emits

    # -- weights and inputs -------------------------------------------------

    def _weight_copies(self, layer):
        refs, sc = self.refs, self.sc
        return (
            pltpu.make_async_copy(
                refs.weight.at[layer], sc["weight"], sc["w_sem"].at[0]
            ),
            pltpu.make_async_copy(refs.norms.at[layer], sc["norms"], sc["w_sem"].at[1]),
            pltpu.make_async_copy(refs.wk.at[layer], sc["wk"], sc["w_sem"].at[2]),
        )

    def _x_copy(self, t, slot):
        """The input rows of tile ``t``; publication: piece ``t`` of
        ``PUB_ROWS`` residual rows, one lane-aligned DMA per copy (all on the
        slot's semaphore)."""
        spec, sc = self.spec, self.sc
        if not spec.publication:
            rows = pl.ds(t * spec.tile, spec.tile)
            return pltpu.make_async_copy(
                self.refs.x.at[rows], sc["x"].at[slot], sc["x_sem"].at[slot]
            )
        rows = pl.ds(t * spec.pub_rows, spec.pub_rows)
        return _Copies(
            [
                pltpu.make_async_copy(
                    self.refs.x.at[rows, pl.ds(c * spec.hidden, spec.hidden)],
                    sc["x"].at[slot, c],
                    sc["x_sem"].at[slot],
                )
                for c in range(4)
            ]
        )

    # -- ring reads at piece starts (ratio 2) ---------------------------------

    def _ring_start_row(self, k):
        """(needed, window row, ring record) of piece ``k``'s first row's
        ring predecessor, when that row is in this stripe and emits."""
        spec = self.spec
        offset, length = self.get("offset", k), self.get("length", k)
        start = self.get("start", k)
        first = jnp.maximum(start, self.get("replay_end", k))
        lo = self.rank * spec.stripe
        needed = (
            (length > 0)
            & (offset >= lo)
            & (offset < lo + spec.stripe)
            & (lax.rem(start, 2) == 1)
            & (start >= first)
        )
        record = self.get("ring_base", k) + lax.rem(start - 1, RING_ROWS)
        return needed, offset, record

    def _ring_in_copy(self, k, record):
        sc = self.sc
        return layered.rows(
            self.refs.banks,
            self.spec.ring_offset + record * RECORD_ROWS,
            RECORD_ROWS,
            sc["ring_in"].at[k],
            sc["ring_in_sem"],
        )

    def _start_ring_reads(self):
        count = I32(0)
        for k in range(SLOTS):
            needed, _, record = self._ring_start_row(k)

            @pl.when(needed)
            def _(k=k, record=record):
                self._ring_in_copy(k, record).start()

            count = count + needed.astype(I32)
        return count

    def _wait_ring_reads(self, count):
        def body(i, c):
            self._ring_in_copy(0, 0).wait()
            return c

        lax.fori_loop(0, count, body, 0)

    def _ring_row(self, k):
        return _record_row(lax.bitcast_convert_type(self.sc["ring_in"][k], F32))

    # -- halo (ratio 2): the previous rank's last projection row --------------

    def _halo_copy(self):
        sc, spec = self.sc, self.spec
        return pltpu.make_async_remote_copy(
            src_ref=sc["halo_out"],
            dst_ref=sc["halo"],
            send_sem=sc["halo_send"],
            recv_sem=sc["halo_recv"],
            device_id=(jnp.minimum(self.rank + 1, spec.ranks - 1),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    # -- the phase ----------------------------------------------------------

    def __call__(self, layer):
        spec, refs, sc = self.spec, self.refs, self.sc
        r, t_rows = spec.ratio, spec.tile
        for copy in self._weight_copies(layer):
            copy.start()
        rope_copy = pltpu.make_async_copy(refs.rope, sc["rope"], sc["rope_sem"])
        rope_copy.start()
        if not spec.publication:
            self._x_copy(0, 0).start()
        ring_reads = self._start_ring_reads() if r == 2 else None
        for copy in self._weight_copies(layer):
            copy.wait()

        if spec.publication:
            pub = (
                pltpu.make_async_copy(refs.pre, sc["pre"], sc["pub_sem"].at[0]),
                pltpu.make_async_copy(
                    refs.norm_weight.at[layer], sc["norm_weight"], sc["pub_sem"].at[1]
                ),
            )
            for copy in pub:
                copy.start()
            for copy in pub:
                copy.wait()

        # Projection of every own row (128-row tiles: the stock row bits).
        def project(t, carry):
            first = pl.multiple_of(t * t_rows, 16)
            if spec.publication:
                x = self._publication_rows(first)
            else:
                slot = lax.rem(t, 2)

                @pl.when(t + 1 < spec.tiles)
                def _():
                    self._x_copy(t + 1, 1 - slot).start()

                self._x_copy(t, slot).wait()
                x = sc["x"][slot]
            product = dot_f32(x, sc["weight"][...])
            for c in range(spec.width // LANES):
                sc["product"][c, pl.ds(first, t_rows), :] = product[
                    :, c * LANES : (c + 1) * LANES
                ]
            return carry

        lax.fori_loop(0, spec.tiles, project, 0)
        rope_copy.wait()

        if r == 2:
            # The last row to the next rank (its first row's predecessor).
            for c in range(RECORD_ROWS):
                sc["halo_out"][pl.ds(c, 1), :] = sc["product"][
                    c, pl.ds(spec.stripe - 1, 1), :
                ]

            @pl.when(self.rank + 1 < spec.ranks)
            def _():
                self._halo_copy().start()

            self._wait_ring_reads(ring_reads)

            @pl.when(self.rank > 0)
            def _():
                self._halo_copy().wait_recv()

        ring_entries = []
        for t in range(spec.tiles):
            self._tile(t)
            if r == 2:
                ring_entries.append(self._send_ring_entries(t))
        self._keys()
        if r == 2:

            @pl.when(self.rank + 1 < spec.ranks)
            def _():
                self._halo_copy().wait_send()

        self._exchange()
        if r == 2:
            self._finish_ring_entries()
        self._slot_scales()
        self._build_pages()

    def _publication_rows(self, first):
        """Layer 20's published-KV input of the tile at stripe row ``first``:
        ``attn_norm(collapse(h, pre))`` as TorchTPU compiles the stock
        (:func:`collapse_sum`, rounded to BF16; vLLM's RMSNorm with XLA's
        statistics for a call over the window's rows, two BF16 roundings), in
        pieces of ``pub_rows`` residual rows. The stock's norm runs over the
        encoder chunk's bucket: the window's rows."""
        spec, sc = self.spec, self.sc
        pieces = spec.tile // spec.pub_rows
        base = first // spec.pub_rows
        self._x_copy(base, 0).start()
        for i in range(pieces):
            slot = i % 2
            if i + 1 < pieces:
                self._x_copy(base + i + 1, 1 - slot).start()
            self._x_copy(base + i, slot).wait()
            pre = sc["pre"][pl.ds(first + i * spec.pub_rows, spec.pub_rows), :]
            copies = [
                sc["x"][slot, c].astype(F32) * pre[:, c : c + 1] for c in range(4)
            ]
            collapsed = collapse_sum(copies).astype(BF16)
            sc["xpub"][pl.ds(i * spec.pub_rows, spec.pub_rows), :] = (
                xla_forms.native_rms_norm(
                    collapsed.astype(F32),
                    sc["norm_weight"][...],
                    spec.eps,
                    spec.window,
                    squares=sc["squares"],
                )
            )
        return sc["xpub"][...]

    def _rows(self, first, count, stride=1):
        """Projection rows ``first, first + stride, ..`` as [count, width]."""
        sc = self.sc
        rows = pl.ds(first, count, stride=stride) if stride > 1 else pl.ds(first, count)
        return jnp.concatenate(
            [sc["product"][c, rows, :] for c in range(self.spec.width // LANES)], axis=1
        )

    def _tile(self, t: int):
        spec, sc = self.spec, self.sc
        r, t_rows, s_rows = spec.ratio, spec.tile, spec.tile_slots
        first = t * t_rows
        lo = self.rank * spec.stripe
        slot_iota = lax.broadcasted_iota(I32, (s_rows, 1), 0)
        cos, sin = rope_coefficients(sc["rope"][pl.ds(first, t_rows), :])
        if r == 2:
            sc["coef"][0] = cos
            sc["coef"][1] = sin
            even = self._rows(first, s_rows, 2)
            odd = self._rows(first + 1, s_rows, 2)
            cos_even = sc["coef"][0, pl.ds(0, s_rows, stride=2), :]
            cos_odd = sc["coef"][0, pl.ds(1, s_rows, stride=2), :]
            sin_even = sc["coef"][1, pl.ds(0, s_rows, stride=2), :]
            sin_odd = sc["coef"][1, pl.ds(1, s_rows, stride=2), :]
            w_even = lo + first + 2 * slot_iota
            pos_even, emit_even = self._row_meta(w_even)
            pos_odd, emit_odd = self._row_meta(w_even + 1)
            carry = _record_row(sc["halo"][...]) if t == 0 else self._rows(first - 1, 1)
            # Predecessor of each even row: the odd row before it.
            prev_even = pltpu.roll(odd, 1, 0)
            prev_even = jnp.where(slot_iota == 0, carry, prev_even)
            sc["previous"][...] = prev_even
            for k in range(SLOTS):
                needed, row, _ = self._ring_start_row(k)
                local = row - lo - first
                inside = needed & (local >= 0) & (local < t_rows)

                @pl.when(inside)
                def _(k=k, local=local):
                    sc["previous"][pl.ds(local // 2, 1), :] = self._ring_row(k)

            take_odd = emit_odd
            current = jnp.where(take_odd, odd, even)
            previous = jnp.where(take_odd, even, sc["previous"][...])
            cos = jnp.where(take_odd, cos_odd, cos_even)
            sin = jnp.where(take_odd, sin_odd, sin_even)
            valid = emit_odd | emit_even
            score_prev, score_cur = previous[:, DIM:], current[:, DIM:]
            peak = jnp.maximum(score_prev, score_cur)
            e_prev = jnp.exp(score_prev - peak)
            e_cur = jnp.exp(score_cur - peak)
            total = e_prev + e_cur
            values = previous[:, :DIM] * (e_prev / total) + current[:, :DIM] * (
                e_cur / total
            )
        else:
            values = self._rows(first, t_rows)
            _, valid = self._row_meta(lo + first + slot_iota)

        gamma = sc["norms"][0:1, :].astype(F32)
        inv_rms = lax.rsqrt(
            jnp.mean(values * values, axis=-1, keepdims=True) + spec.eps
        )
        latent = (values * inv_rms * gamma).astype(BF16)
        latent = jnp.where(valid, latent, jnp.zeros_like(latent))
        tail = latent[:, -LANES:].astype(F32)
        rotated_tail = rotate_tail(tail, cos, sin).astype(BF16)
        rotated_tail = jnp.where(valid, rotated_tail, 0)
        rotated = jnp.concatenate((latent[:, :-LANES], rotated_tail), axis=-1).astype(
            F32
        )
        words, scales = encode_record(rotated)
        words = jnp.where(valid, words, 0)
        scales = jnp.where(valid, scales, 0.0)

        # The index keys run after the tiles: the key product is one dot over
        # the stripe's slots of at least 512 rows (smaller Mosaic products
        # round a few rows apart from the stock's XLA product).
        s0 = t * s_rows
        sc["latent"][pl.ds(s0, s_rows), :] = latent
        sc["slot_cos"][pl.ds(s0, s_rows), :] = cos
        sc["slot_sin"][pl.ds(s0, s_rows), :] = sin
        sc["slot_scale"][pl.ds(s0, s_rows), :] = jnp.broadcast_to(
            lax.bitcast_convert_type(scales, I32), (s_rows, LANES)
        )
        sc["slot_valid"][pl.ds(s0, s_rows), :] = jnp.broadcast_to(
            valid.astype(I32), (s_rows, LANES)
        )
        sc["words"][...] = words
        slot0 = self.rank * spec.stripe_slots + t * s_rows
        copy = pltpu.make_async_copy(
            sc["words"], self.refs.win_rec.at[pl.ds(slot0, s_rows)], sc["out_sem"].at[0]
        )
        copy.start()
        copy.wait()

    def _keys(self):
        """Index keys of the stripe's slots, as transported key rows."""
        spec, sc = self.spec, self.sc
        n = spec.stripe_slots
        latent = sc["latent"][...]
        if n < KEY_DOT_ROWS:
            # Below 512 rows Mosaic's product rounds some rows apart from XLA's.
            pad = jnp.zeros((KEY_DOT_ROWS - n, DIM), BF16)
            latent = jnp.concatenate([latent, pad], 0)
        k_pre = dot_f32(latent, sc["wk"][...])[:n].astype(BF16)
        k_norm = sc["norms"][1:2, :INDEX_DIM]
        keys = xla_forms.native_rms_norm(k_pre.astype(F32), k_norm, spec.eps).astype(
            F32
        )
        for b0 in range(0, n, LANES):
            m = min(LANES, n - b0)
            cos = sc["slot_cos"][pl.ds(b0, m), :]
            sin = sc["slot_sin"][pl.ds(b0, m), :]
            key = rotate_tail(keys[b0 : b0 + m], cos, sin).astype(BF16).astype(F32)
            scale = sc["slot_scale"][pl.ds(b0, m), :]
            valid = sc["slot_valid"][pl.ds(b0, m), :]
            if m < LANES:
                pad = jnp.zeros((LANES - m, LANES), F32)
                key = jnp.concatenate([key, pad], 0)
                scale = jnp.concatenate([scale, pad.astype(I32)], 0)
                valid = jnp.concatenate([valid, pad.astype(I32)], 0)
            fields = encode_index_keys(key.T)  # [40, 128]: one key per lane
            rows = lax.broadcasted_iota(I32, fields.shape, 0)
            fields = jnp.where(rows == SCALE_ROW, scale.T[0:1, :], fields)
            fields = jnp.where(valid.T[0:1, :] != 0, fields, 0)
            pad_rows = jnp.zeros((LANES - fields.shape[0], LANES), I32)
            sc["keyrows"][...] = jnp.concatenate([fields, pad_rows], 0).T
            slot0 = self.rank * n + b0
            copy = pltpu.make_async_copy(
                sc["keyrows"].at[pl.ds(0, m)],
                self.refs.xp_key.at[pl.ds(PAD + slot0, m)],
                sc["out_sem"].at[1],
            )
            copy.start()
            copy.wait()

    # -- ring entries (ratio 2) ---------------------------------------------

    def _ring_rows(self, k):
        """Window rows ``[a, b)`` of piece ``k``'s ring entries."""
        offset, start = self.get("offset", k), self.get("start", k)
        length = self.get("length", k)
        a = offset + self.get("ring_first", k) - start
        return jnp.where(length > 0, a, 0), jnp.where(length > 0, offset + length, 0)

    def _ring_entry_copies(self, k, w, t):
        """The local and remote copies of piece ``k``'s ring entry of window
        row ``w`` (in tile ``t`` of this rank)."""
        spec, sc, refs = self.spec, self.sc, self.refs
        local = w - self.rank * spec.stripe - t * spec.tile
        entry = lax.rem(self.get("start", k) + w - self.get("offset", k), RING_ROWS)
        src = sc["ring_out"].at[pl.ds(local * RECORD_ROWS, RECORD_ROWS)]
        dst = refs.win_ring.at[k, entry]
        copies = [pltpu.make_async_copy(src, dst, sc["ring_sem"])]
        for offset in range(1, spec.ranks):
            copies.append(
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst,
                    send_sem=sc["ring_send"],
                    recv_sem=sc["ring_recv"],
                    device_id=(self.rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            )
        return copies

    def _send_ring_entries(self, t: int):
        """Stage tile ``t``'s rows as ring records and send the entries in it."""
        spec, sc = self.spec, self.sc
        first = t * spec.tile
        for c in range(RECORD_ROWS):
            sc["ring_out"][pl.ds(c, spec.tile, stride=RECORD_ROWS), :] = sc["product"][
                c, pl.ds(first, spec.tile), :
            ]
        lo = self.rank * spec.stripe + first
        hi = lo + spec.tile
        sent = I32(0)
        for k in range(SLOTS):
            a, b = self._ring_rows(k)
            for e in range(RING_ROWS):
                w = a + e
                mine = (w < b) & (w >= lo) & (w < hi)

                @pl.when(mine)
                def _(k=k, w=w):
                    for copy in self._ring_entry_copies(k, w, t):
                        copy.start()

                sent = sent + mine.astype(I32)

        # The staging buffer is reused by the next tile: wait for this one's.
        def wait(i, c):
            copies = self._ring_entry_copies(0, self.rank * spec.stripe + first, t)
            copies[0].wait()
            for copy in copies[1:]:
                copy.wait_send()
            return c

        lax.fori_loop(0, sent, wait, 0)
        return sent

    def _finish_ring_entries(self):
        """Wait for every ring entry the other ranks own."""
        spec = self.spec
        lo, hi = self.rank * spec.stripe, (self.rank + 1) * spec.stripe
        others = I32(0)
        for k in range(SLOTS):
            a, b = self._ring_rows(k)
            mine = jnp.maximum(jnp.minimum(b, hi) - jnp.maximum(a, lo), 0)
            others = others + (b - a) - mine

        def wait(i, c):
            self._ring_entry_copies(0, lo, 0)[1].wait_recv()
            return c

        lax.fori_loop(0, others, wait, 0)

    # -- exchange and window key pages -------------------------------------

    def _exchange_copies(self):
        spec, refs, sc = self.spec, self.refs, self.sc
        slot0 = self.rank * spec.stripe_slots
        n = spec.stripe_slots
        copies = []
        for offset in range(1, spec.ranks):
            for src in (
                refs.win_rec.at[pl.ds(slot0, n)],
                refs.xp_key.at[pl.ds(PAD + slot0, n)],
            ):
                copies.append(
                    pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=src,
                        send_sem=sc["xchg_send"],
                        recv_sem=sc["xchg_recv"],
                        device_id=(self.rank ^ offset,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                )
        return copies

    def _exchange(self):
        copies = self._exchange_copies()
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait_recv()
        for copy in copies:
            copy.wait_send()

    def _slot_scales(self):
        """``win_rec_scale``: every slot's record scale in slot order, from
        the exchanged key rows (lane ``SCALE_ROW``), one transpose per 128."""
        spec, refs, sc = self.spec, self.refs, self.sc
        sem = sc["page_sem"].at[2]
        for b in range(spec.slots // LANES):
            copy = pltpu.make_async_copy(
                refs.xp_key.at[pl.ds(PAD + b * LANES, LANES)], sc["page_in"], sem
            )
            copy.start()
            copy.wait()
            row = sc["page_in"][...].T[SCALE_ROW : SCALE_ROW + 1, :]
            sc["slot_scales"][pl.ds(b, 1), :] = lax.bitcast_convert_type(row, F32)
        out = pltpu.make_async_copy(sc["slot_scales"], refs.win_rec_scale, sem)
        out.start()
        out.wait()

    def _build_pages(self):
        spec, refs, sc = self.spec, self.refs, self.sc
        parts, page_ids = spec.parts, spec.page_ids
        sem = sc["page_sem"]

        for k in range(SLOTS):
            lo, hi = self.get_r("lo", k), self.get_r("hi", k)
            shift = self.get_r("shift", k)
            pg, pn, pb = self.get_r("pg", k), self.get_r("pn", k), self.get_r("pb", k)

            def page(m, carry, k=k, lo=lo, hi=hi, shift=shift, pg=pg, pb=pb):
                first_id = (pg + m) * page_ids
                from_pool = (m == 0) & (lax.rem(lo, page_ids) != 0)
                block = refs.blocks[k * spec.block_columns + pg + m]
                key_copy = layered.rows(
                    refs.banks,
                    block * spec.key_stride + spec.key_offset,
                    KEY_FIELDS * parts,
                    sc["page"].at[pl.ds(0, KEY_FIELDS * parts)],
                    sem.at[0],
                )
                scale_copies = [
                    layered.rows(
                        refs.scale_banks,
                        block * spec.rec_stride + spec.rec_offset + h * LANES,
                        LANES,
                        sc["page_scales"].at[h],
                        sem.at[1],
                    )
                    for h in range(parts)
                ]

                sc["page"][...] = jnp.zeros((spec.key_rows, LANES), I32)

                @pl.when(from_pool)
                def _():
                    key_copy.start()
                    for copy in scale_copies:
                        copy.start()
                    key_copy.wait()
                    for copy in scale_copies:
                        copy.wait()
                    for h in range(parts):
                        row = (KEY_FIELDS) * parts + h
                        sc["page"][pl.ds(row, 1), :] = lax.bitcast_convert_type(
                            sc["page_scales"][pl.ds(h, 1), :], I32
                        )

                for h in range(parts):
                    ids = first_id + h * LANES
                    in_copy = pltpu.make_async_copy(
                        refs.xp_key.at[pl.ds(PAD + ids - shift, LANES)],
                        sc["page_in"],
                        sem.at[2],
                    )
                    in_copy.start()
                    in_copy.wait()
                    block_t = sc["page_in"][...].T  # [fields, ids]
                    lane_id = ids + lax.broadcasted_iota(I32, (1, LANES), 1)
                    window = (lane_id >= lo) & (lane_id < hi)
                    keep = lane_id < lo
                    rows = (
                        pl.ds(h, KEY_FIELDS, stride=parts)
                        if parts > 1
                        else pl.ds(0, KEY_FIELDS)
                    )
                    old = sc["page"][rows, :]
                    sc["page"][rows, :] = jnp.where(
                        window, block_t[:KEY_FIELDS], jnp.where(keep, old, 0)
                    )
                    srow = pl.ds(KEY_FIELDS * parts + h, 1)
                    old_scale = sc["page"][srow, :]
                    sc["page"][srow, :] = jnp.where(
                        window,
                        block_t[SCALE_ROW : SCALE_ROW + 1],
                        jnp.where(keep, old_scale, 0),
                    )
                out = pltpu.make_async_copy(
                    sc["page"], refs.win_key.at[pb + m], sem.at[0]
                )
                out.start()
                out.wait()
                return carry

            lax.fori_loop(0, pn, page, 0)


# -- standalone wrapper ---------------------------------------------------------


def _banked(refs, bank_rows):
    """One pool ref, or a ``layered.Banked`` of its banks."""
    return refs[0] if len(refs) == 1 else layered.Banked(tuple(refs), tuple(bank_rows))


def prefill_compressor_call(mesh, spec: PrefillCompressorSpec, *, interpret=None):
    """``f(ctl, desc, blocks, x, rope, weight, norms, wk, *banks,
    *scale_banks[, pre, norm_weight])`` over the host mesh: ``ctl`` int32
    [2] = (iterations, first layer), iteration ``i`` running layer ``(first +
    i) % layers`` of the stacked per-layer weights (``weight`` etc. ``[layers,
    ...]``); the pool's banks (``max(1, len(spec.bank_rows))`` of each kind:
    int32 [rows, 128] words, FP32 [rows] scales); ``x`` [W, hidden], ``rope``
    [W, 64] (and ``pre``) sharded by stripe, the rest replicated. Returns
    each output as every rank's copy stacked ``[ranks * ...]`` (the last
    iteration's)."""
    (axis,) = mesh.axis_names
    names = list(spec.scratch())
    out_shapes = spec.out_shapes()
    out_names = list(out_shapes)
    nb = max(1, len(spec.bank_rows))
    n_in = 7 + 2 * nb + (2 if spec.publication else 0)

    def kernel(ctl, *args):
        desc, blocks, x, rope, weight, norms, wk = args[:7]
        banks, scale_banks = args[7 : 7 + nb], args[7 + nb : 7 + 2 * nb]
        pre = norm_weight = None
        if spec.publication:
            pre, norm_weight = args[7 + 2 * nb : n_in]
        rest = args[n_in:]
        outs = dict(zip(out_names, rest[: len(out_names)]))
        scratch = dict(zip(names, rest[len(out_names) :]))
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        refs = PrefillCompressorRefs(
            desc=desc,
            blocks=blocks,
            x=x,
            rope=rope,
            weight=weight,
            norms=norms,
            wk=wk,
            banks=_banked(banks, spec.bank_rows),
            scale_banks=_banked(scale_banks, spec.bank_rows),
            win_rec=outs["win_rec"],
            win_rec_scale=outs["win_rec_scale"],
            xp_key=outs["xp_key"],
            win_key=outs["win_key"],
            win_ring=outs.get("win_ring"),
            pre=pre,
            norm_weight=norm_weight,
        )
        phase = PrefillCompressor(spec, refs, scratch, rank)
        layers = weight.shape[0]

        @pl.loop(0, ctl[0])
        def _(i):
            phase(lax.rem(ctl[1] + i, layers))
            collectives.barrier(rank, spec.ranks)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(out_shapes.values()),
        in_specs=[smem] * 3 + [hbm] * (n_in - 2),
        out_specs=tuple(hbm for _ in out_names),
        scratch_shapes=[spec.scratch()[n] for n in names],
        compiler_params=prefill_build.compiler_params(
            vmem_limit_bytes=VMEM_LIMIT,
            collective_id=collectives.COLLECTIVE_ID,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_prefill_compressor_r{spec.ratio}",
    )

    def local(*args):
        return call(*args)

    in_part = [P(), P(), P(), P(axis), P(axis)] + [P()] * (3 + 2 * nb)
    if spec.publication:  # pre (by stripe) and the norm weight
        in_part += [P(axis), P()]
    return prefill_build.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=tuple(in_part),
            out_specs=tuple(P(axis) for _ in out_names),
            check_vma=False,
        )
    )
