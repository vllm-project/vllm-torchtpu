# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexer of an index-source layer over one rank's prefill rows: queries,
scores over pool and window keys, exact top-512 per row.

Rows are the rank's own rows: a stripe of the window (encoder layers 2, 8, 14,
ratio 2) or of the decoder block (layer 20, ratio 1; candidates for layers 24-36).
Row ``t`` at position ``p`` of piece ``k`` sees record ids ``[0, (p + 1) // r)``:
ids below the piece's ``lo`` from the pool's index-K pages (page ``j`` = the
piece's block ``j``), the rest from the window key pages ``win_key`` (built by
the compressor in the same page format; the first window page carries the
pool's keys below ``lo``), so one page loop reads either.

Numerics (as the stock FP8 indexer, ``v2/indexer_fp8.py``):

* ``q = wq_b(qr)``: per-row FP8 (FP32 ``amax / 448``), FP8 x FP8 -> FP32, x row
  scale x column scale -> BF16 (the stock prefill bridge, bit-identical to the
  FP32 form); RoPE on each head's last 64 dims at the row position -> BF16;
  per head a power-of-two scale and E4M3 values;
* ``w = bf16(x @ weights_proj) * 128 ** -0.5 * 32 ** -0.5 * q_scale -> BF16``;
* per key ``j``: logits ``q8[h] . k8[j]`` (FP8 MXU, FP32) rounded to BF16, ReLU,
  times ``w[h]`` (exact), summed over the 32 heads in FP32 (four partial sums
  over ``h % 4``, then ``(s0 + s1) + (s2 + s3)``), times the key's scale. The
  stock sums heads in a fragment-dependent mix of MXU and packed-BF16 forms;
  the FP32 sum is kept for its higher precision and batch invariance.

Selection: ``topk.topk_group`` per 8-row group (the 512 best finite scores
among the row's visible ids, ties to the lowest id, ascending, ``-1``
suffix). A row with at most 512 visible ids selects all of them (the stock's
short rule gives the same set). Outputs per row: ``sel`` [rows, 512] and
``meta`` [rows, 128] (lane 0 the count, lane 1 the ids below ``lo``: the
pool part).

Key-stationary scoring: the groups of one piece run in blocks of
``group_block`` groups; each chunk of ``chunk_keys`` keys is read once per
block and scored for all of its groups into their score buffers.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import collectives, layered, prefill_build, topk
from .common import dot_f32, round_up
from .compressor import FP8_MAX, KEY_FIELDS, MIN_AMAX, rope_coefficients, rotate_tail

BF16, F32, FP8, I32 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn, jnp.int32
LANES = 128
SUB = 8
HEADS = 32
HEAD_DIM = 128
TOPK = 512
CAND_BLOCKS = 2048
CAND_BLOCK = 8
KINDS = ("dense", "publish", "consume")
POS_INF_BITS = int(np.float32(np.inf).view(np.int32))
NEG_INF_BITS = int(np.float32(-np.inf).view(np.int32))
TOPK_SCRATCH = 9  # topk_group's positional scratch (a tenth: its values scratch)
SLOTS = 16
BLOCK_TOKENS = 256
VMEM_LIMIT = 62 << 20
VMEM_FIT = 54 << 20  # scratch budget (Mosaic adds internal scratch)


@dataclasses.dataclass(frozen=True)
class PrefillIndexerSpec:
    """One index layer over ``rows`` own rows (a multiple of 16).

    ``max_records``: score columns per row, a multiple of 16384 covering the
    longest visible length. ``decoder``: the rows are the rank's decoder-block
    rows (descriptor ``decoder_*``), else its window stripe. Pool addressing:
    the index-K page of block ``b`` at row ``b * key_stride + key_offset``.
    """

    rows: int
    ratio: int
    fields: tuple[str, ...]
    max_records: int
    kind: str = "dense"
    decoder: bool = False
    ranks: int = 8
    key_stride: int = 72
    key_offset: int = 0
    block_columns: int = 64
    # The pool's banks (rows of each, low first; empty: one array).
    bank_rows: tuple[int, ...] = ()
    chunk_keys: int = 4096
    group_block: int = 4
    chunk_slots: int = 3
    row_tile: int = 128
    # Keys per logit product inside a chunk: one MXU round trip each, so few
    # and large ones.
    sub_keys: int = 4096
    # Every rank gets all ranks' selections: ``sel_all`` [ranks * rows, 512]
    # (the decoder rows' TP8 attention core reads every row's ids).
    gather: bool = False
    # Score columns per piece (a multiple of 16384 and of chunk_keys dividing
    # max_records; 0: all of max_records when its buffers fit VMEM, else the
    # largest such piece that does). With several pieces a block's rows are
    # scored and selected piece by piece through piece-sized buffers: each
    # piece's top-512 (layer 20: its top-2048 block maxima, staged in the HBM
    # mask) joins per-group lists that one exact merge reduces at the end, so
    # VMEM does not grow with max_records.
    piece_records: int = 0
    hidden: int = 5120
    q_rank: int = 1280

    def __post_init__(self):
        if self.rows % 16:
            raise ValueError("rows must be whole 16-row tiles")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.kind != "dense" and self.ratio != 1:
            raise ValueError("candidate publication and use are ratio-1 layers")
        if self.max_records % topk.N_ALIGN or self.max_records % self.chunk_keys:
            raise ValueError("max_records: a multiple of 16384 and of chunk_keys")
        if self.chunk_keys % self.page_ids or self.chunk_keys % self.sub_keys:
            raise ValueError("chunks of whole pages and sub-products")
        if self.sub_keys % LANES:
            raise ValueError("sub-products of whole lane tiles")
        if self.piece_records and (
            self.piece_records % topk.N_ALIGN
            or self.piece_records % self.chunk_keys
            or self.max_records % self.piece_records
        ):
            # Pieces tile max_records exactly: the HBM mask keeps the same
            # layout at any piece size.
            raise ValueError(
                "piece_records: whole top-k granules and chunks, dividing max_records"
            )
        # A block never holds more groups than the rank has, nor more than
        # its piece buffers (which scale with it) fit in VMEM; without an
        # explicit piece, the largest piece at which they fit.
        requested = min(self.group_block, self.groups)
        pieces = [self.piece_records] if self.piece_records else self._piece_choices()
        for piece in pieces:
            object.__setattr__(self, "piece_records", piece)
            object.__setattr__(self, "group_block", requested)
            while self.group_block > 1 and self.vmem_bytes() > VMEM_FIT:
                object.__setattr__(self, "group_block", self.group_block // 2)
            if self.vmem_bytes() <= VMEM_FIT:
                break
        if self.vmem_bytes() > VMEM_FIT:
            raise ValueError(
                f"prefill indexer ({self.kind}, {self.rows} rows per rank, "
                f"{self.max_records} records): {self.vmem_bytes() / 2**20:.1f} MiB "
                f"of VMEM scratch at one group per block, past the "
                f"{VMEM_FIT / 2**20:.0f} MiB budget"
            )

    def _piece_choices(self) -> list[int]:
        """Piece sizes to try, largest first: every multiple of the top-k
        granule (and of a chunk) that divides max_records."""
        grain = max(topk.N_ALIGN, self.chunk_keys)
        n = self.max_records // grain
        return [d * grain for d in range(n, 0, -1) if n % d == 0]

    @property
    def pieces(self) -> int:
        return -(-self.max_records // self.piece_records)

    @property
    def piece_rows(self) -> int:
        """Rows of the piece-sized score / block-maximum buffers."""
        return self.piece_records // LANES * SUB

    def merge_rows(self, k: int) -> int:
        """Rows of a group's piece lists of ``k`` entries (a slot per piece)."""
        return round_up(self.pieces * k, topk.N_ALIGN) // LANES * SUB

    @property
    def page_ids(self) -> int:
        return BLOCK_TOKENS // self.ratio

    @property
    def parts(self) -> int:
        return self.page_ids // LANES

    @property
    def page_rows(self) -> int:
        """Rows of a page read: the stock page (33 fields per part)."""
        return KEY_FIELDS * self.parts

    @property
    def slot_rows(self) -> int:
        return round_up(self.page_rows, 8)

    @property
    def chunk_pages(self) -> int:
        return self.chunk_keys // self.page_ids

    @property
    def groups(self) -> int:
        return self.rows // SUB

    @property
    def segments(self) -> int:
        return self.max_records // LANES

    @property
    def tile(self) -> int:
        return min(self.row_tile, self.rows)

    def scratch(self) -> dict[str, Any]:
        dma = pltpu.SemaphoreType.DMA
        g, t = self.group_block, self.tile
        return (
            {
                # query build
                "wq": pltpu.VMEM((self.q_rank, HEADS * HEAD_DIM), FP8),
                "wq_scale": pltpu.VMEM((HEADS, HEAD_DIM), F32),
                "wp": pltpu.VMEM((self.hidden, LANES), BF16),
                "w_sem": dma((3,)),
                "qr": pltpu.VMEM((t, self.q_rank), BF16),
                "x": pltpu.VMEM((t, self.hidden), BF16),
                "rope": pltpu.VMEM((t, 64), F32),
                "in_sem": dma((3,)),
                "q_stage": pltpu.VMEM((HEADS, t, HEAD_DIM), F32),
                # per row
                "q8": pltpu.VMEM((self.groups * HEADS * SUB, HEAD_DIM), FP8),
                "weights": pltpu.VMEM((self.rows, LANES), F32),
                # scoring
                "wcol": pltpu.VMEM((g, HEADS, SUB, LANES), F32),
                "scores": pltpu.VMEM((g, self.piece_rows, LANES), I32),
                "pages": pltpu.VMEM(
                    (self.chunk_slots * self.chunk_pages, self.slot_rows, LANES), I32
                ),
                "page_sem": dma((self.chunk_slots,)),
                "ids": pltpu.VMEM((SUB, TOPK), I32),
                "meta": pltpu.VMEM((SUB, LANES), I32),
                "out_sem": dma((2,)),
                "gather_sem": dma((2,)),
                "topk": topk.scratch_shapes(
                    self._topk_columns(), values=self.pieces > 1
                ),
            }
            | self._kind_scratch()
            | self._piece_scratch()
        )

    def _topk_columns(self) -> int:
        columns = [self.piece_records]
        if self.pieces > 1:
            columns.append(self.merge_rows(TOPK) // SUB * LANES)
            if self.kind == "publish":
                columns.append(self.merge_rows(CAND_BLOCKS) // SUB * LANES)
        return max(columns)

    def _piece_scratch(self) -> dict[str, Any]:
        """Several pieces: a copy of a piece's keys (the top-k's values source),
        the selected values, and the per-group piece lists."""
        if self.pieces == 1:
            return {}
        g = self.group_block
        lists = [("m", TOPK)] + (
            [("m2", CAND_BLOCKS)] if self.kind == "publish" else []
        )
        out = {
            "copy": pltpu.VMEM((self.piece_rows, LANES), I32),
            "vals": pltpu.VMEM((SUB, lists[-1][1]), I32),
        }
        for name, k in lists:
            out[f"{name}_keys"] = pltpu.VMEM((g, self.merge_rows(k), LANES), I32)
            out[f"{name}_ids"] = pltpu.VMEM((g, self.merge_rows(k), LANES), I32)
        out["m_src"] = pltpu.VMEM((self.merge_rows(lists[-1][1]), LANES), I32)
        return out

    def _kind_scratch(self) -> dict[str, Any]:
        g = self.group_block
        if self.kind == "publish":
            return {
                # The candidate mask goes into the group's score buffer
                # (dead after its selection).
                "blocks": pltpu.VMEM((g, self.piece_rows, LANES), I32),
                "cand": pltpu.VMEM((SUB, CAND_BLOCKS), I32),
                "mask_sem": pltpu.SemaphoreType.DMA((2,)),
            }
        if self.kind == "consume":
            return {
                "mask_in": pltpu.VMEM(
                    (self.chunk_slots, g, self.chunk_keys // LANES * SUB, LANES), I32
                ),
                "mask_sem": pltpu.SemaphoreType.DMA((self.chunk_slots,)),
            }
        return {}

    def vmem_bytes(self) -> int:
        total = 0
        for ref in self.scratch().values():
            for item in ref if isinstance(ref, list) else [ref]:
                if not hasattr(item, "shape") or type(item).__name__.startswith(
                    "Semaphore"
                ):
                    continue
                if getattr(item, "memory_space", None) == pltpu.SMEM:
                    continue
                try:
                    total += math.prod(item.shape) * jnp.dtype(item.dtype).itemsize
                except TypeError:
                    continue
        return total

    def out_shapes(self) -> dict[str, jax.ShapeDtypeStruct]:
        shapes = {
            "sel": jax.ShapeDtypeStruct((self.rows, TOPK), I32),
            "meta": jax.ShapeDtypeStruct((self.rows, LANES), I32),
        }
        if self.gather:
            shapes["sel_all"] = jax.ShapeDtypeStruct(
                (self.ranks * self.rows, TOPK), I32
            )
        if self.kind == "publish":
            shapes["candidates"] = jax.ShapeDtypeStruct((self.rows, CAND_BLOCKS), I32)
            shapes["mask"] = jax.ShapeDtypeStruct(
                (self.groups, self.segments * SUB, LANES), I32
            )
        return shapes


@dataclasses.dataclass
class PrefillIndexerRefs:
    """Operands of one call.

    SMEM: ``desc`` [len(fields) * 16] (the window descriptor), ``blocks`` [16 *
    block_columns]. HBM: ``qr`` BF16 [rows, 1280] (normalized Q-A output),
    ``x`` BF16 [rows, 5120] (attention input), ``rope`` FP32 [rows, 64] (cos |
    sin at each row's position), ``wq_b`` FP8 [layers, 1280, 4096],
    ``wq_b_scale`` FP32 [layers, 32, 128] (the column scales as lane rows,
    ``dense.pack_scales``), ``weights_proj`` BF16 [layers, 5120,
    128] (32 used columns), ``key_pool`` the pool's int32 [rows, 128] (a
    ``layered.Banked`` of its banks, or one ref), ``win_key`` int32
    [pages, page rows, 128]. Outputs (HBM): ``sel``, ``meta``.
    """

    desc: Any
    blocks: Any
    qr: Any
    x: Any
    rope: Any
    wq_b: Any
    wq_b_scale: Any
    weights_proj: Any
    key_pool: Any
    win_key: Any
    sel: Any
    meta: Any
    sel_all: Any = None  # gather
    candidates: Any = None  # publish
    mask: Any = None  # publish: out; consume: layer 20's (HBM [groups, ...])


class PrefillIndexer:
    """The phase, callable inside a larger kernel (``rank`` traced)."""

    def __init__(
        self, spec: PrefillIndexerSpec, refs: PrefillIndexerRefs, scratch, rank
    ):
        self.spec, self.refs, self.sc, self.rank = spec, refs, scratch, rank

    def get(self, name: str, k):
        return self.refs.desc[self.spec.fields.index(name) * SLOTS + k]

    def get_r(self, name: str, k):
        return self.get(f"{name}{self.spec.ratio}", k)

    # -- rows -----------------------------------------------------------------

    def _piece_span(self, k):
        """(first row, rows, first position) of piece ``k`` in the rank's
        row space (window rows or decoder-block rows)."""
        if self.spec.decoder:
            return (
                self.get("decoder_offset", k),
                self.get("decoder_length", k),
                self.get("decoder_first", k),
            )
        return self.get("offset", k), self.get("length", k), self.get("start", k)

    def _group_info(self, g):
        """(piece or -1, position of row 0, live rows) of group ``g``."""
        row0 = self.rank * self.spec.rows + g * SUB
        piece, first_pos, live = I32(-1), I32(0), I32(0)
        for k in range(SLOTS):
            first, count, start = self._piece_span(k)
            inside = (row0 >= first) & (row0 < first + count)
            piece = jnp.where(inside, k, piece)
            first_pos = jnp.where(inside, start + row0 - first, first_pos)
            live = jnp.where(inside, jnp.minimum(first + count - row0, SUB), live)
        return piece, first_pos, live

    def _lens(self, first_pos, live):
        """Visible ids per row [8, 128] (lane-broadcast) and the longest."""
        r = self.spec.ratio
        sub = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        lens = jnp.where(sub < live, (first_pos + sub + 1) // r, 0)
        longest = jnp.where(live > 0, (first_pos + live) // r, 0)
        return lens, longest

    # -- queries ----------------------------------------------------------------

    def _query(self, layer):
        spec, refs, sc = self.spec, self.refs, self.sc
        sem = sc["w_sem"]
        copies = (
            pltpu.make_async_copy(refs.wq_b.at[layer], sc["wq"], sem.at[0]),
            pltpu.make_async_copy(refs.wq_b_scale.at[layer], sc["wq_scale"], sem.at[1]),
            pltpu.make_async_copy(refs.weights_proj.at[layer], sc["wp"], sem.at[2]),
        )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        t_rows = spec.tile
        for t in range(spec.rows // t_rows):
            rows = pl.ds(t * t_rows, t_rows)
            ins = (
                pltpu.make_async_copy(refs.qr.at[rows], sc["qr"], sc["in_sem"].at[0]),
                pltpu.make_async_copy(refs.x.at[rows], sc["x"], sc["in_sem"].at[1]),
                pltpu.make_async_copy(
                    refs.rope.at[rows], sc["rope"], sc["in_sem"].at[2]
                ),
            )
            for copy in ins:
                copy.start()
            for copy in ins:
                copy.wait()
            values = sc["qr"][...].astype(F32)
            amax = jnp.max(jnp.abs(values), axis=1, keepdims=True)
            scale = amax / FP8_MAX
            scale = jnp.where(scale == 0, 1.0, scale)
            q = jnp.clip(values / scale, -FP8_MAX, FP8_MAX).astype(FP8)
            acc = dot_f32(q, sc["wq"][...])
            cos, sin = rope_coefficients(sc["rope"][...])
            head_scales = []
            for h in range(HEADS):
                cols = acc[:, h * HEAD_DIM : (h + 1) * HEAD_DIM]
                head = (
                    ((cols * scale) * sc["wq_scale"][h : h + 1, :])
                    .astype(BF16)
                    .astype(F32)
                )
                yh = rotate_tail(head, cos, sin).astype(BF16).astype(F32)
                hmax = jnp.maximum(
                    jnp.max(jnp.abs(yh), axis=-1, keepdims=True), MIN_AMAX
                )
                hs = jnp.exp2(jnp.ceil(jnp.log2(hmax / FP8_MAX)))
                sc["q_stage"][h] = (yh / hs).astype(FP8).astype(F32)
                head_scales.append(hs)
            # Head-major query rows per group: row (g * 32 + h) * 8 + i.
            for gl in range(t_rows // SUB):
                block = sc["q_stage"][:, gl * SUB : (gl + 1) * SUB, :]
                g = t * (t_rows // SUB) + gl
                sc["q8"][pl.ds(g * HEADS * SUB, HEADS * SUB), :] = block.reshape(
                    HEADS * SUB, HEAD_DIM
                ).astype(FP8)
            w = dot_f32(sc["x"][...], sc["wp"][...]).astype(BF16).astype(F32)
            w = w * jnp.float32(HEAD_DIM**-0.5) * jnp.float32(HEADS**-0.5)
            q_scale = jnp.concatenate(
                head_scales + [jnp.ones((t_rows, LANES - HEADS), F32)], axis=1
            )
            sc["weights"][rows, :] = (w * q_scale).astype(BF16).astype(F32)

    # -- pages --------------------------------------------------------------------

    def _page_copy(self, k, page, slot, pg, pb):
        """The DMA of the piece's page ``page`` (pool below ``pg``, else the
        window page) into page slot ``slot``."""
        spec, refs, sc = self.spec, self.refs, self.sc
        dst = sc["pages"].at[slot, pl.ds(0, spec.page_rows)]
        sem = sc["page_sem"].at[slot // spec.chunk_pages]
        block = refs.blocks[
            k * spec.block_columns + jnp.minimum(page, spec.block_columns - 1)
        ]
        pool_row = block * spec.key_stride + spec.key_offset
        win = jnp.maximum(pb + page - pg, 0)
        pool = layered.rows(refs.key_pool, pool_row, spec.page_rows, dst, sem)
        window = pltpu.make_async_copy(
            refs.win_key.at[win, pl.ds(0, spec.page_rows)], dst, sem
        )
        return pool, window, page < pg

    def _mask_copy(self, cs, gi, g, c):
        """Layer 20's mask rows of chunk ``c`` for group ``g`` (consumers)."""
        spec, sc = self.spec, self.sc
        rows = spec.chunk_keys // LANES * SUB
        first = pl.multiple_of(c * rows, SUB)
        return pltpu.make_async_copy(
            self.refs.mask.at[g, pl.ds(first, rows)],
            sc["mask_in"].at[cs, gi],
            sc["mask_sem"].at[cs],
        )

    def _start_chunk(self, k, c, pages, pg, pb, g0, n):
        """Issue chunk ``c``'s page DMAs (pages past ``pages`` re-read page 0,
        so each chunk is ``chunk_pages`` equal DMAs on its semaphore); for
        consumers also the block's layer-20 mask rows of the chunk."""
        spec = self.spec
        cs = lax.rem(c, spec.chunk_slots)
        if spec.kind == "consume":
            for gi in range(spec.group_block):

                @pl.when(gi < n)
                def _(gi=gi):
                    self._mask_copy(cs, gi, g0 + gi, c).start()

        for j in range(spec.chunk_pages):
            page = c * spec.chunk_pages + j
            page = jnp.where(page < pages, page, 0)
            pool, window, from_pool = self._page_copy(
                k, page, cs * spec.chunk_pages + j, pg, pb
            )

            @pl.when(from_pool)
            def _(pool=pool):
                pool.start()

            @pl.when(jnp.logical_not(from_pool))
            def _(window=window):
                window.start()

    def _wait_chunk(self, c, n):
        spec = self.spec
        cs = lax.rem(c, spec.chunk_slots)
        pool, _, _ = self._page_copy(0, 0, cs * spec.chunk_pages, 0, 0)
        for _ in range(spec.chunk_pages):
            pool.wait()
        if spec.kind == "consume":
            for gi in range(spec.group_block):

                @pl.when(gi < n)
                def _(gi=gi):
                    self._mask_copy(cs, gi, 0, 0).wait()

    # -- scoring ----------------------------------------------------------------

    def _wcol(self, gi, g):
        """Lane-broadcast BF16-valued weights of group ``g``'s rows per head."""
        sc = self.sc
        w = sc["weights"][pl.ds(pl.multiple_of(g * SUB, SUB), SUB), :]
        for h in range(HEADS):
            sc["wcol"][gi, h] = jnp.broadcast_to(w[:, h : h + 1], (SUB, LANES))

    def _score_chunk(self, gi, g, c, lens=None):
        """Scores of group ``g`` (block slot ``gi``) over chunk ``c``. Layer
        20 (publish) also writes each 8-key block's maximum over the row's
        visible keys at the block's last column; consumers keep only layer
        20's candidate blocks (others -inf)."""
        spec, sc = self.spec, self.sc
        parts, cp = spec.parts, spec.chunk_pages
        cs = lax.rem(c, spec.chunk_slots)
        lhs = sc["q8"][
            pl.ds(pl.multiple_of(g * HEADS * SUB, HEADS * SUB), HEADS * SUB), :
        ]
        tiles_per_sub = spec.sub_keys // LANES

        def sub(s, carry):
            words, kscales = [], []
            for i in range(tiles_per_sub):
                tile = s * tiles_per_sub + i  # 128-key tile within the chunk
                page = tile // parts
                part = tile - page * parts
                slot = cs * cp + page
                rows = (
                    pl.ds(part, KEY_FIELDS - 1, stride=parts)
                    if parts > 1
                    else pl.ds(0, KEY_FIELDS - 1)
                )
                words.append(sc["pages"][slot, rows, :])
                srow = pl.ds((KEY_FIELDS - 1) * parts + part, 1)
                kscales.append(
                    lax.bitcast_convert_type(sc["pages"][slot, srow, :], F32)
                )
            keys = jnp.concatenate(words, axis=1) if len(words) > 1 else words[0]
            logits = dot_f32(lhs, pltpu.bitcast(keys, FP8))  # [256, sub_keys]
            for i in range(tiles_per_sub):
                cols = slice(i * LANES, (i + 1) * LANES)
                terms = []
                for h in range(HEADS):
                    head_logits = logits[h * SUB : (h + 1) * SUB, cols]
                    relu = jnp.maximum(head_logits.astype(BF16), jnp.bfloat16(0))
                    terms.append(sc["wcol"][gi, h] * relu.astype(F32))
                partial = terms[:4]
                for h in range(4, HEADS):
                    partial[h % 4] = partial[h % 4] + terms[h]
                total = (partial[0] + partial[1]) + (partial[2] + partial[3])
                score = total * kscales[i]
                tiles = spec.chunk_keys // LANES
                v = c * tiles + s * tiles_per_sub + i  # the row's column tile
                local = lax.rem(c, spec.piece_records // spec.chunk_keys) * tiles
                local = local + s * tiles_per_sub + i  # its tile in the piece buffer
                window = pl.ds(pl.multiple_of(local * SUB, SUB), SUB)
                if spec.kind == "consume":
                    in_chunk = pl.ds(
                        pl.multiple_of((s * tiles_per_sub + i) * SUB, SUB), SUB
                    )
                    m = sc["mask_in"][cs, gi, in_chunk, :]
                    for shift in (1, 2, 4):
                        m = m | pltpu.roll(m, LANES - shift, 1)
                    score = jnp.where(m != 0, score, -jnp.inf)
                sc["scores"][gi, window, :] = lax.bitcast_convert_type(score, I32)
                if spec.kind == "publish":
                    lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
                    column = v * LANES + lane
                    peak = jnp.where(column < lens, score, -jnp.inf)
                    for shift in (1, 2, 4):
                        peak = jnp.maximum(peak, pltpu.roll(peak, shift, 1))
                    peak = jnp.where(
                        (lane & (CAND_BLOCK - 1)) == CAND_BLOCK - 1, peak, -jnp.inf
                    )
                    sc["blocks"][gi, window, :] = lax.bitcast_convert_type(peak, I32)
            return carry

        lax.fori_loop(0, spec.chunk_keys // spec.sub_keys, sub, 0)

    # -- outputs ------------------------------------------------------------------

    def _write(self, g, ids, lens, lo):
        refs, sc = self.refs, self.sc
        count = jnp.minimum(lens, TOPK)[:, 0:1]
        below = jnp.sum(((ids >= 0) & (ids < lo)).astype(I32), axis=1, keepdims=True)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        sc["ids"][...] = ids
        sc["meta"][...] = jnp.where(lane == 0, count, jnp.where(lane == 1, below, 0))
        rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
        copies = (
            pltpu.make_async_copy(sc["ids"], refs.sel.at[rows], sc["out_sem"].at[0]),
            pltpu.make_async_copy(sc["meta"], refs.meta.at[rows], sc["out_sem"].at[1]),
        )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    def _short(self, g, lens, lo):
        col = lax.broadcasted_iota(I32, (SUB, TOPK), 1)
        row_lens = jnp.broadcast_to(lens[:, 0:1], (SUB, TOPK))
        self._write(g, jnp.where(col < row_lens, col, -1), lens, lo)

    def _select(self, gi, g, lens, longest, lo):
        sc = self.sc
        nblk = (longest + topk.SCAN_ALIGN - 1) // topk.SCAN_ALIGN
        topk.topk_group(
            sc["scores"].at[gi],
            lens,
            nblk,
            sc["ids"],
            *sc["topk"][:TOPK_SCRATCH],
            k=TOPK,
        )
        self._write(g, sc["ids"][...], lens, lo)

    def _publish(self, gi, g, lens, first_pos, live):
        """Layer 20's candidates of group ``g``: the 2048 best block maxima
        (the newest visible block forced in), as the mask consumers read
        (``mask``, block ``b`` at column ``8b + 7``) and ascending block ids
        (``candidates``, -1 padded)."""
        spec, refs, sc = self.spec, self.refs, self.sc
        blocks = sc["blocks"].at[gi]
        r = spec.ratio
        block_lens = (lens + CAND_BLOCK - 1) // CAND_BLOCK
        ends = block_lens * CAND_BLOCK
        sub = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        longest = I32(0)
        for t in range(SUB):
            visible = jnp.where(t < live, (first_pos + t + 1) // r, 0)
            end = (visible + CAND_BLOCK - 1) // CAND_BLOCK * CAND_BLOCK
            longest = jnp.maximum(longest, end)

            @pl.when(end > 0)
            def _(t=t, end=end):
                column = end - 1
                start = pl.multiple_of(column // LANES * SUB, SUB)
                window = blocks.at[pl.ds(start, SUB), :]
                hit = (sub == t) & (lane == column % LANES)
                window[...] = jnp.where(hit, POS_INF_BITS, window[...])

        nblk = (longest + topk.SCAN_ALIGN - 1) // topk.SCAN_ALIGN
        mask = sc["scores"].at[gi]  # the selection's scores are spent
        topk.topk_group(
            blocks,
            ends,
            nblk,
            sc["cand"],
            *sc["topk"][:TOPK_SCRATCH],
            k=CAND_BLOCKS,
            mask=mask,
        )
        rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
        sc["cand"][...] = sc["cand"][...] >> 3
        copies = (
            pltpu.make_async_copy(mask, refs.mask.at[g], sc["mask_sem"].at[0]),
            pltpu.make_async_copy(
                sc["cand"], refs.candidates.at[rows], sc["mask_sem"].at[1]
            ),
        )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    def _publish_short(self, g, lens):
        """Every visible block is a candidate (at most 2048 of them)."""
        refs, sc = self.refs, self.sc
        block_lens = (lens[:, 0:1] + CAND_BLOCK - 1) // CAND_BLOCK
        col = lax.broadcasted_iota(I32, (SUB, CAND_BLOCKS), 1)
        sc["cand"][...] = jnp.where(col < block_lens, col, -1)
        rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
        copy = pltpu.make_async_copy(
            sc["cand"], refs.candidates.at[rows], sc["mask_sem"].at[1]
        )
        copy.start()
        copy.wait()

    # -- pieces (rows scored and selected piece by piece) ---------------------------

    def _piece_rows_of(self, p):
        rows = self.spec.piece_rows
        return pl.ds(pl.multiple_of(p * rows, SUB), rows)

    def _copy_scanned(self, src, dst, longest):
        """``src``'s 8192-column scans covering ``longest`` columns -> ``dst``."""
        rows = topk.SCAN_ALIGN // LANES * SUB

        def body(b, carry):
            window = pl.ds(pl.multiple_of(b * rows, rows), rows)
            dst[window, :] = src[window, :]
            return carry

        lax.fori_loop(0, (longest + topk.SCAN_ALIGN - 1) // topk.SCAN_ALIGN, body, 0)

    def _block_ends(self, first_pos, live):
        """Each row's visible columns rounded up to whole 8-key blocks [8] (a
        list of scalars) and the longest."""
        r, ends = self.spec.ratio, []
        longest = I32(0)
        for t in range(SUB):
            visible = jnp.where(t < live, (first_pos + t + 1) // r, 0)
            end = (visible + CAND_BLOCK - 1) // CAND_BLOCK * CAND_BLOCK
            ends.append(end)
            longest = jnp.maximum(longest, end)
        return ends, longest

    def _lens_vector(self, values):
        sublane = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        out = jnp.zeros((SUB, LANES), I32)
        for i, v in enumerate(values):
            out = jnp.where(sublane == i, v, out)
        return out

    def _piece_done(self, gi, g, p):
        """After piece ``p``'s last chunk: group ``g``'s top-512 of the piece
        (layer 20: and its top-2048 block maxima) into its lists."""
        spec, sc = self.spec, self.sc
        cols = spec.piece_records
        _, pos, live = self._group_info(g)
        lens, longest = self._lens(pos, live)
        lens_p = jnp.clip(lens - p * cols, 0, cols)
        long_p = jnp.clip(longest - p * cols, 0, cols)
        scores = sc["scores"].at[gi]

        @pl.when(long_p > 0)
        def _():
            self._copy_scanned(scores, sc["copy"], long_p)
            topk.topk_group(
                scores,
                lens_p,
                (long_p + topk.SCAN_ALIGN - 1) // topk.SCAN_ALIGN,
                sc["ids"],
                *sc["topk"][:TOPK_SCRATCH],
                k=TOPK,
                values=(sc["copy"], sc["vals"], sc["topk"][TOPK_SCRATCH]),
            )
            self._list_store("m", gi, p, sc["ids"][...], sc["vals"][:, :TOPK], TOPK)

        @pl.when(long_p == 0)
        def _():
            none = jnp.full((SUB, TOPK), -1, I32)
            self._list_store("m", gi, p, none, none, TOPK)

        if spec.kind == "publish":
            self._piece_blocks(gi, g, p, pos, live)

    def _piece_blocks(self, gi, g, p, first_pos, live):
        """Layer 20, piece ``p``: the newest block forced in, the block maxima
        staged in the group's HBM mask rows (the mask pass reads them back),
        their top-2048 into the lists."""
        spec, refs, sc = self.spec, self.refs, self.sc
        cols = spec.piece_records
        blocks = sc["blocks"].at[gi]
        sub = lax.broadcasted_iota(I32, (SUB, LANES), 0)
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        ends, longest = self._block_ends(first_pos, live)
        for t, end in enumerate(ends):
            column = end - 1 - p * cols  # the newest block's last column

            @pl.when((end > 0) & (column >= 0) & (column < cols))
            def _(t=t, column=column):
                start = pl.multiple_of(column // LANES * SUB, SUB)
                window = blocks.at[pl.ds(start, SUB), :]
                hit = (sub == t) & (lane == column % LANES)
                window[...] = jnp.where(hit, POS_INF_BITS, window[...])

        long_p = jnp.clip(longest - p * cols, 0, cols)
        ends_p = jnp.clip(self._lens_vector(ends) - p * cols, 0, cols)
        self._copy_scanned(blocks, sc["copy"], long_p)
        stage = pltpu.make_async_copy(
            sc["copy"], refs.mask.at[g, self._piece_rows_of(p)], sc["mask_sem"].at[0]
        )
        stage.start()

        @pl.when(long_p > 0)
        def _():
            topk.topk_group(
                blocks,
                ends_p,
                (long_p + topk.SCAN_ALIGN - 1) // topk.SCAN_ALIGN,
                sc["cand"],
                *sc["topk"][:TOPK_SCRATCH],
                k=CAND_BLOCKS,
                values=(sc["copy"], sc["vals"], sc["topk"][TOPK_SCRATCH]),
            )
            self._list_store("m2", gi, p, sc["cand"][...], sc["vals"][...], CAND_BLOCKS)

        @pl.when(long_p == 0)
        def _():
            none = jnp.full((SUB, CAND_BLOCKS), -1, I32)
            self._list_store("m2", gi, p, none, none, CAND_BLOCKS)

        stage.wait()

    def _list_store(self, name, gi, p, cols, keys, k):
        """Piece ``p``'s list (ascending piece columns ``cols`` [8, k], -1
        suffix, their score bits ``keys``) into slot ``p`` of group slot
        ``gi``'s lists as row columns; -1 entries get -inf keys (never
        selected)."""
        sc = self.sc
        none = cols < 0
        bits = jnp.where(none, NEG_INF_BITS, keys)
        ids = jnp.where(none, -1, cols + p * self.spec.piece_records)
        tiles = k // LANES
        for w in range(tiles):
            rows = pl.ds(pl.multiple_of((p * tiles + w) * SUB, SUB), SUB)
            sc[f"{name}_keys"][gi, rows, :] = bits[:, w * LANES : (w + 1) * LANES]
            sc[f"{name}_ids"][gi, rows, :] = ids[:, w * LANES : (w + 1) * LANES]

    def _merge(self, name, gi, k, used, out):
        """The top-``k`` of group slot ``gi``'s first ``used`` piece lists:
        (row columns [8, k] ascending, -1 suffix; their score bits). The lists
        ascend column by column piece after piece, so the top-k's lowest-slot
        tie rule is the lowest-column rule: exactly the whole row's top-k."""
        spec, sc = self.spec, self.sc
        rows_k = spec.merge_rows(k)
        keys, idents = sc[f"{name}_keys"].at[gi], sc[f"{name}_ids"].at[gi]
        src = sc["m_src"].at[pl.ds(0, rows_k)]
        src[...] = keys[...]
        columns = used * k
        topk.topk_group(
            keys,
            jnp.full((SUB, LANES), columns, I32),
            (columns + topk.SCAN_ALIGN - 1) // topk.SCAN_ALIGN,
            out,
            *sc["topk"][:TOPK_SCRATCH],
            k=k,
            values=(src, sc["vals"], sc["topk"][TOPK_SCRATCH]),
        )
        slots = out[...]
        ids = self._lookup(idents, columns // LANES, slots)
        return jnp.where(slots < 0, -1, ids), sc["vals"][:, :k]

    def _lookup(self, ref, nsrc, slots):
        """``ref``'s values at ``slots`` per row (``ref`` rows of [8, 128]
        vregs, vreg ``v`` = slots 128v .. 128v + 127; -1 -> slot 0)."""
        out = []
        for o in range(slots.shape[1] // LANES):
            c = jnp.maximum(slots[:, o * LANES : (o + 1) * LANES], 0)
            hi, lo = c >> 7, c & (LANES - 1)

            def body(v, acc, hi=hi, lo=lo):
                vreg = ref[pl.ds(pl.multiple_of(v * SUB, SUB), SUB), :]
                vals = jnp.take_along_axis(vreg, lo, axis=1, mode="promise_in_bounds")
                return jnp.where(hi == v, vals, acc)

            out.append(lax.fori_loop(0, nsrc, body, jnp.zeros((SUB, LANES), I32)))
        return jnp.concatenate(out, axis=1) if len(out) > 1 else out[0]

    def _merge_select(self, gi, g, lens, used, lo):
        ids, _ = self._merge("m", gi, TOPK, used, self.sc["ids"])
        self._write(g, ids, lens, lo)

    def _merge_publish(self, gi, g, first_pos, live, used):
        """Layer 20 after the pieces: the merged top-2048 block maxima, the
        mask from its threshold over the staged maxima (piece by piece, in
        the group's score buffer, spent), the candidates."""
        spec, refs, sc = self.spec, self.refs, self.sc
        cols, keys = self._merge("m2", gi, CAND_BLOCKS, used, sc["cand"])
        # The selection's smallest key T and the last column holding it: the
        # members are the keys above T and the keys equal to T up to it.
        valid = cols >= 0
        key = topk.monotone_key(keys)
        t = jnp.min(jnp.where(valid, key, topk.INT_MAX), axis=1, keepdims=True)
        cut = jnp.max(jnp.where(valid & (key == t), cols, -1), axis=1, keepdims=True)
        ends, longest = self._block_ends(first_pos, live)
        ends_v = self._lens_vector(ends)
        piece = spec.piece_records
        lane = lax.broadcasted_iota(I32, (SUB, LANES), 1)
        block_end = (lane & (CAND_BLOCK - 1)) == CAND_BLOCK - 1
        mask = sc["scores"].at[gi]

        def one(p, carry):
            rows = self._piece_rows_of(p)
            stage = pltpu.make_async_copy(
                refs.mask.at[g, rows], sc["copy"], sc["mask_sem"].at[0]
            )
            stage.start()
            stage.wait()
            rel = jnp.clip(longest - p * piece, 0, piece)
            scans = (
                (rel + topk.SCAN_ALIGN - 1)
                // topk.SCAN_ALIGN
                * (topk.SCAN_ALIGN // LANES)
            )

            def member(v, c):
                window = pl.ds(pl.multiple_of(v * SUB, SUB), SUB)
                key = topk.monotone_key(sc["copy"][window, :])
                col = p * piece + v * LANES + lane
                sel = (key > t) | ((key == t) & (col <= cut))
                mask[window, :] = (block_end & (col < ends_v) & sel).astype(I32)
                return c

            lax.fori_loop(0, scans, member, 0)
            out = pltpu.make_async_copy(
                mask, refs.mask.at[g, rows], sc["mask_sem"].at[0]
            )
            out.start()
            out.wait()
            return carry

        lax.fori_loop(0, used, one, 0)
        rows = pl.ds(pl.multiple_of(g * SUB, SUB), SUB)
        sc["cand"][...] = jnp.where(cols < 0, -1, cols >> 3)
        copy = pltpu.make_async_copy(
            sc["cand"], refs.candidates.at[rows], sc["mask_sem"].at[1]
        )
        copy.start()
        copy.wait()

    # -- the phase ------------------------------------------------------------------

    def __call__(self, layer):
        spec = self.spec
        self._query(layer)
        gb = spec.group_block

        def block(g0):
            """Groups ``g0 ..`` of one piece (up to ``group_block``): their
            selections; returns the next block's first group."""
            k, pos0, live0 = self._group_info(g0)
            n = I32(1)
            for j in range(1, gb):
                kj, _, livej = self._group_info(jnp.minimum(g0 + j, spec.groups - 1))
                same = (
                    (g0 + j < spec.groups)
                    & (kj == k)
                    & (k >= 0)
                    & (n == j)
                    & (livej > 0)
                )
                n = n + same.astype(I32)
            kk = jnp.maximum(k, 0)
            lo = self.get_r("lo", kk)
            pg, pb = self.get_r("pg", kk), self.get_r("pb", kk)
            _, last_pos, last_live = self._group_info(g0 + n - 1)
            _, longest = self._lens(last_pos, last_live)
            longest = jnp.where(k >= 0, longest, 0)
            lo_v = jnp.broadcast_to(lo, (SUB, TOPK))

            @pl.when(longest <= TOPK)
            def _():
                for gi in range(gb):

                    @pl.when(gi < n)
                    def _(gi=gi):
                        _, pos, live = self._group_info(g0 + gi)
                        lens, _ = self._lens(pos, live)
                        self._short(g0 + gi, lens, lo_v)
                        if spec.kind == "publish":
                            self._publish_short(g0 + gi, lens)

            @pl.when(longest > TOPK)
            def _():
                pages = (longest + spec.page_ids - 1) // spec.page_ids
                chunks = (pages + spec.chunk_pages - 1) // spec.chunk_pages
                for gi in range(gb):

                    @pl.when(gi < n)
                    def _(gi=gi):
                        self._wcol(gi, g0 + gi)

                for c in range(spec.chunk_slots):

                    @pl.when(c < chunks)
                    def _(c=c):
                        self._start_chunk(kk, c, pages, pg, pb, g0, n)

                group_lens = []
                for gi in range(gb):
                    _, pos, live = self._group_info(
                        jnp.minimum(g0 + gi, spec.groups - 1)
                    )
                    group_lens.append(self._lens(pos, live)[0])

                per_piece = spec.piece_records // spec.chunk_keys

                def chunk(c, carry):
                    self._wait_chunk(c, n)
                    for gi in range(gb):

                        @pl.when(gi < n)
                        def _(gi=gi):
                            self._score_chunk(gi, g0 + gi, c, group_lens[gi])

                    @pl.when(c + spec.chunk_slots < chunks)
                    def _():
                        self._start_chunk(
                            kk, c + spec.chunk_slots, pages, pg, pb, g0, n
                        )

                    if spec.pieces > 1:
                        # After a piece's last chunk: its lists.
                        @pl.when(
                            (lax.rem(c, per_piece) == per_piece - 1) | (c == chunks - 1)
                        )
                        def _():
                            for gi in range(gb):

                                @pl.when(gi < n)
                                def _(gi=gi):
                                    self._piece_done(gi, g0 + gi, c // per_piece)

                    return carry

                lax.fori_loop(0, chunks, chunk, 0)
                used = (chunks + per_piece - 1) // per_piece
                for gi in range(gb):

                    @pl.when(gi < n)
                    def _(gi=gi):
                        _, pos, live = self._group_info(g0 + gi)
                        lens, glong = self._lens(pos, live)
                        if spec.pieces == 1:
                            self._select(gi, g0 + gi, lens, glong, lo_v)
                            if spec.kind == "publish":
                                self._publish(gi, g0 + gi, lens, pos, live)
                        else:
                            self._merge_select(gi, g0 + gi, lens, used, lo_v)
                            if spec.kind == "publish":
                                self._merge_publish(gi, g0 + gi, pos, live, used)

            return g0 + n

        lax.while_loop(lambda g0: g0 < spec.groups, block, I32(0))
        if spec.gather:
            self._gather()

    def _gather(self):
        """``sel`` (this rank's rows) into every rank's ``sel_all`` at rows
        ``rank * rows``: one local and 7 remote DMAs, then the 7 peers'."""
        spec, refs, sc = self.spec, self.refs, self.sc
        own = pl.ds(pl.multiple_of(self.rank * spec.rows, SUB), spec.rows)
        local = pltpu.make_async_copy(
            refs.sel, refs.sel_all.at[own], sc["out_sem"].at[0]
        )
        local.start()
        copies = [
            pltpu.make_async_remote_copy(
                src_ref=refs.sel,
                dst_ref=refs.sel_all.at[own],
                send_sem=sc["gather_sem"].at[0],
                recv_sem=sc["gather_sem"].at[1],
                device_id=(self.rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for offset in range(1, spec.ranks)
        ]
        for copy in copies:
            copy.start()
        local.wait()
        for copy in copies:
            copy.wait_recv()
        for copy in copies:
            copy.wait_send()


# -- standalone wrapper ---------------------------------------------------------


def prefill_indexer_call(mesh, spec: PrefillIndexerSpec, *, interpret=None):
    """``f(ctl, desc, blocks, qr, x, rope, wq_b, wq_b_scale, weights_proj,
    *banks, win_key[, mask])`` over the host mesh (``banks``: the pool's
    ``max(1, len(spec.bank_rows))`` int32 [rows, 128] banks): ``ctl`` int32 [2] =
    (iterations, first layer), iteration ``i`` running layer ``(first + i) %
    layers`` of the stacked per-layer weights (``wq_b`` etc. ``[layers,
    ...]``); ``qr``, ``x``, ``rope`` [ranks * rows, ...] sharded by rank;
    ``win_key`` [ranks * pages, ...] (each rank's copy); consumers' ``mask``
    (layer 20's, by rank); the rest replicated. Returns the outputs stacked by
    rank (the last iteration's)."""
    (axis,) = mesh.axis_names
    scratch = spec.scratch()
    names = list(scratch)
    flat, sizes = [], []
    for name in names:
        entry = scratch[name]
        entries = entry if isinstance(entry, list) else [entry]
        flat.extend(entries)
        sizes.append(len(entries) if isinstance(entry, list) else 0)

    outs = list(spec.out_shapes())
    nb = max(1, len(spec.bank_rows))

    def kernel(ctl, *args):
        desc, blocks, qr, x, rope, wq_b, wq_s, wp = args[:8]
        banks, (win_key, *rest) = args[8 : 8 + nb], args[8 + nb :]
        key_pool = banks[0] if nb == 1 else layered.Banked(tuple(banks), spec.bank_rows)
        mask_in = None
        if spec.kind == "consume":
            mask_in, rest = rest[0], rest[1:]
        out_refs = dict(zip(outs, rest[: len(outs)]))
        rest = rest[len(outs) :]
        sel, meta = out_refs["sel"], out_refs["meta"]
        sc, i = {}, 0
        for name, size in zip(names, sizes):
            if size:
                sc[name] = list(rest[i : i + size])
                i += size
            else:
                sc[name] = rest[i]
                i += 1
        refs = PrefillIndexerRefs(
            desc=desc,
            blocks=blocks,
            qr=qr,
            x=x,
            rope=rope,
            wq_b=wq_b,
            wq_b_scale=wq_s,
            weights_proj=wp,
            key_pool=key_pool,
            win_key=win_key,
            sel=sel,
            meta=meta,
            sel_all=out_refs.get("sel_all"),
            candidates=out_refs.get("candidates"),
            mask=out_refs.get("mask") if spec.kind == "publish" else mask_in,
        )
        rank = lax.axis_index(axis)
        phase = PrefillIndexer(spec, refs, sc, rank)
        layers = wq_b.shape[0]

        @pl.loop(0, ctl[0])
        def _(i):
            if spec.gather:  # every rank in the kernel and past its last gather
                collectives.barrier(rank, spec.ranks)
            phase(lax.rem(ctl[1] + i, layers))

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(spec.out_shapes().values()),
        in_specs=[smem] * 3 + [hbm] * (7 + nb + int(spec.kind == "consume")),
        out_specs=tuple(hbm for _ in outs),
        scratch_shapes=flat,
        compiler_params=prefill_build.compiler_params(
            vmem_limit_bytes=VMEM_LIMIT,
            disable_bounds_checks=True,
            collective_id=collectives.COLLECTIVE_ID if spec.gather else None,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_prefill_indexer_r{spec.ratio}",
    )
    parts = (P(), P(), P(axis), P(axis), P(axis), P(), P(), P(), *[P()] * nb, P(axis))
    if spec.kind == "consume":
        parts = (*parts, P(axis))  # each rank's layer-20 mask of its rows
    parts = (P(), *parts)
    return prefill_build.jit(
        jax.shard_map(
            call,
            mesh=mesh,
            in_specs=parts,
            out_specs=tuple(P(axis) for _ in outs),
            check_vma=False,
        )
    )
