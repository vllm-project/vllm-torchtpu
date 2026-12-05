# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention projections of the prefill encoder on one rank's own rows.

Layout ``own`` (every rank runs all 64 heads of its stripe of the window, full
weights): the rows live in HBM and stream through VMEM in row tiles, under
weight-stationary loops (each weight chunk is read once per call and every
row tile is multiplied by it while it is resident):

* :class:`QaKv`: ``x`` [rows, 5120] BF16 (HBM) -> ``[qr | kv] = x @
  fused_wqa_wkv`` (the whole weight resident), the two RMSNorms and the SWA
  RoPE of ``kv``: ``qr`` BF16 to HBM (the indexer's input), its FP8 rows for
  Q-B (VMEM), the SWA rows ``kv`` (BF16 values in FP32, VMEM);
* :class:`QB`: ``q = qr @ wq_b`` of all 64 heads in column chunks of
  ``qb_chunk`` (head pairs), RoPE on each head's last 64 lanes, to HBM ``q``
  [rows, 64, 512] BF16 (written as head-pair words, as the stock kernel);
* :class:`OutProj`: ``wo_a`` per group (each group weight resident in turn,
  the attention rows of its 8 heads streamed from HBM), ``y`` BF16 to HBM
  with the row maxima of the whole 8192-wide row kept in VMEM, then ``wo_b``
  over K = 8192 with the row quantized once (VMEM-resident FP8 rows) and the
  weight streamed in column chunks, BF16 out to HBM.

Numerics are the stock prefill's fused kernels': ``qa_rope`` (rows ``amax /
448`` in FP32, product times row and column scale rounded to BF16, vLLM's
native RMSNorm, interleaved RoPE rounded to BF16), ``qb_rope`` (the same row
quantization of ``qr``), the fused output projection (``wo_a`` group rows
with the BF16 inverse scale, ``wo_b`` rows over the whole 8192 with an FP32
scale ``amax * (1 / 448)``). Rows are independent and every output column is
one MXU accumulation over the whole contraction, so the row tiling does not
change any bit.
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

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    attn_input,
    dense,
    mhc,
    prefill_build,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import dot_f32, round_up

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
U32 = jnp.uint32
LANES = 128
HIDDEN = 5120
Q_LORA = 1280
HEAD_DIM = 512
HEADS = 64
QA_WIDTH = Q_LORA + HEAD_DIM  # 1792
GROUPS = 8
GROUP_HEADS = HEADS // GROUPS
GROUP_IN = GROUP_HEADS * HEAD_DIM  # 4096
O_LORA = 1024
WB_K = GROUPS * O_LORA  # 8192
EPS = 1e-20
FP8_ROWS = 32  # FP8 sublane tile: row offsets of FP8 refs are multiples
BLOCK = 64  # rows of an elementwise epilogue at a time
QA_CHUNKS = QA_WIDTH // 256  # DMAs of the resident Q-A|KV-A weight
VMEM_LIMIT = 62 << 20


def _vmem_bytes(scratch: dict) -> int:
    total = 0
    for name, ref in scratch.items():
        if name.endswith("_sem"):
            continue
        shape = list(ref.shape)
        itemsize = jnp.dtype(ref.dtype).itemsize
        if len(shape) >= 2:
            shape[-2] = round_up(shape[-2], 32 // itemsize)
            shape[-1] = round_up(shape[-1], LANES)
        total += math.prod(shape) * itemsize
    return total


@dataclasses.dataclass(frozen=True)
class ProjSpec:
    """The projections of ``rows`` rows (a multiple of 32), multiplied
    ``tile`` rows at a time under each resident weight chunk, for ``heads``
    heads: all 64 (layout ``own``: the fused output projection, wo_b over
    K = 8192) or a TP8 shard of 8 (one wo_a group; wo_b over its 1024 rows
    as the stock TP8 linear: rows quantized ``amax / 448`` over those 1024,
    ``wb_quant="divide"``, and an FP32 partial, ``wb_out=F32``)."""

    rows: int
    tile: int = 256
    big_tile: int = 512  # rows per product of Q-B and wo_b (LHS resident)
    qb_chunk: int = 2048  # Q-B output columns per weight chunk (4 heads)
    qb_depth: int = 3
    wb_chunk: int = 512  # wo_b output columns per weight chunk
    wb_depth: int = 3
    eps: float = EPS
    heads: int = HEADS
    wb_quant: str = "reciprocal"  # wo_b row scale: dense.row_scale's form
    wb_out: Any = BF16  # wo_b output: BF16, or the FP32 partial of a shard

    def __post_init__(self):
        if self.rows % FP8_ROWS:
            raise ValueError("rows must be a multiple of 32 (FP8 row tiles)")
        if self.rows_per_tile % FP8_ROWS or self.rows % self.rows_per_tile:
            raise ValueError("the row tile must divide rows in whole FP8 tiles")
        if self.qa_rows % FP8_ROWS or self.rows % self.qa_rows:
            raise ValueError("Q-A needs two or more whole FP8 row tiles")
        if self.heads % GROUP_HEADS or not 0 < self.heads <= HEADS:
            raise ValueError("heads must be whole wo_a groups of 8")
        if self.qb_width % self.qb_chunk or self.qb_chunk % (2 * HEAD_DIM):
            raise ValueError("qb_chunk must be whole head pairs dividing the Q-B width")
        if HIDDEN % self.wb_chunk or self.wb_chunk % LANES:
            raise ValueError("wb_chunk must be lane tiles dividing 5120")

    @property
    def qb_width(self) -> int:
        return self.heads * HEAD_DIM

    @property
    def groups(self) -> int:
        return self.heads // GROUP_HEADS

    @property
    def wb_k(self) -> int:
        return self.groups * O_LORA

    @property
    def rows_per_tile(self) -> int:
        return min(self.tile, self.rows)

    @property
    def qa_rows(self) -> int:
        """Rows of one Q-A|KV product: at most half the rows, so the norms of
        a tile read the product an earlier loop step stored. In one tile
        Mosaic forwards the product into the norms, whose FP32 mean squares
        then round differently: the stock ``qa_rope`` does so in calls of at
        most one token block, but not in its window calls."""
        return min(self.rows_per_tile, self.rows // 2)

    @property
    def qa_tiles(self) -> int:
        return self.rows // self.qa_rows

    @property
    def tiles(self) -> int:
        return self.rows // self.rows_per_tile

    @property
    def big_rows(self) -> int:
        """Rows per product of the phases whose LHS is resident."""
        return min(self.big_tile, self.rows)

    @property
    def big_tiles(self) -> int:
        return self.rows // self.big_rows

    @property
    def qb_chunks(self) -> int:
        return self.qb_width // self.qb_chunk

    @property
    def qb_pairs(self) -> int:
        """Head pairs per Q-B chunk."""
        return self.qb_chunk // (2 * HEAD_DIM)

    @property
    def wb_chunks(self) -> int:
        return HIDDEN // self.wb_chunk

    # -- scratch --------------------------------------------------------------

    def persistent(self) -> dict[str, Any]:
        """Activations that cross phases (the caller holds them): Q-B's FP8
        rows of ``qr`` and their row factors, the SWA rows, wo_b's row
        maxima."""
        rows = self.rows
        return {
            "qrq": pltpu.VMEM((rows, Q_LORA), FP8),
            "qrf": pltpu.VMEM((rows, 1), F32),
            "kv": pltpu.VMEM((rows, HEAD_DIM), F32),
            "ymax": pltpu.VMEM((rows, 1), F32),
            # RoPE lanes of the rows (built by Q-A|KV, read by Q-B).
            "cos": pltpu.VMEM((rows, LANES), F32),
            "sin": pltpu.VMEM((rows, LANES), F32),
        }

    def qa_scratch(self) -> dict[str, Any]:
        t = self.qa_rows
        return {
            "w": pltpu.VMEM((HIDDEN, QA_WIDTH), FP8),
            "w_sem": pltpu.SemaphoreType.DMA((QA_CHUNKS,)),
            "s": pltpu.VMEM((QA_WIDTH // LANES, LANES), F32),
            "g": pltpu.VMEM((1, QA_WIDTH), F32),
            "sg_sem": pltpu.SemaphoreType.DMA((2,)),
            "x": pltpu.VMEM((2, t, HIDDEN), BF16),
            "x_sem": pltpu.SemaphoreType.DMA((2,)),
            "lhs": pltpu.VMEM((2, t, HIDDEN), FP8),
            "rf": pltpu.VMEM((2, t, 1), F32),
            "proj": pltpu.VMEM((2, t, QA_WIDTH), F32),
            "qr": pltpu.VMEM((2, t, Q_LORA), BF16),
            "qr_sem": pltpu.SemaphoreType.DMA((2,)),
        }

    def qb_scratch(self) -> dict[str, Any]:
        t = self.rows_per_tile
        return {
            "ring": pltpu.VMEM((self.qb_depth, Q_LORA, self.qb_chunk), FP8),
            "ring_sem": pltpu.SemaphoreType.DMA((self.qb_depth,)),
            "s": pltpu.VMEM((self.qb_width // LANES, LANES), F32),
            "s_sem": pltpu.SemaphoreType.DMA((1,)),
            "out": pltpu.VMEM((2, self.qb_pairs, t, HEAD_DIM), U32),
            "out_sem": pltpu.SemaphoreType.DMA((2, self.qb_pairs)),
        }

    def wa_scratch(self) -> dict[str, Any]:
        t = self.rows_per_tile
        return {
            "ring": pltpu.VMEM((min(2, self.groups), GROUP_IN, O_LORA), FP8),
            "ring_sem": pltpu.SemaphoreType.DMA((2,)),
            "s": pltpu.VMEM((self.wb_k // LANES, LANES), F32),
            "s_sem": pltpu.SemaphoreType.DMA((1,)),
            "o": pltpu.VMEM((2, t, GROUP_HEADS, HEAD_DIM), BF16),
            "o_sem": pltpu.SemaphoreType.DMA((2,)),
            "lhs": pltpu.VMEM((2, t, GROUP_IN), FP8),
            "rf": pltpu.VMEM((2, t, 1), F32),
            "acc": pltpu.VMEM((2, t, O_LORA), F32),
            "y": pltpu.VMEM((2, t, O_LORA), BF16),
            "y_sem": pltpu.SemaphoreType.DMA((2,)),
        }

    def wb_scratch(self) -> dict[str, Any]:
        t = self.big_rows
        return {
            "ring": pltpu.VMEM((self.wb_depth, self.wb_k, self.wb_chunk), FP8),
            "ring_sem": pltpu.SemaphoreType.DMA((self.wb_depth,)),
            "s": pltpu.VMEM((HIDDEN // LANES, LANES), F32),
            "s_sem": pltpu.SemaphoreType.DMA((1,)),
            "yq": pltpu.VMEM((self.rows, self.wb_k), FP8),
            "yf": pltpu.VMEM((self.rows, 1), F32),
            "y": pltpu.VMEM((2, self.rows_per_tile, self.wb_k), BF16),
            "y_sem": pltpu.SemaphoreType.DMA((2,)),
            "out": pltpu.VMEM((2, t, self.wb_chunk), self.wb_out),
            "out_sem": pltpu.SemaphoreType.DMA((2,)),
            "acc": pltpu.VMEM((2, t, self.wb_chunk), F32),
        }

    def vmem_bytes(self) -> dict[str, int]:
        return {
            "persistent": _vmem_bytes(self.persistent()),
            "qa": _vmem_bytes(self.qa_scratch()),
            "qb": _vmem_bytes(self.qb_scratch()),
            "wa": _vmem_bytes(self.wa_scratch()),
            "wb": _vmem_bytes(self.wb_scratch()),
        }


def _tile_rows(t, size: int):
    return pl.ds(pl.multiple_of(t * size, size), size)


def _column_scales(scales_ref, first_col: int | jax.Array, columns: int):
    """FP32 ``[1, columns]`` from a ``[n / 128, 128]`` scale block (static
    or traced first column, a multiple of 128)."""
    if isinstance(first_col, int):
        first = first_col // LANES
        return jnp.concatenate(
            [scales_ref[first + j : first + j + 1, :] for j in range(columns // LANES)],
            axis=1,
        )
    first = first_col // LANES
    return jnp.concatenate(
        [scales_ref[pl.ds(first + j, 1), :] for j in range(columns // LANES)], axis=1
    )


def _pipeline(total: int, hooks, dot, epi) -> None:
    """Steps ``0 .. total - 1`` of a product loop, software-pipelined: step
    ``j`` runs ``hooks(j)`` (DMA waits and starts; may branch), then
    ``dot(j, slot)`` and ``epi(j - 1, 1 - slot)`` in one branch-free block,
    so the vector work finishing step ``j - 1`` can issue beside step ``j``'s
    MXU work. Slots alternate and are static (steps go in pairs)."""
    hooks(jnp.int32(0))
    dot(jnp.int32(0), 0)
    pairs = (total - 1) // 2
    if pairs:

        @pl.loop(0, pairs)
        def _(k):
            for q in range(2):
                j = 1 + 2 * k + q
                slot = (1 + q) % 2
                hooks(j)
                dot(j, slot)
                epi(j - 1, 1 - slot)

    for j in range(1 + 2 * pairs, total):
        hooks(jnp.int32(j))
        dot(jnp.int32(j), j % 2)
        epi(jnp.int32(j - 1), (j - 1) % 2)
    epi(jnp.int32(total - 1), (total - 1) % 2)


# -- Q-A|KV-A, norms, SWA RoPE ---------------------------------------------------


class QaKv:
    """The resident fused Q-A|KV-A product of ``spec`` over the HBM weights
    ``w`` [layers, 5120, 1792] FP8, ``s`` [layers, 14, 128] FP32 (column
    scales, :func:`dense.pack_scales`) and ``g`` [layers, 1, 1792] FP32 (the
    BF16 RMSNorm weights of qr | kv), scratch ``refs``
    (:meth:`ProjSpec.qa_scratch`)."""

    def __init__(self, spec: ProjSpec, weights: dict, refs: dict):
        self.spec, self.w, self.refs = spec, weights, refs

    def _w_copy(self, layer, c):
        cols = pl.ds(c * 256, 256)
        return pltpu.make_async_copy(
            self.w["qa_w"].at[layer, :, cols],
            self.refs["w"].at[:, cols],
            self.refs["w_sem"].at[c],
        )

    def _sg_copies(self, layer):
        refs = self.refs
        return (
            pltpu.make_async_copy(
                self.w["qa_s"].at[layer], refs["s"], refs["sg_sem"].at[0]
            ),
            pltpu.make_async_copy(
                self.w["qa_g"].at[layer], refs["g"], refs["sg_sem"].at[1]
            ),
        )

    def start(self, layer) -> None:
        """Issue the layer's weight (a prefetch the caller places early)."""
        for copy in self._sg_copies(layer):
            copy.start()
        for c in range(QA_CHUNKS):
            self._w_copy(layer, c).start(priority=1)

    def wait_started(self, layer) -> None:
        for copy in self._sg_copies(layer):
            copy.wait()
        for c in range(QA_CHUNKS):
            self._w_copy(layer, c).wait()

    def __call__(self, x_hbm, layer, rope_rows, qr_hbm, persistent) -> None:
        """``x_hbm`` [rows, 5120] BF16 -> ``qr_hbm`` [rows, 1280] BF16 (HBM),
        ``persistent["qrq"/"qrf"]`` (Q-B's FP8 rows and row factors) and
        ``persistent["kv"]`` [rows, 512] FP32 (the rotated SWA rows, BF16
        values). ``rope_rows`` [rows, 64] FP32 (VMEM ref): the layer's
        ``[cos | sin]`` rows at the row positions. Expects :meth:`start`."""
        spec, refs = self.spec, self.refs
        t = spec.qa_rows

        def x_copy(i, slot):
            return pltpu.make_async_copy(
                x_hbm.at[_tile_rows(i, t)], refs["x"].at[slot], refs["x_sem"].at[slot]
            )

        def qr_copy(i, slot):
            return pltpu.make_async_copy(
                refs["qr"].at[slot],
                qr_hbm.at[_tile_rows(i, t)],
                refs["qr_sem"].at[slot],
            )

        tiles = spec.qa_tiles

        def quantize(i):
            """x rows of tile ``i`` (in ``x[i % 2]``) to ``lhs[i % 2]``."""
            slot = lax.rem(i, 2)
            blk = math.gcd(BLOCK, t)
            for b in range(0, t, blk):
                rows = pl.ds(b, blk)
                q, factor = dense.quantize_rows(refs["x"][slot, rows], "divide")
                refs["lhs"][slot, rows] = q
                refs["rf"][slot, rows] = factor

        def epilogue(i, gamma):
            """Norms, RoPE and Q-B's row quantization of tile ``i``'s
            product (in ``proj[i % 2]``)."""
            slot = lax.rem(i, 2)

            @pl.when(i >= 2)
            def _():
                qr_copy(i - 2, slot).wait()

            base = pl.multiple_of(i * t, t)
            blk = math.gcd(BLOCK, t)
            for b in range(0, t, blk):
                rows = pl.ds(b, blk)
                own = pl.ds(base + b, blk)
                values = refs["proj"][slot, rows]
                qr = attn_input.native_rms_norm(
                    values[:, :Q_LORA], gamma[:, :Q_LORA], spec.eps
                )
                refs["qr"][slot, rows] = qr
                q, factor = dense.quantize_rows(qr, "divide")
                persistent["qrq"][own] = q
                persistent["qrf"][own] = factor
                kv = attn_input.native_rms_norm(
                    values[:, Q_LORA:], gamma[:, Q_LORA:], spec.eps
                )
                cos, sin = attn_input.rope_coefficients(rope_rows[own])
                persistent["cos"][own] = cos
                persistent["sin"][own] = sin
                tail = attn_input.rotate_tail(kv[:, HEAD_DIM - LANES :], cos, sin)
                persistent["kv"][own] = jnp.concatenate(
                    (kv[:, : HEAD_DIM - LANES].astype(F32), tail.astype(F32)), axis=1
                )
            qr_copy(i, slot).start()

        x_copy(0, 0).start()
        x_copy(1, 1).start()
        x_copy(0, 0).wait()
        quantize(jnp.int32(0))
        self.wait_started(layer)
        gamma = refs["g"][...]

        # Step i multiplies tile i while the vector units quantize tile i + 1
        # and finish tile i - 1.
        @pl.loop(0, tiles)
        def _(i):
            slot = lax.rem(i, 2)

            @pl.when(i + 1 < tiles)
            def _():
                x_copy(i + 1, 1 - slot).wait()
                quantize(i + 1)

                @pl.when(i + 2 < tiles)
                def _():
                    x_copy(i + 2, slot).start()

            acc = dot_f32(refs["lhs"][slot], refs["w"][...])
            refs["proj"][slot] = (
                ((acc * refs["rf"][slot]) * _column_scales(refs["s"], 0, QA_WIDTH))
                .astype(BF16)
                .astype(F32)
            )

            @pl.when(i >= 1)
            def _():
                epilogue(i - 1, gamma)

        epilogue(jnp.int32(tiles - 1), gamma)
        for back in range(min(2, tiles)):
            last = tiles - 1 - back
            qr_copy(last, last % 2).wait()


# -- Q-B + RoPE -------------------------------------------------------------------


class QB:
    """Q-B of ``spec.heads`` heads over the HBM weights ``qb_w`` [layers,
    1280, heads * 512] FP8 and ``qb_s`` [layers, heads * 4, 128] FP32,
    streamed in chunks of ``spec.qb_chunk`` columns through a ring
    (:meth:`ProjSpec.qb_scratch`)."""

    def __init__(self, spec: ProjSpec, weights: dict, refs: dict):
        self.spec, self.w, self.refs = spec, weights, refs

    def _copy(self, layer, c, slot):
        cols = pl.ds(
            pl.multiple_of(c * self.spec.qb_chunk, self.spec.qb_chunk),
            self.spec.qb_chunk,
        )
        return pltpu.make_async_copy(
            self.w["qb_w"].at[layer, :, cols],
            self.refs["ring"].at[slot],
            self.refs["ring_sem"].at[slot],
        )

    def _s_copy(self, layer):
        return pltpu.make_async_copy(
            self.w["qb_s"].at[layer], self.refs["s"], self.refs["s_sem"].at[0]
        )

    def start(self, layer) -> None:
        self._s_copy(layer).start()
        for c in range(min(self.spec.qb_depth, self.spec.qb_chunks)):
            self._copy(layer, c, c).start(priority=1)

    def wait_started(self, layer) -> None:
        self._s_copy(layer).wait()
        for c in range(min(self.spec.qb_depth, self.spec.qb_chunks)):
            self._copy(layer, c, c).wait()

    def __call__(self, layer, rope_rows, persistent, q_hbm) -> None:
        """``q_hbm`` [rows, heads, 512] BF16 (HBM) = RoPE(``qr`` @ wq_b) from
        ``persistent["qrq"/"qrf"]``. Expects :meth:`start`."""
        spec, refs = self.spec, self.refs
        t, depth, pairs = spec.rows_per_tile, spec.qb_depth, spec.qb_pairs
        chunks, tiles = spec.qb_chunks, spec.tiles
        words = q_hbm.bitcast(U32)  # [rows, heads / 2, 512]: head pairs, low head first
        self._s_copy(layer).wait()

        def out_copy(c, i, slot, p):
            return pltpu.make_async_copy(
                refs["out"].at[slot, p],
                words.at[_tile_rows(i, t), c * pairs + p],
                refs["out_sem"].at[slot, p],
            )

        def tile_body(c, i, ring_slot, step):
            """The product of (chunk c, tile i) and its epilogue on the value
            (scales, BF16, RoPE, head-pair words), then its output DMAs."""
            slot = lax.rem(step, 2)

            @pl.when(step >= 2)
            def _():
                for p in range(pairs):
                    out_copy(0, 0, slot, p).wait()

            base = pl.multiple_of(i * t, t)
            acc = dot_f32(persistent["qrq"][pl.ds(base, t)], refs["ring"][ring_slot])
            col0 = pl.multiple_of(c * spec.qb_chunk, spec.qb_chunk)
            scales = _column_scales(refs["s"], col0, spec.qb_chunk)
            blk = min(BLOCK, t)
            for b in range(0, t, blk):
                rows = pl.ds(b, blk)
                factor = persistent["qrf"][pl.ds(base + b, blk)]
                value = ((acc[b : b + blk] * factor) * scales).astype(BF16)
                cos = persistent["cos"][pl.ds(base + b, blk)]
                sin = persistent["sin"][pl.ds(base + b, blk)]
                for p in range(pairs):
                    halves = []
                    for h in (2 * p, 2 * p + 1):
                        head = value[:, h * HEAD_DIM : (h + 1) * HEAD_DIM]
                        tail = attn_input.rotate_tail(
                            head[:, HEAD_DIM - LANES :], cos, sin
                        )
                        halves.append(
                            jnp.concatenate(
                                (head[:, : HEAD_DIM - LANES], tail), axis=1
                            ).astype(F32)
                        )
                    refs["out"][slot, p, rows] = pltpu.pack_elementwise(
                        halves, packed_dtype=BF16
                    )
            for p in range(pairs):
                out_copy(c, i, slot, p).start()

        @pl.loop(0, chunks)
        def _(c):
            ring_slot = lax.rem(c, depth)
            self._copy(layer, c, ring_slot).wait()

            @pl.loop(0, tiles)
            def _(i):
                tile_body(c, i, ring_slot, c * tiles + i)

            @pl.when(c + depth < chunks)
            def _():
                self._copy(layer, c + depth, ring_slot).start(priority=1)

        total = chunks * tiles
        for back in range(min(2, total)):
            slot = (total - 1 - back) % 2
            for p in range(pairs):
                out_copy(0, 0, slot, p).wait()


# -- wo_a, wo_b ---------------------------------------------------------------------


class OutProj:
    """The output projection of ``spec.groups`` wo_a groups (8: the owner's,
    stock TP1 numerics; 1: a TP8 shard) over the HBM weights ``wa`` [layers
    * groups, 4096, 1024] FP8 (group ``g`` of layer ``l`` at ``groups l +
    g``), ``sa`` [layers, groups * 8, 128] FP32 (the groups' column scales),
    ``wb`` [layers, groups * 1024, 5120] FP8 (the groups' rows), ``sb``
    [layers, 40, 128] FP32."""

    def __init__(self, spec: ProjSpec, weights: dict, wa_refs: dict, wb_refs: dict):
        self.spec, self.w = spec, weights
        self.wa, self.wb = wa_refs, wb_refs

    # wo_a
    def _wa_copy(self, layer, g, slot):
        return pltpu.make_async_copy(
            self.w["wa"].at[layer * self.spec.groups + g],
            self.wa["ring"].at[slot],
            self.wa["ring_sem"].at[slot],
        )

    def _sa_copy(self, layer):
        return pltpu.make_async_copy(
            self.w["sa"].at[layer], self.wa["s"], self.wa["s_sem"].at[0]
        )

    def start_a(self, layer) -> None:
        self._sa_copy(layer).start()
        for g in range(min(2, self.spec.groups)):
            self._wa_copy(layer, g, g).start(priority=1)

    # wo_b
    def _wb_copy(self, layer, c, slot):
        spec = self.spec
        cols = pl.ds(pl.multiple_of(c * spec.wb_chunk, spec.wb_chunk), spec.wb_chunk)
        return pltpu.make_async_copy(
            self.w["wb"].at[layer, :, cols],
            self.wb["ring"].at[slot],
            self.wb["ring_sem"].at[slot],
        )

    def _sb_copy(self, layer):
        return pltpu.make_async_copy(
            self.w["sb"].at[layer], self.wb["s"], self.wb["s_sem"].at[0]
        )

    def start_b(self, layer) -> None:
        self._sb_copy(layer).start()
        for c in range(min(self.spec.wb_depth, self.spec.wb_chunks)):
            self._wb_copy(layer, c, c).start(priority=1)

    def project_a(self, layer, o_hbm, y_hbm, persistent) -> None:
        """``y_hbm`` [rows, groups * 1024] BF16 = every group's ``wo_a`` of
        ``o_hbm`` [rows, heads, 512] BF16; ``persistent["ymax"]`` the row
        maxima of ``|y|``. Expects :meth:`start_a`."""
        spec, refs = self.spec, self.wa
        t, tiles, groups = spec.rows_per_tile, spec.tiles, spec.groups
        ymax = persistent["ymax"]
        steps = groups * tiles

        def o_copy(step, slot):
            g, i = step // tiles, lax.rem(step, tiles)
            return pltpu.make_async_copy(
                o_hbm.at[_tile_rows(i, t), pl.ds(g * GROUP_HEADS, GROUP_HEADS)],
                refs["o"].at[slot],
                refs["o_sem"].at[slot],
            )

        def y_copy(step, slot):
            g, i = step // tiles, lax.rem(step, tiles)
            return pltpu.make_async_copy(
                refs["y"].at[slot],
                y_hbm.at[
                    _tile_rows(i, t), pl.ds(pl.multiple_of(g * O_LORA, O_LORA), O_LORA)
                ],
                refs["y_sem"].at[slot],
            )

        def quantize(step, slot: int):
            """The group rows of step ``step`` (in ``o[slot]``) to the FP8
            LHS ``lhs[slot]`` and row factors ``rf[slot]``."""
            blk = min(BLOCK, t)
            for b in range(0, t, blk):
                rows = pl.ds(b, blk)
                x = refs["o"][slot, rows].reshape(blk, GROUP_IN)
                q, factor = dense.quantize_rows(x, "group")
                refs["lhs"][slot, rows] = q
                refs["rf"][slot, rows] = factor

        def epi(step, slot: int):
            g, i = step // tiles, lax.rem(step, tiles)
            y_copy(0, slot).wait()
            scales = _column_scales(
                refs["s"], pl.multiple_of(g * O_LORA, O_LORA), O_LORA
            )
            base = pl.multiple_of(i * t, t)
            blk = min(BLOCK, t)
            for b in range(0, t, blk):
                rows = pl.ds(b, blk)
                y = (refs["acc"][slot, rows] * scales).astype(BF16)
                refs["y"][slot, rows] = y
                own = pl.ds(base + b, blk)
                m = jnp.max(jnp.abs(y.astype(F32)), axis=1, keepdims=True)
                ymax[own] = jnp.where(g == 0, m, jnp.maximum(ymax[own], m))
            y_copy(step, slot).start()

        def hooks(step):
            g, i = step // tiles, lax.rem(step, tiles)

            @pl.when(i == 0)
            def _():
                self._wa_copy(layer, g, lax.rem(g, 2)).wait()

                @pl.when((g >= 1) & (g + 1 < groups))
                def _():
                    self._wa_copy(layer, g + 1, lax.rem(g + 1, 2)).start(priority=1)

            @pl.when(step + 1 < steps)
            def _():
                o_copy(step + 1, lax.rem(step + 1, 2)).wait()

                @pl.when(step + 2 < steps)
                def _():
                    o_copy(step + 2, lax.rem(step, 2)).start()

        def dot(step, slot: int):
            """Step ``step``'s product (times its row factors: the stock
            ``(acc * factor) * scale`` order), beside the next step's LHS."""
            g = step // tiles
            if not (isinstance(step, int) and step + 1 >= steps):
                quantize(step + 1, 1 - slot)
            refs["acc"][slot] = (
                dot_f32(refs["lhs"][slot], refs["ring"][lax.rem(g, 2)])
                * refs["rf"][slot]
            )

        o_copy(0, 0).start()
        self._sa_copy(layer).wait()
        o_copy(0, 0).wait()
        if steps > 1:
            o_copy(1, 1).start()
        quantize(0, 0)
        for slot in range(min(2, steps)):
            y_copy(slot, slot).start()
        _pipeline(steps, hooks, dot, epi)
        for back in range(min(2, steps)):
            step = steps - 1 - back
            y_copy(step, step % 2).wait()

    def project_b(self, layer, y_hbm, out_hbm, persistent) -> None:
        """``out_hbm`` [rows, 5120] (``spec.wb_out``) = ``wo_b`` of ``y_hbm``
        [rows, groups * 1024], rows quantized with the scale of
        ``persistent["ymax"]`` (``spec.wb_quant``). Expects :meth:`start_b`."""
        spec, refs = self.spec, self.wb
        yt, ytiles = spec.rows_per_tile, spec.tiles
        t, tiles, depth = spec.big_rows, spec.big_tiles, spec.wb_depth
        chunks = spec.wb_chunks
        ymax = persistent["ymax"]

        def y_copy(i, slot):
            return pltpu.make_async_copy(
                y_hbm.at[_tile_rows(i, yt)], refs["y"].at[slot], refs["y_sem"].at[slot]
            )

        # The rows quantized once over all their columns (the stock wo_b input).
        width = min(GROUP_IN, spec.wb_k)
        y_copy(0, 0).start()

        @pl.loop(0, ytiles)
        def _(i):
            slot = lax.rem(i, 2)
            y_copy(i, slot).wait()

            @pl.when(i + 1 < ytiles)
            def _():
                y_copy(i + 1, 1 - slot).start()

            base = pl.multiple_of(i * yt, yt)
            for b in range(0, yt, FP8_ROWS):
                own = pl.ds(base + b, FP8_ROWS)
                scale = dense.row_scale(ymax[own], spec.wb_quant)
                for c in range(0, spec.wb_k, width):
                    a = refs["y"][slot, pl.ds(b, FP8_ROWS), pl.ds(c, width)].astype(F32)
                    refs["yq"][own, pl.ds(c, width)] = jnp.clip(
                        a / scale, -dense.FP8_MAX, dense.FP8_MAX
                    ).astype(FP8)
                refs["yf"][own] = scale

        self._sb_copy(layer).wait()

        def out_copy(c, i, slot):
            cols = pl.ds(
                pl.multiple_of(c * spec.wb_chunk, spec.wb_chunk), spec.wb_chunk
            )
            return pltpu.make_async_copy(
                refs["out"].at[slot],
                out_hbm.at[_tile_rows(i, t), cols],
                refs["out_sem"].at[slot],
            )

        def epi(step, slot: int):
            c, i = step // tiles, lax.rem(step, tiles)
            out_copy(0, 0, slot).wait()
            col0 = pl.multiple_of(c * spec.wb_chunk, spec.wb_chunk)
            scales = _column_scales(refs["s"], col0, spec.wb_chunk)
            base = pl.multiple_of(i * t, t)
            blk = min(BLOCK, t)
            for b in range(0, t, blk):
                rows = pl.ds(b, blk)
                factor = refs["yf"][pl.ds(base + b, blk)]
                refs["out"][slot, rows] = (
                    (refs["acc"][slot, rows] * factor) * scales
                ).astype(spec.wb_out)
            out_copy(c, i, slot).start()

        def hooks(step):
            c, i = step // tiles, lax.rem(step, tiles)

            @pl.when(i == 0)
            def _():
                self._wb_copy(layer, c, lax.rem(c, depth)).wait()

                @pl.when((c >= 1) & (c - 1 + depth < chunks))
                def _():
                    self._wb_copy(layer, c - 1 + depth, lax.rem(c - 1, depth)).start(
                        priority=1
                    )

        def dot(step, slot: int):
            c, i = step // tiles, lax.rem(step, tiles)
            base = pl.multiple_of(i * t, t)
            refs["acc"][slot] = dot_f32(
                refs["yq"][pl.ds(base, t)], refs["ring"][lax.rem(c, depth)]
            )

        total = chunks * tiles
        for slot in range(min(2, total)):
            out_copy(slot // tiles, slot % tiles, slot).start()
        _pipeline(total, hooks, dot, epi)
        for back in range(min(2, total)):
            out_copy(0, 0, (total - 1 - back) % 2).wait()


# -- mHC boundaries over row tiles -----------------------------------------------------

MHC_TILE = 128  # rows per boundary tile (gates: one lane tile)
MHC_GROUP = (
    32  # the stock prefill's mix group (its calls' token counts are multiples of 32)
)


class MhcRows:
    """A fused mHC boundary (``mhc.Mhc.fused``, the stock fused kernel's
    numerics in ``group``-token mix groups: ``mhc.stock_group`` of the token
    count of the stock call being matched, 32 for the stock prefill and
    decoder calls) over the own rows in tiles of up to 128: the residual
    [rows, 20480] BF16 and the sublayer output [rows, 5120] stream from HBM,
    the residual and the normalized next input [rows, 5120] return to HBM.
    A tile of fewer rows than a group (16-row stripes) is padded in VMEM: its
    rows land at the top of the group, the rest stay zero (a row's bits do
    not depend on the other rows of its group). Gates live per tile in HBM:
    ``pre`` / ``post`` [tiles, 4, 128], ``comb`` [tiles, 4, 4, 128] FP32
    (lane = row of the tile), read and replaced. ``fn_hbm`` [boundaries,
    20480, 128] BF16 and ``params_hbm`` [boundaries, 72, 128] FP32 are the
    packed boundary weights (``mhc.pack_mix_weight`` /
    ``mhc.pack_params``)."""

    def __init__(
        self,
        rows: int,
        fn_hbm,
        params_hbm,
        refs: dict,
        tile: int = MHC_TILE,
        group: int = MHC_GROUP,
    ):
        self.rows, self.refs = rows, refs
        self.spec = mhc_spec(rows, tile, group)
        self.mhc = mhc.Mhc(self.spec, refs, fn_hbm, params_hbm)

    @property
    def tile(self) -> int:
        return self.spec.rows

    @property
    def tiles(self) -> int:
        return self.rows // self.tile

    def start(self, boundary) -> None:
        self.mhc.start(boundary, 0)

    def __call__(self, boundary, x_hbm, res_hbm, gates_hbm: dict, value_hbm) -> None:
        refs, t = self.refs, self.tile
        names = ("pre", "post", "comb")
        padded = self.spec.padded_rows
        live = pl.ds(0, t)  # the tile's rows in the padded VMEM group

        if padded > t:
            # The group's padding rows: finite (zeros) under the post product.
            for slot in range(2):
                for name, width in (("res", mhc.WIDTH), ("x", HIDDEN)):
                    refs[name][slot, pl.ds(t, padded - t)] = jnp.zeros(
                        (padded - t, width), BF16
                    )

        def loads(i, slot):
            rows = _tile_rows(i, t)
            out = [
                pltpu.make_async_copy(
                    res_hbm.at[rows],
                    refs["res"].at[slot, live],
                    refs["in_sem"].at[slot, 0],
                ),
                pltpu.make_async_copy(
                    x_hbm.at[rows], refs["x"].at[slot, live], refs["in_sem"].at[slot, 1]
                ),
            ]
            for k, n in enumerate(names):
                out.append(
                    pltpu.make_async_copy(
                        gates_hbm[n].at[i],
                        refs["g_" + n].at[slot],
                        refs["in_sem"].at[slot, 2 + k],
                    )
                )
            return out

        def stores(i, slot):
            rows = _tile_rows(i, t)
            out = [
                pltpu.make_async_copy(
                    refs["res"].at[slot, live],
                    res_hbm.at[rows],
                    refs["out_sem"].at[slot, 0],
                ),
                pltpu.make_async_copy(
                    refs["value"].at[slot, live],
                    value_hbm.at[rows],
                    refs["out_sem"].at[slot, 1],
                ),
            ]
            for k, n in enumerate(names):
                out.append(
                    pltpu.make_async_copy(
                        refs["g_" + n].at[slot],
                        gates_hbm[n].at[i],
                        refs["out_sem"].at[slot, 2 + k],
                    )
                )
            return out

        for copy in loads(0, 0):
            copy.start()
        self.mhc.wait_params(boundary, 0)
        self.mhc.wait_fn(boundary, 0)

        @pl.loop(0, self.tiles)
        def _(i):
            slot = lax.rem(i, 2)
            for copy in loads(i, slot):
                copy.wait()

            @pl.when(i >= 1)
            def _():
                for copy in stores(i - 1, 1 - slot):
                    copy.wait()

            @pl.when(i + 1 < self.tiles)
            def _():
                for copy in loads(i + 1, 1 - slot):
                    copy.start()

            gates = {n: refs["g_" + n].at[slot] for n in names}
            self.mhc.fused(
                refs["x"].at[slot],
                refs["res"].at[slot],
                gates,
                refs["value"].at[slot],
                slot=0,
            )
            for copy in stores(i, slot):
                copy.start()

        last = self.tiles - 1
        for copy in stores(last, last % 2):
            copy.wait()


def mhc_spec(rows: int, tile: int = MHC_TILE, group: int = MHC_GROUP) -> mhc.MhcSpec:
    """Tiles of up to ``tile`` rows (16-row multiples), padded in VMEM to
    whole ``group``-token mix groups."""
    if rows % 16:
        raise ValueError("boundary rows must be whole 16-row tiles")
    return mhc.MhcSpec(min(rows, tile), group=group)


def mhc_scratch(rows: int, tile: int = MHC_TILE, group: int = MHC_GROUP) -> dict:
    spec = mhc_spec(rows, tile, group)
    t, lanes = spec.padded_rows, spec.lanes
    return {
        **spec.scratch(),
        **spec.weight_scratch(1),
        "res": pltpu.VMEM((2, t, mhc.WIDTH), BF16),
        "x": pltpu.VMEM((2, t, HIDDEN), BF16),
        "value": pltpu.VMEM((2, t, HIDDEN), BF16),
        "g_pre": pltpu.VMEM((2, mhc.HC, lanes), F32),
        "g_post": pltpu.VMEM((2, mhc.HC, lanes), F32),
        "g_comb": pltpu.VMEM((2, mhc.HC, mhc.HC, lanes), F32),
        "in_sem": pltpu.SemaphoreType.DMA((2, 5)),
        "out_sem": pltpu.SemaphoreType.DMA((2, 5)),
    }


def mhc_call(rows: int, boundaries: int, tile: int = MHC_TILE, group: int = MHC_GROUP):
    """``f(counts, x, residual, pre, post, comb, fn, params)`` on one core,
    ``counts`` int32 [2] = (iterations, first boundary): iteration ``i`` runs
    boundary ``(first + i) % boundaries`` over the rows in place
    (``residual`` and the gates aliased); returns ``(residual, value, pre,
    post, comb)``. Gates [tiles, 4, 128] / [tiles, 4, 4, 128]; ``group`` the
    mix group of the stock call being matched (``mhc.stock_group``)."""
    scratch = mhc_scratch(rows, tile, group)
    names = list(scratch)
    tiles = rows // mhc_spec(rows, tile, group).rows
    lanes = mhc_spec(rows, tile, group).lanes

    def kernel(count_ref, x, res_in, pre_in, post_in, comb_in, fn, params,
               res, value, pre, post, comb, *rest):  # fmt: skip
        refs = dict(zip(names, rest))
        phase = MhcRows(rows, fn, params, refs, tile, group)
        gates = {"pre": pre, "post": post, "comb": comb}

        @pl.loop(0, count_ref[0])
        def _(i):
            b = lax.rem(count_ref[1] + i, boundaries)
            phase.start(b)
            phase(b, x, res, gates, value)

    hbm = pltpu.HBM
    return prefill_build.jit(
        pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((rows, mhc.WIDTH), BF16),
                jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
                jax.ShapeDtypeStruct((tiles, mhc.HC, lanes), F32),
                jax.ShapeDtypeStruct((tiles, mhc.HC, lanes), F32),
                jax.ShapeDtypeStruct((tiles, mhc.HC, mhc.HC, lanes), F32),
            ),
            in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)]
            + [pl.BlockSpec(memory_space=hbm)] * 7,
            out_specs=tuple(pl.BlockSpec(memory_space=hbm) for _ in range(5)),
            input_output_aliases={2: 0, 3: 2, 4: 3, 5: 4},
            scratch_shapes=[scratch[n] for n in names],
            compiler_params=prefill_build.compiler_params(
                vmem_limit_bytes=VMEM_LIMIT, disable_bounds_checks=True
            ),
            name="dsv41_prefill_mhc",
        )
    )


# -- kernel layout (host side) -------------------------------------------------------


def pack_qa(wqa_wkv, wqa_scale, gamma_q, gamma_kv):
    """One layer: ``qa_w`` [5120, 1792] FP8, ``qa_s`` [14, 128], ``qa_g``
    [1, 1792] FP32 (the BF16 norm weights of qr | kv)."""
    spec = dense.DenseSpec(rows=8, k=HIDDEN, n=QA_WIDTH, chunk_columns=256)
    gamma = jnp.concatenate(
        (jnp.asarray(gamma_q).astype(F32), jnp.asarray(gamma_kv).astype(F32))
    )
    return {
        "qa_w": dense.pack_weight(spec, wqa_wkv),
        "qa_s": dense.pack_scales(spec, wqa_scale),
        "qa_g": jnp.asarray(gamma).reshape(1, QA_WIDTH),
    }


def pack_qb(wq_b, wq_b_scale):
    """One layer: ``qb_w`` [1280, heads * 512] FP8, ``qb_s`` [heads * 4, 128]
    FP32 (all 64 heads, or a TP8 shard's columns)."""
    spec = dense.DenseSpec(rows=8, k=Q_LORA, n=wq_b.shape[1])
    return {
        "qb_w": dense.pack_weight(spec, wq_b),
        "qb_s": dense.pack_scales(spec, wq_b_scale),
    }


def pack_out(wo_a, wo_a_scale, wo_b, wo_b_scale, group: int | None = None):
    """One layer from the stock ``wo_a`` FP8 [4096, 8192] + FP32 [8192] and
    ``wo_b`` FP8 [8192, 5120] + FP32 [5120]: ``wa`` [8, 4096, 1024] (stack
    layers to [layers * 8, ...]), ``sa`` [64, 128], ``wb``, ``sb`` [40, 128];
    with ``group``, the TP8 shard of that rank: ``wa`` [1, 4096, 1024], ``sa``
    [8, 128], ``wb`` its 1024 rows."""
    import numpy as np

    wo_a = np.asarray(wo_a)
    scale = np.asarray(wo_a_scale, np.float32)
    wo_b = np.asarray(wo_b)
    width = wo_a.shape[1]
    if wo_a.shape[0] != GROUP_IN or width % O_LORA or wo_b.shape != (width, HIDDEN):
        raise ValueError(
            f"wo_a {wo_a.shape}, wo_b {wo_b.shape}: expected [in, out] "
            f"[{GROUP_IN}, groups * {O_LORA}] and [groups * {O_LORA}, {HIDDEN}]"
        )
    groups = range(GROUPS) if group is None else [group]
    cols = [slice(g * O_LORA, (g + 1) * O_LORA) for g in groups]
    return {
        "wa": np.stack([wo_a[:, c] for c in cols]),
        "sa": np.concatenate([scale[c] for c in cols]).reshape(-1, LANES),
        "wb": np.concatenate([wo_b[c] for c in cols]),
        "sb": np.asarray(wo_b_scale, np.float32).reshape(HIDDEN // LANES, LANES),
    }


def pack_tp8_layer(
    wqa_wkv, wqa_scale, gamma_q, gamma_kv, wq_b, wq_b_scale, wo_a, wo_a_scale, wo_b,
    wo_b_scale, sink,
):  # fmt: skip
    """One decoder layer of one rank from its stock TP8 shard in place (the
    arrays vLLM loads at TP 8, canonical [k, n]): ``fused_wqa_wkv`` [5120,
    1792] + [1792] and the norm weights (replicated), ``wq_b`` [1280, 4096] +
    [4096] (the shard's 8 heads), ``wo_a`` [4096, 1024] + [1024] (its group),
    ``wo_b`` [1024, 5120] (its rows) + [5120] (its own column scales: the
    stock load quantizes the shard's rows alone), ``sink`` [8] ->
    :func:`decoder_call`'s operands of the rank for one layer (stack each on a
    leading layer axis): ``qa_w`` / ``qa_s`` / ``qa_g``, ``qb_w`` / ``qb_s``,
    ``wa`` [4096, 1024], ``sa`` [8, 128], ``wb`` [1024, 5120], ``sb`` [40,
    128], ``sink`` [8, 1]. Kernel rank ``k`` holding TP shard
    ``shard_of_rank[k]`` computes that shard's heads."""
    import numpy as np

    if np.shape(wq_b) != (Q_LORA, GROUP_IN) or np.shape(wo_a) != (GROUP_IN, O_LORA):
        raise ValueError("expected one TP8 shard: wq_b [1280, 4096], wo_a [4096, 1024]")
    out = {
        **pack_qa(wqa_wkv, wqa_scale, gamma_q, gamma_kv),
        **pack_qb(wq_b, wq_b_scale),
    }
    o = pack_out(wo_a, wo_a_scale, wo_b, wo_b_scale, group=0)
    out.update(
        wa=o["wa"][0],
        sa=o["sa"],
        wb=o["wb"],
        sb=o["sb"],
        sink=np.asarray(sink, np.float32).reshape(GROUP_HEADS, 1),
    )
    return out


# -- standalone wrappers (tests, timing) -------------------------------------------


def _call(kernel, out_shape, in_specs, out_specs, scratch, name, interpret):
    return prefill_build.jit(
        pl.pallas_call(
            kernel,
            out_shape=out_shape,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
            compiler_params=prefill_build.compiler_params(
                vmem_limit_bytes=VMEM_LIMIT,
                disable_bounds_checks=True,
            ),
            interpret=interpret if interpret is not None else False,
            name=name,
        )
    )


def qa_call(spec: ProjSpec, layers: int, *, interpret=None):
    """``f(counts, x, rope_rows, qa_w, qa_s, qa_g)`` -> ``(qr, kv, qrq,
    qrf)``; ``counts`` int32 [2] = (iterations, first layer): iteration ``i``
    runs layer ``(first + i) % layers`` (x and RoPE rows fixed); outputs of
    the last iteration."""
    scratch = spec.qa_scratch() | {
        "cos": pltpu.VMEM((spec.rows, LANES), F32),
        "sin": pltpu.VMEM((spec.rows, LANES), F32),
    }
    names = list(scratch)

    def kernel(count_ref, x, rope, qa_w, qa_s, qa_g, qr, kv, qrq, qrf, *rest):
        refs = dict(zip(names, rest))
        phase = QaKv(spec, {"qa_w": qa_w, "qa_s": qa_s, "qa_g": qa_g}, refs)
        persistent = {
            "qrq": qrq,
            "qrf": qrf,
            "kv": kv,
            "cos": refs["cos"],
            "sin": refs["sin"],
        }

        @pl.loop(0, count_ref[0])
        def _(i):
            layer = lax.rem(count_ref[1] + i, layers)
            phase.start(layer)
            phase(x, layer, rope, qr, persistent)

    vmem, hbm = pltpu.MemorySpace.VMEM, pltpu.HBM
    rows = spec.rows
    return _call(
        kernel,
        (
            jax.ShapeDtypeStruct((rows, Q_LORA), BF16),
            jax.ShapeDtypeStruct((rows, HEAD_DIM), F32),
            jax.ShapeDtypeStruct((rows, Q_LORA), FP8),
            jax.ShapeDtypeStruct((rows, 1), F32),
        ),
        [pl.BlockSpec(memory_space=pltpu.SMEM), pl.BlockSpec(memory_space=hbm)]
        + [pl.BlockSpec(memory_space=vmem)]
        + [pl.BlockSpec(memory_space=hbm)] * 3,
        (
            pl.BlockSpec(memory_space=hbm),
            pl.BlockSpec(memory_space=vmem),
            pl.BlockSpec(memory_space=vmem),
            pl.BlockSpec(memory_space=vmem),
        ),
        [scratch[n] for n in names],
        "dsv41_prefill_qa",
        interpret,
    )


def qb_call(spec: ProjSpec, layers: int, *, interpret=None):
    """``f(counts, qrq, qrf, rope_rows, qb_w, qb_s)`` -> ``q`` [rows, 64,
    512] BF16 (HBM) of the last iteration; ``counts`` = (iterations, first
    layer), iteration ``i`` runs layer ``(first + i) % layers``."""
    scratch = spec.qb_scratch() | {
        "cos": pltpu.VMEM((spec.rows, LANES), F32),
        "sin": pltpu.VMEM((spec.rows, LANES), F32),
    }
    names = list(scratch)

    def kernel(count_ref, qrq, qrf, rope, qb_w, qb_s, q, *rest):
        refs = dict(zip(names, rest))
        phase = QB(spec, {"qb_w": qb_w, "qb_s": qb_s}, refs)
        persistent = {"qrq": qrq, "qrf": qrf, "cos": refs["cos"], "sin": refs["sin"]}
        for r0 in range(0, spec.rows, BLOCK):
            n = min(BLOCK, spec.rows - r0)
            cos, sin = attn_input.rope_coefficients(rope[pl.ds(r0, n)])
            refs["cos"][pl.ds(r0, n)] = cos
            refs["sin"][pl.ds(r0, n)] = sin

        @pl.loop(0, count_ref[0])
        def _(i):
            layer = lax.rem(count_ref[1] + i, layers)
            phase.start(layer)
            phase(layer, rope, persistent, q)

    vmem, hbm = pltpu.MemorySpace.VMEM, pltpu.HBM
    return _call(
        kernel,
        jax.ShapeDtypeStruct((spec.rows, spec.heads, HEAD_DIM), BF16),
        [pl.BlockSpec(memory_space=pltpu.SMEM)]
        + [pl.BlockSpec(memory_space=vmem)] * 3
        + [pl.BlockSpec(memory_space=hbm)] * 2,
        pl.BlockSpec(memory_space=hbm),
        [scratch[n] for n in names],
        "dsv41_prefill_qb",
        interpret,
    )


# -- the attention sublayer (projections, window rows, core) -----------------------


def sublayer_call(
    mesh,
    spec: ProjSpec,
    *,
    has_main: bool = True,
    layers: int = 1,
    swa_banks: tuple[int, ...] = (),
    bq: int = 8,
):
    """The attention of one layer on every rank's stripe (``mesh`` axis =
    kernel rank = stripe), as three calls (Mosaic keeps the core's explicit
    MXU program apart from ``jnp.dot`` products): the input chain with the
    window rows (Q-A|KV, halo, SWA regions, Q-B, the commit's SWA rows), the
    core, the output projection.

    ``f(steps, meta, tiles, counts, x, rope_rows, words, scales, sink,
    swa_pages, *swa_pool, qa_w, qa_s, qa_g, qb_w, qb_s, wa, sa, wb, sb)``
    with per-rank operands stacked on a leading rank axis (weights, page
    table and the SWA pool replicated) -> ``(out, qr, kv, q, o, win_swa,
    kvw, y)`` with a leading rank axis. ``.parts`` holds the three calls alone
    (same operand conventions); ``.split_parts`` the input call split after
    Q-A|KV: ``f_qa`` (no Q-B; also returns the FP8 rows of ``qr`` and their
    factors), then ``f_qb``, so a source layer's record gather can run beside
    Q-B.

    ``x`` [rows, 5120] BF16 the attention input; ``rope_rows`` [rows, 64]
    FP32; ``meta`` / ``tiles`` from ``prefill_swa.plan``; ``counts`` [rows]
    valid selections; ``words`` [rows, 512, 128] int32 and ``scales`` [rows,
    1, 512] the gathered records (row ``t``'s selections in order, zero past
    the count); ``sink`` [64, 1]; ``swa_pages`` [model layers, 16, 3] int32
    (SMEM) the pool units of each piece slot's three SWA history pages per
    layer (the planner's ``swa_read`` table; ``layer`` indexes it as it
    indexes the stacked weights); ``swa_pool`` the SWA pool, one ``[units,
    128, 128]`` int32 ref, or ``len(swa_banks)`` banks of ``swa_banks[k]``
    units each (``layered.Banked``). ``bq`` the core's row tile: the stock prefill's
    for the window's call (``prefill_core.stock_bq``: 8 above 384 tokens, 6
    up to 384), with ``meta`` / ``tiles`` planned at the same ``bq``."""
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
        collectives,
        prefill_core,
        prefill_swa,
    )

    (axis,) = mesh.axis_names
    ranks = mesh.shape[axis]
    rows = spec.rows
    sw = prefill_swa.SwaSpec(rows)
    cs = prefill_core.CoreSpec(rows=rows, has_main=has_main, bq=bq)
    smem, vmem, hbm = pltpu.SMEM, pltpu.MemorySpace.VMEM, pltpu.HBM

    def params(collective=False):
        return prefill_build.compiler_params(
            collective_id=collectives.COLLECTIVE_ID if collective else None,
            vmem_limit_bytes=VMEM_LIMIT,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        )

    # Call 1: Q-A|KV, window rows, Q-B (or, split, Q-A|KV and window rows,
    # then Q-B as its own call).
    qa_s_, qb_s_ = spec.qa_scratch(), spec.qb_scratch()
    pers = {k: v for k, v in spec.persistent().items() if k != "ymax"}
    banks = max(len(swa_banks), 1)

    def input_call(with_qb: bool):
        # Q-B's ring lives for the whole call: its weights stream behind Q-A|KV.
        top1 = {
            **{"p_" + k: v for k, v in pers.items()},
            **{"s_" + k: v for k, v in sw.scratch().items()},
            **({"b_" + k: v for k, v in qb_s_.items()} if with_qb else {}),
        }
        names1 = list(top1)
        n_w = 5 if with_qb else 3

        def kernel_in(count_ref, meta, swa_pages, x, rope, *args):
            from vllm_torchtpu.megakernel.deepseek_v41.kernels import layered

            pool_refs, args = args[:banks], args[banks:]
            w_refs, args = args[:n_w], args[n_w:]
            weights = dict(zip(("qa_w", "qa_s", "qa_g", "qb_w", "qb_s"), w_refs))
            if with_qb:
                qr, kv_out, q, win_swa, kvw, *rest = args
            else:
                qr, kv_out, win_swa, kvw, qrq_out, qrf_out, *rest = args
            pool = (
                layered.Banked(tuple(pool_refs), tuple(swa_banks))
                if len(swa_banks) > 1
                else pool_refs[0]
            )
            refs = dict(zip(names1, rest))
            p = {k[2:]: v for k, v in refs.items() if k.startswith("p_")}
            srefs = {k[2:]: v for k, v in refs.items() if k.startswith("s_")}
            rank = lax.axis_index(axis)
            swa_rows = prefill_swa.SwaRows(sw, srefs, meta, rank, ranks)
            qb_phase = (
                QB(
                    spec,
                    weights,
                    {k[2:]: v for k, v in refs.items() if k.startswith("b_")},
                )
                if with_qb
                else None
            )

            @pl.loop(0, count_ref[0])
            def _(i):
                layer = lax.rem(count_ref[1] + i, layers)
                # Every rank is in this iteration: the halo inboxes are free.
                collectives.barrier(rank, ranks)

                def qa(*scoped):
                    phase = QaKv(spec, weights, dict(zip(qa_s_, scoped)))
                    phase.start(layer)
                    if qb_phase is not None:
                        qb_phase.start(layer)
                    phase(x, layer, rope, qr, p)

                pl.run_scoped(qa, *qa_s_.values())
                swa_rows.send_halo(p["kv"])
                swa_rows.write_own(p["kv"], kvw)
                swa_rows.write_pool(pool, swa_pages, layer, kvw)
                if qb_phase is not None:
                    qb_phase(layer, rope, p, q)
                swa_rows.receive_halo(p["kv"], kvw)
                swa_rows.drain(p["kv"], kvw)
                swa_rows.visible(kvw, win_swa)  # this rank's pieces
                kv_out[...] = p["kv"][...]
                if not with_qb:
                    qrq_out[...] = p["qrq"][...]
                    qrf_out[...] = p["qrf"][...]

        out_shape = [
            jax.ShapeDtypeStruct((rows, Q_LORA), BF16),
            jax.ShapeDtypeStruct((rows, HEAD_DIM), F32),
            jax.ShapeDtypeStruct((rows, HEADS, HEAD_DIM), BF16),
            jax.ShapeDtypeStruct(
                (prefill_swa.PIECES, prefill_swa.WINDOW, HEAD_DIM), BF16
            ),
            jax.ShapeDtypeStruct((sw.kvw_rows, HEAD_DIM), F32),
        ]
        out_specs = [
            pl.BlockSpec(memory_space=hbm),
            pl.BlockSpec(memory_space=vmem),
            *[pl.BlockSpec(memory_space=hbm)] * 3,
        ]
        if not with_qb:
            del out_shape[2], out_specs[2]  # q comes from the Q-B call
            out_shape += [
                jax.ShapeDtypeStruct((rows, Q_LORA), FP8),
                jax.ShapeDtypeStruct((rows, 1), F32),
            ]
            out_specs += [pl.BlockSpec(memory_space=vmem)] * 2
        return pl.pallas_call(
            kernel_in,
            out_shape=tuple(out_shape),
            in_specs=[pl.BlockSpec(memory_space=smem)] * 3
            + [pl.BlockSpec(memory_space=hbm), pl.BlockSpec(memory_space=vmem)]
            + [pl.BlockSpec(memory_space=hbm)] * (banks + n_w),
            out_specs=tuple(out_specs),
            scratch_shapes=[top1[n] for n in names1],
            compiler_params=params(collective=True),
            name="dsv41_prefill_attn_in" if with_qb else "dsv41_prefill_attn_qa",
        )

    call_in = input_call(True)
    call_qa = input_call(False)

    # Call 2: the core; under it, each rank's commit blocks go to the others.
    core_s = cs.scratch()
    vis_s = {
        "vis_send": pltpu.SemaphoreType.DMA((1,)),
        "vis_recv": pltpu.SemaphoreType.DMA((1,)),
    }
    names2 = list(core_s) + list(vis_s)

    def kernel_core(count_ref, tiles, counts, meta, q, words, scales, kvw, rope, _win,
                    sink, o, win_swa, *rest):  # fmt: skip
        refs = dict(zip(names2, rest))
        c = prefill_core.PrefillCore(cs, {k: refs[k] for k in core_s}, tiles, counts)
        rank = lax.axis_index(axis)
        blocks = prefill_swa.SwaRows(sw, {k: refs[k] for k in vis_s}, meta, rank, ranks)

        @pl.loop(0, count_ref[0])
        def _(i):
            # Every rank is in this iteration: the blocks may land.
            collectives.barrier(rank, ranks)
            blocks.send_blocks(win_swa)
            c(q, words, scales, kvw, rope, sink, o)
            blocks.wait_blocks(win_swa)

    call_core = pl.pallas_call(
        kernel_core,
        out_shape=(
            jax.ShapeDtypeStruct((rows, HEADS, HEAD_DIM), BF16),
            jax.ShapeDtypeStruct(
                (prefill_swa.PIECES, prefill_swa.WINDOW, HEAD_DIM), BF16
            ),
        ),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 4
        + [pl.BlockSpec(memory_space=hbm)] * 6
        + [pl.BlockSpec(memory_space=vmem)],
        out_specs=(pl.BlockSpec(memory_space=hbm), pl.BlockSpec(memory_space=hbm)),
        input_output_aliases={9: 1},
        scratch_shapes=[core_s[n] for n in core_s] + [vis_s[n] for n in vis_s],
        compiler_params=params(collective=True),
        name=f"dsv41_prefill_core_{'main' if has_main else 'swa'}",
    )

    # Call 3: wo_a, wo_b.
    wa_s_, wb_s_ = spec.wa_scratch(), spec.wb_scratch()

    wb_names = list(wb_s_)

    def kernel_out(count_ref, o, wa, sa, wb, sb, out, y, ymax, *wb_refs):
        weights = {"wa": wa, "sa": sa, "wb": wb, "sb": sb}
        pers_ = {"ymax": ymax}
        wb_r = dict(zip(wb_names, wb_refs))

        @pl.loop(0, count_ref[0])
        def _(i):
            layer = lax.rem(count_ref[1] + i, layers)

            # wo_b's ring lives for the whole call: its first chunks stream
            # behind wo_a.
            def proj_a(*scoped):
                p = OutProj(spec, weights, dict(zip(wa_s_, scoped)), wb_r)
                p.start_a(layer)
                p.start_b(layer)
                p.project_a(layer, o, y, pers_)

            pl.run_scoped(proj_a, *wa_s_.values())
            OutProj(spec, weights, {}, wb_r).project_b(layer, y, out, pers_)

    call_out = pl.pallas_call(
        kernel_out,
        out_shape=(
            jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
            jax.ShapeDtypeStruct((rows, WB_K), BF16),
        ),
        in_specs=[pl.BlockSpec(memory_space=smem)]
        + [pl.BlockSpec(memory_space=hbm)] * 5,
        out_specs=(pl.BlockSpec(memory_space=hbm), pl.BlockSpec(memory_space=hbm)),
        scratch_shapes=[pltpu.VMEM((rows, 1), F32)] + [wb_s_[n] for n in wb_names],
        compiler_params=params(),
        name="dsv41_prefill_attn_out",
    )

    per_rank = P(axis)

    def sharded(fn, ranked: int, replicated: int):
        """``fn`` over the mesh: the count, ``ranked`` per-rank operands
        (leading rank axis), ``replicated`` operands."""

        def local(count, *ops):
            mine = [op[0] for op in ops[:ranked]]
            return fn(count, *mine, *ops[ranked:])

        return prefill_build.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P(),) + (per_rank,) * ranked + (P(),) * replicated,
                out_specs=per_rank,
                check_vma=False,
            )
        )

    def unstack(fn):
        def run(count, *ops):
            outs = fn(count, *ops)
            outs = outs if isinstance(outs, tuple) else (outs,)
            # Per-rank outputs gain a leading axis of one for the out_specs.
            return tuple(o[None] for o in outs)

        return run

    # meta | page table | x, rope | pool, weights (sharded() keeps the
    # per-rank operands first, so the page table moves behind them).
    def call_in_ranked(count, meta, x, rope, swa_pages, *rest):
        return call_in(count, meta, swa_pages, x, rope, *rest)

    def call_qa_ranked(count, meta, x, rope, swa_pages, *rest):
        return call_qa(count, meta, swa_pages, x, rope, *rest)

    f_in = sharded(unstack(call_in_ranked), 3, 1 + banks + 5)

    def core_ranked(count, tiles, counts, q, words, scales, kvw, rope, meta, win, sink):
        return call_core(
            count, tiles, counts, meta, q, words, scales, kvw, rope, win, sink
        )

    f_core = sharded(unstack(core_ranked), 9, 1)  # tiles .. rope, meta, win_swa | sink
    f_out = sharded(unstack(call_out), 1, 4)  # o | wa, sa, wb, sb
    # The input call split after Q-A|KV (the record gather of a source layer
    # can run beside Q-B): f_qa -> (qr, kv, win_swa, kvw, qrq, qrf), then
    # f_qb(steps, qrq, qrf, rope_rows, qb_w, qb_s) -> q.
    f_qa = sharded(unstack(call_qa_ranked), 3, 1 + banks + 3)
    f_qb = sharded(unstack(qb_call(spec, layers)), 3, 2)

    def whole(
        count, meta, tiles, counts, x, rope, words, scales, sink, swa_pages, *rest
    ):
        pool, (qa_w, qa_s, qa_g, qb_w, qb_s, wa, sa, wb, sb) = (
            rest[:banks],
            rest[banks:],
        )
        qr, kv, q, win_swa, kvw = f_in(
            count, meta, x, rope, swa_pages, *pool, qa_w, qa_s, qa_g, qb_w, qb_s
        )
        o, win_swa = f_core(
            count, tiles, counts, q, words, scales, kvw, rope, meta, win_swa, sink
        )
        out, y = f_out(count, o, wa, sa, wb, sb)
        return out, qr, kv, q, o, win_swa, kvw, y

    whole_jit = prefill_build.jit(whole)
    whole_jit.parts = (f_in, f_core, f_out)  # type: ignore[attr-defined]
    whole_jit.split_parts = (f_qa, f_qb)  # type: ignore[attr-defined]
    return whole_jit


DECODER_BQ = (
    8  # the stock prefill's (TP1, 64 heads) tile for calls of more than 384 tokens
)


class _Stripes:
    """A ``[ranks * rows, cols]`` ref indexed as ``[ranks, rows, cols]``
    (``.at[j]``: stripe ``j``), for the window collectives."""

    def __init__(self, ref, rows: int):
        self._ref, self._rows = ref, rows

    @property
    def at(self):
        return self

    def __getitem__(self, j):
        if isinstance(j, int):
            return self._ref.at[pl.ds(j * self._rows, self._rows)]
        return self._ref.at[
            pl.ds(pl.multiple_of(j * self._rows, self._rows), self._rows)
        ]


def _collective_chunks(stripe: int) -> int:
    """Row chunks of a stripe in the window collectives: the most (up to 8)
    whole chunks of at least 32 rows in BF16 row tiles (short stripes move
    whole)."""
    for chunks in range(min(8, stripe // 32), 1, -1):
        if stripe % chunks == 0 and (stripe // chunks) % 16 == 0:
            return chunks
    return 1


def decoder_call(
    mesh,
    rows: int,
    *,
    has_main: bool = True,
    layers: int = 1,
    swa_banks: tuple[int, ...] = (),
    bq: int = DECODER_BQ,
):
    """The attention of a decoder layer (layers 20..39) on the stock
    TP8 head shards over a decoder block of ``rows`` = R rows (128 .. 2048;
    pieces at 16-row aligned block offsets, each piece's window clipped at its
    decoder clip ``minimum``): every rank holds the block's rows in stripes of
    R / 8 for the boundaries and runs heads ``8 r .. 8 r + 7`` of every row
    here, as three calls:

    1. the block's attention input all-gathered from the stripes (window
       collectives, chip relay), Q-A|KV of all R rows (full weights; the
       stock ``qa_rope``), the SWA rows into ``kvw`` (no halo: every rank
       holds the block; a piece whose first row is past its clip, its
       decoder rows split over chunks, reads the earlier chunk's rows from
       the layer's SWA pool pages, as :func:`sublayer_call`), the commit's
       SWA rows, Q-B on the rank's 8 heads (the stock ``qb_rope`` on its TP8
       shard);
    2. the core on 8 heads in ``bq``-row tiles (the stock CSA2 at ``bq``);
    3. wo_a of the rank's group (the stock grouped projection), wo_b over the
       group's 1024 rows (the stock TP8 linear: rows quantized ``amax / 448``
       over those 1024, the FP32 partial unrounded), then the reduce-scatter
       of the partials to the stripes (chip relay: BF16 wire, FP32 sums, the
       decode ``mesh2d`` class).

    ``f(steps, meta, tiles, counts, x, rope_rows, words, scales, sink,
    swa_pages, *swa_pool, qa_w, qa_s, qa_g, qb_w, qb_s, wa, sa, wb, sb)``
    (``swa_pages`` / ``swa_pool`` as :func:`sublayer_call`'s, ``swa_pages``
    indexed by the decoder layer): per rank (leading rank axis)
    ``x`` [R / 8, 5120] BF16 the stripe's attention input, ``words`` [R, 512,
    128] int32 / ``scales`` [R, 1, 512] the gathered records of every block
    row, ``sink`` [8, 1] the shard's sinks, the shard weights ``qb_w``
    [layers, 1280, 4096] / ``qb_s`` [layers, 32, 128] (:func:`pack_qb` of
    its columns), ``wa`` [layers, 4096, 1024] / ``sa`` [layers, 8, 128] /
    ``wb`` [layers, 1024, 5120] and ``sb`` [layers, 40, 128] (:func:`pack_out`
    with ``group``; the stock TP8 load quantizes each shard's wo_b rows with
    their own column scales); replicated: ``meta`` / ``tiles``
    (``prefill_swa.plan(pieces, 0, R, bq)``), ``counts`` [R], ``rope_rows``
    [R, 64] FP32, ``qa_*``. Returns per rank ``(out [R / 8, 5120] BF16 (the
    stripe's sublayer output), qr, kv, q [R, 8, 512], o, win_swa, kvw, y [R,
    1024], partial [R, 5120] FP32)``; ``.parts`` the three calls."""
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
        collectives,
        prefill_collectives,
        prefill_core,
        prefill_swa,
    )

    (axis,) = mesh.axis_names
    ranks = mesh.shape[axis]
    stripe = rows // ranks
    if rows % (ranks * 16):
        raise ValueError("the decoder block must split into 16-row stripes")
    tile = 256 if rows % 256 == 0 else 128  # row tiles dividing the block
    spec = ProjSpec(
        rows=rows, tile=tile, heads=GROUP_HEADS, wb_quant="divide", wb_out=F32
    )
    sw = prefill_swa.SwaSpec(rows)
    cs = prefill_core.CoreSpec(rows=rows, has_main=has_main, heads=GROUP_HEADS, bq=bq)
    chunks = _collective_chunks(stripe)
    tile_rows = math.gcd(32, stripe // chunks)  # sum tiles dividing a chunk
    ag = prefill_collectives.StripeSpec(
        stripe, HIDDEN, chunks=chunks, tile_rows=tile_rows
    )
    rs = prefill_collectives.StripeSpec(
        stripe, HIDDEN, chunks=chunks, tile_rows=tile_rows
    )
    smem, vmem, hbm = pltpu.SMEM, pltpu.MemorySpace.VMEM, pltpu.HBM
    banks = max(len(swa_banks), 1)

    def params(collective=False):
        return prefill_build.compiler_params(
            collective_id=collectives.COLLECTIVE_ID if collective else None,
            vmem_limit_bytes=VMEM_LIMIT,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        )

    # Call 1: gather the input, Q-A|KV, the SWA rows, Q-B.
    qa_s_, qb_s_ = spec.qa_scratch(), spec.qb_scratch()
    pers = {k: v for k, v in spec.persistent().items() if k != "ymax"}
    top1 = {
        **{"p_" + k: v for k, v in pers.items()},
        **{"s_" + k: v for k, v in sw.scratch().items()},
        **{"b_" + k: v for k, v in qb_s_.items()},
        **{"g_" + k: v for k, v in ag.sems().items()},
        "x_sem": pltpu.SemaphoreType.DMA((1,)),
    }
    names1 = list(top1)

    def kernel_in(count_ref, meta, swa_pages, x, rope, *args):
        from vllm_torchtpu.megakernel.deepseek_v41.kernels import layered

        pool_refs, args = args[:banks], args[banks:]
        qa_w, qa_s, qa_g, qb_w, qb_s, x_all, qr, kv_out, q, win_swa, kvw, *rest = args
        pool = (
            layered.Banked(tuple(pool_refs), tuple(swa_banks))
            if len(swa_banks) > 1
            else pool_refs[0]
        )
        refs = dict(zip(names1, rest))
        p = {k[2:]: v for k, v in refs.items() if k.startswith("p_")}
        srefs = {k[2:]: v for k, v in refs.items() if k.startswith("s_")}
        sems = {k[2:]: v for k, v in refs.items() if k.startswith("g_")}
        rank = lax.axis_index(axis)
        weights = {"qa_w": qa_w, "qa_s": qa_s, "qa_g": qa_g, "qb_w": qb_w, "qb_s": qb_s}
        swa_rows = prefill_swa.SwaRows(sw, srefs, meta, 0, 1)
        qb_phase = QB(
            spec, weights, {k[2:]: v for k, v in refs.items() if k.startswith("b_")}
        )
        stripes = _Stripes(x_all, stripe)

        @pl.loop(0, count_ref[0])
        def _(i):
            layer = lax.rem(count_ref[1] + i, layers)
            # Every rank is in this iteration: the gather may write its rows.
            collectives.barrier(rank, ranks)

            def qa(*scoped):
                phase = QaKv(spec, weights, dict(zip(qa_s_, scoped)))
                phase.start(layer)
                qb_phase.start(layer)
                own = pltpu.make_async_copy(x, stripes.at[rank], refs["x_sem"].at[0])
                own.start()
                own.wait()
                prefill_collectives.all_gather(ag, rank, stripes, sems)
                phase(x_all, layer, rope, qr, p)

            pl.run_scoped(qa, *qa_s_.values())
            swa_rows.write_own(p["kv"], kvw)
            swa_rows.write_pool(pool, swa_pages, layer, kvw)
            qb_phase(layer, rope, p, q)
            swa_rows.drain(p["kv"], kvw, halo=False)
            swa_rows.visible(kvw, win_swa)
            kv_out[...] = p["kv"][...]

    call_in = pl.pallas_call(
        kernel_in,
        out_shape=(
            jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
            jax.ShapeDtypeStruct((rows, Q_LORA), BF16),
            jax.ShapeDtypeStruct((rows, HEAD_DIM), F32),
            jax.ShapeDtypeStruct((rows, GROUP_HEADS, HEAD_DIM), BF16),
            jax.ShapeDtypeStruct(
                (prefill_swa.PIECES, prefill_swa.WINDOW, HEAD_DIM), BF16
            ),
            jax.ShapeDtypeStruct((sw.kvw_rows, HEAD_DIM), F32),
        ),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 3
        + [pl.BlockSpec(memory_space=hbm), pl.BlockSpec(memory_space=vmem)]
        + [pl.BlockSpec(memory_space=hbm)] * (banks + 5),
        out_specs=(
            pl.BlockSpec(memory_space=hbm),
            pl.BlockSpec(memory_space=hbm),
            pl.BlockSpec(memory_space=vmem),
            *[pl.BlockSpec(memory_space=hbm)] * 3,
        ),
        scratch_shapes=[top1[n] for n in names1],
        compiler_params=params(collective=True),
        name="dsv41_prefill_dec_in",
    )

    # Call 2: the core on the shard's heads.
    core_s = cs.scratch()
    names2 = list(core_s)

    def kernel_core(
        count_ref, tiles, counts, q, words, scales, kvw, rope, sink, o, *rest
    ):
        c = prefill_core.PrefillCore(cs, dict(zip(names2, rest)), tiles, counts)

        @pl.loop(0, count_ref[0])
        def _(i):
            c(q, words, scales, kvw, rope, sink, o)

    call_core = pl.pallas_call(
        kernel_core,
        out_shape=jax.ShapeDtypeStruct((rows, GROUP_HEADS, HEAD_DIM), BF16),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 3
        + [pl.BlockSpec(memory_space=hbm)] * 5
        + [pl.BlockSpec(memory_space=vmem)],
        out_specs=pl.BlockSpec(memory_space=hbm),
        scratch_shapes=[core_s[n] for n in names2],
        compiler_params=params(),
        name=f"dsv41_prefill_dec_core_{'main' if has_main else 'swa'}",
    )

    # Call 3: wo_a, wo_b partial, reduce-scatter.
    wa_s_, wb_s_ = spec.wa_scratch(), spec.wb_scratch()
    top3 = {
        **{"w_" + k: v for k, v in wb_s_.items()},
        **{"r_" + k: v for k, v in rs.sems().items()},
        **{"t_" + k: v for k, v in rs.sum_scratch(3).items()},
    }
    names3 = list(top3)

    def kernel_out(
        count_ref, o, wa, sa, wb, sb, out, y, partial, wire, inbox, ymax, *rest
    ):
        weights = {"wa": wa, "sa": sa, "wb": wb, "sb": sb}
        pers_ = {"ymax": ymax}
        refs = dict(zip(names3, rest))
        wb_r = {k[2:]: v for k, v in refs.items() if k.startswith("w_")}
        sems = {k[2:]: v for k, v in refs.items() if k.startswith("r_")}
        work = {k[2:]: v for k, v in refs.items() if k.startswith("t_")}
        rank = lax.axis_index(axis)

        @pl.loop(0, count_ref[0])
        def _(i):
            layer = lax.rem(count_ref[1] + i, layers)
            # Every rank is in this iteration: the scatter may write inboxes.
            collectives.barrier(rank, ranks)

            def proj_a(*scoped):
                p = OutProj(spec, weights, dict(zip(wa_s_, scoped)), wb_r)
                p.start_a(layer)
                p.start_b(layer)
                p.project_a(layer, o, y, pers_)

            pl.run_scoped(proj_a, *wa_s_.values())
            OutProj(spec, weights, {}, wb_r).project_b(layer, y, partial, pers_)
            prefill_collectives.reduce_scatter(
                rs, rank, _Stripes(partial, stripe), out, wire, inbox, sems, work
            )

    call_out = pl.pallas_call(
        kernel_out,
        out_shape=(
            jax.ShapeDtypeStruct((stripe, HIDDEN), BF16),
            jax.ShapeDtypeStruct((rows, O_LORA), BF16),
            jax.ShapeDtypeStruct((rows, HIDDEN), F32),
            jax.ShapeDtypeStruct((ranks, stripe, HIDDEN), BF16),
            jax.ShapeDtypeStruct((ranks, stripe, HIDDEN), BF16),
        ),
        in_specs=[pl.BlockSpec(memory_space=smem)]
        + [pl.BlockSpec(memory_space=hbm)] * 5,
        out_specs=tuple(pl.BlockSpec(memory_space=hbm) for _ in range(5)),
        scratch_shapes=[pltpu.VMEM((rows, 1), F32)] + [top3[n] for n in names3],
        compiler_params=params(collective=True),
        name="dsv41_prefill_dec_out",
    )

    per_rank = P(axis)

    def sharded(fn, ranked: int, replicated: int):
        def local(count, *ops):
            mine = [op[0] for op in ops[:ranked]]
            outs = fn(count, *mine, *ops[ranked:])
            outs = outs if isinstance(outs, tuple) else (outs,)
            return tuple(o[None] for o in outs)

        return prefill_build.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P(),) + (per_rank,) * ranked + (P(),) * replicated,
                out_specs=per_rank,
                check_vma=False,
            )
        )

    def in_ranked(count, x, qb_w, qb_s, meta, rope, swa_pages, *rest):
        pool, (qa_w, qa_s, qa_g) = rest[:banks], rest[banks:]
        return call_in(
            count, meta, swa_pages, x, rope, *pool, qa_w, qa_s, qa_g, qb_w, qb_s
        )

    def core_ranked(count, q, words, scales, kvw, sink, tiles, counts, rope):
        return call_core(count, tiles, counts, q, words, scales, kvw, rope, sink)

    # x, qb_w, qb_s | meta, rope, swa_pages, the pool, qa_*
    f_in = sharded(in_ranked, 3, 3 + banks + 3)
    f_core = sharded(
        core_ranked, 5, 3
    )  # q, words, scales, kvw, sink | tiles, counts, rope
    f_out = sharded(call_out, 5, 0)  # o, wa, sa, wb, sb (the shard's own scales)

    def whole(
        count, meta, tiles, counts, x, rope, words, scales, sink, swa_pages, *rest
    ):
        pool, (qa_w, qa_s, qa_g, qb_w, qb_s, wa, sa, wb, sb) = (
            rest[:banks],
            rest[banks:],
        )
        _, qr, kv, q, win_swa, kvw = f_in(
            count, x, qb_w, qb_s, meta, rope, swa_pages, *pool, qa_w, qa_s, qa_g
        )
        (o,) = f_core(count, q, words, scales, kvw, sink, tiles, counts, rope)
        out, y, partial, _, _ = f_out(count, o, wa, sa, wb, sb)
        return out, qr, kv, q, o, win_swa, kvw, y, partial

    whole_jit = prefill_build.jit(whole)
    whole_jit.parts = (f_in, f_core, f_out)  # type: ignore[attr-defined]
    return whole_jit


def boundaries_call(mesh, rows: int, boundaries: int, group: int = MHC_GROUP):
    """The fused mHC boundary over every rank's own rows (``mhc_call`` per
    rank): ``f(iterations, x, residual, pre, post, comb, fn, params)`` with
    per-rank operands stacked on a leading rank axis and the boundary weights
    replicated -> ``(residual, value, pre, post, comb)`` per rank."""
    from jax.sharding import PartitionSpec as P

    (axis,) = mesh.axis_names
    call = mhc_call(rows, boundaries, group=group)

    def local(count, x, res, pre, post, comb, fn, params):
        outs = call(count, x[0], res[0], pre[0], post[0], comb[0], fn, params)
        return tuple(o[None] for o in outs)

    per_rank = P(axis)
    return prefill_build.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(),) + (per_rank,) * 5 + (P(),) * 2,
            out_specs=per_rank,
            check_vma=False,
        )
    )
