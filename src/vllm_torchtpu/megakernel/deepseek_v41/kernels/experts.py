# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router and routed experts in the stock ``fused_ep_w4a8`` numerics.

Stock weights (the load-time conversion of the checkpoint MXFP4): ``w13``
``[E, 5120, 2 * 2560]`` and ``w2`` ``[E, 2560, 5120]`` FP4 E2M1, contraction
major, the intermediate padded from 2304 to 2560, with one FP32 scale per
512-row contraction block and column (Four-Over-Six). Four-bit values travel
as u32 words of eight consecutive contraction rows (``[E, K / 8, N]``, the
stock arrays bitcast), and each 512-row block is widened to FP8 in VMEM.

One expert visit (``RoutedExperts.visit``), as the stock expert body:

* ``acc1 = sum_b (q[:, b] @ fp8(w13[b])) * w1s[b]`` over contraction blocks,
  ``q`` the activation rows quantized per row to FP8 (BF16 reduce and apply);
* gate and up times the row scale, ``silu(min(gate, 10)) * clip(up, 10)`` in
  FP32, rounded to BF16, quantized per row to FP8 over the intermediate;
* ``acc2 = sum_b (mid[:, b] @ fp8(w2[b])) * w2s[b]``; the expert's term is
  ``acc2 * mid_scale`` times the row's routing weight, accumulated in FP32
  into the routed partial ``[rows, 5120]`` that joins the MoE all-reduce.

Layouts (``ExpertSpec.layout``):

* ``ep``: rank ``r`` holds experts ``48 r .. 48 r + 47`` whole, exactly the
  stock per-device arrays (``w1s`` / ``w2s`` row-padded flat: 16 and 8 rows
  per expert). An expert streams as 15 chunks of 512 contraction rows (10 of
  gate/up, 5 of down) through one ring. With ``fp8_wire`` the output row is
  rounded to BF16 and quantized per row to FP8 before the weighting (the
  stock push to the token's owner); without, the FP32 term is weighted.
* ``tp``: the logical intermediate split over ``split`` ranks, the experts
  over the ``ranks / split`` groups of them: a rank holds columns ``width * t
  .. width * (t + 1) - 1`` (``t`` its position in the group) of its group's
  experts, one u32 blob ``[blob_rows, blob_lanes]`` per expert (one copy per
  visit; :func:`pack_tp`). The intermediate is quantized with this rank's row
  maximum (the stock maximum spans all ranks) and the partial output goes to
  the all-reduce without the FP8 wire. The down product is one contraction
  over a block-masked LHS: the intermediate rows before the rank's block
  boundary, then the rows after it, so every result row popped is live and
  each group takes its block's scale.

Experts stream through a ring that runs across visits (and layers): the
next visits' copies are issued as slots free, so the first copy of a layer
leaves during the previous layer when the caller prefetches it.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import layered
from .common import dot_f32, round_up

BF16, F32, FP8, U32 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn, jnp.uint32
U8 = jnp.uint8
FP4 = jnp.float4_e2m1fn
FP8_MAX = 448.0
BLOCK = 512  # contraction rows per FP4 scale block
PACK = 8  # FP4 values per u32 word along the contraction
LANES = 128
LHS_ROWS = 32
SWIGLU_LIMIT = 10.0
TOPK = 6
ROUTE_SCALE = 1.5
LAYOUTS = ("ep", "tp")
SPLIT = 4  # TP: ranks one expert's columns are split over
EP_WORDS = ("u32", "u8")
SCALE_LAYOUTS = ("flat", "blocked")
NEG = -3.0e38  # the stock selector's sentinel
VMEM_LIMIT = 60 << 20


@dataclasses.dataclass(frozen=True)
class ExpertSpec:
    """Routed experts of one rank: ``rows`` activation rows per visit."""

    layout: str
    rows: int
    hidden: int = 5120
    intermediate: int = 2560  # padded
    logical: int = 2304
    experts: int = 384
    ranks: int = 8
    split: int = SPLIT  # TP: ranks an expert's intermediate columns are split over
    slots: int = 4
    fp8_wire: bool = True  # EP: the stock FP8 output wire before the weighting
    # DMA priority (thread) of the copies issued ahead of the next-needed one,
    # so the first copy of a layer is not slowed by the ones queued behind it.
    ahead_priority: int = 0
    # EP weights as u32 words of 8 contraction rows ([E, K / 8, N], the fused
    # EP arrays bitcast) or u8 bytes of 2 ([E, K / 2, N], the stock GMM
    # arrays), and the block scales row-padded flat ([E * rows, N]) or as the
    # stock GMM's 4-D tables ([E, blocks, 1, N]).
    ep_words: str = "u32"
    ep_scale_layout: str = "flat"

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        if self.ep_words not in EP_WORDS or self.ep_scale_layout not in SCALE_LAYOUTS:
            raise ValueError(
                f"EP weights take {EP_WORDS} words and {SCALE_LAYOUTS} scales"
            )
        if self.rows % 8:
            raise ValueError("rows must be a multiple of 8")
        if self.hidden % BLOCK or self.intermediate % BLOCK:
            raise ValueError("hidden and intermediate must be whole 512-blocks")
        if self.layout == "tp" and (
            self.logical % self.split
            or self.ranks % self.split
            or self.tail_lanes not in (0, 64, LANES)
            or self.hidden % self.blob_lanes
        ):
            raise ValueError("the per-rank intermediate must be whole 32-lane quarters")

    @property
    def width(self) -> int:
        """Intermediate columns of one rank's visit."""
        return self.intermediate if self.layout == "ep" else self.logical // self.split

    @property
    def local_experts(self) -> int:
        groups = self.ranks if self.layout == "ep" else self.ranks // self.split
        return self.experts // groups

    @property
    def lhs_rows(self) -> int:
        return round_up(self.rows, LHS_ROWS)

    @property
    def gate_up_blocks(self) -> int:
        return self.hidden // BLOCK

    @property
    def down_blocks(self) -> int:
        return self.intermediate // BLOCK

    @property
    def chunks(self) -> int:
        """EP: ring chunks per expert visit."""
        return self.gate_up_blocks + self.down_blocks

    @property
    def gate_up_scale_rows(self) -> int:
        return round_up(self.gate_up_blocks, 8)

    @property
    def down_scale_rows(self) -> int:
        return round_up(self.down_blocks, 8)

    # TP: one expert's blob. The gate/up columns are whole lane tiles (gate and
    # up alternating) of ``blob_lanes``, then a tail of ``tail_lanes`` (half
    # gate, half up) folded into ``tail_rows`` rows of every block: along the
    # lane tiles its contraction rows run on, 128 output lanes wide (a 64-lane
    # tail: two halves of the block's contraction rows side by side).

    @property
    def blob_lanes(self) -> int:
        return 2 * (self.width // LANES) * LANES

    @property
    def tail_lanes(self) -> int:
        return 2 * (self.width % LANES)

    @property
    def tail_rows(self) -> int:
        return BLOCK // PACK * self.tail_lanes // self.blob_lanes

    @property
    def tail_at(self) -> int:
        return self.hidden // PACK

    @property
    def scales_at(self) -> int:
        """The block scales of the main columns, one row per block; then the
        tail's, one lane tile per block."""
        return self.tail_at + self.gate_up_blocks * self.tail_rows

    @property
    def down_at(self) -> int:
        tiles = self.blob_lanes // LANES
        tail = -(-self.gate_up_blocks // tiles) if self.tail_lanes else 0
        return self.scales_at + round_up(self.gate_up_blocks + tail, 8)

    @property
    def down_group_rows(self) -> int:
        """Rows of one ``blob_lanes``-wide group of output columns: the down
        words, then the scales of the two 512-blocks the rank's rows can
        straddle."""
        return round_up(self.width // PACK + 2, 8)

    @property
    def blob_rows(self) -> int:
        groups = self.hidden // self.blob_lanes
        return self.down_at + groups * self.down_group_rows

    @property
    def word_rows(self) -> int:
        """EP: storage rows of one 512-row contraction block."""
        return BLOCK // (2 if self.ep_words == "u8" else PACK)

    @property
    def mid_rows(self) -> int:
        """LHS rows of the down product (TP: two row groups, one per block)."""
        if self.layout == "tp":
            return round_up(2 * self.rows, LHS_ROWS)
        return self.lhs_rows

    def shapes(
        self, layers: int
    ) -> dict[str, tuple[tuple[int, ...], jax.typing.DTypeLike]]:
        """HBM arrays of one rank: name -> (shape, dtype)."""
        e, h = self.local_experts, self.hidden
        if self.layout == "ep":
            n, rows = 2 * self.intermediate, self.word_rows
            words = U8 if self.ep_words == "u8" else U32
            out: dict[str, tuple[tuple[int, ...], jax.typing.DTypeLike]] = {
                "w13": ((layers, e, h * rows // BLOCK, n), words),
                "w1s": ((layers, e * self.gate_up_scale_rows, n), F32),
                "w2": ((layers, e, self.intermediate * rows // BLOCK, h), words),
                "w2s": ((layers, e * self.down_scale_rows, h), F32),
            }
            if self.ep_scale_layout == "blocked":
                out["w1s"] = ((layers, e, self.gate_up_blocks, 1, n), F32)
                out["w2s"] = ((layers, e, self.down_blocks, 1, h), F32)
            return out
        return {"w": ((layers, e, self.blob_rows, self.blob_lanes), U32)}

    def scratch(self) -> dict[str, Any]:
        h, s = self.hidden, self.slots
        refs = {
            "lhs": pltpu.VMEM((self.lhs_rows, h), FP8),
            "mid": pltpu.VMEM((self.mid_rows, round_up(self.width, LANES)), FP8),
            "acc1": pltpu.VMEM((self.rows, round_up(2 * self.width, LANES)), F32),
            "acc2": pltpu.VMEM((self.rows, h), F32),
        }
        if self.layout == "ep":
            width = max(2 * self.intermediate, h)
            words = U8 if self.ep_words == "u8" else U32
            refs["ring"] = pltpu.VMEM((s, self.word_rows, width), words)
            refs["ring_sem"] = pltpu.SemaphoreType.DMA((s,))
            if self.ep_scale_layout == "blocked":
                refs["w1s"] = pltpu.VMEM(
                    (2, self.gate_up_blocks, 1, 2 * self.width), F32
                )
                refs["w2s"] = pltpu.VMEM((2, self.down_blocks, 1, h), F32)
            else:
                refs["w1s"] = pltpu.VMEM(
                    (2, self.gate_up_scale_rows, 2 * self.width), F32
                )
                refs["w2s"] = pltpu.VMEM((2, self.down_scale_rows, h), F32)
            refs["scale_sem"] = pltpu.SemaphoreType.DMA((2, 2))
        else:
            refs["ring"] = pltpu.VMEM((s, self.blob_rows, self.blob_lanes), U32)
            refs["ring_sem"] = pltpu.SemaphoreType.DMA((s,))
        return refs

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch().items()
            if not name.endswith("_sem")
        )

    def bytes_per_visit(self) -> int:
        h = self.hidden
        if self.layout == "ep":
            n = 2 * self.intermediate
            gu, dn = self.gate_up_scale_rows, self.down_scale_rows
            if self.ep_scale_layout == "blocked":
                gu, dn = self.gate_up_blocks, self.down_blocks
            return (
                h // PACK * n * 4
                + self.intermediate // PACK * h * 4
                + (gu * n + dn * h) * 4
            )
        return self.blob_rows * self.blob_lanes * 4


def rowquant_fp8(x):
    """The stock per-row FP8 quantization: BF16 reduce and apply, FP32 scale
    ``amax / 448``; returns FP8 codes (``numerics.rowquant_fp8``: the reference
    step's form, scale ``amax * (1 / 448)``, values as FP32)."""
    x = x.astype(BF16)
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale = amax.astype(F32) / FP8_MAX
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    inverse = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
    q = jnp.where(usable, x * inverse.astype(BF16), jnp.zeros_like(x)).astype(FP8)
    return q, scale


def swiglu(gate, up):
    """``silu(min(gate, limit)) * clip(up, -limit, limit)`` in the operands'
    dtype at :data:`SWIGLU_LIMIT` (``numerics.swiglu``: FP32, any limit)."""
    gate = jnp.minimum(gate, SWIGLU_LIMIT)
    up = jnp.clip(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return jax.nn.silu(gate) * up


def _widen(words):
    """Packed contraction rows (u32 [rows, n] or u8) -> FP8 [8 * rows, n] (u8:
    2 * rows)."""
    return pltpu.bitcast(words, FP4).astype(FP8)


def _as_f32(words):
    return lax.bitcast_convert_type(words, F32)


class RoutedExperts:
    """One rank's expert visits over HBM ``weights`` (names of
    :meth:`ExpertSpec.shapes`) and scratch ``refs`` (:meth:`ExpertSpec.scratch`).

    A visit is identified by its global ring position ``g`` (visits issued
    before it, across layers); ``expert_of(g)`` and ``layer_of(g)`` give the
    expert and layer it reads (traced scalars, typically SMEM table reads).
    """

    def __init__(self, spec: ExpertSpec, weights: dict, refs: dict, rank):
        self.spec, self.weights, self.refs, self.rank = spec, weights, refs, rank

    # -- copies --------------------------------------------------------------

    def _ep_chunk(self, layer, expert, chunk, slot):
        spec, w, refs = self.spec, self.weights, self.refs
        rows = spec.word_rows
        if chunk < spec.gate_up_blocks:
            family, start = w["w13"], chunk * rows
            width = 2 * spec.intermediate
        else:
            family, start = w["w2"], (chunk - spec.gate_up_blocks) * rows
            width = spec.hidden
        target = refs["ring"].at[slot, :, pl.ds(0, width)]
        return layered.copy(
            family,
            layer,
            (expert, pl.ds(start, rows)),
            target,
            refs["ring_sem"].at[slot],
        )

    def _ep_scales(self, layer, expert, parity):
        spec, w, refs = self.spec, self.weights, self.refs
        gu, dn = spec.gate_up_scale_rows, spec.down_scale_rows
        if spec.ep_scale_layout == "blocked":
            index13, index2 = (expert,), (expert,)
        else:
            index13, index2 = (pl.ds(expert * gu, gu),), (pl.ds(expert * dn, dn),)
        return (
            layered.copy(
                w["w1s"],
                layer,
                index13,
                refs["w1s"].at[parity],
                refs["scale_sem"].at[parity, 0],
            ),
            layered.copy(
                w["w2s"],
                layer,
                index2,
                refs["w2s"].at[parity],
                refs["scale_sem"].at[parity, 1],
            ),
        )

    def _tp_copy(self, layer, expert, slot):
        refs = self.refs
        return layered.copy(
            self.weights["w"],
            layer,
            (expert,),
            refs["ring"].at[slot],
            refs["ring_sem"].at[slot],
        )

    def _issue_ep(self, g, chunk: int, expert_of, layer_of, priority: int = 0):
        """Start chunk ``chunk`` of visit ``g`` (and its scales with chunk 0)."""
        spec = self.spec
        slot = lax.rem(g * spec.chunks + chunk, spec.slots)
        layer, expert = layer_of(g), expert_of(g)
        self._ep_chunk(layer, expert, chunk, slot).start(priority=priority)
        if chunk == 0:
            for copy in self._ep_scales(layer, expert, lax.rem(g, 2)):
                copy.start(priority=priority)

    def _issue_tp(self, g, expert_of, layer_of, priority: int = 0):
        slot = lax.rem(g, self.spec.slots)
        self._tp_copy(layer_of(g), expert_of(g), slot).start(priority=priority)

    def start(self, first, count, expert_of, layer_of) -> None:
        """Issue the copies of visits ``first ..`` that fit the ring (``count``
        visits exist from ``first``); the first copy at priority 0, the rest at
        ``ahead_priority``."""
        spec = self.spec
        ahead = spec.ahead_priority
        if spec.layout == "tp":
            for j in range(spec.slots):

                @pl.when(j < count)
                def _(j=j):
                    self._issue_tp(
                        first + j, expert_of, layer_of, 0 if j == 0 else ahead
                    )

            return
        if spec.slots > spec.chunks:
            raise ValueError("an EP ring holds at most one visit's chunks")

        @pl.when(count > 0)
        def _():
            for chunk in range(spec.slots):
                self._issue_ep(
                    first, chunk, expert_of, layer_of, 0 if chunk == 0 else ahead
                )

    # -- one visit ------------------------------------------------------------

    def visit(self, g, expert_of, layer_of, last, row_scale, weights) -> None:
        """Visit ``g``: FP8 activation rows already in ``lhs``, their FP32
        ``row_scale`` [rows, 1] and routing ``weights`` [rows, 1]; leaves the
        weighted term in ``acc2``. Refills the ring up to visit ``last``
        (exclusive)."""
        if self.spec.layout == "ep":
            self._visit_ep(g, expert_of, layer_of, last, row_scale, weights)
        else:
            self._visit_tp(g, expert_of, layer_of, last, row_scale, weights)

    def _refill_ep(self, g, chunk: int, last, expert_of, layer_of):
        """After chunk ``chunk`` of visit ``g``: issue the position ``slots``
        ahead, if it belongs to a visit before ``last``."""
        ahead = chunk + self.spec.slots
        visit, target = (
            (g, ahead)
            if ahead < self.spec.chunks
            else (
                g + 1,
                ahead - self.spec.chunks,
            )
        )

        @pl.when(visit < last)
        def _():
            self._issue_ep(visit, target, expert_of, layer_of, self.spec.ahead_priority)

    def _activate(self, row_scale, gate, up):
        return swiglu(gate * row_scale, up * row_scale).astype(BF16)

    def _quantize_mid(self, chunks, split=None):
        """mid FP8 of the BF16 intermediate ``chunks`` (list of [rows, w]) with
        the stock row quantization over all of them; returns the row scale.
        With ``split`` (TP), rows ``rows .. 2 rows`` hold the columns from
        ``split`` on and rows ``0 .. rows`` the columns before it."""
        spec, refs = self.spec, self.refs
        amax = functools.reduce(
            jnp.maximum, [jnp.max(jnp.abs(c), axis=-1, keepdims=True) for c in chunks]
        )
        scale = amax.astype(F32) / FP8_MAX
        usable = jnp.isfinite(scale) & (scale > 0)
        scale = jnp.where(usable, scale, 0.0)
        inverse = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
        inverse = inverse.astype(BF16)
        mid = [jnp.where(usable, c * inverse, jnp.zeros_like(c)) for c in chunks]
        value = jnp.concatenate(mid, axis=1)
        width = value.shape[1]
        pad = refs["mid"].shape[1] - width
        if pad:
            value = jnp.concatenate([value, jnp.zeros((spec.rows, pad), BF16)], axis=1)
        filled = spec.rows
        if split is None:
            refs["mid"][: spec.rows] = value.astype(FP8)
        else:
            column = lax.broadcasted_iota(jnp.int32, value.shape, 1)
            zero = jnp.zeros_like(value)
            refs["mid"][: spec.rows] = jnp.where(column < split, value, zero).astype(
                FP8
            )
            refs["mid"][spec.rows : 2 * spec.rows] = jnp.where(
                column < split, zero, value
            ).astype(FP8)
            filled = 2 * spec.rows
        if spec.mid_rows > filled:
            refs["mid"][filled:] = jnp.zeros(
                (spec.mid_rows - filled, refs["mid"].shape[1]), FP8
            )
        return scale

    def _visit_ep(self, g, expert_of, layer_of, last, row_scale, weights):
        spec, refs = self.spec, self.refs
        parity = lax.rem(g, 2)
        layer, expert = layer_of(g), expert_of(g)
        scale_copies = self._ep_scales(layer, expert, parity)

        def words(chunk):
            slot = lax.rem(g * spec.chunks + chunk, spec.slots)
            self._ep_chunk(layer, expert, chunk, slot).wait()
            return refs["ring"].at[slot]

        for b in range(spec.gate_up_blocks):
            block = words(b)
            if b == 0:
                for copy in scale_copies:
                    copy.wait()
            for c0 in range(0, 2 * spec.width, 1024):
                columns = slice(c0, min(c0 + 1024, 2 * spec.width))
                w = self._weights(block, BLOCK, columns)
                s = self._scale(refs["w1s"], parity, b, columns)
                lhs = refs["lhs"][:, b * BLOCK : (b + 1) * BLOCK]
                part = dot_f32(lhs, w)[: spec.rows] * s
                if b == 0:
                    refs["acc1"][:, columns] = part
                else:
                    refs["acc1"][:, columns] += part
            self._refill_ep(g, b, last, expert_of, layer_of)
        mid_scale = self._ep_intermediate(row_scale)
        for b in range(spec.down_blocks):
            chunk = spec.gate_up_blocks + b
            block = words(chunk)
            active = min(BLOCK, spec.logical - b * BLOCK)
            w = self._weights(block, active, slice(0, spec.hidden))
            lhs = refs["mid"][:, b * BLOCK : b * BLOCK + active]
            scale = self._scale(refs["w2s"], parity, b, slice(None))
            part = dot_f32(lhs, w)[: spec.rows] * scale
            if b == 0:
                refs["acc2"][...] = part
            else:
                refs["acc2"][...] += part
            self._refill_ep(g, chunk, last, expert_of, layer_of)
        if not spec.fp8_wire:
            refs["acc2"][...] = (refs["acc2"][...] * mid_scale) * weights
            return
        down = (refs["acc2"][...] * mid_scale).astype(BF16)
        q, s = rowquant_fp8(down)
        refs["acc2"][...] = q.astype(F32) * (s * weights)

    def _weights(self, block, rows: int, columns):
        """FP8 [rows, columns] of the first ``rows`` contraction rows of a ring
        slot (u32 or u8 storage, bitcast to FP4 in VMEM)."""
        per = 2 if self.spec.ep_words == "u8" else PACK
        return _widen(block[: rows // per, columns])

    def _scale(self, ref, parity, b: int, columns):
        if self.spec.ep_scale_layout == "blocked":
            return ref[parity, b, :, columns]
        return ref[parity, b : b + 1, columns]

    def _ep_intermediate(self, row_scale):
        spec, refs = self.spec, self.refs
        chunks = []
        for c0 in range(0, spec.logical, BLOCK):
            c1 = min(c0 + BLOCK, spec.logical)
            gate = refs["acc1"][:, c0:c1]
            up = refs["acc1"][:, spec.width + c0 : spec.width + c1]
            chunks.append(self._activate(row_scale, gate, up))
        return self._quantize_mid(chunks)

    def _visit_tp(self, g, expert_of, layer_of, last, row_scale, weights):
        acc1 = self.tp_gate_up(g, expert_of, layer_of)
        self.tp_down(g, acc1, expert_of, layer_of, last, row_scale, weights)

    def tp_gate_up(self, g, expert_of, layer_of):
        """Expert-TP visit ``g``'s gate/up product, FP32 ``[rows, 2 width]``
        padded to whole lane tiles (a value), once its ring copy has landed."""
        spec, refs = self.spec, self.refs
        slot = lax.rem(g, spec.slots)
        self._tp_copy(layer_of(g), expert_of(g), slot).wait()
        blob = refs["ring"].at[slot]
        per = BLOCK // PACK
        acc1 = None
        for b in range(spec.gate_up_blocks):
            row = spec.scales_at + b
            scale = _as_f32(blob[row : row + 1, :])
            lhs = refs["lhs"][:, b * BLOCK : (b + 1) * BLOCK]
            part = dot_f32(lhs, _widen(blob[b * per : (b + 1) * per, :]))[: spec.rows]
            part = part * scale
            if spec.tail_lanes:
                tail = self._tp_tail(blob, b)
                part = jnp.concatenate([part, tail], axis=1)
            acc1 = part if acc1 is None else acc1 + part
        return acc1

    def _tp_tail(self, blob, b: int):
        """Block ``b``'s product of the gate/up tail, scaled: one lane tile."""
        spec, refs = self.spec, self.refs
        tiles = spec.blob_lanes // LANES
        at = spec.tail_at + b * spec.tail_rows
        w = jnp.concatenate(
            [
                _widen(blob[at : at + spec.tail_rows, t * LANES : (t + 1) * LANES])
                for t in range(tiles)
            ],
            axis=0,
        )
        k = w.shape[0]
        parts = [
            dot_f32(refs["lhs"][:, c : c + k], w)[: spec.rows]
            for c in range(b * BLOCK, (b + 1) * BLOCK, k)
        ]
        tail = parts[0]
        if len(parts) == 2:
            tail = parts[0] + pltpu.roll(parts[1], LANES // 2, 1)
        row = spec.scales_at + spec.gate_up_blocks + b // tiles
        lane = b % tiles * LANES
        return tail * _as_f32(blob[row : row + 1, lane : lane + LANES])

    def tp_down(self, g, acc1, expert_of, layer_of, last, row_scale, weights):
        """Expert-TP visit ``g`` from its gate/up ``acc1``: SwiGLU, the
        intermediate quantization and the down product leave the weighted term
        in ``acc2``; then its ring slot takes visit ``g + slots``."""
        spec, refs = self.spec, self.refs
        slot = lax.rem(g, spec.slots)
        chunks = []
        for t in range(0, spec.blob_lanes // LANES, 2):
            gate = acc1[:, t * LANES : (t + 1) * LANES]
            up = acc1[:, (t + 1) * LANES : (t + 2) * LANES]
            chunks.append(self._activate(row_scale, gate, up))
        if spec.tail_lanes:
            half = spec.tail_lanes // 2
            tail = acc1[:, spec.blob_lanes :]
            up = pltpu.roll(tail, LANES - half, 1)
            lane = lax.broadcasted_iota(jnp.int32, tail.shape, 1)
            value = self._activate(row_scale, tail, up)
            chunks.append(jnp.where(lane < half, value, jnp.zeros_like(value)))
        # A rank's rows straddle at most one 512-block boundary: one row group
        # per block, each scaled by its block after the shared contraction.
        mid_scale = self._quantize_mid(chunks, self.tp_split())
        blob = refs["ring"].at[slot]
        rows_k = spec.width // PACK
        lhs = refs["mid"][:, : spec.width]
        r, lanes = spec.rows, spec.blob_lanes
        for c in range(spec.hidden // lanes):
            at = spec.down_at + c * spec.down_group_rows
            part = dot_f32(lhs, _widen(blob[at : at + rows_k, :]))
            seg = _as_f32(blob[at + rows_k : at + rows_k + 2, :])
            acc2 = part[:r] * seg[0:1] + part[r : 2 * r] * seg[1:2]
            refs["acc2"][:, c * lanes : (c + 1) * lanes] = (acc2 * mid_scale) * weights
        self._refill_tp(g, last, expert_of, layer_of)

    def _refill_tp(self, g, last, expert_of, layer_of):
        ahead = g + self.spec.slots

        @pl.when(ahead < last)
        def _():
            self._issue_tp(ahead, expert_of, layer_of, self.spec.ahead_priority)

    def tp_split(self):
        """Intermediate rows of this rank before its first 512-block boundary."""
        spec = self.spec
        start = lax.rem(self.rank, spec.split) * spec.width
        return jnp.minimum(spec.width, (start // BLOCK + 1) * BLOCK - start)


# -- router -------------------------------------------------------------------


def route(
    logits,
    bias,
    *,
    topk: int = TOPK,
    scale: float = ROUTE_SCALE,
    valid=None,
    width: int | None = None,
):
    """The stock decode router on FP32 ``logits`` [rows, experts]: sqrtsoftplus
    scores, top-``topk`` of score + bias by repeated max-and-mask (ties to the
    lowest id), weights normalized by the pairwise sum (an odd last pick adds
    on its own) and multiplied by ``scale``. A row that is not ``valid``
    ([rows, 1] bool) or has no finite logit routes nowhere: weight 0 and id
    ``experts``. Returns (weights [rows, width] FP32, ids [rows, width] int32),
    ``width`` (default ``topk``) columns of which the first ``topk`` are the
    picks and the rest weight 0, id ``experts``."""
    scores = jnp.sqrt(jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits))))
    x = scores + bias
    x = jnp.where(jnp.isnan(x), NEG, x)
    n = x.shape[1]
    lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    width = topk if width is None else width
    column = lax.broadcasted_iota(jnp.int32, (x.shape[0], width), 1)
    weights = jnp.zeros((x.shape[0], width), F32)
    ids = jnp.full((x.shape[0], width), n, jnp.int32)
    total = pair = None
    for j in range(topk):
        top = jnp.max(x, axis=1, keepdims=True)
        index = jnp.min(jnp.where(x == top, lane, n - 1), axis=1, keepdims=True)
        picked = lane == index
        weight = jnp.sum(jnp.where(picked, scores, 0.0), axis=1, keepdims=True)
        weights = jnp.where(column == j, weight, weights)
        ids = jnp.where(column == j, index, ids)
        if j % 2 == 0:
            pair = weight
            if j == topk - 1:
                total = pair if total is None else total + pair
        else:
            assert pair is not None
            total = pair + weight if total is None else total + (pair + weight)
        x = jnp.where(picked, NEG, x)
    assert total is not None
    weights = weights / jnp.maximum(total, 1e-20)
    if scale != 1.0:
        weights = weights * jnp.float32(scale)
    routes = jnp.max(jnp.where(jnp.isfinite(logits), 1, 0), axis=1, keepdims=True) > 0
    if valid is not None:
        routes = routes & valid
    return jnp.where(routes, weights, 0.0), jnp.where(routes, ids, n)


# -- kernel layout (host side) ----------------------------------------------


def pack_fp4(values: np.ndarray, words: str = "u32") -> np.ndarray:
    """FP4 E2M1 ``[..., K, N]`` -> u32 ``[..., K / 8, N]`` (nibble ``j`` of word
    ``r`` holding row ``8 r + j``, the bitcast of the fused EP arrays) or, with
    ``words="u8"``, u8 ``[..., K / 2, N]`` (row ``2 r`` in the low nibble, the
    stock GMM arrays)."""
    per, dtype = (2, np.uint8) if words == "u8" else (PACK, np.uint32)
    codes = (np.asarray(values).view(np.uint8) & 15).astype(dtype)
    *lead, k, n = codes.shape
    codes = codes.reshape(*lead, k // per, per, n)
    out = np.zeros((*lead, k // per, n), dtype)
    for j in range(per):
        out |= codes[..., j, :] << dtype(4 * j)
    return out


def pad_scale_rows(scales: np.ndarray, rows: int) -> np.ndarray:
    """``[E, blocks, N]`` -> the row-padded flat ``[E * rows, N]`` table."""
    e, blocks, n = scales.shape
    out = np.zeros((e, rows, n), np.float32)
    out[:, :blocks] = scales
    return out.reshape(e * rows, n)


def tp_columns(spec: ExpertSpec, rank: int) -> np.ndarray:
    """Columns of the stock w13 [.., 2 * 2560] in rank ``rank``'s blob order:
    gate and up alternate by lane tile, the tail half gate, half up."""
    lo = rank % spec.split * spec.width
    gate = np.arange(lo, lo + spec.width)
    up = spec.intermediate + gate
    order = []
    for start in range(0, spec.width, LANES):
        width = min(LANES, spec.width - start)
        order += [gate[start : start + width], up[start : start + width]]
    return np.concatenate(order)


def fold_tail(spec: ExpertSpec, words):
    """u32 gate/up tail ``[..., hidden / 8, tail_lanes]`` -> its folded rows
    ``[..., blocks * tail_rows, blob_lanes]``."""
    *lead, k, n = words.shape
    xp = np if isinstance(words, np.ndarray) else jnp
    tiles, per = spec.blob_lanes // LANES, BLOCK // PACK
    side = LANES // n  # halves of the block's rows side by side
    x = words.reshape(*lead, k // per, side, tiles, spec.tail_rows, n)
    d = len(lead)
    order = (*range(d + 1), d + 3, d + 2, d + 1, d + 4)
    x = xp.transpose(x, order)  # block, row, tile, side, lanes
    return x.reshape(*lead, k // per * spec.tail_rows, spec.blob_lanes)


def unfold_tail(spec: ExpertSpec, rows):
    """The inverse of :func:`fold_tail`."""
    *lead, k, _ = rows.shape
    xp = np if isinstance(rows, np.ndarray) else jnp
    n = spec.tail_lanes
    tiles, side = spec.blob_lanes // LANES, LANES // n
    x = rows.reshape(*lead, k // spec.tail_rows, spec.tail_rows, tiles, side, n)
    d = len(lead)
    x = xp.transpose(x, (*range(d + 1), d + 3, d + 2, d + 1, d + 4))
    return x.reshape(*lead, spec.hidden // PACK, n)


def pack_tp(spec: ExpertSpec, rank: int, w13, w1s, w2, w2s):
    """Stock arrays of one layer's experts (``w13`` FP4 [E, H, 2I], ``w1s`` [E,
    H/512, 2I], ``w2`` FP4 [E, I, H], ``w2s`` [E, I/512, H]) -> rank ``rank``'s
    blobs ``[E, blob_rows, blob_lanes]`` u32."""
    columns = tp_columns(spec, rank)
    e, lanes, blocks = w13.shape[0], spec.blob_lanes, spec.gate_up_blocks
    out = np.zeros((e, spec.blob_rows, lanes), np.uint32)
    words = pack_fp4(np.asarray(w13)[:, :, columns])
    scales = np.ascontiguousarray(np.asarray(w1s, np.float32)[:, :, columns])
    scales = scales.view(np.uint32)
    out[:, : spec.tail_at] = words[:, :, :lanes]
    out[:, spec.scales_at : spec.scales_at + blocks] = scales[:, :, :lanes]
    if spec.tail_lanes:
        out[:, spec.tail_at : spec.scales_at] = fold_tail(spec, words[:, :, lanes:])
        tiles = lanes // LANES
        for b in range(blocks):
            row = spec.scales_at + blocks + b // tiles
            lane = b % tiles * LANES
            out[:, row, lane : lane + spec.tail_lanes] = scales[:, b, lanes:]
    lo = rank % spec.split * spec.width
    down = pack_fp4(np.asarray(w2)[:, lo : lo + spec.width])
    segments = np.ascontiguousarray(
        np.asarray(w2s, np.float32)[:, [lo // BLOCK, (lo + spec.width - 1) // BLOCK]]
    ).view(np.uint32)
    k = spec.width // PACK
    for c in range(spec.hidden // lanes):
        at = spec.down_at + c * spec.down_group_rows
        columns = slice(c * lanes, (c + 1) * lanes)
        out[:, at : at + k] = down[:, :, columns]
        out[:, at + k : at + k + 2] = segments[:, :, columns]
    return out


def tp_scale_rows(spec: ExpertSpec) -> np.ndarray:
    """Which rows ``[blob_rows]`` of an expert-TP blob hold FP32 scales."""
    rows = np.zeros(spec.blob_rows, bool)
    rows[spec.scales_at : spec.down_at] = True
    k = spec.width // PACK
    for c in range(spec.hidden // spec.blob_lanes):
        at = spec.down_at + c * spec.down_group_rows + k
        rows[at : at + 2] = True
    return rows


# -- standalone wrapper -------------------------------------------------------


def experts_call(
    mesh,
    spec: ExpertSpec,
    layers: int,
    tokens: int,
    *,
    prefetch=True,
    pipelined=False,
    interpret=None,
):
    """Per-rank routed partials over a visit plan, timed by iterations.

    ``f(iterations, x, plan_expert, plan_rows, plan_weight, plan_count, *weights)``
    on ``mesh`` (one rank per device): ``x`` BF16 [tokens, H] replicated;
    ``plan_expert`` int32 [ranks * V] (local expert id per visit), ``plan_rows``
    int32 [ranks * V * rows] (token rows per visit, padded with any row),
    ``plan_weight`` FP32 [ranks * V * rows] (0 for padding), ``plan_count``
    int32 [ranks] visits per rank; with ``tokens`` up to ``rows`` every visit
    takes every row in order (dense feed) and ``plan_rows`` is not read. The
    weights are sharded by rank on their leading axis. Iteration ``i`` runs
    every visit of the plan on layer ``i % layers``. Returns the last partial
    [ranks * rows_p, H] FP32 (``rows_p``: tokens rounded up to 8).
    """
    from jax.sharding import PartitionSpec as P

    (axis,) = mesh.axis_names
    names = list(spec.scratch())
    shapes = spec.shapes(layers)
    weight_names = list(shapes)
    rows_p = round_up(tokens, 8)

    def kernel(count_ref, expert_ref, rows_ref, weight_ref, visits_ref, x_ref, *rest):
        weights = dict(zip(weight_names, rest[: len(weight_names)]))
        out_ref = rest[len(weight_names)]
        scratch = rest[len(weight_names) + 1 :]
        xq_ref, xs_ref, stage_ref, stage_scale_ref = scratch[:4]
        refs = dict(zip(names, scratch[4:]))
        rank = lax.axis_index(axis)
        experts = RoutedExperts(spec, weights, refs, rank)
        visits = visits_ref[0]
        count = count_ref[0]
        total = visits * count

        def expert_of(g):
            return expert_ref[lax.rem(g, visits)]

        def layer_of(g):
            return lax.rem(g // visits, layers)

        q, s = rowquant_fp8(x_ref[...])
        if rows_p > tokens:
            xq_ref[tokens:] = jnp.zeros((rows_p - tokens, spec.hidden), F32)
            xs_ref[tokens:] = jnp.zeros((rows_p - tokens, LANES), F32)
        xq_ref[:tokens] = q.astype(F32)
        xs_ref[:tokens] = jnp.broadcast_to(s, (tokens, LANES))
        out_ref[...] = jnp.zeros(out_ref.shape, F32)
        experts.start(
            0,
            jnp.minimum(total, spec.slots) if prefetch else visits,
            expert_of,
            layer_of,
        )
        lane = lax.broadcasted_iota(jnp.int32, (spec.rows, 1), 0)
        dense_feed = rows_p <= spec.rows
        stage_ref[...] = jnp.zeros(stage_ref.shape, F32)
        stage_scale_ref[...] = jnp.zeros(stage_scale_ref.shape, F32)
        if dense_feed:  # every visit takes all rows: one LHS for the layer
            refs["lhs"][...] = jnp.zeros(refs["lhs"].shape, FP8)
            refs["lhs"][:rows_p] = xq_ref[...].astype(FP8)
            dense_scale = xs_ref[:, 0:1]
            if spec.rows > rows_p:
                pad = jnp.zeros((spec.rows - rows_p, 1), F32)
                dense_scale = jnp.concatenate([dense_scale, pad], axis=0)

        if spec.layout == "tp" and dense_feed and prefetch and pipelined:

            def finish(g, acc1):
                v = lax.rem(g, visits)
                column = jnp.zeros((spec.rows, 1), F32)
                for i in range(spec.rows):
                    column = jnp.where(lane == i, weight_ref[v * spec.rows + i], column)
                experts.tp_down(
                    g, acc1, expert_of, layer_of, total, dense_scale, column
                )
                out_ref[...] += refs["acc2"][:rows_p]

            def body(g, acc1):
                ahead = experts.tp_gate_up(g, expert_of, layer_of)
                finish(g - 1, acc1)
                return ahead

            first = experts.tp_gate_up(0, expert_of, layer_of)
            finish(total - 1, lax.fori_loop(1, total, body, first))
            return

        @pl.loop(0, total)
        def _(g):
            v = lax.rem(g, visits)
            column = jnp.zeros((spec.rows, 1), F32)
            for i in range(spec.rows):
                column = jnp.where(lane == i, weight_ref[v * spec.rows + i], column)
            last = total if prefetch else (g // visits + 1) * visits
            if dense_feed:
                experts.visit(g, expert_of, layer_of, last, dense_scale, column)
                out_ref[...] += refs["acc2"][:rows_p]
            else:
                # Only the routed rows (nonzero weight) are gathered and
                # scattered; a padding row keeps the last visit's values,
                # which its zero weight cancels.
                for i in range(spec.rows):
                    r = rows_ref[v * spec.rows + i]

                    @pl.when(weight_ref[v * spec.rows + i] != 0)
                    def _(i=i, r=r):
                        stage_ref[i : i + 1] = xq_ref[pl.ds(r, 1), :]
                        stage_scale_ref[i : i + 1] = xs_ref[pl.ds(r, 1), :]

                refs["lhs"][: spec.rows] = stage_ref[...].astype(FP8)
                if spec.lhs_rows > spec.rows:
                    refs["lhs"][spec.rows :] = jnp.zeros(
                        (spec.lhs_rows - spec.rows, spec.hidden), FP8
                    )
                scale = stage_scale_ref[:, 0:1]
                experts.visit(g, expert_of, layer_of, last, scale, column)
                for i in range(spec.rows):
                    r = rows_ref[v * spec.rows + i]

                    @pl.when(weight_ref[v * spec.rows + i] != 0)
                    def _(i=i, r=r):
                        out_ref[pl.ds(r, 1), :] += refs["acc2"][i : i + 1]

            if not prefetch:

                @pl.when((v == visits - 1) & (g + 1 < total))
                def _():
                    experts.start(g + 1, visits, expert_of, layer_of)

    smem = pltpu.MemorySpace.SMEM
    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows_p, spec.hidden), F32),
        in_specs=[pl.BlockSpec(memory_space=smem)] * 5
        + [pl.BlockSpec(memory_space=vmem)]
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * len(weight_names),
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=[
            pltpu.VMEM((rows_p, spec.hidden), F32),
            pltpu.VMEM((rows_p, LANES), F32),
            pltpu.VMEM((spec.rows, spec.hidden), F32),
            pltpu.VMEM((spec.rows, LANES), F32),
            *(spec.scratch()[name] for name in names),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT, has_side_effects=True
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_experts_{spec.layout}",
    )

    def local(count, expert, rows, weight, visits, x, *weights):
        return call(count, expert, rows, weight, visits, x, *(w[0] for w in weights))

    sharded = [P(axis)] * len(weight_names)
    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P(axis), P(axis), P(axis), P(axis), P(), *sharded),
            out_specs=P(axis),
            check_vma=False,
        )
    )
