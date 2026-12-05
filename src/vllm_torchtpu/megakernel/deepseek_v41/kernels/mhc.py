# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mHC boundaries in the stock serving numerics, replicated on every rank.

The residual is four BF16 copies ``[rows, 4 * 5120]`` (copy ``j`` in columns
``j * 5120 .. (j + 1) * 5120``). Gates live with tokens on lanes, as the stock
gate kernel keeps them: ``pre`` and ``post`` ``[4, lanes]``, ``comb`` ``[4, 4,
lanes]`` (``comb[i, j]`` mixes copy ``i`` into copy ``j``), FP32. Rows are
padded to whole groups (``MhcSpec.group``); padded rows must hold finite values
(the post's block-diagonal product multiplies them by zero).

Boundary forms, each matching the stock op the serving path runs there:

* :meth:`Mhc.fused` (boundary B of every layer, boundary A from layer 1 except
  the Engram layers and layer 20): the stock ``shifted_post_pre_rms`` kernel.
  The previous sublayer's post as one block-diagonal BF16 product per 16-token
  group (the post and comb coefficients split into three BF16 parts), square
  sums from the rounded copies, the collapse with the incoming pre, RMSNorm
  with the weight multiplied in FP32, the mix logits as one BF16 product of
  the new residual with the packed ``fn`` (``hi | mid | lo``), and the
  Sinkhorn gates in the stock kernel's form, in 16-token groups as the stock
  kernel runs its 16- and 48-row decode buckets, or with ``MhcSpec.group`` 32
  in the 32-token groups it takes when its per-rank token count is a multiple
  of 32 (they round some residual elements one BF16 ulp differently). Past
  ``UNROLL_GROUPS`` groups the groups run in a loop.
* :meth:`Mhc.post` (boundary A of an Engram layer, before the injection, of
  layer 20, and the final collapse): the stock DSv4 post kernel, FP32 sums in
  the stock order.
* :meth:`Mhc.pre` (boundary A of an Engram layer, after the injection, and of
  layer 20, after the publication): the stock decode path (XLA): the same mix
  product, gates, the ``(s0 + s2) + (s1 + s3)`` collapse and the FP32-weight
  RMSNorm. Its square sums run in this kernel's order, not XLA's.
* :meth:`Mhc.final`: the post of layer 39's FFN, the collapse with its pre and
  the model norm in vLLM's form (normalized values rounded to BF16, then times
  the BF16 weight).
* :meth:`Mhc.publish` (boundary A of layer 20, between :meth:`Mhc.post` and
  :meth:`Mhc.pre`, the stock CED stage split): the encoder stage's
  publication input, ``attn_norm(collapse(h, pre))`` as TorchTPU compiles
  it, which layer 20's compressor reads instead of the attention input.
* :meth:`Mhc.first` (boundary A of layer 0): the residual is the embedding
  row in all four copies and every gate depends on the token alone, so the
  gates and the RMS factor come from a per-token table that
  :func:`first_boundary_table` builds with the stock XLA math; the normalized
  input is ``(x * rms) * weight`` as the stock RMSNorm forms it.

Per-boundary parameters come from one FP32 block ``[PARAM_ROWS, 128]``
(:func:`pack_params`): the norm weight in rows ``0..39`` (128 columns per
row), the 24 mix biases broadcast along lanes in rows ``40..63`` and the three
mix scales in rows ``64..66``.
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

from . import xla_forms
from .common import round_up

BF16, F32 = jnp.bfloat16, jnp.float32
HC = 4
HIDDEN = 5120
WIDTH = HC * HIDDEN
MIXES = HC * (HC + 2)
PARTS = 3
LANES = 128
GROUP = 16  # tokens per block-diagonal post product (the stock decode buckets)
GROUPS = (16, 32)  # the stock kernel's mix groups: 16, or 32 when T % 32 == 0
UNROLL_GROUPS = 8  # fused: groups unrolled up to this many, a loop beyond
LOOP_GROUPS = 4  # fused loop: groups per iteration (unrolled inside)
ROW_BLOCK = 128  # row-wise forms and the mix product: most rows per block
COLUMNS = 256  # residual columns per post product
FN_CHUNKS = 4  # DMAs per packed fn
NORM_ROWS = HIDDEN // LANES
BASE_ROW = NORM_ROWS
SCALE_ROW = BASE_ROW + MIXES
PARAM_ROWS = 72
SQUARE_LANE = PARTS * MIXES  # the transposed projection's free row for squares
VMEM_LIMIT = 60 << 20
STOCK_DECODE_ROWS = 48  # the stock DP8 decode's largest per-rank token bucket


def stock_group(stock_rows: int) -> int:
    """The mix group of the stock fused kernel for a call over ``stock_rows``
    tokens (a multiple of 16): its token tile is a multiple of 32 exactly when
    they are."""
    return 32 if stock_rows % 32 == 0 else 16


@dataclasses.dataclass(frozen=True)
class Constants:
    """The mHC constants of the model config (``REF/model.py``)."""

    rms_eps: float = 1e-20
    pre_eps: float = 1e-6
    sinkhorn_eps: float = 1e-6
    post_multiplier: float = 2.0
    repeats: int = 20
    norm_eps: float = 1e-20


@dataclasses.dataclass(frozen=True)
class MhcSpec:
    """Boundaries over ``rows`` real rows (1..384)."""

    rows: int
    constants: Constants = Constants()
    group: int = GROUP  # tokens per block-diagonal post product (GROUPS)

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"group must be one of {GROUPS}")

    @property
    def padded_rows(self) -> int:
        return round_up(self.rows, self.group)

    @property
    def groups(self) -> int:
        return self.padded_rows // self.group

    @property
    def lanes(self) -> int:
        """Gate lanes: tokens padded to whole lane tiles."""
        return round_up(self.padded_rows, LANES)

    def scratch(self) -> dict[str, Any]:
        """Scratch of one boundary site (weight slots: :meth:`weight_scratch`)."""
        rows, lanes = self.padded_rows, self.lanes
        return {
            "acts": pltpu.VMEM(((HC + 1) * self.group, HIDDEN), BF16),
            "squares": pltpu.VMEM((rows, 1), F32),
            "norm_squares": pltpu.VMEM((rows, 1), F32),
            "projection": pltpu.VMEM((lanes, LANES), F32),
        }

    @staticmethod
    def weight_scratch(slots: int = 1, param_slots: int | None = None):
        """Weight slots: the packed fn and the parameter block per slot."""
        param_slots = slots if param_slots is None else param_slots
        return {
            "fn": pltpu.VMEM((slots, WIDTH, LANES), BF16),
            "fn_sem": pltpu.SemaphoreType.DMA((slots, FN_CHUNKS)),
            "params": pltpu.VMEM((param_slots, PARAM_ROWS, LANES), F32),
            "params_sem": pltpu.SemaphoreType.DMA((param_slots,)),
        }

    def gate_scratch(self) -> dict[str, Any]:
        lanes = self.lanes
        return {
            "pre": pltpu.VMEM((HC, lanes), F32),
            "post": pltpu.VMEM((HC, lanes), F32),
            "comb": pltpu.VMEM((HC, HC, lanes), F32),
        }

    def vmem_bytes(self, slots: int = 1) -> int:
        """Scratch plus the caller-held residual, sublayer output, value and
        gates (the boundary's whole working set)."""
        rows = self.padded_rows
        total = 0
        for scratch in (
            self.scratch(),
            self.weight_scratch(slots),
            self.gate_scratch(),
        ):
            total += sum(
                math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
                for name, ref in scratch.items()
                if not name.endswith("_sem")
            )
        return total + rows * (WIDTH + 2 * HIDDEN) * 2


# -- the gates (the stock gate kernel's math, tokens on lanes) ---------------


def gates(mix, squares, params, constants: Constants):
    """``(pre, post, comb)`` from mix logits ``[24, L]`` and square sums ``[1,
    L]`` (``L`` a multiple of 128); ``params`` is the boundary's parameter
    block (a ref or value ``[PARAM_ROWS, 128]``)."""
    lanes = mix.shape[-1]
    reps = lanes // LANES
    base = params[BASE_ROW : BASE_ROW + MIXES, :]
    scale = params[SCALE_ROW : SCALE_ROW + 3, :]
    if reps > 1:
        base = jnp.concatenate([base] * reps, axis=1)
        scale = jnp.concatenate([scale] * reps, axis=1)
    m, c = HC, constants
    mixed = mix * lax.rsqrt(squares / (m * HIDDEN) + c.rms_eps)
    pre_logits = mixed[:m, :] * scale[0:1, :] + base[:m, :]
    pre = jax.nn.sigmoid(pre_logits) + c.pre_eps
    post_logits = mixed[m : 2 * m, :] * scale[1:2, :] + base[m : 2 * m, :]
    post = jax.nn.sigmoid(post_logits) * c.post_multiplier
    comb_logits = (mixed[2 * m :, :] * scale[2:3, :] + base[2 * m :, :]).reshape(
        m, m, lanes
    )
    comb = jax.nn.softmax(comb_logits, axis=1) + c.sinkhorn_eps
    comb = comb / (jnp.sum(comb, axis=0, keepdims=True) + c.sinkhorn_eps)
    for _ in range(c.repeats - 1):
        comb = comb / (jnp.sum(comb, axis=1, keepdims=True) + c.sinkhorn_eps)
        comb = comb / (jnp.sum(comb, axis=0, keepdims=True) + c.sinkhorn_eps)
    return pre, post, comb


def _rows_of(gate_rows, rows: int):
    """``[k, L]`` lanes-major gate rows -> ``[rows, k]`` per-token columns."""
    k, lanes = gate_rows.shape
    pad = round_up(k, 8) - k
    if pad:
        gate_rows = jnp.concatenate([gate_rows, jnp.zeros((pad, lanes), F32)])
    return gate_rows.T[:rows, :k]


def _lane_shift(start, lanes: int):
    """The roll that brings lane ``start`` (static or traced) to lane 0."""
    if isinstance(start, int):
        return (lanes - start) % lanes
    return lax.rem(lanes - start, lanes)


def _block_rows(rows: int):
    """Static row blocks ``(start, size)`` of the row-wise forms: the fewest
    blocks of at most ``ROW_BLOCK`` rows, in whole 16-row tiles."""
    if rows <= ROW_BLOCK:
        return [(0, rows)]
    count = -(-rows // ROW_BLOCK)
    size = round_up(-(-rows // count), 16)
    return [(r, min(size, rows - r)) for r in range(0, rows, size)]


# -- one boundary site --------------------------------------------------------


class Mhc:
    """The mHC boundaries of ``spec`` over its scratch ``refs`` (names of
    :meth:`MhcSpec.scratch` plus :meth:`MhcSpec.weight_scratch`). Every
    boundary reads its weights from weight slot ``slot``.

    ``fn_hbm`` [layers, 20480, 128] BF16 and ``params_hbm`` [layers,
    PARAM_ROWS, 128] FP32 are the packed per-boundary weights in HBM.
    """

    def __init__(self, spec: MhcSpec, refs: dict, fn_hbm=None, params_hbm=None):
        self.spec, self.refs = spec, refs
        self.fn_hbm, self.params_hbm = fn_hbm, params_hbm

    # weights in flight

    def _fn_copy(self, boundary, slot, chunk):
        assert self.fn_hbm is not None
        rows = WIDTH // FN_CHUNKS
        span = pl.ds(chunk * rows, rows)
        return pltpu.make_async_copy(
            self.fn_hbm.at[boundary, span],
            self.refs["fn"].at[slot, span],
            self.refs["fn_sem"].at[slot, chunk],
        )

    def _params_copy(self, boundary, slot):
        assert self.params_hbm is not None
        return pltpu.make_async_copy(
            self.params_hbm.at[boundary],
            self.refs["params"].at[slot],
            self.refs["params_sem"].at[slot],
        )

    def start(self, boundary, slot=0, *, fn: bool = True) -> None:
        """Issue the parameter block (and with ``fn`` the packed fn) of
        ``boundary`` into weight slot ``slot``: a prefetch the caller places
        behind the sublayer before the boundary."""
        self._params_copy(boundary, slot).start()
        if fn:
            self.start_fn(boundary, slot)

    def start_fn(self, boundary, slot=0) -> None:
        for chunk in range(FN_CHUNKS):
            self._fn_copy(boundary, slot, chunk).start()

    def wait_params(self, boundary, slot=0) -> None:
        self._params_copy(boundary, slot).wait()

    def wait_fn(self, boundary, slot=0) -> None:
        for chunk in range(FN_CHUNKS):
            self._fn_copy(boundary, slot, chunk).wait()

    # pieces

    def _coefficients(self, post_ref, comb_ref, group):
        """The stock block-diagonal post coefficients of one group (index
        static or traced): ``[4 G, 15 G]`` BF16 (G tokens), parts low to high,
        then zero columns to a multiple of 256."""
        size = self.spec.group
        start = group * size
        lanes = post_ref.shape[-1]
        shift = _lane_shift(start, lanes)
        p = pltpu.roll(post_ref[...], shift, axis=1)[:, :size]
        c = pltpu.roll(comb_ref[...], shift, axis=2)[:, :, :size]
        diagonal = jnp.eye(size, dtype=F32)
        cf = jnp.concatenate(
            [
                jnp.concatenate(
                    [p[j : j + 1, :] * diagonal]
                    + [c[i, j : j + 1, :] * diagonal for i in range(HC)],
                    axis=1,
                )
                for j in range(HC)
            ],
            axis=0,
        )
        pieces = []
        for _ in range(PARTS):
            bf = cf.astype(BF16)
            pieces.append(bf)
            cf = cf - bf.astype(F32)
        coeff = jnp.concatenate(pieces[::-1], axis=1)
        pad = -coeff.shape[1] % 256
        return jnp.pad(coeff, ((0, 0), (0, pad)))

    def _group_pre(self, pre_ref, group):
        """``[G, 4]`` pre columns of one group (index static or traced)."""
        size = self.spec.group
        lanes = pre_ref.shape[-1]
        shifted = pltpu.roll(pre_ref[...], _lane_shift(group * size, lanes), axis=1)
        return _rows_of(shifted[:, :LANES], size)

    def _post_group(self, x_ref, residual, coeff, pre_group, value_out, group):
        """Post, square sums and collapse of one group, in the stock order.

        ``pre_group`` [G, 4] are the group's pre columns. Writes the new
        copies into ``residual`` (rows of the group), the BF16 collapse into
        ``value_out`` and the square sums into scratch."""
        refs = self.refs
        acts = refs["acts"]
        size = self.spec.group
        rows = pl.ds(group * size, size)
        acts[:size, :] = x_ref[rows, :].astype(BF16)
        for i in range(HC):
            acts[pl.ds((i + 1) * size, size), :] = residual[
                rows, pl.ds(i * HIDDEN, HIDDEN)
            ]
        residual_squares = jnp.zeros((size, LANES), F32)
        value_squares = jnp.zeros((size, LANES), F32)
        pre_columns = [pre_group[:, j : j + 1] for j in range(HC)]
        k_pad = -PARTS * (HC + 1) * size % 256
        for ec in range(HIDDEN // COLUMNS):
            cs = pl.ds(ec * COLUMNS, COLUMNS)
            a = acts[:, cs]
            rhs = jnp.pad(jnp.concatenate([a] * PARTS, axis=0), ((0, k_pad), (0, 0)))
            result = lax.dot(coeff, rhs, preferred_element_type=F32).astype(BF16)
            terms = []
            for j in range(HC):
                bf = result[j * size : (j + 1) * size, :]
                residual[rows, pl.ds(j * HIDDEN + ec * COLUMNS, COLUMNS)] = bf
                for k in range(COLUMNS // LANES):
                    q = bf[:, k * LANES : (k + 1) * LANES].astype(F32)
                    residual_squares = residual_squares + q * q
                terms.append(pre_columns[j] * bf.astype(F32))
            value = functools.reduce(jnp.add, terms).astype(BF16)
            value_out[rows, cs] = value
            value_f32 = value.astype(F32)
            for k in range(COLUMNS // LANES):
                chunk = value_f32[:, k * LANES : (k + 1) * LANES]
                value_squares = value_squares + chunk * chunk
        refs["norm_squares"][rows, :] = jnp.sum(value_squares, axis=1, keepdims=True)
        refs["squares"][rows, :] = jnp.sum(residual_squares, axis=1, keepdims=True)

    def _norm_weight(self, ec: int, columns: int, slot):
        """Columns ``ec * columns ..`` of the norm weight as FP32 ``[1, columns]``."""
        params = self.refs["params"].at[slot]
        first = ec * columns // LANES
        return jnp.concatenate(
            [params[first + j : first + j + 1, :] for j in range(columns // LANES)],
            axis=1,
        )

    def _rms_norm_group(self, value_out, group, slot):
        """The stock fused kernel's in-place RMSNorm of one group."""
        size = self.spec.group
        rows = pl.ds(group * size, size)
        square = self.refs["norm_squares"][rows, :]
        inverse_rms = lax.rsqrt(square / HIDDEN + self.spec.constants.norm_eps)
        for ec in range(HIDDEN // COLUMNS):
            cs = pl.ds(ec * COLUMNS, COLUMNS)
            part = value_out[rows, cs].astype(F32)
            weight = self._norm_weight(ec, COLUMNS, slot)
            value_out[rows, cs] = (part * inverse_rms * weight).astype(BF16)

    def _mix_gates(self, residual, slot, squares, gates_out, fn_slot=None) -> None:
        """Mix logits of the new residual and the gates into ``gates_out``.

        ``squares`` [padded_rows, 1] are the residual square sums (stock
        order for :meth:`fused`); ``fn_slot``: the fn's slot (default ``slot``)."""
        spec, refs = self.spec, self.refs
        fn_slot = slot if fn_slot is None else fn_slot
        rows, lanes = spec.padded_rows, spec.lanes
        proj = refs["projection"]
        # The product is the same row by row, so row blocks keep the bits.
        for start, size in _block_rows(rows):
            projected = jnp.dot(
                residual[pl.ds(start, size), :],
                refs["fn"][fn_slot],
                preferred_element_type=F32,
            )
            lane = lax.broadcasted_iota(jnp.int32, projected.shape, 1)
            block = squares[start : start + size]
            proj[pl.ds(start, size), :] = jnp.where(
                lane == SQUARE_LANE, block, projected
            )
        if lanes > rows:
            proj[rows:, :] = jnp.zeros((lanes - rows, LANES), F32)
        transposed = proj[...].T
        mix = (
            transposed[:MIXES]
            + transposed[MIXES : 2 * MIXES]
            + transposed[2 * MIXES : 3 * MIXES]
        )
        square_row = transposed[SQUARE_LANE : SQUARE_LANE + 1]
        pre, post, comb = gates(
            mix, square_row, refs["params"].at[slot], spec.constants
        )
        gates_out["pre"][...] = pre
        gates_out["post"][...] = post
        gates_out["comb"][...] = comb

    # boundary forms

    def finish(self, residual, gates_ref, *, slot=0, fn_slot=0, boundary=None):
        """The mix gates a ``deferred`` :meth:`fused` or :meth:`pre_value` left out
        (the next boundary reads them, the sublayer between does not), from
        the same residual, parameter block (``slot``) and fn (``fn_slot``)."""
        if boundary is not None:
            self.wait_fn(boundary, fn_slot)
        self._mix_gates(residual, slot, self.refs["squares"][...], gates_ref, fn_slot)

    def fused(
        self,
        x_ref,
        residual,
        gates_ref,
        value_out,
        *,
        slot=0,
        boundary=None,
        deferred=False,
    ):
        """Stock fused boundary: ``residual`` [padded_rows, 20480] BF16 in
        place, ``x_ref`` the sublayer output [padded_rows, 5120], ``gates_ref``
        (``pre``, ``post``, ``comb`` refs) read and replaced by this
        boundary's gates, ``value_out`` [padded_rows, 5120] BF16 the
        normalized sublayer input.

        Reads weight slot ``slot``; with ``boundary`` it first waits for that
        boundary's weights (:meth:`start`). ``deferred``: the gates are left
        to :meth:`finish`."""
        spec = self.spec
        size = spec.group
        if boundary is not None:
            self.wait_params(boundary, slot)
        if spec.groups <= UNROLL_GROUPS:
            pre_rows = _rows_of(gates_ref["pre"][...], spec.lanes)
            for group in range(spec.groups):
                coeff = self._coefficients(gates_ref["post"], gates_ref["comb"], group)
                pre_group = pre_rows[group * size : (group + 1) * size]
                self._post_group(x_ref, residual, coeff, pre_group, value_out, group)
                self._rms_norm_group(value_out, group, slot)
        else:

            def one(group):
                coeff = self._coefficients(gates_ref["post"], gates_ref["comb"], group)
                pre_group = self._group_pre(gates_ref["pre"], group)
                self._post_group(x_ref, residual, coeff, pre_group, value_out, group)
                self._rms_norm_group(value_out, group, slot)

            full = spec.groups // LOOP_GROUPS

            @pl.loop(0, full)
            def _(step):
                for k in range(LOOP_GROUPS):
                    one(step * LOOP_GROUPS + k)

            for group in range(full * LOOP_GROUPS, spec.groups):
                one(group)

        if not deferred:
            self.finish(residual, gates_ref, slot=slot, fn_slot=slot, boundary=boundary)

    def publish(self, residual, pre_ref, out, *, slot=0) -> None:
        """Layer 20's published-KV input under CED from the copies in
        ``residual`` and ``pre_ref`` [4, lanes]: the stock encoder stage's
        ``attn_norm(collapse(h, pre))`` as TorchTPU compiles it. Each copy's
        FP32 product rounded to BF16, summed ``(c0 + c1) + (c2 + c3)`` and
        rounded, then vLLM's RMSNorm with XLA's statistics for the stock's
        call (``xla_forms.native_rms_norm`` over :data:`STOCK_DECODE_ROWS`
        rows). Into ``out`` [padded_rows, 5120] (BF16 values in its dtype);
        needs the norm weight's parameter block loaded."""
        spec = self.spec
        rows = spec.padded_rows
        columns = 1024
        pre_all = _rows_of(pre_ref[...], spec.lanes)[:rows]
        blocks = _block_rows(rows)

        def body(squares):
            weight = self._norm_weight(0, HIDDEN, slot)
            for r0, n in blocks:
                rs = pl.ds(r0, n)
                pre_rows = pre_all[r0 : r0 + n]
                for start in range(0, HIDDEN, columns):
                    c = [
                        (
                            residual[rs, pl.ds(m * HIDDEN + start, columns)].astype(F32)
                            * pre_rows[:, m : m + 1]
                        )
                        .astype(BF16)
                        .astype(F32)
                        for m in range(HC)
                    ]
                    value = ((c[0] + c[1]) + (c[2] + c[3])).astype(BF16)
                    out[rs, pl.ds(start, columns)] = value.astype(out.dtype)
                normalized = xla_forms.native_rms_norm(
                    out[rs, :].astype(F32),
                    weight,
                    spec.constants.norm_eps,
                    STOCK_DECODE_ROWS,
                    squares=squares.at[pl.ds(0, n)],
                )
                out[rs, :] = normalized.astype(out.dtype)

        size = max(n for _, n in blocks)
        pl.run_scoped(body, pltpu.VMEM((size, HIDDEN), F32))

    def post(self, x_ref, residual, gates_ref, columns: int = 1280) -> None:
        """Stock post kernel in place on ``residual``: copy ``j`` becomes
        ``post[j] * x + sum_i comb[i, j] * copy_i`` (FP32, BF16 result)."""
        spec = self.spec
        rows = spec.padded_rows
        post_rows = _rows_of(gates_ref["post"][...], spec.lanes)[:rows]
        comb_rows = [
            _rows_of(gates_ref["comb"][i], spec.lanes)[:rows] for i in range(HC)
        ]
        blocks = _block_rows(rows)
        for r0, n in blocks:
            rs = slice(None) if len(blocks) == 1 else pl.ds(r0, n)
            post_b = post_rows[r0 : r0 + n]
            comb_b = [c[r0 : r0 + n] for c in comb_rows]
            for start in range(0, HIDDEN, columns):
                cs = pl.ds(start, columns)
                x = x_ref[rs, cs].astype(BF16).astype(F32)
                streams = [
                    residual[rs, pl.ds(i * HIDDEN + start, columns)].astype(F32)
                    for i in range(HC)
                ]
                for j in range(HC):
                    acc = post_b[:, j : j + 1] * x
                    for i in range(HC):
                        acc = acc + comb_b[i][:, j : j + 1] * streams[i]
                    residual[rs, pl.ds(j * HIDDEN + start, columns)] = acc.astype(BF16)

    def _collapse(self, residual, pre_rows, start: int, columns: int, rs=None):
        """``(s0 + s2) + (s1 + s3)`` of ``pre``-weighted copies, FP32 (rows
        ``rs`` of ``residual``, all by default; ``pre_rows`` their columns)."""
        rs = slice(None) if rs is None else rs
        terms = [
            pre_rows[:, m : m + 1]
            * residual[rs, pl.ds(m * HIDDEN + start, columns)].astype(F32)
            for m in range(HC)
        ]
        return (terms[0] + terms[2]) + (terms[1] + terms[3])

    def _sum_squares(self, values, columns: int):
        """Row square sums of FP32 ``values`` [rows, columns]: lane-tile
        accumulation, then one lane reduction."""
        acc = jnp.zeros((values.shape[0], LANES), F32)
        for k in range(columns // LANES):
            q = values[:, k * LANES : (k + 1) * LANES]
            acc = acc + q * q
        return acc

    def pre(
        self,
        residual,
        gates_ref,
        value_out,
        *,
        slot=0,
        boundary=None,
        columns: int = 1280,
    ) -> None:
        """The stock decode pre (Engram layers): gates of ``residual`` into
        ``gates_ref``, the collapse with the incoming pre and the FP32-weight
        RMSNorm into ``value_out``."""
        self.pre_value(
            residual,
            gates_ref,
            value_out,
            slot=slot,
            boundary=boundary,
            columns=columns,
        )
        self.finish(residual, gates_ref, slot=slot, fn_slot=slot, boundary=boundary)

    def pre_value(
        self,
        residual,
        gates_ref,
        value_out,
        *,
        slot=0,
        boundary=None,
        columns: int = 1280,
    ) -> None:
        """:meth:`pre` with its gates left to :meth:`finish`."""
        spec = self.spec
        rows = spec.padded_rows
        eps = spec.constants.norm_eps
        pre_all = _rows_of(gates_ref["pre"][...], spec.lanes)[:rows]
        if boundary is not None:
            self.wait_params(boundary, slot)
        blocks = _block_rows(rows)
        for r0, n in blocks:
            rs = slice(None) if len(blocks) == 1 else pl.ds(r0, n)
            pre_rows = pre_all[r0 : r0 + n]
            residual_acc = jnp.zeros((n, LANES), F32)
            value_acc = jnp.zeros((n, LANES), F32)
            for start in range(0, HIDDEN, columns):
                for m in range(HC):
                    copy = residual[rs, pl.ds(m * HIDDEN + start, columns)].astype(F32)
                    residual_acc = residual_acc + self._sum_squares(copy, columns)
                value = self._collapse(residual, pre_rows, start, columns, rs)
                value = value.astype(BF16)
                value_out[rs, pl.ds(start, columns)] = value
                value_acc = value_acc + self._sum_squares(value.astype(F32), columns)
            # XLA's ``mean(x^2) * (4 * 5120)`` with the mean as sum / count.
            squares = jnp.sum(residual_acc, axis=1, keepdims=True) / WIDTH * WIDTH
            self.refs["squares"][pl.ds(r0, n), :] = squares
            mean = jnp.sum(value_acc, axis=1, keepdims=True) / HIDDEN
            inverse_rms = lax.rsqrt(mean + eps)
            for start in range(0, HIDDEN, columns):
                cs = pl.ds(start, columns)
                normalized = value_out[rs, cs].astype(F32) * inverse_rms
                weight = self._norm_weight(start // columns, columns, slot)
                value_out[rs, cs] = (normalized * weight).astype(BF16)

    def final(
        self, x_ref, residual, gates_ref, out, *, slot=0, columns: int = 1280
    ) -> None:
        """Layer 39's FFN post, the collapse with its pre and the model norm
        (vLLM's: normalized values rounded to BF16, times the BF16 weight).
        Needs the norm weight's parameter block loaded."""
        spec = self.spec
        rows = spec.padded_rows
        self.post(x_ref, residual, gates_ref, columns)
        pre_all = _rows_of(gates_ref["pre"][...], spec.lanes)[:rows]
        blocks = _block_rows(rows)
        for r0, n in blocks:
            rs = slice(None) if len(blocks) == 1 else pl.ds(r0, n)
            pre_rows = pre_all[r0 : r0 + n]
            acc = jnp.zeros((n, LANES), F32)
            for start in range(0, HIDDEN, columns):
                value = self._collapse(residual, pre_rows, start, columns, rs)
                value = value.astype(BF16)
                out[rs, pl.ds(start, columns)] = value
                acc = acc + self._sum_squares(value.astype(F32), columns)
            mean = jnp.sum(acc, axis=1, keepdims=True) / HIDDEN
            inverse_rms = lax.rsqrt(mean + spec.constants.norm_eps)
            for start in range(0, HIDDEN, columns):
                cs = pl.ds(start, columns)
                normalized = (out[rs, cs].astype(F32) * inverse_rms).astype(BF16)
                weight = self._norm_weight(start // columns, columns, slot)
                out[rs, cs] = normalized * weight.astype(BF16)

    def first(
        self,
        embedded,
        table_rows,
        residual,
        gates_ref,
        value_out,
        *,
        slot=0,
        columns: int = 1280,
    ) -> None:
        """Layer 0's boundary A from the token table: ``embedded``
        [padded_rows, 5120] BF16 rows, ``table_rows`` [lanes, 128] FP32 (row
        ``t`` = token ``t``'s :func:`first_boundary_table` row, zero rows
        beyond). Fills the four residual copies, the gates and the normalized
        input; needs the norm weight's parameter block loaded."""
        spec = self.spec
        rows, lanes = spec.padded_rows, spec.lanes
        table = table_rows[...]
        inverse_all = table[:rows, FIRST_RMS : FIRST_RMS + 1]
        blocks = _block_rows(rows)
        for r0, n in blocks:
            rs = slice(None) if len(blocks) == 1 else pl.ds(r0, n)
            inverse_rms = inverse_all[r0 : r0 + n]
            for start in range(0, HIDDEN, columns):
                cs = pl.ds(start, columns)
                x = embedded[rs, cs]
                for m in range(HC):
                    residual[rs, pl.ds(m * HIDDEN + start, columns)] = x
                weight = self._norm_weight(start // columns, columns, slot)
                value_out[rs, cs] = ((x.astype(F32) * inverse_rms) * weight).astype(
                    BF16
                )
        transposed = table.T
        gates_ref["post"][...] = transposed[FIRST_POST : FIRST_POST + HC, :lanes]
        gates_ref["comb"][...] = transposed[
            FIRST_COMB : FIRST_COMB + HC * HC, :lanes
        ].reshape(HC, HC, lanes)
        gates_ref["pre"][...] = transposed[FIRST_PRE : FIRST_PRE + HC, :lanes]


# -- layer 0 token table ------------------------------------------------------

FIRST_POST, FIRST_COMB, FIRST_PRE, FIRST_RMS = 0, HC, HC + HC * HC, 2 * HC + HC * HC
FIRST_COLUMNS = 32  # table row width; 4 tokens per 128-lane line


def first_boundary_rows(
    x, fn_broadcast, scale, base, norm_eps: float, constants: Constants | None = None
):
    """Stock layer-0 boundary A for embedding rows ``x`` [T, 5120] BF16
    (XLA, ``delayed_pre_jax`` with ``x`` and the broadcast ``fn`` [24, 5120]
    FP32, then the FP32-weight RMSNorm): ``[T, 32]`` FP32 rows of post (4),
    comb (16, ``[i, j]`` row-major), pre (4) and the RMS factor."""
    c = constants or Constants()
    xf = x.astype(F32)
    mixes = jnp.matmul(xf, fn_broadcast.T, precision=lax.Precision.HIGHEST)
    squares = jnp.mean(jnp.square(xf), -1, keepdims=True) * WIDTH
    mixes = mixes * lax.rsqrt(squares / (HC * HIDDEN) + c.rms_eps)
    m, tokens = HC, x.shape[0]
    pre = jax.nn.sigmoid(mixes[:, :m] * scale[0] + base[:m]) + c.pre_eps
    post = (
        jax.nn.sigmoid(mixes[:, m : 2 * m] * scale[1] + base[m : 2 * m])
        * c.post_multiplier
    )
    comb = mixes[:, 2 * m :].reshape(tokens, m, m) * scale[2] + base[2 * m :].reshape(
        1, m, m
    )
    comb = jax.nn.softmax(comb, axis=-1) + c.sinkhorn_eps
    comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + c.sinkhorn_eps)
    for _ in range(c.repeats - 1):
        comb = comb / (jnp.sum(comb, axis=-1, keepdims=True) + c.sinkhorn_eps)
        comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + c.sinkhorn_eps)
    value = x.astype(F32)
    inverse_rms = lax.rsqrt(jnp.mean(jnp.square(value), -1, keepdims=True) + norm_eps)
    pad = jnp.zeros((tokens, FIRST_COLUMNS - FIRST_RMS - 1), F32)
    return jnp.concatenate(
        [post, comb.reshape(tokens, m * m), pre, inverse_rms, pad], 1
    )


def first_boundary_table(
    embed, fn_broadcast, scale, base, norm_eps: float = 1e-20, bucket: int = 16
):
    """Per-token layer-0 table ``[vocab / 4, 128]`` FP32 (token ``v`` in
    line ``v // 4``, lanes ``32 * (v % 4) ..``), built with
    :func:`first_boundary_rows` one decode bucket of ``bucket`` tokens per
    call. XLA's rounding of these gates depends on the program around them
    (a batched or looped build differs in the last bit), so each call is the
    stock program at the decode bucket."""
    vocab = embed.shape[0]
    padded = round_up(vocab, max(bucket, 4))
    embed = jnp.pad(embed, ((0, padded - vocab), (0, 0)))
    rows_fn = jax.jit(
        lambda x: first_boundary_rows(x, fn_broadcast, scale, base, norm_eps)
    )
    # Joined on the host: XLA compiles a concatenate of every bucket's rows (one
    # operand each) for a minute.
    rows = np.concatenate(
        jax.device_get(
            [
                rows_fn(embed[start : start + bucket])
                for start in range(0, padded, bucket)
            ]
        )
    )
    return rows.reshape(padded // 4, 4 * FIRST_COLUMNS)[: round_up(vocab, 4) // 4]


# -- kernel layouts (host side) -----------------------------------------------


def _truncate_bf16(values: np.ndarray) -> np.ndarray:
    return (values.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


def pack_mix_weight(fn: np.ndarray) -> np.ndarray:
    """Stock packing of an FP32 ``fn`` [24, 20480] as BF16 [20480, 128]
    columns ``hi | mid | lo | 0`` (``hi + mid + lo == fn``)."""
    fn = np.asarray(fn, np.float32)
    if fn.shape != (MIXES, WIDTH):
        raise ValueError(f"fn {fn.shape} is not ({MIXES}, {WIDTH})")
    high = _truncate_bf16(fn)
    middle = _truncate_bf16(fn - high)
    low = fn - high - middle
    parts = np.concatenate([high, middle, low]).astype(jnp.dtype(BF16))
    out = np.zeros((WIDTH, LANES), jnp.dtype(BF16))
    out[:, : PARTS * MIXES] = parts.T
    return out


def pack_params(
    norm_weight: np.ndarray, scale: np.ndarray, base: np.ndarray
) -> np.ndarray:
    """One boundary's parameter block [PARAM_ROWS, 128] FP32."""
    out = np.zeros((PARAM_ROWS, LANES), np.float32)
    out[:NORM_ROWS] = np.asarray(norm_weight, np.float32).reshape(NORM_ROWS, LANES)
    out[BASE_ROW : BASE_ROW + MIXES] = np.asarray(base, np.float32)[:, None]
    out[SCALE_ROW : SCALE_ROW + 3] = np.asarray(scale, np.float32)[:, None]
    return out


# -- standalone wrapper -------------------------------------------------------

KINDS = ("fused", "pre", "post", "final", "first", "publish")


def boundary_call(
    spec: MhcSpec,
    kind: str,
    layers: int,
    *,
    prefetch: bool = True,
    deferred: bool = False,
    interpret=None,
):
    """``f(iterations, x, residual, pre, post, comb, fn, params[, table])`` on
    one core: ``x`` [padded_rows, 5120] BF16 sublayer output (``first``: the
    embedding rows), ``residual`` [padded_rows, 20480] BF16, gates ``[4, L]``
    / ``[4, 4, L]`` FP32, ``fn`` [layers, 20480, 128], ``params`` [layers,
    PARAM_ROWS, 128], ``table`` [lanes, 128] (``first``). Iteration ``i`` runs
    boundary ``i % layers`` on the carried state from weight slot ``i % 2``;
    with ``prefetch`` the next boundary's weights stream into the other slot
    behind it, without they are issued after it; ``deferred``: the fused and
    pre forms' gates come from :meth:`Mhc.finish`. Returns ``(residual, value,
    pre, post, comb)`` (``publish``: ``value`` is the publication of
    ``residual`` with ``pre``)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rows, lanes = spec.padded_rows, spec.lanes
    scratch = {**spec.scratch(), **spec.weight_scratch(2)}
    names = list(scratch)
    uses_fn = kind in ("fused", "pre")

    def kernel(
        count_ref, x_ref, res_in, pre_in, post_in, comb_in, fn_hbm, params_hbm, *rest
    ):
        table_ref = None
        if kind == "first":
            table_ref, rest = rest[0], rest[1:]
        res, value, pre_ref, post_ref, comb_ref = rest[:5]
        refs = dict(zip(names, rest[5:]))
        mhc = Mhc(spec, refs, fn_hbm, params_hbm)
        # The residual comes from HBM into its VMEM output buffer (one copy).
        load = pltpu.make_async_copy(res_in, res, refs["fn_sem"].at[0, 0])
        load.start()
        load.wait()
        pre_ref[...] = pre_in[...]
        post_ref[...] = post_in[...]
        comb_ref[...] = comb_in[...]
        value[...] = jnp.zeros_like(value)
        gates_ref = {"pre": pre_ref, "post": post_ref, "comb": comb_ref}
        count = count_ref[0]
        mhc.start(0, 0, fn=uses_fn)

        @pl.loop(0, count)
        def _(i):
            layer = lax.rem(i, layers)
            slot = lax.rem(i, 2)
            following = lax.rem(i + 1, layers)
            if prefetch:

                @pl.when(i + 1 < count)
                def _():
                    mhc.start(following, 1 - slot, fn=uses_fn)

            kw: dict = dict(slot=slot, boundary=layer)
            if kind == "fused":
                mhc.fused(x_ref, res, gates_ref, value, deferred=deferred, **kw)
            elif kind == "pre":
                (mhc.pre_value if deferred else mhc.pre)(res, gates_ref, value, **kw)
            else:
                mhc.wait_params(layer, slot)
                if kind == "post":
                    mhc.post(x_ref, res, gates_ref)
                elif kind == "publish":
                    mhc.publish(res, pre_ref, value, slot=slot)
                elif kind == "final":
                    mhc.final(x_ref, res, gates_ref, value, slot=slot)
                else:
                    mhc.first(x_ref, table_ref, res, gates_ref, value, slot=slot)
            if deferred and uses_fn:
                mhc.finish(res, gates_ref, fn_slot=slot, **kw)
            if not prefetch:

                @pl.when(i + 1 < count)
                def _():
                    mhc.start(following, 1 - slot, fn=uses_fn)

    vmem = pltpu.MemorySpace.VMEM
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=vmem),
        pl.BlockSpec(memory_space=pltpu.HBM),
        *[pl.BlockSpec(memory_space=vmem)] * 3,
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    if kind == "first":
        in_specs.append(pl.BlockSpec(memory_space=vmem))
    out_shape = [
        jax.ShapeDtypeStruct((rows, WIDTH), BF16),
        jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
        jax.ShapeDtypeStruct((HC, lanes), F32),
        jax.ShapeDtypeStruct((HC, lanes), F32),
        jax.ShapeDtypeStruct((HC, HC, lanes), F32),
    ]
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=[pl.BlockSpec(memory_space=vmem)] * 5,
        scratch_shapes=[scratch[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT, has_side_effects=True
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_mhc_{kind}",
    )
    return jax.jit(call)
