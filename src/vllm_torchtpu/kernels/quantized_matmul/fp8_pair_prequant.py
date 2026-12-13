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
"""Per-channel FP8 matmul on pre-quantized activations that arrive as bfloat16
byte pairs (Pallas).

Computes ``xla_prequantized_matmul(unpack(x_p), x_scale, w_q, w_scale)``
(``util.py``), i.e. ``bf16((f32(x_q @ w_q) * x_scale) * w_scale)``, where
``x_p`` [m, k // 2] holds the FP8 bytes of ``x_q`` [m, k] as
``fp8_linear_op._pack_fp8_pairs`` packs them (byte j low, byte j + k // 2
high, plus ``PAIR_OFFSET``). The pairs are unpacked into a VMEM copy of
``x_q``, so the unpacked bytes never round-trip through HBM as they do between
XLA's unpack fusion and its matmul. Every grid step contracts the whole K in
one dot, as XLA's matmul fusion does.

Column blocks are the outer grid axis, so each weight byte is read from HBM
once. When the whole weight fits in VMEM it is the only column block and the
rows stream past it; otherwise the whole unpacked ``x_q`` stays resident,
filled during the first column block.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
# `fp8_linear_op._PAIR_EXPONENT_OFFSET`, which packed the pairs.
PAIR_OFFSET = 1 << 7
_LANES = 128
# Rows unpacked per step of the unpack loop: one FP8 sublane tile.
_UNPACK_ROWS = 32
# Chips the block plans below were timed and checked bit for bit on.
_CHIPS = frozenset({pltpu.ChipVersion.TPU_7, pltpu.ChipVersion.TPU_7X})
# VMEM left to Mosaic beside the planned buffers.
_VMEM_HEADROOM_BYTES = 1024 * 1024
# Blocks, preferred first: rows for a resident weight; rows and columns for a
# resident x_q. On tpu7x, [2048, 12288] x [12288, 7168] ran 189.6 us at
# 512 x 512, 181.4 us at 1024 x 512 and 193.5 us at 1024 x 256 (XLA: 228.2 us).
_RESIDENT_W_ROWS = (512, 256)
_RESIDENT_X_ROWS = (1024, 512)
_RESIDENT_X_COLS = (512, 1024)


class Plan(NamedTuple):
    rows: int  # row block
    cols: int  # column block
    resident_x: bool  # whole unpacked x_q in VMEM (else one row block of it)


def _vmem_bytes(m: int, k: int, plan: Plan) -> int:
    """VMEM of the pipelined blocks and the unpacked rows."""
    tm, tn = plan.rows, plan.cols
    w_buffers = 2 if plan.resident_x else 1
    return (
        2 * tm * k  # x_p blocks: k // 2 bf16 pairs per row
        + w_buffers * k * tn
        + 2 * tm * tn * 2  # output blocks
        + 2 * 8 * tm * 4  # x_scale blocks, one sublane tile each
        + 2 * tn * 4
        + (m if plan.resident_x else tm) * k
    )


def plan_for(m: int, k: int, n: int, vmem_bytes: int) -> Plan | None:
    """The block plan for ``[m, k] x [k, n]`` in ``vmem_bytes`` of VMEM, or None
    when none fits.

    A resident weight (one column block, read once) comes first; otherwise the
    unpacked x_q stays resident and the weight streams in column blocks.
    """
    if k % (2 * _LANES) or n % _LANES:
        return None
    plans = [Plan(tm, n, False) for tm in _RESIDENT_W_ROWS]
    plans += [
        Plan(tm, tn, True)
        for tm in _RESIDENT_X_ROWS
        for tn in _RESIDENT_X_COLS
        if tn < n
    ]
    for plan in plans:
        if (
            m % plan.rows == 0
            and n % plan.cols == 0
            and _vmem_bytes(m, k, plan) <= vmem_bytes - _VMEM_HEADROOM_BYTES
        ):
            return plan
    return None


def supports(m: int, k: int, n: int) -> bool:
    """Whether ``pair_prequantized_matmul`` takes ``[m, k] x [k, n]`` on this
    TPU (shapes only, so callable while tracing a torch graph)."""
    info = pltpu.get_tpu_info()
    return (
        info.chip_version in _CHIPS
        and plan_for(m, k, n, info.vmem_capacity_bytes) is not None
    )


def _unpack_rows(xp_ref, xq_ref, src_row: int, dst_row, kh: int):
    """x_p rows [src_row, +_UNPACK_ROWS) -> FP8 x_q rows at dst_row."""
    pairs = xp_ref[pl.ds(src_row, _UNPACK_ROWS), :]
    u = jax.lax.bitcast_convert_type(pairs, jnp.uint16) - PAIR_OFFSET
    out = pl.ds(dst_row, _UNPACK_ROWS)
    lo = (u & 0xFF).astype(jnp.uint8)
    hi = (u >> 8).astype(jnp.uint8)
    xq_ref[out, :kh] = jax.lax.bitcast_convert_type(lo, FP8)
    xq_ref[out, kh:] = jax.lax.bitcast_convert_type(hi, FP8)


def _kernel(xp_ref, w_ref, xs_ref, ws_ref, o_ref, xq_ref, *, resident_x):
    j, i = pl.program_id(0), pl.program_id(1)
    tm, tn = o_ref.shape
    kh = xp_ref.shape[1]
    row0 = pl.multiple_of(i * tm, tm) if resident_x else 0

    def unpack():
        for r in range(0, tm, _UNPACK_ROWS):
            _unpack_rows(xp_ref, xq_ref, r, row0 + r, kh)

    if resident_x:
        pl.when(j == 0)(unpack)
    else:
        unpack()
    acc = jnp.dot(
        xq_ref[pl.ds(row0, tm), :], w_ref[...], preferred_element_type=jnp.float32
    )
    # x_scale arrives lane-dense; transposed, every column holds the row scales.
    xs = jnp.transpose(jnp.broadcast_to(xs_ref[...], (_LANES, tm)))
    acc = acc * jnp.tile(xs, (1, tn // _LANES))
    acc = acc * ws_ref[...].reshape(1, tn)
    o_ref[...] = acc.astype(o_ref.dtype)


def pair_prequantized_matmul(
    x_p: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """x_p: [m, k // 2] bf16 FP8 byte pairs; x_scale: [m, 1] f32; w_q: [k, n]
    float8_e4m3fn; w_scale: [n]. Returns [m, n] bf16."""
    m, kh = x_p.shape
    k, n = w_q.shape
    vmem_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    plan = plan_for(m, k, n, vmem_bytes) if k == 2 * kh else None
    if plan is None or w_q.dtype != FP8 or x_p.dtype != jnp.bfloat16:
        raise ValueError(
            f"pair_prequantized_matmul does not take {x_p.dtype}[{m}, {kh}] pairs "
            f"x {w_q.dtype}[{k}, {n}]"
        )
    tm, tn = plan.rows, plan.cols
    nj, ni = n // tn, m // tm
    if plan.resident_x:
        # After the first column block the pairs are not read again: hold the
        # last block index so no further copies are issued.
        xp_spec = pl.BlockSpec((tm, kh), lambda j, i: (jnp.where(j == 0, i, ni - 1), 0))
        w_spec = pl.BlockSpec((k, tn), lambda j, i: (0, j))
    else:
        xp_spec = pl.BlockSpec((tm, kh), lambda j, i: (i, 0))
        w_spec = pl.BlockSpec(
            (k, tn), lambda j, i: (0, j), pipeline_mode=pl.Buffered(1)
        )
    return pl.pallas_call(
        functools.partial(_kernel, resident_x=plan.resident_x),
        grid=(nj, ni),
        in_specs=[
            xp_spec,
            w_spec,
            pl.BlockSpec((1, tm), lambda j, i: (0, i)),
            pl.BlockSpec((tn,), lambda j, i: (j,)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((m if plan.resident_x else tm, k), FP8)],
        compiler_params=pltpu.CompilerParams(
            # The resident x_q is filled in the first column block.
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_bytes,
        ),
        name=f"fp8_pair_prequant_matmul_m{m}_n{n}_k{k}",
        # Without it XLA's scheduler prices the call at zero and stops hiding
        # collectives behind it.
        cost_estimate=pl.CostEstimate(
            flops=2 * m * n * k,
            transcendentals=0,
            bytes_accessed=m * k + k * n + 2 * m * n + 4 * (m + n),
        ),
    )(x_p, w_q, x_scale.reshape(1, m), w_scale.astype(jnp.float32))
