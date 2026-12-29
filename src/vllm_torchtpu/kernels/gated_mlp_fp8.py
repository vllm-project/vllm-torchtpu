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
"""Pallas kernel fusing gated-MLP activation with dynamic per-row FP8 quant.

Expects 2D ``bfloat16`` ``gate_up [M, 2 * D]`` (gate in ``[:, :D]``, up in
``[:, D:]``), 1-byte FP8 ``w_q [D, N]``, and 1D floating ``w_s`` (``(N,)`` or
``(1,)``). Buckets with ``D >= 128``, ``D % 128 == 0``, and ``M >= 128`` run on
Pallas; others fall back to ``xla_quantized_matmul``.

Do not add ``from __future__ import annotations``: ``pallas.jax_op`` inspects
live parameter annotations for static args (``act_kind``, ``w8a16_max_rows``,
``vmem_capacity_bytes``).
"""

import enum
import functools

import jax
import jax.experimental.pallas as pl
import jax.numpy as jnp

from vllm_torchtpu.kernels.quantized_matmul.util import (
    FP8_SCALE_LANES,
    fp8_vmem_limit_bytes,
    quantize_row_tile,
    run_row_quant_pallas,
    validate_fp8_dtype,
    validate_fp8_matmul_weights,
    xla_prequantized_matmul,
    xla_quantized_matmul,
)


class GatedActivationKind(enum.IntEnum):
    """Supported gated-MLP elementwise activations on Pallas TPU."""

    GELU_TANH = 0
    SILU = 1


FP8_MIN_TOKENS = 128
LANE_ALIGN = 128
_SUBLANE_ALIGN = 8
_FP8_MULTI_TILE_M_ALIGN = 32  # 8 sublanes * 4-way 1-byte FP8 sublane packing
_BLOCK_M_CANDIDATES = (256, 128, 64, 32)
_MAX_SINGLE_TILE_M = 256
# Require at least 2 tiles when possible so DMA overlaps VPU compute; measured
# on TPU v7x at M=256, D=10752 (Gemma 4 31B TP=2): bm=128 (grid=2) is 195.5 us
# vs bm=64 (grid=4) at 200.9 us and bm=256 (grid=1) at 196.9 us.
_DEFAULT_MIN_GRID = 2
# Multi-tile footprint per (bm, d) element: 10 bytes double-buffered I/O
# (2 * (2B gate + 2B up + 1B fp8 out)) + 12 bytes f32 temporaries/spill = 22B.
# Single-tile (grid == 1) uses 5B I/O + 12B f32 temporaries = 17B.
_MULTI_TILE_BYTES_PER_ELEM = 22
_SINGLE_TILE_BYTES_PER_ELEM = 17
_VALID_ACT_KINDS = frozenset(
    {int(GatedActivationKind.GELU_TANH), int(GatedActivationKind.SILU)}
)

vmem_limit_bytes = fp8_vmem_limit_bytes


def _validate_gate_up_bf16(gate_up: jax.Array, caller: str) -> tuple[int, int]:
    if gate_up.ndim != 2 or gate_up.dtype != jnp.bfloat16:
        raise ValueError(
            f"{caller} requires 2D bfloat16 gate_up [M, 2*D], "
            f"got shape={gate_up.shape}, dtype={gate_up.dtype}"
        )
    m, two_d = gate_up.shape
    if two_d <= 0 or two_d % 2 != 0:
        raise ValueError(
            f"{caller} requires positive even last dim on gate_up, got {gate_up.shape}"
        )
    return m, two_d // 2


def _validate_act_kind(act_kind: int) -> int:
    if isinstance(act_kind, bool):
        raise ValueError(f"Unsupported gated activation kind: {act_kind}")
    resolved = int(act_kind)
    if resolved not in _VALID_ACT_KINDS:
        raise ValueError(f"Unsupported gated activation kind: {act_kind}")
    return resolved


def _apply_gate_act(gate_f32: jax.Array, act_kind: int) -> jax.Array:
    if act_kind == GatedActivationKind.GELU_TANH:
        return jax.nn.gelu(gate_f32, approximate=True)
    if act_kind == GatedActivationKind.SILU:
        return jax.nn.silu(gate_f32)
    raise ValueError(f"Unsupported gated activation kind: {act_kind}")


def _gated_act_fp8_kernel(
    gate_ref,
    up_ref,
    q_ref,
    s_ref,
    *,
    act_kind: int,
    quant_dtype: jnp.dtype,
):
    gate_f32 = gate_ref[...].astype(jnp.float32)
    # Match upstream GeluAndMul / SiluAndMul bf16 rounding before dynamic FP8 quant.
    act_bf16 = _apply_gate_act(gate_f32, act_kind).astype(gate_ref.dtype) * up_ref[...]
    q_ref[...], s_ref[...] = quantize_row_tile(
        act_bf16.astype(jnp.float32), quant_dtype
    )


def _tile_vmem_bytes(m: int, bm: int, d: int) -> int:
    bytes_per_elem = (
        _MULTI_TILE_BYTES_PER_ELEM if m > bm else _SINGLE_TILE_BYTES_PER_ELEM
    )
    scale_buffers = 2 if m > bm else 1
    return bm * (bytes_per_elem * d + scale_buffers * FP8_SCALE_LANES * 4)


def select_block_m(m: int, d: int, vmem_capacity_bytes: int) -> int | None:
    """Pick the largest pipelined ``block_m`` fitting the scoped VMEM budget.

    Requires ``d >= 128``, ``d % 128 == 0``, and ``vmem_capacity_bytes > 0``.
    Returns ``None`` when no aligned multi-tile or single-tile ``bm`` fits.
    """
    if m <= 0 or d < LANE_ALIGN or d % LANE_ALIGN != 0 or vmem_capacity_bytes <= 0:
        return None
    limit = fp8_vmem_limit_bytes(vmem_capacity_bytes)
    for candidate in _BLOCK_M_CANDIDATES:
        if (
            m >= candidate * _DEFAULT_MIN_GRID
            and m % candidate == 0
            and _tile_vmem_bytes(m, candidate, d) <= limit
        ):
            return candidate
    if (
        m <= _MAX_SINGLE_TILE_M
        and m % _SUBLANE_ALIGN == 0
        and _tile_vmem_bytes(m, m, d) <= limit
    ):
        return m
    return None


def fused_gated_act_fp8_quant(
    gate_up: jax.Array,
    quant_dtype: jnp.dtype,
    act_kind: int = int(GatedActivationKind.GELU_TANH),
    *,
    bm: int,
    vmem_capacity_bytes: int,
) -> tuple[jax.Array, jax.Array]:
    """Run fused gated activation + dynamic per-row FP8 quant -> ``(x_q, x_s)``."""
    quant_dtype = validate_fp8_dtype(quant_dtype, "fused_gated_act_fp8_quant")
    act_kind = _validate_act_kind(act_kind)
    m, d = _validate_gate_up_bf16(gate_up, "fused_gated_act_fp8_quant")
    if d < LANE_ALIGN or d % LANE_ALIGN != 0:
        raise ValueError(
            f"fused_gated_act_fp8_quant requires d >= {LANE_ALIGN} and "
            f"d % {LANE_ALIGN} == 0, got d={d}"
        )
    if vmem_capacity_bytes <= 0:
        raise ValueError(
            f"vmem_capacity_bytes must be positive, got {vmem_capacity_bytes}"
        )
    limit = fp8_vmem_limit_bytes(vmem_capacity_bytes)
    valid_bm = (
        bm > 0
        and m > 0
        and m % bm == 0
        and bm % _SUBLANE_ALIGN == 0
        and (m == bm or bm % _FP8_MULTI_TILE_M_ALIGN == 0)
        and _tile_vmem_bytes(m, bm, d) <= limit
    )
    if not valid_bm:
        raise ValueError(
            f"Invalid tile config (m={m}, d={d}, bm={bm}, vmem={vmem_capacity_bytes})"
        )

    return run_row_quant_pallas(
        functools.partial(
            _gated_act_fp8_kernel,
            act_kind=act_kind,
            quant_dtype=quant_dtype,
        ),
        (gate_up, gate_up),
        m=m,
        k=d,
        bm=bm,
        quant_dtype=quant_dtype,
        in_specs=[
            pl.BlockSpec((bm, d), lambda i: (i, 0)),
            pl.BlockSpec((bm, d), lambda i: (i, 1)),
        ],
        vmem_capacity_bytes=vmem_capacity_bytes,
        name="fused_gated_act_fp8",
    )


def fused_gated_act_fp8_matmul(
    gate_up: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    act_kind: int = int(GatedActivationKind.GELU_TANH),
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> jax.Array:
    """Fuse gated activation + dynamic FP8 quant ahead of ``dot_general``.

    Takes ``bfloat16`` ``gate_up [M, 2*D]``, FP8 ``w_q [D, N]``, and 1D ``w_s``.
    Falls back to ``xla_quantized_matmul`` for ``M < 128`` or unaligned shapes.
    """
    act_kind = _validate_act_kind(act_kind)
    m, d = _validate_gate_up_bf16(gate_up, "fused_gated_act_fp8_matmul")
    validate_fp8_matmul_weights(w_q, w_s, d, "fused_gated_act_fp8_matmul")
    if vmem_capacity_bytes <= 0:
        raise ValueError(
            f"vmem_capacity_bytes must be positive, got {vmem_capacity_bytes}"
        )

    use_w8a16 = 0 < m <= w8a16_max_rows
    bm = (
        select_block_m(m, d, vmem_capacity_bytes)
        if (m >= FP8_MIN_TOKENS and not use_w8a16)
        else None
    )
    if bm is None:
        gate, up = gate_up[:, :d], gate_up[:, d:]
        act = (
            _apply_gate_act(gate.astype(jnp.float32), act_kind).astype(gate_up.dtype)
            * up
        )
        return xla_quantized_matmul(act, w_q, w_s, quantize_activation=not use_w8a16)

    x_q, x_s = fused_gated_act_fp8_quant(
        gate_up,
        w_q.dtype,
        act_kind,
        bm=bm,
        vmem_capacity_bytes=vmem_capacity_bytes,
    )
    return xla_prequantized_matmul(x_q, x_s, w_q, w_s, out_dtype=gate_up.dtype)
