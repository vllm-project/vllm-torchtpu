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
"""Fused TPU Pallas kernels for Mamba-3 (SISO & MIMO) decode and ragged prefill.

Provides two Mosaic TPU kernels that replace the four-stage hybrid SSD scan and
serial state gather/scatter while matching stock ``float32`` /
``jax.lax.Precision.HIGHEST`` contraction precision:

1. ``ssd3_decode_inplace_pallas``:
   Cross-sequence double-buffered HBM-DMA Pallas kernel for 1-token decode
   sequences (pure decode and decode rows inside mixed batches). Updates
   ``recurrent_state`` in-place via ``input_output_aliases`` without allocating
   intermediate ``(k_cap, H, P, N)`` HBM tensors, exploits RoPE orthogonality
   (``q_rot @ s_new``) to fold the trapezoidal diagonal into one readout, and
   skips inactive padding rows via a dynamic grid bound.

2. ``ssd3_fused_ragged_prefill_pallas``:
   Single-kernel fused trapezoidal SSD-3 prefill kernel operating on a
   sublane-aligned ragged token stream with a dynamic active-chunk grid
   ``(num_hg, max(1, num_active_chunks))``. Keeps the ``float32`` recurrent
   state resident in VMEM across chunks, fuses the trapezoidal diagonal,
   ``D``-skip, and (for MIMO) ``silu(z * mimo_z) * mimo_o`` gating inside VMEM,
   and writes final per-sequence states directly into ``recurrent_state``
   in-place.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ssd_scan.ssd_scan import (
    _F32_BYTES,
    _INTERPRET_DEFAULT_LANES,
    _INTERPRET_DEFAULT_SUBLANES,
    _INTERPRET_DEFAULT_VMEM_BYTES,
    _SCOPED_VMEM_FRACTION,
    _aligned_vmem_tile_bytes,
)
from vllm_torchtpu.kernels.ssd_scan.tuned_params import (
    get_tuned_params,
    make_decode_tuning_key,
    make_prefill_tuning_key,
)
from vllm_torchtpu.math_utils import largest_divisor

# 128-lane TPU VREG tile block length for fused SSD-3 prefill
# (`block_len = chunk_size * mimo_rank`: Q=128 for SISO, Q=32 for MIMO R=4).
TPU_SSD3_BLOCK_LEN = 128

# Heuristic VMEM budget fractions and head-block caps timed on TPU v7x.
# TODO: override with per-chip tuned parameters.
_PREFILL_VMEM_BUDGET_FRACTION = 0.65
# Reserve 15% of the scoped VMEM limit for unmodeled compiler scratch when
# deciding whether double-buffered HBM DMAs fit safely.
_PREFILL_DOUBLE_BUFFER_VMEM_FRACTION = 0.85
_DECODE_MAX_HEAD_BLOCK = 32
_PREFILL_MAX_HEAD_BLOCK = 8
_DECAY_LOG_MIN = -100.0
# Native Mosaic TPU floating-point dtypes supported by these Pallas kernels
# (float16 / fp8 / integer dtypes fail Mosaic TPU vector load/pack lowering).
_SUPPORTED_TPU_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


def _is_supported_tpu_dtype(dtype: jax.typing.DTypeLike) -> bool:
    """Return whether ``dtype`` is natively supported by these Mosaic TPU kernels."""
    return jnp.dtype(dtype) in _SUPPORTED_TPU_DTYPES


class PackedSSD3Prefill(NamedTuple):
    """Sublane-aligned ragged prefill buffers and per-chunk descriptors.

    ``chunk_tok_start`` entries must be multiples of the TPU sublane count (8)
    within ``[0, T_pad - chunk_size]``. ``chunk_valid_len`` specifies the
    number of valid tokens in ``[0, chunk_size]`` for each chunk so padded tail
    slots (which may overlap adjacent tightly packed sequences) are zero-masked
    before any contraction.
    """

    v_packed: jax.Array  # (H, T_pad, P)
    B_packed: jax.Array  # (H, T_pad * R, N)
    C_packed: jax.Array  # (H, T_pad * R, N)
    adt_c: jax.Array  # (max_chunks, H, block_len) fp32
    w_c: jax.Array  # (max_chunks, H, block_len) fp32
    gamma_c: jax.Array  # (max_chunks, H, block_len) fp32
    z_packed: jax.Array | None  # (H, T_pad, P) for MIMO else None
    chunk_tok_start: jax.Array  # (max_chunks,) int32, multiple of tok_align
    chunk_is_start: jax.Array  # (max_chunks,) int32
    chunk_has_init: jax.Array  # (max_chunks,) int32
    chunk_init_idx: jax.Array  # (max_chunks,) int32
    chunk_out_slot: jax.Array  # (max_chunks,) int32
    num_active_chunks: jax.Array  # () int32
    chunk_valid_len: jax.Array | None = None  # (max_chunks,) int32 in [0, chunk_size]


def _get_tpu_vmem_geometry(
    *,
    interpret: bool,
) -> tuple[int, int, int, int | None] | None:
    """Return ``(vmem_capacity_bytes, num_sublanes, num_lanes, vmem_limit)``.

    Returns ``None`` when ``not interpret`` and no TPU device or TPU
    ``AbstractMesh`` is active. When ``not interpret``, queries
    ``pltpu.get_tpu_info()`` (which claims the TPU outside an
    ``AbstractMesh``), so callers must invoke this only during JIT tracing on
    the TPU worker—never in engine/host config code.
    """
    if interpret:
        return (
            _INTERPRET_DEFAULT_VMEM_BYTES,
            _INTERPRET_DEFAULT_SUBLANES,
            _INTERPRET_DEFAULT_LANES,
            None,
        )
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        return None
    vmem_capacity_bytes = int(tpu_info.vmem_capacity_bytes)
    num_sublanes = int(tpu_info.num_sublanes)
    num_lanes = int(tpu_info.num_lanes)
    vmem_limit_bytes = int(_SCOPED_VMEM_FRACTION * vmem_capacity_bytes)
    return vmem_capacity_bytes, num_sublanes, num_lanes, vmem_limit_bytes


def _resolve_interpret_param(
    interpret: bool | pltpu.InterpretParams,
) -> bool | pltpu.InterpretParams:
    """Resolve ``interpret`` into a ``pl.pallas_call`` argument."""
    if isinstance(interpret, pltpu.InterpretParams):
        return interpret
    if interpret:
        return pltpu.InterpretParams(detect_races=True)
    return False


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _select_decode_head_block(
    num_heads: int,
    head_dim: int,
    d_state: int,
    mimo_rank: int,
    *,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    vmem_capacity_bytes: int,
    num_sublanes: int,
    num_lanes: int,
) -> int | None:
    """Return a VMEM-safe ``head_block`` dividing ``num_heads``, or ``None``."""
    vmem_budget_bytes = vmem_capacity_bytes // 2
    rec_bytes = jnp.dtype(rec_dtype).itemsize
    in_bytes = jnp.dtype(input_dtype).itemsize
    r_pad = _round_up(mimo_rank, num_sublanes) if mimo_rank > 1 else 1

    # Double-buffered HBM read + write state scratch (`2 + 2` buffers) plus
    # working f32 state intermediates (`s_raw`, `s_aug`, `s_new`).
    state_scratch_bytes = 4 * _aligned_vmem_tile_bytes(
        1, head_dim, d_state, rec_bytes, num_sublanes, num_lanes
    )
    state_work_bytes = 3 * _aligned_vmem_tile_bytes(
        1, head_dim, d_state, _F32_BYTES, num_sublanes, num_lanes
    )
    # Double-buffered block-spec inputs/output per head.
    io_bytes = 2 * (
        _aligned_vmem_tile_bytes(1, r_pad, head_dim, in_bytes, num_sublanes, num_lanes)
        + 2
        * _aligned_vmem_tile_bytes(1, r_pad, d_state, in_bytes, num_sublanes, num_lanes)
        + _aligned_vmem_tile_bytes(
            1, r_pad, head_dim, _F32_BYTES, num_sublanes, num_lanes
        )
        + _aligned_vmem_tile_bytes(
            1, r_pad, d_state, _F32_BYTES, num_sublanes, num_lanes
        )
        + _aligned_vmem_tile_bytes(
            1, r_pad, head_dim, _F32_BYTES, num_sublanes, num_lanes
        )
        + _aligned_vmem_tile_bytes(
            1, 1, num_sublanes, _F32_BYTES, num_sublanes, num_lanes
        )
    )
    per_head_bytes = state_scratch_bytes + state_work_bytes + io_bytes
    max_head_block = vmem_budget_bytes // per_head_bytes
    if max_head_block < 1:
        return None
    return largest_divisor(num_heads, min(_DECODE_MAX_HEAD_BLOCK, max_head_block))


def _estimate_prefill_vmem_bytes(
    head_block: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int,
    *,
    is_mimo: bool,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    num_sublanes: int,
    num_lanes: int,
    double_buffer: bool = False,
) -> int:
    """Estimate peak VMEM bytes for one ``ssd3_fused_ragged_prefill_pallas`` step.

    Models all persistent explicit ``scratch_shapes`` and pipelined
    ``BlockSpec`` buffers plus the peak simultaneously live ``float32`` /
    ``int32`` working intermediates across the three execution phases of
    ``_run_chunk``:

    1. Stream masking and intra-chunk ``(block_len, block_len)`` contractions
       (``b_rot``, ``c_rot``, MXU ``Precision.HIGHEST`` operand splits / iota
       masks, ``cb``, ``da_diff``, ``strict_decay``, ``decay_mat``, ``intra_k``,
       ``x``, ``y_intra``, and MIMO ``e_tok_t``).
    2. State update contribution ``bx_dec`` and inter-chunk readout ``y_inter``
       (``bx_dec``, ``s``, ``b_rot``/``c_rot``, ``b_dec``/``c_dec``, ``x``,
       ``y_intra``, ``y_inter``, ``y_tot``, and MIMO ``e_tok_t``).
    3. Final state update ``s_new`` and output/MIMO gating (``s``, ``bx_dec``,
       ``s_new`` — 3 live ``float32`` working states alongside persistent
       ``s_ref`` and optional ``s_out_buf`` — plus MIMO gating intermediates).
    """
    rec_bytes = jnp.dtype(rec_dtype).itemsize
    in_bytes = jnp.dtype(input_dtype).itemsize
    block_len = chunk_size * mimo_rank
    need_rec_cast = jnp.dtype(rec_dtype) != jnp.float32

    # Persistent explicit scratch_shapes: s_ref, optional s_out_buf,
    # v_buf / y_buf / optional z_buf, b_buf / c_buf.
    state_f32_bytes = _aligned_vmem_tile_bytes(
        head_block, head_dim, d_state, _F32_BYTES, num_sublanes, num_lanes
    )
    state_cast_bytes = (
        _aligned_vmem_tile_bytes(
            head_block, head_dim, d_state, rec_bytes, num_sublanes, num_lanes
        )
        if need_rec_cast
        else 0
    )
    v_count = 3 if is_mimo else 2
    dma_bufs = 2 if double_buffer else 1
    dma_stream_bytes = dma_bufs * (
        v_count
        * _aligned_vmem_tile_bytes(
            head_block, chunk_size, head_dim, in_bytes, num_sublanes, num_lanes
        )
        + 2
        * _aligned_vmem_tile_bytes(
            head_block, block_len, d_state, in_bytes, num_sublanes, num_lanes
        )
    )
    # Persistent 2D BlockSpecs: double-buffered (adt, w, gamma) of shape
    # (head_block, block_len) + single-buffered D of shape (head_block, head_dim).
    scalar_bytes = 2 * 3 * _aligned_vmem_tile_bytes(
        1, head_block, block_len, _F32_BYTES, num_sublanes, num_lanes
    ) + _aligned_vmem_tile_bytes(
        1, head_block, head_dim, _F32_BYTES, num_sublanes, num_lanes
    )
    # Single-buffered MIMO projection BlockSpecs (mx_ref, mo_ref, mz_ref):
    # rank-1 MIMO uses a 2D (head_block, head_dim) tile matching D; rank R > 1
    # tiles only to lcm(R, num_sublanes) rows in HBM and repeats inside VMEM.
    lp_f32_bytes = _aligned_vmem_tile_bytes(
        head_block, block_len, head_dim, _F32_BYTES, num_sublanes, num_lanes
    )
    if not is_mimo:
        mimo_spec_bytes = 0
    elif mimo_rank == 1:
        mimo_spec_bytes = 3 * _aligned_vmem_tile_bytes(
            1, head_block, head_dim, _F32_BYTES, num_sublanes, num_lanes
        )
    else:
        mimo_tile_rows = math.lcm(mimo_rank, num_sublanes)
        mimo_spec_bytes = 3 * _aligned_vmem_tile_bytes(
            head_block, mimo_tile_rows, head_dim, _F32_BYTES, num_sublanes, num_lanes
        )
    persistent_bytes = (
        state_f32_bytes
        + state_cast_bytes
        + dma_stream_bytes
        + scalar_bytes
        + mimo_spec_bytes
    )

    # Working float32 / int32 SSA tile footprints per execution phase.
    ln_f32_bytes = _aligned_vmem_tile_bytes(
        head_block, block_len, d_state, _F32_BYTES, num_sublanes, num_lanes
    )
    ll_f32_bytes = _aligned_vmem_tile_bytes(
        head_block, block_len, block_len, _F32_BYTES, num_sublanes, num_lanes
    )
    qp_f32_bytes = _aligned_vmem_tile_bytes(
        head_block, chunk_size, head_dim, _F32_BYTES, num_sublanes, num_lanes
    )
    lq_f32_bytes = (
        _aligned_vmem_tile_bytes(
            head_block, block_len, chunk_size, _F32_BYTES, num_sublanes, num_lanes
        )
        if (is_mimo and mimo_rank > 1)
        else 0
    )
    ql_f32_bytes = (
        _aligned_vmem_tile_bytes(
            head_block, chunk_size, block_len, _F32_BYTES, num_sublanes, num_lanes
        )
        if (is_mimo and mimo_rank > 1)
        else 0
    )

    # Phase 1: stream unpack/mask + intra-chunk (block_len, block_len) matmuls.
    phase_intra_bytes = (
        5 * ln_f32_bytes + 5 * ll_f32_bytes + 2 * lp_f32_bytes + lq_f32_bytes
    )
    # Phase 2: bx_dec + inter-chunk readout y_inter + y_tot.
    phase_inter_bytes = (
        2 * state_f32_bytes + 4 * ln_f32_bytes + 4 * lp_f32_bytes + lq_f32_bytes
    )
    # Phase 3: MIMO/output gating + s_new = s * decay + bx_dec (3 live f32 states).
    if is_mimo and mimo_rank > 1:
        gate_work_bytes = (
            3 * lp_f32_bytes + 2 * qp_f32_bytes + lq_f32_bytes + ql_f32_bytes
        )
    elif is_mimo:
        gate_work_bytes = 3 * qp_f32_bytes
    else:
        gate_work_bytes = qp_f32_bytes
    phase_state_bytes = 3 * state_f32_bytes + gate_work_bytes

    return persistent_bytes + max(
        phase_intra_bytes, phase_inter_bytes, phase_state_bytes
    )


def _select_prefill_head_block(
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int,
    *,
    is_mimo: bool | None = None,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    vmem_capacity_bytes: int,
    num_sublanes: int,
    num_lanes: int,
) -> int | None:
    """Return a VMEM-safe ``head_block`` dividing ``num_heads``, or ``None``."""
    resolved_is_mimo = mimo_rank > 1 if is_mimo is None else is_mimo
    if (
        min(num_heads, head_dim, d_state, chunk_size, mimo_rank) <= 0
        or vmem_capacity_bytes <= 0
        or (not resolved_is_mimo and mimo_rank != 1)
    ):
        return None
    vmem_budget_bytes = int(_PREFILL_VMEM_BUDGET_FRACTION * vmem_capacity_bytes)
    for head_block in range(min(_PREFILL_MAX_HEAD_BLOCK, num_heads), 0, -1):
        if num_heads % head_block != 0:
            continue
        est_bytes = _estimate_prefill_vmem_bytes(
            head_block,
            head_dim,
            d_state,
            chunk_size,
            mimo_rank,
            is_mimo=resolved_is_mimo,
            input_dtype=input_dtype,
            rec_dtype=rec_dtype,
            num_sublanes=num_sublanes,
            num_lanes=num_lanes,
        )
        if est_bytes <= vmem_budget_bytes:
            return head_block
    return None


def _decode_unsupported_reason(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    mimo_rank: int,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    interpret: bool,
) -> str | None:
    """Return a human-readable rejection reason, or ``None`` if supported."""
    if min(num_heads, head_dim, d_state, mimo_rank) <= 0:
        return (
            f"non-positive dimensions (num_heads={num_heads}, head_dim={head_dim}, "
            f"d_state={d_state}, mimo_rank={mimo_rank})"
        )
    if not _is_supported_tpu_dtype(input_dtype):
        return (
            f"unsupported input_dtype={jnp.dtype(input_dtype)} "
            "(expected bfloat16 or float32)"
        )
    if not _is_supported_tpu_dtype(rec_dtype):
        return (
            f"unsupported rec_dtype={jnp.dtype(rec_dtype)} "
            "(expected bfloat16 or float32)"
        )
    geom = _get_tpu_vmem_geometry(interpret=interpret)
    if geom is None:
        return (
            "no active TPU device or TPU AbstractMesh "
            "(pass interpret=True for CPU tests)"
        )
    vmem_capacity_bytes, num_sublanes, num_lanes, _ = geom
    if not interpret and d_state % num_lanes != 0:
        return f"d_state={d_state} is not divisible by TPU lane width {num_lanes}"
    if head_dim % num_sublanes != 0:
        return (
            f"head_dim={head_dim} is not divisible by TPU sublane width {num_sublanes}"
        )
    head_block = _select_decode_head_block(
        num_heads,
        head_dim,
        d_state,
        mimo_rank,
        input_dtype=input_dtype,
        rec_dtype=rec_dtype,
        vmem_capacity_bytes=vmem_capacity_bytes,
        num_sublanes=num_sublanes,
        num_lanes=num_lanes,
    )
    if head_block is None:
        return (
            f"no head_block fits TPU VMEM ({vmem_capacity_bytes} bytes) for "
            f"num_heads={num_heads}, head_dim={head_dim}, d_state={d_state}, "
            f"mimo_rank={mimo_rank}, input_dtype={jnp.dtype(input_dtype)}, "
            f"rec_dtype={jnp.dtype(rec_dtype)}"
        )
    return None


def _prefill_unsupported_reason(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int,
    is_mimo: bool | None,
    input_dtype: jax.typing.DTypeLike,
    rec_dtype: jax.typing.DTypeLike,
    interpret: bool,
) -> str | None:
    """Return a human-readable rejection reason, or ``None`` if supported."""
    resolved_is_mimo = mimo_rank > 1 if is_mimo is None else is_mimo
    if min(num_heads, head_dim, d_state, chunk_size, mimo_rank) <= 0:
        return (
            f"non-positive dimensions (num_heads={num_heads}, head_dim={head_dim}, "
            f"d_state={d_state}, chunk_size={chunk_size}, mimo_rank={mimo_rank})"
        )
    if not resolved_is_mimo and mimo_rank != 1:
        return f"mimo_rank={mimo_rank} requires is_mimo=True"
    if not _is_supported_tpu_dtype(input_dtype):
        return (
            f"unsupported input_dtype={jnp.dtype(input_dtype)} "
            "(expected bfloat16 or float32)"
        )
    if not _is_supported_tpu_dtype(rec_dtype):
        return (
            f"unsupported rec_dtype={jnp.dtype(rec_dtype)} "
            "(expected bfloat16 or float32)"
        )
    geom = _get_tpu_vmem_geometry(interpret=interpret)
    if geom is None:
        return (
            "no active TPU device or TPU AbstractMesh "
            "(pass interpret=True for CPU tests)"
        )
    vmem_capacity_bytes, num_sublanes, num_lanes, _ = geom
    if not interpret and d_state % num_lanes != 0:
        return f"d_state={d_state} is not divisible by TPU lane width {num_lanes}"
    if head_dim % num_sublanes != 0:
        return (
            f"head_dim={head_dim} is not divisible by TPU sublane width {num_sublanes}"
        )
    if chunk_size % num_sublanes != 0:
        return (
            f"chunk_size={chunk_size} is not divisible by TPU sublane width "
            f"{num_sublanes}"
        )
    head_block = _select_prefill_head_block(
        num_heads,
        head_dim,
        d_state,
        chunk_size,
        mimo_rank,
        is_mimo=resolved_is_mimo,
        input_dtype=input_dtype,
        rec_dtype=rec_dtype,
        vmem_capacity_bytes=vmem_capacity_bytes,
        num_sublanes=num_sublanes,
        num_lanes=num_lanes,
    )
    if head_block is None:
        return (
            f"no head_block fits TPU VMEM ({vmem_capacity_bytes} bytes) for "
            f"num_heads={num_heads}, head_dim={head_dim}, d_state={d_state}, "
            f"chunk_size={chunk_size}, mimo_rank={mimo_rank}, "
            f"is_mimo={resolved_is_mimo}, input_dtype={jnp.dtype(input_dtype)}, "
            f"rec_dtype={jnp.dtype(rec_dtype)}"
        )
    return None


def is_supported_by_ssd3_decode_pallas(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    mimo_rank: int = 1,
    input_dtype: jax.typing.DTypeLike = jnp.float32,
    rec_dtype: jax.typing.DTypeLike = jnp.float32,
    interpret: bool = False,
) -> bool:
    """Return whether ``ssd3_decode_inplace_pallas`` supports these shapes.

    When ``interpret=False``, calls ``pltpu.get_tpu_info()``; invoke only
    inside JIT tracing on the TPU worker (not engine/host config code).
    ``interpret=True`` skips the ``d_state % num_lanes`` check so small CPU
    test shapes can execute the Pallas kernel body.
    """
    return (
        _decode_unsupported_reason(
            num_heads=num_heads,
            head_dim=head_dim,
            d_state=d_state,
            mimo_rank=mimo_rank,
            input_dtype=input_dtype,
            rec_dtype=rec_dtype,
            interpret=bool(interpret),
        )
        is None
    )


def is_supported_by_ssd3_prefill_pallas(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int = 1,
    is_mimo: bool | None = None,
    input_dtype: jax.typing.DTypeLike = jnp.float32,
    rec_dtype: jax.typing.DTypeLike = jnp.float32,
    interpret: bool = False,
) -> bool:
    """Return whether ``ssd3_fused_ragged_prefill_pallas`` supports these shapes.

    When ``interpret=False``, calls ``pltpu.get_tpu_info()``; invoke only
    inside JIT tracing on the TPU worker (not engine/host config code).
    ``interpret=True`` skips the ``d_state % num_lanes`` check so small CPU
    test shapes can execute the Pallas kernel body.
    """
    return (
        _prefill_unsupported_reason(
            num_heads=num_heads,
            head_dim=head_dim,
            d_state=d_state,
            chunk_size=chunk_size,
            mimo_rank=mimo_rank,
            is_mimo=is_mimo,
            input_dtype=input_dtype,
            rec_dtype=rec_dtype,
            interpret=bool(interpret),
        )
        is None
    )


def is_supported_by_ssd3_fused_pallas(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    mimo_rank: int = 1,
    is_mimo: bool | None = None,
    input_dtype: jax.typing.DTypeLike = jnp.float32,
    rec_dtype: jax.typing.DTypeLike = jnp.float32,
    interpret: bool = False,
) -> bool:
    """Return whether both fused SSD-3 decode and prefill Pallas kernels apply.

    When ``interpret=False``, calls ``pltpu.get_tpu_info()``; invoke only
    inside JIT tracing on the TPU worker (not engine/host config code).
    ``interpret=True`` skips the ``d_state % num_lanes`` check for CPU tests.
    """
    return is_supported_by_ssd3_decode_pallas(
        num_heads=num_heads,
        head_dim=head_dim,
        d_state=d_state,
        mimo_rank=mimo_rank,
        input_dtype=input_dtype,
        rec_dtype=rec_dtype,
        interpret=interpret,
    ) and is_supported_by_ssd3_prefill_pallas(
        num_heads=num_heads,
        head_dim=head_dim,
        d_state=d_state,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
        input_dtype=input_dtype,
        rec_dtype=rec_dtype,
        interpret=interpret,
    )


def _validate_decode_inputs(
    recurrent_state: jax.Array,
    X_0: jax.Array,
    k_rot_0: jax.Array,
    q_rot_0: jax.Array,
    prev_x_0: jax.Array,
    prev_k_0: jax.Array,
    exp_adt_0: jax.Array,
    gamma_0: jax.Array,
    beta_0: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    valid_init_compact: jax.Array,
    compact_is_decode: jax.Array,
) -> tuple[int, int, int, int, int]:
    if X_0.ndim != 4 or min(X_0.shape) <= 0:
        raise ValueError(f"Expected positive 4D X_0 (k_cap, H, R, P), got {X_0.shape}.")
    k_cap, num_heads, mimo_rank, head_dim = X_0.shape
    if (
        k_rot_0.ndim != 4
        or k_rot_0.shape[:3] != (k_cap, num_heads, mimo_rank)
        or k_rot_0.shape[3] <= 0
    ):
        raise ValueError(
            "Expected positive 4D k_rot_0 "
            f"({k_cap}, {num_heads}, {mimo_rank}, N), got {k_rot_0.shape}."
        )
    d_state = k_rot_0.shape[3]
    if q_rot_0.shape != (k_cap, num_heads, mimo_rank, d_state):
        raise ValueError(
            f"Expected q_rot_0 shape {(k_cap, num_heads, mimo_rank, d_state)}, "
            f"got {q_rot_0.shape}."
        )
    if prev_x_0.shape != X_0.shape:
        raise ValueError(f"Expected prev_x_0 shape {X_0.shape}, got {prev_x_0.shape}.")
    if prev_k_0.shape != k_rot_0.shape:
        raise ValueError(
            f"Expected prev_k_0 shape {k_rot_0.shape}, got {prev_k_0.shape}."
        )
    if (
        recurrent_state.ndim != 4
        or recurrent_state.shape[0] <= 0
        or recurrent_state.shape[1:] != (num_heads, head_dim, d_state)
    ):
        raise ValueError(
            "Expected recurrent_state shape "
            f"(num_slots, {num_heads}, {head_dim}, {d_state}) with "
            f"num_slots > 0, got {recurrent_state.shape}."
        )
    for name, arr in (
        ("exp_adt_0", exp_adt_0),
        ("gamma_0", gamma_0),
        ("beta_0", beta_0),
    ):
        if arr.shape != (k_cap, num_heads):
            raise ValueError(
                f"Expected {name} shape {(k_cap, num_heads)}, got {arr.shape}."
            )
    for name, arr in (
        ("compact_slots", compact_slots),
        ("compact_valid_slot", compact_valid_slot),
        ("valid_init_compact", valid_init_compact),
        ("compact_is_decode", compact_is_decode),
    ):
        if arr.shape != (k_cap,):
            raise ValueError(f"Expected {name} shape {(k_cap,)}, got {arr.shape}.")
    return k_cap, num_heads, mimo_rank, head_dim, d_state


def _validate_tuning_overrides(
    num_heads: int,
    head_block: int | None,
    vmem_limit_bytes: int | None,
) -> None:
    """Validate optional explicit ``head_block`` and ``vmem_limit_bytes`` overrides."""
    if head_block is not None and (head_block <= 0 or num_heads % head_block != 0):
        raise ValueError(
            f"Expected positive head_block dividing num_heads={num_heads}, "
            f"got {head_block}."
        )
    if vmem_limit_bytes is not None and vmem_limit_bytes <= 0:
        raise ValueError(f"Expected positive vmem_limit_bytes, got {vmem_limit_bytes}.")


def ssd3_decode_inplace_pallas(
    recurrent_state: jax.Array,
    X_0: jax.Array,
    k_rot_0: jax.Array,
    q_rot_0: jax.Array,
    prev_x_0: jax.Array,
    prev_k_0: jax.Array,
    exp_adt_0: jax.Array,
    gamma_0: jax.Array,
    beta_0: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    valid_init_compact: jax.Array,
    compact_is_decode: jax.Array,
    num_active: jax.Array,
    *,
    head_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused in-place double-buffered TPU Pallas kernel for 1-token Mamba-3 decode.

    Computes for every active decode row ``s`` (``s < num_active`` and
    ``compact_is_decode[s]``) using ``float32`` / ``Precision.HIGHEST``
    contractions:
      - ``s_aug = rec[slot] + beta_0 * outer(prev_x_0, prev_k_0)`` when
        ``valid_init`` is True, else ``0``
      - ``s_new = s_aug * exp_adt_0 + gamma_0 * outer(X_0, k_rot_0)``
      - ``y_total = q_rot_0 @ s_new`` (includes trapezoidal diagonal via RoPE
        orthogonality)
      - ``rec[slot] = s_new`` in-place when ``compact_valid_slot[s]`` is True

    Active rows in ``compact_slots`` must refer to distinct cache slots.
    ``recurrent_state`` is aliased in-place via ``input_output_aliases``; callers
    should donate ``recurrent_state`` (e.g. via ``donate_argnums``) to avoid a
    full-cache HBM copy before each call. Raises ``ValueError`` when shapes,
    dtypes, or VMEM constraints fall outside the supported envelope; pass
    ``interpret=True`` (or a ``pltpu.InterpretParams`` instance) to execute the
    Pallas kernel body in CPU interpret mode.

    Args:
      recurrent_state: ``(num_slots, H, P, N)`` state cache (updated in-place).
      X_0: ``(k_cap, H, R, P)`` normalized 4D decode input (``R=1`` for SISO).
      k_rot_0: ``(k_cap, H, R, N)`` rotated unscaled key.
      q_rot_0: ``(k_cap, H, R, N)`` rotated query.
      prev_x_0: ``(k_cap, H, R, P)`` previous-token ``X`` from ``aux_state``.
      prev_k_0: ``(k_cap, H, R, N)`` previous-token ``k_rot`` from ``aux_state``.
      exp_adt_0: ``(k_cap, H)`` precomputed ``exp(A * dt)`` in ``float32``.
      gamma_0: ``(k_cap, H)`` trapezoidal ``dt * trap`` in ``float32``.
      beta_0: ``(k_cap, H)`` trapezoidal ``dt * (1 - trap)`` in ``float32``.
      compact_slots: ``(k_cap,)`` cache slot indices.
      compact_valid_slot: ``(k_cap,)`` boolean mask for writable slots.
      valid_init_compact: ``(k_cap,)`` boolean mask for slots carrying prior state.
      compact_is_decode: ``(k_cap,)`` boolean mask for 1-token decode rows.
      num_active: scalar ``int32`` count of non-empty sequences in compact order.
      head_block: optional explicit head tile size dividing ``H``. When omitted
        along with ``vmem_limit_bytes``, consults ``tuned_params_mapping`` and
        falls back to the VMEM-aware heuristic.
      vmem_limit_bytes: optional explicit scoped VMEM budget in bytes for
        ``pltpu.CompilerParams``.
      interpret: Run Pallas in host interpret mode (``True`` enables race
        detection via ``pltpu.InterpretParams(detect_races=True)``).

    Returns:
      ``(updated_recurrent_state, Y_1tok_with_diag)`` where ``Y_1tok_with_diag``
      has shape ``(k_cap, H, R, P)`` in ``float32`` with inactive rows zeroed.
    """
    k_cap, H, R, P, N = _validate_decode_inputs(
        recurrent_state,
        X_0,
        k_rot_0,
        q_rot_0,
        prev_x_0,
        prev_k_0,
        exp_adt_0,
        gamma_0,
        beta_0,
        compact_slots,
        compact_valid_slot,
        valid_init_compact,
        compact_is_decode,
    )
    _validate_tuning_overrides(H, head_block, vmem_limit_bytes)
    is_interpret = bool(interpret)
    interpret_param = _resolve_interpret_param(interpret)
    rec_dtype = recurrent_state.dtype
    num_slots = recurrent_state.shape[0]
    in_arrays = (("X_0", X_0), ("k_rot_0", k_rot_0), ("q_rot_0", q_rot_0))
    for name, arr in in_arrays:
        if not _is_supported_tpu_dtype(arr.dtype):
            raise ValueError(
                f"ssd3_decode_inplace_pallas: unsupported {name} dtype "
                f"{arr.dtype} (expected bfloat16 or float32)."
            )
    vmem_in_dtype = (
        jnp.float32
        if any(jnp.dtype(arr.dtype) == jnp.float32 for _, arr in in_arrays)
        else X_0.dtype
    )

    reason = _decode_unsupported_reason(
        num_heads=H,
        head_dim=P,
        d_state=N,
        mimo_rank=R,
        input_dtype=vmem_in_dtype,
        rec_dtype=rec_dtype,
        interpret=is_interpret,
    )
    if reason is not None:
        raise ValueError(f"ssd3_decode_inplace_pallas: {reason}.")

    geom = _get_tpu_vmem_geometry(interpret=is_interpret)
    assert geom is not None
    vmem_capacity_bytes, num_sublanes, num_lanes, default_vmem_limit_bytes = geom
    tuned = (
        get_tuned_params(
            make_decode_tuning_key(
                num_heads=H,
                head_dim=P,
                d_state=N,
                mimo_rank=R,
                input_dtype=vmem_in_dtype,
                rec_dtype=rec_dtype,
                batch_size=k_cap,
            )
        )
        if head_block is None and vmem_limit_bytes is None
        else None
    )
    resolved_vmem_limit = (
        vmem_limit_bytes
        if vmem_limit_bytes is not None
        else (
            tuned.vmem_limit_bytes
            if tuned is not None
            and tuned.vmem_limit_bytes is not None
            and 0 < tuned.vmem_limit_bytes <= vmem_capacity_bytes
            else default_vmem_limit_bytes
        )
    )
    if head_block is not None:
        hg: int | None = head_block
    elif tuned is not None and tuned.head_block > 0 and H % tuned.head_block == 0:
        hg = tuned.head_block
    else:
        hg = _select_decode_head_block(
            H,
            P,
            N,
            R,
            input_dtype=vmem_in_dtype,
            rec_dtype=rec_dtype,
            vmem_capacity_bytes=vmem_capacity_bytes,
            num_sublanes=num_sublanes,
            num_lanes=num_lanes,
        )
    assert hg is not None
    vmem_limit_bytes = resolved_vmem_limit
    num_hg = H // hg
    use_mxu = R > 1
    r_pad = _round_up(R, num_sublanes) if use_mxu else R

    def _pack_r(arr: jax.Array) -> jax.Array:
        if r_pad != R:
            arr = jnp.pad(arr, ((0, 0), (0, 0), (0, r_pad - R), (0, 0)))
        return jnp.swapaxes(
            arr.reshape(k_cap, num_hg, hg, r_pad, arr.shape[-1]), 0, 1
        ).reshape(num_hg, k_cap, hg * r_pad, arr.shape[-1])

    x_in = _pack_r(X_0)
    k_in = _pack_r(k_rot_0)
    q_in = _pack_r(q_rot_0)
    px_in = _pack_r(prev_x_0.astype(jnp.float32))
    pk_in = _pack_r(prev_k_0.astype(jnp.float32))

    scalars = jnp.zeros((k_cap, H, num_sublanes), dtype=jnp.float32)
    scalars = scalars.at[:, :, 0].set(exp_adt_0.astype(jnp.float32))
    scalars = scalars.at[:, :, 1].set(gamma_0.astype(jnp.float32))
    scalars = scalars.at[:, :, 2].set(beta_0.astype(jnp.float32))
    scalars_in = jnp.swapaxes(scalars.reshape(k_cap, num_hg, hg, num_sublanes), 0, 1)

    in_bounds_slot = (compact_slots >= 0) & (compact_slots < num_slots)
    slots_i32 = jnp.clip(compact_slots, 0, num_slots - 1).astype(jnp.int32)
    valid_slot_i32 = (compact_valid_slot & in_bounds_slot).astype(jnp.int32)
    valid_init_i32 = (valid_init_compact & in_bounds_slot).astype(jnp.int32)
    is_dec_i32 = compact_is_decode.astype(jnp.int32)
    clamped_num_active = jnp.clip(num_active, 0, k_cap).astype(jnp.int32)
    num_act_1d = jnp.reshape(clamped_num_active, (1,))

    def kernel(
        slots_ref,
        valid_slot_ref,
        valid_init_ref,
        is_dec_ref,
        num_act_ref,
        rec_hbm_ref,
        x_ref,
        k_ref,
        q_ref,
        px_ref,
        pk_ref,
        sc_ref,
        rec_out_hbm_ref,
        y_out_ref,
        s_read_buf,
        s_write_buf,
        read_sems,
        write_sems,
    ):
        del rec_hbm_ref  # Aliased in-place with rec_out_hbm_ref.
        g_i = pl.program_id(0)
        seq_i = pl.program_id(1)
        n_act = num_act_ref[0]
        h_off = g_i * hg

        cur = seq_i & 1
        nxt = (seq_i + 1) & 1

        @pl.when(seq_i == 0)
        def _prefetch_0():
            r0 = (n_act > 0) & (is_dec_ref[0] != 0) & (valid_init_ref[0] != 0)

            @pl.when(r0)
            def _s0():
                pltpu.make_async_copy(
                    rec_out_hbm_ref.at[slots_ref[0], pl.ds(h_off, hg)],
                    s_read_buf.at[0],
                    read_sems.at[0],
                ).start()

        @pl.when((seq_i + 1) < n_act)
        def _prefetch_nxt():
            rn = (is_dec_ref[seq_i + 1] != 0) & (valid_init_ref[seq_i + 1] != 0)

            @pl.when(rn)
            def _sn():
                pltpu.make_async_copy(
                    rec_out_hbm_ref.at[slots_ref[seq_i + 1], pl.ds(h_off, hg)],
                    s_read_buf.at[nxt],
                    read_sems.at[nxt],
                ).start()

        # Drain the write from seq_i - 2 unconditionally on active steps so
        # every start() pairs 1-to-1 with wait() even across mixed batches.
        @pl.when(seq_i >= 2)
        def _wait_w2():
            w2 = (is_dec_ref[seq_i - 2] != 0) & (valid_slot_ref[seq_i - 2] != 0)

            @pl.when(w2)
            def _ww2():
                pltpu.make_async_copy(
                    s_write_buf.at[cur],
                    rec_out_hbm_ref.at[slots_ref[seq_i - 2], pl.ds(h_off, hg)],
                    write_sems.at[cur],
                ).wait()

        do_compute = (seq_i < n_act) & (is_dec_ref[seq_i] != 0)
        do_read = do_compute & (valid_init_ref[seq_i] != 0)
        do_write = do_compute & (valid_slot_ref[seq_i] != 0)
        slot = slots_ref[seq_i]

        @pl.when(do_read)
        def _wait_cur():
            pltpu.make_async_copy(
                rec_out_hbm_ref.at[slot, pl.ds(h_off, hg)],
                s_read_buf.at[cur],
                read_sems.at[cur],
            ).wait()

        @pl.when(~do_compute)
        def _zero_y():
            y_out_ref[...] = jnp.zeros_like(y_out_ref[...])

        @pl.when(do_compute)
        def _compute():
            sc_g = sc_ref[...]
            exp_adt_g = sc_g[:, 0]
            gamma_g = sc_g[:, 1]
            beta_g = sc_g[:, 2]
            s_raw = s_read_buf[cur].astype(jnp.float32)

            if use_mxu:
                xr = x_ref[...].reshape(hg, r_pad, P).astype(jnp.float32)
                kr = k_ref[...].reshape(hg, r_pad, N).astype(jnp.float32)
                qr = q_ref[...].reshape(hg, r_pad, N).astype(jnp.float32)
                pxr = px_ref[...].reshape(hg, r_pad, P).astype(jnp.float32)
                pkr = pk_ref[...].reshape(hg, r_pad, N).astype(jnp.float32)

                trap = jax.lax.dot_general(
                    pxr,
                    pkr,
                    (((1,), (1,)), ((0,), (0,))),
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
                s_aug = jnp.where(
                    do_read,
                    s_raw + trap * beta_g[:, None, None],
                    jnp.zeros((hg, P, N), dtype=jnp.float32),
                )
                kv = jax.lax.dot_general(
                    xr,
                    kr,
                    (((1,), (1,)), ((0,), (0,))),
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
                s_new = s_aug * exp_adt_g[:, None, None] + kv * gamma_g[:, None, None]
                yg = jax.lax.dot_general(
                    qr,
                    s_new,
                    (((2,), (2,)), ((0,), (0,))),
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                ).reshape(hg * r_pad, P)
            else:
                xg = x_ref[...].astype(jnp.float32)
                kg = k_ref[...].astype(jnp.float32)
                qg = q_ref[...].astype(jnp.float32)
                pxg = px_ref[...].astype(jnp.float32)
                pkg = pk_ref[...].astype(jnp.float32)

                trap = pxg[:, :, None] * pkg[:, None, :] * beta_g[:, None, None]
                s_aug = jnp.where(
                    do_read,
                    s_raw + trap,
                    jnp.zeros((hg, P, N), dtype=jnp.float32),
                )
                s_new = (
                    s_aug * exp_adt_g[:, None, None]
                    + xg[:, :, None] * kg[:, None, :] * gamma_g[:, None, None]
                )
                yg = jnp.sum(s_new * qg[:, None, :], axis=-1)

            y_out_ref[...] = yg
            s_write_buf[cur] = s_new.astype(rec_dtype)

            @pl.when(do_write)
            def _start_wcur():
                pltpu.make_async_copy(
                    s_write_buf.at[cur],
                    rec_out_hbm_ref.at[slot, pl.ds(h_off, hg)],
                    write_sems.at[cur],
                ).start()

        last_iter = seq_i == (jnp.maximum(n_act, jnp.int32(1)) - 1)

        @pl.when(last_iter)
        def _drain_writes():
            @pl.when(seq_i >= 1)
            def _drain_prev():
                wp = (
                    ((seq_i - 1) < n_act)
                    & (is_dec_ref[seq_i - 1] != 0)
                    & (valid_slot_ref[seq_i - 1] != 0)
                )

                @pl.when(wp)
                def _dwp():
                    pltpu.make_async_copy(
                        s_write_buf.at[nxt],
                        rec_out_hbm_ref.at[slots_ref[seq_i - 1], pl.ds(h_off, hg)],
                        write_sems.at[nxt],
                    ).wait()

            @pl.when(do_write)
            def _drain_cur():
                pltpu.make_async_copy(
                    s_write_buf.at[cur],
                    rec_out_hbm_ref.at[slot, pl.ds(h_off, hg)],
                    write_sems.at[cur],
                ).wait()

    grid_seqs = jnp.maximum(num_act_1d[0], jnp.int32(1))
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    rec_out, y_out = cast(
        tuple[jax.Array, jax.Array],
        pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[
                    hbm_spec,
                    pl.BlockSpec(
                        (None, None, hg * r_pad, P),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                    pl.BlockSpec(
                        (None, None, hg * r_pad, N),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                    pl.BlockSpec(
                        (None, None, hg * r_pad, N),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                    pl.BlockSpec(
                        (None, None, hg * r_pad, P),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                    pl.BlockSpec(
                        (None, None, hg * r_pad, N),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                    pl.BlockSpec(
                        (None, None, hg, num_sublanes),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                ],
                out_specs=[
                    hbm_spec,
                    pl.BlockSpec(
                        (None, None, hg * r_pad, P),
                        lambda g, s, *_: (g, s, 0, 0),
                    ),
                ],
                scratch_shapes=[
                    pltpu.VMEM((2, hg, P, N), rec_dtype),
                    pltpu.VMEM((2, hg, P, N), rec_dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
                grid=(num_hg, grid_seqs),
            ),
            out_shape=[
                jax.ShapeDtypeStruct(recurrent_state.shape, rec_dtype),
                jax.ShapeDtypeStruct((num_hg, k_cap, hg * r_pad, P), jnp.float32),
            ],
            input_output_aliases={5: 0},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            interpret=interpret_param,
            name="ssd3_decode_inplace_pallas",
        )(
            slots_i32,
            valid_slot_i32,
            valid_init_i32,
            is_dec_i32,
            num_act_1d,
            recurrent_state,
            x_in,
            k_in,
            q_in,
            px_in,
            pk_in,
            scalars_in,
        ),
    )
    y_reshaped = jnp.swapaxes(y_out, 0, 1).reshape(k_cap, H, r_pad, P)[:, :, :R, :]
    active_row_mask = jnp.arange(k_cap, dtype=jnp.int32) < clamped_num_active
    y_masked = jnp.where(active_row_mask[:, None, None, None], y_reshaped, 0.0)
    return rec_out, y_masked


def _ssd3_decode_inplace_reference(
    recurrent_state: jax.Array,
    X_0: jax.Array,
    k_rot_0: jax.Array,
    q_rot_0: jax.Array,
    prev_x_0: jax.Array,
    prev_k_0: jax.Array,
    exp_adt_0: jax.Array,
    gamma_0: jax.Array,
    beta_0: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    valid_init_compact: jax.Array,
    compact_is_decode: jax.Array,
    num_active: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX float32 reference matching ``ssd3_decode_inplace_pallas``.

    Shared parity oracle used by unit/TPU tests and the offline kernel tuner
    (not a runtime fallback).
    """
    k_cap = X_0.shape[0]
    num_slots = recurrent_state.shape[0]
    clamped_active = jnp.clip(num_active, 0, k_cap).astype(jnp.int32)
    active_rows = jnp.arange(k_cap, dtype=jnp.int32) < clamped_active
    in_bounds = (compact_slots >= 0) & (compact_slots < num_slots)
    safe_slots = jnp.clip(compact_slots, 0, num_slots - 1).astype(jnp.int32)

    do_compute = active_rows & compact_is_decode
    do_read = do_compute & valid_init_compact & in_bounds
    do_write = do_compute & compact_valid_slot & in_bounds

    init_s = jnp.where(
        do_read[:, None, None, None],
        recurrent_state[safe_slots].astype(jnp.float32),
        0.0,
    )
    trap = (
        jnp.einsum(
            "shrp,shrn->shpn",
            prev_x_0.astype(jnp.float32),
            prev_k_0.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        * beta_0.astype(jnp.float32)[:, :, None, None]
    )
    s_aug = jnp.where(do_read[:, None, None, None], init_s + trap, 0.0)
    kv = (
        jnp.einsum(
            "shrp,shrn->shpn",
            X_0.astype(jnp.float32),
            k_rot_0.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        * gamma_0.astype(jnp.float32)[:, :, None, None]
    )
    s_new = s_aug * exp_adt_0.astype(jnp.float32)[:, :, None, None] + kv
    y_total = jnp.einsum(
        "shrn,shpn->shrp",
        q_rot_0.astype(jnp.float32),
        s_new,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    y_total = jnp.where(do_compute[:, None, None, None], y_total, 0.0)

    scatter_slots = jnp.where(do_write, safe_slots, num_slots)
    updated_rec = recurrent_state.at[scatter_slots].set(
        s_new.astype(recurrent_state.dtype), mode="drop"
    )
    return updated_rec, y_total


def _validate_prefill_inputs(
    packed: PackedSSD3Prefill,
    D_param: jax.Array,
    mimo_x: jax.Array | None,
    mimo_o: jax.Array | None,
    mimo_z: jax.Array | None,
    init_h_per_seq: jax.Array,
    recurrent_state: jax.Array,
    *,
    chunk_size: int,
    mimo_rank: int,
    is_mimo: bool | None = None,
) -> tuple[int, int, int, int, int, bool]:
    if chunk_size <= 0 or mimo_rank <= 0:
        raise ValueError(
            "Expected positive chunk_size and mimo_rank, got "
            f"chunk_size={chunk_size}, mimo_rank={mimo_rank}."
        )
    if packed.v_packed.ndim != 3 or min(packed.v_packed.shape) <= 0:
        raise ValueError(
            "Expected positive 3D packed.v_packed (H, T_pad, P), "
            f"got {packed.v_packed.shape}."
        )
    H, t_pad, P = packed.v_packed.shape
    if t_pad < chunk_size:
        raise ValueError(
            f"Expected packed.v_packed length t_pad ({t_pad}) >= chunk_size "
            f"({chunk_size})."
        )
    if (
        packed.B_packed.ndim != 3
        or packed.B_packed.shape[:2] != (H, t_pad * mimo_rank)
        or packed.B_packed.shape[2] <= 0
    ):
        raise ValueError(
            f"Expected packed.B_packed shape ({H}, {t_pad * mimo_rank}, N), "
            f"got {packed.B_packed.shape}."
        )
    N = packed.B_packed.shape[2]
    if packed.C_packed.shape != packed.B_packed.shape:
        raise ValueError(
            f"Expected packed.C_packed shape {packed.B_packed.shape}, "
            f"got {packed.C_packed.shape}."
        )
    block_len = chunk_size * mimo_rank
    if packed.chunk_tok_start.ndim != 1 or packed.chunk_tok_start.shape[0] <= 0:
        raise ValueError(
            f"Expected positive 1D chunk_tok_start, got {packed.chunk_tok_start.shape}."
        )
    max_chunks = packed.chunk_tok_start.shape[0]
    for name, arr in (
        ("chunk_is_start", packed.chunk_is_start),
        ("chunk_has_init", packed.chunk_has_init),
        ("chunk_init_idx", packed.chunk_init_idx),
        ("chunk_out_slot", packed.chunk_out_slot),
    ):
        if arr.shape != (max_chunks,):
            raise ValueError(
                f"Expected packed.{name} shape {(max_chunks,)}, got {arr.shape}."
            )
    if packed.chunk_valid_len is not None and packed.chunk_valid_len.shape != (
        max_chunks,
    ):
        raise ValueError(
            f"Expected packed.chunk_valid_len shape {(max_chunks,)}, "
            f"got {packed.chunk_valid_len.shape}."
        )
    for name, arr in (
        ("adt_c", packed.adt_c),
        ("w_c", packed.w_c),
        ("gamma_c", packed.gamma_c),
    ):
        if arr.shape != (max_chunks, H, block_len):
            raise ValueError(
                f"Expected packed.{name} shape {(max_chunks, H, block_len)}, "
                f"got {arr.shape}."
            )
    if D_param.shape != (H,):
        raise ValueError(f"Expected D_param shape {(H,)}, got {D_param.shape}.")
    if (
        init_h_per_seq.ndim != 4
        or init_h_per_seq.shape[0] <= 0
        or init_h_per_seq.shape[1:] != (H, P, N)
    ):
        raise ValueError(
            f"Expected init_h_per_seq shape (max_init, {H}, {P}, {N}), "
            f"got {init_h_per_seq.shape}."
        )
    if (
        recurrent_state.ndim != 4
        or recurrent_state.shape[0] <= 0
        or recurrent_state.shape[1:] != (H, P, N)
    ):
        raise ValueError(
            f"Expected recurrent_state shape (num_slots, {H}, {P}, {N}), "
            f"got {recurrent_state.shape}."
        )
    has_any_mimo_arg = any(
        arg is not None for arg in (packed.z_packed, mimo_x, mimo_o, mimo_z)
    )
    resolved_is_mimo = (
        (mimo_rank > 1 or has_any_mimo_arg) if is_mimo is None else is_mimo
    )
    if not resolved_is_mimo:
        if mimo_rank != 1:
            raise ValueError(
                f"Expected mimo_rank=1 when is_mimo=False, got mimo_rank={mimo_rank}."
            )
        if has_any_mimo_arg:
            raise ValueError(
                "Expected packed.z_packed, mimo_x, mimo_o, and mimo_z to be None "
                "when is_mimo=False."
            )
    else:
        if packed.z_packed is None or packed.z_packed.shape != (H, t_pad, P):
            raise ValueError(
                f"Expected packed.z_packed shape {(H, t_pad, P)} when is_mimo=True."
            )
        for name, arr in (("mimo_x", mimo_x), ("mimo_o", mimo_o), ("mimo_z", mimo_z)):
            if arr is None or arr.shape != (H, mimo_rank, P):
                raise ValueError(
                    f"Expected {name} shape {(H, mimo_rank, P)} when is_mimo=True."
                )
    return H, P, N, block_len, max_chunks, resolved_is_mimo


def ssd3_fused_ragged_prefill_pallas(
    packed: PackedSSD3Prefill,
    D_param: jax.Array,
    mimo_x: jax.Array | None,
    mimo_o: jax.Array | None,
    mimo_z: jax.Array | None,
    init_h_per_seq: jax.Array,
    recurrent_state: jax.Array,
    *,
    chunk_size: int,
    mimo_rank: int,
    is_mimo: bool | None = None,
    head_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    num_tokens_bucket: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-kernel fused trapezoidal SSD-3 prefill kernel over active chunks.

    Preserves stock ``float32`` / ``jax.lax.Precision.HIGHEST`` numerics:
    ``y_intra``, ``bx_dec``, and ``y_inter`` run in ``float32`` at
    ``Precision.HIGHEST``; contractions whose inputs are already ``bfloat16``
    in HBM (``C @ B^T`` and MIMO ``v``/``z`` token expansion) use bit-exact
    1-pass ``bfloat16`` -> ``float32`` MXU accumulation (falling back to
    ``Precision.HIGHEST`` for ``float32`` streams); and MIMO rank-``R`` output
    reduction uses an FP32-equivalent native ``float32`` VPU sum over ``R``.
    Uses ping-pong double-buffered HBM DMAs whenever the double-buffered VMEM
    estimate fits within 85% of the scoped VMEM limit. Chunks
    ``[0, packed.num_active_chunks)`` in ``Y_out_chunks`` contain the computed
    outputs; inactive trailing chunks ``>= packed.num_active_chunks`` are not
    written by the Pallas grid.

    ``recurrent_state`` is aliased in-place via ``input_output_aliases``; callers
    should donate ``recurrent_state`` (e.g. via ``donate_argnums``) to avoid a
    full-cache HBM copy before each call. Raises ``ValueError`` when shapes,
    dtypes, or VMEM constraints fall outside the supported envelope; pass
    ``interpret=True`` (or a ``pltpu.InterpretParams`` instance) to execute the
    Pallas kernel body in CPU interpret mode.

    Set ``is_mimo=True`` to apply ``mimo_x``/``mimo_o``/``mimo_z`` and
    ``packed.z_packed`` gating (including rank-1 MIMO layers with
    ``mimo_rank=1``). When ``is_mimo`` is omitted (``None``), MIMO mode is
    inferred if ``mimo_rank > 1`` or any MIMO tensor is supplied.

    Returns:
      ``(Y_out_chunks, updated_recurrent_state)`` where ``Y_out_chunks`` has
      shape ``(max_chunks, H, chunk_size, P)`` in ``packed.v_packed.dtype`` and
      already includes the trapezoidal diagonal, ``D`` skip, and (for MIMO)
      ``silu(z * mimo_z) * mimo_o`` rank reduction.
    """
    H, P, N, block_len, max_chunks, resolved_is_mimo = _validate_prefill_inputs(
        packed,
        D_param,
        mimo_x,
        mimo_o,
        mimo_z,
        init_h_per_seq,
        recurrent_state,
        chunk_size=chunk_size,
        mimo_rank=mimo_rank,
        is_mimo=is_mimo,
    )
    _validate_tuning_overrides(H, head_block, vmem_limit_bytes)
    is_interpret = bool(interpret)
    interpret_param = _resolve_interpret_param(interpret)
    R = mimo_rank
    t_pad = packed.v_packed.shape[1]
    rec_dtype = recurrent_state.dtype
    in_dtype = packed.v_packed.dtype
    num_slots = recurrent_state.shape[0]
    max_init = init_h_per_seq.shape[0]

    stream_arrays: list[tuple[str, jax.Array]] = [
        ("v_packed", packed.v_packed),
        ("B_packed", packed.B_packed),
        ("C_packed", packed.C_packed),
    ]
    if resolved_is_mimo:
        assert packed.z_packed is not None
        stream_arrays.append(("z_packed", packed.z_packed))
    for name, arr in stream_arrays:
        if not _is_supported_tpu_dtype(arr.dtype):
            raise ValueError(
                f"ssd3_fused_ragged_prefill_pallas: unsupported packed.{name} "
                f"dtype {arr.dtype} (expected bfloat16 or float32)."
            )
    vmem_in_dtype = (
        jnp.float32
        if any(jnp.dtype(arr.dtype) == jnp.float32 for _, arr in stream_arrays)
        else in_dtype
    )

    reason = _prefill_unsupported_reason(
        num_heads=H,
        head_dim=P,
        d_state=N,
        chunk_size=chunk_size,
        mimo_rank=R,
        is_mimo=resolved_is_mimo,
        input_dtype=vmem_in_dtype,
        rec_dtype=rec_dtype,
        interpret=is_interpret,
    )
    if reason is not None:
        raise ValueError(f"ssd3_fused_ragged_prefill_pallas: {reason}.")

    geom = _get_tpu_vmem_geometry(interpret=is_interpret)
    assert geom is not None
    vmem_capacity_bytes, num_sublanes, num_lanes, default_vmem_limit_bytes = geom
    resolved_tokens_bucket = (
        num_tokens_bucket if num_tokens_bucket is not None else max_chunks * chunk_size
    )
    tuned = (
        get_tuned_params(
            make_prefill_tuning_key(
                num_heads=H,
                head_dim=P,
                d_state=N,
                chunk_size=chunk_size,
                mimo_rank=R,
                is_mimo=resolved_is_mimo,
                input_dtype=vmem_in_dtype,
                rec_dtype=rec_dtype,
                batch_size=resolved_tokens_bucket,
            )
        )
        if head_block is None and vmem_limit_bytes is None
        else None
    )
    resolved_vmem_limit = (
        vmem_limit_bytes
        if vmem_limit_bytes is not None
        else (
            tuned.vmem_limit_bytes
            if tuned is not None
            and tuned.vmem_limit_bytes is not None
            and 0 < tuned.vmem_limit_bytes <= vmem_capacity_bytes
            else default_vmem_limit_bytes
        )
    )
    if head_block is not None:
        hg: int | None = head_block
    elif tuned is not None and tuned.head_block > 0 and H % tuned.head_block == 0:
        hg = tuned.head_block
    else:
        hg = _select_prefill_head_block(
            H,
            P,
            N,
            chunk_size,
            R,
            is_mimo=resolved_is_mimo,
            input_dtype=vmem_in_dtype,
            rec_dtype=rec_dtype,
            vmem_capacity_bytes=vmem_capacity_bytes,
            num_sublanes=num_sublanes,
            num_lanes=num_lanes,
        )
    assert hg is not None
    vmem_limit_bytes = resolved_vmem_limit
    num_hg = H // hg

    adt_t = packed.adt_c.astype(jnp.float32).reshape(max_chunks, num_hg, hg, block_len)
    w_t = packed.w_c.astype(jnp.float32).reshape(max_chunks, num_hg, hg, block_len)
    gamma_t = packed.gamma_c.astype(jnp.float32).reshape(
        max_chunks, num_hg, hg, block_len
    )
    d_t = jnp.broadcast_to(
        D_param.reshape(num_hg, hg, 1).astype(jnp.float32),
        (num_hg, hg, P),
    )
    init_h_f32 = init_h_per_seq.astype(jnp.float32)

    # Check bounds and clip before casting to int32 so out-of-range int64
    # values cannot wrap into valid indices under `disable_bounds_checks=True`.
    max_t0_sub = (t_pad - chunk_size) // num_sublanes
    tok_start_div_sub = jnp.clip(
        packed.chunk_tok_start // num_sublanes,
        0,
        max_t0_sub,
    ).astype(jnp.int32)
    is_start_i32 = (packed.chunk_is_start != 0).astype(jnp.int32)
    init_in_bounds = (packed.chunk_init_idx >= 0) & (packed.chunk_init_idx < max_init)
    init_idx_i32 = jnp.clip(packed.chunk_init_idx, 0, max_init - 1).astype(jnp.int32)
    has_init_i32 = ((packed.chunk_has_init != 0) & init_in_bounds).astype(jnp.int32)
    out_slot_valid = (packed.chunk_out_slot >= 0) & (packed.chunk_out_slot < num_slots)
    out_slot_i32 = jnp.where(
        out_slot_valid,
        jnp.clip(packed.chunk_out_slot, 0, num_slots - 1).astype(jnp.int32),
        jnp.int32(-1),
    )
    if packed.chunk_valid_len is None:
        valid_len_i32 = jnp.full((max_chunks,), chunk_size, dtype=jnp.int32)
    else:
        valid_len_i32 = jnp.clip(packed.chunk_valid_len, 0, chunk_size).astype(
            jnp.int32
        )
    num_act_1d = jnp.reshape(
        jnp.clip(packed.num_active_chunks, 0, max_chunks).astype(jnp.int32), (1,)
    )
    need_rec_cast = jnp.dtype(rec_dtype) != jnp.float32

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    buf1 = pl.Buffered(buffer_count=1)

    in_specs: list[pl.BlockSpec] = [
        hbm_spec,  # 7: v_packed
        hbm_spec,  # 8: B_packed
        hbm_spec,  # 9: C_packed
        hbm_spec,  # 10: init_h_per_seq
        hbm_spec,  # 11: recurrent_state (aliased to output 1)
        pl.BlockSpec((None, None, hg, block_len), lambda g, c, *_: (c, g, 0, 0)),
        pl.BlockSpec((None, None, hg, block_len), lambda g, c, *_: (c, g, 0, 0)),
        pl.BlockSpec((None, None, hg, block_len), lambda g, c, *_: (c, g, 0, 0)),
        pl.BlockSpec((None, hg, P), lambda g, c, *_: (g, 0, 0), pipeline_mode=buf1),
    ]
    call_args: list[jax.Array] = [
        tok_start_div_sub,
        is_start_i32,
        has_init_i32,
        init_idx_i32,
        out_slot_i32,
        valid_len_i32,
        num_act_1d,
        packed.v_packed,
        packed.B_packed,
        packed.C_packed,
        init_h_f32,
        recurrent_state,
        adt_t,
        w_t,
        gamma_t,
        d_t,
    ]
    mimo_tile_rows = 0
    if resolved_is_mimo:
        assert packed.z_packed is not None
        assert mimo_x is not None and mimo_o is not None and mimo_z is not None
        if R == 1:
            mx_t = mimo_x[:, 0, :].reshape(num_hg, hg, P).astype(jnp.float32)
            mo_t = mimo_o[:, 0, :].reshape(num_hg, hg, P).astype(jnp.float32)
            mz_t = mimo_z[:, 0, :].reshape(num_hg, hg, P).astype(jnp.float32)
            mimo_spec = pl.BlockSpec(
                (None, hg, P),
                lambda g, c, *_: (g, 0, 0),
                pipeline_mode=buf1,
            )
        else:
            # Tile only to `lcm(R, num_sublanes)` rows in HBM (e.g. 8 rows for
            # R=4, 16x smaller than chunk_size*R=128) so BlockSpec DMAs are
            # sublane-aligned while repeating cleanly inside VMEM via `jnp.tile`.
            mimo_tile_rows = math.lcm(R, num_sublanes)
            reps_hbm = mimo_tile_rows // R
            mx_t = (
                jnp.broadcast_to(mimo_x[:, None, :, :], (H, reps_hbm, R, P))
                .reshape(num_hg, hg, mimo_tile_rows, P)
                .astype(jnp.float32)
            )
            mo_t = (
                jnp.broadcast_to(mimo_o[:, None, :, :], (H, reps_hbm, R, P))
                .reshape(num_hg, hg, mimo_tile_rows, P)
                .astype(jnp.float32)
            )
            mz_t = (
                jnp.broadcast_to(mimo_z[:, None, :, :], (H, reps_hbm, R, P))
                .reshape(num_hg, hg, mimo_tile_rows, P)
                .astype(jnp.float32)
            )
            mimo_spec = pl.BlockSpec(
                (None, hg, mimo_tile_rows, P),
                lambda g, c, *_: (g, 0, 0, 0),
                pipeline_mode=buf1,
            )
        in_specs.extend([hbm_spec, mimo_spec, mimo_spec, mimo_spec])
        call_args.extend([packed.z_packed, mx_t, mo_t, mz_t])

    double_buffer_budget = int(
        _PREFILL_DOUBLE_BUFFER_VMEM_FRACTION
        * (vmem_limit_bytes if vmem_limit_bytes is not None else vmem_capacity_bytes)
    )
    use_double_buffer = (
        _estimate_prefill_vmem_bytes(
            hg,
            P,
            N,
            chunk_size,
            R,
            is_mimo=resolved_is_mimo,
            input_dtype=vmem_in_dtype,
            rec_dtype=rec_dtype,
            num_sublanes=num_sublanes,
            num_lanes=num_lanes,
            double_buffer=True,
        )
        <= double_buffer_budget
    )
    nbuf = 2 if use_double_buffer else 1
    use_bf16_cb = (
        jnp.dtype(packed.B_packed.dtype) == jnp.bfloat16
        and jnp.dtype(packed.C_packed.dtype) == jnp.bfloat16
    )
    use_bf16_v_etok = jnp.dtype(in_dtype) == jnp.bfloat16
    use_bf16_z_etok = (
        resolved_is_mimo
        and packed.z_packed is not None
        and jnp.dtype(packed.z_packed.dtype) == jnp.bfloat16
    )

    scratch_shapes: list[Any] = [
        pltpu.VMEM((hg, P, N), jnp.float32),
        pltpu.VMEM((nbuf, hg, chunk_size, P), in_dtype),
        pltpu.VMEM((nbuf, hg, block_len, N), packed.B_packed.dtype),
        pltpu.VMEM((nbuf, hg, block_len, N), packed.C_packed.dtype),
        pltpu.VMEM((nbuf, hg, chunk_size, P), in_dtype),
        pltpu.SemaphoreType.DMA((nbuf,)),  # r_v_sems
        pltpu.SemaphoreType.DMA((nbuf,)),  # r_b_sems
        pltpu.SemaphoreType.DMA((nbuf,)),  # r_c_sems
        pltpu.SemaphoreType.DMA((nbuf,)),  # w_y_sems
        pltpu.SemaphoreType.DMA((1,)),  # s_sem
    ]
    if resolved_is_mimo:
        assert packed.z_packed is not None
        scratch_shapes.append(
            pltpu.VMEM((nbuf, hg, chunk_size, P), packed.z_packed.dtype)
        )
        scratch_shapes.append(pltpu.SemaphoreType.DMA((nbuf,)))  # r_z_sems
    if need_rec_cast:
        scratch_shapes.append(pltpu.VMEM((hg, P, N), rec_dtype))

    def kernel(*refs):
        idx = 0
        tok_start_ref = refs[idx]
        is_start_ref = refs[idx + 1]
        has_init_ref = refs[idx + 2]
        init_idx_ref = refs[idx + 3]
        out_slot_ref = refs[idx + 4]
        valid_len_ref = refs[idx + 5]
        num_act_ref = refs[idx + 6]
        idx += 7

        v_hbm_ref = refs[idx]
        b_hbm_ref = refs[idx + 1]
        c_hbm_ref = refs[idx + 2]
        init_h_hbm_ref = refs[idx + 3]
        # refs[idx + 4] is rec_hbm_ref, aliased in-place with rec_out_hbm_ref.
        adt_ref = refs[idx + 5]
        w_ref = refs[idx + 6]
        gamma_ref = refs[idx + 7]
        d_ref = refs[idx + 8]
        idx += 9

        z_hbm_ref = mx_ref = mo_ref = mz_ref = None
        if resolved_is_mimo:
            z_hbm_ref = refs[idx]
            mx_ref = refs[idx + 1]
            mo_ref = refs[idx + 2]
            mz_ref = refs[idx + 3]
            idx += 4

        y_out_hbm_ref = refs[idx]
        rec_out_hbm_ref = refs[idx + 1]
        idx += 2

        s_ref = refs[idx]
        v_buf = refs[idx + 1]
        b_buf = refs[idx + 2]
        c_buf = refs[idx + 3]
        y_buf = refs[idx + 4]
        r_v_sems = refs[idx + 5]
        r_b_sems = refs[idx + 6]
        r_c_sems = refs[idx + 7]
        w_y_sems = refs[idx + 8]
        s_sem = refs[idx + 9]
        idx += 10

        z_buf = None
        r_z_sems = None
        if resolved_is_mimo:
            z_buf = refs[idx]
            r_z_sems = refs[idx + 1]
            idx += 2
        s_out_buf = refs[idx] if need_rec_cast else None

        g_i = pl.program_id(0)
        c_i = pl.program_id(1)
        n_act = num_act_ref[0]
        h_off = g_i * hg

        cur = (c_i & 1) if use_double_buffer else 0
        nxt = ((c_i + 1) & 1) if use_double_buffer else 0

        def _t0_for(ci):
            ts = jnp.minimum(
                jnp.maximum(tok_start_ref[ci], jnp.int32(0)), jnp.int32(max_t0_sub)
            )
            return ts * num_sublanes, ts * (num_sublanes * R)

        def _start_reads(ci, slot):
            t0, t0_r = _t0_for(ci)
            pltpu.make_async_copy(
                v_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0, chunk_size)],
                v_buf.at[slot],
                r_v_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                b_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0_r, block_len)],
                b_buf.at[slot],
                r_b_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                c_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0_r, block_len)],
                c_buf.at[slot],
                r_c_sems.at[slot],
            ).start()
            if resolved_is_mimo:
                assert (
                    z_hbm_ref is not None and z_buf is not None and r_z_sems is not None
                )
                pltpu.make_async_copy(
                    z_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0, chunk_size)],
                    z_buf.at[slot],
                    r_z_sems.at[slot],
                ).start()

        def _wait_reads(ci, slot):
            t0, t0_r = _t0_for(ci)
            pltpu.make_async_copy(
                v_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0, chunk_size)],
                v_buf.at[slot],
                r_v_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                b_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0_r, block_len)],
                b_buf.at[slot],
                r_b_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                c_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0_r, block_len)],
                c_buf.at[slot],
                r_c_sems.at[slot],
            ).wait()
            if resolved_is_mimo:
                assert (
                    z_hbm_ref is not None and z_buf is not None and r_z_sems is not None
                )
                pltpu.make_async_copy(
                    z_hbm_ref.at[pl.ds(h_off, hg), pl.ds(t0, chunk_size)],
                    z_buf.at[slot],
                    r_z_sems.at[slot],
                ).wait()

        def _start_y_write(ci, slot):
            pltpu.make_async_copy(
                y_buf.at[slot],
                y_out_hbm_ref.at[ci, pl.ds(h_off, hg)],
                w_y_sems.at[slot],
            ).start()

        def _wait_y_write(ci, slot):
            pltpu.make_async_copy(
                y_buf.at[slot],
                y_out_hbm_ref.at[ci, pl.ds(h_off, hg)],
                w_y_sems.at[slot],
            ).wait()

        @pl.when(c_i < n_act)
        def _run_chunk():
            if use_double_buffer:

                @pl.when(c_i == 0)
                def _pf0():
                    _start_reads(0, 0)

                @pl.when((c_i + 1) < n_act)
                def _pfnxt():
                    _start_reads(c_i + 1, nxt)

                @pl.when(c_i >= 2)
                def _drain_y2():
                    _wait_y_write(c_i - 2, cur)
            else:
                _start_reads(c_i, 0)

            is_start = is_start_ref[c_i] != 0
            raw_init_c = init_idx_ref[c_i]
            init_valid = (raw_init_c >= 0) & (raw_init_c < max_init)
            safe_init_idx = jnp.minimum(
                jnp.maximum(raw_init_c, jnp.int32(0)), jnp.int32(max_init - 1)
            )
            do_init_read = is_start & (has_init_ref[c_i] != 0) & init_valid
            # Always initialize VMEM carry scratch on chunk 0 (even if
            # chunk_is_start[0] == 0) so stale VMEM from earlier head groups or
            # kernel calls is never read.
            do_zero_init = (is_start | (c_i == 0)) & (~do_init_read)
            out_slot = out_slot_ref[c_i]
            do_save = (out_slot >= 0) & (out_slot < num_slots)
            safe_out_slot = jnp.minimum(
                jnp.maximum(out_slot, jnp.int32(0)), jnp.int32(num_slots - 1)
            )

            @pl.when(do_init_read)
            def _start_init():
                pltpu.make_async_copy(
                    init_h_hbm_ref.at[safe_init_idx, pl.ds(h_off, hg)],
                    s_ref,
                    s_sem.at[0],
                ).start()

            @pl.when(do_zero_init)
            def _zero_init():
                s_ref[...] = jnp.zeros((hg, P, N), dtype=jnp.float32)

            _wait_reads(c_i, cur)

            @pl.when(do_init_read)
            def _wait_init():
                pltpu.make_async_copy(
                    init_h_hbm_ref.at[safe_init_idx, pl.ds(h_off, hg)],
                    s_ref,
                    s_sem.at[0],
                ).wait()

            # Zero-mask invalid tail/adjacent-request rows with `jnp.where`
            # before any matmul so `0.0 * Inf/NaN` from co-batched sequences
            # packed within the same `[t0, t0 + chunk_size)` DMA window cannot
            # contaminate valid outputs or recurrent states.
            valid_len = jnp.minimum(
                jnp.maximum(valid_len_ref[c_i], jnp.int32(0)), jnp.int32(chunk_size)
            )
            valid_bl_len = valid_len * R
            valid_q_3d = (
                jax.lax.broadcasted_iota(jnp.int32, (hg, chunk_size, P), 1) < valid_len
            )
            valid_bl_2d = (
                jax.lax.broadcasted_iota(jnp.int32, (hg, block_len), 1) < valid_bl_len
            )
            valid_bl_n = (
                jax.lax.broadcasted_iota(jnp.int32, (hg, block_len, N), 1)
                < valid_bl_len
            )

            adt_bl = jnp.where(valid_bl_2d, adt_ref[...].astype(jnp.float32), 0.0)
            w_bl = jnp.where(valid_bl_2d, w_ref[...].astype(jnp.float32), 0.0)
            gamma_bl = jnp.where(valid_bl_2d, gamma_ref[...].astype(jnp.float32), 0.0)

            v_raw = v_buf[cur]
            b_raw = b_buf[cur]
            c_raw = c_buf[cur]

            if use_bf16_cb:
                # Both B and C are natively bfloat16 in HBM, so 1-pass BF16->FP32
                # MXU accumulation is bit-exact to 6-pass FP32 Precision.HIGHEST.
                b_rot_bf16 = jnp.where(valid_bl_n, b_raw, jnp.zeros_like(b_raw))
                c_rot_bf16 = jnp.where(valid_bl_n, c_raw, jnp.zeros_like(c_raw))
                b_rot = b_rot_bf16.astype(jnp.float32)
                c_rot = c_rot_bf16.astype(jnp.float32)
            else:
                b_rot_bf16 = None
                c_rot_bf16 = None
                b_rot = jnp.where(valid_bl_n, b_raw.astype(jnp.float32), 0.0)
                c_rot = jnp.where(valid_bl_n, c_raw.astype(jnp.float32), 0.0)

            def _expand_mimo_weight(ref):
                w = ref[...]
                if R == 1:
                    return w[:, None, :]
                if mimo_tile_rows == block_len:
                    return w
                return jnp.tile(w, (1, block_len // mimo_tile_rows, 1))

            tok_idx = jnp.arange(block_len, dtype=jnp.int32) // R
            e_tok_t_bf16 = None
            e_tok_t_f32 = None
            if resolved_is_mimo:
                assert mx_ref is not None
                if R > 1:
                    tok_q = jnp.arange(chunk_size, dtype=jnp.int32)
                    e_mask = (tok_idx[:, None] == tok_q[None, :])[None, :, :]
                    if use_bf16_v_etok or use_bf16_z_etok:
                        e_tok_t_bf16 = jnp.broadcast_to(
                            e_mask.astype(jnp.bfloat16), (hg, block_len, chunk_size)
                        )
                    if (not use_bf16_v_etok) or (not use_bf16_z_etok):
                        e_tok_t_f32 = jnp.broadcast_to(
                            e_mask.astype(jnp.float32), (hg, block_len, chunk_size)
                        )
                    if use_bf16_v_etok:
                        assert e_tok_t_bf16 is not None
                        v_q_bf16 = jnp.where(valid_q_3d, v_raw, jnp.zeros_like(v_raw))
                        v_exp = jax.lax.dot_general(
                            e_tok_t_bf16,
                            v_q_bf16,
                            (((2,), (1,)), ((0,), (0,))),
                            precision=jax.lax.Precision.DEFAULT,
                            preferred_element_type=jnp.float32,
                        )
                    else:
                        assert e_tok_t_f32 is not None
                        v_q = jnp.where(valid_q_3d, v_raw.astype(jnp.float32), 0.0)
                        v_exp = jax.lax.dot_general(
                            e_tok_t_f32,
                            v_q,
                            (((2,), (1,)), ((0,), (0,))),
                            precision=jax.lax.Precision.HIGHEST,
                            preferred_element_type=jnp.float32,
                        )
                    # `v_q` is already zero-masked on invalid rows, so `v_exp`
                    # is exact 0.0 on invalid rows without a second mask tensor.
                    x = v_exp * _expand_mimo_weight(mx_ref)
                else:
                    v_q = jnp.where(valid_q_3d, v_raw.astype(jnp.float32), 0.0)
                    x = v_q * _expand_mimo_weight(mx_ref)
            else:
                x = jnp.where(valid_q_3d, v_raw.astype(jnp.float32), 0.0)

            tok_row = tok_idx[:, None]
            tok_col = tok_idx[None, :]
            tril_strict = tok_row > tok_col
            tril_incl = tok_row >= tok_col
            diag_mask = tok_row == tok_col

            da_cumsum = jnp.sum(
                jnp.where(tril_incl[None, :, :], adt_bl[:, None, :], 0.0), axis=-1
            )

            if use_bf16_cb:
                assert c_rot_bf16 is not None and b_rot_bf16 is not None
                cb = jax.lax.dot_general(
                    c_rot_bf16,
                    b_rot_bf16,
                    (((2,), (2,)), ((0,), (0,))),
                    precision=jax.lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
            else:
                cb = jax.lax.dot_general(
                    c_rot,
                    b_rot,
                    (((2,), (2,)), ((0,), (0,))),
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
            da_diff = da_cumsum[:, :, None] - da_cumsum[:, None, :]
            strict_decay = (
                jnp.exp(jnp.clip(da_diff, _DECAY_LOG_MIN, 0.0)) * w_bl[:, None, :]
            )
            decay_mat = jnp.where(
                tril_strict[None, :, :],
                strict_decay,
                jnp.where(diag_mask[None, :, :], gamma_bl[:, :, None], 0.0),
            )
            intra_k = cb * decay_mat
            y_intra = jax.lax.dot_general(
                intra_k,
                x,
                (((2,), (1,)), ((0,), (0,))),
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )

            da_end = da_cumsum[:, -1:]
            decay_to_end = (
                jnp.exp(jnp.clip(da_end - da_cumsum, _DECAY_LOG_MIN, 0.0)) * w_bl
            )
            b_dec = b_rot * decay_to_end[:, :, None]
            bx_dec = jax.lax.dot_general(
                x,
                b_dec,
                (((1,), (1,)), ((0,), (0,))),
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )

            s = s_ref[...]
            decay_from_start = jnp.exp(jnp.clip(da_cumsum, _DECAY_LOG_MIN, 0.0))
            c_dec = c_rot * decay_from_start[:, :, None]
            y_inter = jax.lax.dot_general(
                c_dec,
                s,
                (((2,), (2,)), ((0,), (0,))),
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )

            # Update recurrent state before MIMO gating to shrink VREG live ranges.
            chunk_total_decay = jnp.exp(jnp.clip(da_end[:, 0], _DECAY_LOG_MIN, 0.0))
            s_new = s * chunk_total_decay[:, None, None] + bx_dec
            s_ref[...] = s_new

            y_tot = y_intra + y_inter + d_ref[...][:, None, :] * x

            if resolved_is_mimo:
                assert z_buf is not None
                assert mo_ref is not None and mz_ref is not None
                z_raw = z_buf[cur]
                if R > 1:
                    if use_bf16_z_etok:
                        assert e_tok_t_bf16 is not None
                        z_q_bf16 = jnp.where(valid_q_3d, z_raw, jnp.zeros_like(z_raw))
                        z_exp = jax.lax.dot_general(
                            e_tok_t_bf16,
                            z_q_bf16,
                            (((2,), (1,)), ((0,), (0,))),
                            precision=jax.lax.Precision.DEFAULT,
                            preferred_element_type=jnp.float32,
                        )
                    else:
                        assert e_tok_t_f32 is not None
                        z_q = jnp.where(valid_q_3d, z_raw.astype(jnp.float32), 0.0)
                        z_exp = jax.lax.dot_general(
                            e_tok_t_f32,
                            z_q,
                            (((2,), (1,)), ((0,), (0,))),
                            precision=jax.lax.Precision.HIGHEST,
                            preferred_element_type=jnp.float32,
                        )
                    y_gated = (
                        y_tot
                        * jax.nn.silu(z_exp * _expand_mimo_weight(mz_ref))
                        * _expand_mimo_weight(mo_ref)
                    )
                    # FP32-equivalent native float32 VPU rank reduction
                    # (different reduction order from 6-pass MXU e_tok matmul).
                    y_out = jnp.sum(y_gated.reshape(hg, chunk_size, R, P), axis=2)
                else:
                    z_q = jnp.where(valid_q_3d, z_raw.astype(jnp.float32), 0.0)
                    y_out = (
                        y_tot
                        * jax.nn.silu(z_q * _expand_mimo_weight(mz_ref))
                        * _expand_mimo_weight(mo_ref)
                    )
                y_buf[cur] = y_out.astype(in_dtype)
            else:
                y_buf[cur] = y_tot.astype(in_dtype)

            _start_y_write(c_i, cur)

            @pl.when(do_save)
            def _save_final():
                if need_rec_cast:
                    assert s_out_buf is not None
                    s_out_buf[...] = s_new.astype(rec_dtype)
                    src_s = s_out_buf
                else:
                    src_s = s_ref
                c_s = pltpu.make_async_copy(
                    src_s,
                    rec_out_hbm_ref.at[safe_out_slot, pl.ds(h_off, hg)],
                    s_sem.at[0],
                )
                c_s.start()
                c_s.wait()

            if use_double_buffer:

                @pl.when(c_i == (n_act - 1))
                def _drain_tail():
                    @pl.when(c_i >= 1)
                    def _drain_prev():
                        _wait_y_write(c_i - 1, (c_i - 1) & 1)

                    _wait_y_write(c_i, cur)
            else:
                _wait_y_write(c_i, 0)

    grid_chunks = jnp.maximum(num_act_1d[0], jnp.int32(1))
    y_out, rec_out = cast(
        tuple[jax.Array, jax.Array],
        pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=7,
                in_specs=in_specs,
                out_specs=[hbm_spec, hbm_spec],
                scratch_shapes=scratch_shapes,
                grid=(num_hg, grid_chunks),
            ),
            out_shape=[
                jax.ShapeDtypeStruct((max_chunks, H, chunk_size, P), in_dtype),
                jax.ShapeDtypeStruct(recurrent_state.shape, rec_dtype),
            ],
            input_output_aliases={11: 1},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            interpret=interpret_param,
            name="ssd3_fused_ragged_prefill_pallas",
        )(*call_args),
    )
    return y_out, rec_out


def _ssd3_fused_ragged_prefill_reference(
    packed: PackedSSD3Prefill,
    D_param: jax.Array,
    mimo_x: jax.Array | None,
    mimo_o: jax.Array | None,
    mimo_z: jax.Array | None,
    init_h_per_seq: jax.Array,
    recurrent_state: jax.Array,
    *,
    chunk_size: int,
    mimo_rank: int,
    is_mimo: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX float32 reference matching ``ssd3_fused_ragged_prefill_pallas``.

    Shared parity oracle used by unit/TPU tests and the offline kernel tuner
    (not a runtime fallback).
    """
    H, _, P = packed.v_packed.shape
    N = packed.B_packed.shape[-1]
    R = mimo_rank
    block_len = chunk_size * R
    max_chunks = packed.chunk_tok_start.shape[0]
    has_any_mimo_arg = any(
        arg is not None for arg in (packed.z_packed, mimo_x, mimo_o, mimo_z)
    )
    resolved_is_mimo = (R > 1 or has_any_mimo_arg) if is_mimo is None else is_mimo
    in_dtype = packed.v_packed.dtype
    num_slots = recurrent_state.shape[0]
    max_init = init_h_per_seq.shape[0]

    tok_idx = jnp.arange(block_len, dtype=jnp.int32) // R
    tok_q = jnp.arange(chunk_size, dtype=jnp.int32)
    tok_row = tok_idx[:, None]
    tok_col = tok_idx[None, :]
    tril_strict = tok_row > tok_col
    tril_incl = tok_row >= tok_col
    diag_mask = tok_row == tok_col

    valid_lens = (
        jnp.full((max_chunks,), chunk_size, dtype=jnp.int32)
        if packed.chunk_valid_len is None
        else jnp.clip(packed.chunk_valid_len, 0, chunk_size).astype(jnp.int32)
    )
    init_h_f32 = init_h_per_seq.astype(jnp.float32)
    init_s = jnp.zeros((H, P, N), dtype=jnp.float32)

    def _scan_body(carry, c_i):
        s_prev, rec_cur = carry
        is_act = c_i < packed.num_active_chunks
        t0 = packed.chunk_tok_start[c_i]
        do_reset = packed.chunk_is_start[c_i] != 0
        raw_init_idx = packed.chunk_init_idx[c_i]
        init_in_bounds = (raw_init_idx >= 0) & (raw_init_idx < max_init)
        safe_init_idx = jnp.clip(raw_init_idx, 0, max_init - 1).astype(jnp.int32)
        do_init_read = do_reset & (packed.chunk_has_init[c_i] != 0) & init_in_bounds
        out_slot = packed.chunk_out_slot[c_i]
        valid_len = valid_lens[c_i]
        valid_q = tok_q < valid_len
        valid_bl = tok_idx < valid_len

        s = jnp.where(
            do_reset,
            jnp.where(do_init_read, init_h_f32[safe_init_idx], jnp.zeros_like(s_prev)),
            s_prev,
        )

        v_q = jnp.where(
            valid_q[None, :, None],
            jax.lax.dynamic_slice(
                packed.v_packed, (0, t0, 0), (H, chunk_size, P)
            ).astype(jnp.float32),
            0.0,
        )
        b_rot = jnp.where(
            valid_bl[None, :, None],
            jax.lax.dynamic_slice(
                packed.B_packed, (0, t0 * R, 0), (H, block_len, N)
            ).astype(jnp.float32),
            0.0,
        )
        c_rot = jnp.where(
            valid_bl[None, :, None],
            jax.lax.dynamic_slice(
                packed.C_packed, (0, t0 * R, 0), (H, block_len, N)
            ).astype(jnp.float32),
            0.0,
        )
        adt_bl = jnp.where(
            valid_bl[None, :], packed.adt_c[c_i].astype(jnp.float32), 0.0
        )
        w_bl = jnp.where(valid_bl[None, :], packed.w_c[c_i].astype(jnp.float32), 0.0)
        gamma_bl = jnp.where(
            valid_bl[None, :], packed.gamma_c[c_i].astype(jnp.float32), 0.0
        )

        if resolved_is_mimo:
            assert packed.z_packed is not None
            assert mimo_x is not None and mimo_o is not None and mimo_z is not None
            x = jnp.where(
                valid_bl[None, :, None],
                (
                    v_q[:, :, None, :] * mimo_x[:, None, :, :].astype(jnp.float32)
                ).reshape(H, block_len, P),
                0.0,
            )
        else:
            x = v_q

        da_cumsum = jnp.sum(
            jnp.where(tril_incl[None, :, :], adt_bl[:, None, :], 0.0), axis=-1
        )
        cb = jax.lax.dot_general(
            c_rot,
            b_rot,
            (((2,), (2,)), ((0,), (0,))),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        da_diff = da_cumsum[:, :, None] - da_cumsum[:, None, :]
        strict_decay = (
            jnp.exp(jnp.clip(da_diff, _DECAY_LOG_MIN, 0.0)) * w_bl[:, None, :]
        )
        decay_mat = jnp.where(
            tril_strict[None, :, :],
            strict_decay,
            jnp.where(diag_mask[None, :, :], gamma_bl[:, :, None], 0.0),
        )
        y_intra = jax.lax.dot_general(
            cb * decay_mat,
            x,
            (((2,), (1,)), ((0,), (0,))),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        da_end = da_cumsum[:, -1:]
        decay_to_end = jnp.exp(jnp.clip(da_end - da_cumsum, _DECAY_LOG_MIN, 0.0)) * w_bl
        b_dec = b_rot * decay_to_end[:, :, None]
        bx_dec = jax.lax.dot_general(
            x,
            b_dec,
            (((1,), (1,)), ((0,), (0,))),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        decay_from_start = jnp.exp(jnp.clip(da_cumsum, _DECAY_LOG_MIN, 0.0))
        c_dec = c_rot * decay_from_start[:, :, None]
        y_inter = jax.lax.dot_general(
            c_dec,
            s,
            (((2,), (2,)), ((0,), (0,))),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        y_tot = y_intra + y_inter + D_param.astype(jnp.float32)[:, None, None] * x

        if resolved_is_mimo:
            assert packed.z_packed is not None
            assert mimo_o is not None and mimo_z is not None
            z_q = jnp.where(
                valid_q[None, :, None],
                jax.lax.dynamic_slice(
                    packed.z_packed, (0, t0, 0), (H, chunk_size, P)
                ).astype(jnp.float32),
                0.0,
            )
            y_4d = y_tot.reshape(H, chunk_size, R, P)
            gated = jnp.where(
                valid_q[None, :, None, None],
                y_4d
                * jax.nn.silu(
                    z_q[:, :, None, :] * mimo_z[:, None, :, :].astype(jnp.float32)
                )
                * mimo_o[:, None, :, :].astype(jnp.float32),
                0.0,
            )
            y_out = jnp.sum(gated, axis=2).astype(in_dtype)
        else:
            y_out = y_tot.astype(in_dtype)

        chunk_total_decay = jnp.exp(jnp.clip(da_end[:, 0], _DECAY_LOG_MIN, 0.0))
        s_new = s * chunk_total_decay[:, None, None] + bx_dec
        s_next = jnp.where(is_act, s_new, s_prev)
        write_slot = jnp.where(
            is_act & (out_slot >= 0) & (out_slot < num_slots),
            jnp.clip(out_slot, 0, num_slots - 1).astype(jnp.int32),
            jnp.int32(num_slots),
        )
        rec_next = rec_cur.at[write_slot].set(
            s_new.astype(recurrent_state.dtype), mode="drop"
        )
        y_out = jnp.where(is_act, y_out, jnp.zeros_like(y_out))
        return (s_next, rec_next), y_out

    (_, rec_out), y_chunks = jax.lax.scan(
        _scan_body,
        (init_s, recurrent_state),
        jnp.arange(max_chunks, dtype=jnp.int32),
    )
    return y_chunks, rec_out
