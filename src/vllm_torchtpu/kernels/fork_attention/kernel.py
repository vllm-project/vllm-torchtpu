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
"""TPU Mosaic Pallas kernel for block-sparse fork attention."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fork_attention.plan import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_Q,
    NEG_INF,
    build_block_sparse_plan_jax,
    validate_block_sizes,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.math_utils import align_to

logger = init_logger(__name__)

# Reserve 15% of VMEM/SMEM for Mosaic compiler spill/lowering headroom.
_VMEM_BUDGET_FRACTION = 0.85
_SMEM_BUDGET_FRACTION = 0.85
_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float32)

# Tile candidates ordered by measured TPU throughput (fastest first).
FORK_ATTENTION_TILE_CANDIDATES: tuple[tuple[int, int], ...] = (
    (512, 512),
    (256, 512),
    (256, 256),
    (128, 512),
    (128, 256),
    (128, 128),
)


def _repeat_cols(x: jax.Array, reps: int) -> jax.Array:
    """Tile a ``(rows, 128)`` VMEM vector ``reps`` times along axis 1."""
    return x if reps == 1 else jnp.concatenate([x] * reps, axis=1)


def _estimate_vmem_bytes(
    groups: int, block_q: int, block_k: int, dp: int, elem_bytes: int
) -> int:
    """Estimate peak VMEM bytes for double-buffered tiles, scratch, and step temps."""
    # Double-buffered Q/O (2x each) + double-buffered K/V (2x each)
    # + 4 double-buffered range tiles (block_q, 128) int32 + FP32 accumulators
    # + per-step partial-block temporaries: scores/p (2 fp32) + lo1..hi2/kb (5 int32).
    qo_bytes = 2 * 2 * groups * block_q * dp * elem_bytes
    kv_bytes = 2 * 2 * block_k * dp * elem_bytes
    range_bytes = 2 * 4 * block_q * 128 * 4
    scratch_bytes = groups * block_q * (2 * 128 + dp) * 4
    step_temp_bytes = 7 * block_q * block_k * 4
    return qo_bytes + kv_bytes + range_bytes + scratch_bytes + step_temp_bytes


def _estimate_smem_bytes(nq: int, nk: int) -> int:
    """Exact byte size of the two 1D int32 scalar-prefetch plan tables."""
    # Flattened 1D (nq * nk,) int32 arrays avoid Mosaic 2D lane-padding overhead.
    return 2 * nq * nk * 4


def _resolve_tpu_memory_caps() -> tuple[int, int] | None:
    """Return ``(vmem_capacity_bytes, smem_capacity_bytes)`` or ``None`` on non-TPU."""
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    vmem_cap = int(info.vmem_capacity_bytes or 0)
    smem_cap = int(info.smem_capacity_bytes or 0)
    if vmem_cap <= 0:
        raise ValueError(f"TPU info returned invalid vmem_capacity_bytes={vmem_cap}")
    if smem_cap <= 0:
        raise ValueError(f"TPU info returned invalid smem_capacity_bytes={smem_cap}")
    return vmem_cap, smem_cap


def select_fork_attention_block_sizes(
    *,
    groups: int,
    head_dim: int,
    elem_bytes: int,
    seq_len: int | None = None,
    vmem_cap_bytes: int | None = None,
    smem_cap_bytes: int | None = None,
) -> tuple[int, int]:
    """Choose the fastest ``(block_q, block_k)`` candidate fitting VMEM and SMEM."""
    if groups <= 0:
        raise ValueError(f"groups must be > 0, got {groups}")
    if head_dim <= 0:
        raise ValueError(f"head_dim must be > 0, got {head_dim}")
    if elem_bytes <= 0:
        raise ValueError(f"elem_bytes must be > 0, got {elem_bytes}")
    if seq_len is not None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        if seq_len % 128 != 0:
            raise ValueError(
                f"seq_len ({seq_len}) must be a multiple of 128 to align with "
                f"fork_attention tile candidates {FORK_ATTENTION_TILE_CANDIDATES}."
            )
    dp = align_to(head_dim, 128)
    need_vmem = vmem_cap_bytes is None
    need_smem = seq_len is not None and smem_cap_bytes is None
    if need_vmem or need_smem:
        caps = _resolve_tpu_memory_caps()
        if caps is not None:
            if need_vmem:
                vmem_cap_bytes = caps[0]
            if need_smem:
                smem_cap_bytes = caps[1]

    vmem_limit = (
        int(vmem_cap_bytes * _VMEM_BUDGET_FRACTION)
        if vmem_cap_bytes is not None
        else None
    )
    smem_limit = (
        int(smem_cap_bytes * _SMEM_BUDGET_FRACTION)
        if smem_cap_bytes is not None
        else None
    )
    for idx, (bq, bk) in enumerate(FORK_ATTENTION_TILE_CANDIDATES):
        if seq_len is not None and seq_len % math.lcm(bq, bk) != 0:
            continue
        if (
            vmem_limit is not None
            and _estimate_vmem_bytes(groups, bq, bk, dp, elem_bytes) > vmem_limit
        ):
            continue
        if seq_len is not None and smem_limit is not None:
            nq = seq_len // bq
            nk = seq_len // bk
            if _estimate_smem_bytes(nq, nk) > smem_limit:
                continue
        if idx > 0:
            logger.warning_once(
                "select_fork_attention_block_sizes falling back from %s to %s "
                "(groups=%d, dp=%d, elem_bytes=%d, seq_len=%s, "
                "vmem_cap_bytes=%s, smem_cap_bytes=%s).",
                FORK_ATTENTION_TILE_CANDIDATES[0],
                (bq, bk),
                groups,
                dp,
                elem_bytes,
                seq_len,
                vmem_cap_bytes,
                smem_cap_bytes,
            )
        return bq, bk

    vmem_desc = (
        f"{vmem_cap_bytes / (1 << 20):.1f} MiB"
        if vmem_cap_bytes is not None
        else "unbounded"
    )
    smem_desc = (
        f"{smem_cap_bytes / (1 << 10):.1f} KiB"
        if smem_cap_bytes is not None
        else "unbounded"
    )
    raise ValueError(
        "No fork_attention tile candidate in "
        f"{FORK_ATTENTION_TILE_CANDIDATES} fits VMEM/SMEM budgets "
        f"(vmem_cap={vmem_desc}, smem_cap={smem_desc}) for "
        f"groups={groups}, dp={dp}, elem_bytes={elem_bytes}, seq_len={seq_len}."
    )


def validate_fork_attention_budget(
    *,
    seq_len: int,
    hq: int,
    hkv: int,
    head_dim: int,
    elem_bytes: int = 2,
    block_q: int = DEFAULT_BLOCK_Q,
    block_k: int = DEFAULT_BLOCK_K,
    vmem_cap_bytes: int | None = None,
    smem_cap_bytes: int | None = None,
) -> int | None:
    """Validate VMEM and 1D SMEM budgets; return VMEM capacity bytes or ``None``."""
    validate_block_sizes(block_q, block_k)
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError(
            f"hq ({hq}) must be > 0 and divisible by hkv ({hkv}) with hkv > 0"
        )
    if head_dim <= 0:
        raise ValueError(f"head_dim must be > 0, got {head_dim}")
    if elem_bytes <= 0:
        raise ValueError(f"elem_bytes must be > 0, got {elem_bytes}")
    align_t = math.lcm(block_q, block_k)
    if seq_len <= 0 or seq_len % align_t != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be > 0 and a multiple of "
            f"lcm(block_q, block_k) = {align_t} "
            f"(block_q={block_q}, block_k={block_k})."
        )
    if vmem_cap_bytes is None or smem_cap_bytes is None:
        caps = _resolve_tpu_memory_caps()
        if caps is not None:
            if vmem_cap_bytes is None:
                vmem_cap_bytes = caps[0]
            if smem_cap_bytes is None:
                smem_cap_bytes = caps[1]
    if vmem_cap_bytes is None and smem_cap_bytes is None:
        return None
    groups = hq // hkv
    dp = align_to(head_dim, 128)
    if vmem_cap_bytes is not None:
        vmem_needed = _estimate_vmem_bytes(groups, block_q, block_k, dp, elem_bytes)
        vmem_limit = int(vmem_cap_bytes * _VMEM_BUDGET_FRACTION)
        if vmem_needed > vmem_limit:
            raise ValueError(
                "pallas_fork_attention_jax VMEM estimate "
                f"({vmem_needed / (1 << 20):.1f} MiB) exceeds "
                f"{int(_VMEM_BUDGET_FRACTION * 100)}% of TPU VMEM "
                f"({vmem_cap_bytes / (1 << 20):.1f} MiB) for "
                f"groups={groups}, block_q={block_q}, block_k={block_k}, dp={dp}."
            )
    if smem_cap_bytes is not None:
        nq = seq_len // block_q
        nk = seq_len // block_k
        smem_needed = _estimate_smem_bytes(nq, nk)
        smem_limit = int(smem_cap_bytes * _SMEM_BUDGET_FRACTION)
        if smem_needed > smem_limit:
            raise ValueError(
                "pallas_fork_attention_jax SMEM plan tables "
                f"({smem_needed / (1 << 10):.1f} KiB) exceed "
                f"{int(_SMEM_BUDGET_FRACTION * 100)}% of TPU SMEM "
                f"({smem_cap_bytes / (1 << 10):.1f} KiB) for "
                f"seq_len={seq_len}, block_q={block_q}, block_k={block_k}."
            )
    return vmem_cap_bytes


def pallas_fork_attention_jax(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    ranges: jax.Array,
    *,
    scaling: float,
    block_q: int = DEFAULT_BLOCK_Q,
    block_k: int = DEFAULT_BLOCK_K,
    mask_invalid_v: bool = False,
) -> jax.Array:
    """Block-sparse dual-span fork attention on TPU Mosaic Pallas.

    Shapes & dtypes:
      - ``q``: ``[T, Hq, D]``, ``k``/``v``: ``[T, Hkv, D]`` (``bfloat16`` or
        ``float32``), ``Hq % Hkv == 0``, ``T % lcm(block_q, block_k) == 0``.
      - ``ranges``: ``[4, T]`` integer ``(lo1, hi1, lo2, hi2)``.
      - Returns ``[T, Hq, D]`` in ``q.dtype``; ``mask_invalid_v=True`` zeros
        unreferenced ``v`` rows in partial tiles to prevent ``0 * NaN``.
    """
    validate_block_sizes(block_q, block_k)
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [T, Hq, D], got shape {q.shape}")
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"k and v must be 3D [T, Hkv, D], got k={k.shape}, v={v.shape}"
        )
    seq_len, hq, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[1])
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if hq <= 0 or hkv <= 0 or hq % hkv != 0:
        raise ValueError(
            f"hq ({hq}) must be > 0 and divisible by hkv ({hkv}) with hkv > 0"
        )
    if head_dim <= 0:
        raise ValueError(f"head_dim must be > 0, got {head_dim}")
    if k.shape != v.shape or k.shape != (seq_len, hkv, head_dim):
        raise ValueError(
            f"k and v must have shape {(seq_len, hkv, head_dim)}, "
            f"got k={k.shape}, v={v.shape}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            f"q, k, v must share dtype, got {q.dtype}, {k.dtype}, {v.dtype}"
        )
    if q.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"q/k/v dtype must be one of {_SUPPORTED_DTYPES}, got {q.dtype}"
        )
    if ranges.shape != (4, seq_len):
        raise ValueError(f"ranges must have shape {(4, seq_len)}, got {ranges.shape}")
    if not jnp.issubdtype(ranges.dtype, jnp.integer):
        raise ValueError(f"ranges must have an integer dtype, got {ranges.dtype}")

    align_t = math.lcm(block_q, block_k)
    if seq_len % align_t != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be a multiple of "
            f"lcm(block_q, block_k) = {align_t} "
            f"(block_q={block_q}, block_k={block_k}); pad tokens to the "
            "bucket length before calling pallas_fork_attention_jax."
        )

    vmem_cap_bytes = validate_fork_attention_budget(
        seq_len=seq_len,
        hq=hq,
        hkv=hkv,
        head_dim=head_dim,
        elem_bytes=jnp.dtype(q.dtype).itemsize,
        block_q=block_q,
        block_k=block_k,
    )

    groups = hq // hkv
    dp = align_to(head_dim, 128)
    pad_d = dp - head_dim
    nq = seq_len // block_q
    nk = seq_len // block_k
    bk_reps = block_k // 128
    dp_reps = dp // 128

    ranges_i32 = ranges.astype(jnp.int32)
    blk_mask_2d, k_idx_2d = build_block_sparse_plan_jax(
        ranges_i32, seq_len=seq_len, block_q=block_q, block_k=block_k
    )
    # Flatten to 1D (nq * nk,) so Mosaic scalar prefetch allocates exact
    # nq * nk * 4 bytes in SMEM with no 2D minor-dimension lane padding.
    blk_mask_1d = blk_mask_2d.reshape(nq * nk)
    k_idx_1d = k_idx_2d.reshape(nq * nk)

    q_p = jnp.pad(q, ((0, 0), (0, 0), (0, pad_d))) if pad_d else q
    k_p = jnp.pad(k, ((0, 0), (0, 0), (0, pad_d))) if pad_d else k
    v_p = jnp.pad(v, ((0, 0), (0, 0), (0, pad_d))) if pad_d else v

    # Layout: q_g [Hkv, groups, T, Dp], k_h/v_h [Hkv, T, Dp]
    q_g = jnp.transpose(q_p.reshape(seq_len, hkv, groups, dp), (1, 2, 0, 3))
    k_h = jnp.transpose(k_p, (1, 0, 2))
    v_h = jnp.transpose(v_p, (1, 0, 2))

    # Broadcast 1D ranges to (T, 128) for TPU lane-aligned BlockSpec DMA; on
    # grid=(nq, hkv, nk), _r_map indexes only the outer qb dimension.
    lo1_2d = jnp.broadcast_to(ranges_i32[0][:, None], (seq_len, 128))
    hi1_2d = jnp.broadcast_to(ranges_i32[1][:, None], (seq_len, 128))
    lo2_2d = jnp.broadcast_to(ranges_i32[2][:, None], (seq_len, 128))
    hi2_2d = jnp.broadcast_to(ranges_i32[3][:, None], (seq_len, 128))

    def _kernel(
        blk_mask_ref,
        k_idx_ref,
        q_ref,
        k_ref,
        v_ref,
        lo1_ref,
        hi1_ref,
        lo2_ref,
        hi2_ref,
        o_ref,
        m_scratch,
        l_scratch,
        o_scratch,
    ):
        del k_idx_ref
        q_blk = pl.program_id(0)
        k_step = pl.program_id(2)

        @pl.when(k_step == 0)
        def _init():
            m_scratch[...] = jnp.full(
                (groups, block_q, 128), NEG_INF, dtype=jnp.float32
            )
            l_scratch[...] = jnp.zeros((groups, block_q, 128), dtype=jnp.float32)
            o_scratch[...] = jnp.zeros((groups, block_q, dp), dtype=jnp.float32)

        m_type = blk_mask_ref[q_blk * nk + k_step]

        def _update_group(g_idx, k_tile, v_tile, vis_mask):
            scores = (
                lax.dot_general(
                    q_ref[g_idx],
                    k_tile,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * scaling
            )
            if vis_mask is not None:
                scores = jnp.where(vis_mask, scores, NEG_INF)

            m_prev = m_scratch[g_idx]
            l_prev = l_scratch[g_idx]
            o_prev = o_scratch[g_idx]

            blk_max = jnp.broadcast_to(
                jnp.max(scores, axis=1, keepdims=True), (block_q, 128)
            )
            m_new = jnp.maximum(m_prev, blk_max)
            valid_m = m_new > (NEG_INF * 0.5)
            alpha = jnp.where(valid_m, jnp.exp(m_prev - m_new), 0.0)
            m_new_k = _repeat_cols(m_new, bk_reps)
            p = jnp.where(scores > (NEG_INF * 0.5), jnp.exp(scores - m_new_k), 0.0)
            l_new = l_prev * alpha + jnp.broadcast_to(
                jnp.sum(p, axis=1, keepdims=True), (block_q, 128)
            )

            alpha_d = _repeat_cols(alpha, dp_reps)
            pv = lax.dot_general(
                p.astype(v_tile.dtype),
                v_tile,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            o_scratch[g_idx] = o_prev * alpha_d + pv
            m_scratch[g_idx] = m_new
            l_scratch[g_idx] = l_new

        @pl.when(m_type == 2)
        def _full_block():
            k_tile = k_ref[...]
            v_tile = v_ref[...]
            for g_idx in range(groups):
                _update_group(g_idx, k_tile, v_tile, None)

        @pl.when(m_type == 1)
        def _partial_block():
            k_tile = k_ref[...]
            v_tile = v_ref[...]
            lo1_k = _repeat_cols(lo1_ref[...], bk_reps)
            hi1_k = _repeat_cols(hi1_ref[...], bk_reps)
            lo2_k = _repeat_cols(lo2_ref[...], bk_reps)
            hi2_k = _repeat_cols(hi2_ref[...], bk_reps)
            kb = k_step * block_k + lax.broadcasted_iota(
                jnp.int32, (block_q, block_k), 1
            )
            vis = ((kb >= lo1_k) & (kb < hi1_k)) | ((kb >= lo2_k) & (kb < hi2_k))
            if mask_invalid_v:
                # Zero unreferenced V rows so 0 * NaN in masked/padded slots
                # never leaks. Transpose to (block_k, block_q) before reducing
                # along axis=1 so Mosaic stays on sublane-aligned (block_k, 128)
                # vectors (no 1D->2D i1 reshape).
                v_valid_128 = (
                    jnp.broadcast_to(
                        jnp.max(
                            jnp.transpose(vis.astype(jnp.float32)),
                            axis=1,
                            keepdims=True,
                        ),
                        (block_k, 128),
                    )
                    > 0.0
                )
                v_valid_d = _repeat_cols(v_valid_128, dp_reps)
                v_tile = jnp.where(v_valid_d, v_tile, jnp.zeros_like(v_tile))
            for g_idx in range(groups):
                _update_group(g_idx, k_tile, v_tile, vis)

        @pl.when(k_step == nk - 1)
        def _finalize():
            for g_idx in range(groups):
                l_fin = l_scratch[g_idx]
                l_safe = jnp.where(l_fin > 0.0, l_fin, 1.0)
                l_d = _repeat_cols(l_safe, dp_reps)
                o_ref[g_idx] = (o_scratch[g_idx] / l_d).astype(o_ref.dtype)

    def _q_map(qb, hkv_i, kb, bm, ki):
        del kb, bm, ki
        return (hkv_i, 0, qb, 0)

    def _kv_map(qb, hkv_i, kb, bm, ki):
        del bm
        return (hkv_i, ki[qb * nk + kb], 0)

    def _r_map(qb, hkv_i, kb, bm, ki):
        del hkv_i, kb, bm, ki
        return (qb, 0)

    out_g = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nq, hkv, nk),
            in_specs=[
                pl.BlockSpec((None, groups, block_q, dp), _q_map),
                pl.BlockSpec((None, block_k, dp), _kv_map),
                pl.BlockSpec((None, block_k, dp), _kv_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
            ],
            out_specs=pl.BlockSpec((None, groups, block_q, dp), _q_map),
            scratch_shapes=[
                pltpu.VMEM((groups, block_q, 128), jnp.float32),
                pltpu.VMEM((groups, block_q, 128), jnp.float32),
                pltpu.VMEM((groups, block_q, dp), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vmem_cap_bytes,
        ),
        out_shape=jax.ShapeDtypeStruct((hkv, groups, seq_len, dp), q.dtype),
        name=(
            f"vllm_pallas_fork_attn_{hq}_{hkv}_{dp}_{block_q}x{block_k}"
            f"_mv{int(mask_invalid_v)}"
        ),
    )(blk_mask_1d, k_idx_1d, q_g, k_h, v_h, lo1_2d, hi1_2d, lo2_2d, hi2_2d)

    out_t = jnp.transpose(out_g, (2, 0, 1, 3)).reshape(seq_len, hq, dp)
    return out_t[:, :, :head_dim] if pad_d else out_t
