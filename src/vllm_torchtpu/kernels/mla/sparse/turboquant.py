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
"""TurboQuant VREG unpacking and split-plane FP8 attention for sparse MLA."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.layers.core import turboquant as tq

# 256 B per 4-bit latent token = 64 uint32 words (2 tokens per 128-word SC row).
TQ_NOPE_WORDS = tq.MLA_TQ_NOPE_BYTES // kv_cache_utils.WORD_BYTES
# Unroll factor for the TurboQuant per-token attention loop.
TQ_UNROLL = 2
# `run_tq_batch_pipelined` defaults (read at trace time):
# - PACE: token b's q waits (a no-op select) on token b - 1's output, as the
#   FP8 body's runahead limiter does.
# - FUSE_PV: one PV matmul over both nibble planes ([sz, 512]) instead of two
#   (each output column is the same contraction: bitwise the same).
# - FUSE_QK: one QK matmul over both nibble planes (K = 512) instead of two
#   K = 256 matmuls and an f32 add (same math, different rounding order).
# - MXU_NORM: extracts the 16-bit bf16 norm at RoPE bytes 64..65 directly into
#   `f32[1, sz]` via a one-hot MXU pass instead of two XLU cross-lane sums +
#   transpose.
TQ_PIPELINE_PACE = False
TQ_PIPELINE_FUSE_PV = True
TQ_PIPELINE_FUSE_QK = False
TQ_PIPELINE_MXU_NORM = True
TQ_PIPELINE_PAIR_SOFTMAX = True
TQ_PAIR_SOFTMAX_MAX_SZ = 512
TQ_PAIR_PIPE = False
TQ_MXU_NORM_ROWS = 16
TQ_HOIST_MXU_NORM_SELECTOR = False
TQ_IOTA_1ROW = True
TQ_PV_REUNPACK_MIN_SZ = 0
TQ_REUNPACK_DEP = False


def unpack_tq_nope(
    bkv_nope_ref: Any,
    bkv_sz: int,
    *,
    slice_sz: int | None = None,
    start_row: int = 0,
    dep_row128: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Unpacks 4-bit NoPE codes in VMEM into `(lo, hi)` `fp8[sz, 256]` planes."""
    sz = bkv_sz if slice_sz is None else slice_sz
    half = tq.MLA_TQ_NOPE_BYTES
    raw = (
        bkv_nope_ref[...]
        if start_row == 0 and sz == bkv_sz
        else bkv_nope_ref.at[pl.ds(start_row // 2, sz // 2), :][...]
    )
    if dep_row128 is not None and raw.shape[-1] == dep_row128.shape[-1]:
        raw = jnp.where(dep_row128 == -jnp.inf, jnp.uint32(0), raw)
    fp8_lo, fp8_hi = tq.unpack_mla_fp8_nibbles_u32(raw)
    return (
        pltpu.bitcast(fp8_lo, jnp.float8_e4m3fn).reshape(sz, half),
        pltpu.bitcast(fp8_hi, jnp.float8_e4m3fn).reshape(sz, half),
    )


def unpack_tq_rope_and_norm(
    bkv_rope_ref: Any,
    bkv_sz: int,
    *,
    slice_sz: int | None = None,
    start_row: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Extracts `fp8[sz, 128]` RoPE and `f32[sz, 1]` norm from a RoPE tile."""
    sz = bkv_sz if slice_sz is None else slice_sz
    raw = (
        bkv_rope_ref[...]
        if start_row == 0 and sz == bkv_sz
        else bkv_rope_ref.at[pl.ds(start_row // 4, sz // 4), :][...]
    )
    rope_i32 = pltpu.bitcast(raw, jnp.int32)
    off = tq.MLA_TQ_NORM_BYTE_OFFSET
    lane_i32 = lax.broadcasted_iota(jnp.int32, rope_i32.shape, 1)
    lo_i32 = jnp.sum(jnp.where(lane_i32 == off, rope_i32, 0), axis=1, keepdims=True)
    hi_i32 = jnp.sum(jnp.where(lane_i32 == off + 1, rope_i32, 0), axis=1, keepdims=True)
    lo_u8 = pltpu.bitcast(jnp.broadcast_to(lo_i32, rope_i32.shape), jnp.uint8).reshape(
        sz, 128
    )
    hi_u8 = pltpu.bitcast(jnp.broadcast_to(hi_i32, rope_i32.shape), jnp.uint8).reshape(
        sz, 128
    )
    norm_col = tq._bf16_u16_to_f32_vreg(
        lo_u8.astype(jnp.uint32), hi_u8.astype(jnp.uint32)
    )[:, :1]
    rope_pe_i32 = jnp.where(lane_i32 < off, rope_i32, 0)
    rope = pltpu.bitcast(rope_pe_i32, jnp.float8_e4m3fn).reshape(sz, 128)
    return rope, norm_col


def unpack_tq_bkv(
    bkv_nope_ref: Any,
    bkv_rope_ref: Any,
    get_kv_len: Callable[[], jax.Array],
    *,
    bkv_sz: int,
    rope_scale: float,
    head_dim: int,
    slice_sz: int | None = None,
) -> jax.Array:
    """Materializes a concatenated `bf16[sz, head_dim]` KV tile (overflow fixup)."""
    k_lo, k_hi = unpack_tq_nope(bkv_nope_ref, bkv_sz, slice_sz=slice_sz)
    rope, norm_col = unpack_tq_rope_and_norm(bkv_rope_ref, bkv_sz, slice_sz=slice_sz)
    kv_len = get_kv_len()
    k_row = lax.broadcasted_iota(jnp.int32, norm_col.shape, 0)
    norm_col = jnp.where(k_row < kv_len, norm_col, 0.0)
    nope = (
        jnp.concatenate([k_lo, k_hi], axis=-1).astype(jnp.float32) * norm_col
    ).astype(jnp.bfloat16)
    rope_bf16 = (
        (rope.astype(jnp.float32) * rope_scale).astype(jnp.bfloat16)
        if rope_scale != 1.0
        else rope.astype(jnp.bfloat16)
    )
    bkv = jnp.concatenate([nope, rope_bf16], axis=-1)
    if bkv.shape[-1] < head_dim:
        bkv = jnp.pad(bkv, ((0, 0), (0, head_dim - bkv.shape[-1])))
    k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
    return jnp.where(k_span < kv_len, bkv, 0)


def _make_mxu_norm_selector(mxu_rows: int | None = None) -> jax.Array:
    """Builds the one-hot `s8[mxu_rows, 128]` selector for RoPE norm bytes 64..65."""
    if mxu_rows is None:
        mxu_rows = TQ_MXU_NORM_ROWS
    off = tq.MLA_TQ_NORM_BYTE_OFFSET
    e_lane = lax.broadcasted_iota(jnp.int32, (mxu_rows, 128), 1)
    e_row = lax.broadcasted_iota(jnp.int32, (mxu_rows, 128), 0)
    return jnp.where(
        ((e_row == 0) & (e_lane == off)) | ((e_row == 8) & (e_lane == off + 1)),
        jnp.int8(1),
        jnp.int8(0),
    )


def _unpack_tq_rope_and_norm_row_mxu(
    bkv_rope_ref: Any,
    bkv_sz: int,
    *,
    slice_sz: int | None = None,
    start_row: int = 0,
    e_s8: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Extracts `fp8[sz, 128]` RoPE and `f32[1, sz]` norm via MXU without XLU reductions."""
    sz = bkv_sz if slice_sz is None else slice_sz
    raw = (
        bkv_rope_ref[...]
        if start_row == 0 and sz == bkv_sz
        else bkv_rope_ref.at[pl.ds(start_row // 4, sz // 4), :][...]
    )
    rope_i32 = pltpu.bitcast(raw, jnp.int32)
    off = tq.MLA_TQ_NORM_BYTE_OFFSET
    lane_i32 = lax.broadcasted_iota(jnp.int32, rope_i32.shape, 1)
    rope = pltpu.bitcast(
        jnp.where(lane_i32 < off, rope_i32, 0), jnp.float8_e4m3fn
    ).reshape(sz, 128)
    # Bit-exact int8 MXU extraction avoids 3 chained VPU casts (u8->i32->f32->bf16)
    # over all [sz, 128] bytes. Rows 0 and 8 are both 8-sublane aligned for Mosaic.
    b_s8 = lax.bitcast_convert_type(
        pltpu.bitcast(raw, jnp.uint8).reshape(sz, 128), jnp.int8
    )
    if e_s8 is None:
        e_s8 = _make_mxu_norm_selector()
    lohi = jnp.einsum("nd,md->nm", e_s8, b_s8, preferred_element_type=jnp.int32)
    s_lo = lohi[0:1]
    s_hi = lohi[8:9]
    u32_bits = (s_hi.astype(jnp.uint32) << jnp.uint32(24)) | (
        (s_lo.astype(jnp.uint32) & jnp.uint32(0xFF)) << jnp.uint32(16)
    )
    norm_row = lax.bitcast_convert_type(u32_bits, jnp.float32)
    return rope, norm_row


def tq_load_kv(
    bkv_nope_ref: Any,
    bkv_rope_ref: Any,
    *,
    bkv_sz: int,
    slice_sz: int | None = None,
    start_row: int = 0,
    mxu_norm: bool = False,
    e_s8: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """One token's gathered tile as `(rope, norm_row, k_lo, k_hi)`.

    `rope` is `fp8[sz, 128]` (norm lanes zeroed), `norm_row` is `f32[1, sz]`,
    and `k_lo`/`k_hi` are `fp8[sz, 256]`.
    """
    if mxu_norm:
        rope, norm_row = _unpack_tq_rope_and_norm_row_mxu(
            bkv_rope_ref, bkv_sz, slice_sz=slice_sz, start_row=start_row, e_s8=e_s8
        )
    else:
        rope, norm_col = unpack_tq_rope_and_norm(
            bkv_rope_ref, bkv_sz, slice_sz=slice_sz, start_row=start_row
        )
        norm_row = jnp.swapaxes(norm_col, 0, 1)
    k_lo, k_hi = unpack_tq_nope(
        bkv_nope_ref, bkv_sz, slice_sz=slice_sz, start_row=start_row
    )
    return rope, norm_row, k_lo, k_hi


def _tq_qk_scores(
    q_nope: jax.Array,
    q_pe_128: jax.Array,
    kv: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    kv_len: jax.Array,
    *,
    rope_scale: float,
    sm_scale: float,
    fuse_qk: bool = False,
    k_512: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Computes scaled pre-mask attention scores `[heads, sz]` and masked `norm_row`."""
    rope, norm_row, k_lo, k_hi = kv
    half = k_lo.shape[1]

    def mm(a, b):
        return jnp.einsum("nd,md->nm", a, b, preferred_element_type=jnp.float32)

    s_rope = mm(q_pe_128, rope)
    if rope_scale != 1.0:
        s_rope = s_rope * rope_scale
    if fuse_qk:
        k_full = (
            k_512 if k_512 is not None else jnp.concatenate([k_lo, k_hi], axis=-1)
        )
        s_nope = mm(q_nope[:, : 2 * half], k_full)
    else:
        s_nope = mm(q_nope[:, :half], k_lo) + mm(q_nope[:, half : 2 * half], k_hi)

    kv_span = lax.broadcasted_iota(
        jnp.int32, norm_row.shape if TQ_IOTA_1ROW else s_nope.shape, 1
    )
    norm_row = jnp.where(kv_span[:1, :] < kv_len, norm_row, 0.0)
    s = (s_nope * norm_row + s_rope) * sm_scale
    return s, norm_row


def tq_scores_softmax(
    q_nope: jax.Array,
    q_pe_128: jax.Array,
    kv: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    kv_len: jax.Array,
    *,
    rope_scale: float,
    sm_scale: float,
    fuse_qk: bool = False,
    k_512: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """QK (three partial FP8 matmuls, or two with `fuse_qk`) and the softmax
    of one token.

    Returns `(pb, l_sum, m)`: the norm-weighted probabilities in bf16 (the PV
    operand), their f32 row sum and the row max.
    """
    s, norm_row = _tq_qk_scores(
        q_nope,
        q_pe_128,
        kv,
        kv_len,
        rope_scale=rope_scale,
        sm_scale=sm_scale,
        fuse_qk=fuse_qk,
        k_512=k_512,
    )
    kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
    s = jnp.where(kv_span < kv_len, s, jnp.finfo(jnp.float32).min)
    m = jnp.max(s, axis=1, keepdims=True)
    p = jnp.exp(s - m)
    l_sum = jnp.sum(p, axis=1, keepdims=True)
    pb = (p * norm_row).astype(jnp.bfloat16)
    return pb, l_sum, m


def _tq_softmax_pair(
    s0: jax.Array,
    s1: jax.Array,
    norm0: jax.Array,
    norm1: jax.Array,
    kv_len0: jax.Array,
    kv_len1: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
]:
    """Stacked `[2 * heads, sz]` softmax over two tokens (bitwise identical per row)."""
    h = s0.shape[0]
    s = jnp.concatenate([s0, s1], axis=0)
    pair_row = lax.broadcasted_iota(jnp.int32, s.shape, 0)
    pair_lim = jnp.where(pair_row < h, kv_len0, kv_len1)
    pair_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
    s = jnp.where(pair_span < pair_lim, s, jnp.finfo(jnp.float32).min)
    m = jnp.max(s, axis=1, keepdims=True)
    p = jnp.exp(s - m)
    l_sum = jnp.sum(p, axis=1, keepdims=True)
    pb0 = (p[:h] * norm0).astype(jnp.bfloat16)
    pb1 = (p[h:] * norm1).astype(jnp.bfloat16)
    return (
        (pb0, l_sum[:h], m[:h], p[0:1, :128]),
        (pb1, l_sum[h:], m[h:], p[h : h + 1, :128]),
    )


def tq_pv(
    pb: jax.Array,
    kv: tuple[Any, Any, jax.Array, jax.Array],
    l_sum: jax.Array,
    *,
    q_dtype: jnp.dtype,
    o_dim: int,
    fuse_pv: bool = False,
    k_512: jax.Array | None = None,
) -> jax.Array:
    """PV over the two nibble planes (the rope tail is skipped), normalized."""
    _, _, k_lo, k_hi = kv

    def pv(b):
        return jnp.einsum("nm,md->nd", pb, b, preferred_element_type=jnp.float32)

    if fuse_pv:
        k_full = (
            k_512 if k_512 is not None else jnp.concatenate([k_lo, k_hi], axis=-1)
        )
        acc = pv(k_full)
    else:
        acc = jnp.concatenate([pv(k_lo), pv(k_hi)], axis=-1)
    out = (
        lax.div(acc, l_sum)
        if q_dtype == jnp.float32
        else (acc * pl.reciprocal(l_sum, approx=True)).astype(q_dtype)
    )
    if o_dim > out.shape[-1]:
        out = jnp.concatenate(
            [out, jnp.zeros((out.shape[0], o_dim - out.shape[-1]), q_dtype)],
            axis=-1,
        )
    return out[:, :o_dim]


def tq_split_entry(
    bkv_nope_ref: Any,
    bkv_rope_ref: Any,
    q_nope: jax.Array,
    q_pe_128: jax.Array,
    kv_len: jax.Array,
    *,
    bkv_sz: int,
    rope_scale: float,
    sm_scale: float,
    q_dtype: jnp.dtype,
    o_dim: int,
    slice_sz: int | None = None,
    fuse_qk: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """TurboQuant attention for one query token without K/V concats."""
    kv = tq_load_kv(
        bkv_nope_ref,
        bkv_rope_ref,
        bkv_sz=bkv_sz,
        slice_sz=slice_sz,
        mxu_norm=TQ_PIPELINE_MXU_NORM,
    )
    k_512 = (
        jnp.concatenate([kv[2], kv[3]], axis=-1)
        if (fuse_qk and TQ_PIPELINE_FUSE_PV)
        else None
    )
    pb, l_sum, m = tq_scores_softmax(
        q_nope,
        q_pe_128,
        kv,
        kv_len,
        rope_scale=rope_scale,
        sm_scale=sm_scale,
        fuse_qk=fuse_qk,
        k_512=k_512,
    )
    return (
        tq_pv(
            pb,
            kv,
            l_sum,
            q_dtype=q_dtype,
            o_dim=o_dim,
            fuse_pv=TQ_PIPELINE_FUSE_PV,
            k_512=k_512,
        ),
        l_sum,
        m,
    )


def _tq_load_q(
    batch_idx: Any,
    *,
    bi_sem_idx: jax.Array,
    split_q: bool,
    bq_x2_ref: Any,
    bq_pe_x2_ref: Any,
    load_bq: Callable[[jax.Array, Any], jax.Array],
    load_q_pe: Callable[[jax.Array, Any], jax.Array] | None,
    bq_stage_ref: Any = None,
) -> tuple[jax.Array, jax.Array]:
    """`(q_nope [heads, 512], q_pe_128 [heads, 128])` of one batch entry."""
    if split_q:
        q_nope = (
            bq_stage_ref.at[batch_idx][...]
            if bq_stage_ref is not None
            else bq_x2_ref.at[bi_sem_idx, batch_idx][...]
        )
        if load_q_pe is not None:
            return q_nope, load_q_pe(bi_sem_idx, batch_idx)
        assert bq_pe_x2_ref is not None
        q_pe_raw = bq_pe_x2_ref.at[bi_sem_idx, batch_idx][...]
        q_pe_128 = (
            jnp.pad(q_pe_raw, ((0, 0), (0, 128 - q_pe_raw.shape[-1])))
            if q_pe_raw.shape[-1] < 128
            else q_pe_raw[:, :128]
        )
        return q_nope, q_pe_128
    bq = load_bq(bi_sem_idx, batch_idx)
    return bq[:, :512], bq[:, 512:640]


def run_tq_batch(
    *,
    batch_size: int,
    batch_start_seq_idx: jax.Array,
    bi_sem_idx: jax.Array,
    bo_sem_idx: jax.Array,
    split_q: bool,
    kv_lens_ref: Any,
    bq_x2_ref: Any,
    bq_pe_x2_ref: Any,
    load_bq: Callable[[jax.Array, jax.Array], jax.Array],
    bkv_nope_x2_ref: Any,
    bkv_rope_x2_ref: Any,
    bo_x2_ref: Any,
    write_blse: Callable[[jax.Array, jax.Array, jax.Array], None],
    bkv_sz: int,
    rope_scale: float,
    sm_scale: float,
    q_dtype: jnp.dtype,
    o_dim: int,
    rows: int | None = None,
    store_out: Callable[[jax.Array, jax.Array, jax.Array], None] | None = None,
    load_q_pe: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    bq_stage_ref: Any = None,
    fuse_qk: bool | None = None,
) -> None:
    """Runs `tq_split_entry` across `batch_size` query tokens with bounded unroll."""
    if fuse_qk is None:
        fuse_qk = TQ_PIPELINE_FUSE_QK
    if batch_size <= 16:
        run_tq_batch_pipelined(
            batch_size=batch_size,
            batch_start_seq_idx=batch_start_seq_idx,
            bi_sem_idx=bi_sem_idx,
            bo_sem_idx=bo_sem_idx,
            split_q=split_q,
            kv_lens_ref=kv_lens_ref,
            bq_x2_ref=bq_x2_ref,
            bq_pe_x2_ref=bq_pe_x2_ref,
            load_bq=load_bq,
            bkv_nope_x2_ref=bkv_nope_x2_ref,
            bkv_rope_x2_ref=bkv_rope_x2_ref,
            bo_x2_ref=bo_x2_ref,
            write_blse=write_blse,
            bkv_sz=bkv_sz,
            rope_scale=rope_scale,
            sm_scale=sm_scale,
            q_dtype=q_dtype,
            o_dim=o_dim,
            rows=rows,
            store_out=store_out,
            load_q_pe=load_q_pe,
            bq_stage_ref=bq_stage_ref,
            pace=TQ_PIPELINE_PACE,
            fuse_pv=TQ_PIPELINE_FUSE_PV,
            fuse_qk=fuse_qk,
            mxu_norm=TQ_PIPELINE_MXU_NORM,
            pair_softmax=TQ_PIPELINE_PAIR_SOFTMAX,
        )
        return

    def tq_entry(batch_idx, carry):
        kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
        q_nope, q_pe_128 = _tq_load_q(
            batch_idx,
            bi_sem_idx=bi_sem_idx,
            split_q=split_q,
            bq_x2_ref=bq_x2_ref,
            bq_pe_x2_ref=bq_pe_x2_ref,
            load_bq=load_bq,
            load_q_pe=load_q_pe,
            bq_stage_ref=bq_stage_ref,
        )
        out, l_sum, m = tq_split_entry(
            bkv_nope_x2_ref.at[bi_sem_idx, batch_idx],
            bkv_rope_x2_ref.at[bi_sem_idx, batch_idx],
            q_nope,
            q_pe_128,
            kv_len,
            bkv_sz=bkv_sz,
            rope_scale=rope_scale,
            sm_scale=sm_scale,
            q_dtype=q_dtype,
            o_dim=o_dim,
            slice_sz=rows,
            fuse_qk=fuse_qk,
        )
        if store_out is not None:
            store_out(bo_sem_idx, batch_idx, out)
        else:
            bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out
        write_blse(batch_idx, m, l_sum)
        return carry

    lax.fori_loop(0, batch_size, tq_entry, 0, unroll=min(TQ_UNROLL, batch_size))


def run_tq_batch_pipelined(
    *,
    batch_size: int,
    batch_start_seq_idx: jax.Array,
    bi_sem_idx: jax.Array,
    bo_sem_idx: jax.Array,
    split_q: bool,
    kv_lens_ref: Any,
    bq_x2_ref: Any,
    bq_pe_x2_ref: Any,
    load_bq: Callable[[jax.Array, Any], jax.Array],
    bkv_nope_x2_ref: Any,
    bkv_rope_x2_ref: Any,
    bo_x2_ref: Any,
    write_blse: Callable[[Any, jax.Array, jax.Array], None],
    bkv_sz: int,
    rope_scale: float,
    sm_scale: float,
    q_dtype: jnp.dtype,
    o_dim: int,
    rows: int | None = None,
    store_out: Callable[[jax.Array, Any, jax.Array], None] | None = None,
    load_q_pe: Callable[[jax.Array, Any], jax.Array] | None = None,
    bq_stage_ref: Any = None,
    pace: bool | None = None,
    fuse_pv: bool | None = None,
    fuse_qk: bool | None = None,
    mxu_norm: bool | None = None,
    pair_softmax: bool = False,
) -> None:
    """`run_tq_batch` as one software pipeline over the whole batch."""
    if pace is None:
        pace = TQ_PIPELINE_PACE
    if fuse_pv is None:
        fuse_pv = TQ_PIPELINE_FUSE_PV
    if fuse_qk is None:
        fuse_qk = TQ_PIPELINE_FUSE_QK
    if mxu_norm is None:
        mxu_norm = TQ_PIPELINE_MXU_NORM

    e_s8 = (
        _make_mxu_norm_selector()
        if (mxu_norm and TQ_HOIST_MXU_NORM_SELECTOR)
        else None
    )

    def store(batch_idx, out):
        if store_out is not None:
            store_out(bo_sem_idx, batch_idx, out)
        else:
            bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out

    eff_sz = bkv_sz if rows is None else rows
    if (
        not pace
        and pair_softmax
        and store_out is None
        and eff_sz <= TQ_PAIR_SOFTMAX_MAX_SZ
        and batch_size >= 2
        and batch_size % 2 == 0
    ):
        # Stacked `[2 * heads, sz]` pair softmax doubles VPU utilization on
        # max/exp/sum on decode tiles (`eff_sz <= 512`) while remaining
        # bit-exact per row and avoiding prefill (`eff_sz = 2048`) VREG spills.
        if TQ_PAIR_PIPE and not (fuse_qk and fuse_pv):
            def prep_light(idx: int):
                kv_len = kv_lens_ref[batch_start_seq_idx + idx]
                kv = tq_load_kv(
                    bkv_nope_x2_ref.at[bi_sem_idx, idx],
                    bkv_rope_x2_ref.at[bi_sem_idx, idx],
                    bkv_sz=bkv_sz,
                    slice_sz=rows,
                    mxu_norm=mxu_norm,
                    e_s8=e_s8,
                )
                q_nope, q_pe_128 = _tq_load_q(
                    idx,
                    bi_sem_idx=bi_sem_idx,
                    split_q=split_q,
                    bq_x2_ref=bq_x2_ref,
                    bq_pe_x2_ref=bq_pe_x2_ref,
                    load_bq=load_bq,
                    load_q_pe=load_q_pe,
                    bq_stage_ref=bq_stage_ref,
                )
                s, norm_row = _tq_qk_scores(
                    q_nope,
                    q_pe_128,
                    kv,
                    kv_len,
                    rope_scale=rope_scale,
                    sm_scale=sm_scale,
                    fuse_qk=fuse_qk,
                )
                return kv_len, s, norm_row

            def finish_reunpack(idx: int, pb, l_sum, m, dep_row):
                k_lo, k_hi = unpack_tq_nope(
                    bkv_nope_x2_ref.at[bi_sem_idx, idx],
                    bkv_sz,
                    slice_sz=rows,
                    dep_row128=dep_row if TQ_REUNPACK_DEP else None,
                )
                out = tq_pv(
                    pb,
                    (None, None, k_lo, k_hi),
                    l_sum,
                    q_dtype=q_dtype,
                    o_dim=o_dim,
                    fuse_pv=fuse_pv,
                )
                store(idx, out)
                write_blse(idx, m, l_sum)

            prev_pair = None
            for k in range(batch_size // 2):
                t0, t1 = 2 * k, 2 * k + 1
                kl0, s0, n0 = prep_light(t0)
                kl1, s1, n1 = prep_light(t1)
                c0, c1 = _tq_softmax_pair(s0, s1, n0, n1, kl0, kl1)
                if prev_pair is not None:
                    pt0, pt1, pc0, pc1 = prev_pair
                    finish_reunpack(pt0, *pc0)
                    finish_reunpack(pt1, *pc1)
                prev_pair = (t0, t1, c0, c1)
            assert prev_pair is not None
            pt0, pt1, pc0, pc1 = prev_pair
            finish_reunpack(pt0, *pc0)
            finish_reunpack(pt1, *pc1)
            return

        def prep(idx: int):
            kv_len = kv_lens_ref[batch_start_seq_idx + idx]
            kv = tq_load_kv(
                bkv_nope_x2_ref.at[bi_sem_idx, idx],
                bkv_rope_x2_ref.at[bi_sem_idx, idx],
                bkv_sz=bkv_sz,
                slice_sz=rows,
                mxu_norm=mxu_norm,
                e_s8=e_s8,
            )
            k_512 = (
                jnp.concatenate([kv[2], kv[3]], axis=-1)
                if (fuse_qk and fuse_pv)
                else None
            )
            q_nope, q_pe_128 = _tq_load_q(
                idx,
                bi_sem_idx=bi_sem_idx,
                split_q=split_q,
                bq_x2_ref=bq_x2_ref,
                bq_pe_x2_ref=bq_pe_x2_ref,
                load_bq=load_bq,
                load_q_pe=load_q_pe,
                bq_stage_ref=bq_stage_ref,
            )
            s, norm_row = _tq_qk_scores(
                q_nope,
                q_pe_128,
                kv,
                kv_len,
                rope_scale=rope_scale,
                sm_scale=sm_scale,
                fuse_qk=fuse_qk,
                k_512=k_512,
            )
            return kv_len, kv, k_512, s, norm_row

        def finish(idx, pb, kv, l_sum, m, k_512):
            out = tq_pv(
                pb,
                kv,
                l_sum,
                q_dtype=q_dtype,
                o_dim=o_dim,
                fuse_pv=fuse_pv,
                k_512=k_512,
            )
            store(idx, out)
            write_blse(idx, m, l_sum)

        for k in range(batch_size // 2):
            t0, t1 = 2 * k, 2 * k + 1
            kl0, kv0, k512_0, s0, n0 = prep(t0)
            kl1, kv1, k512_1, s1, n1 = prep(t1)
            (pb0, l0, m0, _), (pb1, l1, m1, _) = _tq_softmax_pair(
                s0, s1, n0, n1, kl0, kl1
            )
            finish(t0, pb0, kv0, l0, m0, k512_0)
            finish(t1, pb1, kv1, l1, m1, k512_1)
        return

    reunpack_pv = (
        TQ_PV_REUNPACK_MIN_SZ > 0
        and eff_sz >= TQ_PV_REUNPACK_MIN_SZ
        and not (fuse_qk and fuse_pv)
    )
    prev = None
    prev_out = None
    for batch_idx in range(batch_size):
        kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
        kv = tq_load_kv(
            bkv_nope_x2_ref.at[bi_sem_idx, batch_idx],
            bkv_rope_x2_ref.at[bi_sem_idx, batch_idx],
            bkv_sz=bkv_sz,
            slice_sz=rows,
            mxu_norm=mxu_norm,
            e_s8=e_s8,
        )
        k_512 = (
            jnp.concatenate([kv[2], kv[3]], axis=-1)
            if (fuse_qk and fuse_pv)
            else None
        )
        q_nope, q_pe_128 = _tq_load_q(
            batch_idx,
            bi_sem_idx=bi_sem_idx,
            split_q=split_q,
            bq_x2_ref=bq_x2_ref,
            bq_pe_x2_ref=bq_pe_x2_ref,
            load_bq=load_bq,
            load_q_pe=load_q_pe,
            bq_stage_ref=bq_stage_ref,
        )
        if pace and prev_out is not None:
            dep = prev_out[:, :1]
            q_nope = jnp.where(dep == jnp.inf, dep, q_nope)
        if reunpack_pv:
            s, norm_row = _tq_qk_scores(
                q_nope,
                q_pe_128,
                kv,
                kv_len,
                rope_scale=rope_scale,
                sm_scale=sm_scale,
                fuse_qk=fuse_qk,
            )
            kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(kv_span < kv_len, s, jnp.finfo(jnp.float32).min)
            m = jnp.max(s, axis=1, keepdims=True)
            p = jnp.exp(s - m)
            l_sum = jnp.sum(p, axis=1, keepdims=True)
            pb = (p * norm_row).astype(jnp.bfloat16)
            dep_row = p[0:1, :128] if TQ_REUNPACK_DEP else None
        else:
            pb, l_sum, m = tq_scores_softmax(
                q_nope,
                q_pe_128,
                kv,
                kv_len,
                rope_scale=rope_scale,
                sm_scale=sm_scale,
                fuse_qk=fuse_qk,
                k_512=k_512,
            )
            dep_row = None
        if prev is not None:
            prev_kv = prev[1]
            if prev_kv is None:
                pk_lo, pk_hi = unpack_tq_nope(
                    bkv_nope_x2_ref.at[bi_sem_idx, batch_idx - 1],
                    bkv_sz,
                    slice_sz=rows,
                    dep_row128=prev[5],
                )
                prev_kv = (None, None, pk_lo, pk_hi)
            out = tq_pv(
                prev[0],
                prev_kv,
                prev[2],
                q_dtype=q_dtype,
                o_dim=o_dim,
                fuse_pv=fuse_pv,
                k_512=prev[4],
            )
            store(batch_idx - 1, out)
            write_blse(batch_idx - 1, prev[3], prev[2])
            prev_out = out
        prev = (pb, None if reunpack_pv else kv, l_sum, m, k_512, dep_row)
    assert prev is not None
    last_kv = prev[1]
    if last_kv is None:
        lk_lo, lk_hi = unpack_tq_nope(
            bkv_nope_x2_ref.at[bi_sem_idx, batch_size - 1],
            bkv_sz,
            slice_sz=rows,
            dep_row128=prev[5],
        )
        last_kv = (None, None, lk_lo, lk_hi)
    out = tq_pv(
        prev[0],
        last_kv,
        prev[2],
        q_dtype=q_dtype,
        o_dim=o_dim,
        fuse_pv=fuse_pv,
        k_512=prev[4],
    )
    store(batch_size - 1, out)
    write_blse(batch_size - 1, prev[3], prev[2])
