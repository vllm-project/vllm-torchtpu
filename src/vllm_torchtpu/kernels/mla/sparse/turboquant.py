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

MLA_TQ_LATENT_DIM = 512
MLA_TQ_ROPE_DIM = 64
MLA_TQ_BITS = 4
MLA_TQ_NOPE_BYTES = MLA_TQ_LATENT_DIM * MLA_TQ_BITS // 8  # 256 B/token.
MLA_TQ_NORM_BYTE_OFFSET = 64  # After the 64 fp8 `k_pe` bytes in the RoPE row.
# TurboQuant 4-bit `k_pe` layout: 32 B packed 4-bit `k_pe` + 2 B NoPE norm +
# 2 B RoPE scale = 36 B -> 64 B SparseCore row (8 tokens/row, 320 B/tok total).
MLA_TQ_ROPE4_BYTES = MLA_TQ_ROPE_DIM * MLA_TQ_BITS // 8  # 32 B/token.
MLA_TQ_ROPE4_NORM_BYTE_OFFSET = MLA_TQ_ROPE4_BYTES  # 32.
MLA_TQ_ROPE4_SCALE_BYTE_OFFSET = MLA_TQ_ROPE4_BYTES + 2  # 34.
MLA_TQ_ROPE4_ROW_BYTES = MLA_TQ_ROPE4_BYTES + 4  # 36 B -> 64 B aligned SC row.

# 256 B per 4-bit latent token = 64 uint32 words (2 tokens per 128-word SC row).
TQ_NOPE_WORDS = MLA_TQ_NOPE_BYTES // kv_cache_utils.WORD_BYTES
# Unroll factor for the TurboQuant per-token attention loop.
TQ_UNROLL = 2


def bf16_u16_to_f32_vreg(lo_u32: jax.Array, hi_u32: jax.Array) -> jax.Array:
    """Reconstructs `f32` in VREGs from low/high `bfloat16` byte planes (`u32`)."""
    return jax.lax.bitcast_convert_type((lo_u32 | (hi_u32 << 8)) << 16, jnp.float32)


def unpack_mla_fp8_nibbles_u32(
    codes_u32: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """SWAR unpacks `uint32` words of 4-bit MLA codes into `(lo, hi)` `fp8` bytes."""
    sign_lo = (codes_u32 & jnp.uint32(0x08080808)) << jnp.uint32(4)
    mag_lo = codes_u32 & jnp.uint32(0x07070707)
    fp8_lo = sign_lo | (mag_lo * jnp.uint32(3) + jnp.uint32(0x02020202))
    sign_hi = codes_u32 & jnp.uint32(0x80808080)
    mag_hi = (codes_u32 >> jnp.uint32(4)) & jnp.uint32(0x07070707)
    fp8_hi = sign_hi | (mag_hi * jnp.uint32(3) + jnp.uint32(0x02020202))
    return fp8_lo, fp8_hi


def unpack_tq_nope(bkv_nope_ref: Any, bkv_sz: int) -> tuple[jax.Array, jax.Array]:
    """Unpacks 4-bit NoPE codes in VMEM into `(lo, hi)` `fp8[bkv_sz, 256]` planes."""
    half = MLA_TQ_NOPE_BYTES
    fp8_lo, fp8_hi = unpack_mla_fp8_nibbles_u32(bkv_nope_ref[...])
    return (
        pltpu.bitcast(fp8_lo, jnp.float8_e4m3fn).reshape(bkv_sz, half),
        pltpu.bitcast(fp8_hi, jnp.float8_e4m3fn).reshape(bkv_sz, half),
    )


def unpack_tq_rope_and_norm(
    bkv_rope_ref: Any, bkv_sz: int
) -> tuple[jax.Array, jax.Array]:
    """Extracts `fp8[bkv_sz, 128]` RoPE and `f32[bkv_sz, 1]` norm from a RoPE tile."""
    rope_i32 = pltpu.bitcast(bkv_rope_ref[...], jnp.int32)
    off = MLA_TQ_NORM_BYTE_OFFSET
    lane_i32 = lax.broadcasted_iota(jnp.int32, rope_i32.shape, 1)
    lo_i32 = jnp.sum(jnp.where(lane_i32 == off, rope_i32, 0), axis=1, keepdims=True)
    hi_i32 = jnp.sum(jnp.where(lane_i32 == off + 1, rope_i32, 0), axis=1, keepdims=True)
    lo_u8 = pltpu.bitcast(jnp.broadcast_to(lo_i32, rope_i32.shape), jnp.uint8).reshape(
        bkv_sz, 128
    )
    hi_u8 = pltpu.bitcast(jnp.broadcast_to(hi_i32, rope_i32.shape), jnp.uint8).reshape(
        bkv_sz, 128
    )
    norm_col = bf16_u16_to_f32_vreg(lo_u8.astype(jnp.uint32), hi_u8.astype(jnp.uint32))[
        :, :1
    ]
    rope_pe_i32 = jnp.where(lane_i32 < off, rope_i32, 0)
    rope = pltpu.bitcast(rope_pe_i32, jnp.float8_e4m3fn).reshape(bkv_sz, 128)
    return rope, norm_col


def _interleave_atom_halves_2d(
    first_half: jax.Array, second_half: jax.Array, n_atoms: int
) -> jax.Array:
    """Interleaves `(n_atoms * h, cols)` halves into `(n_atoms * 2 * h, cols)`."""
    h = first_half.shape[0] // n_atoms
    cols = first_half.shape[1]
    return jnp.concatenate(
        [
            first_half.reshape(n_atoms, h, cols),
            second_half.reshape(n_atoms, h, cols),
        ],
        axis=1,
    ).reshape(n_atoms * 2 * h, cols)


def unpack_tq_rope4_and_norm(
    bkv_rope_ref: Any, bkv_sz: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpacks 8-tok/row TurboQuant 4-bit RoPE into `(rope_fp8, norm_row, scale_row)`.

    `bkv_rope_ref` is `u32[bkv_sz // 8, 128]` where each 8-row atom tile holds
    tokens `0..31` in lanes `0..63` and tokens `32..63` in lanes `64..127`.
    Moves `(norm_lo, norm_hi, scale_lo, scale_hi)` to lanes `0..3` via single
    `pltpu.roll`s (zero cross-lane `jnp.sum` reductions) and converts both
    `bf16` scalars in one `bf16_u16_to_f32_vreg` pass. Returns `rope_fp8` as
    `fp8[bkv_sz, 128]` (first 64 lanes valid; callers zero-pad `q_pe_128` past
    lane 64) and `norm_row`, `scale_row` as `f32[1, bkv_sz]`.
    """
    n_atoms = bkv_sz // 64
    rope_u32 = bkv_rope_ref[...]
    lane_half = lax.broadcasted_iota(jnp.int32, rope_u32.shape, 1)

    n_off = MLA_TQ_ROPE4_NORM_BYTE_OFFSET
    meta_a = pltpu.roll(rope_u32, 128 - n_off, axis=1)
    meta_b = pltpu.roll(rope_u32, 128 - (64 + n_off), axis=1)
    meta_full = _interleave_atom_halves_2d(meta_a, meta_b, n_atoms)
    meta_hi = pltpu.roll(meta_full, 127, axis=1)
    lo_u8 = pltpu.bitcast(meta_full, jnp.uint8).reshape(bkv_sz, 128)[:, :8]
    hi_u8 = pltpu.bitcast(meta_hi, jnp.uint8).reshape(bkv_sz, 128)[:, :8]
    f32_meta = bf16_u16_to_f32_vreg(lo_u8.astype(jnp.uint32), hi_u8.astype(jnp.uint32))
    meta_rows = jnp.swapaxes(f32_meta, 0, 1)  # f32[8, bkv_sz]
    norm_row = meta_rows[0:1, :]
    rope_scale_row = meta_rows[2:3, :]

    fp8_lo, fp8_hi = unpack_mla_fp8_nibbles_u32(rope_u32)
    hi_shifted = pltpu.roll(fp8_hi, MLA_TQ_ROPE4_BYTES, axis=1)
    merged = jnp.where((lane_half & MLA_TQ_ROPE4_BYTES) == 0, fp8_lo, hi_shifted)
    merged_b = pltpu.roll(merged, 64, axis=1)
    rope_full_u32 = _interleave_atom_halves_2d(merged, merged_b, n_atoms)
    rope_fp8 = pltpu.bitcast(rope_full_u32, jnp.float8_e4m3fn).reshape(bkv_sz, 128)
    return rope_fp8, norm_row, rope_scale_row


def unpack_tq_bkv(
    bkv_nope_ref: Any,
    bkv_rope_ref: Any,
    get_kv_len: Callable[[], jax.Array],
    *,
    bkv_sz: int,
    rope_scale: float,
    head_dim: int,
    rope_4bit: bool = False,
) -> jax.Array:
    """Materializes a concatenated `bf16[bkv_sz, head_dim]` KV tile (overflow fixup)."""
    k_lo, k_hi = unpack_tq_nope(bkv_nope_ref, bkv_sz)
    if rope_4bit:
        rope, norm_row_raw, rope_scale_row_raw = unpack_tq_rope4_and_norm(
            bkv_rope_ref, bkv_sz
        )
        norm_col = jnp.swapaxes(norm_row_raw, 0, 1)
        rope_scale_col = jnp.swapaxes(rope_scale_row_raw, 0, 1)
        r_lane = lax.broadcasted_iota(jnp.int32, rope.shape, 1)
        rope_f32 = jnp.where(r_lane < MLA_TQ_ROPE_DIM, rope.astype(jnp.float32), 0.0)
    else:
        rope, norm_col = unpack_tq_rope_and_norm(bkv_rope_ref, bkv_sz)
        rope_f32 = rope.astype(jnp.float32)
        rope_scale_col = None
    kv_len = get_kv_len()
    k_row = lax.broadcasted_iota(jnp.int32, norm_col.shape, 0)
    norm_col = jnp.where(k_row < kv_len, norm_col, 0.0)
    nope = (
        jnp.concatenate([k_lo, k_hi], axis=-1).astype(jnp.float32) * norm_col
    ).astype(jnp.bfloat16)
    if rope_scale_col is not None:
        rope_scale_col = jnp.where(k_row < kv_len, rope_scale_col, 0.0)
        rope_f32 = rope_f32 * rope_scale_col
    elif rope_scale != 1.0:
        rope_f32 = rope_f32 * rope_scale
    rope_bf16 = rope_f32.astype(jnp.bfloat16)
    bkv = jnp.concatenate([nope, rope_bf16], axis=-1)
    if bkv.shape[-1] < head_dim:
        bkv = jnp.pad(bkv, ((0, 0), (0, head_dim - bkv.shape[-1])))
    k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
    return jnp.where(k_span < kv_len, bkv, 0)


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
    rope_4bit: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """TurboQuant attention for one query token without K/V concats.

    The 512-dim latent arrives as two `[bkv_sz, 256]` nibble planes (codes
    `0..255` and `256..511`), and `k_pe` arrives either as fp8 (4 tokens/row)
    or packed 4-bit Hadamard-rotated codes (`rope_4bit=True`, 8 tokens/row);
    scores are the sum of three partial FP8 matmuls (lo, hi, rope) and the
    value product skips the rope tail entirely.
    """
    k_lo, k_hi = unpack_tq_nope(bkv_nope_ref, bkv_sz)
    half = k_lo.shape[1]

    def mm(a, b):
        return jnp.einsum("nd,md->nm", a, b, preferred_element_type=jnp.float32)

    if rope_4bit:
        rope, norm_row_raw, rope_scale_row_raw = unpack_tq_rope4_and_norm(
            bkv_rope_ref, bkv_sz
        )
    else:
        rope, norm_col = unpack_tq_rope_and_norm(bkv_rope_ref, bkv_sz)
        norm_row_raw = jnp.swapaxes(norm_col, 0, 1)
        rope_scale_row_raw = None
    s_rope = mm(q_pe_128, rope)
    s_nope = mm(q_nope[:, :half], k_lo) + mm(q_nope[:, half : 2 * half], k_hi)
    kv_span = lax.broadcasted_iota(jnp.int32, s_nope.shape, 1)
    if rope_scale_row_raw is not None:
        rope_scale_row = jnp.where(kv_span[:1, :] < kv_len, rope_scale_row_raw, 0.0)
        s_rope = s_rope * rope_scale_row
    elif rope_scale != 1.0:
        s_rope = s_rope * rope_scale
    norm_row = jnp.where(kv_span[:1, :] < kv_len, norm_row_raw, 0.0)
    s = (s_nope * norm_row + s_rope) * sm_scale
    s = jnp.where(kv_span < kv_len, s, jnp.finfo(jnp.float32).min)
    m = jnp.max(s, axis=1, keepdims=True)
    p = jnp.exp(s - m)
    l_sum = jnp.sum(p, axis=1, keepdims=True)
    pb = (p * norm_row).astype(jnp.bfloat16)

    def pv(b):
        return jnp.einsum("nm,md->nd", pb, b, preferred_element_type=jnp.float32)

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
    return out[:, :o_dim], l_sum, m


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
    rope_4bit: bool = False,
) -> None:
    """Runs `tq_split_entry` across `batch_size` query tokens with bounded unroll."""

    def tq_entry(batch_idx, carry):
        kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
        if split_q:
            q_nope = bq_x2_ref.at[bi_sem_idx, batch_idx][...]
            assert bq_pe_x2_ref is not None
            q_pe_raw = bq_pe_x2_ref.at[bi_sem_idx, batch_idx][...]
            q_pe_128 = (
                jnp.pad(
                    q_pe_raw,
                    ((0, 0), (0, 128 - q_pe_raw.shape[-1])),
                )
                if q_pe_raw.shape[-1] < 128
                else q_pe_raw[:, :128]
            )
        else:
            bq = load_bq(bi_sem_idx, batch_idx)
            q_nope = bq[:, :512]
            q_pe_128 = bq[:, 512:640]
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
            rope_4bit=rope_4bit,
        )
        bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out
        write_blse(batch_idx, m, l_sum)
        return carry

    lax.fori_loop(0, batch_size, tq_entry, 0, unroll=min(TQ_UNROLL, batch_size))
