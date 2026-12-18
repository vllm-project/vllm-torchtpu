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
"""Whole-backbone Pallas/Mosaic TPU decode megakernel for dense Gemma 4 FP8.

Fuses all `L` decoder layers (repeating `swa_per_cycle` sliding + 1 global
attention layer; 60 layers for Gemma 4 31B) plus the final RMSNorm into a
single `pallas_call` per TP rank inside `jax.shard_map`:

- **Zero-copy weights**: per-layer K-major `[K, N]` FP8 `Parameter` tensors are
  passed directly as `pltpu.HBM` refs and selected via `bswitch`, adding zero
  duplicate weight HBM so the KV cache budget is preserved.
- **N-tiled `fori_loop` projections + continuous DMA ring**: `qkv`, `o`,
  `gate_up`, and `down` stream 256-aligned `[K, tn]` FP8 column tiles through a
  shared `pool_alias` VMEM ring (`w_pool`) using `lax.fori_loop` (keeping LLO
  bundle count IMEM-resident and compile times low). With `cross_prefetch=True`,
  `o -> gate_up -> down -> next_qkv` stream continuously across TP remote-DMA
  all-reduces, norms, and GeGLU, while `qkv` kicks off the layer's KV-page DMA
  ring and the KV loop tail kicks off `o_proj`.
- **Disjoint `pl.run_scoped` VMEM arenas**: `kv_buf`, `q_u32`, `ao_q`, and MLP
  `mid`/`mid_q` are scoped to their active sublayer phases so `B=256` fits both
  a 3-bank `7.875 MiB` weight ring and a 12-slot padded KV ring inside 62 MiB.
- **Native 4D shared FP8 KV pool with bank-conflict-free strided loads**: reads
  and writes `(num_blocks, page_size, 4, words_per_row)` `float8_e4m3fn` pools
  directly (supporting both `subpage_split=2` aggregated HMA and
  `subpage_split=1` PD/Raiden HMA). KV VMEM slots are padded by `kv_pad_lanes`
  (default 128 -> 1152 = 9x128, coprime to 32 VMEM banks) and loaded via
  128-lane `pl.ds(..., stride=st_w)` to yield native `T(8, 128)` VREGs without
  relayout. Multiple KV pages (`attn_btile_s`/`attn_btile_g`) are batched into
  one `dot_general`, and sliding-window boundary pages with `sz0 + sz1 <=
  page_size` are coalesced into a single VMEM slot.
- **Pipelined in-kernel TP all-reduce**: `pltpu.make_async_remote_copy` issues
  each N-tile of `o_proj` and `down_proj` as soon as it is computed (1 send
  buffer, 2 receive slots), overlapped with remaining matmuls and HBM prefetch.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.batched_rpa.utils import (
    broadcast_minor,
    convert_to_target_bitwidth,
)
from vllm_torchtpu.kernels.fused_attn_proj.common import layout_util
from vllm_torchtpu.megakernel.core.dma import pool_alias
from vllm_torchtpu.megakernel.core.ops import (
    BF16,
    F32,
    FP8,
    I32,
    U32,
    bswitch,
    round_up,
)

from .config import (
    BT_G_BG,
    FP8_PACKING,
    LANE,
    TP_AXIS_NAME,
    ActMode,
    ARMode,
    Gemma4MKGeometry,
    KVPoolSpec,
    KVWriteMode,
    TileConfig,
    estimate_smem_bytes,
    max_reqs_for_bucket,
    resolve_bt_g_plan,
    swa_window_pages,
)

NN = (((1,), (0,)), ((), ()))
FP8_MAX = 448.0
INV_FP8_MAX = 1.0 / 448.0
LOG2E = 1.4426950408889634
NEG_INF_SAFE = -1.0e30
COLLECTIVE_ID = 0
U8 = jnp.uint8


def _mo(val: Any, mult: int) -> Any:
    """Annotate a dynamic index with `pl.multiple_of`; keep Python ints static."""
    return val if isinstance(val, int) else pl.multiple_of(val, mult)


def _compute_rope_tables(
    positions: jax.Array, geom: Gemma4MKGeometry
) -> tuple[jax.Array, jax.Array]:
    """Compute 128-lane-aligned BF16 `(cos, sin)` tables outside `pallas_call`.

    Returns:
      `rope_s`: `[2, B, hd_s // 2]` BF16 (`hd_s // 2 == 128` for Gemma 4 31B).
      `rope_g`: `[2, B, rot_g_lanes]` BF16, where `rot_g_lanes =
        round_up(rope_angles_global, 128)` with trailing lanes padded to
        `(cos=1, sin=0)` so global proportional RoPE rotates whole 128-lane
        VREGs without XLU lane shuffles.
    """
    pos_f = jnp.maximum(positions, 0).astype(F32)[:, None]

    half_s = geom.head_dim_sliding // 2
    exp_s = jnp.arange(0, 2 * half_s, 2, dtype=F32) / jnp.float32(geom.head_dim_sliding)
    inv_s = jnp.float32(1.0) / (jnp.float32(geom.rope_theta_sliding) ** exp_s)
    ang_s = pos_f * inv_s[None, :]
    rope_s = jnp.stack([jnp.cos(ang_s).astype(BF16), jnp.sin(ang_s).astype(BF16)], 0)

    ra_g = geom.rope_angles_global
    lanes_g = round_up(ra_g, LANE)
    exp_g = jnp.arange(0, 2 * ra_g, 2, dtype=F32) / jnp.float32(geom.head_dim_global)
    inv_g = jnp.float32(1.0) / (jnp.float32(geom.rope_theta_global) ** exp_g)
    if ra_g < lanes_g:
        inv_g = jnp.concatenate([inv_g, jnp.zeros((lanes_g - ra_g,), dtype=F32)])
    ang_g = pos_f * inv_g[None, :]
    rope_g = jnp.stack([jnp.cos(ang_g).astype(BF16), jnp.sin(ang_g).astype(BF16)], 0)
    return rope_s, rope_g


def _apply_rope_128(
    x: jax.Array, cos_f: jax.Array, sin_f: jax.Array, head_dim: int
) -> jax.Array:
    """Apply NeoX RoPE in FP32 on 128-lane-aligned slices of `x [R, head_dim]`."""
    half = head_dim // 2
    rw = cos_f.shape[-1]
    assert rw % LANE == 0 and rw <= half
    x1 = x[:, :rw].astype(F32)
    x2 = x[:, half : half + rw].astype(F32)
    o1 = (x1 * cos_f - x2 * sin_f).astype(BF16)
    o2 = (x2 * cos_f + x1 * sin_f).astype(BF16)
    if rw == half:
        return jnp.concatenate([o1, o2], axis=-1)
    return jnp.concatenate(
        [o1, x[:, rw:half].astype(BF16), o2, x[:, half + rw :].astype(BF16)],
        axis=-1,
    )


def _rms_norm_head(x_bf16: jax.Array, w_f32: jax.Array | None, eps: float) -> jax.Array:
    """Per-head RMSNorm (`[R, HD]`) matching `ir_ops.rms_norm`."""
    xf = x_bf16.astype(F32)
    inv = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    y = xf * inv
    if w_f32 is not None:
        y = y * w_f32
    return y.astype(BF16)


def _quant_fp8_static(x: jax.Array, inv_scale: Any | None = None) -> jax.Array:
    xf = x.astype(F32)
    if inv_scale is not None:
        xf = xf * inv_scale
    return jnp.clip(xf, -FP8_MAX, FP8_MAX).astype(FP8)


def _quant_fp8_scaled(x_bf16: jax.Array, inv_s: jax.Array, bf16_mul: bool) -> jax.Array:
    if bf16_mul:
        return jnp.clip(
            x_bf16 * inv_s.astype(BF16),
            jnp.bfloat16(-FP8_MAX),
            jnp.bfloat16(FP8_MAX),
        ).astype(FP8)
    return jnp.clip(x_bf16.astype(F32) * inv_s, -FP8_MAX, FP8_MAX).astype(FP8)


def _store_kv_new_pack(kv_new_ref: Any, col: int, packed_u32: jax.Array) -> None:
    """Store `[B, HD]` packed `u32` into `kv_new_ref [B, 4, wpr]` FP8 at `col`."""
    u32_ref = kv_new_ref.bitcast(U32)  # (B, 1, wpr), tiled (1, 128)
    layout_util.strided_store(u32_ref, start=0, stride=1, value=packed_u32, col=col)


def _store_kv_new_hnd(
    kv_new_ref: Any, row0: int, x_bf16: jax.Array, inv_sc: Any | None, wpr: int
) -> None:
    """Transpose `[B, HD]` BF16 -> FP8 into HND `[n_bcol, wpr, 4, 128]` at `row0`."""
    b_sz, hd = x_bf16.shape
    pd = hd // FP8_PACKING
    n_bcol = (b_sz + LANE - 1) // LANE
    for bc in range(n_bcol):
        r0 = bc * LANE
        take = min(LANE, b_sz - r0)
        xc = x_bf16[r0 : r0 + take, :]
        if take < LANE:
            xc = jnp.concatenate([xc, jnp.zeros((LANE - take, hd), BF16)], axis=0)
        xt = jnp.transpose(xc, (1, 0))  # (hd, 128) BF16
        xu = pltpu.bitcast(_quant_fp8_static(xt, inv_sc), U32)  # (pd, 128) U32
        kv_new_ref.at[bc].bitcast(U32).reshape(wpr, LANE)[row0 : row0 + pd, :] = xu


def _roll_hnd_new_tokens(
    src_ref: Any,
    b: Any,
    off0: Any,
    wpt: int,
    wpr: int,
    q_len: int,
    n_bcol: int,
    li: jax.Array,
) -> jax.Array:
    """Roll `q_len` contiguous token lanes `[b*q_len, (b+1)*q_len)` to `off0`."""
    r_base = b * q_len
    if n_bcol == 1:
        bl0 = r_base
        src = src_ref.at[0].bitcast(U32).reshape(wpr, LANE)[0:wpt, :]
    elif LANE % q_len == 0:
        bc0 = r_base >> 7
        bl0 = r_base & jnp.int32(LANE - 1)
        src = src_ref.at[bc0].bitcast(U32).reshape(wpr, LANE)[0:wpt, :]
    else:
        bc0 = r_base >> 7
        bc1 = (r_base + (q_len - 1)) >> 7
        bl0 = r_base & jnp.int32(LANE - 1)
        s0 = src_ref.at[bc0].bitcast(U32).reshape(wpr, LANE)[0:wpt, :]
        s1 = src_ref.at[bc1].bitcast(U32).reshape(wpr, LANE)[0:wpt, :]
        src = jnp.where(li >= bl0, s0, s1)
    return pltpu.roll(src, (off0 - bl0) & jnp.int32(LANE - 1), axis=1)


def _validate_tiles(
    geom: Gemma4MKGeometry, pool_spec: KVPoolSpec, b_sz: int, tiles: TileConfig
) -> None:
    pool_spec.validate(geom)
    if b_sz <= 0 or b_sz % 8 != 0:
        raise ValueError(f"batch_size={b_sz} must be a positive multiple of 8")
    q_len = tiles.tokens_per_req
    if q_len < 1 or q_len > 8:
        raise ValueError(f"tokens_per_req={q_len} must be in [1, 8]")
    if q_len > b_sz:
        raise ValueError(f"tokens_per_req={q_len} exceeds batch_size={b_sz}")
    if q_len >= pool_spec.page_size:
        raise ValueError(
            f"tokens_per_req={q_len} must be < page_size={pool_spec.page_size}"
        )
    if geom.swa_per_cycle > 0 and q_len > geom.sliding_window:
        raise ValueError(
            f"tokens_per_req={q_len} exceeds sliding_window={geom.sliding_window}"
        )
    if tiles.vpu_row_chunk <= 0 or b_sz % tiles.vpu_row_chunk != 0:
        raise ValueError(
            f"vpu_row_chunk={tiles.vpu_row_chunk} must divide batch_size={b_sz}"
        )
    if tiles.act_mode == ActMode.W8A8 and b_sz >= 32 and tiles.vpu_row_chunk % 32 != 0:
        raise ValueError(
            f"W8A8 with B={b_sz} requires vpu_row_chunk % 32 == 0, "
            f"got {tiles.vpu_row_chunk}"
        )
    if tiles.kv_pad_lanes < 0 or tiles.kv_pad_lanes % LANE != 0:
        raise ValueError(f"kv_pad_lanes={tiles.kv_pad_lanes} must be a multiple of 128")
    kv_nb_g = tiles.kv_nbuf if tiles.kv_nbuf_g is None else tiles.kv_nbuf_g
    if tiles.w_nbuf < 2 or tiles.kv_nbuf < 2 or kv_nb_g < 2:
        raise ValueError("w_nbuf, kv_nbuf, and kv_nbuf_g must be >= 2")
    if tiles.attn_btile_s < 1 or tiles.attn_btile_g < 1:
        raise ValueError("attn_btile_s and attn_btile_g must be >= 1")
    if tiles.fast_g_sub < 0 or (
        tiles.fast_g_sub > 0 and tiles.attn_btile_g % tiles.fast_g_sub != 0
    ):
        raise ValueError(
            f"fast_g_sub={tiles.fast_g_sub} must be 0 or divide "
            f"attn_btile_g={tiles.attn_btile_g}"
        )
    for lbl, tn in (
        ("qkv_s_tn", tiles.qkv_s_tn),
        ("o_s_tn", tiles.o_s_tn),
        ("qkv_g_tn", tiles.qkv_g_tn),
        ("o_g_tn", tiles.o_g_tn),
        ("gu_tn", tiles.gu_tn),
        ("dn_tn", tiles.dn_tn),
    ):
        if tn % LANE != 0:
            raise ValueError(f"{lbl}={tn} must be a multiple of {LANE}")
    if tiles.kv_write_pos not in ("in_attn", "before_attn", "after_attn"):
        raise ValueError(f"invalid kv_write_pos={tiles.kv_write_pos!r}")
    if tiles.ar_mode == ARMode.HIER and (
        geom.tp_size not in (4, 8) or geom.hidden_size % (2 * LANE) != 0
    ):
        raise ValueError(
            f"ar_mode=hier requires tp_size in (4, 8) and H % 256 == 0, "
            f"got tp={geom.tp_size}, H={geom.hidden_size}"
        )
    if tiles.split_kv_g:
        if not geom.can_split_kv_g:
            raise ValueError(
                f"split_kv_g requires 2x-replicated global KV (nkv_g_tp=1, nh_tp<=4), "
                f"got tp={geom.tp_size}, nkv_g={geom.num_kv_heads_global}"
            )
        if not tiles.stitch_new_kv and q_len == 1:
            raise ValueError("split_kv_g requires stitch_new_kv=True")
    p_sz = pool_spec.page_size
    s_tpr = pool_spec.s_toks_per_row(geom)
    g_tpr = pool_spec.g_toks_per_row(geom)
    if pool_spec.is_hnd:
        if tiles.swa_tile_sz != LANE or tiles.glb_tile_sz != LANE:
            raise ValueError(
                f"HND layout requires swa_tile_sz=glb_tile_sz={LANE}, "
                f"got ({tiles.swa_tile_sz}, {tiles.glb_tile_sz})"
            )
        if not tiles.stitch_new_kv and q_len == 1:
            raise ValueError("HND layout requires stitch_new_kv=True")
        if tiles.hnd_wb_nbuf < 1:
            raise ValueError("hnd_wb_nbuf must be >= 1")
        s_spb = 1
        g_spb = 1
    else:
        for lbl, ts, tpr in (
            ("swa_tile_sz", tiles.swa_tile_sz, s_tpr),
            ("glb_tile_sz", tiles.glb_tile_sz, g_tpr),
        ):
            if ts <= 0 or p_sz % ts != 0 or ts % tpr != 0 or (ts // tpr) % 8 != 0:
                raise ValueError(
                    f"{lbl}={ts} must divide page_size={p_sz} with "
                    f"({lbl} // tpr={tpr}) % 8 == 0"
                )
        s_spb = (
            p_sz // (tiles.swa_tile_sz // s_tpr)
            if (tiles.split_global_kv_slots or tiles.swa_tile_sz < p_sz)
            else 1
        )
        g_spb = (
            p_sz // (tiles.glb_tile_sz // g_tpr)
            if (tiles.split_global_kv_slots or tiles.glb_tile_sz < p_sz)
            else 1
        )
    s_slots = tiles.kv_nbuf * s_spb
    g_slots = kv_nb_g * g_spb
    if tiles.attn_btile_s > s_slots:
        raise ValueError(f"attn_btile_s={tiles.attn_btile_s} > s_slots={s_slots}")
    if tiles.attn_btile_g > g_slots:
        raise ValueError(f"attn_btile_g={tiles.attn_btile_g} > g_slots={g_slots}")
    if geom.swa_per_cycle > 0:
        if geom.q_s % tiles.qkv_s_tn != 0 or geom.kv_s % tiles.qkv_s_tn != 0:
            raise ValueError(
                f"qkv_s_tn={tiles.qkv_s_tn} must divide q_s={geom.q_s} and "
                f"kv_s={geom.kv_s}"
            )
        if tiles.qkv_s_tn % (2 * geom.head_dim_sliding) != 0:
            raise ValueError(
                f"qkv_s_tn={tiles.qkv_s_tn} must be a multiple of "
                f"2*head_dim_sliding={2 * geom.head_dim_sliding}"
            )
        if geom.hidden_size % tiles.o_s_tn != 0:
            raise ValueError(f"o_s_tn={tiles.o_s_tn} must divide H={geom.hidden_size}")
    if geom.has_global:
        if geom.q_g % tiles.qkv_g_tn != 0 or geom.kv_g % tiles.qkv_g_tn != 0:
            raise ValueError(
                f"qkv_g_tn={tiles.qkv_g_tn} must divide q_g={geom.q_g} and "
                f"kv_g={geom.kv_g}"
            )
        if tiles.qkv_g_tn % geom.head_dim_global != 0:
            raise ValueError(
                f"qkv_g_tn={tiles.qkv_g_tn} must be a multiple of "
                f"head_dim_global={geom.head_dim_global}"
            )
        if geom.hidden_size % tiles.o_g_tn != 0:
            raise ValueError(f"o_g_tn={tiles.o_g_tn} must divide H={geom.hidden_size}")
    if geom.inter_tp % tiles.gu_tn != 0:
        raise ValueError(f"gu_tn={tiles.gu_tn} must divide inter_tp={geom.inter_tp}")
    if geom.hidden_size % tiles.dn_tn != 0:
        raise ValueError(f"dn_tn={tiles.dn_tn} must divide H={geom.hidden_size}")
    if tiles.cross_prefetch:
        nts = [2 * (geom.inter_tp // tiles.gu_tn), geom.hidden_size // tiles.dn_tn]
        if geom.swa_per_cycle > 0:
            nts += [geom.qkv_s_n // tiles.qkv_s_tn, geom.hidden_size // tiles.o_s_tn]
        if geom.has_global:
            nts += [
                geom.qkv_g_active_n // tiles.qkv_g_tn,
                geom.hidden_size // tiles.o_g_tn,
            ]
        if min(nts) < tiles.w_nbuf:
            raise ValueError(
                f"cross_prefetch requires every projection tile count >= "
                f"w_nbuf={tiles.w_nbuf}, got {nts}"
            )


def _qkv_s_col_order(geom: Gemma4MKGeometry, tn: int) -> list[int]:
    """Column offsets of `qkv_s` tiles: Q tiles, then interleaved (K_j, V_j)."""
    cols = list(range(0, geom.q_s, tn))
    n_kv_t = geom.kv_s // tn
    for j in range(n_kv_t):
        cols.append(geom.q_s + j * tn)
        cols.append(geom.q_s + geom.kv_s + j * tn)
    return cols


def _qkv_g_col_order(geom: Gemma4MKGeometry, tn: int) -> list[int]:
    """Column offsets of `qkv_g` active tiles: Q tiles, then K (and V if !k_eq_v)."""
    cols = list(range(0, geom.q_g, tn))
    n_kv_t = geom.kv_g // tn
    if geom.attention_k_eq_v:
        for j in range(n_kv_t):
            cols.append(geom.q_g + j * tn)
    else:
        for j in range(n_kv_t):
            cols.append(geom.q_g + j * tn)
            cols.append(geom.q_g + geom.kv_g + j * tn)
    return cols


def build_gemma4_megakernel(
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    batch_size: int,
    tiles: TileConfig,
    *,
    interpret: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Build the single-dispatch Pallas decode megakernel `(call, info)`."""
    _validate_tiles(geom, pool_spec, batch_size, tiles)

    b_sz = batch_size
    q_len = tiles.tokens_per_req
    is_mt = q_len > 1
    max_r = max_reqs_for_bucket(b_sz, q_len)
    n_reqs_cap = b_sz // q_len
    n_tail = 2 if is_mt else 1
    wpr_nhd = max(geom.s_words_per_tok, geom.g_words_per_tok)
    h_dim = geom.hidden_size
    i_tp = geom.inter_tp
    n_layers = geom.num_layers
    n_swa = geom.num_sliding_layers
    n_glb = geom.num_global_layers
    tp = geom.tp_size
    lay = geom.smalls_layout
    p_sz = pool_spec.page_size
    wpr = pool_spec.words_per_row
    wpr_v = wpr + tiles.kv_pad_lanes
    st_w = wpr_v // LANE
    max_pages = pool_spec.max_pages_per_seq
    n_pools = pool_spec.num_pools
    nbd = tiles.w_nbuf
    kv_nb_s = tiles.kv_nbuf
    kv_nb_g = tiles.kv_nbuf if tiles.kv_nbuf_g is None else tiles.kv_nbuf_g
    skip = tiles.skip
    act_mode = tiles.act_mode
    use_fp8_lhs = act_mode == ActMode.W8A8
    do_act_quant = act_mode in (ActMode.W8A8, ActMode.W8A8_BF16_LHS)
    aq_bf16 = tiles.act_quant_bf16
    lhs_dt = FP8 if use_fp8_lhs else BF16
    rc = tiles.vpu_row_chunk
    n_rc = b_sz // rc
    kv_mode = tiles.kv_write_mode
    if interpret and kv_mode == KVWriteMode.FUSED_INPLACE:
        kv_mode = KVWriteMode.FUSED_ALIAS

    is_hnd = pool_spec.is_hnd
    use_hier_ar = tp in (4, 8) and tiles.ar_mode == ARMode.HIER
    hh = h_dim // 2
    ar_n_st = (3 if tp == 4 else 4) if use_hier_ar else 0
    use_sk_g = bool(tiles.split_kv_g and geom.can_split_kv_g and n_glb > 0)
    n_bcol = (b_sz + LANE - 1) // LANE
    wb_nb = tiles.hnd_wb_nbuf
    s_wpt_all = pool_spec.s_wpt(geom)
    g_wpt_all = pool_spec.g_wpt(geom)
    s_tpr = pool_spec.s_toks_per_row(geom)
    g_tpr = pool_spec.g_toks_per_row(geom)
    s_rpp = s_wpt_all if is_hnd else p_sz // s_tpr
    g_rpp = g_wpt_all if is_hnd else p_sz // g_tpr
    ts_s = tiles.swa_tile_sz
    ts_g = tiles.glb_tile_sz
    tpp_s = p_sz // ts_s
    tpp_g = p_sz // ts_g
    s_rpt = s_wpt_all if is_hnd else ts_s // s_tpr
    g_rpt = g_wpt_all if is_hnd else ts_g // g_tpr
    s_spb = (
        1
        if is_hnd
        else (p_sz // s_rpt if (tiles.split_global_kv_slots or ts_s < p_sz) else 1)
    )
    g_spb = (
        1
        if is_hnd
        else (p_sz // g_rpt if (tiles.split_global_kv_slots or ts_g < p_sz) else 1)
    )
    s_kv_slots = kv_nb_s * s_spb
    g_kv_slots = kv_nb_g * g_spb
    max_kv_slots = max(s_kv_slots, g_kv_slots)
    do_coalesce_s = (
        tiles.coalesce_swa_boundary and (s_tpr == 1) and (not is_hnd) and (not is_mt)
    )
    stitch_kv = tiles.stitch_new_kv and (not is_mt)

    # Tile shapes & unified weight-ring bank size.
    w_shapes: list[tuple[int, int]] = [(h_dim, tiles.gu_tn), (i_tp, tiles.dn_tn)]
    if n_swa > 0:
        w_shapes += [(h_dim, tiles.qkv_s_tn), (geom.q_s, tiles.o_s_tn)]
    if n_glb > 0:
        w_shapes += [(h_dim, tiles.qkv_g_tn), (geom.q_g, tiles.o_g_tn)]
    bank_bytes = max(pool_alias.storage_size(sh, FP8) for sh in w_shapes)
    bank_rows = bank_bytes // LANE
    assert bank_rows % 32 == 0

    nt_qkv_s = geom.qkv_s_n // tiles.qkv_s_tn if n_swa > 0 else 0
    nt_qkv_g = geom.qkv_g_active_n // tiles.qkv_g_tn if n_glb > 0 else 0
    nt_o_s = h_dim // tiles.o_s_tn if n_swa > 0 else 0
    nt_o_g = h_dim // tiles.o_g_tn if n_glb > 0 else 0
    n_gu_pairs = i_tp // tiles.gu_tn
    nt_gu = 2 * n_gu_pairs
    nt_dn = h_dim // tiles.dn_tn
    qkv_s_cols = _qkv_s_col_order(geom, tiles.qkv_s_tn) if n_swa > 0 else []
    qkv_g_cols = _qkv_g_col_order(geom, tiles.qkv_g_tn) if n_glb > 0 else []

    # Per-sequence Q/O packed u32 geometry: 2 BF16 heads per u32 row.
    nh = geom.nh_tp
    n_q_pairs = nh // 2
    q_sr = round_up(n_q_pairs, 8)
    sk_rows = round_up(2 * q_len * nh, 8)

    # 1D SWA worklist bound in SMEM (+ btile slack for zero-padded tail items).
    # Global worklist items are generated on the fly into an n_slots SMEM ring
    # so SMEM stays O(max_r) even at 256K+ context (max_pages >= 1024).
    sw_pages = swa_window_pages(geom, p_sz)
    max_swa_pages_seq = (geom.sliding_window + ts_s - 1) // ts_s + 1
    max_wl_s = max(1, max_r * max_swa_pages_seq) + tiles.attn_btile_s
    stream_bt_g, bt_g_mp_pad, bt_g_nbuf, glb_groups = resolve_bt_g_plan(
        geom, pool_spec, b_sz, tiles
    )
    max_bg = max_r // BT_G_BG

    # Persistent scratch (live across sublayers/layers).
    scratch: dict[str, Any] = {
        "w_pool": pltpu.VMEM((nbd * bank_rows, LANE), U8),
        "w_sem": pltpu.SemaphoreType.DMA((nbd,)),
        "kv_sem": pltpu.SemaphoreType.DMA((max_kv_slots,)),
        "kv_new": (
            pltpu.VMEM((n_bcol, wpr, FP8_PACKING, LANE), FP8)
            if is_hnd
            else pltpu.VMEM((b_sz, FP8_PACKING, wpr), FP8)
        ),
        "kv_wr_sem": pltpu.SemaphoreType.DMA(()),
        "sm": pltpu.VMEM((2, 1, lay.width), F32),
        "sm_sem": pltpu.SemaphoreType.DMA((2,)),
        "fn": pltpu.VMEM((1, h_dim), F32),
        "io_sem": pltpu.SemaphoreType.DMA(()),
        "res": pltpu.VMEM((b_sz, h_dim), BF16),
        "xq": pltpu.VMEM((b_sz, h_dim), lhs_dt),
        "xs": pltpu.VMEM((b_sz, LANE), F32),
        "send": pltpu.VMEM((b_sz, h_dim), BF16),
        # SMEM scalar state, compact SWA worklist, and O(B + n_slots) global ring.
        "w_cur": pltpu.SMEM((1,), I32),
        "wl_cnt": pltpu.SMEM((2,), I32),  # [n_swa_items, n_glb_items]
        "s_lp0": pltpu.SMEM((max_r,), I32),
        "wl_s_bf": pltpu.SMEM((max_wl_s,), I32),  # b | (flag << 16)
        "wl_s_lp": pltpu.SMEM((max_wl_s,), I32),
        "wl_s_rs": pltpu.SMEM((max_wl_s,), I32),  # t0 | (sz_total << 16)
        "wl_s_c": pltpu.SMEM((max_wl_s,), I32),  # lp_tail | (sz_tail << 16)
        "g_npg": pltpu.SMEM((max_r,), I32),
        "g_end": pltpu.SMEM((max_r,), I32),
        "g_cur": pltpu.SMEM((2,), I32),  # [seq_b, tile_j] producer cursor
        "g_ring_bf": pltpu.SMEM((max(1, g_kv_slots),), I32),
        "g_ring_sz": pltpu.SMEM((max(1, g_kv_slots),), I32),
        "g_cfast": pltpu.SMEM((max(1, g_kv_slots // tiles.attn_btile_g),), I32),
        "kv_csem": pltpu.SemaphoreType.DMA((max(1, g_kv_slots // tiles.attn_btile_g),)),
    }
    if is_hnd and is_mt:
        scratch["kv_new_r"] = pltpu.VMEM((b_sz, FP8_PACKING, wpr_nhd), FP8)
    if is_hnd and kv_mode != KVWriteMode.SPLIT:
        scratch["kv_wb"] = pltpu.VMEM((wb_nb, wpr, FP8_PACKING, LANE), FP8)
        scratch["kv_wb_sem"] = pltpu.SemaphoreType.DMA((wb_nb,))
        if is_mt:
            scratch["wb_cnt"] = pltpu.SMEM((1,), I32)
    if use_sk_g:
        scratch["g_j0"] = pltpu.SMEM((max_r,), I32)
        scratch["sk_q_recv"] = pltpu.VMEM(
            (geom.head_dim_global // LANE, b_sz, q_sr, LANE), U32
        )
        scratch["sk_o_send"] = pltpu.VMEM(
            (max_r, sk_rows, geom.head_dim_global + LANE), F32
        )
        scratch["sk_o_recv"] = pltpu.VMEM(
            (max_r, sk_rows, geom.head_dim_global + LANE), F32
        )
        scratch["sk_ssem"] = pltpu.SemaphoreType.DMA((2,))
        scratch["sk_rsem"] = pltpu.SemaphoreType.DMA((2,))
    if stream_bt_g:
        scratch["bt_g_win"] = pltpu.SMEM((bt_g_nbuf, BT_G_BG, bt_g_mp_pad), I32)
        scratch["bt_g_sem"] = pltpu.SemaphoreType.DMA((bt_g_nbuf,))
        scratch["bt_g_cur"] = pltpu.SMEM((1,), I32)
    if tp > 1:
        if use_hier_ar:
            scratch["recv"] = pltpu.VMEM((2, ar_n_st, b_sz, hh), BF16)
            scratch["ar_tmp"] = pltpu.VMEM((b_sz, hh), BF16)
            scratch["ar_ssem"] = pltpu.SemaphoreType.DMA((2, ar_n_st))
            scratch["ar_rsem"] = pltpu.SemaphoreType.DMA((2, ar_n_st))
        else:
            scratch["recv"] = pltpu.VMEM((2, tp - 1, b_sz, h_dim), BF16)
            scratch["ar_ssem"] = pltpu.SemaphoreType.DMA((2, tp - 1))
            scratch["ar_rsem"] = pltpu.SemaphoreType.DMA((2, tp - 1))

    # Estimate persistent + peak scoped VMEM and SMEM bytes.
    vmem_persist = 0
    vmem_breakdown: dict[str, int] = {}
    for k, sp in scratch.items():
        if sp.memory_space == pltpu.MemorySpace.VMEM:
            if k in ("kv_new", "kv_new_r", "kv_wb"):
                nb_k = math.prod(sp.shape)
            elif k in ("sm", "fn"):
                nb_k = math.prod(sp.shape) * 4
            else:
                nb_k = pool_alias.storage_size(sp.shape, sp.dtype)
            vmem_breakdown[k] = nb_k
            vmem_persist += nb_k
    smem_est = estimate_smem_bytes(geom, pool_spec, b_sz, tiles)

    s_kv_b = (
        kv_nb_s * s_wpt_all * FP8_PACKING * LANE
        if is_hnd
        else kv_nb_s * p_sz * FP8_PACKING * wpr_v
    )
    g_kv_b = (
        kv_nb_g * g_wpt_all * FP8_PACKING * LANE
        if is_hnd
        else kv_nb_g * p_sz * FP8_PACKING * wpr_v
    )
    need_row_kv = (not is_hnd) or is_mt
    swa_scope_b = (
        s_kv_b
        + pool_alias.storage_size(
            (geom.head_dim_sliding // LANE, b_sz, q_sr, LANE), U32
        )
        + (pool_alias.storage_size((b_sz, tiles.qkv_s_tn), FP8) if need_row_kv else 0)
        if n_swa > 0
        else 0
    )
    glb_scope_b = (
        g_kv_b
        + pool_alias.storage_size((geom.head_dim_global // LANE, b_sz, q_sr, LANE), U32)
        + (
            0
            if (geom.attention_k_eq_v or not need_row_kv)
            else pool_alias.storage_size((b_sz, tiles.qkv_g_tn), FP8)
        )
        if n_glb > 0
        else 0
    )
    mlp_scope_b = pool_alias.storage_size((b_sz, i_tp), BF16) + (
        pool_alias.storage_size((b_sz, i_tp), lhs_dt) if do_act_quant else 0
    )
    vmem_breakdown["scope_swa"] = swa_scope_b
    vmem_breakdown["scope_glb"] = glb_scope_b
    vmem_breakdown["scope_mlp"] = mlp_scope_b
    vmem_est = vmem_persist + max(swa_scope_b, glb_scope_b, mlp_scope_b)

    s_names = list(scratch.keys())
    has_kv_sc = pool_spec.has_kv_scales
    exp_fn = jnp.exp2 if tiles.use_exp2 else jnp.exp
    log_fn = jnp.log2 if tiles.use_exp2 else jnp.log
    scale_mult = LOG2E if tiles.use_exp2 else 1.0

    def sc(name: str, level: int = 1):
        return (
            jax.named_scope(name) if tiles.scopes >= level else contextlib.nullcontext()
        )

    def _col_of(cols: list[int], t: Any) -> Any:
        if isinstance(t, int):
            return cols[t]
        return bswitch(t, [lambda c=c: jnp.int32(c) for c in cols])

    def _for_rows(body_fn: Any) -> None:
        if n_rc == 1:
            body_fn(0)
        else:
            lax.fori_loop(0, n_rc, lambda ri, _: (body_fn(_mo(ri * rc, rc)), 0)[1], 0)

    def kernel(*refs: Any) -> None:
        hidden_ref = refs[0]
        seq_lens_ref = refs[1]
        num_reqs_ref = refs[2]
        bt_swa_ref = refs[3]  # 1D flat SMEM (G * B * sw_pages,)
        bt_tail_ref = refs[4]  # 1D flat SMEM (G * B,)
        bt_g_ref = refs[5]  # SMEM (n_gg*B*mp,) or HBM (n_gg*max_bg, 8, mp_pad)
        lmeta_ref = refs[6]  # 1D flat SMEM (3 * L,): pool, grp, glb_grp_ord
        kv_sc_ref = refs[7]  # 1D flat SMEM (2 * L,)
        rope_s_ref = refs[8]
        rope_g_ref = refs[9]
        smalls_ref = refs[10]
        fn_ref = refs[11]
        qkv_s_refs = refs[12]
        o_s_refs = refs[13]
        qkv_g_refs = refs[14]
        o_g_refs = refs[15]
        gu_refs = refs[16]
        dn_refs = refs[17]
        pool_in_refs = refs[18]
        idx = 19

        out_ref = refs[idx]
        idx += 1
        kv_s_out_ref = None
        kv_g_out_ref = None
        if kv_mode == KVWriteMode.FUSED_ALIAS:
            pool_out_refs = refs[idx]
            idx += 1
        elif kv_mode == KVWriteMode.SPLIT:
            pool_out_refs = None
            if n_swa > 0:
                kv_s_out_ref = refs[idx]
                idx += 1
            if n_glb > 0:
                kv_g_out_ref = refs[idx]
                idx += 1
        else:
            pool_out_refs = pool_in_refs

        scr = dict(zip(s_names, refs[idx:], strict=True))
        me = lax.axis_index(TP_AXIS_NAME).astype(I32) if tp > 1 else jnp.int32(0)
        n_reqs = jnp.clip(num_reqs_ref[0], 0, n_reqs_cap)

        def bt_get_s(grp: Any, b: Any, pg: Any) -> Any:
            return bt_swa_ref[(grp * max_r + b) * sw_pages + (pg - scr["s_lp0"][b])]

        def bt_get_tail(grp: Any, b: Any, which: Any = 0) -> Any:
            if n_tail == 1:
                return bt_tail_ref[grp * max_r + b]
            return bt_tail_ref[(grp * max_r + b) * n_tail + which]

        def bt_ensure_g(gg: Any, b: Any) -> None:
            # Called for every live global item (even sz_d == 0) so bg visits
            # 0, 1, ..., n_bg - 1 monotonically with zero skipped chunks.
            bg = b >> 3
            cur = scr["bt_g_cur"][0]

            @pl.when(bg != cur)
            def _adv():
                sl = lax.rem(bg, bt_g_nbuf)
                pltpu.make_async_copy(
                    bt_g_ref.at[0],
                    scr["bt_g_win"].at[sl],
                    scr["bt_g_sem"].at[sl],
                ).wait()
                if bt_g_nbuf < max_bg:
                    n_bg = lax.div(n_reqs + BT_G_BG - 1, BT_G_BG)
                    nxt = cur + jnp.int32(bt_g_nbuf)

                    @pl.when(jnp.logical_and(cur >= 0, nxt < n_bg))
                    def _pf():
                        nsl = lax.rem(nxt, bt_g_nbuf)
                        pltpu.make_async_copy(
                            bt_g_ref.at[gg * max_bg + nxt],
                            scr["bt_g_win"].at[nsl],
                            scr["bt_g_sem"].at[nsl],
                        ).start()

                scr["bt_g_cur"][0] = bg

        def bt_get_g(gg: Any, b: Any, pg: Any) -> Any:
            if stream_bt_g:
                return scr["bt_g_win"][
                    lax.rem(b >> 3, bt_g_nbuf), b & jnp.int32(BT_G_BG - 1), pg
                ]
            return bt_g_ref[(gg * max_r + b) * max_pages + pg]

        # ---- Weight-ring helpers ----
        w_pool = scr["w_pool"]
        w_sem = scr["w_sem"]

        def w_view(bank: Any, k: int, tn: int) -> Any:
            t_rows = (k * tn) // LANE
            off = _mo(bank * bank_rows, bank_rows)
            return pool_alias.view(w_pool.at[pl.ds(off, t_rows)], (k, tn), FP8)

        def w_start_list(
            ref_list: tuple[Any, ...],
            l_ord: Any,
            col: Any,
            k: int,
            tn: int,
            bank: Any,
        ) -> None:
            if "dense" in skip:
                return
            c_al = _mo(col, LANE)
            dst = w_view(bank, k, tn)
            sem = w_sem.at[bank]
            bswitch(
                l_ord,
                [
                    lambda r=r: pltpu.make_async_copy(
                        r.at[:, pl.ds(c_al, tn)], dst, sem
                    ).start()
                    for r in ref_list
                ],
            )

        def w_wait(ref0: Any, k: int, tn: int, bank: Any) -> Any:
            dst = w_view(bank, k, tn)
            if "dense" not in skip:
                pltpu.make_async_copy(
                    ref0.at[:, pl.ds(0, tn)], dst, w_sem.at[bank]
                ).wait()
            return dst

        def start_qkv_tile(l_idx: Any, t: Any, bank: Any) -> None:
            if n_glb == 0:
                w_start_list(
                    qkv_s_refs,
                    l_idx,
                    _col_of(qkv_s_cols, t),
                    h_dim,
                    tiles.qkv_s_tn,
                    bank,
                )
            elif n_swa == 0:
                w_start_list(
                    qkv_g_refs,
                    l_idx,
                    _col_of(qkv_g_cols, t),
                    h_dim,
                    tiles.qkv_g_tn,
                    bank,
                )
            else:
                cyc = lax.div(l_idx, geom.cycle_len)
                rem = lax.rem(l_idx, geom.cycle_len)
                lax.cond(
                    rem == geom.swa_per_cycle,
                    lambda: w_start_list(
                        qkv_g_refs,
                        cyc,
                        _col_of(qkv_g_cols, t),
                        h_dim,
                        tiles.qkv_g_tn,
                        bank,
                    ),
                    lambda: w_start_list(
                        qkv_s_refs,
                        cyc * geom.swa_per_cycle + rem,
                        _col_of(qkv_s_cols, t),
                        h_dim,
                        tiles.qkv_s_tn,
                        bank,
                    ),
                )

        def start_gu_tile(l_idx: Any, t: Any, bank: Any) -> None:
            if isinstance(t, int):
                j, is_up = divmod(t, 2)
                col: Any = (i_tp if is_up else 0) + j * tiles.gu_tn
            else:
                col = lax.rem(t, 2) * i_tp + lax.div(t, 2) * tiles.gu_tn
            w_start_list(gu_refs, l_idx, col, h_dim, tiles.gu_tn, bank)

        def start_dn_tile(l_idx: Any, t: Any, bank: Any) -> None:
            w_start_list(dn_refs, l_idx, t * tiles.dn_tn, i_tp, tiles.dn_tn, bank)

        def sm_slice(slot: Any, off: Any, width: int) -> jax.Array:
            return scr["sm"][slot, :, pl.ds(_mo(off, LANE), width)]

        def mm_scaled(
            x_val: jax.Array,
            w_val: jax.Array,
            w_s: jax.Array,
            x_s_128: jax.Array | None,
        ) -> jax.Array:
            y = lax.dot_general(x_val, w_val, NN, preferred_element_type=F32)
            if x_s_128 is not None:
                y = y * broadcast_minor(x_s_128, y.shape)
            return (y * w_s).astype(BF16)

        # ---- Norm + optional dynamic per-row FP8 quant (fori row-chunked) ----
        def norm_and_quant_res(slot: Any, norm_off: int) -> None:
            w_n = sm_slice(slot, norm_off, h_dim)

            def _row(r0: Any) -> None:
                rs = pl.ds(r0, rc)
                xf = scr["res"][rs, :].astype(F32)
                inv = lax.rsqrt(
                    jnp.mean(xf * xf, axis=-1, keepdims=True)
                    + jnp.float32(geom.rms_norm_eps)
                )
                yn = (xf * inv * w_n).astype(BF16)
                if do_act_quant:
                    amax = jnp.max(jnp.abs(yn), axis=-1, keepdims=True).astype(F32)
                    sc_v = amax * jnp.float32(INV_FP8_MAX)
                    sc_v = jnp.where(sc_v == 0.0, jnp.float32(1.0), sc_v)
                    inv_s = jnp.float32(1.0) / sc_v
                    yq = _quant_fp8_scaled(yn, inv_s, aq_bf16)
                    scr["xq"][rs, :] = yq if use_fp8_lhs else yq.astype(BF16)
                    scr["xs"][rs, :] = jnp.broadcast_to(sc_v, (rc, LANE))
                else:
                    scr["xq"][rs, :] = yn

            _for_rows(_row)

        # ---- TP remote-DMA all-reduce helpers (direct or hierarchical) ----
        is_odd_me = (me & jnp.int32(1)) != 0
        my_c = _mo(jnp.where(is_odd_me, jnp.int32(hh), jnp.int32(0)), LANE)
        ot_c = _mo(jnp.where(is_odd_me, jnp.int32(0), jnp.int32(hh)), LANE)

        def _can_pipe_ar(width: int) -> bool:
            return tiles.pipe_ar and ((not use_hier_ar) or (hh % width == 0))

        def ar_desc(ar_slot: int, off: int) -> Any:
            return pltpu.make_async_remote_copy(
                src_ref=scr["send"],
                dst_ref=scr["recv"].at[ar_slot, off - 1],
                send_sem=scr["ar_ssem"].at[ar_slot, off - 1],
                recv_sem=scr["ar_rsem"].at[ar_slot, off - 1],
                device_id={TP_AXIS_NAME: me ^ off},
            )

        def _h_desc(ar_slot: int, st: int, src: Any, peer: Any) -> Any:
            return pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=scr["recv"].at[ar_slot, st],
                send_sem=scr["ar_ssem"].at[ar_slot, st],
                recv_sem=scr["ar_rsem"].at[ar_slot, st],
                device_id={TP_AXIS_NAME: peer},
            )

        def _h_add(a_ref: Any, b_ref: Any, d_ref: Any) -> None:
            def _r(r0: Any) -> None:
                rs = pl.ds(r0, rc)
                d_ref[rs, :] = (
                    a_ref[rs, :].astype(F32) + b_ref[rs, :].astype(F32)
                ).astype(BF16)

            _for_rows(_r)

        def _h_copy(a_ref: Any, d_ref: Any) -> None:
            def _r(r0: Any) -> None:
                rs = pl.ds(r0, rc)
                d_ref[rs, :] = a_ref[rs, :]

            _for_rows(_r)

        def ar_start_tile(ar_slot: int, col: Any, width: int) -> None:
            if tp <= 1 or "comm" in skip:
                return
            if use_hier_ar:
                # Caller checks _can_pipe_ar(width), so tile sits inside one H/2.
                @pl.when((col >= hh) != is_odd_me)
                def _hs():
                    pltpu.make_async_remote_copy(
                        src_ref=scr["send"].at[:, pl.ds(_mo(col, LANE), width)],
                        dst_ref=scr["recv"].at[
                            ar_slot, 0, :, pl.ds(_mo(col - ot_c, LANE), width)
                        ],
                        send_sem=scr["ar_ssem"].at[ar_slot, 0],
                        recv_sem=scr["ar_rsem"].at[ar_slot, 0],
                        device_id={TP_AXIS_NAME: me ^ 1},
                    ).start()

                return
            cs = pl.ds(_mo(col, LANE), width)
            for off in range(1, tp):
                pltpu.make_async_remote_copy(
                    src_ref=scr["send"].at[:, cs],
                    dst_ref=scr["recv"].at[ar_slot, off - 1, :, cs],
                    send_sem=scr["ar_ssem"].at[ar_slot, off - 1],
                    recv_sem=scr["ar_rsem"].at[ar_slot, off - 1],
                    device_id={TP_AXIS_NAME: me ^ off},
                ).start()

        def ar_start(ar_slot: int) -> None:
            if tp <= 1 or "comm" in skip:
                return
            if use_hier_ar:
                _h_desc(ar_slot, 0, scr["send"].at[:, pl.ds(ot_c, hh)], me ^ 1).start()
                return
            for off in range(1, tp):
                ar_desc(ar_slot, off).start()

        def ar_wait_recv(ar_slot: int) -> None:
            if tp <= 1 or "comm" in skip:
                return
            if not use_hier_ar:
                for off in range(1, tp):
                    ar_desc(ar_slot, off).wait_recv()
                return
            # Hierarchical D2D-RS (H/2) -> ICI XOR -> D2D-AG (H/2).
            # At TP=8 (2x2 chips), core 0 runs X->Y while core 1 runs Y->X so
            # both ICI links run concurrently; every column uses one canonical
            # reduction order across all ranks (bit-identical output).
            my_ref = scr["send"].at[:, pl.ds(my_c, hh)]
            ot_ref = scr["send"].at[:, pl.ds(ot_c, hh)]
            tmp_ref = scr["ar_tmp"]
            cp0 = _h_desc(ar_slot, 0, ot_ref, me ^ 1)
            cp0.wait_recv()
            _h_add(my_ref, scr["recv"].at[ar_slot, 0], tmp_ref)
            x1, x2 = tiles.ar_ici_xors
            p1 = (me ^ 2) if tp == 4 else jnp.where(is_odd_me, me ^ x2, me ^ x1)
            cp1 = _h_desc(ar_slot, 1, tmp_ref, p1)
            cp1.start()
            cp1.wait_recv()
            _h_add(tmp_ref, scr["recv"].at[ar_slot, 1], my_ref)
            if tp == 4:
                cp2 = _h_desc(ar_slot, 2, my_ref, me ^ 1)
                cp2.start()
                cp1.wait_send()
                cp0.wait_send()
                cp2.wait_recv()
                _h_copy(scr["recv"].at[ar_slot, 2], ot_ref)
            else:
                p2 = jnp.where(is_odd_me, me ^ x1, me ^ x2)
                cp2 = _h_desc(ar_slot, 2, my_ref, p2)
                cp2.start()
                cp1.wait_send()
                cp2.wait_recv()
                _h_add(my_ref, scr["recv"].at[ar_slot, 2], tmp_ref)
                cp3 = _h_desc(ar_slot, 3, tmp_ref, me ^ 1)
                cp3.start()
                cp2.wait_send()
                _h_copy(tmp_ref, my_ref)
                cp0.wait_send()
                cp3.wait_recv()
                _h_copy(scr["recv"].at[ar_slot, 3], ot_ref)

        def ar_wait_send(ar_slot: int) -> None:
            if tp <= 1 or "comm" in skip:
                return
            if use_hier_ar:
                if tp == 4:
                    _h_desc(
                        ar_slot, 2, scr["send"].at[:, pl.ds(my_c, hh)], me ^ 1
                    ).wait_send()
                else:
                    _h_desc(ar_slot, 3, scr["ar_tmp"], me ^ 1).wait_send()
                return
            for off in range(1, tp):
                ar_desc(ar_slot, off).wait_send()

        def ar_reduce_post_norm_res(
            ar_slot: int,
            sm_slot: Any,
            post_off: int,
            *,
            next_pre_off: int | None = None,
            next_pre_slot: Any | None = None,
            apply_layer_scalar: bool = False,
        ) -> None:
            w_post = sm_slice(sm_slot, post_off, h_dim)
            pre_sl = sm_slot if next_pre_slot is None else next_pre_slot
            w_pre = (
                sm_slice(pre_sl, next_pre_off, h_dim)
                if next_pre_off is not None
                else None
            )
            l_sc = (
                sm_slice(sm_slot, lay.scalars, LANE)[:, 0:1].astype(BF16)
                if apply_layer_scalar
                else None
            )

            def _row(r0: Any) -> None:
                rs = pl.ds(r0, rc)
                if tp > 1 and "comm" not in skip and not use_hier_ar:
                    # Commutative XOR binary tree: bit-identical on every rank.
                    vals = [scr["send"][rs, :].astype(F32)] + [
                        scr["recv"][ar_slot, off - 1, rs, :].astype(F32)
                        for off in range(1, tp)
                    ]
                    while len(vals) > 1:
                        vals = [vals[i] + vals[i + 1] for i in range(0, len(vals), 2)]
                    h_bf = vals[0].astype(BF16)
                else:
                    h_bf = scr["send"][rs, :]
                hf = h_bf.astype(F32)
                inv = lax.rsqrt(
                    jnp.mean(hf * hf, axis=-1, keepdims=True)
                    + jnp.float32(geom.rms_norm_eps)
                )
                pn = (hf * inv * w_post).astype(BF16)
                new_res = (pn + scr["res"][rs, :]).astype(BF16)
                if l_sc is not None:
                    new_res = (new_res * l_sc).astype(BF16)
                scr["res"][rs, :] = new_res
                if w_pre is not None:
                    rf = new_res.astype(F32)
                    inv2 = lax.rsqrt(
                        jnp.mean(rf * rf, axis=-1, keepdims=True)
                        + jnp.float32(geom.rms_norm_eps)
                    )
                    yn = (rf * inv2 * w_pre).astype(BF16)
                    if do_act_quant:
                        amax = jnp.max(jnp.abs(yn), axis=-1, keepdims=True).astype(F32)
                        sc_v = amax * jnp.float32(INV_FP8_MAX)
                        sc_v = jnp.where(sc_v == 0.0, jnp.float32(1.0), sc_v)
                        yq = _quant_fp8_scaled(yn, jnp.float32(1.0) / sc_v, aq_bf16)
                        scr["xq"][rs, :] = yq if use_fp8_lhs else yq.astype(BF16)
                        scr["xs"][rs, :] = jnp.broadcast_to(sc_v, (rc, LANE))
                    else:
                        scr["xq"][rs, :] = yn

            _for_rows(_row)

        # ---- Build SWA and Global 1D worklists once in prologue ----
        def build_worklists() -> None:
            # With stitch_kv=True, the worklist covers [t_start, slen) so the
            # last tile of each sequence reserves 1 slot for kv_new[b]; stored
            # sz is always sz_dma (cached HBM tokens to DMA), and sz_attn =
            # sz_dma + (1 if is_last else 0).
            if n_swa > 0:
                sw = geom.sliding_window

                def swa_seq(b, cnt):
                    slen = jnp.maximum(seq_lens_ref[b], q_len)
                    pos0 = slen - q_len
                    end = slen if stitch_kv else pos0
                    t_start = jnp.maximum(0, (pos0 + 1 if is_mt else slen) - sw)
                    scr["s_lp0"][b] = lax.div(t_start, p_sz)
                    lt0 = lax.div(t_start, ts_s)
                    lt1 = lax.div(end + ts_s - 1, ts_s)
                    n_pg = jnp.maximum(lt1 - lt0, 0)

                    def emit_empty(c):
                        scr["wl_s_bf"][c] = b | (jnp.int32(3) << 16)
                        scr["wl_s_lp"][c] = jnp.int32(0)
                        scr["wl_s_rs"][c] = jnp.int32(0)
                        scr["wl_s_c"][c] = jnp.int32(0)
                        return c + 1

                    def emit_plain(c):
                        def put(j, _):
                            lt = lt0 + j
                            pg_lo = lt * ts_s
                            lo = jnp.maximum(t_start, pg_lo)
                            hi = jnp.minimum(end, pg_lo + ts_s)
                            t0 = lo - pg_lo
                            is_l = j == n_pg - 1
                            sz_d = hi - lo
                            if stitch_kv:
                                sz_d = sz_d - jnp.where(is_l, 1, 0)
                            fl = jnp.where(j == 0, 1, 0) | jnp.where(is_l, 2, 0)
                            scr["wl_s_bf"][c + j] = b | (fl.astype(I32) << 16)
                            scr["wl_s_lp"][c + j] = lt
                            scr["wl_s_rs"][c + j] = t0 | (sz_d << 16)
                            scr["wl_s_c"][c + j] = jnp.int32(0)
                            return 0

                        lax.fori_loop(0, n_pg, put, 0)
                        return c + n_pg

                    def emit_coalesced(c):
                        # Emit full interior tiles lt0+1..lt1-2, then merge the
                        # two partial boundary tiles (lt0, lt1-1) into one slot.
                        n_mid = n_pg - 2

                        def put_mid(j, _):
                            fl = jnp.where(j == 0, jnp.int32(1), jnp.int32(0))
                            scr["wl_s_bf"][c + j] = b | (fl << 16)
                            scr["wl_s_lp"][c + j] = lt0 + 1 + j
                            scr["wl_s_rs"][c + j] = jnp.int32(ts_s << 16)
                            scr["wl_s_c"][c + j] = jnp.int32(0)
                            return 0

                        lax.fori_loop(0, n_mid, put_mid, 0)
                        t0_f = t_start - lt0 * ts_s
                        sz_f = ts_s - t0_f
                        lt_l = lt1 - 1
                        sz_l = end - lt_l * ts_s
                        sz_l_d = (sz_l - 1) if stitch_kv else sz_l
                        fl_l = jnp.where(n_mid == 0, jnp.int32(3), jnp.int32(2))
                        scr["wl_s_bf"][c + n_mid] = b | (fl_l << 16)
                        scr["wl_s_lp"][c + n_mid] = lt0
                        scr["wl_s_rs"][c + n_mid] = t0_f | ((sz_f + sz_l_d) << 16)
                        scr["wl_s_c"][c + n_mid] = lt_l | (sz_l_d << 16)
                        return c + n_mid + 1

                    def emit_nonempty(c):
                        if not do_coalesce_s:
                            return emit_plain(c)
                        sz_f = (lt0 + 1) * ts_s - t_start
                        sz_l = end - (lt1 - 1) * ts_s
                        can = jnp.logical_and(n_pg >= 2, sz_f + sz_l <= ts_s)
                        return lax.cond(can, emit_coalesced, emit_plain, c)

                    if stitch_kv:
                        return emit_nonempty(cnt)
                    return lax.cond(n_pg == 0, emit_empty, emit_nonempty, cnt)

                ns = lax.fori_loop(0, n_reqs, swa_seq, jnp.int32(0))
                scr["wl_cnt"][0] = ns
                for k_i in range(tiles.attn_btile_s):
                    scr["wl_s_bf"][ns + k_i] = jnp.int32(0)
                    scr["wl_s_lp"][ns + k_i] = jnp.int32(0)
                    scr["wl_s_rs"][ns + k_i] = jnp.int32(0)
                    scr["wl_s_c"][ns + k_i] = jnp.int32(0)
            else:
                scr["wl_cnt"][0] = jnp.int32(0)

            if n_glb > 0:

                def glb_seq(b, cnt):
                    slen = jnp.maximum(seq_lens_ref[b], q_len)
                    end = slen if stitch_kv else (slen - q_len)
                    n_tot = jnp.maximum(lax.div(end + ts_g - 1, ts_g), jnp.int32(1))
                    if use_sk_g:
                        # Split [0, n_tot) across sibling pair (me, me ^ 1):
                        # even reads [0, mid) (full cached pages; 1 dummy if 0),
                        # odd reads [mid, n_tot) (includes tail page with pos).
                        mid = n_tot >> 1
                        j0 = jnp.where(is_odd_me, mid, jnp.int32(0))
                        n_pg = jnp.where(
                            is_odd_me, n_tot - mid, jnp.maximum(mid, jnp.int32(1))
                        )
                        end_l = jnp.where(is_odd_me, end - mid * ts_g, mid * ts_g)
                        scr["g_j0"][b] = j0
                        scr["g_npg"][b] = n_pg
                        scr["g_end"][b] = end_l
                        return cnt + n_pg
                    scr["g_npg"][b] = n_tot
                    scr["g_end"][b] = end
                    return cnt + n_tot

                ng = lax.fori_loop(0, n_reqs, glb_seq, jnp.int32(0))
                scr["wl_cnt"][1] = ng
            else:
                scr["wl_cnt"][1] = jnp.int32(0)

        # ---- Q/O strided transpose helpers ----
        def store_q_pair(
            q_u32: Any, pair_idx: Any, q0: jax.Array, q1: jax.Array, hd: int
        ) -> None:
            packed = layout_util.pack_heads([q0, q1])  # [B, hd] u32
            for j in range(hd // LANE):
                flat = q_u32.at[j].reshape(b_sz * q_sr, LANE)
                flat[pl.ds(pair_idx, b_sz, stride=q_sr), :] = packed[
                    :, j * LANE : (j + 1) * LANE
                ]

        def load_q_seq(q_u32: Any, b: Any, hd: int) -> jax.Array:
            u = jnp.concatenate([q_u32[j, b] for j in range(hd // LANE)], axis=-1)
            return pltpu.bitcast(u, BF16)

        def store_o_seq(q_u32: Any, b: Any, o_bf16: jax.Array, hd: int) -> None:
            if nh < 2 * q_sr:
                o_bf16 = jnp.concatenate(
                    [o_bf16, jnp.zeros((2 * q_sr - nh, hd), BF16)], axis=0
                )
            u = pltpu.bitcast(o_bf16, U32)  # [q_sr, hd]
            for j in range(hd // LANE):
                q_u32[j, b] = u[:, j * LANE : (j + 1) * LANE]

        def unpack_o_to_ao_q(q_u32: Any, ao_q: Any, hd: int) -> None:
            hc = hd // LANE
            if not do_act_quant:
                for p in range(n_q_pairs):
                    u = jnp.concatenate(
                        [
                            q_u32.at[j].reshape(b_sz * q_sr, LANE)[
                                pl.ds(p, b_sz, stride=q_sr), :
                            ]
                            for j in range(hc)
                        ],
                        axis=-1,
                    )
                    h0, h1 = layout_util.unpack_heads(u, BF16)
                    c0 = 2 * p * hd
                    ao_q[:, c0 : c0 + hd] = h0
                    ao_q[:, c0 + hd : c0 + 2 * hd] = h1
                return

            def _row(r0: Any) -> None:
                rs = pl.ds(r0, rc)
                base = r0 * q_sr
                amax = jnp.zeros((rc, 1), F32)
                for p in range(n_q_pairs):
                    u = jnp.concatenate(
                        [
                            q_u32.at[j].reshape(b_sz * q_sr, LANE)[
                                pl.ds(base + p, rc, stride=q_sr), :
                            ]
                            for j in range(hc)
                        ],
                        axis=-1,
                    )
                    h0, h1 = layout_util.unpack_heads(u, BF16)
                    m0 = jnp.max(jnp.abs(h0), axis=-1, keepdims=True).astype(F32)
                    m1 = jnp.max(jnp.abs(h1), axis=-1, keepdims=True).astype(F32)
                    amax = jnp.maximum(amax, jnp.maximum(m0, m1))
                sc_v = amax * jnp.float32(INV_FP8_MAX)
                sc_v = jnp.where(sc_v == 0.0, jnp.float32(1.0), sc_v)
                inv_s = jnp.float32(1.0) / sc_v
                scr["xs"][rs, :] = jnp.broadcast_to(sc_v, (rc, LANE))
                for p in range(n_q_pairs):
                    u = jnp.concatenate(
                        [
                            q_u32.at[j].reshape(b_sz * q_sr, LANE)[
                                pl.ds(base + p, rc, stride=q_sr), :
                            ]
                            for j in range(hc)
                        ],
                        axis=-1,
                    )
                    h0, h1 = layout_util.unpack_heads(u, BF16)
                    q0 = _quant_fp8_scaled(h0, inv_s, aq_bf16)
                    q1 = _quant_fp8_scaled(h1, inv_s, aq_bf16)
                    c0 = 2 * p * hd
                    ao_q[rs, c0 : c0 + hd] = q0 if use_fp8_lhs else q0.astype(BF16)
                    ao_q[rs, c0 + hd : c0 + 2 * hd] = (
                        q1 if use_fp8_lhs else q1.astype(BF16)
                    )

            _for_rows(_row)

        # ---- Shared attention sublayer (parameterized for SWA vs Global) ----
        def run_attn_sublayer(
            l_idx: Any, sub_ord: Any, sm_slot: Any, *, is_global: bool
        ) -> None:
            hd = geom.head_dim_global if is_global else geom.head_dim_sliding
            hc = hd // LANE
            pd = hd // FP8_PACKING
            nkv = geom.nkv_g_tp if is_global else geom.nkv_s_tp
            g_rep = geom.g_g if is_global else geom.g_s
            do_sk = is_global and use_sk_g
            g_rep_base = 2 * g_rep if do_sk else g_rep
            g_rep_eff = q_len * g_rep_base
            n_packs = geom.g_kv_packs if is_global else geom.s_kv_packs
            wpt = g_wpt_all if is_global else s_wpt_all
            wpt_r = geom.g_words_per_tok if is_global else geom.s_words_per_tok
            kn_row_ref = scr["kv_new_r"] if (is_hnd and is_mt) else scr["kv_new"]
            wpt_c = wpt // LANE
            tpr = g_tpr if is_global else s_tpr
            rpp = g_rpp if is_global else s_rpp
            ts = ts_g if is_global else ts_s
            tpp = tpp_g if is_global else tpp_s
            rpt = g_rpt if is_global else s_rpt
            t_scale = (
                pool_spec.global_table_scale if is_global else pool_spec.swa_table_scale
            )
            q_dim = geom.q_g if is_global else geom.q_s
            qkv_tn = tiles.qkv_g_tn if is_global else tiles.qkv_s_tn
            nt_qkv = nt_qkv_g if is_global else nt_qkv_s
            qkv_cols = qkv_g_cols if is_global else qkv_s_cols
            qkv_refs = qkv_g_refs if is_global else qkv_s_refs
            o_tn = tiles.o_g_tn if is_global else tiles.o_s_tn
            nt_o = nt_o_g if is_global else nt_o_s
            o_refs = o_g_refs if is_global else o_s_refs
            k_eq_v = is_global and geom.attention_k_eq_v
            rope_ref = rope_g_ref if is_global else rope_s_ref
            kv_nb_l = kv_nb_g if is_global else kv_nb_s
            n_slots = g_kv_slots if is_global else s_kv_slots
            slots_per_buf = n_slots // kv_nb_l
            btile = tiles.attn_btile_g if is_global else tiles.attn_btile_s
            use_coal = (not is_global) and do_coalesce_s
            n_items = scr["wl_cnt"][1 if is_global else 0]
            p_idx = lmeta_ref[3 * l_idx]
            grp = lmeta_ref[3 * l_idx + 1]
            gg_idx = lmeta_ref[3 * l_idx + 2]
            k_sc = kv_sc_ref[2 * l_idx] if has_kv_sc else jnp.float32(1.0)
            v_sc = kv_sc_ref[2 * l_idx + 1] if has_kv_sc else jnp.float32(1.0)
            inv_k_sc = (jnp.float32(1.0) / k_sc) if has_kv_sc else None
            inv_v_sc = (jnp.float32(1.0) / v_sc) if has_kv_sc else None
            qk_scale = jnp.float32(geom.sm_scale * scale_mult) * (
                k_sc if has_kv_sc else jnp.float32(1.0)
            )
            kv_sem = scr["kv_sem"]
            mask_kv = tiles.mask_invalid_kv
            # SWA with tpr > 1 (e.g. TP=8 NHD) or HND (full 128-lane DMA) can
            # bring pre-window lanes (t0 > 0) into VMEM, so zero-mask V there.
            # HND global pages are always full except the tail page, whose
            # lanes > off are zeroed by stitch_and_wb_hnd.
            if is_hnd:
                # HND zeroes tail lanes > off in stitch_and_wb_hnd and SWA
                # pre-window lanes < t0 in _zt0, so V needs no per-tile mask.
                need_v_mask = mask_kv
                exact_tpr2 = False
            else:
                need_v_mask = mask_kv or (tpr > 2) or ((not is_global) and tpr > 1)
                exact_tpr2 = (not need_v_mask) and (tpr == 2)
            use_fast_g = (
                is_global
                and tiles.fast_glb_attn
                and (n_slots % btile == 0)
                and (tpp == 1)
                and (not need_v_mask)
                and (
                    is_hnd
                    or (btile % slots_per_buf == 0 and slots_per_buf * rpt == p_sz)
                )
            )
            n_chunks = max(1, n_slots // btile)

            def start_o_prefetch() -> None:
                n_pf = min(nbd, nt_o)
                if tiles.fori_o_prefetch:
                    lax.fori_loop(
                        0,
                        n_pf,
                        lambda k_i, _: (
                            w_start_list(o_refs, sub_ord, k_i * o_tn, q_dim, o_tn, k_i),
                            0,
                        )[1],
                        0,
                    )
                else:
                    for k_i in range(n_pf):
                        w_start_list(o_refs, sub_ord, k_i * o_tn, q_dim, o_tn, k_i)

            def _with_q(q_u32: Any) -> None:
                def _qkv_and_attn(
                    kv_buf: Any, am_ref: Any, al_ref: Any, aacc_ref: Any, k_tmp: Any
                ) -> None:
                    def kv_item(i: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                        z = jnp.int32(0)
                        if is_global:
                            s = lax.rem(i, n_slots)
                            bf = scr["g_ring_bf"][s]
                            return (
                                bf & jnp.int32(0xFFFF),
                                bf >> 16,
                                z,
                                z,
                                scr["g_ring_sz"][s],
                                z,
                                z,
                            )
                        bf = scr["wl_s_bf"][i]
                        b = bf & jnp.int32(0xFFFF)
                        fl = bf >> 16
                        lp = scr["wl_s_lp"][i]
                        rs_v = scr["wl_s_rs"][i]
                        t0 = rs_v & jnp.int32(0xFFFF)
                        sz = rs_v >> 16
                        if use_coal:
                            cv = scr["wl_s_c"][i]
                            return b, fl, lp, t0, sz, cv & jnp.int32(0xFFFF), cv >> 16
                        return b, fl, lp, t0, sz, z, z

                    def kv_slot_loc(s: Any) -> tuple[Any, Any]:
                        if slots_per_buf == 1:
                            return s, 0
                        return (
                            lax.div(s, slots_per_buf),
                            _mo(lax.rem(s, slots_per_buf) * rpt, rpt),
                        )

                    def _pool_dma_in(
                        blk: Any,
                        row0: Any,
                        nrows: Any,
                        dst: Any,
                        sem: Any,
                        width: int = wpr,
                    ) -> None:
                        bswitch(
                            p_idx,
                            [
                                lambda r=r: pltpu.make_async_copy(
                                    r.at[blk, pl.ds(row0, nrows), :, pl.ds(0, width)],
                                    dst,
                                    sem,
                                ).start()
                                for r in pool_in_refs
                            ],
                        )

                    def _issue_kv_dma(
                        s: Any,
                        b: Any,
                        lp: Any,
                        t0: Any,
                        sz: Any,
                        lp_t: Any,
                        sz_t: Any,
                    ) -> None:
                        @pl.when(sz > 0)
                        def _do():
                            bi, sr = kv_slot_loc(s)
                            sem = kv_sem.at[s]
                            pg = lp if tpp == 1 else lax.div(lp, tpp)
                            sub_r = 0 if tpp == 1 else lax.rem(lp, tpp) * rpt
                            kp = (
                                bt_get_g(gg_idx, b, pg)
                                if is_global
                                else bt_get_s(grp, b, pg)
                            ) * t_scale
                            if is_hnd:
                                blk = kp if tpr == 1 else lax.div(kp, tpr)
                                row0 = (
                                    0 if tpr == 1 else _mo(lax.rem(kp, tpr) * wpt, wpt)
                                )
                                _pool_dma_in(
                                    blk, row0, wpt, kv_buf.at[s], sem, width=LANE
                                )
                            elif tpr == 1:
                                sz0 = (sz - sz_t) if use_coal else sz
                                _pool_dma_in(
                                    kp,
                                    sub_r + t0,
                                    sz0,
                                    kv_buf.at[bi, pl.ds(sr, sz0), :, pl.ds(0, wpr)],
                                    sem,
                                )
                                if use_coal:

                                    @pl.when(sz_t > 0)
                                    def _tail():
                                        pg_t = lp_t if tpp == 1 else lax.div(lp_t, tpp)
                                        sr_t = (
                                            jnp.int32(0)
                                            if tpp == 1
                                            else lax.rem(lp_t, tpp) * rpt
                                        )
                                        kp_t = bt_get_s(grp, b, pg_t) * t_scale
                                        _pool_dma_in(
                                            kp_t,
                                            sr_t,
                                            sz_t,
                                            kv_buf.at[
                                                bi,
                                                pl.ds(sr + sz0, sz_t),
                                                :,
                                                pl.ds(0, wpr),
                                            ],
                                            sem,
                                        )
                            elif not exact_tpr2:
                                r_lo = lax.div(t0, tpr)
                                dr = lax.div(t0 + sz + tpr - 1, tpr) - r_lo
                                blk = lax.div(kp, tpr)
                                row0 = lax.rem(kp, tpr) * rpp + sub_r + r_lo
                                _pool_dma_in(
                                    blk,
                                    row0,
                                    dr,
                                    kv_buf.at[bi, pl.ds(sr, dr), :, pl.ds(0, wpr)],
                                    sem,
                                )
                            else:
                                # Exact-token DMA for global tpr=2 (t0==0) so an
                                # uninitialized odd-half HBM slot never enters
                                # the zero-initialized kv_buf.
                                blk = kp >> 1
                                row0 = (kp & 1) * rpp + sub_r
                                r_full = sz >> 1
                                rem = sz & 1

                                @pl.when(r_full > 0)
                                def _rf():
                                    _pool_dma_in(
                                        blk,
                                        row0,
                                        r_full,
                                        kv_buf.at[
                                            bi, pl.ds(sr, r_full), :, pl.ds(0, wpr)
                                        ],
                                        sem,
                                    )

                                @pl.when(rem > 0)
                                def _rr():
                                    _pool_dma_in(
                                        blk,
                                        row0 + r_full,
                                        1,
                                        kv_buf.at[
                                            bi,
                                            pl.ds(sr + r_full, 1),
                                            :,
                                            pl.ds(0, wpt),
                                        ],
                                        sem,
                                        width=wpt,
                                    )

                    def kv_start(i: Any) -> None:
                        if is_global:
                            if "kv" in skip and "attn" in skip:
                                return
                            s = lax.rem(i, n_slots)

                            def _g_live(_: Any) -> None:
                                b = scr["g_cur"][0]
                                j = scr["g_cur"][1]
                                n_pg = scr["g_npg"][b]
                                end = scr["g_end"][b]
                                is_f = j == 0
                                is_l = j == n_pg - 1
                                is_tail = (
                                    jnp.logical_and(is_l, is_odd_me) if do_sk else is_l
                                )
                                fl = jnp.where(
                                    is_f, jnp.int32(1), jnp.int32(0)
                                ) | jnp.where(is_l, jnp.int32(2), jnp.int32(0))
                                sz_raw = jnp.minimum(end - j * ts_g, ts_g)
                                if stitch_kv:
                                    sz_raw = sz_raw - jnp.where(
                                        is_tail, jnp.int32(1), jnp.int32(0)
                                    )
                                sz = jnp.maximum(sz_raw, jnp.int32(0))
                                scr["g_ring_bf"][s] = b | (fl << 16)
                                scr["g_ring_sz"][s] = sz
                                scr["g_cur"][0] = jnp.where(is_l, b + 1, b)
                                scr["g_cur"][1] = jnp.where(is_l, jnp.int32(0), j + 1)
                                if "kv" not in skip:
                                    if stream_bt_g:
                                        bt_ensure_g(gg_idx, b)
                                    z = jnp.int32(0)
                                    pg_j = (scr["g_j0"][b] + j) if do_sk else j
                                    _issue_kv_dma(s, b, pg_j, z, sz, z, z)

                            def _g_pad(_: Any) -> None:
                                scr["g_ring_bf"][s] = jnp.int32(0)
                                scr["g_ring_sz"][s] = jnp.int32(0)

                            lax.cond(i < n_items, _g_live, _g_pad, None)
                            return

                        if "kv" in skip:
                            return

                        @pl.when(i < n_items)
                        def _():
                            b, _, lp, t0, sz, lp_t, sz_t = kv_item(i)
                            _issue_kv_dma(
                                lax.rem(i, n_slots), b, lp, t0, sz, lp_t, sz_t
                            )

                    def kv_wait(i: Any, t0: Any, sz: Any) -> None:
                        if "kv" in skip:
                            return

                        @pl.when(sz > 0)
                        def _():
                            s = lax.rem(i, n_slots)
                            bi, sr = kv_slot_loc(s)
                            sem = kv_sem.at[s]
                            if is_hnd:
                                dst = kv_buf.at[s]
                                pltpu.make_async_copy(dst, dst, sem).wait()
                            elif tpr == 1:
                                dst = kv_buf.at[bi, pl.ds(sr, sz), :, pl.ds(0, wpr)]
                                pltpu.make_async_copy(dst, dst, sem).wait()
                            elif not exact_tpr2:
                                r_lo = lax.div(t0, tpr)
                                dr = lax.div(t0 + sz + tpr - 1, tpr) - r_lo
                                dst = kv_buf.at[bi, pl.ds(sr, dr), :, pl.ds(0, wpr)]
                                pltpu.make_async_copy(dst, dst, sem).wait()
                            else:
                                r_full = sz >> 1
                                rem = sz & 1

                                @pl.when(r_full > 0)
                                def _wf():
                                    d = kv_buf.at[
                                        bi, pl.ds(sr, r_full), :, pl.ds(0, wpr)
                                    ]
                                    pltpu.make_async_copy(d, d, sem).wait()

                                @pl.when(rem > 0)
                                def _wr():
                                    d = kv_buf.at[
                                        bi, pl.ds(sr + r_full, 1), :, pl.ds(0, wpt)
                                    ]
                                    pltpu.make_async_copy(d, d, sem).wait()

                    def _refill_global_fast(c_idx: Any, i_pf: Any) -> None:
                        s0 = _mo(c_idx * btile, btile)
                        b_c = scr["g_cur"][0]
                        j_c = scr["g_cur"][1]
                        b_safe = jnp.minimum(b_c, jnp.int32(max_r - 1))
                        can_fp = jnp.logical_and(
                            i_pf + btile <= n_items,
                            j_c + btile < scr["g_npg"][b_safe],
                        )

                        def _fp(_: Any) -> None:
                            is_f0 = j_c == 0
                            pg0 = (scr["g_j0"][b_c] + j_c) if do_sk else j_c
                            scr["g_cfast"][c_idx] = b_c | jnp.where(
                                is_f0, jnp.int32(1 << 16), jnp.int32(0)
                            )
                            scr["g_cur"][1] = j_c + jnp.int32(btile)
                            if "kv" in skip:
                                return
                            if stream_bt_g:

                                @pl.when(is_f0)
                                def _bt0():
                                    bt_ensure_g(gg_idx, b_c)

                            csem = scr["kv_csem"].at[c_idx]
                            kps = [
                                bt_get_g(gg_idx, b_c, pg0 + t) * t_scale
                                for t in range(btile)
                            ]
                            can_pair = (
                                tiles.coalesce_sp2_dma
                                and tpr == 2
                                and t_scale == 1
                                and btile % 2 == 0
                                and (is_hnd or slots_per_buf == 2)
                            )

                            def _emit_single(r: Any) -> None:
                                for t in range(btile):
                                    st_i = s0 + t
                                    kp = kps[t]
                                    if is_hnd:
                                        blk = kp if tpr == 1 else lax.div(kp, tpr)
                                        r0 = (
                                            0
                                            if tpr == 1
                                            else _mo(lax.rem(kp, tpr) * wpt, wpt)
                                        )
                                        pltpu.make_async_copy(
                                            r.at[blk, pl.ds(r0, wpt), :, :],
                                            kv_buf.at[st_i],
                                            csem,
                                        ).start()
                                    else:
                                        bi, sr = kv_slot_loc(st_i)
                                        blk = kp if tpr == 1 else lax.div(kp, tpr)
                                        r0 = 0 if tpr == 1 else lax.rem(kp, tpr) * rpp
                                        pltpu.make_async_copy(
                                            r.at[blk, pl.ds(r0, rpt), :, pl.ds(0, wpr)],
                                            kv_buf.at[
                                                bi, pl.ds(sr, rpt), :, pl.ds(0, wpr)
                                            ],
                                            csem,
                                        ).start()

                            if can_pair:
                                all_p = jnp.bool_(True)
                                for m in range(btile // 2):
                                    k0, k1 = kps[2 * m], kps[2 * m + 1]
                                    all_p = jnp.logical_and(
                                        all_p,
                                        jnp.logical_and((k0 & 1) == 0, k1 == k0 + 1),
                                    )

                                def _emit_pair(r: Any) -> None:
                                    for m in range(btile // 2):
                                        blk = kps[2 * m] >> 1
                                        if is_hnd:
                                            pltpu.make_async_copy(
                                                r.at[blk],
                                                kv_buf.at[pl.ds(s0 + 2 * m, 2)].reshape(
                                                    wpr, FP8_PACKING, LANE
                                                ),
                                                csem,
                                            ).start()
                                        else:
                                            bi = c_idx * (btile // 2) + m
                                            pltpu.make_async_copy(
                                                r.at[blk, :, :, pl.ds(0, wpr)],
                                                kv_buf.at[bi, :, :, pl.ds(0, wpr)],
                                                csem,
                                            ).start()

                                lax.cond(
                                    all_p,
                                    lambda _: bswitch(
                                        p_idx,
                                        [
                                            lambda r=r: _emit_pair(r)
                                            for r in pool_in_refs
                                        ],
                                    ),
                                    lambda _: bswitch(
                                        p_idx,
                                        [
                                            lambda r=r: _emit_single(r)
                                            for r in pool_in_refs
                                        ],
                                    ),
                                    None,
                                )
                            else:
                                bswitch(
                                    p_idx,
                                    [lambda r=r: _emit_single(r) for r in pool_in_refs],
                                )

                        def _sp(_: Any) -> None:
                            scr["g_cfast"][c_idx] = jnp.int32(-1)
                            if btile > 8:
                                lax.fori_loop(
                                    0,
                                    btile,
                                    lambda t, _: (kv_start(i_pf + t), 0)[1],
                                    0,
                                )
                            else:
                                for t in range(btile):
                                    kv_start(i_pf + t)

                        lax.cond(can_fp, _fp, _sp, None)

                    def start_kv_prologue() -> None:
                        if "kv" in skip and (not is_global or "attn" in skip):
                            return
                        if use_fast_g:
                            lax.fori_loop(
                                0,
                                n_chunks,
                                lambda c, _: (_refill_global_fast(c, c * btile), 0)[1],
                                0,
                            )
                        else:
                            lax.fori_loop(
                                0, n_slots, lambda i, _: (kv_start(i), 0)[1], 0
                            )

                    # Reset global on-the-fly worklist cursor and prefetch the
                    # first bt_g_nbuf HBM->SMEM block-table chunks ahead of qkv.
                    if is_hnd and is_mt and kv_mode != KVWriteMode.SPLIT:
                        scr["wb_cnt"][0] = jnp.int32(0)
                    if is_global:
                        scr["g_cur"][0] = jnp.int32(0)
                        scr["g_cur"][1] = jnp.int32(0)
                        if stream_bt_g and "kv" not in skip:
                            scr["bt_g_cur"][0] = jnp.int32(-1)
                            n_bg_init = jnp.minimum(
                                jnp.int32(bt_g_nbuf),
                                lax.div(n_reqs + BT_G_BG - 1, BT_G_BG),
                            )

                            def _pf_bt0(k_i: Any, _: Any) -> Any:
                                pltpu.make_async_copy(
                                    bt_g_ref.at[gg_idx * max_bg + k_i],
                                    scr["bt_g_win"].at[k_i],
                                    scr["bt_g_sem"].at[k_i],
                                ).start()
                                return 0

                            lax.fori_loop(0, n_bg_init, _pf_bt0, 0)

                    # Zero scoped kv_buf once up front (overlapped with qkv DMA)
                    # so skipped/partial tail rows are guaranteed finite.
                    # HND zeroes tail lanes > off during stitch_and_wb_hnd.
                    if (not is_hnd) and (not need_v_mask) and "attn" not in skip:

                        def _z(bi, _):
                            kv_buf.at[bi].bitcast(U32).reshape(p_sz * st_w, LANE)[
                                ...
                            ] = jnp.zeros((p_sz * st_w, LANE), U32)
                            return 0

                        lax.fori_loop(0, kv_nb_l, _z, 0)

                    # ---- 1. QKV projection + fused Q/K/V norm + RoPE + pack ----
                    c0_qkv = scr["w_cur"][0]
                    if not tiles.cross_prefetch:
                        c0_qkv = jnp.int32(0)
                        for k_i in range(min(nbd, nt_qkv)):
                            w_start_list(
                                qkv_refs, sub_ord, qkv_cols[k_i], h_dim, qkv_tn, k_i
                            )

                    qn_w = sm_slice(sm_slot, lay.q_norm, hd)
                    kn_w = sm_slice(sm_slot, lay.k_norm, hd)
                    cos_f = rope_ref[0].astype(F32)
                    sin_f = rope_ref[1].astype(F32)
                    xs_col = scr["xs"][...] if do_act_quant else None
                    n_q_tiles = q_dim // qkv_tn
                    hpt = qkv_tn // hd
                    kv_trig_t = max(0, nt_qkv - nbd)

                    with sc("qkv_g" if is_global else "qkv_s"):
                        if tiles.fori_qkv and hpt % 2 == 0 and n_q_tiles > 1:

                            def _q_tile(t: Any, _: Any) -> Any:
                                if kv_trig_t < n_q_tiles:

                                    @pl.when(t == kv_trig_t)
                                    def _kp():
                                        start_kv_prologue()

                                bank = lax.rem(c0_qkv + t, nbd)
                                wv = w_wait(qkv_refs[0], h_dim, qkv_tn, bank)
                                col = _mo(t * qkv_tn, LANE)
                                ws = sm_slice(sm_slot, lay.qkv_s + col, qkv_tn)
                                y = mm_scaled(scr["xq"][...], wv[...], ws, xs_col)
                                nt = t + nbd

                                @pl.when(nt < nt_qkv)
                                def _pf():
                                    w_start_list(
                                        qkv_refs,
                                        sub_ord,
                                        _col_of(qkv_cols, nt),
                                        h_dim,
                                        qkv_tn,
                                        bank,
                                    )

                                p_base = t * (hpt // 2)
                                for hp in range(hpt // 2):
                                    q0 = _apply_rope_128(
                                        _rms_norm_head(
                                            y[:, 2 * hp * hd : (2 * hp + 1) * hd],
                                            qn_w,
                                            geom.rms_norm_eps,
                                        ),
                                        cos_f,
                                        sin_f,
                                        hd,
                                    )
                                    q1 = _apply_rope_128(
                                        _rms_norm_head(
                                            y[:, (2 * hp + 1) * hd : (2 * hp + 2) * hd],
                                            qn_w,
                                            geom.rms_norm_eps,
                                        ),
                                        cos_f,
                                        sin_f,
                                        hd,
                                    )
                                    store_q_pair(q_u32, p_base + hp, q0, q1, hd)
                                return 0

                            lax.fori_loop(0, n_q_tiles, _q_tile, 0)
                        else:
                            prev_q: jax.Array | None = None
                            for t in range(n_q_tiles):
                                if t == kv_trig_t:
                                    start_kv_prologue()
                                bank = lax.rem(c0_qkv + t, nbd)
                                wv = w_wait(qkv_refs[0], h_dim, qkv_tn, bank)
                                col = qkv_cols[t]
                                ws = sm_slice(sm_slot, lay.qkv_s + col, qkv_tn)
                                y = mm_scaled(scr["xq"][...], wv[...], ws, xs_col)
                                if t + nbd < nt_qkv:
                                    w_start_list(
                                        qkv_refs,
                                        sub_ord,
                                        qkv_cols[t + nbd],
                                        h_dim,
                                        qkv_tn,
                                        bank,
                                    )
                                if hpt % 2 == 0:
                                    for hp in range(hpt // 2):
                                        q0 = _apply_rope_128(
                                            _rms_norm_head(
                                                y[:, 2 * hp * hd : (2 * hp + 1) * hd],
                                                qn_w,
                                                geom.rms_norm_eps,
                                            ),
                                            cos_f,
                                            sin_f,
                                            hd,
                                        )
                                        q1 = _apply_rope_128(
                                            _rms_norm_head(
                                                y[
                                                    :,
                                                    (2 * hp + 1) * hd : (2 * hp + 2)
                                                    * hd,
                                                ],
                                                qn_w,
                                                geom.rms_norm_eps,
                                            ),
                                            cos_f,
                                            sin_f,
                                            hd,
                                        )
                                        store_q_pair(
                                            q_u32, t * (hpt // 2) + hp, q0, q1, hd
                                        )
                                else:
                                    assert hpt == 1
                                    qh = _apply_rope_128(
                                        _rms_norm_head(y, qn_w, geom.rms_norm_eps),
                                        cos_f,
                                        sin_f,
                                        hd,
                                    )
                                    if t % 2 == 0:
                                        prev_q = qh
                                    else:
                                        assert prev_q is not None
                                        store_q_pair(q_u32, t // 2, prev_q, qh, hd)
                                        prev_q = None

                        if do_sk and "comm" not in skip and "attn" not in skip:
                            # Exchange Q with D2D sibling (me ^ 1), overlapped
                            # with the global K tile and KV-page prologue DMAs.
                            @pl.when(n_reqs > 0)
                            def _sk_q_start():
                                pltpu.make_async_remote_copy(
                                    src_ref=q_u32,
                                    dst_ref=scr["sk_q_recv"],
                                    send_sem=scr["sk_ssem"].at[0],
                                    recv_sem=scr["sk_rsem"].at[0],
                                    device_id={TP_AXIS_NAME: me ^ 1},
                                ).start()

                        for t in range(n_q_tiles, nt_qkv):
                            if t == kv_trig_t:
                                start_kv_prologue()
                            bank = lax.rem(c0_qkv + t, nbd)
                            wv = w_wait(qkv_refs[0], h_dim, qkv_tn, bank)
                            col = qkv_cols[t]
                            ws = sm_slice(sm_slot, lay.qkv_s + col, qkv_tn)
                            y = mm_scaled(scr["xq"][...], wv[...], ws, xs_col)
                            if t + nbd < nt_qkv:
                                w_start_list(
                                    qkv_refs,
                                    sub_ord,
                                    qkv_cols[t + nbd],
                                    h_dim,
                                    qkv_tn,
                                    bank,
                                )
                            if k_eq_v:
                                kj = t - n_q_tiles
                                ph: list[jax.Array] = []
                                for hi in range(hpt):
                                    kr = y[:, hi * hd : (hi + 1) * hd].astype(F32)
                                    inv = lax.rsqrt(
                                        jnp.mean(kr * kr, axis=-1, keepdims=True)
                                        + jnp.float32(geom.rms_norm_eps)
                                    )
                                    kvn = kr * inv
                                    vh = kvn.astype(BF16)
                                    kh = _apply_rope_128(
                                        (kvn * kn_w).astype(BF16), cos_f, sin_f, hd
                                    )
                                    if is_hnd:
                                        h_id = kj * hpt + hi
                                        _store_kv_new_hnd(
                                            scr["kv_new"],
                                            (2 * h_id) * pd,
                                            kh,
                                            inv_k_sc,
                                            wpr,
                                        )
                                        _store_kv_new_hnd(
                                            scr["kv_new"],
                                            (2 * h_id + 1) * pd,
                                            vh,
                                            inv_v_sc,
                                            wpr,
                                        )
                                    if need_row_kv:
                                        ph.append(_quant_fp8_static(kh, inv_k_sc))
                                        ph.append(_quant_fp8_static(vh, inv_v_sc))
                                if need_row_kv:
                                    while len(ph) % FP8_PACKING != 0:
                                        ph.append(jnp.zeros_like(ph[0]))
                                    npk = len(ph) // FP8_PACKING
                                    for gi in range(npk):
                                        pu = layout_util.pack_heads(
                                            ph[gi * 4 : (gi + 1) * 4]
                                        )
                                        _store_kv_new_pack(
                                            kn_row_ref, (kj * npk + gi) * hd, pu
                                        )
                            else:
                                kj, is_v = divmod(t - n_q_tiles, 2)
                                if is_v == 0:
                                    for hi in range(hpt):
                                        kh = _apply_rope_128(
                                            _rms_norm_head(
                                                y[:, hi * hd : (hi + 1) * hd],
                                                kn_w,
                                                geom.rms_norm_eps,
                                            ),
                                            cos_f,
                                            sin_f,
                                            hd,
                                        )
                                        if is_hnd:
                                            h_id = kj * hpt + hi
                                            _store_kv_new_hnd(
                                                scr["kv_new"],
                                                (2 * h_id) * pd,
                                                kh,
                                                inv_k_sc,
                                                wpr,
                                            )
                                        if need_row_kv:
                                            k_tmp[:, hi * hd : (hi + 1) * hd] = (
                                                _quant_fp8_static(kh, inv_k_sc)
                                            )
                                else:
                                    ph = []
                                    for hi in range(hpt):
                                        vh = _rms_norm_head(
                                            y[:, hi * hd : (hi + 1) * hd],
                                            None,
                                            geom.rms_norm_eps,
                                        )
                                        if is_hnd:
                                            h_id = kj * hpt + hi
                                            _store_kv_new_hnd(
                                                scr["kv_new"],
                                                (2 * h_id + 1) * pd,
                                                vh,
                                                inv_v_sc,
                                                wpr,
                                            )
                                        if need_row_kv:
                                            ph.append(k_tmp[:, hi * hd : (hi + 1) * hd])
                                            ph.append(_quant_fp8_static(vh, inv_v_sc))
                                    if need_row_kv:
                                        while len(ph) % FP8_PACKING != 0:
                                            ph.append(jnp.zeros_like(ph[0]))
                                        npk = len(ph) // FP8_PACKING
                                        for gi in range(npk):
                                            pu = layout_util.pack_heads(
                                                ph[gi * 4 : (gi + 1) * 4]
                                            )
                                            _store_kv_new_pack(
                                                kn_row_ref, (kj * npk + gi) * hd, pu
                                            )

                    # ---- 2. Batched paged GQA decode attention (strided 128) ----
                    if "kv" in skip and "attn" in skip:
                        if tiles.cross_prefetch:
                            start_o_prefetch()
                        return

                    if tiles.cross_prefetch:

                        @pl.when(n_items <= n_slots)
                        def _o_early():
                            start_o_prefetch()

                    if is_hnd:
                        tok_iota_col = lax.broadcasted_iota(I32, (1, LANE), 1)
                        tok_iota_row = lax.broadcasted_iota(I32, (pd, LANE), 1)
                    elif tpr == 1:
                        tok_iota_col = lax.broadcasted_iota(I32, (1, ts), 1)
                        tok_iota_row = lax.broadcasted_iota(I32, (ts, 1), 0)
                    else:
                        base_r = lax.broadcasted_iota(I32, (rpt, 1), 0) * tpr
                        tok_iota_row = jnp.concatenate(
                            [base_r + c for c in range(tpr)], axis=0
                        )
                        base_c = lax.broadcasted_iota(I32, (1, rpt), 1) * tpr
                        tok_iota_col = jnp.concatenate(
                            [base_c + c for c in range(tpr)], axis=1
                        )

                    def load_pack_strided(s: Any, gi: int) -> jax.Array:
                        bi, sr = kv_slot_loc(s)
                        if tpr == 1:
                            base_ref = (
                                kv_buf.at[bi]
                                if slots_per_buf == 1
                                else kv_buf.at[bi, pl.ds(sr, rpt), :, :]
                            )
                            rf = base_ref.bitcast(U32).reshape(rpt * st_w, LANE)
                            return jnp.concatenate(
                                [
                                    rf[pl.ds(gi * hc + c, rpt, st_w), :]
                                    for c in range(hc)
                                ],
                                axis=1,
                            )
                        rf = (
                            kv_buf.at[bi, pl.ds(sr, rpt), :, :]
                            .bitcast(U32)
                            .reshape(rpt * st_w, LANE)
                        )
                        parts = [
                            jnp.concatenate(
                                [
                                    rf[pl.ds(tc * wpt_c + gi * hc + c, rpt, st_w), :]
                                    for c in range(hc)
                                ],
                                axis=1,
                            )
                            for tc in range(tpr)
                        ]
                        return jnp.concatenate(parts, axis=0)

                    def load_q_eff(b: Any) -> jax.Array:
                        if not is_mt:
                            qm = load_q_seq(q_u32, b, hd)[:nh, :]
                            if do_sk:
                                qp = load_q_seq(scr["sk_q_recv"], b, hd)[:nh, :]
                                return jnp.concatenate([qm, qp], axis=0).reshape(
                                    nkv, g_rep_eff, hd
                                )
                            return qm.reshape(nkv, g_rep, hd)
                        r0 = b * q_len
                        if do_sk:
                            qm = jnp.concatenate(
                                [
                                    load_q_seq(q_u32, r0 + u, hd)[:nh, :]
                                    for u in range(q_len)
                                ],
                                axis=0,
                            )
                            qp = jnp.concatenate(
                                [
                                    load_q_seq(scr["sk_q_recv"], r0 + u, hd)[:nh, :]
                                    for u in range(q_len)
                                ],
                                axis=0,
                            )
                            return jnp.concatenate([qm, qp], axis=0).reshape(
                                nkv, g_rep_eff, hd
                            )
                        return jnp.concatenate(
                            [
                                load_q_seq(q_u32, r0 + u, hd)[:nh, :].reshape(
                                    nkv, g_rep, hd
                                )
                                for u in range(q_len)
                            ],
                            axis=1,
                        )

                    def load_hnd_u32(s: Any, hv_idx: int) -> jax.Array:
                        return (
                            kv_buf.at[s]
                            .bitcast(U32)
                            .reshape(wpt, LANE)[hv_idx * pd : (hv_idx + 1) * pd, :]
                        )

                    def stitch_and_wb_hnd(
                        s: Any, b: Any, off: Any, *, write_to_slot: bool = True
                    ) -> None:
                        bc = 0 if n_bcol == 1 else (b >> 7)
                        b_lane = b if n_bcol == 1 else (b & jnp.int32(LANE - 1))
                        src = (
                            scr["kv_new"]
                            .at[bc]
                            .bitcast(U32)
                            .reshape(wpr, LANE)[0:wpt, :]
                        )
                        shift = (off - b_lane) & jnp.int32(LANE - 1)
                        rolled = pltpu.roll(src, shift, axis=1)
                        li = lax.broadcasted_iota(I32, (wpt, LANE), 1)
                        dst_ref = kv_buf.at[s].bitcast(U32).reshape(wpt, LANE)
                        dst = dst_ref[...]
                        merged = jnp.where(
                            li == off,
                            rolled,
                            jnp.where(li < off, dst, jnp.uint32(0)),
                        )
                        if write_to_slot:
                            dst_ref[...] = merged
                        if kv_mode != KVWriteMode.SPLIT and "kv" not in skip:
                            assert pool_out_refs is not None
                            ws = lax.rem(b, wb_nb)
                            wb_slice = scr["kv_wb"].at[ws, pl.ds(0, wpt), :, :]
                            wb_sem = scr["kv_wb_sem"].at[ws]

                            @pl.when(b >= wb_nb)
                            def _ww():
                                pltpu.make_async_copy(wb_slice, wb_slice, wb_sem).wait()

                            scr["kv_wb"].at[ws].bitcast(U32).reshape(wpr, LANE)[
                                0:wpt, :
                            ] = merged
                            kp_n = bt_get_tail(grp, b) * t_scale
                            blk_n = kp_n if tpr == 1 else lax.div(kp_n, tpr)
                            row_n = (
                                0 if tpr == 1 else _mo(lax.rem(kp_n, tpr) * wpt, wpt)
                            )
                            bswitch(
                                p_idx,
                                [
                                    lambda r=r: pltpu.make_async_copy(
                                        wb_slice,
                                        r.at[blk_n, pl.ds(row_n, wpt), :, :],
                                        wb_sem,
                                    ).start()
                                    for r in pool_out_refs
                                ],
                            )

                    def stitch_kv_new(s: Any, b: Any, sz_dma: Any, t0: Any) -> None:
                        if is_hnd:
                            stitch_and_wb_hnd(s, b, sz_dma, write_to_slot=True)
                            return
                        bi, sr = kv_slot_loc(s)
                        src_u = scr["kv_new"].at[b].bitcast(U32)
                        if tpr == 1:
                            kv_buf.at[bi, sr + sz_dma].bitcast(U32)[
                                :, pl.ds(0, wpt)
                            ] = src_u[:, pl.ds(0, wpt)]
                        else:
                            off_st = (
                                sz_dma if is_global else (lax.rem(t0, tpr) + sz_dma)
                            )
                            r_st = sr + lax.div(off_st, tpr)
                            c_st = _mo(lax.rem(off_st, tpr) * wpt, wpt)
                            kv_buf.at[bi, r_st].bitcast(U32)[:, pl.ds(c_st, wpt)] = (
                                src_u[:, pl.ds(0, wpt)]
                            )

                    def _emit_hnd_wb(kp_n: Any, merged: jax.Array) -> None:
                        assert pool_out_refs is not None
                        wc = scr["wb_cnt"][0]
                        ws = lax.rem(wc, wb_nb)
                        wb_slice = scr["kv_wb"].at[ws, pl.ds(0, wpt), :, :]
                        wb_sem = scr["kv_wb_sem"].at[ws]

                        @pl.when(wc >= wb_nb)
                        def _ww():
                            pltpu.make_async_copy(wb_slice, wb_slice, wb_sem).wait()

                        scr["kv_wb"].at[ws].bitcast(U32).reshape(wpr, LANE)[
                            0:wpt, :
                        ] = merged
                        blk_n = kp_n if tpr == 1 else lax.div(kp_n, tpr)
                        row_n = 0 if tpr == 1 else _mo(lax.rem(kp_n, tpr) * wpt, wpt)
                        bswitch(
                            p_idx,
                            [
                                lambda r=r: pltpu.make_async_copy(
                                    wb_slice,
                                    r.at[blk_n, pl.ds(row_n, wpt), :, :],
                                    wb_sem,
                                ).start()
                                for r in pool_out_refs
                            ],
                        )
                        scr["wb_cnt"][0] = wc + jnp.int32(1)

                    def wb_hnd_mt(s: Any, b: Any) -> None:
                        if kv_mode == KVWriteMode.SPLIT or "kv" in skip:
                            return
                        pos0 = jnp.maximum(seq_lens_ref[b], q_len) - q_len
                        off0 = lax.rem(pos0, LANE)
                        li = lax.broadcasted_iota(I32, (wpt, LANE), 1)
                        rolled = _roll_hnd_new_tokens(
                            scr["kv_new"], b, off0, wpt, wpr, q_len, n_bcol, li
                        )
                        dst = kv_buf.at[s].bitcast(U32).reshape(wpt, LANE)[...]
                        end0 = jnp.minimum(off0 + q_len, LANE)
                        pg0 = jnp.where(
                            li < off0,
                            dst,
                            jnp.where(li < end0, rolled, jnp.uint32(0)),
                        )
                        _emit_hnd_wb(bt_get_tail(grp, b, 0) * t_scale, pg0)
                        rem1 = off0 + q_len - LANE

                        @pl.when(rem1 > 0)
                        def _p1():
                            pg1 = jnp.where(li < rem1, rolled, jnp.uint32(0))
                            _emit_hnd_wb(bt_get_tail(grp, b, 1) * t_scale, pg1)

                    def write_kv_new_seq(b: Any) -> None:
                        if is_hnd or kv_mode == KVWriteMode.SPLIT or "kv" in skip:
                            return
                        assert pool_out_refs is not None
                        sem = scr["kv_wr_sem"]

                        def _wr_one(row_src: Any, pos: Any, kp_n: Any) -> None:
                            off_n = lax.rem(pos, p_sz)
                            if tpr == 1:
                                blk_n, row_n, col_n = kp_n, off_n, 0
                            else:
                                blk_n = lax.div(kp_n, tpr)
                                row_n = lax.rem(kp_n, tpr) * rpp + lax.div(off_n, tpr)
                                col_n = _mo(lax.rem(off_n, tpr) * wpt, wpt)
                            src = scr["kv_new"].at[pl.ds(row_src, 1), :, pl.ds(0, wpt)]
                            bswitch(
                                p_idx,
                                [
                                    lambda r=r: pltpu.make_async_copy(
                                        src,
                                        r.at[
                                            blk_n,
                                            pl.ds(row_n, 1),
                                            :,
                                            pl.ds(col_n, wpt),
                                        ],
                                        sem,
                                    ).start()
                                    for r in pool_out_refs
                                ],
                            )

                        if not is_mt:
                            pos = jnp.maximum(seq_lens_ref[b] - 1, 0)
                            _wr_one(b, pos, bt_get_tail(grp, b) * t_scale)
                            return
                        pos0 = jnp.maximum(seq_lens_ref[b], q_len) - q_len
                        lp0 = lax.div(pos0, p_sz)

                        def _wu(u: Any, _: Any) -> Any:
                            pu = pos0 + u
                            wh = jnp.where(
                                lax.div(pu, p_sz) == lp0, jnp.int32(0), jnp.int32(1)
                            )
                            _wr_one(
                                b * q_len + u, pu, bt_get_tail(grp, b, wh) * t_scale
                            )
                            return 0

                        lax.fori_loop(0, q_len, _wu, 0)

                    q_u_2d = None
                    if is_mt:
                        r_i = lax.broadcasted_iota(I32, (g_rep_eff, 1), 0)
                        if do_sk:
                            half_g = q_len * g_rep
                            r_i = jnp.where(r_i >= half_g, r_i - half_g, r_i)
                        if g_rep & (g_rep - 1) == 0:
                            q_u_2d = r_i >> (g_rep.bit_length() - 1)
                        else:
                            q_u_2d = jnp.zeros((g_rep_eff, 1), I32)
                            for u in range(1, q_len):
                                q_u_2d = jnp.where(
                                    r_i >= u * g_rep, jnp.int32(u), q_u_2d
                                )

                    def fold_new_tokens(
                        b: Any,
                        q3: jax.Array,
                        m_old: jax.Array,
                        l_old: jax.Array,
                        a_old: jax.Array,
                    ) -> tuple[jax.Array, jax.Array, jax.Array]:
                        q3_f = q3.astype(F32)
                        r_take = g_rep_eff if g_rep_eff <= 8 else 1

                        def _fv(v: Any, carry: Any) -> Any:
                            m_c, l_c, a_c = carry
                            kn_ref = kn_row_ref.at[b * q_len + v].bitcast(U32)
                            kn_u8 = kn_ref[pl.ds(0, 8, stride=0), :wpt_r]
                            kn_l: list[jax.Array] = []
                            vn_l: list[jax.Array] = []
                            for gi in range(n_packs):
                                unp = layout_util.unpack_heads(
                                    kn_u8[:, gi * hd : (gi + 1) * hd], FP8
                                )
                                for pi in range(2):
                                    if 2 * gi + pi < nkv:
                                        kn_l.append(unp[2 * pi].astype(F32)[:r_take, :])
                                        vn_l.append(
                                            unp[2 * pi + 1].astype(F32)[:r_take, :]
                                        )
                            k_new = jnp.stack(kn_l, axis=0)
                            v_new = jnp.stack(vn_l, axis=0)
                            s_new = (
                                jnp.sum(q3_f * k_new, axis=-1, keepdims=True) * qk_scale
                            )
                            if is_mt:
                                assert q_u_2d is not None
                                s_b = jnp.broadcast_to(s_new, m_c.shape)
                                allow = jnp.broadcast_to(
                                    (q_u_2d >= v)[None, :, :], m_c.shape
                                )
                                s_m = jnp.where(allow, s_b, jnp.float32(NEG_INF_SAFE))
                                m_new = jnp.maximum(m_c, s_m)
                                alpha = exp_fn(m_c - m_new)
                                p_new = jnp.where(
                                    allow, exp_fn(s_m - m_new), jnp.float32(0.0)
                                )
                            else:
                                m_new = jnp.maximum(m_c, s_new)
                                alpha = exp_fn(m_c - m_new)
                                p_new = exp_fn(s_new - m_new)
                            l_n = l_c * alpha + p_new
                            a_n = (
                                a_c * broadcast_minor(alpha, a_c.shape)
                                + broadcast_minor(p_new, a_c.shape) * v_new
                            )
                            return m_new, l_n, a_n

                        if not is_mt:
                            return _fv(0, (m_old, l_old, a_old))
                        return lax.fori_loop(0, q_len, _fv, (m_old, l_old, a_old))

                    def fold_new_token_and_store(
                        b: Any,
                        q3: jax.Array,
                        m_old: jax.Array,
                        l_old: jax.Array,
                        a_old: jax.Array,
                    ) -> None:
                        _, l_tot, a_tot = fold_new_tokens(b, q3, m_old, l_old, a_old)
                        oh = a_tot / broadcast_minor(l_tot, a_tot.shape)
                        if has_kv_sc:
                            oh = oh * v_sc
                        if not is_mt:
                            store_o_seq(q_u32, b, oh.reshape(nh, hd).astype(BF16), hd)
                            return
                        for u in range(q_len):
                            ou = (
                                oh[:, u * g_rep : (u + 1) * g_rep, :]
                                .reshape(nh, hd)
                                .astype(BF16)
                            )
                            store_o_seq(q_u32, b * q_len + u, ou, hd)

                    n_steps = lax.div(n_items + btile - 1, btile)
                    o_trig_step = lax.div(jnp.maximum(n_items - n_slots - 1, 0), btile)
                    wr_pos = tiles.kv_write_pos
                    do_wr_loop = (
                        (not is_hnd)
                        and kv_mode != KVWriteMode.SPLIT
                        and "kv" not in skip
                        and "attn" not in skip
                    )
                    if do_wr_loop and wr_pos == "before_attn":
                        lax.fori_loop(
                            0, n_reqs, lambda b, _: (write_kv_new_seq(b), 0)[1], 0
                        )

                    if do_sk and "comm" not in skip and "attn" not in skip:

                        @pl.when(n_reqs > 0)
                        def _sk_q_wait():
                            pltpu.make_async_remote_copy(
                                src_ref=q_u32,
                                dst_ref=scr["sk_q_recv"],
                                send_sem=scr["sk_ssem"].at[0],
                                recv_sem=scr["sk_rsem"].at[0],
                                device_id={TP_AXIS_NAME: me ^ 1},
                            ).wait_recv()

                    def _fast_interior_step(c_idx: Any, s0: Any, cf: Any) -> None:
                        if "kv" not in skip:
                            csem = scr["kv_csem"].at[c_idx]
                            if is_hnd:
                                d = kv_buf.at[pl.ds(s0, btile)]
                            else:
                                nb_c = btile // slots_per_buf
                                d = kv_buf.at[
                                    pl.ds(c_idx * nb_c, nb_c), :, :, pl.ds(0, wpr)
                                ]
                            pltpu.make_async_copy(d, d, csem).wait()
                        if "attn" in skip:
                            return
                        b0 = cf & jnp.int32(0xFFFF)
                        is_f0 = (cf >> 16) != 0
                        q_one = load_q_eff(b0)
                        mp = jnp.where(is_f0, jnp.float32(NEG_INF_SAFE), am_ref[...])
                        lp = jnp.where(is_f0, jnp.float32(0.0), al_ref[...])
                        ap = jnp.where(is_f0, jnp.float32(0.0), aacc_ref[...])
                        sub = btile if tiles.fast_g_sub == 0 else tiles.fast_g_sub
                        for ts0 in range(0, btile, sub):
                            if is_hnd:
                                k_cat = jnp.stack(
                                    [
                                        jnp.concatenate(
                                            [
                                                pltpu.bitcast(
                                                    load_hnd_u32(s0 + ts0 + t, 2 * h),
                                                    FP8,
                                                )
                                                for t in range(sub)
                                            ],
                                            axis=1,
                                        )
                                        for h in range(nkv)
                                    ],
                                    axis=0,
                                )
                                v_early = None
                                if not tiles.hnd_split_kv_load:
                                    v_early = jnp.stack(
                                        [
                                            jnp.concatenate(
                                                [
                                                    pltpu.bitcast(
                                                        load_hnd_u32(
                                                            s0 + ts0 + t, 2 * h + 1
                                                        ),
                                                        FP8,
                                                    )
                                                    for t in range(sub)
                                                ],
                                                axis=1,
                                            )
                                            for h in range(nkv)
                                        ],
                                        axis=0,
                                    )
                                qk = (
                                    lax.dot_general(
                                        q_one,
                                        k_cat,
                                        (((2,), (1,)), ((0,), (0,))),
                                        preferred_element_type=F32,
                                    )
                                    * qk_scale
                                )
                            else:
                                ks_h: list[list[jax.Array]] = [[] for _ in range(nkv)]
                                vs_h: list[list[jax.Array]] = [[] for _ in range(nkv)]
                                for t in range(sub):
                                    for gi in range(n_packs):
                                        ug = load_pack_strided(s0 + ts0 + t, gi)
                                        for pi, (kh, vh) in enumerate(
                                            convert_to_target_bitwidth(ug, 8, FP8)
                                        ):
                                            hi = 2 * gi + pi
                                            if hi < nkv:
                                                ks_h[hi].append(kh)
                                                vs_h[hi].append(vh)
                                k_cat = jnp.stack(
                                    [
                                        jnp.concatenate(ks_h[h], axis=0)
                                        for h in range(nkv)
                                    ],
                                    axis=0,
                                )
                                v_early = jnp.stack(
                                    [
                                        jnp.concatenate(vs_h[h], axis=0)
                                        for h in range(nkv)
                                    ],
                                    axis=0,
                                )
                                qk = (
                                    lax.dot_general(
                                        q_one,
                                        k_cat,
                                        (((2,), (2,)), ((0,), (0,))),
                                        preferred_element_type=F32,
                                    )
                                    * qk_scale
                                )
                            mc = jnp.max(qk, axis=-1, keepdims=True)
                            mn = jnp.maximum(mp, mc)
                            al = exp_fn(mp - mn)
                            pr = exp_fn(qk - broadcast_minor(mn, qk.shape))
                            psum = jnp.sum(pr, axis=-1, keepdims=True)
                            if is_hnd:
                                v_cat = (
                                    v_early
                                    if v_early is not None
                                    else jnp.stack(
                                        [
                                            jnp.concatenate(
                                                [
                                                    pltpu.bitcast(
                                                        load_hnd_u32(
                                                            s0 + ts0 + t, 2 * h + 1
                                                        ),
                                                        FP8,
                                                    )
                                                    for t in range(sub)
                                                ],
                                                axis=1,
                                            )
                                            for h in range(nkv)
                                        ],
                                        axis=0,
                                    )
                                )
                                pv = lax.dot_general(
                                    pr.astype(BF16),
                                    v_cat,
                                    (((2,), (2,)), ((0,), (0,))),
                                    preferred_element_type=F32,
                                )
                            else:
                                assert v_early is not None
                                pv = lax.dot_general(
                                    pr.astype(BF16),
                                    v_early,
                                    (((2,), (1,)), ((0,), (0,))),
                                    preferred_element_type=F32,
                                )
                            mp = mn
                            lp = al * lp + psum
                            ap = broadcast_minor(al, ap.shape) * ap + pv
                        am_ref[...] = mp
                        al_ref[...] = lp
                        aacc_ref[...] = ap

                    def _store_sk_part(
                        b_: Any, m_: jax.Array, l_: jax.Array, a_: jax.Array
                    ) -> None:
                        m2 = m_.reshape(g_rep_eff, LANE)
                        l2 = l_.reshape(g_rep_eff, LANE)
                        a2 = a_.reshape(g_rep_eff, hd)
                        nz = l2 > 0.0
                        sl = jnp.where(nz, l2, jnp.float32(1.0))
                        oh = jnp.where(
                            broadcast_minor(nz, a2.shape),
                            a2 / broadcast_minor(sl, a2.shape),
                            jnp.float32(0.0),
                        )
                        lse = jnp.where(nz, m2 + log_fn(sl), jnp.float32(NEG_INF_SAFE))
                        if g_rep_eff < sk_rows:
                            pad_r = sk_rows - g_rep_eff
                            oh = jnp.concatenate(
                                [oh, jnp.zeros((pad_r, hd), F32)], axis=0
                            )
                            lse = jnp.concatenate(
                                [lse, jnp.full((pad_r, LANE), NEG_INF_SAFE, F32)],
                                axis=0,
                            )
                        scr["sk_o_send"][b_, :, :hd] = oh
                        scr["sk_o_send"][b_, :, hd : hd + LANE] = lse

                    def _make_attn_step(emit_o_trig: bool):
                        # Keep boundary-chunk IMEM/compile small when btile=16/32/64.
                        bt_s = (
                            8
                            if (use_fast_g and btile > 8 and btile % 8 == 0)
                            else btile
                        )
                        n_slow_sub = btile // bt_s

                        def _slow_sub(st: Any, i0: Any) -> None:
                            bs, is_fs, is_ls, t0s, szs, hts = [], [], [], [], [], []
                            lps = []
                            for t in range(bt_s):
                                ii = i0 + t
                                b_t, fl_t, lp_t, t0_t, sz_d, _, _ = kv_item(ii)
                                kv_wait(ii, t0_t, sz_d)
                                is_l = (fl_t & jnp.int32(2)) != 0
                                is_tail = (
                                    jnp.logical_and(is_l, is_odd_me) if do_sk else is_l
                                )
                                s_t = lax.rem(ii, n_slots)
                                if stitch_kv and "attn" not in skip:

                                    @pl.when(is_tail)
                                    def _st(
                                        s_=s_t,
                                        b_=b_t,
                                        sd_=sz_d,
                                        t0_=t0_t,
                                    ):
                                        stitch_kv_new(s_, b_, sd_, t0_)

                                    sz_a = sz_d + jnp.where(is_tail, 1, 0)
                                else:
                                    if (
                                        is_hnd
                                        and is_mt
                                        and kv_mode != KVWriteMode.SPLIT
                                        and "kv" not in skip
                                        and "attn" not in skip
                                    ):

                                        @pl.when(is_tail)
                                        def _wb_mt(s_=s_t, b_=b_t):
                                            wb_hnd_mt(s_, b_)

                                    sz_a = sz_d
                                if (
                                    is_hnd
                                    and is_mt
                                    and (not need_v_mask)
                                    and "attn" not in skip
                                ):

                                    @pl.when(
                                        jnp.logical_and(
                                            sz_d > 0,
                                            jnp.logical_or(t0_t > 0, sz_d < LANE),
                                        )
                                    )
                                    def _zt_mt(s_=s_t, t0_=t0_t, sd_=sz_d):
                                        dr = (
                                            kv_buf.at[s_]
                                            .bitcast(U32)
                                            .reshape(wpt, LANE)
                                        )
                                        li = lax.broadcasted_iota(I32, (wpt, LANE), 1)
                                        ok = jnp.logical_and(li >= t0_, li < t0_ + sd_)
                                        dr[...] = jnp.where(ok, dr[...], jnp.uint32(0))
                                elif (
                                    is_hnd
                                    and (not is_global)
                                    and (not need_v_mask)
                                    and "attn" not in skip
                                ):

                                    @pl.when(t0_t > 0)
                                    def _zt0(s_=s_t, t0_=t0_t):
                                        dr = (
                                            kv_buf.at[s_]
                                            .bitcast(U32)
                                            .reshape(wpt, LANE)
                                        )
                                        li = lax.broadcasted_iota(I32, (wpt, LANE), 1)
                                        dr[...] = jnp.where(
                                            li >= t0_, dr[...], jnp.uint32(0)
                                        )

                                bs.append(b_t)
                                lps.append(lp_t)
                                is_fs.append((fl_t & jnp.int32(1)) != 0)
                                is_ls.append(is_l)
                                t0s.append(t0_t)
                                szs.append(sz_a)
                                hts.append(sz_a > 0)

                            if "attn" not in skip:
                                kb, vb, qb, vcs = [], [], [], []
                                for t in range(bt_s):
                                    s = lax.rem(i0 + t, n_slots)
                                    sz_t = szs[t]
                                    if is_hnd:
                                        if is_global:
                                            vr = tok_iota_row < sz_t
                                            vc = tok_iota_col < sz_t
                                        else:
                                            vr = jnp.logical_and(
                                                tok_iota_row >= t0s[t],
                                                tok_iota_row < t0s[t] + sz_t,
                                            )
                                            vc = jnp.logical_and(
                                                tok_iota_col >= t0s[t],
                                                tok_iota_col < t0s[t] + sz_t,
                                            )
                                        ks_l, vs_l = [], []
                                        for h in range(nkv):
                                            ku = load_hnd_u32(s, 2 * h)
                                            vu = load_hnd_u32(s, 2 * h + 1)
                                            if need_v_mask:
                                                vu = jnp.where(vr, vu, jnp.uint32(0))
                                            ks_l.append(pltpu.bitcast(ku, FP8))
                                            vs_l.append(pltpu.bitcast(vu, FP8))
                                    else:
                                        if tpr == 1:
                                            vr = tok_iota_row < sz_t
                                            vc = tok_iota_col < sz_t
                                        else:
                                            lead = lax.rem(t0s[t], tpr)
                                            vr = jnp.logical_and(
                                                tok_iota_row >= lead,
                                                tok_iota_row < lead + sz_t,
                                            )
                                            vc = jnp.logical_and(
                                                tok_iota_col >= lead,
                                                tok_iota_col < lead + sz_t,
                                            )
                                        ks_l, vs_l = [], []
                                        for gi in range(n_packs):
                                            ug = load_pack_strided(s, gi)
                                            if need_v_mask:
                                                ug = jnp.where(vr, ug, jnp.uint32(0))
                                            for pi, (kh, vh) in enumerate(
                                                convert_to_target_bitwidth(ug, 8, FP8)
                                            ):
                                                if 2 * gi + pi < nkv:
                                                    ks_l.append(kh)
                                                    vs_l.append(vh)
                                    if is_mt and (not is_global):
                                        assert q_u_2d is not None
                                        pos0_b = (
                                            jnp.maximum(seq_lens_ref[bs[t]], q_len)
                                            - q_len
                                        )
                                        if is_hnd:
                                            tok_abs = lps[t] * ts + tok_iota_col
                                        elif tpr == 1:
                                            tok_abs = (
                                                lps[t] * ts + t0s[t] + tok_iota_col
                                            )
                                        else:
                                            tok_abs = (
                                                lps[t] * ts
                                                + (t0s[t] - lax.rem(t0s[t], tpr))
                                                + tok_iota_col
                                            )
                                        win_lo = (
                                            pos0_b + 1 - geom.sliding_window + q_u_2d
                                        )
                                        vc = jnp.logical_and(vc, tok_abs >= win_lo)
                                    vcs.append(vc)
                                    kb.append(jnp.stack(ks_l, axis=0))
                                    vb.append(jnp.stack(vs_l, axis=0))
                                    qb.append(load_q_eff(bs[t]))

                                q_all = jnp.stack(qb, axis=0).reshape(
                                    bt_s * nkv, g_rep_eff, hd
                                )
                                if is_hnd:
                                    k_all = jnp.stack(kb, axis=0).reshape(
                                        bt_s * nkv, hd, ts
                                    )
                                    v_all = jnp.stack(vb, axis=0).reshape(
                                        bt_s * nkv, hd, ts
                                    )
                                    qk_dn = (((2,), (1,)), ((0,), (0,)))
                                    pv_dn = (((2,), (2,)), ((0,), (0,)))
                                else:
                                    k_all = jnp.stack(kb, axis=0).reshape(
                                        bt_s * nkv, ts, hd
                                    )
                                    v_all = jnp.stack(vb, axis=0).reshape(
                                        bt_s * nkv, ts, hd
                                    )
                                    qk_dn = (((2,), (2,)), ((0,), (0,)))
                                    pv_dn = (((2,), (1,)), ((0,), (0,)))
                                qk = (
                                    lax.dot_general(
                                        q_all,
                                        k_all,
                                        qk_dn,
                                        preferred_element_type=F32,
                                    )
                                    * qk_scale
                                ).reshape(bt_s, nkv, g_rep_eff, ts)
                                qk = jnp.stack(
                                    [
                                        jnp.where(
                                            vcs[t][None, :, :], qk[t], NEG_INF_SAFE
                                        )
                                        for t in range(bt_s)
                                    ],
                                    axis=0,
                                )
                                mc = jnp.max(qk, axis=-1, keepdims=True)
                                mp = am_ref[...]
                                lp = al_ref[...]
                                ap = aacc_ref[...]
                                als, mns, lns, ans = [], [], [], []
                                for t in range(bt_s):
                                    mp_t = jnp.where(
                                        is_fs[t], jnp.float32(NEG_INF_SAFE), mp
                                    )
                                    mn_t = jnp.where(
                                        hts[t], jnp.maximum(mp_t, mc[t]), mp_t
                                    )
                                    al_t = jnp.where(
                                        hts[t], exp_fn(mp_t - mn_t), jnp.float32(1.0)
                                    )
                                    als.append(al_t)
                                    mns.append(mn_t)
                                    mp = mn_t
                                pr = exp_fn(
                                    qk
                                    - broadcast_minor(jnp.stack(mns, axis=0), qk.shape)
                                )
                                if not stitch_kv:
                                    pr = jnp.stack(
                                        [
                                            jnp.where(vcs[t][None, :, :], pr[t], 0.0)
                                            for t in range(bt_s)
                                        ],
                                        axis=0,
                                    )
                                psum = jnp.sum(pr, axis=-1, keepdims=True)
                                pv = lax.dot_general(
                                    pr.astype(BF16).reshape(bt_s * nkv, g_rep_eff, ts),
                                    v_all,
                                    pv_dn,
                                    preferred_element_type=F32,
                                ).reshape(bt_s, nkv, g_rep_eff, hd)

                                for t in range(bt_s):
                                    lp_t = jnp.where(is_fs[t], jnp.float32(0.0), lp)
                                    ln_t = jnp.where(
                                        hts[t], als[t] * lp_t + psum[t], lp_t
                                    )
                                    ap_t = jnp.where(is_fs[t], jnp.float32(0.0), ap)
                                    an_t = jnp.where(
                                        hts[t],
                                        broadcast_minor(als[t], ap_t.shape) * ap_t
                                        + pv[t],
                                        ap_t,
                                    )
                                    lns.append(ln_t)
                                    ans.append(an_t)
                                    lp, ap = ln_t, an_t
                                am_ref[...] = mp
                                al_ref[...] = lp
                                aacc_ref[...] = ap

                                # Refill KV ring before per-sequence epilogues
                                # (when use_fast_g, attn_step refills once/chunk).
                                if not use_fast_g:
                                    for t in range(bt_s):
                                        kv_start(i0 + n_slots + t)
                                    if emit_o_trig and tiles.cross_prefetch:

                                        @pl.when(
                                            jnp.logical_and(
                                                n_items > n_slots, st == o_trig_step
                                            )
                                        )
                                        def _o_tail():
                                            start_o_prefetch()

                                for t in range(bt_s):
                                    if do_sk and is_mt:

                                        @pl.when(is_ls[t])
                                        def _fin_sk_mt(
                                            b_=bs[t],
                                            q_=qb[t],
                                            m_=mns[t],
                                            l_=lns[t],
                                            a_=ans[t],
                                        ):
                                            mf, lf, af = lax.cond(
                                                is_odd_me,
                                                lambda _: fold_new_tokens(
                                                    b_, q_, m_, l_, a_
                                                ),
                                                lambda _: (m_, l_, a_),
                                                None,
                                            )
                                            _store_sk_part(b_, mf, lf, af)
                                            if wr_pos == "in_attn":
                                                write_kv_new_seq(b_)
                                    elif do_sk:

                                        @pl.when(is_ls[t])
                                        def _fin_sk(
                                            b_=bs[t],
                                            m_=mns[t],
                                            l_=lns[t],
                                            a_=ans[t],
                                        ):
                                            _store_sk_part(b_, m_, l_, a_)
                                            if wr_pos == "in_attn":
                                                write_kv_new_seq(b_)
                                    elif stitch_kv:

                                        @pl.when(is_ls[t])
                                        def _fin_s(b_=bs[t], l_=lns[t], a_=ans[t]):
                                            oh = a_ / broadcast_minor(l_, a_.shape)
                                            if has_kv_sc:
                                                oh = oh * v_sc
                                            store_o_seq(
                                                q_u32,
                                                b_,
                                                oh.reshape(nh, hd).astype(BF16),
                                                hd,
                                            )
                                            if wr_pos == "in_attn":
                                                write_kv_new_seq(b_)
                                    else:

                                        @pl.when(is_ls[t])
                                        def _fin(
                                            b_=bs[t],
                                            q_=qb[t],
                                            m_=mns[t],
                                            l_=lns[t],
                                            a_=ans[t],
                                        ):
                                            fold_new_token_and_store(b_, q_, m_, l_, a_)
                                            if wr_pos == "in_attn":
                                                write_kv_new_seq(b_)
                            elif not use_fast_g:
                                for t in range(bt_s):
                                    kv_start(i0 + n_slots + t)
                                if emit_o_trig and tiles.cross_prefetch:

                                    @pl.when(
                                        jnp.logical_and(
                                            n_items > n_slots, st == o_trig_step
                                        )
                                    )
                                    def _o_tail_s():
                                        start_o_prefetch()

                        def attn_step(st: Any, _: Any) -> Any:
                            i0 = st * btile
                            if use_fast_g:
                                c_idx = lax.rem(st, n_chunks)
                                s0 = _mo(c_idx * btile, btile)
                                cf = scr["g_cfast"][c_idx]

                                def _go_fast(_: Any) -> None:
                                    _fast_interior_step(c_idx, s0, cf)

                                def _go_slow(_: Any) -> None:
                                    if n_slow_sub == 1:
                                        _slow_sub(st, i0)
                                    else:
                                        lax.fori_loop(
                                            0,
                                            n_slow_sub,
                                            lambda k, _: (
                                                _slow_sub(st, i0 + k * bt_s),
                                                0,
                                            )[1],
                                            0,
                                        )

                                lax.cond(cf >= 0, _go_fast, _go_slow, None)
                                _refill_global_fast(c_idx, i0 + n_slots)
                                if emit_o_trig and tiles.cross_prefetch:

                                    @pl.when(
                                        jnp.logical_and(
                                            n_items > n_slots, st == o_trig_step
                                        )
                                    )
                                    def _o_tail_f():
                                        start_o_prefetch()
                            else:
                                _slow_sub(st, i0)
                            return 0

                        return attn_step

                    with sc("attn_g" if is_global else "attn_s"):
                        if tiles.split_attn_o_loop and tiles.cross_prefetch:
                            step_fn = _make_attn_step(False)
                            mid_st = jnp.where(
                                n_items > n_slots, o_trig_step + 1, n_steps
                            )
                            lax.fori_loop(0, mid_st, step_fn, 0)

                            @pl.when(n_items > n_slots)
                            def _o_mid():
                                start_o_prefetch()

                            lax.fori_loop(mid_st, n_steps, step_fn, 0)
                        else:
                            lax.fori_loop(0, n_steps, _make_attn_step(True), 0)

                    if do_wr_loop and wr_pos == "after_attn":
                        lax.fori_loop(
                            0, n_reqs, lambda b, _: (write_kv_new_seq(b), 0)[1], 0
                        )

                    if do_sk and "attn" not in skip:
                        sk_o_cp = pltpu.make_async_remote_copy(
                            src_ref=scr["sk_o_send"],
                            dst_ref=scr["sk_o_recv"],
                            send_sem=scr["sk_ssem"].at[1],
                            recv_sem=scr["sk_rsem"].at[1],
                            device_id={TP_AXIS_NAME: me ^ 1},
                        )
                        if "comm" not in skip:

                            @pl.when(n_reqs > 0)
                            def _sk_o_start():
                                sk_o_cp.start()

                        # Even rank did not attend to the tail page; update its
                        # replicated HND tail page now (overlapped with D2D O).
                        if is_hnd and kv_mode != KVWriteMode.SPLIT and "kv" not in skip:

                            @pl.when(jnp.logical_not(is_odd_me))
                            def _even_wb():
                                def _wb_b(b: Any, _: Any) -> Any:
                                    pos = (
                                        jnp.maximum(seq_lens_ref[b], q_len) - q_len
                                        if is_mt
                                        else jnp.maximum(seq_lens_ref[b] - 1, 0)
                                    )
                                    off = lax.rem(pos, LANE)
                                    kp = bt_get_tail(grp, b, 0) * t_scale
                                    blk = kp if tpr == 1 else lax.div(kp, tpr)
                                    r0 = (
                                        0
                                        if tpr == 1
                                        else _mo(lax.rem(kp, tpr) * wpt, wpt)
                                    )

                                    @pl.when(off > 0)
                                    def _rd():
                                        _pool_dma_in(
                                            blk,
                                            r0,
                                            wpt,
                                            kv_buf.at[0],
                                            kv_sem.at[0],
                                            width=LANE,
                                        )
                                        d0 = kv_buf.at[0]
                                        pltpu.make_async_copy(
                                            d0, d0, kv_sem.at[0]
                                        ).wait()

                                    if is_mt:
                                        wb_hnd_mt(0, b)
                                    else:
                                        stitch_and_wb_hnd(
                                            0, b, off, write_to_slot=False
                                        )
                                    return 0

                                lax.fori_loop(0, n_reqs, _wb_b, 0)

                        if "comm" not in skip:

                            @pl.when(n_reqs > 0)
                            def _sk_wait_qo():
                                pltpu.make_async_remote_copy(
                                    src_ref=q_u32,
                                    dst_ref=scr["sk_q_recv"],
                                    send_sem=scr["sk_ssem"].at[0],
                                    recv_sem=scr["sk_rsem"].at[0],
                                    device_id={TP_AXIS_NAME: me ^ 1},
                                ).wait_send()
                                sk_o_cp.wait_recv()

                        half_r = q_len * nh

                        def _merge_sk(b: Any, _: Any) -> Any:
                            mf = scr["sk_o_send"][b]
                            pf = scr["sk_o_recv"][b]
                            mo, ml = mf[:half_r, :hd], mf[:half_r, hd : hd + LANE]
                            po, pl_ = (
                                pf[half_r : 2 * half_r, :hd],
                                pf[half_r : 2 * half_r, hd : hd + LANE],
                            )
                            mt = jnp.maximum(ml, pl_)
                            wm = exp_fn(ml - mt)
                            wp = exp_fn(pl_ - mt)
                            oh = (
                                broadcast_minor(wm, mo.shape) * mo
                                + broadcast_minor(wp, po.shape) * po
                            ) / broadcast_minor(wm + wp, mo.shape)
                            if has_kv_sc:
                                oh = oh * v_sc
                            if not is_mt:
                                store_o_seq(q_u32, b, oh.astype(BF16), hd)
                            else:
                                for u in range(q_len):
                                    store_o_seq(
                                        q_u32,
                                        b * q_len + u,
                                        oh[u * nh : (u + 1) * nh, :].astype(BF16),
                                        hd,
                                    )
                            return 0

                        lax.fori_loop(0, n_reqs, _merge_sk, 0)

                k_tmp_shape = (
                    (8, LANE) if (k_eq_v or not need_row_kv) else (b_sz, qkv_tn)
                )
                kv_buf_shape = (
                    (kv_nb_l, wpt, FP8_PACKING, LANE)
                    if is_hnd
                    else (kv_nb_l, p_sz, FP8_PACKING, wpr_v)
                )
                pl.run_scoped(
                    _qkv_and_attn,
                    pltpu.VMEM(kv_buf_shape, FP8),
                    pltpu.VMEM((nkv, g_rep_eff, LANE), F32),
                    pltpu.VMEM((nkv, g_rep_eff, LANE), F32),
                    pltpu.VMEM((nkv, g_rep_eff, hd), F32),
                    pltpu.VMEM(k_tmp_shape, FP8),
                )

                if kv_mode == KVWriteMode.SPLIT and "kv" not in skip:
                    dst_o = kv_g_out_ref if is_global else kv_s_out_ref
                    assert dst_o is not None
                    src_o = (
                        scr["kv_new"].at[:, pl.ds(0, wpt), :, :]
                        if is_hnd
                        else scr["kv_new"].at[:, :, pl.ds(0, wpt)]
                    )
                    pltpu.make_async_copy(
                        src_o,
                        dst_o.at[sub_ord],
                        scr["kv_wr_sem"],
                    ).start()

                if not tiles.cross_prefetch:
                    start_o_prefetch()

                # ---- 3. Unpack O + quantize -> o_proj (fori) -> send ----
                def _o_phase(ao_q: Any) -> None:
                    with sc("o_unpack"):
                        unpack_o_to_ao_q(q_u32, ao_q, hd)

                    @pl.when(l_idx > 0)
                    def _drain_prev_dn():
                        ar_wait_send(1)

                    xs_o = scr["xs"][...] if do_act_quant else None

                    def _o_tile(t: Any, _: Any) -> Any:
                        bank = lax.rem(t, nbd)
                        wv = w_wait(o_refs[0], q_dim, o_tn, bank)
                        col = _mo(t * o_tn, LANE)
                        ws = sm_slice(sm_slot, lay.o_s + col, o_tn)
                        scr["send"][:, pl.ds(col, o_tn)] = mm_scaled(
                            ao_q[...], wv[...], ws, xs_o
                        )
                        if _can_pipe_ar(o_tn):
                            ar_start_tile(0, col, o_tn)
                        nt = t + nbd
                        if tiles.cross_prefetch:
                            if nt_o == nbd:
                                start_gu_tile(l_idx, t, bank)
                            else:
                                lax.cond(
                                    nt < nt_o,
                                    lambda: w_start_list(
                                        o_refs, sub_ord, nt * o_tn, q_dim, o_tn, bank
                                    ),
                                    lambda: start_gu_tile(l_idx, nt - nt_o, bank),
                                )
                        else:

                            @pl.when(nt < nt_o)
                            def _pfo():
                                w_start_list(
                                    o_refs, sub_ord, nt * o_tn, q_dim, o_tn, bank
                                )

                        return 0

                    with sc("o_proj_g" if is_global else "o_proj_s"):
                        lax.fori_loop(0, nt_o, _o_tile, 0)
                    if not _can_pipe_ar(o_tn):
                        ar_start(0)

                pl.run_scoped(_o_phase, pltpu.VMEM((b_sz, q_dim), lhs_dt))

            pl.run_scoped(_with_q, pltpu.VMEM((hc, b_sz, q_sr, LANE), U32))

            scr["w_cur"][0] = jnp.int32(nt_o % nbd)

            # Drain kv_new writebacks (already overlapped with o_proj + AR send).
            if do_sk and "comm" not in skip and "attn" not in skip:

                @pl.when(n_reqs > 0)
                def _sk_o_ws():
                    pltpu.make_async_remote_copy(
                        src_ref=scr["sk_o_send"],
                        dst_ref=scr["sk_o_recv"],
                        send_sem=scr["sk_ssem"].at[1],
                        recv_sem=scr["sk_rsem"].at[1],
                        device_id={TP_AXIS_NAME: me ^ 1},
                    ).wait_send()

            if "kv" not in skip:
                if kv_mode == KVWriteMode.SPLIT:
                    src_w = (
                        scr["kv_new"].at[:, pl.ds(0, wpt), :, :]
                        if is_hnd
                        else scr["kv_new"].at[:, :, pl.ds(0, wpt)]
                    )
                    pltpu.make_async_copy(src_w, src_w, scr["kv_wr_sem"]).wait()
                elif "attn" not in skip:
                    if is_hnd:

                        def _drain_wb(b: Any, _: Any) -> Any:
                            ws = lax.rem(b, wb_nb)
                            sw = scr["kv_wb"].at[ws, pl.ds(0, wpt), :, :]
                            pltpu.make_async_copy(
                                sw, sw, scr["kv_wb_sem"].at[ws]
                            ).wait()
                            return 0

                        n_wb = scr["wb_cnt"][0] if is_mt else n_reqs
                        lax.fori_loop(
                            jnp.maximum(jnp.int32(0), n_wb - wb_nb),
                            n_wb,
                            _drain_wb,
                            0,
                        )
                    else:

                        @pl.when(n_reqs > 0)
                        def _wait_kv_wr():
                            n_wr = n_reqs * q_len if is_mt else n_reqs
                            src_w = scr["kv_new"].at[pl.ds(0, n_wr), :, pl.ds(0, wpt)]
                            pltpu.make_async_copy(src_w, src_w, scr["kv_wr_sem"]).wait()

        # ---- MLP sublayer (fori gate_up + fused amax + quant + fori down) ----
        def run_mlp_sublayer(l_idx: Any, sm_slot: Any) -> None:
            def _mlp_body(mid: Any, mid_q_buf: Any) -> None:
                mid_q = mid_q_buf if do_act_quant else mid
                c0 = scr["w_cur"][0]
                if not tiles.cross_prefetch:
                    c0 = jnp.int32(0)
                    for k_i in range(min(nbd, nt_gu)):
                        start_gu_tile(l_idx, k_i, k_i)

                def _pf_gu(nt: Any, bank: Any) -> None:
                    if tiles.cross_prefetch:
                        lax.cond(
                            nt < nt_gu,
                            lambda: start_gu_tile(l_idx, nt, bank),
                            lambda: start_dn_tile(l_idx, nt - nt_gu, bank),
                        )
                    else:

                        @pl.when(nt < nt_gu)
                        def _():
                            start_gu_tile(l_idx, nt, bank)

                xs_in = scr["xs"][...] if do_act_quant else None
                gu_tn = tiles.gu_tn

                def _gu_pair(j: Any, am_c: Any) -> Any:
                    i0 = _mo(j * gu_tn, LANE)
                    tg = 2 * j
                    bg = lax.rem(c0 + tg, nbd)
                    wg = w_wait(gu_refs[0], h_dim, gu_tn, bg)
                    sg = sm_slice(sm_slot, lay.gu_s + i0, gu_tn)
                    yg = mm_scaled(scr["xq"][...], wg[...], sg, xs_in)
                    _pf_gu(tg + nbd, bg)

                    tu = tg + 1
                    bu = lax.rem(c0 + tu, nbd)
                    wu = w_wait(gu_refs[0], h_dim, gu_tn, bu)
                    su = sm_slice(sm_slot, lay.gu_s + i_tp + i0, gu_tn)
                    yu = mm_scaled(scr["xq"][...], wu[...], su, xs_in)
                    _pf_gu(tu + nbd, bu)

                    g_act = jax.nn.gelu(yg.astype(F32), approximate=True).astype(BF16)
                    mv = (g_act * yu).astype(BF16)
                    mid[:, pl.ds(i0, gu_tn)] = mv
                    if do_act_quant:
                        ab = jnp.abs(mv)
                        for c in range(0, gu_tn, LANE):
                            am_c = jnp.maximum(am_c, ab[:, c : c + LANE])
                    return am_c

                am_init: Any = (
                    jnp.zeros((b_sz, LANE), BF16) if do_act_quant else jnp.int32(0)
                )
                with sc("mlp_gu"):
                    amx = lax.fori_loop(0, n_gu_pairs, _gu_pair, am_init)

                if do_act_quant:
                    with sc("mlp_quant"):
                        am1 = jnp.max(amx, axis=-1, keepdims=True).astype(F32)
                        sc_v = am1 * jnp.float32(INV_FP8_MAX)
                        sc_v = jnp.where(sc_v == 0.0, jnp.float32(1.0), sc_v)
                        scr["xs"][...] = jnp.broadcast_to(sc_v, (b_sz, LANE))
                        inv_128 = jnp.broadcast_to(
                            (jnp.float32(1.0) / sc_v).astype(BF16 if aq_bf16 else F32),
                            (b_sz, LANE),
                        )

                        def _q_tile(j: Any, _: Any) -> Any:
                            i0 = _mo(j * gu_tn, LANE)
                            mv = mid[:, pl.ds(i0, gu_tn)]
                            mq = _quant_fp8_scaled(
                                mv, broadcast_minor(inv_128, (b_sz, gu_tn)), aq_bf16
                            )
                            mid_q[:, pl.ds(i0, gu_tn)] = (
                                mq if use_fp8_lhs else mq.astype(BF16)
                            )
                            return 0

                        lax.fori_loop(0, n_gu_pairs, _q_tile, 0)

                # Drain o_proj's remote send before down_proj overwrites `send`.
                ar_wait_send(0)

                c0_dn = lax.rem(c0 + nt_gu, nbd)
                if not tiles.cross_prefetch:
                    c0_dn = jnp.int32(0)
                    for k_i in range(min(nbd, nt_dn)):
                        start_dn_tile(l_idx, k_i, k_i)

                xs_m = scr["xs"][...] if do_act_quant else None
                has_next = l_idx + 1 < n_layers
                dn_tn = tiles.dn_tn

                def _dn_tile(t: Any, _: Any) -> Any:
                    bank = lax.rem(c0_dn + t, nbd)
                    wv = w_wait(dn_refs[0], i_tp, dn_tn, bank)
                    col = _mo(t * dn_tn, LANE)
                    ws = sm_slice(sm_slot, lay.dn_s + col, dn_tn)
                    scr["send"][:, pl.ds(col, dn_tn)] = mm_scaled(
                        mid_q[...], wv[...], ws, xs_m
                    )
                    if _can_pipe_ar(dn_tn):
                        ar_start_tile(1, col, dn_tn)
                    nt = t + nbd
                    if tiles.cross_prefetch:

                        @pl.when(jnp.logical_or(nt < nt_dn, has_next))
                        def _pfd():
                            lax.cond(
                                nt < nt_dn,
                                lambda: start_dn_tile(l_idx, nt, bank),
                                lambda: start_qkv_tile(l_idx + 1, nt - nt_dn, bank),
                            )
                    else:

                        @pl.when(nt < nt_dn)
                        def _pfd0():
                            start_dn_tile(l_idx, nt, bank)

                    return 0

                with sc("mlp_dn"):
                    lax.fori_loop(0, nt_dn, _dn_tile, 0)
                if not _can_pipe_ar(dn_tn):
                    ar_start(1)

                scr["w_cur"][0] = lax.rem(c0_dn + nt_dn, nbd)

            mq_shape = (b_sz, i_tp) if do_act_quant else (8, LANE)
            pl.run_scoped(
                _mlp_body,
                pltpu.VMEM((b_sz, i_tp), BF16),
                pltpu.VMEM(mq_shape, lhs_dt),
            )

        # ---- Layer loop ----
        def layer_body(l_idx: Any, carry: Any) -> Any:
            sm_slot = lax.rem(l_idx, 2)
            if not tiles.fuse_next_in_norm:
                pltpu.make_async_copy(
                    smalls_ref.at[0], scr["sm"].at[sm_slot], scr["sm_sem"].at[sm_slot]
                ).wait()

            @pl.when(l_idx + 1 < n_layers)
            def _pf_sm():
                pltpu.make_async_copy(
                    smalls_ref.at[l_idx + 1],
                    scr["sm"].at[1 - sm_slot],
                    scr["sm_sem"].at[1 - sm_slot],
                ).start()

            if not tiles.fuse_next_in_norm:
                with sc("in_norm"):
                    norm_and_quant_res(sm_slot, lay.in_norm)

            if n_glb == 0:
                run_attn_sublayer(l_idx, l_idx, sm_slot, is_global=False)
            elif n_swa == 0:
                run_attn_sublayer(l_idx, l_idx, sm_slot, is_global=True)
            else:
                cyc = lax.div(l_idx, geom.cycle_len)
                rem = lax.rem(l_idx, geom.cycle_len)
                # Put the common SWA branch (5/6 of layers) as the true branch.
                lax.cond(
                    rem != geom.swa_per_cycle,
                    lambda: run_attn_sublayer(
                        l_idx,
                        cyc * geom.swa_per_cycle + rem,
                        sm_slot,
                        is_global=False,
                    ),
                    lambda: run_attn_sublayer(l_idx, cyc, sm_slot, is_global=True),
                )

            with sc("ar_attn"):
                ar_wait_recv(0)
                ar_reduce_post_norm_res(
                    0,
                    sm_slot,
                    lay.post_attn_norm,
                    next_pre_off=lay.pre_ff_norm,
                )

            run_mlp_sublayer(l_idx, sm_slot)

            with sc("ar_mlp"):
                if tiles.fuse_next_in_norm:

                    @pl.when(l_idx + 1 < n_layers)
                    def _w_next_sm():
                        pltpu.make_async_copy(
                            smalls_ref.at[0],
                            scr["sm"].at[1 - sm_slot],
                            scr["sm_sem"].at[1 - sm_slot],
                        ).wait()

                ar_wait_recv(1)
                ar_reduce_post_norm_res(
                    1,
                    sm_slot,
                    lay.post_ff_norm,
                    next_pre_off=lay.in_norm if tiles.fuse_next_in_norm else None,
                    next_pre_slot=(1 - sm_slot) if tiles.fuse_next_in_norm else None,
                    apply_layer_scalar=True,
                )
            return carry

        # ---- Prologue ----
        scr["w_cur"][0] = jnp.int32(0)
        pltpu.make_async_copy(
            smalls_ref.at[0], scr["sm"].at[0], scr["sm_sem"].at[0]
        ).start()
        h_in_cp = pltpu.make_async_copy(hidden_ref, scr["res"], scr["io_sem"])
        h_in_cp.start()
        if tiles.cross_prefetch:
            for k_i in range(nbd):
                start_qkv_tile(jnp.int32(0), k_i, k_i)

        build_worklists()

        if tp > 1 and "comm" not in skip:
            bar = pltpu.get_barrier_semaphore()
            for off in range(1, tp):
                pl.semaphore_signal(bar, 1, device_id={TP_AXIS_NAME: me ^ off})
            pl.semaphore_wait(bar, tp - 1)

        h_in_cp.wait()

        n_live_rows = n_reqs * q_len if is_mt else n_reqs

        def _zero_pad(r0: Any) -> None:
            rs = pl.ds(r0, rc)
            ri = lax.broadcasted_iota(I32, (rc, 1), 0) + r0
            scr["res"][rs, :] = jnp.where(
                ri < n_live_rows, scr["res"][rs, :], jnp.bfloat16(0.0)
            )

        _for_rows(_zero_pad)

        if tiles.fuse_next_in_norm:
            pltpu.make_async_copy(
                smalls_ref.at[0], scr["sm"].at[0], scr["sm_sem"].at[0]
            ).wait()
            norm_and_quant_res(0, lay.in_norm)

        # ---- 60-layer fused loop ----
        lax.fori_loop(0, n_layers, layer_body, 0)

        # ---- Epilogue ----
        fn_cp = pltpu.make_async_copy(fn_ref, scr["fn"], scr["io_sem"])
        fn_cp.start()
        ar_wait_send(1)
        fn_cp.wait()
        w_fn = scr["fn"][...]

        def _final_norm(r0: Any) -> None:
            rs = pl.ds(r0, rc)
            rf = scr["res"][rs, :].astype(F32)
            inv = lax.rsqrt(
                jnp.mean(rf * rf, axis=-1, keepdims=True)
                + jnp.float32(geom.rms_norm_eps)
            )
            scr["res"][rs, :] = (rf * inv * w_fn).astype(BF16)

        _for_rows(_final_norm)
        h_out_cp = pltpu.make_async_copy(scr["res"], out_ref, scr["io_sem"])
        h_out_cp.start()
        h_out_cp.wait()

    # ---- Specs & outputs ----
    in_specs: list[Any] = [
        pl.BlockSpec(memory_space=pltpu.HBM),  # hidden
        pl.BlockSpec(memory_space=pltpu.SMEM),  # seq_lens
        pl.BlockSpec(memory_space=pltpu.SMEM),  # num_reqs
        pl.BlockSpec(memory_space=pltpu.SMEM),  # bt_swa (1D flat G*B*sw_pages)
        pl.BlockSpec(memory_space=pltpu.SMEM),  # bt_tail (1D flat G*B)
        pl.BlockSpec(
            memory_space=pltpu.HBM if stream_bt_g else pltpu.SMEM
        ),  # bt_g (HBM streamed or 1D flat SMEM)
        pl.BlockSpec(memory_space=pltpu.SMEM),  # layer_meta (1D flat 3*L)
        pl.BlockSpec(memory_space=pltpu.SMEM),  # kv_scales (1D flat)
        pl.BlockSpec(memory_space=pltpu.VMEM),  # rope_s
        pl.BlockSpec(memory_space=pltpu.VMEM),  # rope_g
        pl.BlockSpec(memory_space=pltpu.HBM),  # smalls
        pl.BlockSpec(memory_space=pltpu.HBM),  # final_norm
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_swa)),
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_swa)),
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_glb)),
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_glb)),
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_layers)),
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_layers)),
        tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_pools)),
    ]
    out_shape: list[Any] = [jax.ShapeDtypeStruct((b_sz, h_dim), BF16)]
    out_specs: list[Any] = [pl.BlockSpec(memory_space=pltpu.HBM)]
    aliases: dict[int, int] = {}
    pool_in_leaf0 = 12 + 2 * n_swa + 2 * n_glb + 2 * n_layers
    if kv_mode == KVWriteMode.FUSED_ALIAS:
        out_shape.append(
            tuple(
                jax.ShapeDtypeStruct(pool_spec.pool_shape, FP8) for _ in range(n_pools)
            )
        )
        out_specs.append(
            tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_pools))
        )
        for pi in range(n_pools):
            aliases[pool_in_leaf0 + pi] = 1 + pi
    elif kv_mode == KVWriteMode.SPLIT:
        if n_swa > 0:
            sh_s = (
                (n_swa, n_bcol, s_wpt_all, FP8_PACKING, LANE)
                if is_hnd
                else (n_swa, b_sz, FP8_PACKING, s_wpt_all)
            )
            out_shape.append(jax.ShapeDtypeStruct(sh_s, FP8))
            out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        if n_glb > 0:
            sh_g = (
                (n_glb, n_bcol, g_wpt_all, FP8_PACKING, LANE)
                if is_hnd
                else (n_glb, b_sz, FP8_PACKING, g_wpt_all)
            )
            out_shape.append(jax.ShapeDtypeStruct(sh_g, FP8))
            out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    # Do not set has_side_effects=True: hid_out is always consumed, and
    # torch_tpu's SPMD partitioner rejects side-effecting custom calls inside
    # shard_map ("Side-effect HLO must have sharding").
    call = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=[scratch[k] for k in s_names],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            collective_id=(COLLECTIVE_ID if (tp > 1 and "comm" not in skip) else None),
            vmem_limit_bytes=tiles.vmem_mib * 1024 * 1024,
            disable_bounds_checks=tiles.disable_bounds_checks,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=(
            f"gemma4_decode_mk_tp{tp}_t{q_len}_b{b_sz}_{act_mode.value}"
            if is_mt
            else f"gemma4_decode_mk_tp{tp}_b{b_sz}_{act_mode.value}"
        ),
    )
    info = {
        "batch_size": b_sz,
        "tokens_per_req": q_len,
        "max_reqs": max_r,
        "tp_size": tp,
        "tiles": tiles,
        "bank_bytes": bank_bytes,
        "vmem_est_bytes": vmem_est,
        "vmem_persist_bytes": vmem_persist,
        "vmem_breakdown": vmem_breakdown,
        "smem_est_bytes": smem_est,
        "kv_mode": kv_mode.value,
        "stream_bt_g": stream_bt_g,
        "bt_g_mp_pad": bt_g_mp_pad,
        "bt_g_nbuf": bt_g_nbuf,
        "glb_groups": glb_groups,
    }
    return call, info


def build_kv_scatter_kernel(
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    batch_size: int,
    tokens_per_req: int = 1,
) -> Any:
    """Non-communicating aliased Pallas kernel for `KVWriteMode.SPLIT`."""
    b_sz = batch_size
    q_len = tokens_per_req
    is_mt = q_len > 1
    max_r = max_reqs_for_bucket(b_sz, q_len)
    n_reqs_cap = b_sz // q_len
    n_tail = 2 if is_mt else 1
    n_swa = geom.num_sliding_layers
    n_glb = geom.num_global_layers
    n_pools = pool_spec.num_pools
    p_sz = pool_spec.page_size
    wpr = pool_spec.words_per_row
    is_hnd = pool_spec.is_hnd
    n_bcol = (b_sz + LANE - 1) // LANE
    s_wpt, g_wpt = pool_spec.s_wpt(geom), pool_spec.g_wpt(geom)
    s_tpr, g_tpr = pool_spec.s_toks_per_row(geom), pool_spec.g_toks_per_row(geom)
    s_rpp = s_wpt if is_hnd else p_sz // s_tpr
    g_rpp = g_wpt if is_hnd else p_sz // g_tpr

    def kern(*refs: Any) -> None:
        seq_lens_ref, num_reqs_ref, bt_tail_ref, lmeta_ref = refs[:4]
        k = 4
        kv_s_ref = refs[k] if n_swa > 0 else None
        k += 1 if n_swa > 0 else 0
        kv_g_ref = refs[k] if n_glb > 0 else None
        k += 1 if n_glb > 0 else 0
        _ = refs[k]  # pool_in (aliased to pool_out)
        # Top-level tuple out_shape is unpacked into n_pools positional refs.
        pool_out = refs[k + 1 : k + 1 + n_pools]
        buf, rd_sem, wr_sem = refs[k + 1 + n_pools : k + 4 + n_pools]
        pg_buf = refs[k + 4 + n_pools] if is_hnd else None
        n_reqs = jnp.clip(num_reqs_ref[0], 0, n_reqs_cap)

        def scatter_one(
            src_hbm: Any,
            sub_ord: Any,
            l_idx: Any,
            wpt: int,
            tpr: int,
            rpp: int,
            t_scale: int,
        ) -> None:
            dst_b = (
                buf.at[:, pl.ds(0, wpt), :, :]
                if is_hnd
                else buf.at[:, :, pl.ds(0, wpt)]
            )
            cp_in = pltpu.make_async_copy(src_hbm.at[sub_ord], dst_b, rd_sem)
            cp_in.start()
            cp_in.wait()
            p_idx = lmeta_ref[3 * l_idx]
            grp = lmeta_ref[3 * l_idx + 1]

            if is_hnd:
                assert pg_buf is not None
                li = lax.broadcasted_iota(I32, (wpt, LANE), 1)
                pg_sl = pg_buf.at[pl.ds(0, wpt), :, :]

                def _wr_hnd_pg(kp: Any) -> None:
                    blk = kp if tpr == 1 else lax.div(kp, tpr)
                    r0 = 0 if tpr == 1 else _mo(lax.rem(kp, tpr) * wpt, wpt)
                    bswitch(
                        p_idx,
                        [
                            lambda r=r: pltpu.make_async_copy(
                                pg_sl, r.at[blk, pl.ds(r0, wpt), :, :], wr_sem
                            ).start()
                            for r in pool_out
                        ],
                    )
                    pltpu.make_async_copy(pg_sl, pg_sl, wr_sem).wait()

                def put_hnd(b, _):
                    pos0 = jnp.maximum(seq_lens_ref[b], q_len) - q_len
                    off0 = lax.rem(pos0, LANE)
                    t_base = (grp * max_r + b) * n_tail
                    kp0 = bt_tail_ref[t_base] * t_scale
                    blk = kp0 if tpr == 1 else lax.div(kp0, tpr)
                    r0 = 0 if tpr == 1 else _mo(lax.rem(kp0, tpr) * wpt, wpt)

                    @pl.when(off0 > 0)
                    def _rd():
                        bswitch(
                            p_idx,
                            [
                                lambda r=r: pltpu.make_async_copy(
                                    r.at[blk, pl.ds(r0, wpt), :, :], pg_sl, rd_sem
                                ).start()
                                for r in pool_out
                            ],
                        )
                        pltpu.make_async_copy(pg_sl, pg_sl, rd_sem).wait()

                    rolled = _roll_hnd_new_tokens(
                        buf, b, off0, wpt, wpr, q_len, n_bcol, li
                    )
                    pg_u = pg_buf.bitcast(U32).reshape(wpr, LANE)
                    dst_u = pg_u[0:wpt, :]
                    end0 = jnp.minimum(off0 + q_len, LANE)
                    pg_u[0:wpt, :] = jnp.where(
                        li < off0,
                        dst_u,
                        jnp.where(li < end0, rolled, jnp.uint32(0)),
                    )
                    _wr_hnd_pg(kp0)
                    if is_mt:
                        rem1 = off0 + q_len - LANE

                        @pl.when(rem1 > 0)
                        def _p1():
                            pg_u[0:wpt, :] = jnp.where(li < rem1, rolled, jnp.uint32(0))
                            _wr_hnd_pg(bt_tail_ref[t_base + 1] * t_scale)

                    return 0

                lax.fori_loop(0, n_reqs, put_hnd, 0)
                return

            def _put_nhd_one(row_src: Any, pos: Any, kp: Any) -> None:
                off = lax.rem(pos, p_sz)
                if tpr == 1:
                    blk, row, col = kp, off, 0
                else:
                    blk = lax.div(kp, tpr)
                    row = lax.rem(kp, tpr) * rpp + lax.div(off, tpr)
                    col = _mo(lax.rem(off, tpr) * wpt, wpt)
                src = buf.at[pl.ds(row_src, 1), :, pl.ds(0, wpt)]
                bswitch(
                    p_idx,
                    [
                        lambda r=r: pltpu.make_async_copy(
                            src, r.at[blk, pl.ds(row, 1), :, pl.ds(col, wpt)], wr_sem
                        ).start()
                        for r in pool_out
                    ],
                )

            def put(b, _):
                t_base = (grp * max_r + b) * n_tail
                if not is_mt:
                    pos = jnp.maximum(seq_lens_ref[b] - 1, 0)
                    _put_nhd_one(b, pos, bt_tail_ref[t_base] * t_scale)
                    return 0
                pos0 = jnp.maximum(seq_lens_ref[b], q_len) - q_len
                lp0 = lax.div(pos0, p_sz)

                def _pu(u, _):
                    pu = pos0 + u
                    wh = jnp.where(lax.div(pu, p_sz) == lp0, jnp.int32(0), jnp.int32(1))
                    _put_nhd_one(b * q_len + u, pu, bt_tail_ref[t_base + wh] * t_scale)
                    return 0

                lax.fori_loop(0, q_len, _pu, 0)
                return 0

            lax.fori_loop(0, n_reqs, put, 0)

            @pl.when(n_reqs > 0)
            def _w():
                n_wr = n_reqs * q_len if is_mt else n_reqs
                sw = buf.at[pl.ds(0, n_wr), :, pl.ds(0, wpt)]
                pltpu.make_async_copy(sw, sw, wr_sem).wait()

        if n_swa > 0 and kv_s_ref is not None:

            def body_s(si, _):
                cyc = lax.div(si, geom.swa_per_cycle)
                rem = lax.rem(si, geom.swa_per_cycle)
                li = cyc * geom.cycle_len + rem
                scatter_one(
                    kv_s_ref, si, li, s_wpt, s_tpr, s_rpp, pool_spec.swa_table_scale
                )
                return 0

            lax.fori_loop(0, n_swa, body_s, 0)

        if n_glb > 0 and kv_g_ref is not None:

            def body_g(gi, _):
                li = gi * geom.cycle_len + geom.swa_per_cycle
                scatter_one(
                    kv_g_ref,
                    gi,
                    li,
                    g_wpt,
                    g_tpr,
                    g_rpp,
                    pool_spec.global_table_scale,
                )
                return 0

            lax.fori_loop(0, n_glb, body_g, 0)

    in_specs: list[Any] = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    n_kv_in = 0
    if n_swa > 0:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        n_kv_in += 1
    if n_glb > 0:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        n_kv_in += 1
    in_specs.append(tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_pools)))
    out_shape = tuple(
        jax.ShapeDtypeStruct(pool_spec.pool_shape, FP8) for _ in range(n_pools)
    )
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_pools))
    aliases = {4 + n_kv_in + pi: pi for pi in range(n_pools)}
    return pl.pallas_call(
        kern,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=(
            [
                pltpu.VMEM((n_bcol, wpr, FP8_PACKING, LANE), FP8),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA(()),
                pltpu.VMEM((wpr, FP8_PACKING, LANE), FP8),
            ]
            if is_hnd
            else [
                pltpu.VMEM((b_sz, FP8_PACKING, wpr), FP8),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA(()),
            ]
        ),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=(
            f"gemma4_kv_scatter_t{q_len}_b{b_sz}"
            if is_mt
            else f"gemma4_kv_scatter_b{b_sz}"
        ),
    )


def make_flat_step(
    mesh: jax.sharding.Mesh,
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    batch_size: int,
    tiles: TileConfig,
    *,
    k_scales: tuple[float, ...] | None = None,
    v_scales: tuple[float, ...] | None = None,
) -> tuple[Any, tuple[P, ...], tuple[P, ...], dict[int, int], dict[str, Any]]:
    """Build a flat-signature SPMD JAX step callable for `build_jax_step_op`.

    Flat operand order (each rank passes its local shard under `in_specs`):
      0: `hidden`       `[B, H]` bf16            `P()`
      1: `positions`    `[B]` i32                `P()`
      2: `seq_lens`     `[max_r]` i32            `P()`
      3: `num_reqs`     `[1]` i32                `P()`
      4: `block_tables` `[G, max_r, max_pages]` i32 `P()`
      5: `smalls`       `[L, 1, S]` f32          `P(TP)` (global `[TP*L, 1, S]`)
      6: `final_norm`   `[1, H]` f32             `P()`
      7..: `qkv_s` (L_S), `o_s` (L_S), `qkv_g` (L_G), `o_g` (L_G),
           `gu` (L), `dn` (L) — each `P(TP)` (per-rank shard on dim 0).
      last `num_pools`: `pools` — each `P(TP)`, donated (`donate[1+i] = pool0+i`).

    Returns `(fn, in_specs, out_specs, donate_map, info)`.
    """
    call, info = build_gemma4_megakernel(geom, pool_spec, batch_size, tiles)
    q_len = tiles.tokens_per_req
    max_r = max_reqs_for_bucket(batch_size, q_len)
    n_tail = 2 if q_len > 1 else 1
    scatter = (
        build_kv_scatter_kernel(geom, pool_spec, batch_size, tokens_per_req=q_len)
        if tiles.kv_write_mode == KVWriteMode.SPLIT
        else None
    )
    n_swa = geom.num_sliding_layers
    n_glb = geom.num_global_layers
    n_layers = geom.num_layers
    n_pools = pool_spec.num_pools
    tp = geom.tp_size
    p_tp = P(TP_AXIS_NAME) if tp > 1 else P()
    p_rep = P()

    glb_groups: tuple[int, ...] = info["glb_groups"]
    gg_ord = {g: oi for oi, g in enumerate(glb_groups)}
    stream_bt_g = bool(info["stream_bt_g"])
    bt_g_mp_pad = int(info["bt_g_mp_pad"])
    p_sz = pool_spec.page_size
    max_pages = pool_spec.max_pages_per_seq
    sw_pages = swa_window_pages(geom, p_sz)
    lmeta_flat = tuple(
        v
        for i in range(n_layers)
        for v in (
            pool_spec.layer_to_pool[i],
            pool_spec.layer_to_group[i],
            gg_ord.get(pool_spec.layer_to_group[i], 0),
        )
    )
    ks_t = k_scales if k_scales is not None else (1.0,) * n_layers
    vs_t = v_scales if v_scales is not None else (1.0,) * n_layers
    kv_sc_flat = tuple(
        v for i in range(n_layers) for v in (float(ks_t[i]), float(vs_t[i]))
    )

    n_w = 2 * n_swa + 2 * n_glb + 2 * n_layers
    pool0 = 7 + n_w
    in_specs = (
        p_rep,  # hidden
        p_rep,  # positions
        p_rep,  # seq_lens
        p_rep,  # num_reqs
        p_rep,  # block_tables
        p_tp,  # smalls
        p_rep,  # final_norm
        *((p_tp,) * n_w),
        *((p_tp,) * n_pools),
    )
    out_specs = (p_rep, *((p_tp,) * n_pools))
    donate = {1 + i: pool0 + i for i in range(n_pools)}

    def _local(*args: jax.Array) -> tuple[jax.Array, ...]:
        hidden, positions, seq_lens, num_reqs, bt, smalls, fn = args[:7]
        c = 7
        qkv_s = tuple(args[c : c + n_swa])
        c += n_swa
        o_s = tuple(args[c : c + n_swa])
        c += n_swa
        qkv_g = tuple(args[c : c + n_glb])
        c += n_glb
        o_g = tuple(args[c : c + n_glb])
        c += n_glb
        gu = tuple(args[c : c + n_layers])
        c += n_layers
        dn = tuple(args[c : c + n_layers])
        c += n_layers
        pools = tuple(args[c : c + n_pools])

        rope_s, rope_g = _compute_rope_tables(positions, geom)
        # Pre-gather only active SWA-window pages and the tail-write page(s)
        # per (group, seq) into flat 1D SMEM (O(max_r), independent of max_pages).
        slen_c = jnp.maximum(seq_lens, jnp.int32(q_len))
        pos0_c = slen_c - jnp.int32(q_len)
        t_start = jnp.maximum(
            jnp.int32(0), (pos0_c + jnp.int32(1)) - jnp.int32(geom.sliding_window)
        )
        lp0_s = lax.div(t_start, p_sz)
        idx_s = jnp.clip(
            lp0_s[:, None] + jnp.arange(sw_pages, dtype=I32)[None, :],
            0,
            max_pages - 1,
        )
        n_grp = bt.shape[0]
        bt_swa = jnp.take_along_axis(
            bt, jnp.broadcast_to(idx_s[None, :, :], (n_grp, max_r, sw_pages)), 2
        ).reshape(-1)
        if q_len == 1:
            lp_tail = jnp.clip(lax.div(pos0_c, p_sz), 0, max_pages - 1)[:, None]
        else:
            lp_tail = jnp.stack(
                [
                    jnp.clip(lax.div(pos0_c, p_sz), 0, max_pages - 1),
                    jnp.clip(lax.div(slen_c - jnp.int32(1), p_sz), 0, max_pages - 1),
                ],
                axis=1,
            )
        bt_tail = jnp.take_along_axis(
            bt, jnp.broadcast_to(lp_tail[None, :, :], (n_grp, max_r, n_tail)), 2
        ).reshape(-1)
        if glb_groups:
            bt_g_raw = jnp.stack([bt[g] for g in glb_groups], axis=0)
            if stream_bt_g:
                if bt_g_mp_pad > max_pages:
                    bt_g_raw = jnp.pad(
                        bt_g_raw, ((0, 0), (0, 0), (0, bt_g_mp_pad - max_pages))
                    )
                bt_g_arg = bt_g_raw.reshape(
                    len(glb_groups) * (max_r // BT_G_BG), BT_G_BG, bt_g_mp_pad
                )
            else:
                bt_g_arg = bt_g_raw.reshape(-1)
        else:
            bt_g_arg = jnp.zeros((1,), dtype=I32)
        lmeta = jnp.asarray(lmeta_flat, dtype=I32)
        kv_sc = jnp.asarray(kv_sc_flat, dtype=F32)
        res = call(
            hidden,
            seq_lens,
            num_reqs,
            bt_swa,
            bt_tail,
            bt_g_arg,
            lmeta,
            kv_sc,
            rope_s,
            rope_g,
            smalls,
            fn,
            qkv_s,
            o_s,
            qkv_g,
            o_g,
            gu,
            dn,
            pools,
        )
        hid_out = res[0]
        if tiles.kv_write_mode == KVWriteMode.FUSED_ALIAS:
            pools_out = tuple(res[1])
        elif tiles.kv_write_mode == KVWriteMode.SPLIT:
            assert scatter is not None
            kv_outs = list(res[1:])
            pools_out = tuple(
                scatter(seq_lens, num_reqs, bt_tail, lmeta, *kv_outs, pools)
            )
        else:
            pools_out = pools
        return (hid_out, *pools_out)

    sharded = jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )
    return sharded, in_specs, out_specs, donate, info
